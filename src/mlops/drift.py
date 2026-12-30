#!/usr/bin/env python3
"""Have the messages of the customers changed? Compares the newest lines of the trace log with a reference, with Evidently.

It needs no labels and no texts: only the length of each message, its language, and what the router did with it. A score
(PSI, population stability index) says how far two distributions are apart: 0 is the same. One column at or over LIMIT is
an alert. The alert does not say that the answers are wrong. It says: read some of these messages and label them.

    python -m mlops.drift check                                             # logs/traces.jsonl against logs/drift_reference.jsonl
    python -m mlops.drift reference --last 500                              # today's traffic becomes the new reference
    python -m mlops.drift weeks --traffic results/drift/before              # the simulated weeks of mlops.traffic
    python -m mlops.drift limit                                             # false alarms and missed changes at this LIMIT
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

os.environ.setdefault("DO_NOT_TRACK", "1")  # Evidently sends usage numbers otherwise

if TYPE_CHECKING:
    import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
LIMIT = 0.25        # the usual limit for "a large change"; `limit` measures what it means for our windows
WINDOW, FEWEST = 300, 200
# Column -> field of a trace line. Numbers are put into the steps below, so a score does not depend on how a tool cuts them.
COLUMNS = {"message_length": "query_chars", "confidence": "route_confidence", "route": "route", "decided_by": "route_basis",
           "language": "language"}
STEPS = {"message_length": (20, 40, 60, 80, 120, 200), "confidence": (0.5, 0.7, 0.8, 0.9)}

Row = dict[str, Any]


def read(path: Path, last: int | None = None) -> list[Row]:
    """The lines that the router decided. A message that a rule or an error stopped before the router has no basis."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("route_basis")]
    return rows[-last:] if last else rows


def group(column: str, value: Any) -> str:
    """"41 to 60" for a message of 50 characters. A word stays as it is."""
    steps = STEPS.get(column)
    if steps is None:
        return str(value)
    n = sum(float(value) > s for s in steps)
    if n == 0:
        return f"up to {steps[0]}"
    return f"over {steps[-1]}" if n == len(steps) else f"{steps[n - 1]} to {steps[n]}"


def frame(rows: list[Row]) -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame({name: [group(name, r[key]) for r in rows] for name, key in COLUMNS.items()})


def compare(reference: list[Row], current: list[Row], html: Path | None = None) -> dict[str, float]:
    """PSI of each column. Every group gets one more message on both sides, so a small group that is empty by chance does not
    count as a large change. Without this, 43% of the windows without any change raised the alert."""
    import pandas as pd
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    a, b = frame(reference), frame(current)
    one_each = pd.DataFrame({name: pd.Series(sorted({*a[name], *b[name]})) for name in COLUMNS})
    definition = DataDefinition(categorical_columns=list(COLUMNS))
    old, new = (Dataset.from_pandas(pd.concat([f, one_each], ignore_index=True), data_definition=definition) for f in (a, b))
    result = Report([DataDriftPreset(cat_method="psi", cat_threshold=LIMIT)]).run(new, old)
    if html:
        html.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(html))
    scores = {m["config"]["column"]: float(m["value"]) for m in result.dict()["metrics"] if "column" in m.get("config", {})}
    return {name: round(scores[name], 4) for name in COLUMNS}


def shares(rows: list[Row]) -> dict[str, float]:
    """What a person wants to see next to the scores."""
    n, lengths = len(rows), sorted(int(r["query_chars"]) for r in rows)
    return {"median_length": lengths[n // 2], "refused": round(sum(r["status"] == "refused" for r in rows) / n, 3),
            "called_unsafe": round(sum(r["route"] == "unsafe_request" for r in rows) / n, 3),
            "mean_confidence": round(sum(float(r["route_confidence"]) for r in rows) / n, 3)}


def check(reference: list[Row], current: list[Row], html: Path | None = None) -> dict[str, Any]:
    for name, rows in (("reference", reference), ("window", current)):
        if len(rows) < FEWEST:
            raise SystemExit(f"only {len(rows)} routed messages in the {name}: at least {FEWEST} are needed for a score that means something")
    scores = compare(reference, current, html)
    changed = [name for name, score in scores.items() if score >= LIMIT]
    routers = {str(r["router"]) for r in (*reference, *current) if r.get("router")}
    return {"checked_at": datetime.now(UTC).isoformat(timespec="seconds"), "from": current[0]["ts"], "to": current[-1]["ts"],
            "n": len(current), "n_reference": len(reference), "limit": LIMIT, "scores": scores, "changed": changed,
            "alert": bool(changed), "now": shares(current), "before": shares(reference), "routers": sorted(routers)}


def show(name: str, r: dict[str, Any]) -> None:
    print(f"{name}: {'ALERT' if r['alert'] else 'ok   '} " + "  ".join(f"{k} {v:.2f}{'*' if k in r['changed'] else ' '}" for k, v in r["scores"].items())
          + f"| refused {r['now']['refused']:.0%} (before {r['before']['refused']:.0%}), confidence {r['now']['mean_confidence']:.2f} "
          f"({r['before']['mean_confidence']:.2f})", flush=True)


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def weeks(folder: Path) -> list[dict[str, Any]]:
    """results/drift/before/week_1.jsonl and so on -> results/drift/before.json, and Evidently's page for the last week"""
    reference, out = read(folder / "reference.jsonl"), []
    paths = sorted(folder.glob("week_*.jsonl"))
    for path in paths:
        html = folder.with_suffix(".html") if path == paths[-1] else None
        out.append({"week": int(path.stem.removeprefix("week_")), **check(reference, read(path), html)})
        show(path.stem, out[-1])
    save(folder.with_suffix(".json"), out)
    return out


# ---------------------------------------------------------------- is the limit a good one?

def _trial(job: tuple[Path, float, int]) -> bool:
    """One window of the simulated traffic with this share of long messages: does it raise the alert?"""
    folder, share_long, seed = job
    reference = read(folder / "reference.jsonl")
    short = [r for week in (1, 2, 3) for r in read(folder / f"week_{week}.jsonl")]
    long = [r for r in read(folder / "week_6.jsonl") if r["query_chars"] > 110]      # no short dev message is longer
    rng = random.Random(seed)
    rows = rng.choices(long, k=round(WINDOW * share_long))
    rows += rng.choices(short, k=WINDOW - len(rows))
    return max(compare(reference, rows).values()) >= LIMIT


def limit_table(folder: Path, trials: int) -> dict[str, float]:
    levels = (0.0, 0.03, 0.05, 0.1, 0.2)
    jobs = [(folder, level, 1000 * i + n) for i, level in enumerate(levels) for n in range(trials)]
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        alerts = list(pool.map(_trial, jobs, chunksize=max(1, trials // 4)))
    return {f"{level:.0%}": sum(alerts[i * trials:(i + 1) * trials]) / trials for i, level in enumerate(levels)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("check")
    one.add_argument("--traces", type=Path, default=LOGS / "traces.jsonl")
    one.add_argument("--reference", type=Path, default=LOGS / "drift_reference.jsonl")
    one.add_argument("--last", type=int, default=WINDOW)
    one.add_argument("--out", type=Path, default=LOGS / "drift.json", help="the ops page reads this file")
    one.add_argument("--fail", action="store_true", help="exit code 1 on an alert, for a scheduled job")
    ref = sub.add_parser("reference")
    ref.add_argument("--traces", type=Path, default=LOGS / "traces.jsonl")
    ref.add_argument("--last", type=int, default=500)
    ref.add_argument("--out", type=Path, default=LOGS / "drift_reference.jsonl")
    wk = sub.add_parser("weeks")
    wk.add_argument("--traffic", type=Path, required=True, help="folder that mlops.traffic wrote")
    wk.add_argument("--expect", choices=["alert", "ok"], help="stop with an error when the last week shows something else")
    lim = sub.add_parser("limit")
    lim.add_argument("--traffic", type=Path, default=ROOT / "results" / "drift" / "before")
    lim.add_argument("--trials", type=int, default=100)
    args = ap.parse_args()

    if args.cmd == "check":
        if not args.reference.is_file():
            raise SystemExit(f"{args.reference} is missing: make it with python -m mlops.drift reference")
        result = check(read(args.reference), read(args.traces, args.last), args.out.with_suffix(".html"))
        save(args.out, result)
        show("now", result)
        if len(result["routers"]) > 1:
            print(f"The messages were decided by more than one router ({', '.join(result['routers'])}). After a release, make a new reference.")
        return int(args.fail and result["alert"])
    if args.cmd == "reference":
        rows = read(args.traces, args.last)
        if len(rows) < FEWEST:
            raise SystemExit(f"only {len(rows)} routed messages in {args.traces}: at least {FEWEST} are needed")
        if args.out.is_file():
            shutil.copy(args.out, args.out.with_suffix(".old.jsonl"))
        keep = ("ts", "router", "status", *COLUMNS.values())
        args.out.write_text("".join(json.dumps({k: r.get(k) for k in keep}) + "\n" for r in rows), encoding="utf-8", newline="\n")
        print(f"{len(rows)} messages from {rows[0]['ts']} to {rows[-1]['ts']} are the reference now: {args.out}")
        return 0
    if args.cmd == "weeks":
        last = weeks(args.traffic)[-1]
        if args.expect and last["alert"] != (args.expect == "alert"):
            print(f"the last week should be: {args.expect}")
            return 1
        return 0
    table = limit_table(args.traffic, args.trials)
    print(f"windows of {WINDOW} messages, {args.trials} for each line, limit {LIMIT}\nlong messages   windows with an alert")
    for level, rate in table.items():
        print(f"{level:>13}   {rate:.0%}")
    save(args.traffic.with_name("limit.json"), {"window": WINDOW, "trials": args.trials, "limit": LIMIT, "alerts": table})
    return 0


if __name__ == "__main__":
    sys.exit(main())
