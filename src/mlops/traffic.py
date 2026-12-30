#!/usr/bin/env python3
"""Six simulated weeks of customer messages, sent through the real router (docs/report/phase6_mlops.md).

The shop has no customers yet, so this is an example and not a measurement. Week 1 to 3 have the short messages that the
router was trained for. In week 4 the shop starts to answer on WhatsApp, and more and more messages are long: a greeting,
a story and somewhere the question. No message is a training row. The tools are stubs and no LLM is asked. Each message
gives one line like those of logs/traces.jsonl, without its text.

    python -m mlops.traffic --router router-v2-small --out results/drift/before
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from routing.augment import long_copies
from routing.calibrate import suite_dev_rows
from routing.data import DATA_DIR, load_jsonl, long_messages, share
from routing.labels import LABEL_ACTION

ROOT = Path(__file__).resolve().parents[2]
WEEKS = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.1, 5: 0.3, 6: 0.6}     # share of long messages
PER_WEEK, REFERENCE = 300, 500
START = datetime(2027, 1, 4, tzinfo=UTC)
# What customers ask. A guess: the rows of the dev set have far more attacks than a shop gets.
MIX = {"rag": 0.32, "sql": 0.30, "clarify": 0.12, "handoff": 0.10, "rag+sql": 0.08, "out_of_scope": 0.06, "unsafe_request": 0.02}
KEEP = ("request_id", "ts", "query_chars", "language", "route", "route_confidence", "route_basis", "status")

Row = dict[str, Any]


def pools() -> tuple[list[Row], list[Row], list[Row]]:
    """Short messages for the reference, other short messages for the weeks, and the long ones."""
    dev = load_jsonl(DATA_DIR / "dev.jsonl")
    short = dev + suite_dev_rows()
    first = [r for r in short if share(f"traffic|{r['text']}") < 0.5]
    second = [r for r in short if share(f"traffic|{r['text']}") >= 0.5]
    return first, second, long_copies(dev, "dev") + long_messages("practice")


def draw(pool: list[Row], n: int, rng: random.Random) -> list[Row]:
    """``n`` messages, with the labels in the shares of MIX."""
    by_label: dict[str, list[Row]] = defaultdict(list)
    for r in pool:
        by_label[r["label"]].append(r)
    labels = rng.choices(list(MIX), weights=list(MIX.values()), k=n)
    return [rng.choice(by_label[label]) for label in labels]


def week_rows(short: list[Row], long: list[Row], share_long: float, n: int, rng: random.Random) -> list[Row]:
    rows = draw(long, round(n * share_long), rng)
    rows += draw(short, n - len(rows), rng)
    rng.shuffle(rows)
    return rows


class Replay:
    """The assistant with the real router. The same text gives the same decision, so it is asked only once."""

    def __init__(self, run: str) -> None:
        from eval.suite_run import build_router_only_agent

        self.agent = build_router_only_agent("cpu", "v2", run)
        self.done: dict[str, Row] = {}

    async def _ask(self, row: Row) -> Row:
        from agent.user import STAFF

        r = await self.agent.handle(row["text"], None, STAFF)
        action = {"refused": "refuse", "clarify": "clarify"}.get(r.status, r.action)
        return {"query_chars": len(row["text"]), "language": r.language, "route": r.route, "route_confidence": r.route_confidence,
                "route_basis": r.route_basis, "status": "success" if r.status == "answered" else r.status, "right": action == LABEL_ACTION[row["label"]]}

    def __call__(self, rows: list[Row], name: str, start: datetime, days: int = 7) -> list[Row]:
        async def run() -> None:
            for r in rows:
                if r["text"] not in self.done:
                    self.done[r["text"]] = await self._ask(r)

        asyncio.run(run())
        step = timedelta(days=days) / max(1, len(rows))
        return [{**self.done[r["text"]], "request_id": f"{name}-{n:04d}", "ts": (start + n * step).isoformat(timespec="seconds")}
                for n, r in enumerate(rows)]


def write(path: Path, records: list[Row]) -> None:
    """The lines as the assistant would write them. Whether a decision was right is not in them: nobody knows it without labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps({k: r[k] for k in KEEP}, ensure_ascii=False) + "\n" for r in records)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", required=True, help="run folder under results/runs")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    first, second, long = pools()
    rng, replay = random.Random(42), Replay(args.router)
    write(args.out / "reference.jsonl", replay(draw(first, REFERENCE, rng), "reference", START - timedelta(days=14), days=14))
    summary = []
    for week, share_long in WEEKS.items():
        records = replay(week_rows(second, long, share_long, PER_WEEK, rng), f"week{week}", START + timedelta(weeks=week - 1))
        write(args.out / f"week_{week}.jsonl", records)
        summary.append({"week": week, "messages": len(records), "long": share_long,
                        "right": round(sum(r["right"] for r in records) / len(records), 3)})
        print(f"week {week}: {len(records)} messages, {share_long:.0%} long, {summary[-1]['right']:.1%} right", flush=True)
    (args.out / "weeks.json").write_text(json.dumps({"router": args.router, "simulated": True, "weeks": summary}, indent=1) + "\n",
                                         encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
