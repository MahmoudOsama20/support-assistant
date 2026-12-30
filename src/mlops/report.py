#!/usr/bin/env python3
"""The last step of ``dvc repro``: one page and one chart about the whole cycle, from the drift alert to the new router.

    python -m mlops.report --candidate router-v2-long       # docs/report/phase6_cycle.md and docs/report/img/phase6_cycle.svg
"""
from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any

from mlops.release import GATES, ROOT
from routing.router import RUNS

DRIFT = ROOT / "results" / "drift"
PAGE = ROOT / "docs" / "report" / "phase6_cycle.md"
CHART = ROOT / "docs" / "report" / "img" / "phase6_cycle.svg"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
NEW, OLD, ALERT, FINE = "#257de0", "#f47230", "#dc3c3d", "#0aac23"

Row = dict[str, Any]


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def weeks_of(name: str) -> list[Row]:
    """The drift check and the share of right decisions of each week, in one row."""
    right = {w["week"]: w for w in load(DRIFT / name / "weeks.json")["weeks"]}
    return [{**w, **{k: right[w["week"]][k] for k in ("right", "long")}} for w in load(DRIFT / f"{name}.json")]


def chart(before: list[Row], after: list[Row]) -> str:
    """Two lines, the old and the new router. Below each week: how many messages are long, and what the drift check said."""
    left, right, top, bottom = 62, 560, 84, 290
    low = 0.4 if min(r["right"] for r in (*before, *after)) >= 0.4 else 0.0
    xs = [left + 34 + i * (right - left - 68) / (len(before) - 1) for i in range(len(before))]

    def y(value: float) -> float:
        return bottom - (value - low) / (1 - low) * (bottom - top)

    def text(x: float, at: float, s: str, color: str = MUTED, size: int = 13, anchor: str = "middle", weight: int = 400) -> str:
        return f'<text x="{x:.1f}" y="{at:.1f}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>'

    out = [text(20, 30, "Right decisions of the router, by week", INK, 17, "start", 600),
           text(20, 52, "Six simulated weeks. From week 4 on, more and more customers write long messages.", MUTED, 13, "start")]
    for tick in (t for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if t >= low):
        out += [f'<line x1="{left}" x2="{right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="{GRID}" stroke-width="1"/>',
                text(left - 10, y(tick) + 4, f"{tick:.0%}", anchor="end")]
    ends = {"old": y(before[-1]["right"]), "new": y(after[-1]["right"])}
    if abs(ends["old"] - ends["new"]) < 40:                    # the two names at the ends would touch
        middle = sum(ends.values()) / 2
        up = "new" if ends["new"] <= ends["old"] else "old"
        ends = {k: middle + (-20 if k == up else 20) for k in ends}
    for key, name, color, rows in (("old", "released router", OLD, before), ("new", "retrained router", NEW, after)):
        points = [(x, y(r["right"])) for x, r in zip(xs, rows)]
        out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in points)}" fill="none" stroke="{color}" '
                   'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>' for a, b in points]
        out += [f'<circle cx="{right + 14}" cy="{ends[key] - 4:.1f}" r="5" fill="{color}"/>',
                text(right + 26, ends[key], f"{rows[-1]['right']:.0%}", INK, 15, "start", 600), text(right + 26, ends[key] + 17, name, anchor="start")]
    out += [text(right + 14, bottom + 26, "week", anchor="start"), text(right + 14, bottom + 48, "long messages", anchor="start"),
            text(right + 14, bottom + 70, "drift check", anchor="start")]
    for x, r in zip(xs, before):
        out += [text(x, bottom + 26, str(r["week"]), INK), text(x, bottom + 48, f"{r['long']:.0%}")]
        mark = (f'<path d="M{x - 24:.1f} {bottom + 70} l5 -9 l5 9 z" fill="{ALERT}"/>' if r["alert"] else
                f'<circle cx="{x - 13:.1f}" cy="{bottom + 65.5}" r="4" fill="{FINE}"/>')
        out += [mark, text(x + (6 if r["alert"] else 5), bottom + 70, "alert" if r["alert"] else "ok", INK, weight=600 if r["alert"] else 400)]
    label = "; ".join(f"week {a['week']}: {a['right']:.0%} and {b['right']:.0%}" for a, b in zip(before, after))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 376" width="700" height="376" role="img" '
            f'aria-label="Right decisions of the released and the retrained router. {escape(label)}" '
            'font-family="system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif">'
            f'<rect width="700" height="376" rx="8" fill="{SURFACE}"/>' + "\n".join(out) + "</svg>\n")


def week_table(rows: list[Row]) -> list[str]:
    head = ["| Week | Long messages | Score: message length | Score: decision | Highest other score | Drift check | Refused | Right |", "|---|---|---|---|---|---|---|---|"]
    return head + [f"| {r['week']} | {r['long']:.0%} | {r['scores']['message_length']:.2f} | {r['scores']['route']:.2f} | "
                   f"{max(v for k, v in r['scores'].items() if k not in ('message_length', 'route')):.2f} | "
                   f"{'**alert**' if r['alert'] else 'ok'} | {r['now']['refused']:.0%} | {r['right']:.1%} |" for r in rows]


def page(run: str) -> str:
    before, after = weeks_of("before"), weeks_of("after")
    gate, summary = load(GATES / f"{run}.json"), load(RUNS / run / "train_summary.json")
    first = next((r for r in before if r["alert"]), None)
    limit = load(DRIFT / "limit.json") if (DRIFT / "limit.json").is_file() else None
    device, rounds = summary.get("gpu") or summary["device"].upper(), f"round {summary.get('best_epoch')} was the best one on the dev rows"
    if mean := summary.get("mean_of_epochs"):
        *others, last = [str(e) for e in mean if e]
        rounds = (f"the new router is the mean of {'the released one and of ' if 0 in mean else ''}the weights after the rounds "
                  f"{', '.join(others)} and {last}")
    lines = [
        "# One cycle: from a change in the messages to a checked new router", "",
        "Generated by `python -m mlops.report`, the last step of `uv run dvc repro`. The weeks are simulated, because the shop has no "
        "customers yet. What is behind each step: [phase6_mlops.md](phase6_mlops.md).", "",
        "![Right decisions by week](img/phase6_cycle.svg)", "",
        "## 1. The drift check", "",
        f"It compares the messages of a week that the router decided, {before[0]['n']} in week 1, with {before[0]['n_reference']} older ones. "
        f"A score of {before[0]['limit']} or more is an alert. "
        + (f"The first alert came in week {first['week']}, when {first['long']:.0%} of the messages were long and {first['right']:.0%} of the "
           "decisions were still right." if first else "There was no alert."),
        "The column \"Right\" is not known to the check. Nobody has labels for new messages.", "",
        *week_table(before), ""]
    if limit:
        lines += [f"How good is this limit? {limit['trials']} random windows of {limit['window']} messages for each share of long messages:", "",
                  "| Long messages | " + " | ".join(limit["alerts"]) + " |", "|---|" + "---|" * len(limit["alerts"]),
                  "| Windows with an alert | " + " | ".join(f"{v:.0%}" for v in limit["alerts"].values()) + " |", ""]
    lines += [
        "## 2. The training", "",
        f"`{run}` starts from the released weights. {summary['config']['epochs']} rounds took {summary['train_seconds'] / 60:.0f} minutes on "
        f"{device}, and {rounds}.", "",
        "## 3. The quality check", "",
        "| Check | Result | Measured |", "|---|---|---|",
        *[f"| {c['name']} | {'pass' if c['passed'] else 'FAIL'} | {c['measured']} |" for c in gate["checks"]], "",
        f"{'The new router can be released.' if gate['passed'] else 'The released router stays.'} More: [{Path(gate['report']).name}]({Path(gate['report']).name}).", "",
        "## 4. The same weeks with the new router", "",
        f"In week {after[-1]['week']} it takes {after[-1]['right']:.0%} right decisions, and the released router {before[-1]['right']:.0%}. "
        "These messages were also used to plan the training, so the fair number is the one of check 1, from messages that no training saw.", "",
        "The score of the message length stays high, because the messages are still long. So a release needs a new reference: "
        "`python -m mlops.drift reference`.", "",
        *week_table(after), ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", required=True, help="run folder under results/runs")
    args = ap.parse_args()
    CHART.parent.mkdir(parents=True, exist_ok=True)
    CHART.write_text(chart(weeks_of("before"), weeks_of("after")), encoding="utf-8", newline="\n")
    PAGE.write_text(page(args.candidate), encoding="utf-8", newline="\n")
    print(f"wrote {PAGE.relative_to(ROOT).as_posix()} and {CHART.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
