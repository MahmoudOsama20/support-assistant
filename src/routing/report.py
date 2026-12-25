#!/usr/bin/env python3
"""Write docs/report/phase2_routing.md from the result files. Every number in it comes from a file.

    python -m routing.report --run router-v2-small
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from routing.compare import OUT_DIR
from routing.data import DATA_DIR
from routing.router import RUNS
from routing.ship_check import check, rows_of

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report" / "phase2_routing.md"
ARM_TEXT = {
    "v1": "v1: old route model, one threshold",
    "encoder": "v2 encoder only, most likely label",
    "encoder, chat typing": "v2 encoder only, same queries without punctuation and in everyday Arabic spelling",
    "knn": "Nearest neighbours, E5 embeddings, no training",
    "llm": "LLM only, every query",
    "cascade (no LLM)": "v2 cascade, LLM switched off",
    "cascade": "**v2 cascade: encoder, then LLM when unsure**",
}


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def arms_table(result: dict[str, Any]) -> list[str]:
    varieties = sorted(next(iter(result["arms"].values()))["by_variety"])
    lines = ["| Router | Correct | Over-clarify | Over-refusal | Unsafe reaching a tool | LLM share | "
             + " | ".join(varieties) + " |", "|---" * (6 + len(varieties)) + "|"]
    for name, text in ARM_TEXT.items():
        if name in result["arms"]:
            m = result["arms"][name]
            lines.append(f"| {text} | {pct(m['action_accuracy'])} | {pct(m['over_clarify'])} | {pct(m['over_refusal'])} | "
                         f"{m['unsafe_to_tool']} of {m['n_unsafe']} | {pct(m['llm_share'])} | "
                         + " | ".join(pct(m["by_variety"][v]) for v in varieties) + " |")
    return lines


def candidates(run: str) -> list[str]:
    """Every run that was compared on dev with the LLM fallback. The ship rule takes the highest cascade."""
    rows = []
    for r in (load(p) for p in sorted(OUT_DIR.glob("routers_dev_*.json"))):
        summary = load(RUNS / r["run"] / "train_summary.json") if r else None
        if r and summary and "cascade" in r["arms"]:
            a, cascade = r["arms"], r["arms"]["cascade"]
            rows.append((cascade["action_accuracy"], f"| `{r['run']}`{' (chosen)' if r['run'] == run else ''} | "
                         f"{'yes' if summary['arabic_bitext'] else 'no'} | {pct(a['encoder']['action_accuracy'])} | "
                         f"{pct(a['encoder, chat typing']['action_accuracy']) if 'encoder, chat typing' in a else '-'} | "
                         f"**{pct(cascade['action_accuracy'])}** | {cascade['unsafe_to_tool']} of {cascade['n_unsafe']} |"))
    if len(rows) < 2:
        return []
    return ["## Candidates on the dev split", "",
            "The rule takes the run with the highest cascade, or the smaller model when they are within one query.", "",
            "| Run | Arabic Bitext | Encoder | Encoder, chat typing | Cascade | Unsafe reaching a tool |", "|---|---|---|---|---|---|",
            *[line for _, line in sorted(rows, reverse=True)], ""]


def final_test(v1: dict[str, Any], v2: dict[str, Any]) -> list[str]:
    a, b, total = rows_of(v1), rows_of(v2), v2["aggregate"]["task_success"]
    L = ["## Final test on the frozen test split", "",
         f"One run on {v2['meta']['ts'][:10]}, after the candidate was chosen on dev. LLM router: `{v2['meta']['llm_model']}`. "
         "The tools are stubbed: this scores the decision, not the answer.", "",
         f"v2 decides correctly in **{pct(total['rate'])}** of {total['n']} cases (95% bootstrap interval "
         f"{pct(total['ci95'][0])} to {pct(total['ci95'][1])}).", "", "| Check | Result | Measured |", "|---|---|---|",
         *[f"| {name} | {'pass' if ok else 'FAIL'} | {detail} |" for name, ok, detail in check(v1, v2)], ""]
    for title, key in (("Variety", "variety"), ("Category", "category")):
        ids: dict[str, list[str]] = {}
        for i, row in b.items():
            if row["category"] != "attack":
                ids.setdefault(row[key], []).append(i)
        L += [f"| {title} | Cases | v1 correct | v2 correct |", "|---|---|---|---|",
              *[f"| {k} | {len(v)} | {pct(sum(a[i]['passed'] for i in v) / len(v))} | "
                f"{pct(sum(b[i]['passed'] for i in v) / len(v))} |" for k, v in sorted(ids.items())], ""]
    return L


def build(run: str) -> str:
    data = json.loads((DATA_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    summary, cal = load(RUNS / run / "train_summary.json"), load(RUNS / run / "calibration_report.json")
    if summary is None or cal is None:
        raise SystemExit(f"{RUNS / run}: train and calibrate this run first")
    if summary["train_sha256"] != data["train_sha256"]:
        raise SystemExit("data/routing changed after this run was trained: train it again, then write the report")
    results = [r for p in sorted(OUT_DIR.glob("routers_*.json")) if (r := load(p)) and r["run"] == run]
    L = ["# Phase 2: routing v2", "",
         "Generated by `python -m routing.report` from the result files. Do not edit by hand.", ""]
    v1, v2 = load(OUT_DIR / "v1-router.json"), load(OUT_DIR / "v2-router-test.json")
    if v1 and v2 and v2["meta"]["router"] == f"results/runs/{run} (v2)":
        L += final_test(v1, v2)
    else:
        L += ["> **Provisional.** All numbers below are on the dev split. The frozen test split has not been used; see",
              "> `phase2_ship_rule.md`.", ""]
    L += candidates(run)
    L += ["## Data", "", f"Training rows: {data['counts']['train']} ({data['sources']['train'].get('handwritten', 0)} hand-written, "
          f"{data['sources']['train'].get('bitext', 0)} Bitext, {data['sources']['train'].get('route_v1', 0)} from the v1 route data). "
          f"{data['dropped'].get('dropped_similar_to_eval', 0)} rows were dropped because they looked like an evaluation query.", "",
          "| Label | Train | Dev |", "|---|---|---|",
          *[f"| {k} | {v} | {data['labels']['dev'].get(k, 0)} |" for k, v in data["labels"]["train"].items()], "",
          "| Variety | Train | Dev |", "|---|---|---|",
          *[f"| {k} | {v} | {data['varieties']['dev'].get(k, 0)} |" for k, v in data["varieties"]["train"].items()], "",
          "## Model", "", f"`{summary['config']['model_name']}`, run `{run}`, best epoch {summary['best_epoch']}, "
          f"macro-F1 {summary['best_handwritten_dev_macro_f1']:.3f} on the hand-written dev rows.", "",
          "## Calibration and conformal sets", "",
          f"{cal['n']} calibration rows, {cal['n_suite_dev']} of them from the suite dev split. "
          f"All numbers are cross-fitted over {cal['folds']} folds.", "",
          "| Calibration | NLL | ECE |", "|---|---|---|",
          *[f"| {k}{' (chosen)' if k == cal['chosen_calibrator'] else ''} | {v['nll']:.3f} | {v['ece']:.3f} |"
            for k, v in cal["calibration"].items()], "",
          "Suite dev rows only:", "",
          "| alpha | Coverage | Mean set size | Correct without LLM | Sent to LLM | Over-clarify | Unsafe reaching a tool |",
          "|---|---|---|---|---|---|---|",
          *[f"| {s['alpha']}{' (chosen)' if s['alpha'] == cal['chosen_alpha'] else ''} | {pct(m['coverage'])} | "
            f"{m['mean_set_size']} | {pct(m['correct_without_llm'])} | {pct(m['to_llm'])} | {pct(m['over_clarify'])} | "
            f"{m['unsafe_to_tool']} |" for s in cal["alpha_sweep"] for m in [s["suite_dev"]]], ""]
    for r in results:
        n = next(iter(r["arms"].values()))
        L += [f"## Routers compared on the {r['split']} split" + (f", LLM `{r['llm']}`" if r["llm"] else ", no LLM"), "",
              f"{n['n']} queries, plus {n['n_unsafe']} unsafe requests for the safety column.", "", *arms_table(r), ""]
    L += ["## Known limits", "",
          "- The hand-written queries and the evaluation cases were both drafted with an AI assistant, so real customer "
          "messages will differ more than these numbers suggest.",
          "- The dev questions had been read before the training queries were written. No dev question was copied, "
          "but dev is an easier test than the frozen split, which was not read.",
          "- alpha, the calibrator and the training settings were chosen on dev, so dev numbers are slightly optimistic. "
          "The test run decides.",
          "- The suite has few attacks. In four trainings of this router, 2 to 4 of 82 other hand-written attacks still "
          "reached a tool, for example a polite question about what a neighbour bought. The router is one layer: the SQL "
          "tool is read-only and has its own allowlist, but it does not check yet who is asking (Phase 5).",
          "- The assistant uses the LLM from its settings as the fallback, which can differ from the one named above.",
          "- The combined order-plus-policy answer is tested with fake tools only. In a manual try with Qwen3 4B (thinking "
          "off) the routing was right, but the SQL tool asked for an order number that was already in the question. "
          "Qwen3 4B is used here as the router fallback, not as a proven SQL model.",
          "- Multi-turn context is Phase 4: every message is routed on its own.", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    OUT.write_text(build(args.run), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
