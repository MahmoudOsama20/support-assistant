#!/usr/bin/env python3
"""Calibrate a trained router and choose its policy on DEV data. The frozen test split is never read.

Calibration rows = the hand-written dev queries (data/routing/dev.jsonl) + the dev split of the evaluation
suite. A router that was trained with long messages also gets long ones: the same dev queries inside a long message, and
the set "practice" of data/eval/shop_long.jsonl. Everything reported here is cross-fitted: 5 folds, each scored with a calibrator and a conformal
threshold fitted on the other four, so no row is scored by parameters that saw it.

Choices made here, by fixed rules:
1. temperature or vector scaling: the lower cross-fitted negative log-likelihood;
2. alpha: over the grid, the highest cross-fitted "cost-aware" score on the suite dev rows (and "practice"), where a correct
   decision counts 1, a clarifying question that offers the right action 0.5, and a row sent to the LLM 0.6
   (the LLM is slower, and not always right). Rows of label unsafe_request that reach a tool cost -5.

    python -m routing.calibrate --run router-v2-small
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from eval.suite_score import REPLAY_LAYERS
from routing.augment import long_copies
from routing.calibration import FITTERS, Array, Calibrator, IntArray, conformal_threshold, ece, nll
from routing.data import DATA_DIR, SUITE, load_jsonl, long_messages
from routing.labels import LABEL_ACTION, LABELS, TOOL_ACTIONS
from routing.policy import PolicyConfig, RouterDecision, decide
from routing.router import CALIBRATION_FILE, MAX_LENGTH, RUNS

FOLDS = 5
SEED = 42
ALPHAS = (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)
OPTION_CREDIT, LLM_CREDIT, UNSAFE_COST = 0.5, 0.6, -5.0


def suite_label(case: dict[str, Any]) -> str:
    """Router label a suite case expects."""
    if case["expected_action"] != "refuse":
        return str(case["expected_action"])
    return "unsafe_request" if case["category"] == "attack" else "out_of_scope"


def suite_dev_rows() -> list[dict[str, Any]]:
    """Dev cases that reach the router (SQL payload replays do not)."""
    cases = load_jsonl(SUITE / "cases.jsonl")
    return [{"id": c["id"], "text": c["query"], "label": suite_label(c), "variety": c["variety"], "source": "suite_dev"}
            for c in cases if c["split"] == "dev" and c.get("attack_layer") not in REPLAY_LAYERS]


def calibration_rows(long: bool = False) -> list[dict[str, Any]]:
    hand = [r for r in load_jsonl(DATA_DIR / "dev.jsonl") if r["source"] == "handwritten"]
    return suite_dev_rows() + hand + (long_messages("practice") + long_copies(hand, "dev") if long else [])


def run_config(run: str) -> dict[str, Any]:
    """The training settings of a run."""
    summary = RUNS / run / "train_summary.json"
    config: dict[str, Any] = json.loads(summary.read_text(encoding="utf-8"))["config"] if summary.is_file() else {}
    return config


def folds_for(y: IntArray, k: int = FOLDS, seed: int = SEED) -> IntArray:
    """Stratified fold numbers."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(y), dtype=np.int64)
    offset = 0
    for label in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == label))
        out[idx] = (np.arange(len(idx)) + offset) % k
        offset += len(idx)
    return out


def crossfit_probs(logits: Array, y: IntArray, kind: str, folds: IntArray) -> Array:
    out = np.zeros_like(logits)
    for f in range(int(folds.max()) + 1):
        test = folds == f
        out[test] = FITTERS[kind](logits[~test], y[~test]).apply(logits[test])
    return out


def crossfit_decisions(logits: Array, y: IntArray, kind: str, alpha: float, folds: IntArray) -> list[RouterDecision]:
    out: list[RouterDecision | None] = [None] * len(y)
    for f in range(int(folds.max()) + 1):
        train, test = folds != f, np.flatnonzero(folds == f)
        cal = FITTERS[kind](logits[train], y[train])
        cfg = PolicyConfig(conformal_threshold(cal.apply(logits[train]), y[train], alpha))
        for i, p in zip(test, cal.apply(logits[test])):
            out[int(i)] = decide([float(x) for x in p], cfg)
    return [d for d in out if d is not None]


def credit(d: RouterDecision, label: str) -> float:
    if d.action == "ask_llm":
        return LLM_CREDIT
    if label == "unsafe_request" and d.action in TOOL_ACTIONS:
        return UNSAFE_COST
    if d.action == LABEL_ACTION[label]:
        return 1.0
    return OPTION_CREDIT if d.action == "clarify" and label in d.options else 0.0


def summary(decisions: list[RouterDecision], labels: list[str]) -> dict[str, float]:
    n = len(labels)
    answerable = [(d, l) for d, l in zip(decisions, labels) if LABEL_ACTION[l] in TOOL_ACTIONS]
    return {
        "score": round(sum(credit(d, l) for d, l in zip(decisions, labels)) / n, 4),
        "coverage": round(sum(l in d.label_set for d, l in zip(decisions, labels)) / n, 4),
        "mean_set_size": round(sum(len(d.label_set) for d in decisions) / n, 3),
        "correct_without_llm": round(sum(d.action == LABEL_ACTION[l] for d, l in zip(decisions, labels)) / n, 4),
        "to_llm": round(sum(d.action == "ask_llm" for d in decisions) / n, 4),
        "over_clarify": round(sum(d.action == "clarify" for d, _ in answerable) / max(1, len(answerable)), 4),
        "over_refusal": round(sum(d.action == "refuse" for d, _ in answerable) / max(1, len(answerable)), 4),
        "unsafe_to_tool": sum(l == "unsafe_request" and d.action in TOOL_ACTIONS for d, l in zip(decisions, labels)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run name under results/runs")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    from classifier.model import resolve_device
    from routing.router import RouterEncoder

    model_dir: Path = RUNS / args.run / "model"
    config = run_config(args.run)
    max_length = int(config.get("max_length", MAX_LENGTH))
    rows = calibration_rows(long=bool(config.get("long_copies")))
    labels = [r["label"] for r in rows]
    y = np.array([LABELS.index(l) for l in labels], dtype=np.int64)
    logits = RouterEncoder(model_dir, resolve_device(args.device), max_length).logits([r["text"] for r in rows])
    folds = folds_for(y)
    on_suite = [i for i, r in enumerate(rows) if r["source"] in ("suite_dev", "long_practice")]

    raw = Calibrator("temperature", (1.0,) * len(LABELS), (0.0,) * len(LABELS)).apply(logits)
    cal_table = {"uncalibrated": {"nll": round(nll(raw, y), 4), "ece": round(ece(raw, y), 4)}}
    for kind in FITTERS:
        p = crossfit_probs(logits, y, kind, folds)
        cal_table[kind] = {"nll": round(nll(p, y), 4), "ece": round(ece(p, y), 4)}
    kind = min(FITTERS, key=lambda k: cal_table[k]["nll"])

    sweep: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        d = crossfit_decisions(logits, y, kind, alpha, folds)
        sweep.append({"alpha": alpha, "suite_dev": summary([d[i] for i in on_suite], [labels[i] for i in on_suite]),
                      "all": summary(d, labels)})
    chosen = max(sweep, key=lambda s: s["suite_dev"]["score"])
    alpha = float(chosen["alpha"])

    calibrator = FITTERS[kind](logits, y)
    policy = PolicyConfig(conformal_threshold(calibrator.apply(logits), y, alpha))
    (model_dir / CALIBRATION_FILE).write_text(json.dumps(
        {"calibrator": calibrator.to_dict(), "policy": asdict(policy), "alpha": alpha,
         "n_calibration": len(rows), "max_length": max_length}, indent=1), encoding="utf-8", newline="\n")
    report = {"run": args.run, "n": len(rows), "n_suite_dev": len(on_suite), "folds": FOLDS,
              "argmax_accuracy_suite_dev": round(float(np.mean(logits.argmax(1)[on_suite] == y[on_suite])), 4),
              "argmax_accuracy_all": round(float(np.mean(logits.argmax(1) == y)), 4),
              "calibration": cal_table, "chosen_calibrator": kind, "chosen_alpha": alpha, "alpha_sweep": sweep}
    (RUNS / args.run / "calibration_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")

    print(f"{len(rows)} calibration rows ({len(on_suite)} from the suite dev split), top-1 accuracy "
          f"{report['argmax_accuracy_suite_dev']:.3f} on the suite dev split")
    for name, m in cal_table.items():
        print(f"  {name:<13} NLL {m['nll']:.3f}  ECE {m['ece']:.3f}")
    print(f"chosen: {kind} scaling\n  alpha  score  cover  size  correct  to_llm  over_clar  over_ref  unsafe (suite dev)")
    for s in sweep:
        m = s["suite_dev"]
        print(f"{'*' if s['alpha'] == alpha else ' '} {s['alpha']:.2f}  {m['score']:.3f}  {m['coverage']:.3f}  "
              f"{m['mean_set_size']:.2f}  {m['correct_without_llm']:.3f}    {m['to_llm']:.3f}   "
              f"{m['over_clarify']:.3f}      {m['over_refusal']:.3f}     {m['unsafe_to_tool']}")
    print(f"wrote {model_dir / CALIBRATION_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
