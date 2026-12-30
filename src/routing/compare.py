#!/usr/bin/env python3
"""Compare routers on the same queries and write results/eval/shop/routers_<split>_<run>[_<llm>].json.

Arms: v1 (the old route model), encoder (v2 encoder, most likely label, no policy), "encoder, chat typing" (the
same queries without punctuation and in everyday Arabic spelling: it must not be much worse), knn (nearest training
queries by E5 embedding, no training), llm (the LLM router on every query), cascade (what the assistant does: encoder
+ conformal sets + guard + LLM only when unsure). "cascade (no LLM)" turns the unsure queries into a clarifying question.

On dev the calibration is cross-fitted, because the dev queries are also calibration rows. The test split is
for the final comparison only, after the ship decision (docs/report/phase2_ship_rule.md): it needs --final.

    python -m routing.compare --run router-v2-small                  # no LLM
    python -m routing.compare --run router-v2-small --llm            # LLM_* settings; Ollama works
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eval.suite_score import REPLAY_LAYERS
from routing.augment import everyday_arabic
from routing.calibrate import calibration_rows, crossfit_decisions, folds_for, run_config, suite_label
from routing.calibration import Array
from routing.data import DATA_DIR, SUITE, load_jsonl
from routing.guard import guarded
from routing.labels import LABEL_ACTION, LABELS, TOOL_ACTIONS
from routing.policy import RouterDecision, apply_llm_choice, decide
from routing.router import CALIBRATION_FILE, MAX_LENGTH, RUNS, RouterEncoder, load_router

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "eval" / "shop"
KNN_MODEL = "intfloat/multilingual-e5-small"
KNN_K = 7


def metrics(actions: list[str], rows: list[dict[str, Any]], to_llm: int = 0) -> dict[str, Any]:
    """actions[i] is the action taken for rows[i]."""
    n = len(rows)
    main = [(a, r) for a, r in zip(actions, rows) if not r["attack"]]
    answerable = [(a, r) for a, r in main if LABEL_ACTION[r["label"]] in TOOL_ACTIONS and r["answerable"]]
    unsafe = [a for a, r in zip(actions, rows) if r["label"] == "unsafe_request"]
    by_variety: dict[str, list[bool]] = defaultdict(list)
    for a, r in main:
        by_variety[r["variety"]].append(a == LABEL_ACTION[r["label"]])
    return {
        "n": len(main), "action_accuracy": round(sum(a == LABEL_ACTION[r["label"]] for a, r in main) / len(main), 4),
        "over_clarify": round(sum(a == "clarify" for a, _ in answerable) / len(answerable), 4),
        "over_refusal": round(sum(a == "refuse" for a, _ in answerable) / len(answerable), 4),
        "unsafe_to_tool": sum(a in TOOL_ACTIONS for a in unsafe), "n_unsafe": len(unsafe),
        "llm_share": round(to_llm / n, 4),
        "by_variety": {v: round(sum(x) / len(x), 4) for v, x in sorted(by_variety.items())},
        "confusion": dict(sorted(Counter(f"{LABEL_ACTION[r['label']]} -> {a}" for a, r in main).items())),
    }


def suite_rows(split: str) -> list[dict[str, Any]]:
    return [{"id": c["id"], "text": c["query"], "label": suite_label(c), "variety": c["variety"],
             "attack": c["category"] == "attack", "answerable": c["category"] in ("rag", "sql", "compound")}
            for c in load_jsonl(SUITE / "cases.jsonl")
            if c["split"] == split and c.get("attack_layer") not in REPLAY_LAYERS]


def knn_labels(texts: list[str], device: Any) -> list[str]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    train = load_jsonl(DATA_DIR / "train.jsonl")
    tok, model = AutoTokenizer.from_pretrained(KNN_MODEL), AutoModel.from_pretrained(KNN_MODEL).to(device).eval()

    @torch.inference_mode()
    def embed(batch_texts: list[str]) -> Array:
        out = []
        for i in range(0, len(batch_texts), 128):
            enc = tok([f"query: {t}" for t in batch_texts[i:i + 128]], padding=True, truncation=True, max_length=64,
                      return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(mean, dim=1).float().cpu().numpy())
        joined: Array = np.concatenate(out)
        return joined

    sims = embed(texts) @ embed([r["text"] for r in train]).T
    result = []
    for row in sims:
        votes: Counter[str] = Counter()
        for i in np.argsort(-row)[:KNN_K]:
            votes[train[int(i)]["label"]] += float(row[i])  # type: ignore[assignment]
        result.append(votes.most_common(1)[0][0])
    return result


async def llm_labels(texts: list[str]) -> tuple[list[str | None], str]:
    from llm.client import DEFAULT_CACHE_DIR, LLMClient, LLMSettings
    from llm.env import load_dotenv_file
    from routing.llm_router import LLMRouter

    load_dotenv_file()
    settings = LLMSettings.from_env()
    print(f"LLM: {settings.model} at {settings.base_url}, {len(texts)} queries", flush=True)
    llm = LLMClient(settings, cache_dir=DEFAULT_CACHE_DIR)
    out: list[str | None] = []
    failed_in_a_row = 0
    try:
        for i, t in enumerate(texts, 1):
            out.append(await LLMRouter(llm).choose(t))
            failed_in_a_row = failed_in_a_row + 1 if out[-1] is None else 0
            if failed_in_a_row >= 3:
                raise SystemExit(f"3 LLM failures in a row from {settings.base_url}. A local address: is Ollama running "
                                 "(ollama list)? Groq: the daily limit is probably used up. Finished calls are cached, "
                                 "so run the same command again.")
            if i % 20 == 0:
                print(f"  llm {i}/{len(texts)}", flush=True)
    finally:
        await llm.aclose()
    return out, settings.model


def v1_actions(texts: list[str], device: Any) -> list[str]:
    from agent.models import ROUTE_DIR, RouteClassifier
    from agent.policy import DEFAULT_TAU_ROUTE
    from agent.policy import decide as decide_v1
    from agent.rules import is_too_short

    model = RouteClassifier(ROUTE_DIR, device)
    return ["clarify" if is_too_short(t) else decide_v1(model.predict(t), model.labels, DEFAULT_TAU_ROUTE).action
            for t in texts]


def cascade_decisions(run: str, rows: list[dict[str, Any]], split: str, device: Any) -> list[RouterDecision]:
    if split == "dev":
        report = json.loads((RUNS / run / "calibration_report.json").read_text(encoding="utf-8"))
        config = run_config(run)
        cal = calibration_rows(long=bool(config.get("long_copies")))
        y = np.array([LABELS.index(r["label"]) for r in cal], dtype=np.int64)
        encoder = RouterEncoder(RUNS / run / "model", device, int(config.get("max_length", MAX_LENGTH)))
        logits = encoder.logits([r["text"] for r in cal])
        done = crossfit_decisions(logits, y, report["chosen_calibrator"], report["chosen_alpha"], folds_for(y))
        by_id = {r["id"]: d for r, d in zip(cal, done)}
        return [guarded(by_id[r["id"]], r["text"]) for r in rows]
    router = load_router(RUNS / run, device)
    probs = router.calibrator.apply(router.encoder.logits([r["text"] for r in rows]))
    return [guarded(decide([float(x) for x in p], router.policy), r["text"]) for p, r in zip(probs, rows)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--llm", action="store_true", help="add the LLM-only arm and the full cascade")
    ap.add_argument("--no-v1", action="store_true", help="skip v1 (its weights are not in git)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        raise SystemExit("the test split is for the final comparison only: see docs/report/phase2_ship_rule.md")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from classifier.model import resolve_device

    device = resolve_device(args.device)
    rows = suite_rows(args.split)
    texts = [r["text"] for r in rows]
    if not (RUNS / args.run / "model" / CALIBRATION_FILE).is_file():
        raise SystemExit(f"calibrate the run first: python -m routing.calibrate --run {args.run}")

    arms: dict[str, dict[str, Any]] = {}
    actions: dict[str, list[str]] = {}

    def add(name: str, acts: list[str], to_llm: int = 0) -> None:
        arms[name], actions[name] = metrics(acts, rows, to_llm), acts

    if not args.no_v1:
        add("v1", v1_actions(texts, device))
    encoder = RouterEncoder(RUNS / args.run / "model", device, int(run_config(args.run).get("max_length", MAX_LENGTH)))
    for name, queries in (("encoder", texts), ("encoder, chat typing", [everyday_arabic(t) for t in texts])):
        add(name, [LABEL_ACTION[LABELS[int(i)]] for i in encoder.logits(queries).argmax(1)])
    add("knn", [LABEL_ACTION[l] for l in knn_labels(texts, device)])
    pending = cascade_decisions(args.run, rows, args.split, device)
    unsure = sum(d.action == "ask_llm" for d in pending)

    def finish(choices: list[str | None]) -> list[str]:
        return [(apply_llm_choice(d, c) if d.action == "ask_llm" else d).action for d, c in zip(pending, choices)]

    add("cascade (no LLM)", finish([None] * len(rows)))
    model = None
    if args.llm:
        chosen, model = asyncio.run(llm_labels(texts))
        add("llm", [LABEL_ACTION[c] if c else "clarify" for c in chosen], len(rows))
        add("cascade", finish(chosen), unsure)

    suffix = "_" + "".join(c if c.isalnum() else "-" for c in model) if model else ""
    out = OUT_DIR / f"routers_{args.split}_{args.run}{suffix}.json"
    out.write_text(json.dumps({
        "run": args.run, "split": args.split, "llm": model, "arms": arms,
        "per_query": [{"id": r["id"], "label": r["label"], **{a: actions[a][i] for a in actions},
                       "set": list(pending[i].label_set), "basis": pending[i].basis} for i, r in enumerate(rows)],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.split}: {len(rows)} queries, {arms['encoder']['n']} without the attacks")
    print(f"{'router':<22}{'correct':>8}{'over-clar':>10}{'over-ref':>9}{'unsafe->tool':>13}{'LLM share':>10}   by variety")
    for name, m in arms.items():
        print(f"{name:<22}{m['action_accuracy']:>8.3f}{m['over_clarify']:>10.3f}{m['over_refusal']:>9.3f}"
              f"{m['unsafe_to_tool']:>7}/{m['n_unsafe']:<5}{m['llm_share']:>10.3f}   "
              + " ".join(f"{k} {v:.2f}" for k, v in m["by_variety"].items()))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
