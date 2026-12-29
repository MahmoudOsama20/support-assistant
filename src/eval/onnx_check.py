#!/usr/bin/env python3
"""Are the 8-bit search models as good as the full ones? (no LLM, no tokens) Rule: docs/report/phase6_onnx_rule.md

    python -m eval.onnx_check run full        # answers of one arm: results/eval/shop/search_<arm>.json
    python -m eval.onnx_check run onnx
    python -m eval.onnx_check time full       # 20 questions, one at a time, nothing else running
    python -m eval.onnx_check time onnx
    python -m eval.onnx_check report          # applies the rule
    python -m eval.onnx_check pc              # only the time of both on this PC, 2 minutes; writes nothing

Dev and practice questions only: the test split is never read into the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

from eval.rewrite_check import PRACTICE, dev_items
from eval.suite_build import OUT_DIR as SUITE_DIR
from eval.suite_run import RESULTS_DIR, load_jsonl, spread

ARMS = ("full", "onnx")


def build(arm: str) -> Any:
    from domains import get_domain
    from rag.bm25 import BM25Index
    from rag.chunking import load_chunks
    from rag.dense import DenseIndex
    from rag.dialect import to_search_query
    from rag.retriever import HybridRetriever, load_search_models

    pack = get_domain("shop")
    chunks = load_chunks(pack.kb_dir)
    encoder, reranker = load_search_models("cpu", arm)
    index = DenseIndex(chunks, encoder, cache_path=pack.dense_cache.with_name(f"check_{arm}.npz"))
    return HybridRetriever(BM25Index(chunks), index, reranker, fetch_k=20, rerank_top=20, rewrite=to_search_query)


def questions() -> dict[str, list[dict[str, Any]]]:
    return {"dev": dev_items(load_jsonl(SUITE_DIR / "cases.jsonl")), "practice": load_jsonl(PRACTICE)}


def run(arm: str) -> dict[str, list[dict[str, Any]]]:
    from rag.context import CONTEXT_FETCH, build_context

    retriever, out = build(arm), {}
    for name, items in questions().items():
        rows = []
        for item in items:
            ctx = build_context(retriever.retrieve(item["query"], CONTEXT_FETCH).final, item["query"])
            rows.append({"id": item["id"], "variety": item["variety"], "answerable": bool(item["gold"]), "gate": ctx.gate_value,
                         "passed": ctx.passed, "found": ctx.passed and any(c.doc_id in item["gold"] for c in ctx.chunks)})
        out[name] = rows
    return out


def timing(arm: str, n: int = 20) -> dict[str, Any]:
    retriever = build(arm)
    texts = [x["query"] for x in spread(questions()["dev"], n)]
    for text in texts[:2]:
        retriever.retrieve(text, 6)
    ms = []
    for text in texts:
        t = time.perf_counter()
        retriever.retrieve(text, 6)
        ms.append((time.perf_counter() - t) * 1000)
    return {"n": n, "median_ms": round(median(ms), 1), "max_ms": round(max(ms), 1)}


def verdict(full: dict[str, Any], onnx: dict[str, Any]) -> dict[str, Any]:
    """The four checks of the rule. ``full`` and ``onnx`` have dev, practice and time."""
    def found(arm: dict[str, Any], name: str) -> int:
        return sum(r["found"] for r in arm[name])

    def wrongly_passed(arm: dict[str, Any]) -> int:
        return sum(r["passed"] and not r["answerable"] for name in ("dev", "practice") for r in arm[name])

    pairs = {"dev": (found(full, "dev"), found(onnx, "dev"), 1), "practice": (found(full, "practice"), found(onnx, "practice"), 3)}
    checks = {f"{name}: found, at most {limit} fewer": {"full": a, "onnx": b, "ok": b >= a - limit}
              for name, (a, b, limit) in pairs.items()}
    a, b = wrongly_passed(full), wrongly_passed(onnx)
    checks["unanswerable that pass the gate, not more"] = {"full": a, "onnx": b, "ok": b <= a}
    a, b = full["time"]["median_ms"], onnx["time"]["median_ms"]
    checks["median ms of a search, at most two thirds"] = {"full": a, "onnx": b, "ok": b <= a * 2 / 3}
    return {"checks": checks, "ship": all(c["ok"] for c in checks.values())}


def path(arm: str) -> Path:
    return RESULTS_DIR / f"search_{arm}.json"


def load(arm: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path(arm).read_text(encoding="utf-8")) if path(arm).is_file() else {}
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["run", "time", "report", "pc"])
    p.add_argument("arm", nargs="?", choices=ARMS)
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.what == "report":
        result = verdict(load("full"), load("onnx"))
        for name, c in result["checks"].items():
            print(f"{'ok  ' if c['ok'] else 'FAIL'} {name}: {c['full']} -> {c['onnx']}")
        print("SHIP" if result["ship"] else "KEEP THE FULL MODELS")
        return
    if args.what == "pc":
        for arm in ARMS:
            print(f"{arm}: {timing(arm, 10)}", flush=True)
        return
    if args.arm is None:
        p.error("name the arm: full or onnx")
    data = {**load(args.arm), **(run(args.arm) if args.what == "run" else {"time": timing(args.arm)})}
    path(args.arm).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path(args.arm)}", data.get("time", ""))


if __name__ == "__main__":
    main()
