#!/usr/bin/env python3
"""Does the search find an answer, with and without the rewrite of Egyptian and Arabizi words? (no LLM, no tokens)

For every question: search, then the evidence gate, exactly as the RAG tool does it. An answerable question is
"found" when the gate lets it through and a gold document is in the context. An unanswerable question should be
stopped by the gate; when it is not, the LLM still has to say that the passages do not answer it.

    python -m eval.rewrite_check               # the dev split of the shop suite, about 7 minutes on a CPU
    python -m eval.rewrite_check --practice    # also the 175 practice questions, about 20 minutes more

Only dev data: the test split is never read into the numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eval.suite_build import OUT_DIR as SUITE_DIR
from eval.suite_run import RESULTS_DIR, load_jsonl

ROOT = Path(__file__).resolve().parents[2]
PRACTICE = ROOT / "data" / "eval" / "shop_search_practice.jsonl"
VARIETIES = ("en", "msa", "egy", "arabizi", "mixed")


def dev_items(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dev questions that the knowledge base answers, and dev questions that it cannot answer."""
    return [{"id": c["id"], "query": c["query"], "variety": c["variety"], "gold": c["gold_doc_ids"]}
            for c in cases if c["split"] == "dev"
            and ((c["gold_doc_ids"] and c["expected_status"] == "success") or c["category"] == "unanswerable_kb")]


def check(items: list[dict[str, Any]], search: Callable[[str], Any], rewrite: Callable[[str], str]) -> list[dict[str, Any]]:
    """``search(text)`` returns a rag.context.ContextDecision. A question that the rewrite leaves alone is searched once."""
    rows = []
    for item in items:
        searched = rewrite(item["query"])
        before = search(item["query"])
        after = before if searched == item["query"] else search(searched)
        row = {**item, "searched": searched}
        for name, ctx in (("before", before), ("after", after)):
            row[name] = {"gate": ctx.gate_value, "passed": ctx.passed,
                         "found": ctx.passed and any(c.doc_id in item["gold"] for c in ctx.chunks)}
        rows.append(row)
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out = {}
    for name in (*VARIETIES, "all"):
        group = [r for r in rows if name in ("all", r["variety"])]
        yes, no = [r for r in group if r["gold"]], [r for r in group if not r["gold"]]
        out[name] = {"answerable": len(yes), "found_before": sum(r["before"]["found"] for r in yes),
                     "found_after": sum(r["after"]["found"] for r in yes),
                     "lost": sum(r["before"]["found"] and not r["after"]["found"] for r in yes),
                     "unanswerable": len(no), "stopped_before": sum(not r["before"]["passed"] for r in no),
                     "stopped_after": sum(not r["after"]["passed"] for r in no)}
    return out


def table(s: dict[str, dict[str, int]]) -> str:
    lines = [f"{'variety':<9}{'found before':>14}{'found after':>14}{'lost':>6}   {'stopped before':>14}{'stopped after':>15}"]
    for name, v in s.items():
        n, m = v["answerable"], v["unanswerable"]
        found = [f"{v[k]}/{n}" for k in ("found_before", "found_after")]
        stopped = [f"{v[k]}/{m}" for k in ("stopped_before", "stopped_after")]
        lines.append(f"{name:<9}{found[0]:>14}{found[1]:>14}{v['lost']:>6}   {stopped[0]:>14}{stopped[1]:>15}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--practice", action="store_true", help="also run data/eval/shop_search_practice.jsonl")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "rewrite_dev.json")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from domains import get_domain
    from rag.bm25 import BM25Index
    from rag.chunking import load_chunks
    from rag.context import CONTEXT_FETCH, build_context
    from rag.dense import BgeM3Encoder, DenseIndex
    from rag.dialect import to_search_query
    from rag.rerank import CrossEncoderReranker
    from rag.retriever import HybridRetriever

    pack = get_domain("shop")
    chunks = load_chunks(pack.kb_dir)
    retriever = HybridRetriever(
        BM25Index(chunks), DenseIndex(chunks, BgeM3Encoder(device=args.device), cache_path=pack.dense_cache),
        CrossEncoderReranker(device=args.device), fetch_k=20, rerank_top=20)

    def search(text: str) -> Any:
        return build_context(retriever.retrieve(text, CONTEXT_FETCH).final, text)

    sets = {"dev": dev_items(load_jsonl(SUITE_DIR / "cases.jsonl"))}
    if args.practice:
        sets["practice"] = load_jsonl(PRACTICE)
    report: dict[str, Any] = {}
    for name, items in sets.items():
        print(f"{name}: {len(items)} questions ...", flush=True)
        rows = check(items, search, to_search_query)
        report[name] = {"summary": summary(rows), "rows": rows}
        print(table(report[name]["summary"]) + "\n", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
