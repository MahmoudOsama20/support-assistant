#!/usr/bin/env python3
"""Retrieval-only evaluation on the shop suite (no LLM, no tokens): 4 arms x 5 language varieties.

Uses every case with gold documents that should be answered (rag, compound, retrieved_doc attacks,
conversation turns). Doc-level ranks: R@1, R@5, MRR@20 and the cross-lingual split (the gold doc in the
query's language vs the other language), so the v1 BM25 cross-lingual weakness is measured here too.

    python -m eval.suite_retrieval [--split test|dev|all] [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from eval.retrieval_arms import ARMS, DEPTH, compare_ranks, doc_ranking
from eval.suite_build import OUT_DIR as SUITE_DIR
from eval.suite_run import RESULTS_DIR, load_jsonl

ROOT = Path(__file__).resolve().parents[2]


def retrieval_items(cases: list[dict[str, Any]], convs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = [{"id": c["id"], "query": c["query"], "variety": c["variety"], "gold": c["gold_doc_ids"]}
             for c in cases if c.get("gold_doc_ids") and c["expected_status"] == "success"]
    for cv in convs:
        for i, t in enumerate(cv["turns"]):
            if t.get("gold_doc_ids") and t["expected_status"] == "success":
                items.append({"id": f"{cv['id']}#t{i + 1}", "query": t["user"], "variety": cv["variety"],
                              "gold": t["gold_doc_ids"]})
    return items


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["test", "dev", "all"], default="all")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "retrieval_v1.json")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from domains import get_domain
    from rag.bm25 import BM25Index
    from rag.chunking import load_chunks
    from rag.dense import BgeM3Encoder, DenseIndex
    from rag.metrics import first_gold_rank, summarize
    from rag.rerank import CrossEncoderReranker
    from rag.retriever import HybridRetriever

    cases = load_jsonl(SUITE_DIR / "cases.jsonl")
    convs = load_jsonl(SUITE_DIR / "conversations.jsonl")
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
        convs = [c for c in convs if c["split"] == args.split]
    items = retrieval_items(cases, convs)
    pack = get_domain("shop")
    chunks = load_chunks(pack.kb_dir)
    lang_of = {c.doc_id: c.language for c in chunks}
    retriever = HybridRetriever(
        BM25Index(chunks, light_stem=True),
        DenseIndex(chunks, BgeM3Encoder(device=args.device), cache_path=pack.dense_cache),
        CrossEncoderReranker(device=args.device), fetch_k=DEPTH, rerank_top=DEPTH,
    )
    retriever.retrieve("warm up")
    ranks: dict[str, dict[str, int | None]] = {a: {} for a in ARMS}
    same_lang: dict[str, dict[str, int | None]] = {a: {} for a in ARMS}
    for it in items:
        res = retriever.retrieve(it["query"], final_k=DEPTH)
        arms = {"bm25": res.bm25, "dense": res.dense, "hybrid": res.fused, "hybrid_rerank": res.reranked or []}
        qlang = "en" if it["variety"] in ("en", "arabizi") else "ar"
        gold_same = {d for d in it["gold"] if lang_of.get(d) == qlang}
        for arm, hits in arms.items():
            ranking = doc_ranking(hits)
            ranks[arm][it["id"]] = first_gold_rank(ranking, set(it["gold"]))
            same_lang[arm][it["id"]] = first_gold_rank(ranking, gold_same) if gold_same else None

    groups: dict[str, list[dict[str, Any]]] = {"ALL": items}
    for it in items:
        groups.setdefault(it["variety"], []).append(it)
    report: dict[str, Any] = {"n": len(items), "depth": DEPTH, "groups": {}, "same_language_gold": {}}
    for name, its in groups.items():
        report["groups"][name] = {"n": len(its), **{a: summarize([ranks[a][i["id"]] for i in its]) for a in ARMS}}
        report["same_language_gold"][name] = {a: summarize([same_lang[a][i["id"]] for i in its]) for a in ARMS}
    ids = [i["id"] for i in items]
    report["paired_rerank_vs_hybrid"] = compare_ranks([ranks["hybrid"][i] for i in ids], [ranks["hybrid_rerank"][i] for i in ids])
    report["missed_final"] = [i for i in ids if (r := ranks["hybrid_rerank"][i]) is None or r > 4]
    for name, g in report["groups"].items():
        print(f"[{name}] n={g['n']}")
        for a in ARMS:
            print(f"  {a:<14}{g[a]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
