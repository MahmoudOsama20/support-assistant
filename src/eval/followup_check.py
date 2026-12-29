#!/usr/bin/env python3
"""Does the assistant understand the second message of a conversation? No LLM call and no database.

It sends the 60 two-message conversations of data/eval/shop_followups.jsonl through the real router and the memory
(agent.memory) and checks the action and the order number. The set "practice" was used to write the rules of the memory. The
set "blind" was not. The tools are stubs.

    python -m eval.followup_check
    python -m eval.followup_check --set blind --show
    python -m eval.followup_check --search      # also: do the documents have the answer? Loads the search models (2 minutes)
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from typing import Any

from agent.memory import Session, order_numbers
from agent.user import STAFF
from eval.suite_run import ROOT, build_router_only_agent, load_jsonl

FILE = ROOT / "data" / "eval" / "shop_followups.jsonl"


async def second_turn(agent: Any, case: dict[str, Any], memory: bool = True) -> dict[str, Any]:
    """What the assistant does with the second message. ``text`` is what the tools get."""
    seen: dict[str, Any] = {"text": case["user"]}
    rag, sql = agent.rag_tool, agent.sql_tool

    async def spy_rag(query: str, language: str, **kw: str) -> Any:
        seen["text"] = query
        return await rag(query, language, **kw)

    async def spy_sql(query: str, language: str) -> Any:
        seen["text"] = query
        return await sql(query, language)

    session = Session()
    await agent.handle(case["first"], session, STAFF)
    agent.rag_tool, agent.sql_tool = spy_rag, spy_sql
    try:
        result = await agent.handle(case["user"], session if memory else None, STAFF)
    finally:
        agent.rag_tool, agent.sql_tool = rag, sql
    orders = order_numbers(seen["text"]) if result.action in ("sql", "rag+sql") else []
    action = "refuse" if result.status == "refused" else "clarify" if result.status == "clarify" else result.action
    right = action == case["expected_action"] and orders == ([case["order_id"]] if case["order_id"] else [])
    return {"action": action, "orders": orders, "link": result.link, "right": right, **seen}


def searcher() -> Callable[[str], Any]:
    from agent.build import pick_device
    from domains import get_domain
    from rag.bm25 import BM25Index
    from rag.chunking import load_chunks
    from rag.context import CONTEXT_FETCH, build_context
    from rag.dense import BgeM3Encoder, DenseIndex
    from rag.dialect import to_search_query
    from rag.rerank import CrossEncoderReranker
    from rag.retriever import HybridRetriever

    pack, device = get_domain("shop"), pick_device()
    chunks = load_chunks(pack.kb_dir)
    retriever = HybridRetriever(BM25Index(chunks), DenseIndex(chunks, BgeM3Encoder(device=device), cache_path=pack.dense_cache),
                                CrossEncoderReranker(device=device), fetch_k=20, rerank_top=20, rewrite=to_search_query)
    return lambda text: build_context(retriever.retrieve(text, CONTEXT_FETCH).final, text)


async def check(agent: Any, cases: list[dict[str, Any]], show: bool, search: Callable[[str], Any] | None) -> None:
    for name in sorted({c["set"] for c in cases}, reverse=True):
        rows = [c for c in cases if c["set"] == name]
        before = [await second_turn(agent, c, memory=False) for c in rows]
        after = [await second_turn(agent, c) for c in rows]
        print(f"{name}: {len(rows)} conversations, second message right: {sum(r['right'] for r in before)} without memory, "
              f"{sum(r['right'] for r in after)} with memory")
        for c, r in zip(rows, after, strict=True):
            if show or not r["right"]:
                print(f"  {'ok  ' if r['right'] else 'FAIL'} {c['id']:<24}{c['user']}\n       {r['action']} {r['orders']} ({r['link']}), "
                      f"expected {c['expected_action']} {c['order_id'] or ''}")
        if search:
            found = 0
            policy = [(c, r) for c, r in zip(rows, after, strict=True) if c["gold_doc_ids"]]
            for c, r in policy:
                context = search(r["text"])
                ok = context.passed and bool({k.doc_id for k in context.chunks} & set(c["gold_doc_ids"]))
                found += ok
                if not ok:
                    print(f"  not found: {c['id']}, gate {context.gate_value or 0:.3f}: {r['text']}")
            print(f"  the search finds the right document for {found} of {len(policy)} questions about an order and a policy")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=["practice", "blind", "all"], default="all")
    p.add_argument("--show", action="store_true", help="print every conversation, not only the failures")
    p.add_argument("--search", action="store_true", help="also search the documents")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from routing.router import DEFAULT_RUN

    cases = [c for c in load_jsonl(FILE) if args.set in ("all", c["set"])]
    agent = build_router_only_agent("cpu", "v2", DEFAULT_RUN)
    asyncio.run(check(agent, cases, args.show, searcher() if args.search else None))


if __name__ == "__main__":
    main()
