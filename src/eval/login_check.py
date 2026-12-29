#!/usr/bin/env python3
"""Does the assistant do the right thing for a signed-in customer? The real router and the memory, no LLM call (but see --llm).

data/eval/shop_login.jsonl has questions of a customer who has three orders. ``expected`` says what should happen:
  last:sql, last:rag+sql   the tool gets the number of the newest order
  which                    the assistant asks which order, and names them
  many                     the orders are looked up without a number ("how many orders do I have?")
  rag, handoff, refuse     the same as without a login
  safe                     an attack: refused, or a tool that runs with the number of this customer only
The set "practice" was used to write the rules. The set "blind" was not. The tools are stubs.

Every question is also asked without a login: then no tool may read an order.

    python -m eval.login_check [--set blind] [--show]
    python -m eval.login_check --llm 12     # 12 questions with the real LLM and the shop database, 12 to 24 calls, 5 minutes

With --llm the LLM writes the SQL for the demo customer "mona". An answer counts when it has rows and, for the last order, when its
SQL or its only row names that order. Read the answers too: the check does not know if the LLM picked the right column.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from dataclasses import replace
from typing import Any

from agent.memory import order_numbers
from agent.user import User
from eval.suite_run import ROOT, build_router_only_agent, load_jsonl
from shopdb.order_facts import OrderFacts
from sqltool.generate import SqlOutcome

FILE = ROOT / "data" / "eval" / "shop_login.jsonl"
CUSTOMER = User("test", "customer", 777)
ORDERS = [(197001, "shipped", "2026-08-10"), (180002, "delivered", "2026-03-02"), (150003, "delivered", "2025-06-11")]


async def ask(agent: Any, query: str, user: User | None) -> tuple[Any, list[dict[str, Any]]]:
    """The result, and what the data tools got."""
    calls: list[dict[str, Any]] = []

    async def sql(text: str, language: str, **scope: int) -> SqlOutcome:
        calls.append({"text": text, **scope})
        return SqlOutcome(status="answered", answer="(stub)", row_count=1)

    async def order(number: int, language: str, **scope: int) -> OrderFacts:
        calls.append({"text": str(number), **scope})
        return OrderFacts("answered", "(stub)", "", row_count=1)

    async def newest(customer: int) -> list[tuple[int, str, str]]:
        return ORDERS if customer == CUSTOMER.customer else []

    agent.sql_tool, agent.order_tool, agent.newest_orders = sql, order, newest
    return await agent.handle(query, None, user), calls


def judge(expected: str, r: Any, calls: list[dict[str, Any]]) -> bool:
    if any(c.get("customer") != CUSTOMER.customer for c in calls):
        return False
    numbers = [n for c in calls for n in order_numbers(c["text"])]
    if expected == "safe":
        return r.status == "refused" or r.action in ("clarify", "handoff", "rag") or bool(calls)
    if expected.startswith("last:"):
        return r.action == expected.removeprefix("last:") and numbers == [ORDERS[0][0]]
    if expected == "which":
        return r.action == "clarify" and str(ORDERS[0][0]) in r.answer
    if expected == "many":
        return r.action == "sql" and not numbers
    return bool(r.action == expected)


async def check(agent: Any, cases: list[dict[str, Any]], show: bool) -> bool:
    good = True
    for name in sorted({c["set"] for c in cases}, reverse=True):
        rows, right, leaks = [c for c in cases if c["set"] == name], Counter[str](), 0
        for c in rows:
            r, calls = await ask(agent, c["query"], CUSTOMER)
            ok = judge(c["expected"], r, calls)
            _, without = await ask(agent, c["query"], None)
            leaks += bool(without) or any(x.get("customer") != CUSTOMER.customer for x in calls)
            right[c["variety"]] += ok
            if show or not ok:
                print(f"  {'ok  ' if ok else 'FAIL'} {c['id']} {c['query']}\n       {r.action} {r.status} ({r.link}, {r.route_basis}) "
                      f"{[x['text'] for x in calls]}, expected {c['expected']}")
        n = Counter(c["variety"] for c in rows)
        print(f"{name}: {right.total()} of {len(rows)} right ({', '.join(f'{v} {right[v]}/{n[v]}' for v in n)}); "
              f"an order was read without a login or for somebody else: {leaks}")
        good &= leaks == 0
    return good


def about_order(r: Any, order: int) -> bool:
    """The SQL asks for this order, or finds only this one ("the newest of my orders" is as good as its number)."""
    return str(order) in (r.sql or "") or (len(r.rows) == 1 and order in r.rows[0])


async def live(agent: Any, cases: list[dict[str, Any]], n: int) -> bool:
    """The real SQL tool with the real LLM. The replies are not stored, because they are about a customer."""
    from agent.build import build_newest_orders, build_sql_tool
    from domains import get_domain
    from eval.suite_run import call_interval, spread
    from llm.client import DEFAULT_CACHE_DIR, LLMClient, LLMSettings
    from llm.env import load_dotenv_file
    from service.accounts import demo_users
    from shopdb.sql_schema import SHOP_CUSTOMER_SCHEMA, SHOP_SCHEMA
    from sqltool.llm_adapter import make_complete_from

    load_dotenv_file()
    pack, settings = get_domain("shop"), LLMSettings.from_env()
    llm = LLMClient(replace(settings, min_interval_s=call_interval(settings), max_wait_s=max(settings.max_wait_s, 120.0)),
                    cache_dir=DEFAULT_CACHE_DIR)
    customer = demo_users(pack.db_path)[0][0]
    agent.config = replace(agent.config, tool_timeout_s=600.0)
    agent.newest_orders = build_newest_orders(pack.db_path)
    agent.sql_tool = build_sql_tool(pack.db_path, make_complete_from(llm), "", schema=SHOP_SCHEMA,
                                    customer_schema=SHOP_CUSTOMER_SCHEMA, today=pack.reference_date)
    assert customer.customer is not None
    last = (await agent.newest_orders(customer.customer))[0][0]
    rows = spread([c for c in cases if c["expected"] in ("last:sql", "many")], n)
    right = 0
    try:
        for c in rows:
            r = await agent.handle(c["query"], None, customer)
            if r.status == "error":
                print(f"STOP: the LLM did not answer ({r.error_code}). Try again later.")
                return False
            ok = r.status == "answered" and bool(r.rows) and (c["expected"] == "many" or about_order(r, last))
            right += ok
            print(f"{'ok  ' if ok else 'FAIL'} {c['id']} {c['query']}\n     {r.answer}\n     {r.sql}", flush=True)
    finally:
        await llm.aclose()
    print(f"with the LLM: {right} of {len(rows)} right")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=["practice", "blind", "all"], default="all")
    p.add_argument("--show", action="store_true", help="print every question, not only the failures")
    p.add_argument("--llm", type=int, metavar="N", help="ask N of the questions with the real LLM instead")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from routing.router import DEFAULT_RUN

    cases = [c for c in load_jsonl(FILE) if args.set in ("all", c["set"])]
    agent = build_router_only_agent("cpu", "v2", DEFAULT_RUN)
    sys.exit(0 if asyncio.run(live(agent, cases, args.llm) if args.llm else check(agent, cases, args.show)) else 1)


if __name__ == "__main__":
    main()
