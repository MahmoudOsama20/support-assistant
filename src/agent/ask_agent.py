#!/usr/bin/env python
"""Run queries through the full agent (real models, real tools).

  python -m agent.ask_agent "query 1" "query 2" [--json] [--tau 0.95] [--device cpu|cuda] [--domain shop|wallet] [--db PATH]
                          [--router v1|v2] [--router-run NAME] [--customer NUMBER]

Default output is a short human-readable summary; --json prints the validated public response.
Dev tip (free-tier quota): $env:LLM_MODEL="openai/gpt-oss-20b"; $env:LLM_MIN_INTERVAL_S="15"
"""
from __future__ import annotations

import argparse
import asyncio
import io
import sys
from pathlib import Path
from typing import Any

from agent.build import build_agent
from agent.core import AgentConfig
from agent.schemas import new_request_id, to_response
from agent.user import STAFF, User
from domains import DEFAULT_DOMAIN, DOMAINS
from routing.router import DEFAULT_RUN


def show(res: Any) -> None:
    print(f"[{res.status}] action={res.action} route={res.route} ({res.route_confidence:.3f}) "
          f"lang={res.language} total={res.timings_ms.get('total', 0):.0f}ms")
    if res.error_code:
        print(f"  error: {res.error_code} (retryable={res.retryable})")
    if res.refusal_reason:
        print(f"  refusal_reason: {res.refusal_reason}")
    if res.answer:
        print(f"  answer: {res.answer}")
    for c in res.citations:
        print(f"  cite: {c.get('doc_id')} {c.get('chunk_id')}")
    if res.sql:
        print(f"  sql: {res.sql} -> rows={res.row_count}")
    if res.route_basis:
        print(f"  router v2: basis={res.route_basis} set={res.route_set} options={res.options}")
    active = [k for k, v in res.flags.items() if v]
    print(f"  flags: {active} | intent: {res.intent} ({res.intent_confidence}) | degraded: {res.degraded}")
    print(f"  timings_ms: { {k: round(v, 1) for k, v in res.timings_ms.items()} }")


async def run(queries: list[str], args: argparse.Namespace) -> int:
    bundle = build_agent(config=AgentConfig(tau_route=args.tau, domain=args.domain), domain=args.domain,
                         db_path=args.db, device=args.device, router=args.router, router_run=args.router_run)
    user = STAFF if args.customer is None else User("local", "customer", args.customer)
    try:
        for q in queries:
            print(f"\n> {q}")
            res = await bundle.agent.handle(q, user=user)
            if args.json:
                print(to_response(res, new_request_id()).model_dump_json(indent=2))
            else:
                show(res)
    finally:
        await bundle.aclose()
    return 0


def main() -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic on Windows consoles
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("queries", nargs="+")
    p.add_argument("--json", action="store_true", help="print the validated public response (Step 9 schema)")
    p.add_argument("--tau", type=float, default=AgentConfig().tau_route)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--domain", choices=sorted(DOMAINS), default=DEFAULT_DOMAIN)
    p.add_argument("--db", type=Path, help="default: the domain's own database")
    p.add_argument("--customer", type=int, help="ask as this customer (default: as a support agent, who sees all orders)")
    p.add_argument("--router", choices=["v1", "v2"], help="default: the domain's own router (shop v2, wallet v1)")
    p.add_argument("--router-run", default=DEFAULT_RUN, help="run folder of router v2 under results/runs")
    args = p.parse_args()
    return asyncio.run(run(args.queries, args))


if __name__ == "__main__":
    raise SystemExit(main())
