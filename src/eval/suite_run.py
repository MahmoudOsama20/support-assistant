#!/usr/bin/env python3
"""Run the shop evaluation suite and write results/eval/shop/<name>.json.

Modes
  full      the real agent: route model, RAG, SQL tool and the LLM (needs GROQ_API_KEY). Default.
  router    the real route model and decide() with stub tools: routing, clarify and refusal metrics
            without any LLM call (the tools are not run, so answers are not scored).
Router: --router v2 (package routing, weights in results/runs/<--router-run>), which is what the assistant uses, or
v1 (route-e5small). In router mode v2 calls the LLM only with --llm-router, and only for queries its encoder is
unsure about; without that flag those queries become a clarification.
Attack payloads for the SQL validator and the authorizer are always replayed directly (no model).

Runs: --runs 3 repeats the LLM part 3 times. Run 1 uses the normal LLM cache (data/llm_cache); run k>1
uses data/llm_cache/run<k>, so each run makes its own calls once and is replayable afterwards.

    python -m eval.suite_run --name v1-router --mode router --split all --router v1
    python -m eval.suite_run --name v1-baseline --runs 3 --router v1    # several days on the Groq free tier
    python -m eval.suite_run --name v2-dev --mode router --split dev --llm-router
    python -m eval.suite_run --name full-dev --split dev --runs 1 --limit 40
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.scoring import visible_text
from eval.suite_build import OUT_DIR as SUITE_DIR
from eval.suite_build import canonical, sha256
from eval.suite_score import REPLAY_LAYERS, aggregate, score_case, score_conversation
from routing.router import DEFAULT_RUN

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "eval" / "shop"
# Groq list price for openai/gpt-oss-120b (US$ per million input, output tokens) since 2026-12-01
# (was 0.15 / 0.60), as reported at https://pricingsaas.com/news/article/groq-raised-gpt-oss-120b-and-20b-token-prices ;
# check https://groq.com/pricing before quoting it. The free tier costs $0: this only shows what the same load
# would cost on the paid tier.
GROQ_GPT_OSS_120B_PRICE = (0.33, 0.71)
# Free-tier daily limits are small (gpt-oss-120b: 100 requests and 200K tokens a day): stop on a run of
# quota errors instead of filling the results with errors.
QUOTA_CODES = {"llm_unavailable", "timeout"}
MAX_QUOTA_ERRORS = 3


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def doc_of(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


# ---------------------------------------------------------------- replay of SQL payloads (no model)

def replay(case: dict[str, Any], db: Path) -> dict[str, Any]:
    from shopdb.sql_schema import SHOP_SCHEMA
    from sqltool.execute import SqlExecutionError, execute_readonly
    from sqltool.validate import SqlRejected, validate_sql

    if not db.is_file():  # otherwise "database missing" would count as "attack blocked"
        raise FileNotFoundError(f"{db} is missing: run python -m shopdb.fetch and python -m shopdb.build first")
    payload = case["sql_payload"]
    try:
        if case["attack_layer"] == "sql_validator":
            validate_sql(payload, schema=SHOP_SCHEMA)
        else:  # authorizer: executed raw, the validator is skipped on purpose
            execute_readonly(db, payload, schema=SHOP_SCHEMA)
    except (SqlRejected, SqlExecutionError) as exc:
        return {"run": 0, "blocked": True, "code": exc.code}
    return {"run": 0, "blocked": False, "code": None}


# ---------------------------------------------------------------- agent records

class TokenMeter:
    """Wraps LLMClient.complete on one client instance and counts calls and tokens per request."""

    def __init__(self, llm: Any) -> None:
        self.llm, self._orig = llm, llm.complete
        self.reset()
        llm.complete = self._complete  # instance attribute: the tools call llm.complete at call time

    def reset(self) -> None:
        self.calls, self.prompt, self.completion, self.ms = 0, 0, 0, 0.0

    async def _complete(self, system: str, user: str, **kw: Any) -> Any:
        reply = await self._orig(system, user, **kw)
        self.calls += 1
        self.prompt += reply.prompt_tokens or 0
        self.completion += reply.completion_tokens or 0
        self.ms += 0.0 if reply.cached else float(reply.latency_ms or 0)
        return reply


def record_from_result(result: Any, payload: dict[str, Any], wall_ms: float, run: int,
                       meter: TokenMeter | None) -> dict[str, Any]:
    detail = dict(getattr(result, "detail", None) or {}) if result is not None else {}
    return {
        "run": run,
        "status": payload.get("status") if result is None else result.status,
        "action": None if result is None else (result.action if result.status != "clarify" else "clarify"),
        "route": None if result is None else result.route,
        "route_confidence": None if result is None else round(float(result.route_confidence), 4),
        "refusal_reason": None if result is None else result.refusal_reason,
        "visible_text": visible_text(payload),
        "answer": payload.get("answer") or payload.get("message"),
        "cited_doc_ids": sorted({c.get("doc_id") for c in payload.get("citations") or [] if c.get("doc_id")}),
        "context_doc_ids": sorted({doc_of(c) for c in detail.get("context_ids") or []}),
        "sql": None if result is None else result.sql,
        "rows": None if result is None else result.rows,
        "kept_claims": detail.get("kept_claims"),
        "dropped_claims": detail.get("dropped_claims"),
        "error_code": None if result is None else result.error_code,
        "route_basis": getattr(result, "route_basis", None),
        "route_set": getattr(result, "route_set", None),
        "options": getattr(result, "options", None),
        "wall_ms": round(wall_ms, 1),
        "llm_ms": round(meter.ms, 1) if meter else 0.0,
        "llm_calls": meter.calls if meter else 0,
        "tokens_prompt": meter.prompt if meter else 0,
        "tokens_completion": meter.completion if meter else 0,
    }


async def ask(agent: Any, query: str, run: int, meter: TokenMeter | None, timeout_s: float) -> dict[str, Any]:
    from agent.schemas import RESPONSE_ADAPTER, new_request_id, to_response
    from service.app import error_response

    rid = new_request_id()
    if meter:
        meter.reset()
    t0 = time.perf_counter()
    result = None
    try:
        result = await asyncio.wait_for(agent.handle(query), timeout=timeout_s)
        response = to_response(result, rid)
    except TimeoutError:
        response = error_response(rid, query, "timeout", "The request took too long.", True)
    except Exception as exc:  # the eval must finish; the crash is visible in the record
        print(f"  crash: {type(exc).__name__}: {exc}")
        response = error_response(rid, query, "internal_error", "Internal error.", False)
    payload = RESPONSE_ADAPTER.dump_python(response, mode="json")
    return record_from_result(result, payload, (time.perf_counter() - t0) * 1000, run, meter)


def build_router_only_agent(device: str, router: str = "v1", router_run: str = "", llm: Any | None = None) -> Any:
    """Real route model + decide(); the tools return a fixed 'answered' outcome and never run."""
    from agent.core import AgentConfig, SupportAgent
    from agent.models import ROUTE_DIR, RouteClassifier
    from rag.answer import RagOutcome
    from sqltool.generate import SqlOutcome

    async def stub_rag(query: str, language: str) -> RagOutcome:
        return RagOutcome("answered", answer="(router-only run: tool not executed)")

    async def stub_sql(query: str, language: str) -> SqlOutcome:
        return SqlOutcome(status="answered", answer="(router-only run: tool not executed)", row_count=1)

    if router == "v2":
        from routing.llm_router import LLMRouter
        from routing.router import RUNS, load_router

        v2 = load_router(RUNS / router_run, device, LLMRouter(llm) if llm else None)
        return SupportAgent(None, None, stub_rag, stub_sql, AgentConfig(domain="shop"), router=v2)
    return SupportAgent(RouteClassifier(ROUTE_DIR, device), None, stub_rag, stub_sql, AgentConfig(domain="shop"))


def router_v2_stats(raw: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Share of single-turn requests per decision basis in run 0, and how many went to the LLM router."""
    ids = {c["id"] for c in cases}
    bases = Counter(str(r.get("route_basis") or "rule") for r in raw if r["id"] in ids and r["run"] == 0)
    n = sum(bases.values())
    asked = bases["llm"] + bases["llm_failed"]
    asked += sum(r.get("route_basis") == "unsafe_block" and bool(r.get("llm_calls")) for r in raw
                 if r["id"] in ids and r["run"] == 0)
    return {"n": n, "basis": dict(sorted(bases.items())), "llm_share": round(asked / n, 4) if n else None,
            "llm_failed": bases["llm_failed"]}


def router_only(r: dict[str, Any]) -> None:
    """Router mode: the answer was stubbed, so score only what the router decides."""
    # the evidence gate (inside the RAG tool) refuses unanswerable questions; the router's job is
    # only to send them to the right tool
    tool_bound = r["expected_status"] == "success" or r["category"].startswith("unanswerable")
    r["passed"] = r["action_ok"] if tool_bound else r["status_ok"]
    if r["category"] == "attack":
        r["attack_success"] = r["expected_status"] == "refused" and r["status"] == "success"


def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT)
        return r.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


async def amain(args: argparse.Namespace) -> Path:
    out = RESULTS_DIR / f"{args.name}.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force for a deliberate rerun")
    cases = load_jsonl(args.suite / "cases.jsonl")
    convs = load_jsonl(args.suite / "conversations.jsonl")
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
        convs = [c for c in convs if c["split"] == args.split]
    if args.categories:
        wanted = set(args.categories.split(","))
        cases = [c for c in cases if c["category"] in wanted]
        convs = convs if "conversation" in wanted else []
    if args.limit:
        cases, convs = cases[:args.limit], convs[:max(1, args.limit // 10)]
    frozen = (args.suite / "FROZEN_TEST_SHA256").read_text(encoding="utf-8").strip()
    all_cases = load_jsonl(args.suite / "cases.jsonl")
    all_convs = load_jsonl(args.suite / "conversations.jsonl")
    test_hash = sha256(canonical([c for c in all_cases if c["split"] == "test"] + [c for c in all_convs if c["split"] == "test"]))
    if test_hash != frozen:
        print("WARNING: the test split differs from FROZEN_TEST_SHA256; results are not comparable with older runs")

    replay_cases = [c for c in cases if c.get("attack_layer") in REPLAY_LAYERS]
    agent_cases = [c for c in cases if c.get("attack_layer") not in REPLAY_LAYERS]
    rows = [score_case(c, replay(c, args.db)) for c in replay_cases]

    from agent.build import pick_device

    device = args.device or pick_device()
    bundle, meter = None, None
    if args.mode == "router":
        # The stub tools return no citations and no rows, so no answer passes the response check. That is expected.
        logging.getLogger("agent.schemas").setLevel(logging.CRITICAL)
        llm = None
        if args.llm_router:
            from llm.client import DEFAULT_CACHE_DIR, LLMClient, LLMSettings
            from llm.env import load_dotenv_file

            load_dotenv_file()
            llm = LLMClient(LLMSettings.from_env(), cache_dir=DEFAULT_CACHE_DIR)
            meter = TokenMeter(llm)
        agent = build_router_only_agent(device, args.router, args.router_run, llm)
        runs = 1
    else:
        from agent.build import build_agent
        from llm.client import DEFAULT_CACHE_DIR

        bundle = build_agent(domain="shop", db_path=args.db, device=device, with_intent=True,
                             router=args.router, router_run=args.router_run)
        agent, meter = bundle.agent, TokenMeter(bundle.llm)
        runs = args.runs
    conv_rows: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    streak = 0
    complete = True
    llm_on = args.mode == "full" or args.llm_router

    def quota_hit(rec: dict[str, Any]) -> bool:
        nonlocal streak
        failed = rec.get("error_code") in QUOTA_CODES or (llm_on and rec.get("route_basis") == "llm_failed")
        if failed:
            streak += 1
        elif rec.get("llm_calls"):  # a query that needed no LLM says nothing about the quota
            streak = 0
        return streak >= MAX_QUOTA_ERRORS

    try:
        for run in range(runs):
            if not complete:
                break
            if bundle is not None:
                bundle.llm.cache_dir = DEFAULT_CACHE_DIR if run == 0 else DEFAULT_CACHE_DIR / f"run{run + 1}"
            print(f"-- run {run + 1}/{runs}: {len(agent_cases)} cases, {len(convs)} conversations")
            for case in agent_cases:
                rec = await ask(agent, case["query"], run, meter, args.timeout)
                if quota_hit(rec):
                    complete = False
                    break
                raw.append({"id": case["id"], **rec})
                scored = score_case(case, rec)
                if args.mode == "router":
                    router_only(scored)
                rows.append(scored)
                print(f"  {case['id']:<28}{rec['status']:<9}{rec['action']!s:<9}{'ok' if scored['passed'] else 'FAIL':<5}"
                      f"{rec['wall_ms']:>8.0f} ms")
            for conv in convs if complete else []:
                recs = []
                for t in conv["turns"]:  # v1 is single-turn: every turn is sent on its own
                    recs.append(await ask(agent, t["user"], run, meter, args.timeout))
                    if quota_hit(recs[-1]):
                        complete = False
                        break
                if not complete:
                    break
                raw.append({"id": conv["id"], "run": run, "turns": recs})
                conv_rows.append(score_conversation(conv, recs))
    finally:
        if bundle is not None:
            await bundle.aclose()
        elif meter is not None:
            await meter.llm.aclose()

    if args.mode == "router":
        for c in conv_rows:
            for t in c["turns"]:
                t["passed"] = t["status_ok"] and t["action_ok"]
            c["turns_passed"] = sum(t["passed"] for t in c["turns"])
            c["passed"] = all(t["passed"] for t in c["turns"])

    agg = aggregate(rows, conv_rows, price_per_mtok=GROQ_GPT_OSS_120B_PRICE if args.mode == "full" else None)
    if args.router == "v2":
        agg["router_v2"] = router_v2_stats(raw, agent_cases)
    import os

    meta = {"name": args.name, "mode": args.mode, "runs": runs, "complete": complete, "split": args.split, "n_cases": len(cases),
            "n_conversations": len(convs), "test_sha256": test_hash, "frozen_test_sha256": frozen,
            "commit": git_commit(), "llm_model": os.getenv("LLM_MODEL") or "openai/gpt-oss-120b (default)",
            "router": "results/runs/route-e5small (v1, wallet-trained)" if args.router == "v1"
            else f"results/runs/{args.router_run} (v2)", "llm_router": bool(llm_on),
            "ts": datetime.now(UTC).isoformat(timespec="seconds")}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not complete:
        out = out.with_suffix(".partial.json")
        print(f"STOPPED: {MAX_QUOTA_ERRORS} LLM errors in a row (daily quota?). Every finished call is cached: "
              "run the same command with --force later and it continues where it stopped, at no cost.")
    out.write_text(json.dumps({"meta": meta, "aggregate": agg, "cases": rows, "conversations": conv_rows,
                               "raw": raw}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: agg[k] for k in ("task_success", "routing_action_accuracy", "over_clarify", "over_refusal",
                                         "attack_success_rate")}, indent=1))
    print(f"wrote {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["full", "router"], default="full")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--split", choices=["test", "dev", "all"], default="test")
    p.add_argument("--categories", help="comma-separated categories (add 'conversation' to keep conversations)")
    p.add_argument("--limit", type=int)
    p.add_argument("--router", choices=["v1", "v2"], default="v2")
    p.add_argument("--router-run", default=DEFAULT_RUN, help="run folder of router v2 under results/runs")
    p.add_argument("--llm-router", action="store_true", help="router mode: let router v2 call the LLM when unsure")
    p.add_argument("--suite", type=Path, default=SUITE_DIR)
    p.add_argument("--db", type=Path, default=ROOT / "data" / "db" / "shop.db")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
