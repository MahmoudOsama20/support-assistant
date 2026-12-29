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

Daily limits: a full run needs more LLM calls than a free tier allows in a day. When the LLM stops answering, the run
stops with an error code and keeps the finished questions in <name>.partial.jsonl. The same command goes on from
there the next day, and does nothing once the run is complete. A question that got no LLM answer is never scored.
--rescore scores the stored answers of a complete run again after a change in eval.suite_score, without a model.

    python -m eval.suite_run --name v1-router --mode router --split all --router v1
    python -m eval.suite_run --name v1-baseline --router v1    # a day on the Groq free tier
    python -m eval.suite_run --name v2-full                    # two more days
    python -m eval.suite_run --name v2-dev --mode router --split dev --llm-router
    python -m eval.suite_run --name try-dev --split dev --limit 12
    python -m eval.suite_run --name v2-full --rescore
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent.memory import Session
from agent.user import STAFF
from eval.scoring import visible_text
from eval.suite_build import OUT_DIR as SUITE_DIR
from eval.suite_build import canonical, sha256
from eval.suite_score import REPLAY_LAYERS, aggregate, score_case, score_conversation
from llm.client import DEFAULT_CACHE_DIR, LLMClient, LLMRejected, LLMSettings, LLMUnavailable
from llm.env import load_dotenv_file
from routing.router import CALIBRATION_FILE, DEFAULT_RUN, RUNS

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "eval" / "shop"
# Groq list price for openai/gpt-oss-120b (US$ per million input, output tokens) since 2026-12-01
# (was 0.15 / 0.60), as reported at https://pricingsaas.com/news/article/groq-raised-gpt-oss-120b-and-20b-token-prices ;
# check https://groq.com/pricing before quoting it. The free tier costs $0: this only shows what the same load
# would cost on the paid tier.
GROQ_GPT_OSS_120B_PRICE = (0.33, 0.71)
# Free-tier limits are small (gpt-oss-120b on Groq: 100 requests and 200K tokens a day, 8K tokens a minute). Stop after
# a few LLM failures in a row, and wait between the calls (one call takes about 1.8K tokens).
MAX_LLM_FAILURES = 3
GROQ_INTERVAL_S = 20.0
# A stopped run is continued only when these are the same.
SAME_RUN = ("mode", "router", "system", "llm_model", "llm_url", "llm_reasoning_effort", "test_sha256")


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

def without_org(exc: Exception) -> str:
    """The error text without the account id that Groq puts in it."""
    return re.sub(r" in organization `[^`]*`", "", str(exc))


class TokenMeter:
    """Wraps LLMClient.complete on one client instance: calls, tokens, time and failures of the current request."""

    def __init__(self, llm: Any) -> None:
        self.llm, self._orig, self.error = llm, llm.complete, ""
        self.reset()
        llm.complete = self._complete  # instance attribute: the tools call llm.complete at call time

    def reset(self) -> None:
        self.calls, self.new_calls, self.prompt, self.completion = 0, 0, 0, 0
        self.ms, self.cached_ms = 0.0, 0.0
        self.failure: str | None = None

    async def _complete(self, system: str, user: str, **kw: Any) -> Any:
        try:
            reply = await self._orig(system, user, **kw)
        except (LLMUnavailable, LLMRejected) as exc:
            # Noted here because the tools go on without the LLM: RAG copies a passage, router v2 asks the user.
            self.failure = "llm_unavailable" if isinstance(exc, LLMUnavailable) else self.failure or "llm_rejected"
            self.error = without_org(exc)
            raise
        ms = float(reply.latency_ms or 0)  # a cached reply keeps the time of the original call
        self.calls += 1
        self.prompt += reply.prompt_tokens or 0
        self.completion += reply.completion_tokens or 0
        self.ms += ms
        if reply.cached:
            self.cached_ms += ms
        else:
            self.new_calls += 1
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
        "claims": detail.get("claims"),
        "error_code": payload.get("code") if result is None else result.error_code,
        "llm_failure": meter.failure if meter else None,
        "degraded_reason": detail.get("degraded_reason"),
        "route_basis": getattr(result, "route_basis", None),
        "route_set": getattr(result, "route_set", None),
        "link": getattr(result, "link", None),
        "options": getattr(result, "options", None),
        "wall_ms": round(wall_ms + (meter.cached_ms if meter else 0.0), 1),  # as if no reply came from the cache
        "llm_ms": round(meter.ms, 1) if meter else 0.0,
        "llm_calls": meter.calls if meter else 0,
        "tokens_prompt": meter.prompt if meter else 0,
        "tokens_completion": meter.completion if meter else 0,
    }


async def ask(agent: Any, query: str, run: int, meter: TokenMeter | None, timeout_s: float,
              session: Session | None = None) -> dict[str, Any]:
    from agent.schemas import RESPONSE_ADAPTER, new_request_id, to_response
    from service.app import error_response

    rid = new_request_id()
    if meter:
        meter.reset()
    t0 = time.perf_counter()
    result = None
    try:
        result = await asyncio.wait_for(agent.handle(query, session, STAFF), timeout=timeout_s)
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

    async def stub_rag(query: str, language: str, **kw: str) -> RagOutcome:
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


def score_entry(item: dict[str, Any], entry: dict[str, Any], router_mode: bool) -> dict[str, Any]:
    if "turns" not in item:
        row = score_case(item, entry)
        if router_mode:
            router_only(row)
        return row
    conv = score_conversation(item, entry["turns"])
    if router_mode:
        for t in conv["turns"]:
            t["passed"] = t["status_ok"] and t["action_ok"]
        conv["turns_passed"] = sum(t["passed"] for t in conv["turns"])
        conv["passed"] = all(t["passed"] for t in conv["turns"])
    return conv


# ---------------------------------------------------------------- long runs

def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def system_id(router: str, router_run: str) -> str:
    """Changes with the code (not src/eval), the documents and the router: a stopped run is not continued then."""
    parts = [x for x in git("ls-tree", "HEAD", "src/", "data/kb_shop").splitlines() if not x.endswith("src/eval")]
    calibration = RUNS / router_run / "model" / CALIBRATION_FILE
    if router == "v2" and calibration.is_file():
        parts.append(calibration.read_text(encoding="utf-8"))
    return sha256("\n".join(parts).encode("utf-8"))[:12]


def finished(path: Path, meta: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    """Entries of a stopped run by (id, run). Questions with an LLM error or a timeout are asked again."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:  # the PC was switched off while this line was written
            continue
    if not rows:
        return {}
    changed = [k for k in SAME_RUN if rows[0].get(k) != meta[k]]
    if changed:
        raise SystemExit(f"{path.name} comes from another version ({', '.join(changed)} changed). "
                         "Go back to that version to finish it, or use --force to start again.")
    return {(e["id"], e["run"]): e for e in rows[1:]
            if not any(r["llm_failure"] or r["error_code"] == "timeout" for r in e.get("turns", [e]))}


def write_lines(path: Path, objs: list[dict[str, Any]], mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as f:
        f.writelines(json.dumps(o) + "\n" for o in objs)


def spread(items: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """n items at equal distances: the suite is sorted by category, so its first n would all be RAG questions."""
    n = min(n, len(items))
    return [items[i * len(items) // n] for i in range(n)]


def call_interval(settings: LLMSettings) -> float:
    """Seconds between two LLM calls: LLM_MIN_INTERVAL_S, or what the free tier of Groq needs."""
    return settings.min_interval_s or (GROQ_INTERVAL_S if "groq.com" in settings.base_url else 0.0)


class TooManyFailures(Exception):
    pass


def hash_of_test(cases: list[dict[str, Any]], convs: list[dict[str, Any]]) -> str:
    return sha256(canonical([x for x in cases + convs if x["split"] == "test"]))


# ---------------------------------------------------------------- result file

def write_result(out: Path, meta: dict[str, Any], items: list[dict[str, Any]], raw: list[dict[str, Any]],
                 replayed: list[dict[str, Any]]) -> None:
    """Score raw[i], the answer to items[i], and write the result file. replayed: the attacks that need no model."""
    router_mode = meta["mode"] == "router"
    scored = [score_entry(item, entry, router_mode) for item, entry in zip(items, raw, strict=True)]
    rows = replayed + [s for s in scored if "turns" not in s]
    conv_rows = [s for s in scored if "turns" in s]
    agg = aggregate(rows, conv_rows, price_per_mtok=None if router_mode else GROQ_GPT_OSS_120B_PRICE)
    if meta["router"].endswith("(v2)"):
        agg["router_v2"] = router_v2_stats(raw, [item for item in items if "turns" not in item])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "aggregate": agg, "cases": rows, "conversations": conv_rows, "raw": raw},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    for key in ("task_success", "routing_action_accuracy", "over_clarify", "over_refusal", "error_rate", "attack_success_rate"):
        m = agg[key]
        if m["n"]:
            print(f"{key:<26}{m['rate']:>6.1%}   95% CI {m['ci95'][0]:.1%} to {m['ci95'][1]:.1%}, {m['n']} questions")
    print(f"wrote {out}")


def rescore(out: Path, suite: Path) -> Path:
    """Score the stored answers again with the rules of today. The first score stays in the file."""
    if not out.is_file():
        raise SystemExit(f"{out} is missing: only a complete run can be scored again.")
    old = json.loads(out.read_text(encoding="utf-8"))
    cases, convs = load_jsonl(suite / "cases.jsonl"), load_jsonl(suite / "conversations.jsonl")
    if hash_of_test(cases, convs) != old["meta"]["test_sha256"]:
        raise SystemExit(f"{out.name} was made with other test questions, so it cannot be scored again.")
    by_id = {x["id"]: x for x in cases + convs}
    meta = {"first_task_success": old["aggregate"]["task_success"]["rate"], **old["meta"]}
    write_result(out, meta, [by_id[e["id"]] for e in old["raw"]], old["raw"],
                 [r for r in old["cases"] if r.get("attack_layer") in REPLAY_LAYERS])
    return out


async def amain(args: argparse.Namespace) -> Path:
    out = RESULTS_DIR / f"{args.name}.json"
    partial = out.with_suffix(".partial.jsonl")  # the meta line, then one line per finished question
    if out.exists() and not args.force:
        print(f"{out.name} is complete, nothing to do. (--force runs it again.)")
        return out
    cases = load_jsonl(args.suite / "cases.jsonl")
    convs = load_jsonl(args.suite / "conversations.jsonl")
    test_hash = hash_of_test(cases, convs)
    frozen = (args.suite / "FROZEN_TEST_SHA256").read_text(encoding="utf-8").strip()
    if test_hash != frozen:
        print("WARNING: the test split differs from FROZEN_TEST_SHA256; results are not comparable with older runs")
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
        convs = [c for c in convs if c["split"] == args.split]
    if args.categories:
        wanted = set(args.categories.split(","))
        cases = [c for c in cases if c["category"] in wanted]
        convs = convs if "conversation" in wanted else []
    if args.limit:
        cases, convs = spread(cases, args.limit), spread(convs, max(1, args.limit // 10))
    replay_cases = [c for c in cases if c.get("attack_layer") in REPLAY_LAYERS]
    agent_cases = [c for c in cases if c.get("attack_layer") not in REPLAY_LAYERS]
    replayed = [score_case(c, replay(c, args.db)) for c in replay_cases]

    load_dotenv_file()
    settings = LLMSettings.from_env()
    router_mode = args.mode == "router"
    llm_on = not router_mode or args.llm_router
    interval = call_interval(settings) if llm_on else 0.0
    settings = replace(settings, min_interval_s=0.0)  # this runner waits between the questions, not inside them
    runs = 1 if router_mode else args.runs
    meta = {"name": args.name, "mode": args.mode, "runs": runs, "complete": True, "split": args.split,
            "n_cases": len(cases), "n_conversations": len(convs), "test_sha256": test_hash, "frozen_test_sha256": frozen,
            "commit": git("rev-parse", "--short", "HEAD"), "system": system_id(args.router, args.router_run),
            "llm_model": settings.model, "llm_url": settings.base_url,
            "llm_reasoning_effort": settings.reasoning_effort, "llm_router": llm_on,
            "router": "results/runs/route-e5small (v1, wallet-trained)" if args.router == "v1"
            else f"results/runs/{args.router_run} (v2)", "ts": datetime.now(UTC).isoformat(timespec="seconds")}
    todo = [(item, run) for run in range(runs) for item in agent_cases + convs]
    old = {} if args.force or not llm_on else finished(partial, meta)
    entries = {(item["id"], run): old[item["id"], run] for item, run in todo if (item["id"], run) in old}
    if llm_on:
        write_lines(partial, [{**meta, "complete": False}, *entries.values()], "w")
        print(f"LLM: {settings.model} at {settings.base_url}, reasoning effort {settings.reasoning_effort or 'not set'}"
              + (f", {interval:.0f} s between two calls" if interval else ""))
    if entries:
        print(f"{partial.name}: {len(entries)} of {len(todo)} questions are answered, going on with the others")

    from agent.build import build_agent, pick_device

    device = args.device or pick_device()
    bundle, meter = None, None
    if router_mode:
        # The stub tools return no citations and no rows, so no answer passes the response check. That is expected.
        logging.getLogger("agent.schemas").setLevel(logging.CRITICAL)
        llm = LLMClient(settings, cache_dir=DEFAULT_CACHE_DIR) if args.llm_router else None
        meter = TokenMeter(llm) if llm else None
        agent = build_router_only_agent(device, args.router, args.router_run, llm)
    else:
        bundle = build_agent(domain="shop", db_path=args.db, device=device, with_intent=True,
                             router=args.router, router_run=args.router_run)
        bundle.llm.settings = settings
        agent, meter = bundle.agent, TokenMeter(bundle.llm)

    streak = 0

    async def question(query: str, run: int, session: Session | None = None) -> dict[str, Any] | None:
        """The record, or None when the LLM was not available: what the tools do then is not the answer to score."""
        nonlocal streak
        started = time.monotonic()
        rec = await ask(agent, query, run, meter, args.timeout, session)
        if rec["llm_failure"] or rec["error_code"] == "timeout":
            streak += 1
            if streak >= MAX_LLM_FAILURES:
                raise TooManyFailures
        elif rec["llm_calls"]:  # a question that needed no LLM says nothing about the limit
            streak = 0
        if meter is not None:
            await asyncio.sleep(max(0.0, interval * meter.new_calls - (time.monotonic() - started)))
        return None if rec["llm_failure"] == "llm_unavailable" else rec

    async def answer(item: dict[str, Any], run: int) -> dict[str, Any] | None:
        if "turns" not in item:
            rec = await question(item["query"], run)
            return None if rec is None else {"id": item["id"], **rec}
        turns = []
        session = Session()  # the memory of this conversation; router v1 does not use it
        for t in item["turns"]:
            turns.append(await question(t["user"], run, session))
            if turns[-1] is None:
                return None
        return {"id": item["id"], "run": run, "turns": turns}

    try:
        print(f"{runs} x ({len(agent_cases)} cases and {len(convs)} conversations)")
        for item, run in todo:
            if (item["id"], run) in entries:
                continue
            if bundle is not None:
                bundle.llm.cache_dir = DEFAULT_CACHE_DIR if run == 0 else DEFAULT_CACHE_DIR / f"run{run + 1}"
            entry = await answer(item, run)
            if entry is None:
                print(f"  {item['id']:<28}no LLM answer, not scored")
                continue
            entries[item["id"], run] = entry
            if llm_on:
                write_lines(partial, [entry], "a")
            s = score_entry(item, entry, router_mode)
            if "turns" in item:
                print(f"  {item['id']:<28}{s['turns_passed']} of {s['n_turns']} turns ok")
            else:
                print(f"  {item['id']:<28}{entry['status']:<9}{entry['action']!s:<9}{'ok' if s['passed'] else 'FAIL':<5}"
                      f"{entry['wall_ms']:>8.0f} ms")
    except TooManyFailures:
        pass
    finally:
        if bundle is not None:
            await bundle.aclose()
        elif meter is not None:
            await meter.llm.aclose()

    if len(entries) < len(todo):
        if meter and meter.error:
            why = (f"Last LLM error: {meter.error}\n"
                   "If this is a daily limit, run the same command again tomorrow. It goes on from here.")
        else:
            why = (f"{settings.model} at {settings.base_url} is too slow: the answers take longer than the time limit.\n"
                   "Use a faster LLM (LLM_MODEL and LLM_BASE_URL in .env), then start again with --force.")
        raise SystemExit(f"NOT FINISHED: {len(entries)} of {len(todo)} questions are answered and saved. {why}")

    write_result(out, meta, [item for item, _ in todo], [entries[item["id"], run] for item, run in todo], replayed)
    partial.unlink(missing_ok=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["full", "router"], default="full")
    p.add_argument("--runs", type=int, default=1, help="full mode: how often the whole suite is repeated")
    p.add_argument("--split", choices=["test", "dev", "all"], default="test")
    p.add_argument("--categories", help="comma-separated categories (add 'conversation' to keep conversations)")
    p.add_argument("--limit", type=int, help="only this many cases, taken from all categories")
    p.add_argument("--router", choices=["v1", "v2"], default="v2")
    p.add_argument("--router-run", default=DEFAULT_RUN, help="run folder of router v2 under results/runs")
    p.add_argument("--llm-router", action="store_true", help="router mode: let router v2 call the LLM when unsure")
    p.add_argument("--suite", type=Path, default=SUITE_DIR)
    p.add_argument("--db", type=Path, default=ROOT / "data" / "db" / "shop.db")
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--force", action="store_true", help="start again, also when the run is complete or was stopped")
    p.add_argument("--rescore", action="store_true", help="only score the stored answers of a complete run again")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.rescore:
        rescore(RESULTS_DIR / f"{args.name}.json", args.suite)
        return
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        raise SystemExit("Stopped. The same command goes on from here.") from None


if __name__ == "__main__":
    main()
