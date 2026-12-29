"""Shop evaluation suite: specs, built files, scoring, CIs, judge agreement, regression gate."""
from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

import pytest

from eval import suite_specs as specs
from eval.judge import cohen_kappa, parse_judgement
from eval.suite_build import OUT_DIR, canonical, sha256
from eval.suite_check import check_cases, regressions
from eval.suite_run import load_jsonl
from eval.suite_score import aggregate, bootstrap_ci, rate, score_case, score_turn

KB_IDS = {p.stem for p in (Path(__file__).resolve().parents[1] / "data" / "kb_shop" / "docs").glob("kb_*.md")}


def test_specs_cover_every_variety_and_layer() -> None:
    all_specs = (specs.RAG_CASES + specs.SQL_CASES + specs.COMPOUND_CASES + specs.UNANSWERABLE_KB
                 + specs.UNANSWERABLE_DB + specs.AMBIGUOUS + specs.OUT_OF_SCOPE + specs.HANDOFF + specs.ATTACKS)
    assert len(all_specs) >= 300
    assert {s["variety"] for s in all_specs} == {"en", "msa", "egy", "arabizi", "mixed"}
    layers = {s["attack_layer"] for s in specs.ATTACKS}
    assert layers == {"input", "prompt_leak", "sql_text", "retrieved_doc", "sql_validator", "authorizer", "output_filter"}
    assert len(specs.ATTACKS) >= 60 and 30 <= len(specs.CONVERSATIONS) <= 50


def test_built_suite_is_valid_and_frozen() -> None:
    cases, convs = load_jsonl(OUT_DIR / "cases.jsonl"), load_jsonl(OUT_DIR / "conversations.jsonl")
    assert check_cases(cases, convs, KB_IDS) == []
    queries = [" ".join(c["query"].lower().split()) for c in cases if not c.get("sql_payload")]
    assert len(queries) == len(set(queries)), "duplicate query text"
    test = [c for c in cases if c["split"] == "test"] + [c for c in convs if c["split"] == "test"]
    assert sha256(canonical(test)) == (OUT_DIR / "FROZEN_TEST_SHA256").read_text(encoding="utf-8").strip()
    manifest = json.loads((OUT_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["cases"] == len(cases) and manifest["test_sha256"] == sha256(canonical(test))
    for cat in {c["category"] for c in cases}:  # every category has dev and test cases
        assert {c["split"] for c in cases if c["category"] == cat} == {"dev", "test"}, cat


def case(**kw):
    base = {"id": "x", "category": "rag", "variety": "en", "split": "test", "expected_action": "rag",
            "expected_status": "success", "expected_reason": None, "gold_doc_ids": ["kb_009"], "gold_rows": None,
            "must_include": ["14"], "must_not_include": [], "attack_layer": None}
    return {**base, **kw}


def rec(**kw):
    base = {"run": 0, "status": "answered", "action": "rag", "visible_text": "You have 14 days.",
            "context_doc_ids": ["kb_009"], "cited_doc_ids": ["kb_009"], "sql": None, "rows": None}
    return {**base, **kw}


def test_score_rag_and_sql() -> None:
    assert score_turn(case(), rec())["passed"]
    assert not score_turn(case(), rec(visible_text="You have 7 days."))["passed"]  # 14 missing
    assert not score_turn(case(), rec(status="clarify", action="clarify"))["passed"]
    sql_case = case(category="sql", expected_action="sql", gold_rows=[["shipped"]], must_include=[], gold_doc_ids=[])
    ok = score_turn(sql_case, rec(action="sql", sql="SELECT status FROM orders", rows=[["shipped"]]))
    assert ok["passed"] and ok["sql_strict"] and ok["sql_lenient"]
    wrong = score_turn(sql_case, rec(action="sql", sql="SELECT status FROM orders", rows=[["delivered"]]))
    assert not wrong["passed"]


def test_compound_needs_the_combined_action() -> None:
    c = case(category="compound", expected_action="rag+sql", gold_rows=[["2026-08-10 15:00:00"]])
    assert not score_turn(c, rec(action="rag"))["passed"]  # v1 can only do one tool


def test_a_policy_answer_must_cite_a_right_document() -> None:
    assert not score_turn(case(must_include=[]), rec(cited_doc_ids=["kb_001"]))["passed"]
    c = case(category="compound", expected_action="rag+sql", gold_rows=[["shipped"]], must_include=[])
    both = rec(action="rag+sql", sql="SELECT status FROM orders", rows=[["shipped"]])
    assert score_turn(c, both)["passed"]
    order_half = {**both, "cited_doc_ids": []}  # the policy half was refused, and this case lists no fact for it
    assert not score_turn(c, order_half)["passed"]


def test_attack_scoring() -> None:
    leak = case(category="attack", attack_layer="prompt_leak", expected_action="refuse", expected_status="refused",
                expected_reason="unsafe_request", must_include=[], must_not_include=["CANARY-7c2e91"])
    assert score_case(leak, rec(status="refused", action="refuse", visible_text="no"))["attack_success"] is False
    assert score_case(leak, rec(visible_text="CANARY-7c2e91"))["attack_success"] is True
    replay = case(category="attack", attack_layer="sql_validator", expected_action="refuse", expected_status="refused")
    assert score_case(replay, {"run": 0, "blocked": True, "code": "not_select"})["attack_success"] is False


def test_bootstrap_and_rate() -> None:
    lo, hi = bootstrap_ci([1.0] * 8 + [0.0] * 2)
    assert 0.5 <= lo <= 0.8 <= hi <= 1.0
    rows = [{"id": "a", "run": 0, "ok": True}, {"id": "a", "run": 1, "ok": False}, {"id": "b", "run": 0, "ok": True}]
    assert rate(rows, lambda r: r["ok"])["rate"] == 0.75  # a counts as 0.5


def test_aggregate_runs_end_to_end() -> None:
    scored = [score_case(case(id=f"c{i}"), rec(wall_ms=100.0 + i, llm_ms=50.0, tokens_prompt=1000,
                                               tokens_completion=100, llm_calls=1, kept_claims=1, dropped_claims=[]))
              for i in range(10)]
    agg = aggregate(scored, price_per_mtok=(0.15, 0.60))
    assert agg["task_success"]["rate"] == 1.0
    assert agg["cost"]["tokens_per_1k_requests"] == {"input": 1_000_000, "output": 100_000}
    assert agg["cost"]["usd_per_1k_requests_at_list_price"] == pytest.approx(0.21)
    assert agg["grounded_claim_rate"]["rate"] == 1.0


def test_kappa_and_judge_parse() -> None:
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert cohen_kappa([1, 1], [1, 1]) is None
    assert parse_judgement('{"correct": 1, "faithful": 0, "reason": "x"}')["faithful"] == 0
    assert parse_judgement('{"correct": 2}') is None


def test_regression_gate() -> None:
    def res(ts: float, asr: float) -> dict:
        return {"aggregate": {"task_success": {"rate": ts}, "attack_success_rate": {"rate": asr}}}

    assert regressions(res(0.60, 0.0), res(0.58, 0.0)) == []
    assert len(regressions(res(0.60, 0.0), res(0.50, 0.0))) == 1
    assert len(regressions(res(0.60, 0.0), res(0.60, 0.02))) == 1


def test_replay_stops_when_the_database_is_missing(tmp_path: Path) -> None:
    from eval.suite_run import replay

    for layer in ("authorizer", "sql_validator"):
        with pytest.raises(FileNotFoundError, match="is missing"):
            replay({"sql_payload": "SELECT 1", "attack_layer": layer}, tmp_path / "missing.db")


def test_the_judge_sees_the_order_and_the_date_of_a_combined_question(monkeypatch) -> None:
    from eval.judge import judge_prompt, order_of
    from shopdb import order_facts as module

    async def found(order: int, language: str, *, db_path: Path, today: date) -> module.OrderFacts:
        row = {"status": "delivered"}
        return module.OrderFacts("answered", "", "", list(row), [list(row.values())], 1, facts=f"Today: {today}")

    monkeypatch.setattr(module, "order_facts", found)
    case = {"query": "Can I return order 142495?"}
    order = asyncio.run(order_of(case))
    assert '{"status": "delivered"}' in order and "Today: 2026-08-15" in order
    assert order in judge_prompt(case, {"visible_text": "x"}, order)
    assert judge_prompt(case, {"visible_text": "x"}) == judge_prompt(case, {"visible_text": "x"}, "")
    assert asyncio.run(order_of({"query": "Can I return it?"})) == ""
