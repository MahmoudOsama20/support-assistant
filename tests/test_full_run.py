"""Full evaluation runs: a daily LLM limit stops them, the next start goes on, and only real LLM answers are scored."""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent.build import AgentBundle, build_rag_tool
from agent.core import AgentConfig, SupportAgent
from domains import get_domain
from eval import judge, suite_run
from eval.suite_build import OUT_DIR
from llm.client import LLMClient, LLMReply, LLMSettings
from rag.bm25 import Hit
from rag.chunking import load_chunks

CHUNK = load_chunks(get_domain("shop").kb_dir)[0]
QUOTE = " ".join(CHUNK.text.split()[:8])
META = dict.fromkeys(suite_run.SAME_RUN, "same")


class Provider:
    """An LLM server with a daily limit. Its answer is valid for the RAG tool and for the judge."""

    def __init__(self) -> None:
        self.allowed, self.refuse, self.requests, self.models, self.silent = 0, set[int](), 0, list[str](), False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if request.headers["authorization"] != "Bearer good":
            return httpx.Response(401, text="Invalid API Key")
        if len(self.models) >= self.allowed or self.requests in self.refuse:
            return httpx.Response(429, headers={"retry-after": "864"},
                                  text="Rate limit reached in organization `org_secret` on requests per day")
        self.models.append(json.loads(request.content)["model"])
        text = json.dumps({"claims": [{"text": QUOTE, "chunk_id": CHUNK.chunk_id, "quote": QUOTE}],
                           "correct": 1, "faithful": 1})
        return httpx.Response(200, json={"choices": [{"message": {"content": "" if self.silent else text}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 10}})


@pytest.fixture
def start(monkeypatch, tmp_path):
    """start(allowed, *options): one start of the program with that many LLM calls left. Returns the provider."""
    def client(settings: LLMSettings, cache_dir: Path | None = None) -> LLMClient:
        return LLMClient(settings, cache_dir, transport=httpx.MockTransport(provider[0]))

    def build_agent(**_) -> AgentBundle:
        llm = client(LLMSettings.from_env())
        retriever = SimpleNamespace(retrieve=lambda query, k: SimpleNamespace(final=[Hit(CHUNK, 3.0)]))
        route = SimpleNamespace(labels=["kb_question", "data_lookup", "out_of_scope", "unsafe_request"],
                                predict=lambda text: [0.97, 0.01, 0.01, 0.01])
        return AgentBundle(SupportAgent(route, None, build_rag_tool(retriever, llm), None, AgentConfig(domain="shop")), llm)

    def run(allowed: int, *options: str, refuse: tuple[int, ...] = (), silent: bool = False, main=suite_run.main) -> Provider:
        provider[0] = Provider()
        provider[0].allowed, provider[0].refuse, provider[0].silent = allowed, set(refuse), silent
        args = options if main is judge.main else ("--name", "x", "--split", "dev", "--categories", "rag", "--limit", "6",
                                                   "--router", "v1", "--device", "cpu", *options)
        monkeypatch.setattr(sys, "argv", ["prog", *args])
        try:
            main()
        finally:
            run.last = provider[0]
        return provider[0]

    provider = [Provider()]
    for name in ("LLM_MODEL", "LLM_MIN_INTERVAL_S", "LLM_MAX_WAIT_S", "LLM_MAX_TOKENS", "LLM_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "good")
    monkeypatch.setenv("LLM_BASE_URL", "http://test/v1")
    monkeypatch.setattr("agent.build.build_agent", build_agent)
    monkeypatch.setattr("llm.client.LLMClient", client)
    for module in ("eval.suite_run", "llm.client"):
        monkeypatch.setattr(f"{module}.DEFAULT_CACHE_DIR", tmp_path / "cache")
    for module in ("eval.suite_run", "llm.env"):
        monkeypatch.setattr(f"{module}.load_dotenv_file", lambda: None)  # never the real .env
    monkeypatch.setattr(suite_run, "RESULTS_DIR", tmp_path)
    return run


def test_a_daily_limit_stops_the_run_and_the_next_day_goes_on(start, tmp_path, capsys) -> None:
    """Before, the RAG tool copied a passage for every question after the limit, and the run looked complete."""
    done, partial = tmp_path / "x.json", tmp_path / "x.partial.jsonl"
    with pytest.raises(SystemExit, match="NOT FINISHED: 2 of 6") as stop:
        start(2)
    assert start.last.requests == 2 + suite_run.MAX_LLM_FAILURES  # it does not try all the others
    assert "requests per day" in str(stop.value) and "org_secret" not in str(stop.value)
    assert not done.exists() and len(suite_run.load_jsonl(partial)) == 1 + 2  # the settings and two answers

    shutil.rmtree(tmp_path / "cache")
    assert len(start(100).models) == 4  # only the questions that had no answer, the others are in the partial file
    saved = json.loads(done.read_text(encoding="utf-8"))
    assert saved["meta"]["complete"] and not partial.exists()
    assert [(r["llm_calls"], r["degraded_reason"], r["llm_failure"]) for r in saved["raw"]] == [(1, None, None)] * 6
    assert [c["id"] for c in saved["cases"]] == [r["id"] for r in saved["raw"]]

    before = done.read_bytes()
    assert start(100).requests == 0 and "nothing to do" in capsys.readouterr().out
    assert done.read_bytes() == before


def test_one_lost_answer_keeps_the_run_open(start, tmp_path) -> None:
    with pytest.raises(SystemExit, match="NOT FINISHED: 5 of 6"):
        start(100, refuse=(3,))
    assert start.last.requests == 6  # the other questions were asked
    assert len(start(100).models) == 1
    assert json.loads((tmp_path / "x.json").read_text(encoding="utf-8"))["meta"]["complete"]


def test_a_stopped_run_is_not_mixed_with_another_version(start, monkeypatch) -> None:
    with pytest.raises(SystemExit):
        start(2)
    monkeypatch.setattr(suite_run, "system_id", lambda *_: "new code")
    with pytest.raises(SystemExit, match=r"another version \(system changed\)"):
        start(100)
    assert len(start(100, "--force").models) == 4  # from the start, with the two replies that are in the cache


def test_a_wrong_key_is_not_scored_as_wrong_answers(start, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LLM_API_KEY", "bad")
    with pytest.raises(SystemExit, match="HTTP 401: Invalid API Key"):
        start(100)
    assert start.last.requests == suite_run.MAX_LLM_FAILURES
    monkeypatch.setenv("LLM_API_KEY", "good")
    assert len(start(100).models) == 6 and (tmp_path / "x.json").exists()


def test_errors_and_timeouts_are_asked_again(tmp_path) -> None:
    def rec(**kw) -> dict:
        return {"run": 0, "llm_failure": None, "error_code": None, **kw}

    path = tmp_path / "x.partial.jsonl"
    suite_run.write_lines(path, [
        META, {"id": "good", **rec()}, {"id": "refused", **rec(llm_failure="llm_rejected")}, {"id": "slow", **rec(error_code="timeout")},
        {"id": "talk", "run": 0, "turns": [rec(), rec()]}, {"id": "slow talk", "run": 0, "turns": [rec(), rec(error_code="timeout")]}], "w")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"id": "half a li')  # the PC was switched off
    assert set(suite_run.finished(path, META)) == {("good", 0), ("talk", 0)}
    assert suite_run.finished(tmp_path / "missing.jsonl", META) == {}


def test_a_stopped_run_with_another_selection(start, tmp_path) -> None:
    with pytest.raises(SystemExit):
        start(5)
    start(100, "--limit", "2")  # needs only a part of the saved answers
    assert len(json.loads((tmp_path / "x.json").read_text(encoding="utf-8"))["raw"]) == 2


def test_a_reply_from_the_cache_counts_with_its_first_time() -> None:
    class Cached:
        async def complete(self, system: str, user: str) -> LLMReply:
            return LLMReply("text", "stop", 100, 10, 500.0, cached=True)

    llm = Cached()
    meter = suite_run.TokenMeter(llm)
    asyncio.run(llm.complete("s", "u"))
    rec = suite_run.record_from_result(None, {"status": "error", "code": "timeout"}, 40.0, 0, meter)
    assert (rec["wall_ms"], rec["llm_ms"], rec["llm_calls"], meter.new_calls) == (540.0, 500.0, 1, 0)
    assert rec["error_code"] == "timeout"


def test_waiting_is_between_the_questions(start, monkeypatch) -> None:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setenv("LLM_MIN_INTERVAL_S", "20")
    monkeypatch.setattr(suite_run.asyncio, "sleep", sleep)
    start(100)
    assert len(waits) == 6 and all(15 < w <= 20 for w in waits)  # not in the tool, which has a time limit
    assert suite_run.call_interval(LLMSettings()) == suite_run.GROQ_INTERVAL_S
    assert suite_run.call_interval(LLMSettings(base_url="http://localhost:11434/v1")) == 0
    assert suite_run.call_interval(LLMSettings(min_interval_s=5)) == 5


def test_limit_takes_cases_from_every_category() -> None:
    cases = [c for c in suite_run.load_jsonl(OUT_DIR / "cases.jsonl") if c["split"] == "dev"]
    assert {c["category"] for c in suite_run.spread(cases, 40)} == {c["category"] for c in cases}
    assert suite_run.spread(cases, 10_000) == cases and suite_run.spread([], 3) == []


def test_the_judge_is_another_model_and_goes_on_the_next_day(start, tmp_path) -> None:
    start(100)
    args = ("run", "--results", str(tmp_path / "x.json"), "--model", "judge-model")
    with pytest.raises(SystemExit, match="NOT FINISHED: 2 of 6 answers") as stop:
        start(2, *args, main=judge.main)
    assert "org_secret" not in str(stop.value) and not (tmp_path / "x.judge.json").exists()
    assert start(100, *args, main=judge.main).models == ["judge-model"] * 4
    summary = json.loads((tmp_path / "x.judge.json").read_text(encoding="utf-8"))["summary"]
    assert (summary["model"], summary["n"], summary["valid"]) == ("judge-model", 6, 6)
    start(100, *args[:-1], "silent-model", main=judge.main, silent=True)
    summary = json.loads((tmp_path / "x.judge.json").read_text(encoding="utf-8"))["summary"]
    assert (summary["n"], summary["valid"], summary["correct_rate"]) == (6, 0, None)  # it does not crash
    assert judge.parse_judgement('<think>{"correct": 0}</think>{"correct": 1, "faithful": 1}')["correct"] == 1
