"""Limits, health checks, metrics and traces of the service."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_service import FakeAgent, make_result, rag_result

from agent.user import User
from service import app as app_module
from service.accounts import AccountStore
from service.app import create_app
from service.limits import Limits, RateLimit
from service.settings import Settings
from service.trace_log import TraceWriter

ASK = {"query": "what is the return policy?"}


def settings(tmp_path, **kw) -> Settings:
    return Settings(_env_file=None, accounts_path=tmp_path / "accounts.db", **kw)


def make_app(tmp_path, agent=None, **kw):
    return create_app(agent=agent or FakeAgent(make_result()), trace_path=tmp_path / "t.jsonl", settings=settings(tmp_path, **kw))


def test_rate_limit_fills_up_again() -> None:
    now = [0.0]
    limit = RateLimit(3, clock=lambda: now[0])
    assert [limit.take("a") for _ in range(4)] == [0, 0, 0, 20] and limit.take("b") == 0
    now[0] = 20.0
    assert limit.take("a") == 0 and limit.take("a") == 20
    assert all(RateLimit(0).take("a") == 0 for _ in range(100))


def test_a_blocked_caller_does_not_use_up_the_limit_of_all() -> None:
    limits = Limits(1, 3, 0, clock=lambda: 0.0)
    assert limits.check("a") is None
    assert [limits.check("a") for _ in range(5)] == [("caller", 60)] * 5
    assert limits.check("b") is None and limits.check("c") is None
    assert limits.check("d") == ("total", 20)


def test_too_many_questions_get_429(tmp_path) -> None:
    AccountStore(tmp_path / "accounts.db").save(User("mona", "customer", 1), "long password")

    class Agent(FakeAgent):
        async def handle(self, raw_query, user=None):
            return self.result

    with TestClient(make_app(tmp_path, Agent(make_result()), rate_limit_caller=3)) as client:
        assert [client.post("/chat", json=ASK).status_code for _ in range(4)] == [200, 200, 200, 429]
        r = client.post("/chat", json=ASK)
        assert r.json()["code"] == "rate_limited" and r.json()["retryable"] and int(r.headers["Retry-After"]) >= 1
        # an account has its own limit, and guessing tokens is limited too
        token = client.post("/login", json={"name": "mona", "password": "long password"}).json()["token"]
        assert client.post("/chat", json=ASK, headers={"Authorization": f"Bearer {token}"}).status_code == 200
        assert client.post("/chat", json=ASK, headers={"Authorization": "Bearer x"}).status_code == 429
        assert 'assistant_limited_total{limit="caller"} 3.0' in client.get("/metrics").text
    assert len((tmp_path / "t.jsonl").read_text().splitlines()) == 4  # a stopped request writes no trace


def test_logins_are_limited_for_each_address(tmp_path) -> None:
    with TestClient(make_app(tmp_path, rate_limit_caller=2)) as client:
        codes = [client.post("/login", json={"name": f"name{i}", "password": "x"}).status_code for i in range(3)]
    assert codes == [401, 401, 429]


def test_busy_when_too_many_requests_are_at_work(tmp_path) -> None:
    with TestClient(make_app(tmp_path, FakeAgent(make_result(), delay=0.5), max_active_requests=1)) as client:
        codes: list[int] = []
        first = threading.Thread(target=lambda: codes.append(client.post("/chat", json=ASK).status_code))
        first.start()
        time.sleep(0.2)
        r = client.post("/chat", json=ASK)
        first.join()
        assert r.status_code == 503 and r.json()["code"] == "busy" and codes == [200]
        assert client.post("/chat", json=ASK).status_code == 200


def test_long_bodies_are_refused(tmp_path) -> None:
    with TestClient(make_app(tmp_path)) as client:
        assert client.post("/chat", json={"query": "x" * 20_000}).status_code == 413


def test_health_while_the_models_load(tmp_path, monkeypatch) -> None:
    go = threading.Event()

    async def close() -> None:
        closed.append(True)

    closed: list[bool] = []
    bundle = SimpleNamespace(agent=FakeAgent(make_result()), aclose=close, resilient=SimpleNamespace(breaker=SimpleNamespace(state="open")),
                             versions={"router": "router-x@abc", "index": "def"})
    monkeypatch.setattr(app_module, "_build_real_agent", lambda *a: go.wait(5) and bundle)
    app = create_app(trace_path=tmp_path / "t.jsonl", settings=settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/livez").status_code == 200 and client.get("/readyz").status_code == 503
        r = client.post("/chat", json=ASK)
        assert r.status_code == 503 and r.json()["code"] == "starting"
        go.set()
        for _ in range(100):
            if client.get("/readyz").status_code == 200:
                break
            time.sleep(0.02)
        assert client.get("/readyz").json() == {"ready": True, "llm": "open", "router": "router-x@abc", "index": "def"}
        assert client.post("/chat", json=ASK).status_code == 200
        text = client.get("/metrics").text
        assert "llm_breaker_state 2.0" in text and "assistant_ready 1.0" in text
        assert 'assistant_versions_info{index="def",router="router-x@abc"} 1.0' in text
        assert json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()[-1])["router"] == "router-x@abc"
    assert closed == [True]


def test_health_when_the_models_cannot_be_loaded(tmp_path, monkeypatch) -> None:
    def fail(*a):
        raise FileNotFoundError("shop.db")

    failed = threading.Event()
    monkeypatch.setattr(app_module, "_build_real_agent", fail)
    with TestClient(create_app(trace_path=tmp_path / "t.jsonl", settings=settings(tmp_path), on_load_failed=failed.set)) as client:
        assert failed.wait(2)
        assert client.get("/livez").status_code == 500 and client.get("/readyz").status_code == 503


def test_metrics_count_and_hold_no_text(tmp_path) -> None:
    result = rag_result(route_basis="single", timings_ms={"rag": 1500.0, "total": 1600.0})
    result.detail["search_ms"] = {"search_wait": 0.0, "search_rerank": 900.0}
    with TestClient(make_app(tmp_path, FakeAgent(result))) as client:
        client.post("/chat", json={"query": "where is order 150100"})
        text = client.get("/metrics").text
    for line in ('assistant_requests_total{action="rag",language="en",status="success"} 1.0',
                 'assistant_step_seconds_bucket{le="1.0",step="search_rerank"} 1.0', 'assistant_step_seconds_count{step="rag"} 1.0',
                 'router_decisions_total{basis="single",route="kb_question"} 1.0', "search_score_count 1.0"):
        assert line in text, line
    assert "150100" not in text and 'step="total"' not in text


def test_spans_have_tokens_and_no_text(tmp_path) -> None:
    import httpx
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from agent.trace import Trace
    from llm.client import LLMCall, LLMClient, LLMSettings

    exporter, provider, calls = InMemorySpanExporter(), TracerProvider(), []
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    reply = {"choices": [{"message": {"content": "secret answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}

    class Agent:
        async def handle(self, raw_query):
            llm = LLMClient(LLMSettings(api_key="k"), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply)), observe=calls.append)
            with Trace().span("rag"):
                await llm.complete("secret system", raw_query)
            await llm.aclose()
            return make_result()

    with TestClient(make_app(tmp_path, Agent())) as client:
        client.post("/chat", json={"query": "secret question"})
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert len(spans) == 3  # none from the web framework, which would hold the address of the visitor
    llm, step, root = spans["chat openai/gpt-oss-120b"], spans["rag"], spans["invoke_agent support-assistant"]
    assert llm.parent.span_id == step.context.span_id and step.parent.span_id == root.context.span_id
    assert llm.attributes["gen_ai.usage.input_tokens"] == 7 and llm.attributes["gen_ai.provider.name"] == "groq"
    assert root.attributes["user.role"] == "guest"
    assert "secret" not in json.dumps([dict(s.attributes) for s in spans.values()])
    assert calls == [LLMCall("openai/gpt-oss-120b", "ok", calls[0].seconds, 7, 2)]


def test_trace_file_starts_again_when_it_is_large(tmp_path) -> None:
    writer = TraceWriter(tmp_path / "t.jsonl", max_bytes=20)
    for i in range(3):
        asyncio.run(writer.write({"n": i, "text": "0123456789"}))
    assert '"n": 2' in (tmp_path / "t.jsonl").read_text() and '"n": 1' in (tmp_path / "t.jsonl.1").read_text()


@pytest.mark.parametrize("kind", ["", "int4"])
def test_unknown_search_models_are_refused(kind) -> None:
    from rag.retriever import load_search_models

    with pytest.raises(ValueError, match="search models"):
        load_search_models("cpu", kind)


def test_batches_of_similar_length_keep_the_order() -> None:
    from rag.rerank import by_length

    texts, batches = ["aaaa", "b", "ccc", "dd", "eeeee"], []

    def run(batch):
        batches.append(batch)
        return [float(len(t)) for t in batch]

    assert by_length(texts, 2, run) == [4.0, 1.0, 3.0, 2.0, 5.0]
    assert batches == [["b", "dd"], ["ccc", "aaaa"], ["eeeee"]]


def test_the_rule_for_the_8_bit_models() -> None:
    from eval.onnx_check import verdict

    def arm(found: int, passed: int, ms: float) -> dict:
        rows = [{"answerable": True, "found": i < found, "passed": True} for i in range(10)]
        rows += [{"answerable": False, "found": False, "passed": i < passed} for i in range(3)]
        return {"dev": rows, "practice": rows, "time": {"median_ms": ms}}

    full = arm(9, 1, 3000)
    assert verdict(full, arm(8, 1, 2000))["ship"]
    assert not verdict(full, arm(7, 1, 1000))["ship"]
    assert not verdict(full, arm(9, 2, 1000))["ship"]
    assert not verdict(full, arm(9, 1, 2100))["ship"]
