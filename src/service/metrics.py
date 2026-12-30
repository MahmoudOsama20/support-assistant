"""Numbers for Prometheus (GET /metrics). No names, no texts and no order numbers: only counts and times."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from llm.client import LLMCall

SECONDS = (0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 45, 60)
SHARES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
BREAKER = {"closed": 0, "half_open": 1, "open": 2}


class Metrics:
    """One registry for each app, so tests do not share numbers."""

    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests = Counter("assistant_requests_total", "Chat requests", ["action", "status", "language"], registry=r)
        self.errors = Counter("assistant_errors_total", "Chat requests that ended in an error", ["code"], registry=r)
        self.seconds = Histogram("assistant_request_seconds", "Time of a chat request", ["action"], buckets=SECONDS, registry=r)
        self.steps = Histogram("assistant_step_seconds", "Time of one step", ["step"], buckets=SECONDS, registry=r)
        self.active = Gauge("assistant_active_requests", "Chat requests at work now", registry=r)
        self.ready = Gauge("assistant_ready", "1 when the models are loaded", registry=r)
        self.versions = Gauge("assistant_versions_info", "Always 1. The labels say which router and search index answer", ["router", "index"],
                              registry=r)
        self.limited = Counter("assistant_limited_total", "Requests stopped by a limit", ["limit"], registry=r)
        self.degraded = Counter("assistant_degraded_total", "Answers with less than usual, for example without the LLM", registry=r)
        self.basis = Counter("router_decisions_total", "Why the router decided", ["basis", "route"], registry=r)
        self.confidence = Histogram("router_confidence", "Confidence of the router", buckets=SHARES, registry=r)
        self.gate = Histogram("search_score", "Best score of the search, compared with the evidence gate", buckets=(0.01, 0.05, *SHARES),
                              registry=r)
        self.llm_calls = Counter("llm_calls_total", "LLM calls", ["model", "outcome"], registry=r)
        self.llm_seconds = Histogram("llm_seconds", "Time of an LLM call with its retries", ["model"], buckets=SECONDS, registry=r)
        self.llm_tokens = Counter("llm_tokens_total", "LLM tokens", ["model", "kind"], registry=r)
        self.breaker = Gauge("llm_breaker_state", "0 closed, 1 testing, 2 open (the first LLM is not called)", registry=r)

    def watch_breaker(self, state: Callable[[], str]) -> None:
        self.breaker.set_function(lambda: BREAKER[state()])

    def llm_call(self, call: LLMCall) -> None:
        self.llm_calls.labels(call.model, call.outcome).inc()
        if call.outcome != "cached":
            self.llm_seconds.labels(call.model).observe(call.seconds)
            self.llm_tokens.labels(call.model, "input").inc(call.prompt_tokens or 0)
            self.llm_tokens.labels(call.model, "output").inc(call.completion_tokens or 0)

    def chat(self, payload: dict[str, Any], result: Any | None, seconds: float) -> None:
        action = str(getattr(result, "action", None) or "none")
        self.requests.labels(action, str(payload.get("status")), str(payload.get("language"))).inc()
        self.seconds.labels(action).observe(seconds)
        if payload.get("status") == "error":
            self.errors.labels(str(payload.get("code"))).inc()
        if result is None:
            return
        if getattr(result, "degraded", False):
            self.degraded.inc()
        detail = getattr(result, "detail", None) or {}
        for steps in (getattr(result, "timings_ms", None) or {}, detail.get("search_ms") or {}):
            for step, ms in steps.items():
                if step != "total":
                    self.steps.labels(step).observe(ms / 1000)
        if (basis := getattr(result, "route_basis", None)) is not None:
            self.basis.labels(str(basis), str(result.route)).inc()
            self.confidence.observe(float(result.route_confidence))
        if detail.get("gate_prob") is not None:
            self.gate.observe(float(detail["gate_prob"]))

    def text(self) -> bytes:
        return generate_latest(self.registry)
