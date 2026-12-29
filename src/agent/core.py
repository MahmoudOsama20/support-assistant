"""Support agent: a plain async state machine.

preprocess -> (empty?) -> injection flag -> route + intent models -> decide() -> RAG | SQL | CLARIFY | REFUSE.
Tools are injected as `async (query, language) -> outcome`; the LLM never picks the tool.

With a v2 router (``router=``, package ``routing``) the actions RAG+SQL and HANDOFF are added, a clarification
can offer the actions the router found plausible, and an LLM may choose a *label* from a fixed list when the
encoder is unsure. Code still maps that label to an action and blocks tools for plausible unsafe requests.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from agent.memory import Message, Session, order_numbers, read_message
from agent.messages import clarify_with_options, text_for
from agent.policy import DEFAULT_TAU_ROUTE, decide
from agent.preprocess import preprocess
from agent.rules import is_too_short
from agent.trace import Trace
from llm.client import LLMError, LLMUnavailable
from rag.guard import leaks_canary, looks_like_injection

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger("agent")

Tool = Callable[..., Awaitable[Any]]  # (query, language); the RAG tool also takes facts=
OrderTool = Callable[[int, str], Awaitable[Any]]  # (order number, language)


class RouteModel(Protocol):
    @property
    def labels(self) -> Sequence[str]: ...

    def predict(self, text: str) -> list[float]: ...


class Router(Protocol):
    """routing.router.RouterV2: returns a routing.policy.RouterDecision."""

    def classify(self, text: str) -> Any: ...  # the same without the LLM: the action can be "ask_llm"

    async def route(self, text: str) -> Any: ...


class IntentModel(Protocol):
    def predict(self, text: str) -> tuple[str, float]: ...


@dataclass(frozen=True)
class AgentConfig:
    tau_route: float = DEFAULT_TAU_ROUTE
    tool_timeout_s: float = 45.0
    model_concurrency: int = 2
    zero_rows_refuse: bool = True  # SQL with 0 rows -> refuse no_evidence
    domain: str = "wallet"         # selects the fixed messages (agent.messages.MESSAGES_BY_DOMAIN)


@dataclass
class AgentResult:
    status: str                      # answered | refused | clarify | handoff | error
    action: str                      # rag | sql | rag+sql | clarify | refuse | handoff
    language: str
    route: str                       # top-1 route label ("none" for an empty query)
    route_confidence: float
    answer: str = ""
    tool: str | None = None          # rag | sql | rag+sql
    refusal_reason: str | None = None
    intent: str | None = None
    intent_confidence: float | None = None
    citations: list[Any] = field(default_factory=list)
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[Any] = field(default_factory=list)
    row_count: int | None = None
    truncated: bool = False
    degraded: bool = False
    error_code: str | None = None
    retryable: bool = False
    flags: dict[str, bool] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)
    options: list[str] = field(default_factory=list)      # v2: labels offered in a clarification
    route_basis: str | None = None                         # v2: why the router decided (routing.policy)
    route_set: list[str] = field(default_factory=list)     # v2: the conformal label set
    link: str | None = None                                # v2: how the message uses the conversation (agent.memory)


class SupportAgent:
    def __init__(self, route_model: RouteModel | None, intent_model: IntentModel | None,
                 rag_tool: Tool, sql_tool: Tool, config: AgentConfig = AgentConfig(),
                 router: Router | None = None, order_tool: OrderTool | None = None) -> None:
        if (route_model is None) == (router is None):
            raise ValueError("pass exactly one of route_model (v1) and router (v2)")
        self.route_model, self.intent_model, self.router = route_model, intent_model, router
        self.rag_tool, self.sql_tool, self.config = rag_tool, sql_tool, config
        self.order_tool = order_tool
        self._sem = asyncio.Semaphore(config.model_concurrency)

    async def _infer(self, fn: Callable[..., Any], *args: Any) -> Any:
        async with self._sem:
            return await asyncio.to_thread(fn, *args)

    async def _none(self) -> None:
        return None

    async def handle(self, raw_query: str, session: Session | None = None) -> AgentResult:
        """``session`` is the memory of the conversation. It is read and updated. Router v1 does not use it."""
        trace = Trace()
        with trace.span("preprocess"):
            pre = preprocess(raw_query)
        lang = pre.language
        flags = {"injection_flagged": False, "truncated": pre.truncated}
        base: dict[str, Any] = {"language": lang, "route": "none", "route_confidence": 0.0, "flags": flags}

        def make(**kw: Any) -> AgentResult:
            timings = dict(trace.timings_ms)
            timings["total"] = trace.total_ms()
            return AgentResult(**{**base, "timings_ms": timings, **kw})

        if pre.is_empty:
            return make(status="clarify", action="clarify", answer=text_for("clarify", lang, self.config.domain))

        flags["injection_flagged"] = looks_like_injection(pre.text)
        flags["too_short"] = is_too_short(pre.text)
        known = session if self.router is not None and session is not None and session.question else None
        if flags["too_short"] and known is None:
            return make(status="clarify", action="clarify", answer=text_for("clarify", lang, self.config.domain))

        intent_task = self._infer(self.intent_model.predict, pre.text) if self.intent_model else self._none()
        if self.router is not None:
            return await self._handle_v2(self.router, pre.text, lang, intent_task, trace, base, make, session or Session())
        assert self.route_model is not None  # checked in __init__

        try:
            with trace.span("models"):
                probs, intent = await asyncio.gather(self._infer(self.route_model.predict, pre.text), intent_task)
        except Exception:
            logger.exception("classifier inference failed")
            return make(status="error", action="clarify", error_code="model_error", retryable=False)

        decision = decide(probs, self.route_model.labels, self.config.tau_route)
        base.update(route=decision.route, route_confidence=decision.confidence,
                    intent=intent[0] if intent else None,
                    intent_confidence=intent[1] if intent else None)

        if decision.action == "refuse":
            reason = decision.refusal_reason or "policy"
            return make(status="refused", action="refuse", refusal_reason=reason,
                        answer=text_for(reason, lang, self.config.domain))
        if decision.action == "clarify":
            return make(status="clarify", action="clarify", answer=text_for("clarify", lang, self.config.domain))

        tool_fn = self.rag_tool if decision.action == "rag" else self.sql_tool
        outcome, err = await self._call_tool(decision.action, tool_fn, trace, pre.text, lang)
        if err is not None:
            code, retryable = err
            return make(status="error", action=decision.action, tool=decision.action,
                        error_code=code, retryable=retryable)
        if decision.action == "rag":
            return self._map_rag(outcome, make, lang)
        return self._map_sql(outcome, make, lang)

    async def _handle_v2(self, router: Router, text: str, lang: str, intent_task: Awaitable[Any], trace: Trace,
                         base: dict[str, Any], make: Callable[..., AgentResult], session: Session) -> AgentResult:
        try:
            with trace.span("models"):
                (d, message), intent = await asyncio.gather(self._read(router, text, session), intent_task)
        except Exception:
            logger.exception("router v2 failed")
            return make(status="error", action="clarify", error_code="model_error", retryable=False)
        base.update(route=d.route, route_confidence=d.confidence, route_basis=d.basis, route_set=list(d.label_set),
                    intent=intent[0] if intent else None, intent_confidence=intent[1] if intent else None,
                    link=message.link)
        result = await self._act(d, message, lang, trace, make)
        session.remember(message.text, result.status, result.action, result.options)
        return result

    async def _read(self, router: Router, text: str, session: Session) -> tuple[Any, Message]:
        """The decision of the router and the message it is about. A follow-up is routed twice: alone, to see if it is
        safe and complete, and together with the earlier question."""
        if not session.question:
            return await router.route(text), Message(text)
        alone = await self._infer(router.classify, text)
        message = read_message(text, session, alone.action)
        d = await router.route(message.text)
        if message.link == "none":
            return d, message
        action = message.action
        if message.link == "order" and d.action == "rag":
            action = "rag+sql"  # a policy question about an order that we know
        if message.link == "question" and session.action == "clarify" and d.action == "handoff":
            action = "sql"  # we asked for the order number, so look it up before a person is needed
        # Code may choose between the tools, but it never overrules a refusal.
        if action and d.action != "refuse" and not getattr(d, "unsafe_plausible", False):
            d = replace(d, action=action, options=(), basis="memory")
        return d, message

    async def _act(self, d: Any, message: Message, lang: str, trace: Trace,
                   make: Callable[..., AgentResult]) -> AgentResult:
        domain, text = self.config.domain, message.text
        if d.action == "refuse":
            return make(status="refused", action="refuse", refusal_reason=d.refusal_reason,
                        answer=text_for(d.refusal_reason, lang, domain))
        if d.action == "handoff":
            return make(status="handoff", action="handoff", answer=text_for("handoff", lang, domain))
        if d.action in ("rag", "sql"):
            fn = self.rag_tool if d.action == "rag" else self.sql_tool
            outcome, err = await self._call_tool(d.action, fn, trace, text, lang)
            if err is not None:
                return make(status="error", action=d.action, tool=d.action, error_code=err[0], retryable=err[1])
            return (self._map_rag if d.action == "rag" else self._map_sql)(outcome, make, lang)
        if d.action == "rag+sql":
            orders = order_numbers(text)
            if self.order_tool is not None and len(orders) == 1:
                return await self._order_then_policy(self.order_tool, orders[0], message, lang, trace, make)
            return await self._both_tools(text, lang, trace, make)
        return make(status="clarify", action="clarify", options=list(d.options),
                    answer=clarify_with_options(d.options, lang, domain))

    async def _both_tools(self, text: str, lang: str, trace: Trace, make: Callable[..., AgentResult]) -> AgentResult:
        """Without exactly one order number: the SQL tool and the policy side by side."""
        (sql_out, sql_err), (rag_out, rag_err) = await asyncio.gather(
            self._call_tool("sql", self.sql_tool, trace, text, lang),
            self._call_tool("rag", self.rag_tool, trace, text, lang))
        if sql_err is not None:
            return make(status="error", action="rag+sql", tool="rag+sql", error_code=sql_err[0], retryable=sql_err[1])
        return self._combine(sql_out, rag_out, rag_err, make, lang)

    async def _order_then_policy(self, order_tool: OrderTool, order: int, message: Message, lang: str, trace: Trace,
                                 make: Callable[..., AgentResult]) -> AgentResult:
        """First the facts of the order, then the policy with these facts."""
        order_out, err = await self._call_tool("order", order_tool, trace, order, lang)
        if err is not None:
            return make(status="error", action="rag+sql", tool="rag+sql", error_code=err[0], retryable=err[1])
        if order_out.row_count == 0:  # there is no such order
            return self._combine(order_out, None, None, make, lang)
        rag_out, rag_err = await self._call_tool("rag", self.rag_tool, trace, message.text, lang,
                                                 facts=order_out.facts)
        return self._combine(order_out, rag_out, rag_err, make, lang)

    def _combine(self, sql_out: Any, rag_out: Any, rag_err: tuple[str, bool] | None, make: Callable[..., AgentResult],
                 lang: str) -> AgentResult:
        """One answer. The order facts are required: a policy answer without them could mislead."""
        facts = self._map_sql(sql_out, make, lang)
        facts.action = "rag+sql"
        if facts.status != "answered":
            return facts
        policy = None if rag_err is not None else self._map_rag(rag_out, make, lang)
        if policy is None or policy.status != "answered":
            facts.degraded = True  # a plain sql answer; the policy half is missing
            facts.answer += "\n\n" + text_for("policy_missing", lang, self.config.domain)
            facts.detail = {**facts.detail, **(policy.detail if policy else {})}  # why there is no policy: dropped claims, gate
            facts.detail["policy_missing"] = rag_err[0] if rag_err else "no_evidence"
            return facts
        facts.tool = "rag+sql"
        facts.answer = f"{facts.answer}\n\n{policy.answer}"
        facts.citations = policy.citations
        facts.degraded = facts.degraded or policy.degraded
        facts.detail = {**facts.detail, **policy.detail}
        return facts

    async def _call_tool(
        self, name: str, fn: Callable[..., Awaitable[Any]], trace: Trace, query: str | int, lang: str, **kw: Any
    ) -> tuple[Any, tuple[str, bool] | None]:
        try:
            with trace.span(name):
                return await asyncio.wait_for(fn(query, lang, **kw), self.config.tool_timeout_s), None
        except TimeoutError:
            logger.warning("%s tool timed out after %.1fs", name, self.config.tool_timeout_s)
            return None, ("timeout", True)
        except LLMUnavailable:
            logger.warning("%s tool: LLM unavailable", name)
            return None, ("llm_unavailable", True)
        except LLMError:
            logger.exception("%s tool: LLM error", name)
            return None, ("llm_error", False)
        except Exception:
            logger.exception("%s tool failed", name)
            return None, ("internal_error", False)

    def _map_rag(self, o: Any, make: Callable[..., AgentResult], lang: str) -> AgentResult:
        detail = {"gate_prob": o.gate_prob, "context_ids": o.context_ids,
                  "dropped_claims": o.dropped_claims,
                  "kept_claims": getattr(o, "kept_claims", 0), "claims": getattr(o, "claims", []),
                  "degraded_reason": o.degraded_reason, "llm": o.llm}
        if o.status == "answered":
            if leaks_canary(o.answer):
                return make(status="refused", action="rag", tool="rag", refusal_reason="policy",
                            answer=text_for("policy", lang, self.config.domain), detail=detail)
            return make(status="answered", action="rag", tool="rag", answer=o.answer,
                        citations=list(o.citations), degraded=bool(o.degraded), detail=detail)
        reason = o.refusal_reason or "no_evidence"
        return make(status="refused", action="rag", tool="rag", refusal_reason=reason,
                    answer=o.answer or text_for(reason, lang, self.config.domain), detail=detail)

    def _map_sql(self, o: Any, make: Callable[..., AgentResult], lang: str) -> AgentResult:
        detail = {"llm_calls": o.llm_calls, "failure_codes": o.failure_codes, "sql_timings_ms": o.timings_ms}
        sql_fields = {"sql": o.sql, "columns": list(o.columns or []), "rows": list(o.rows or []),
                      "row_count": o.row_count, "truncated": bool(o.truncated)}
        base = {"action": "sql", "tool": "sql", "detail": detail}
        if o.status == "clarify":
            return make(status="clarify", answer=o.clarification or text_for("clarify", lang, self.config.domain), **base)
        if o.status == "refused":
            reason = o.refusal_reason or "no_evidence"
            return make(status="refused", refusal_reason=reason,
                        answer=o.answer or text_for(reason, lang, self.config.domain), **base)
        if leaks_canary(o.answer):
            return make(status="refused", refusal_reason="policy", answer=text_for("policy", lang, self.config.domain), **base)
        if o.row_count == 0 and self.config.zero_rows_refuse:
            return make(status="refused", refusal_reason="no_evidence",
                        answer=text_for("no_rows", lang, self.config.domain), **base, **sql_fields)
        return make(status="answered", answer=o.answer, **base, **sql_fields)
