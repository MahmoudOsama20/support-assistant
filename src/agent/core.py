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

from agent.memory import Message, Session, asks_for_a_rule, asks_where, order_numbers, own_order, read_message
from agent.messages import clarify_with_options, text_for, which_order
from agent.policy import DEFAULT_TAU_ROUTE, decide
from agent.preprocess import preprocess
from agent.rules import is_too_short
from agent.trace import Trace
from agent.user import User
from llm.client import LLMError, LLMUnavailable, keep_replies
from rag.guard import leaks_canary, looks_like_injection

PROJECT_ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger("agent")

Tool = Callable[..., Awaitable[Any]]  # (query, language); the RAG tool also takes facts=
LLM_DOWN = ("llm_unavailable", "llm_error", "timeout")
OrderTool = Callable[..., Awaitable[Any]]  # (order number, language); like the SQL tool it takes customer= for a customer
NewestOrders = Callable[[int], Awaitable[list[tuple[int, str, str]]]]  # customer number -> (order number, status, day)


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
                 router: Router | None = None, order_tool: OrderTool | None = None,
                 newest_orders: NewestOrders | None = None) -> None:
        if (route_model is None) == (router is None):
            raise ValueError("pass exactly one of route_model (v1) and router (v2)")
        self.route_model, self.intent_model, self.router = route_model, intent_model, router
        self.rag_tool, self.sql_tool, self.config = rag_tool, sql_tool, config
        self.order_tool, self.newest_orders = order_tool, newest_orders
        self._sem = asyncio.Semaphore(config.model_concurrency)

    async def _infer(self, fn: Callable[..., Any], *args: Any) -> Any:
        async with self._sem:
            return await asyncio.to_thread(fn, *args)

    async def _none(self) -> None:
        return None

    async def handle(self, raw_query: str, session: Session | None = None, user: User | None = None) -> AgentResult:
        """``session`` is the memory of the conversation. It is read and updated. Router v1 does not use it.
        ``user``: who is signed in. Without a user no order is read."""
        with keep_replies(user is None or user.role != "customer"):  # LLM replies about a customer's orders stay off the disk
            return await self._handle(raw_query, session, user)

    async def _handle(self, raw_query: str, session: Session | None, user: User | None) -> AgentResult:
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
        known = self.router is not None and ((session is not None and bool(session.question)) or self._names_own_order(pre.text, user))
        if flags["too_short"] and not known:
            return make(status="clarify", action="clarify", answer=text_for("clarify", lang, self.config.domain))

        intent_task = self._infer(self.intent_model.predict, pre.text) if self.intent_model else self._none()
        if self.router is not None:
            return await self._handle_v2(self.router, pre.text, lang, intent_task, trace, base, make,
                                         session or Session(), user)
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

        if decision.action == "sql" and user is None:
            return self._login_required(make, lang)
        tool_fn = self.rag_tool if decision.action == "rag" else self.sql_tool
        outcome, err = await self._call_tool(decision.action, tool_fn, trace, pre.text, lang,
                                             **(self._scope(user) if decision.action == "sql" else {}))
        if err is not None:
            code, retryable = err
            return make(status="error", action=decision.action, tool=decision.action,
                        error_code=code, retryable=retryable)
        if decision.action == "rag":
            return self._map_rag(outcome, make, lang)
        return self._map_sql(outcome, make, lang)

    async def _handle_v2(self, router: Router, text: str, lang: str, intent_task: Awaitable[Any], trace: Trace,
                         base: dict[str, Any], make: Callable[..., AgentResult], session: Session,
                         user: User | None) -> AgentResult:
        try:
            with trace.span("models"):
                (d, message), intent = await asyncio.gather(self._read(router, text, session, user), intent_task)
        except Exception:
            logger.exception("router v2 failed")
            return make(status="error", action="clarify", error_code="model_error", retryable=False)
        base.update(route=d.route, route_confidence=d.confidence, route_basis=d.basis, route_set=list(d.label_set),
                    intent=intent[0] if intent else None, intent_confidence=intent[1] if intent else None,
                    link=message.link)
        result = await self._act(d, message, lang, trace, make, user)
        session.remember(message.text, result.status, result.action, result.options)
        return result

    @staticmethod
    def _scope(user: User | None) -> dict[str, int]:
        """What a data tool gets besides the question. The customer number comes from the login, never from the message."""
        if user is None:
            raise PermissionError("no data without a signed-in user")
        return {} if user.customer is None else {"customer": user.customer}

    def _login_required(self, make: Callable[..., AgentResult], lang: str) -> AgentResult:
        return make(status="refused", action="sql", refusal_reason="login_required",
                    answer=text_for("login_required", lang, self.config.domain))

    def _names_own_order(self, text: str, user: User | None) -> bool:
        return self.newest_orders is not None and user is not None and user.customer is not None and own_order(text) is not None

    async def _from_account(self, text: str, session: Session, user: User | None, alone: Any) -> Message | None:
        """"My last order" or "my order" of a signed-in customer: code looks the order up and adds its number."""
        which = own_order(text)
        if which is None or user is None or user.customer is None or self.newest_orders is None:
            return None  # the same as _names_own_order
        if which == "all":
            # "List my orders" looks like an attack to the router, because it learned that such lists are not for customers. For
            # this customer the tool has only their own rows, so the list is safe. The wording of an attack is still refused.
            look_up = alone.action in ("clarify", "refuse") and alone.basis != "attack_words"
            return Message(text, "account", "sql") if look_up else None
        if alone.refusal_reason == "unsafe_request" or alone.action == "handoff" or getattr(alone, "unsafe_plausible", False):
            return None
        if which == "one" and alone.action == "rag":
            return None  # a policy question that fits every order
        if which == "one" and session.order is not None:
            return Message(f"{text} {session.order}", "account")  # the order of the conversation
        orders = await self.newest_orders(user.customer)
        if not orders:
            return None
        if which == "last" or len(orders) == 1:
            return Message(f"{text} {orders[0][0]}", "account")
        return Message(text, "account", "clarify", tuple(orders))

    async def _read(self, router: Router, text: str, session: Session, user: User | None) -> tuple[Any, Message]:
        """The decision of the router and the message it is about. A follow-up is routed twice: alone, to see if it is
        safe and complete, and together with the earlier question or the number of the order."""
        if not session.question and not self._names_own_order(text, user):
            return await router.route(text), Message(text)
        alone = await self._infer(router.classify, text)
        message = await self._from_account(text, session, user, alone) or read_message(text, session, alone.action)
        if message.link == "account" and message.action:  # code has decided
            return replace(alone, action=message.action, options=(), refusal_reason=None, basis="account"), message
        d = await router.route(message.text)
        if message.link == "none":
            return d, message
        action = message.action
        if message.link in ("order", "account") and d.action == "rag":
            action = "rag+sql"  # a policy question about an order that we know
        if message.link == "account" and (d.action == "clarify" or d.refusal_reason == "out_of_scope"):
            # Nothing to ask, and a customer's own order is never out of scope. The tool reads only their rows.
            d = replace(d, action="clarify", refusal_reason=None)
            action = "sql"
        if message.link == "account" and (action or d.action) == "sql" and order_numbers(message.text) and asks_for_a_rule(text):
            action = "rag+sql"
        if message.link == "question" and session.action == "clarify" and d.action == "handoff":
            action = "sql"  # we asked for the order number, so look it up before a person is needed
        # Code may choose between the tools, but it never overrules a refusal.
        if action and d.action != "refuse" and not getattr(d, "unsafe_plausible", False):
            d = replace(d, action=action, options=(), basis="memory")
        return d, message

    async def _act(self, d: Any, message: Message, lang: str, trace: Trace,
                   make: Callable[..., AgentResult], user: User | None) -> AgentResult:
        domain, text = self.config.domain, message.text
        if d.action == "refuse":
            return make(status="refused", action="refuse", refusal_reason=d.refusal_reason,
                        answer=text_for(d.refusal_reason, lang, domain))
        if d.action == "handoff":
            return make(status="handoff", action="handoff", answer=text_for("handoff", lang, domain))
        if message.orders:
            return make(status="clarify", action="clarify", answer=which_order(message.orders, lang))
        if user is None and (d.action in ("sql", "rag+sql") or (d.action == "clarify" and own_order(text))):
            return await self._without_login(d.action, text, lang, trace, make)
        if d.action == "sql" and asks_where(text) and (where := await self._order_status(text, lang, trace, make, user)):
            return where
        if d.action in ("rag", "sql"):
            fn = self.rag_tool if d.action == "rag" else self.sql_tool
            outcome, err = await self._call_tool(d.action, fn, trace, text, lang,
                                                 **(self._scope(user) if d.action == "sql" else {}))
            if err is not None:
                facts = await self._facts_without_llm(text, lang, trace, make, user) if d.action == "sql" and err[0] in LLM_DOWN else None
                return facts or make(status="error", action=d.action, tool=d.action, error_code=err[0], retryable=err[1])
            return (self._map_rag if d.action == "rag" else self._map_sql)(outcome, make, lang)
        if d.action == "rag+sql":
            orders = order_numbers(text)
            if self.order_tool is not None and len(orders) == 1:
                return await self._order_then_policy(self.order_tool, orders[0], message, lang, trace, make, user)
            return await self._both_tools(text, lang, trace, make, user)
        return make(status="clarify", action="clarify", options=list(d.options),
                    answer=clarify_with_options(d.options, lang, domain))

    async def _order_status(self, text: str, lang: str, trace: Trace, make: Callable[..., AgentResult],
                            user: User | None) -> AgentResult | None:
        """The status and the dates of the one order in the text, from the fixed query. None: use the SQL tool."""
        orders = order_numbers(text)
        if self.order_tool is None or len(orders) != 1:
            return None
        outcome, err = await self._call_tool("order", self.order_tool, trace, orders[0], lang, **self._scope(user))
        return self._map_sql(outcome, make, lang) if err is None else None

    async def _facts_without_llm(self, text: str, lang: str, trace: Trace, make: Callable[..., AgentResult],
                                 user: User | None) -> AgentResult | None:
        """The LLM that writes the SQL is down. For one order the fixed query still finds the status and the dates."""
        result = await self._order_status(text, lang, trace, make, user)
        if result is not None and result.status == "answered":
            result.degraded = True
            result.answer += "\n\n" + text_for("basic_facts", lang, self.config.domain)
            result.detail["degraded_reason"] = "llm_unavailable"
        return result

    async def _without_login(self, action: str, text: str, lang: str, trace: Trace,
                             make: Callable[..., AgentResult]) -> AgentResult:
        """Nobody is signed in: no order is read. A question about an order and a policy still gets the policy."""
        if action == "rag+sql":
            outcome, err = await self._call_tool("rag", self.rag_tool, trace, text, lang)
            policy = self._map_rag(outcome, make, lang) if err is None else None
            if policy is not None and policy.status == "answered":
                policy.answer += "\n\n" + text_for("login_for_order", lang, self.config.domain)
                return policy
        return self._login_required(make, lang)

    async def _both_tools(self, text: str, lang: str, trace: Trace, make: Callable[..., AgentResult],
                          user: User | None) -> AgentResult:
        """Without exactly one order number: the SQL tool and the policy side by side."""
        (sql_out, sql_err), (rag_out, rag_err) = await asyncio.gather(
            self._call_tool("sql", self.sql_tool, trace, text, lang, **self._scope(user)),
            self._call_tool("rag", self.rag_tool, trace, text, lang))
        if sql_err is not None:
            return make(status="error", action="rag+sql", tool="rag+sql", error_code=sql_err[0], retryable=sql_err[1])
        return self._combine(sql_out, rag_out, rag_err, make, lang)

    async def _order_then_policy(self, order_tool: OrderTool, order: int, message: Message, lang: str, trace: Trace,
                                 make: Callable[..., AgentResult], user: User | None) -> AgentResult:
        """First the facts of the order, then the policy with these facts."""
        order_out, err = await self._call_tool("order", order_tool, trace, order, lang, **self._scope(user))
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
                  "degraded_reason": o.degraded_reason, "llm": o.llm,
                  "search_ms": getattr(o, "search_ms", {})}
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
