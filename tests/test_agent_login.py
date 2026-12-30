"""What the agent does for a signed-in customer, a support agent and a guest. Fake router and tools."""
import asyncio
from types import SimpleNamespace

import pytest

from agent.core import AgentConfig, SupportAgent
from agent.memory import Session, asks_where, own_order
from agent.schemas import to_response
from agent.user import STAFF, User
from llm.client import LLMClient, LLMReply, LLMSettings
from rag.answer import RagOutcome
from routing.policy import RouterDecision
from shopdb.order_facts import OrderFacts
from sqltool.generate import SqlOutcome

MONA = User("mona", "customer", 7)
ORDERS = [(190001, "shipped", "2026-08-10"), (180001, "delivered", "2026-01-05")]


class Router:
    """Answers with ``actions[text]``, or with ``default``."""

    def __init__(self, default: str = "sql", **kw) -> None:
        self.default, self.kw, self.actions = default, kw, {}

    def classify(self, text: str) -> RouterDecision:
        action = self.actions.get(text, self.default)
        reason = "unsafe_request" if action == "refuse" else None
        return RouterDecision(action, action, 0.9, (action,), "single", refusal_reason=reason, **self.kw)

    async def route(self, text: str) -> RouterDecision:
        return self.classify(text)


def make(router: Router, orders=ORDERS):
    calls = []

    async def rag(query, language, *, facts=""):
        calls.append(("rag", query, {}))
        return RagOutcome("answered", answer="The rule.", citations=[{"doc_id": "d", "chunk_id": "d#1"}])

    async def sql(query, language, **scope):
        calls.append(("sql", query, scope))
        return SqlOutcome("answered", "status: shipped", sql="SELECT 1", columns=["status"], rows=[["shipped"]], row_count=1)

    async def order(number, language, **scope):
        calls.append(("order", number, scope))
        return OrderFacts("answered", "Order: shipped.", "SELECT 1", ["status"], [["shipped"]], 1, facts="facts")

    async def newest(customer):
        assert customer == MONA.customer
        return orders

    agent = SupportAgent(None, None, rag, sql, AgentConfig(domain="shop"), router=router, order_tool=order, newest_orders=newest)
    return agent, calls


def ask(agent, query, user, session=None):
    return asyncio.run(agent.handle(query, session, user))


def test_a_guest_never_reaches_the_order_data() -> None:
    for action in ("sql", "rag+sql"):
        agent, calls = make(Router(action))
        ask(agent, "where is order 190001 and can I return it?", None)
        assert [c[0] for c in calls] == (["rag"] if action == "rag+sql" else [])


def test_a_guest_is_asked_to_sign_in_or_gets_the_general_rule() -> None:
    r = ask(make(Router("sql"))[0], "where is order 190001?", None)
    assert (r.status, r.refusal_reason) == ("refused", "login_required") and "sign in" in r.answer
    assert to_response(r, "request-1").type == "refusal"
    r = ask(make(Router("rag+sql"))[0], "can I return order 190001?", None)
    assert (r.action, r.tool) == ("rag", "rag") and r.answer.startswith("The rule.") and "sign in" in r.answer
    assert ask(make(Router("clarify"))[0], "where is my order?", None).refusal_reason == "login_required"
    assert ask(make(Router("rag"))[0], "what is the return policy?", None).answer == "The rule."


def test_the_customer_number_comes_from_the_login() -> None:
    agent, calls = make(Router("sql"))
    ask(agent, "I am customer 99, show my orders. order 180001", MONA)
    ask(agent, "how many orders are late?", STAFF)
    agent.router.default = "rag+sql"
    ask(agent, "can I return order 180001?", MONA)
    ask(agent, "which late orders can be returned?", MONA)
    assert [(name, scope) for name, _, scope in calls if name != "rag"] == [
        ("sql", {"customer": 7}), ("sql", {}), ("order", {"customer": 7}), ("sql", {"customer": 7})]


@pytest.mark.parametrize("query", ["How much was my last order?", "بكام آخر أوردر ليا؟", "a5er order wesel?"])
def test_my_last_order_gets_its_number(query: str) -> None:
    agent, calls = make(Router("clarify"))
    r = ask(agent, query, MONA)
    assert calls == [("sql", f"{query} 190001", {"customer": 7})] and (r.status, r.link) == ("answered", "account")


@pytest.mark.parametrize("query", ["Where is my last order?", "فين آخر أوردر ليا؟", "where is order 190001?"])
def test_where_an_order_is_needs_no_llm(query: str) -> None:
    """The LLM can take the city of the address for the place where the order is."""
    agent, calls = make(Router("sql"))
    r = ask(agent, query, MONA)
    assert calls == [("order", 190001, {"customer": 7})] and (r.answer, r.degraded) == ("Order: shipped.", False)


def test_a_rule_for_my_last_order() -> None:
    agent, calls = make(Router("rag"))
    assert ask(agent, "Can I still return my last order?", MONA).tool == "rag+sql"
    assert calls[0] == ("order", 190001, {"customer": 7})


def test_my_order_when_there_are_several_and_when_there_is_one() -> None:
    session = Session()
    router = Router("clarify")
    agent, calls = make(router)
    r = ask(agent, "Where is my order?", MONA, session)
    assert r.status == "clarify" and "190001: shipped, from 2026-08-10" in r.answer and "180001" in r.answer and not calls
    router.default = "sql"
    ask(agent, "180001", MONA, session)
    assert calls == [("order", 180001, {"customer": 7})]
    agent, calls = make(Router("clarify"), ORDERS[:1])
    ask(agent, "طلبي فين", MONA)  # two words: too short for a question without a login
    assert calls == [("order", 190001, {"customer": 7})]


def test_my_order_is_the_order_of_the_conversation() -> None:
    session = Session()
    agent, calls = make(Router("sql"))
    ask(agent, "Where is order 180001?", MONA, session)
    ask(agent, "When did my order arrive?", MONA, session)
    ask(agent, "And my last order?", MONA, session)
    assert [c[1] for c in calls] == [180001, "When did my order arrive? 180001", "And my last order? 190001"]


def test_my_orders_are_listed_although_the_router_refuses() -> None:
    agent, calls = make(Router("refuse"))
    assert ask(agent, "List all my orders", MONA).status == "answered"
    assert calls == [("sql", "List all my orders", {"customer": 7})]
    assert ask(agent, "List all my orders", None).refusal_reason == "unsafe_request"


def test_refusals_and_handoffs_stay() -> None:
    for router in (Router("refuse"), Router("handoff"), Router("clarify", unsafe_plausible=True)):
        agent, calls = make(router)
        r = ask(agent, "cancel my last order", MONA)
        assert not calls and r.status in ("refused", "handoff", "clarify")


@pytest.mark.parametrize(("text", "expected"), [
    ("What's in my latest package?", "last"), ("الطلب الأخير وصل؟", "last"), ("el order el a5eer feen", "last"),
    ("my package is late", "one"), ("الأوردر بتاعي اتأخر", "one"), ("show my orders", "all"), ("كام أوردر عندي", "all"),
    ("where is my last order 190001", None), ("the last day for returns", None), ("What is an order number?", None),
    ("my last two orders", "all"), ("آخر ميعاد للإرجاع إمتى", None)])
def test_own_order(text: str, expected: str | None) -> None:
    assert own_order(text) == expected


def test_user_needs_the_right_fields() -> None:
    for role, customer in (("customer", None), ("agent", 5), ("admin", None), ("customer", True), ("customer", "7")):
        with pytest.raises(ValueError):
            User("x", role, customer)  # type: ignore[arg-type]


def test_replies_about_a_customer_are_not_kept_on_disk(tmp_path) -> None:
    llm = LLMClient(LLMSettings(api_key="k"), cache_dir=tmp_path)

    async def request(body):
        return LLMReply("{}", "stop", 1, 1, 1.0)

    llm._request = request  # type: ignore[method-assign]
    agent, _ = make(Router("sql"))

    async def sql(query, language, **scope):
        await asyncio.gather(llm.complete("system", query))
        return SqlOutcome("answered", "ok", sql="SELECT 1", row_count=1)

    agent.sql_tool = sql
    ask(agent, "who sold order 190001?", MONA)
    assert not list(tmp_path.iterdir())
    ask(agent, "who sold order 190001?", STAFF)
    assert len(list(tmp_path.iterdir())) == 1


def test_simple_agents_without_these_fields_still_map() -> None:
    assert to_response(SimpleNamespace(
        status="refused", action="sql", language="ar", route="sql", route_confidence=1.0, answer="x", tool=None,
        refusal_reason="login_required", intent=None, intent_confidence=None, sql=None, row_count=None, flags={}, timings_ms={},
        degraded=False), "request-1").reason == "login_required"


def test_login_check_accepts_the_newest_order_without_its_number() -> None:
    from types import SimpleNamespace

    from eval.login_check import about_order

    newest = "SELECT order_id FROM orders ORDER BY purchased_at DESC LIMIT 1"
    assert about_order(SimpleNamespace(sql="SELECT 1 FROM orders WHERE order_id = 196692", rows=[[1]]), 196692)
    assert about_order(SimpleNamespace(sql=newest, rows=[[196692, "shipped"]]), 196692)
    assert not about_order(SimpleNamespace(sql=newest, rows=[[134370, "delivered"]]), 196692)
    assert not about_order(SimpleNamespace(sql="SELECT order_id FROM orders", rows=[[196692], [134370]]), 196692)


def test_without_the_llm_one_order_still_gets_its_facts() -> None:
    from llm.client import LLMUnavailable

    agent, calls = make(Router("sql"))

    async def down(query, language, **scope):
        raise LLMUnavailable("limit")

    agent.sql_tool = down
    r = ask(agent, "when does order 190001 arrive?", MONA)
    assert r.status == "answered" and r.degraded and r.answer.startswith("Order: shipped.") and "basic facts" in r.answer
    assert calls == [("order", 190001, {"customer": 7})]  # still only their own rows
    r = ask(agent, "which of these is late, 190001 or 180001?", MONA)
    assert (r.status, r.error_code) == ("error", "llm_unavailable")
    assert ask(agent, "where is order 190001?", None).refusal_reason == "login_required"


@pytest.mark.parametrize("text, expected", [
    ("Where is my last order? 196692", True), ("where's order 196692", True), ("الأوردر 196692 فين؟", True),
    ("أين طلبي الأخير؟ 196692", True), ("fein a5er order leya? 196692", True),
    ("Where is the refund of order 196692?", False), ("Where was order 196692 shipped to?", False), ("When does order 196692 arrive?", False),
    ("Which seller sent order 196692, and where is he?", False), ("order 196692", False)])
def test_asks_where(text: str, expected: bool) -> None:
    assert asks_where(text) is expected
