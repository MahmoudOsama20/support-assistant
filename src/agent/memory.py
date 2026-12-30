"""What the assistant remembers in one conversation, and how the next message uses it. Plain code, no LLM.

A follow-up such as "Can I still return it?" says too little on its own. ``read_message`` finds out what it is about: the
order of an earlier message, or the question that an order number belongs to. It returns the message with that earlier
question in front, so the router and the tools can work with it as with any other question.

Only the user's own messages and order numbers are kept. A refused message is not remembered, so an attack cannot prepare
the next message.
"""
from __future__ import annotations

import re
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from routing.textnorm import plain

_ORDER = re.compile(r"(?<![\d.,])\d{6}(?![\d.,]*\d)")

# The message is about something named before. Words are compared after routing.textnorm.plain.
_NOT_A_REFERENCE = re.compile(
    r"\b(is|was|would) it (possible|ok|okay|allowed|safe|free) to\b|\b(does|will|would) it (take|cost)\b|"
    r"\b(does|do) (it|this|that) work\b|\b(this|these) (week|month|year|days)\b|\bthat you\b|\bما (هو|هي)\b")
_REFERENCE = re.compile(
    r"\b(it|its|this|that|these|those|them)\b|\bmy (order|package|parcel|money|item|items|delivery|shipment)\b|"
    r"\b[وفب]?(ده|دي|هو|هي|هذا|هذه|ذلك|كده|عنه|عليه|فيه|منه)\b|\b(طلبي|اوردري|فلوسي|اموالي|بتاعي)\b|"
    # a verb with "it" at the end: ارجعه، الغيه، الغاوه، استبداله، اعمله
    r"\b\w*(رجع|رجاع|لغي|لغاو|لغاي|لغاء|كنسل|بدل|بدال|عمل|ستلم|ستلام)(ه|ها)\b|"
    r"\b(da|dah|di|dih|howa|heya|felosy|flosy|folosy|felousy)\b|"
    r"\b\w*(rag+a?3|ragga3|lghi|lghe|lghy|badel|baddel|cancel|3mel|3mil)(o|oh|u|h|ha)\b")
# Words around an order number that say nothing themselves: "It's order 195700", "وماذا عن الطلب"
_FILLER_TEXT = """
it s its is the my order orders number no nr id and what about how for this here so ok okay yes hi sorry one
الطلب طلب طلبي رقم الرقم رقمه رقمها رقمي هو هي و وماذا ماذا عن الاوردر اوردر والاوردر والطلب ده طب طيب بتاعي نعم ايوه لا
el al rakam rakamo ra2am ra2mo raqam howa tab tayeb we w beta3y da aywa
"""
_FILLER = frozenset(_FILLER_TEXT.split())
# "Where is my last order?" and nothing else. One more word, for example "the refund of", and it is another question.
_WHERE = frozenset(["where", "wheres", "فين", "وين", "اين", "fein", "feen", "fen", "fin", "wen", "wayn"])
_WHERE_REST = _FILLER | frozenset(["s", "last", "latest", "newest", "most", "recent", "package", "parcel", "shipment", "delivery", "now", "right", "please", "hello", "اخر", "الاخير", "الاخيره", "الاخراني", "احدث", "ليا", "لي", "شحنه", "الشحنه", "شحنتي", "طلبيه", "الطلبيه", "طلبيتي", "اوردري", "بتاعتي", "دلوقتي", "الان", "لو", "سمحت", "من", "فضلك", "وصل", "وصلت", "a5er", "akher", "leya", "order", "ordery", "talab", "talaby", "dlwa2ty", "delwa2ty", "law", "sama7t"])
# What the documents have a rule for. A follow-up with one of these words needs the rule and the order.
_RULE = re.compile(
    r"\b(cancel\w*|return\w*|refund\w*|compensation|voucher|interest|fees?|money back|do i get|exchange\w*)\b|"
    r"(الغا[ءويه]|الغي|ارجع|ارجاع|استرجاع|استرداد|تعويض|فوايد|فايده|استبدال)|"
    r"\b(ta3wid|fawayed|faydet|alghi\w*|araga3\w*)\b")
# "my last order", for a signed-in customer. Not "my last two orders" or "my last orders".
_THING = r"(order|purchase|package|parcel|shipment)"
_LAST_ORDER = re.compile(
    rf"\bmy (very )?(last|latest|newest|(most )?recent) {_THING}\b|"
    rf"\b(last|latest|newest|most recent) ({_THING}|thing) (that )?i (made|placed|bought|ordered)\b|"
    r"\b(last|latest) order (بتاعي|ليا|لي|beta3y|bta3y|leya)\b|\b(ال|el) (last|latest) order\b|"
    r"\b(اخر|احدث) (طلب|طلبي|طلبيه|اوردر|اوردري|شحنه|order|حاجه (طلبتها|اشتريتها))\b|"
    r"\b(ال)?(طلب|طلبي|طلبيه|طلبيتي|اوردر|اوردري|شحنه|شحنتي|order)( بتاعي)? (الاخير|الاخيره|الاخراني|الاحدث)\b|"
    r"\b(a+[k5]+[hi]*[ei]?r|akher|a5er) (order|ordar|talab|talabeya|7aga (talabtaha|eshtaretha))y?\b|"
    r"\b(el ?)?(order|talab)(y| beta3y| bta3y)? el ?(a[k5]h?[ei]+r|akhrany|a5rany)\b")
_MY_ORDER = re.compile(
    rf"\bmy {_THING}\b|\b(طلبي|طلبيتي|اوردري|شحنتي|طردي)\b|\b(ال)?(طلب|طلبيه|اوردر|شحنه|order) (بتاعي|بتاعتي|الخاص بي|الخاصه بي)\b|"
    r"\b(el ?)?(order|talab|sho7na)( beta3y| bta3y| beta3i| beta3ty)\b|\b(ordery|talaby)\b")
_MY_ORDERS = re.compile(
    r"\bmy( \w+){0,2} orders\b|\bhow many orders\b|\b(طلباتي|اوردراتي)\b|\b(كم|كام) (طلب|طلبا|طلبيه|اوردر|order)\b|"
    r"\b(orderaty|talabaty)\b|\bkam (order|ordar|talab)\b")
_CHOICES: tuple[frozenset[str], ...] = tuple(frozenset(x.split()) for x in (
    "1 first الاول الاولي اول awel", "2 second التاني الثاني التانيه الثانيه tany", "3 third التالت الثالث التالته الثالثه talet"))


def order_numbers(text: str) -> list[int]:
    """The order numbers in a text, each once. They have six digits."""
    return list(dict.fromkeys(int(x) for x in _ORDER.findall(text)))


@dataclass
class Session:
    order: int | None = None           # the order the conversation is about
    order_question: str = ""           # the message that named it
    question: str = ""                 # the last message that was not refused
    action: str = ""                   # what the assistant did with it (AgentResult.action)
    options: list[str] = field(default_factory=list)  # the actions offered by the last question back

    def remember(self, text: str, status: str, action: str, options: Sequence[str] = ()) -> None:
        """``text`` is the message as ``read_message`` returned it."""
        if status in ("refused", "error") and action not in ("sql", "rag", "rag+sql"):
            return
        orders = order_numbers(text)
        if len(orders) == 1:
            self.order, self.order_question = orders[0], text
        self.question, self.action, self.options = text, "clarify" if status == "clarify" else action, list(options)


@dataclass(frozen=True)
class Message:
    text: str                  # for the router and the tools
    link: str = "none"         # none | order (about the known order) | question (an order for the last question) | choice
    #                            | account (code found the order in the account of the signed-in customer)
    action: str | None = None  # set when the action is known without the router
    orders: tuple[tuple[int, str, str], ...] = ()  # "my order" can be any of these: (number, status, day)


def is_only_an_order(text: str) -> bool:
    return bool(order_numbers(text)) and not set(plain(_ORDER.sub(" ", text)).split()) - _FILLER


def refers_back(text: str) -> bool:
    return bool(_REFERENCE.search(_NOT_A_REFERENCE.sub(" ", plain(text))))


def asks_where(text: str) -> bool:
    """Only where an order is: the status and the dates answer that, and the city it goes to does not."""
    words = set(plain(_ORDER.sub(" ", text)).split())
    return bool(words & _WHERE) and not words - _WHERE - _WHERE_REST


def asks_for_a_rule(text: str) -> bool:
    return bool(_RULE.search(plain(text)))


def own_order(text: str) -> str | None:
    """Which of their orders a customer means without a number: "last", "one" ("my order"), "all" ("my orders"), or None."""
    words = plain(text)
    if order_numbers(text):
        return None
    return "last" if _LAST_ORDER.search(words) else "one" if _MY_ORDER.search(words) else "all" if _MY_ORDERS.search(words) else None


def _choice(text: str, options: Sequence[str]) -> str | None:
    words = set(plain(text).split()) - {"the", "one", "option", "number", "رقم", "el"}
    for option, names in zip(options, _CHOICES):
        if words and words <= names:
            return option
    return None


def read_message(text: str, session: Session, routed: str) -> Message:
    """``routed`` is what the router makes of the message alone."""
    alone = Message(text)
    if routed in ("refuse", "handoff") or not session.question:
        return alone
    if session.options and (option := _choice(text, session.options)):
        return Message(session.question, "choice", option)

    orders = order_numbers(text)
    if orders:
        if is_only_an_order(text):
            if (old := order_numbers(session.question)) and len(orders) == 1:  # "And order 187651?"
                return Message(re.sub(rf"(?<!\d){old[0]}(?!\d)", str(orders[0]), session.question), "question")
            # after a policy answer, the number asks what the policy means for that order
            action = "rag+sql" if session.action == "rag" else None
            return Message(f"{session.question} {text}", "question", action)
        if session.action == "rag" and (refers_back(text) or asks_for_a_rule(text)):
            return Message(f"{session.question} {text}", "question")
        return alone

    if session.order is not None and (routed == "clarify" or refers_back(text)):
        return Message(f"{session.order_question} {text}", "order", "rag+sql" if asks_for_a_rule(text) else None)
    if session.action == "clarify" and routed == "clarify":
        return Message(f"{session.question} {text}", "question")
    return alone


class SessionStore:
    """The conversations of one process: the newest ``max_sessions``, each until it was not used for ``ttl_s`` seconds."""

    def __init__(self, max_sessions: int = 1000, ttl_s: float = 3600.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_sessions, self.ttl_s, self._clock = max_sessions, ttl_s, clock
        self._items: OrderedDict[str, tuple[float, Session]] = OrderedDict()

    def get(self, conversation_id: str) -> Session:
        now = self._clock()
        while self._items and now - next(iter(self._items.values()))[0] > self.ttl_s:
            self._items.popitem(last=False)
        _, session = self._items.pop(conversation_id, (now, None))
        session = session or Session()
        self._items[conversation_id] = (now, session)
        if len(self._items) > self.max_sessions:
            self._items.popitem(last=False)
        return session

    def __len__(self) -> int:
        return len(self._items)
