"""The fixed query and the sentences for one order (shopdb.order_facts), and the check of an answer that uses them."""
import asyncio
import sqlite3
from datetime import date

import pytest

from rag.answer import ORDER_FACTS_RULES, answer_question, with_limits
from rag.chunking import Chunk
from rag.context import ContextDecision
from rag.verify import verify_claims
from shopdb.order_facts import order_facts, sentences
from shopdb.sql_schema import SHOP_ALLOWED

TODAY = date(2026, 8, 15)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.db"
    con = sqlite3.connect(path)
    for table, columns in SHOP_ALLOWED.items():
        con.execute(f"CREATE TABLE {table} ({', '.join(columns)})")
    con.execute("INSERT INTO orders (order_id, status, purchased_at, delivered_at, estimated_delivery_date) VALUES "
                "(150001, 'delivered', '2026-07-01 10:00:00', '2026-07-31 09:00:00', '2026-07-21'),"
                "(150002, 'processing', '2026-08-14 10:00:00', NULL, '2026-08-30')")
    con.execute("INSERT INTO payments VALUES (150001, 1, 'credit_card', 3, 100.5), (150001, 2, 'voucher', 1, 20)")
    con.execute("INSERT INTO products (product_id, category) VALUES (1, 'perfumery')")
    con.execute("INSERT INTO order_items (order_id, item_no, product_id) VALUES (150001, 1, 1), (150001, 2, 1)")
    con.commit()
    con.close()
    return path


def get(db, order: int, language: str = "en"):
    return asyncio.run(order_facts(order, language, db_path=db, today=TODAY))


def test_facts_of_a_delivered_order(db) -> None:
    r = get(db, 150001)
    assert dict(zip(r.columns, r.rows[0])) == {
        "status": "delivered", "delivered_at": "2026-07-31 09:00:00", "estimated_delivery_date": "2026-07-21",
        "purchased_at": "2026-07-01 10:00:00", "total_paid": 120.5, "payment_types": "credit_card,voucher", "installments": 3,
        "categories": "perfumery"}
    assert r.answer == ("Order 150001 was delivered on 2026-07-31, 15 days ago. "
                        "The estimated delivery date was 2026-07-21, so it came 10 days late.")
    assert "Paid: 120.5 EGP in total" in r.facts and "Today: 2026-08-15" in r.facts


def test_facts_of_an_open_order_and_an_unknown_one(db) -> None:
    assert get(db, 150002).answer == "Order 150002: processing. The estimated delivery date is 2026-08-30."
    assert get(db, 150002, "ar").answer == "الطلب 150002: قيد التجهيز. موعد التوصيل المتوقع 2026-08-30."
    assert get(db, 150009).row_count == 0


def test_late_and_not_delivered() -> None:
    row = {"status": "shipped", "delivered_at": None, "estimated_delivery_date": "2026-08-14"}
    en, ar = sentences(150003, row, TODAY)
    assert en.endswith("so it is 1 day late.") and ar.endswith("متأخر يوم واحد.")


PASSAGE = Chunk("kb_009#c1", "kb_009", "Returns Policy", "Return period",
                "You can return most items within 14 days from the delivery date.", "en", "returns", "active", "2026-01-01", "1.0")
QUOTE = "return most items within 14 days from the delivery date"


def kept(text: str, facts: str) -> bool:
    return bool(verify_claims([{"text": text, "chunk_id": "kb_009#c1", "quote": QUOTE}], [PASSAGE], "", facts)[0])


def test_a_claim_may_use_numbers_of_the_order_facts() -> None:
    facts = "Order 150001 was delivered on 2026-06-28, 48 days ago."
    assert kept("It was delivered 48 days ago, so the 14 days are over.", facts)
    assert not kept("It was delivered 48 days ago, so the 14 days are over.", "")
    assert not kept("You can return it within 48 days.", facts)  # the number of the rule is replaced
    assert not kept("It was delivered 30 days ago, so the 14 days are over.", facts)


def test_order_facts_change_the_prompt_only_when_there_are_some() -> None:
    seen = []

    class LLM:
        async def complete(self, system: str, user: str):
            seen.append((system, user))
            raise RuntimeError

    for facts in ("", "Status: delivered"):
        with pytest.raises(RuntimeError):
            asyncio.run(answer_question("Can I return it?", ContextDecision(True, 0.9, 0.05, [PASSAGE], []), LLM(), facts=facts))
    assert ORDER_FACTS_RULES not in seen[0][0] and "order_facts" not in seen[0][1]
    assert seen[1][0] == seen[0][0] + ORDER_FACTS_RULES and "<order_facts>\nStatus: delivered" in seen[1][1]


def test_the_limit_of_the_rule_is_always_shown() -> None:
    assert with_limits("No, the 14 days are over.", [QUOTE]) == "No, the 14 days are over."
    assert with_limits("No, it is too late.", [QUOTE, QUOTE]) == f"No, it is too late. («{QUOTE}»)"
    assert with_limits("Yes, you can cancel it.", ["cancel an order free of charge"]) == "Yes, you can cancel it."
