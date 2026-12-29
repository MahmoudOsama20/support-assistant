"""The facts of one order that the policies depend on: a fixed query, with no LLM.

Used for questions that need an order and a policy ("Can I still return order 123?"). An LLM that writes SQL often refused
these, because the policy is not in the database. The days are counted here, because the LLM is told not to calculate.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from shopdb.sql_schema import SHOP_SCHEMA
from sqltool.execute import execute_readonly
from sqltool.format import refusal_text

QUERY = """SELECT o.status, o.delivered_at, o.estimated_delivery_date, o.purchased_at,
(SELECT ROUND(SUM(p.amount), 2) FROM payments AS p WHERE p.order_id = o.order_id) AS total_paid,
(SELECT GROUP_CONCAT(DISTINCT p.payment_type) FROM payments AS p WHERE p.order_id = o.order_id) AS payment_types,
(SELECT MAX(p.installments) FROM payments AS p WHERE p.order_id = o.order_id) AS installments,
(SELECT GROUP_CONCAT(DISTINCT pr.category) FROM order_items AS i JOIN products AS pr ON pr.product_id = i.product_id
WHERE i.order_id = o.order_id) AS categories
FROM orders AS o WHERE o.order_id = {order}"""

STATUS_AR = {"created": "تم إنشاؤه", "approved": "تمت الموافقة عليه", "invoiced": "صدرت فاتورته", "processing": "قيد التجهيز",
             "shipped": "تم شحنه", "delivered": "تم توصيله", "canceled": "ملغي", "unavailable": "غير متوفر لدى البائع"}


@dataclass
class OrderFacts:
    """Has the fields of sqltool.generate.SqlOutcome that the agent reads, and ``facts`` for the LLM."""

    status: str
    answer: str
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    refusal_reason: str | None = None
    clarification: str | None = None
    llm_calls: int = 0
    failure_codes: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    facts: str = ""


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value[:10]) if value else None


def _days_en(n: int) -> str:
    return "1 day" if n == 1 else f"{n} days"


def _days_ar(n: int) -> str:
    if n in (1, 2):
        return ("يوم واحد", "يومين")[n - 1]
    return f"{n} أيام" if 3 <= n % 100 <= 10 else f"{n} يومًا"


def sentences(order: int, row: dict[str, Any], today: date) -> tuple[str, str]:
    """The answer for the user in English and in Arabic."""
    status, delivered, due = row["status"], _day(row["delivered_at"]), _day(row["estimated_delivery_date"])
    name = status.replace("_", " ")
    en, ar = [f"Order {order}: {name}."], [f"الطلب {order}: {STATUS_AR.get(status, name)}."]
    if delivered:
        ago = (today - delivered).days
        en = [f"Order {order} was delivered on {delivered}" + (f", {_days_en(ago)} ago." if ago > 0 else ".")]
        ar = [f"تم توصيل الطلب {order} يوم {delivered}" + (f"، منذ {_days_ar(ago)}." if ago > 0 else ".")]
    if due and status not in ("canceled", "unavailable"):
        late = ((delivered or today) - due).days
        if late > 0:
            en.append(f"The estimated delivery date was {due}, so it {'came' if delivered else 'is'} {_days_en(late)} late.")
            ar.append(f"كان موعد التوصيل المتوقع {due}، أي أنه {'وصل متأخرًا' if delivered else 'متأخر'} {_days_ar(late)}.")
        elif not delivered:
            en.append(f"The estimated delivery date is {due}.")
            ar.append(f"موعد التوصيل المتوقع {due}.")
    return " ".join(en), " ".join(ar)


def facts_for_llm(order: int, row: dict[str, Any], today: date) -> str:
    lines = [f"Today: {today}", sentences(order, row, today)[0], f"Status: {row['status']}"]
    if _day(row["delivered_at"]) is None:
        lines.append("Not delivered.")
    if row["total_paid"] is not None:
        lines.append(f"Paid: {row['total_paid']} EGP in total, with {(row['payment_types'] or '').replace(',', ', ')}, "
                     f"installments: {row['installments']}")
    if row["categories"]:
        lines.append(f"Product categories: {row['categories'].replace(',', ', ')}")
    return "\n".join(lines)


async def newest_orders(customer: int, *, db_path: Path, limit: int = 3, timeout_s: float = 2.0) -> list[tuple[int, str, str]]:
    """The newest orders of a customer: number, status, day of the purchase."""
    sql = f"SELECT order_id, status, purchased_at FROM orders ORDER BY purchased_at DESC, order_id DESC LIMIT {int(limit)}"
    result = await asyncio.to_thread(execute_readonly, db_path, sql, timeout_s=timeout_s, schema=SHOP_SCHEMA, customer=customer)
    return [(number, status, bought[:10]) for number, status, bought in result.rows]


async def order_facts(order: int, language: str, *, db_path: Path, today: date, timeout_s: float = 2.0,
                      customer: int | None = None) -> OrderFacts:
    """``customer``: an order of somebody else gives the same answer as an order that does not exist."""
    sql = QUERY.format(order=int(order))
    result = await asyncio.to_thread(execute_readonly, db_path, sql, timeout_s=timeout_s, schema=SHOP_SCHEMA, customer=customer)
    if not result.rows:
        return OrderFacts("answered", refusal_text("no_evidence", language), sql, result.columns)
    row = dict(zip(result.columns, result.rows[0]))
    en, ar = sentences(order, row, today)
    return OrderFacts("answered", ar if language == "ar" else en, sql, result.columns, result.rows, 1,
                      timings_ms={"sql": result.elapsed_ms}, facts=facts_for_llm(order, row, today))
