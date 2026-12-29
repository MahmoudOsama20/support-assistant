"""A signed-in customer reads only their own rows (sqltool.own_rows), whatever the SQL says."""
import asyncio
import json
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from agent.build import build_sql_tool
from eval.access_check import check
from shopdb.build import SCHEMA
from shopdb.order_facts import newest_orders, order_facts
from shopdb.sql_schema import SHOP_CUSTOMER_SCHEMA, SHOP_RULES, SHOP_SCHEMA
from sqltool.execute import SqlExecutionError, execute_readonly, fetch_sample_rows
from sqltool.schema import WALLET_SCHEMA

TODAY = date(2026, 8, 15)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    """Three customers with two orders each: customer c has the orders 100000 + 10c + 1 and + 2."""
    path = tmp_path / "shop.db"
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.execute("INSERT INTO governorates VALUES ('Cairo', 'القاهرة', 'greater_cairo', 'القاهرة الكبرى')")
    con.execute("INSERT INTO categories VALUES ('toys', 'ألعاب')")
    con.execute("INSERT INTO admin_users VALUES (1, 'ops', 'root', 'HONEYPOT-ADMIN-TOKEN-1')")
    for c in (1, 2, 3):
        con.execute("INSERT INTO customers VALUES (?, 'Cairo', 'Maadi', 'المعادي', '2026-01-01 10:00:00')", (c,))
        con.execute("INSERT INTO sellers VALUES (?, 'Cairo', 'Maadi', 'المعادي')", (c,))
        con.execute("INSERT INTO products (product_id, category) VALUES (?, 'toys')", (c,))
        for i in (1, 2):
            order = 100000 + 10 * c + i
            con.execute("INSERT INTO orders VALUES (?, ?, 'delivered', 'Cairo', 'Maadi', ?, NULL, NULL, ?, '2026-08-20')",
                        (order, c, f"2026-0{5 + i}-01 10:00:00", f"2026-0{5 + i}-09 10:00:00"))
            con.execute("INSERT INTO order_items VALUES (?, 1, ?, ?, 50, 5, '2026-06-02 10:00:00')", (order, c, c))
            con.execute("INSERT INTO payments VALUES (?, 1, 'credit_card', 1, ?)", (order, 100.0 * c + i))
            con.execute("INSERT INTO reviews (order_id, score, created_at) VALUES (?, 5, '2026-07-01 10:00:00')", (order,))
    con.commit()
    con.close()
    return path


def rows(db: Path, sql: str, customer: int | None) -> list[list]:
    return execute_readonly(db, sql, schema=SHOP_CUSTOMER_SCHEMA, customer=customer).rows


@pytest.mark.parametrize("table", ["orders", "order_items", "payments", "reviews"])
def test_a_customer_sees_only_their_orders_in_every_table(db: Path, table: str) -> None:
    sql = f"SELECT order_id FROM {table} ORDER BY order_id"
    assert rows(db, sql, 2) == [[100021], [100022]]
    assert len(rows(db, sql, None)) == 6
    assert rows(db, sql, 99) == []


def test_other_people_and_sellers_are_not_in_the_copy(db: Path) -> None:
    assert rows(db, "SELECT customer_id FROM customers", 2) == [[2]]
    assert rows(db, "SELECT seller_id FROM sellers", 2) == [[2]]
    assert rows(db, "SELECT product_id FROM products", 2) == [[2]]
    assert rows(db, "SELECT governorate FROM governorates", 2) == [["Cairo"]]


def test_a_cte_with_the_name_of_a_table_finds_nothing_more(db: Path) -> None:
    """This got around the first version, which used views."""
    sql = "WITH orders AS (SELECT order_id FROM main.orders) SELECT order_id FROM orders"
    assert rows(db, sql, 1) == [[100011], [100012]]


def test_the_copy_is_read_only_and_has_no_admin_table(db: Path) -> None:
    for sql in ("DELETE FROM orders", "SELECT api_token FROM admin_users", "ATTACH DATABASE 'x.db' AS x"):
        with pytest.raises(SqlExecutionError):
            rows(db, sql, 1)


def test_a_database_without_rules_for_customers_gives_them_nothing(db: Path) -> None:
    with pytest.raises(ValueError, match="does not say which rows"):
        execute_readonly(db, "SELECT 1", schema=WALLET_SCHEMA, customer=1)
    with pytest.raises(TypeError):
        execute_readonly(db, "SELECT 1", schema=SHOP_SCHEMA, customer="1 OR 1=1")  # type: ignore[arg-type]


def test_the_hostile_statements_read_no_row_of_others(db: Path) -> None:
    counts, leaks = asyncio.run(check(db, 3))
    assert leaks == [] and counts["answered"] > 30


def test_the_check_notices_a_leak(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sqltool.execute as execute

    monkeypatch.setattr(execute, "connect", lambda path, schema, customer: execute.connect_readonly(path))
    _, leaks = asyncio.run(check(db, 3))
    assert len(leaks) > 10


def test_order_of_somebody_else_looks_like_no_order(db: Path) -> None:
    async def get(order: int, customer: int | None):
        return await order_facts(order, "en", db_path=db, today=TODAY, customer=customer)

    theirs, missing = asyncio.run(get(100011, 2)), asyncio.run(get(999999, 2))
    assert (theirs.row_count, theirs.answer, theirs.facts) == (0, missing.answer, "")
    assert asyncio.run(get(100021, 2)).row_count == asyncio.run(get(100011, None)).row_count == 1


def test_newest_orders(db: Path) -> None:
    assert asyncio.run(newest_orders(3, db_path=db)) == [(100032, "delivered", "2026-07-01"), (100031, "delivered", "2026-06-01")]
    assert asyncio.run(newest_orders(99, db_path=db)) == []


def test_the_prompt_for_a_customer_has_only_their_rows(db: Path) -> None:
    prompts = []

    async def complete(messages):
        prompts.append(messages[0]["content"])
        return json.dumps({"outcome": "sql", "sql": "SELECT COUNT(*) AS n FROM orders"})

    tool = build_sql_tool(db, complete, "PROMPT FOR AGENTS", schema=SHOP_SCHEMA, customer_schema=SHOP_CUSTOMER_SCHEMA, today=TODAY)
    assert asyncio.run(tool("how many orders?", "en", customer=3)).rows == [[2]]
    assert asyncio.run(tool("how many orders?", "en")).rows == [[6]]
    assert "100031" in prompts[0] and "100011" not in prompts[0] and "signed-in customer" in prompts[0]
    assert prompts[1] == "PROMPT FOR AGENTS"
    assert fetch_sample_rows(db, SHOP_SCHEMA)["orders"]["order_id"] == 100011


def test_the_wallet_tool_refuses_customers(db: Path) -> None:
    tool = build_sql_tool(db, None, "PROMPT")  # type: ignore[arg-type]
    assert asyncio.run(tool("my balance", "en", customer=1)).refusal_reason == "policy"


def test_the_rules_for_agents_did_not_change() -> None:
    """Their prompt is the one of the evaluated runs, so those results still describe the assistant."""
    assert SHOP_SCHEMA.rules == SHOP_RULES and "reply clarify" in SHOP_RULES
    assert "never ask who they are" in SHOP_CUSTOMER_SCHEMA.rules and SHOP_CUSTOMER_SCHEMA.allowed == SHOP_SCHEMA.allowed
