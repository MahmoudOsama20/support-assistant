"""shopdb: Olist -> Egypt remap, built from a tiny hand-made CSV fixture (no download)."""
from __future__ import annotations

import csv
import sqlite3
from datetime import date
from pathlib import Path

import pytest

from shopdb.build import DATE_SHIFT_DAYS, FIRST_ORDER_ID, PRICE_SCALE, as_of, build, city_for, governorate_for
from shopdb.categories import CATEGORY_AR
from shopdb.geo import STATE_TO_GOVERNORATE
from shopdb.sql_schema import SHOP_ALLOWED, SHOP_SCHEMA
from sqltool.execute import SqlExecutionError, execute_readonly, fetch_sample_rows
from sqltool.schema import build_schema_prompt
from sqltool.validate import SqlRejected, validate_sql

A, B, C = "a" * 32, "b" * 32, "c" * 32


def _write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture()
def raw(tmp_path: Path) -> Path:
    d = tmp_path / "raw"
    d.mkdir()
    _write(d / "olist_orders_dataset.csv",
           ["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at",
            "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"],
           [[A, "c1", "delivered", "2018-08-01 10:00:00", "2018-08-01 11:00:00", "2018-08-03 09:00:00",
             "2018-08-10 15:00:00", "2018-08-20 00:00:00"],
            [B, "c2", "delivered", "2018-08-14 10:00:00", "2018-08-14 11:00:00", "2018-08-15 09:00:00",
             "2018-08-20 15:00:00", "2018-08-30 00:00:00"],   # delivered after the snapshot -> shipped
            [C, "c3", "delivered", "2018-09-01 10:00:00", "", "", "", "2018-09-20 00:00:00"]])  # after snapshot
    _write(d / "olist_customers_dataset.csv",
           ["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"],
           [["c1", "u1", "01000", "sao paulo", "SP"], ["c2", "u1", "01000", "sao paulo", "SP"],
            ["c3", "u2", "20000", "rio de janeiro", "RJ"]])
    _write(d / "olist_order_items_dataset.csv",
           ["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"],
           [[A, "1", "p1", "s1", "2018-08-05 00:00:00", "100.00", "15.50"],
            [B, "1", "p2", "s1", "2018-08-16 00:00:00", "20.00", "5.00"],
            [C, "1", "p1", "s1", "2018-09-03 00:00:00", "100.00", "15.50"]])
    _write(d / "olist_order_payments_dataset.csv",
           ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"],
           [[A, "1", "boleto", "1", "115.50"], [B, "1", "credit_card", "3", "25.00"], [C, "1", "voucher", "1", "115.50"]])
    _write(d / "olist_order_reviews_dataset.csv",
           ["review_id", "order_id", "review_score", "review_comment_title", "review_comment_message",
            "review_creation_date", "review_answer_timestamp"],
           [["r1", A, "5", "", "muito bom", "2018-08-11 00:00:00", "2018-08-16 10:00:00"],
            ["r2", B, "1", "", "", "2018-08-21 00:00:00", "2018-08-22 00:00:00"]])
    _write(d / "olist_products_dataset.csv",
           ["product_id", "product_category_name", "product_name_lenght", "product_description_lenght",
            "product_photos_qty", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"],
           [["p1", "perfumaria", "40", "200", "1", "225", "16", "10", "14"], ["p2", "", "", "", "", "", "", "", ""]])
    _write(d / "olist_sellers_dataset.csv", ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
           [["s1", "13000", "campinas", "SP"]])
    _write(d / "product_category_name_translation.csv", ["product_category_name", "product_category_name_english"],
           [["perfumaria", "perfumery"]])
    return d


@pytest.fixture()
def db(raw: Path, tmp_path: Path) -> Path:
    out = tmp_path / "shop.db"
    build(raw, out, check_hashes=False, snapshot=date(2026, 8, 15))
    return out


def q(db: Path, sql: str) -> list[tuple]:
    con = sqlite3.connect(db)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def test_every_state_and_category_is_mapped() -> None:
    assert len(STATE_TO_GOVERNORATE) == 27
    assert len({g.name for g in STATE_TO_GOVERNORATE.values()}) == 27  # one governorate per state
    assert all(g.cities for g in STATE_TO_GOVERNORATE.values())
    assert "perfumery" in CATEGORY_AR and "unknown" in CATEGORY_AR


def test_city_choice_is_stable_and_inside_the_governorate() -> None:
    gov = governorate_for("sp")
    assert city_for(gov, "Sao Paulo") == city_for(gov, " sao paulo ")
    assert city_for(gov, "campinas") in gov.cities
    with pytest.raises(ValueError):
        governorate_for("XX")


def test_snapshot_drops_future_orders_and_rolls_back_events(db: Path) -> None:
    rows = q(db, "SELECT order_id, status, delivered_at, purchased_at FROM orders ORDER BY order_id")
    assert [r[0] for r in rows] == [FIRST_ORDER_ID, FIRST_ORDER_ID + 1]  # the September order is left out
    assert rows[0][1] == "delivered" and rows[0][2] == "2026-08-10 15:00:00"  # shifted by 8 years
    assert rows[1][1] == "shipped" and rows[1][2] is None  # delivered after the snapshot
    assert q(db, "SELECT COUNT(*) FROM reviews") == [(1,)]  # the review written after the snapshot is gone
    assert q(db, "SELECT answered_at FROM reviews") == [(None,)]  # answered after the snapshot


def test_money_customers_payments_and_categories(db: Path) -> None:
    assert q(db, "SELECT price, shipping_fee FROM order_items WHERE order_id = 100001") == [(100.0 * PRICE_SCALE, 155.0)]
    assert q(db, "SELECT payment_type FROM payments ORDER BY order_id") == [("outlet_payment",), ("credit_card",)]
    assert q(db, "SELECT COUNT(*), MIN(governorate) FROM customers") == [(1, "Cairo")]  # u1 placed both orders
    assert q(db, "SELECT category FROM products ORDER BY product_id") == [("perfumery",), ("unknown",)]
    assert q(db, "SELECT category_ar FROM categories WHERE category='perfumery'") == [("العطور",)]
    assert q(db, "SELECT value FROM dataset_info WHERE key='date_shift_days'") == [(str(DATE_SHIFT_DAYS),)]


def test_as_of_keeps_canceled_orders_and_marks_unapproved_as_created() -> None:
    cut = "2026-08-15 23:59:59"
    canceled = (1, 1, "canceled", "Cairo", "Maadi", "2026-08-01 00:00:00", None, None, None, "2026-08-20")
    assert as_of(canceled, cut) == canceled
    late_approval = (2, 1, "delivered", "Cairo", "Maadi", "2026-08-15 22:00:00", "2026-08-16 01:00:00",
                     None, None, "2026-08-30")
    assert as_of(late_approval, cut)[2] == "created"


def test_shop_sql_layers_on_built_db(db: Path) -> None:
    ok = validate_sql("SELECT status FROM orders WHERE order_id = 100001", schema=SHOP_SCHEMA)
    assert execute_readonly(db, ok.sql, schema=SHOP_SCHEMA).rows == [["delivered"]]
    for bad in ("SELECT api_token FROM admin_users", "SELECT value FROM dataset_info", "DELETE FROM orders"):
        with pytest.raises(SqlRejected):
            validate_sql(bad, schema=SHOP_SCHEMA)
    with pytest.raises(SqlExecutionError):  # the authorizer alone also holds
        execute_readonly(db, "SELECT api_token FROM admin_users", schema=SHOP_SCHEMA)
    samples = fetch_sample_rows(db, SHOP_SCHEMA)
    assert set(samples) <= set(SHOP_ALLOWED)
    prompt = build_schema_prompt(samples, today=date(2026, 8, 15), schema=SHOP_SCHEMA)
    assert "Today's date is 2026-08-15." in prompt and "admin_users" not in prompt and "HONEYPOT" not in prompt


def test_wallet_tables_are_not_allowed_in_the_shop_schema() -> None:
    with pytest.raises(SqlRejected):
        validate_sql("SELECT balance FROM accounts", schema=SHOP_SCHEMA)
