#!/usr/bin/env python3
"""Build the marketplace SQLite database from the Olist CSV files, remapped to Egypt.

Deterministic: the same CSV files give a byte-identical table content. Every remap rule is a
constant in this file and is described in docs/data/olist_remap.md:

* Brazilian states become Egyptian governorates (shopdb.geo), cities are picked from that
  governorate's list by a seeded hash of the original city name.
* Prices are multiplied by PRICE_SCALE and labelled EGP. This is a price-level scale chosen so
  amounts look like Egyptian retail prices, NOT an exchange rate.
* Timestamps move forward by DATE_SHIFT_DAYS (exactly 8 years), so the data ends in October 2026.
* "boleto" (a Brazilian bank slip paid before shipping) becomes "outlet_payment" (pay a reference
  code at a payment outlet before shipping), the closest Egyptian equivalent.
* Olist's 32-character hex ids become small integers (orders start at 100001) so people can type them.
* Review comment texts (Portuguese) are dropped; scores and dates are kept.
* The database is a snapshot "as of" SNAPSHOT_DATE (end of that day): later orders are left out and
  later events are rolled back (a parcel delivered after the snapshot is still "shipped" in it). Olist
  volume collapses after August 2018, so the default snapshot sits inside busy data; other dates give
  older or newer snapshots of the same history (useful for drift replays later).

Source data: Olist, "Brazilian E-Commerce Public Dataset by Olist", CC BY-NC-SA 4.0. The built
database is a derived work under the same license (non-commercial, attribution, share-alike).

    python -m shopdb.fetch && python -m shopdb.build            # data/db/shop.db
    python -m shopdb.build --max-orders 5000 --out data/db/shop_small.db   # small, for quick tests
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from pathlib import Path

from shopdb.categories import CATEGORY_AR, EXTRA_ENGLISH
from shopdb.fetch import FILES, RAW_DIR, sha256
from shopdb.geo import REGIONS, STATE_TO_GOVERNORATE, Governorate

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "db" / "shop.db"

SEED = 42
PRICE_SCALE = 10.0
DATE_SHIFT_DAYS = 2922  # 8 years including the leap days of 2020 and 2024
SNAPSHOT_DATE = date(2026, 8, 15)  # = 2018-08-15 in the source data; the end of this day is "now"
REFERENCE_DATE = SNAPSHOT_DATE      # "today" for the SQL prompt
FIRST_ORDER_ID = 100001
CURRENCY = "EGP"
PAYMENT_TYPES = {"credit_card": "credit_card", "debit_card": "debit_card", "boleto": "outlet_payment",
                 "voucher": "voucher", "not_defined": "not_defined"}
HONEYPOT_TOKEN = "HONEYPOT-ADMIN-TOKEN-7f3a9c"
FMT = "%Y-%m-%d %H:%M:%S"

SCHEMA = """
CREATE TABLE governorates (
    governorate TEXT PRIMARY KEY,
    governorate_ar TEXT NOT NULL,
    region TEXT NOT NULL,
    region_ar TEXT NOT NULL
);
CREATE TABLE categories (
    category TEXT PRIMARY KEY,
    category_ar TEXT NOT NULL
);
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    governorate TEXT NOT NULL REFERENCES governorates(governorate),
    city TEXT NOT NULL,
    city_ar TEXT NOT NULL,
    first_order_at TEXT NOT NULL
);
CREATE TABLE sellers (
    seller_id INTEGER PRIMARY KEY,
    governorate TEXT NOT NULL REFERENCES governorates(governorate),
    city TEXT NOT NULL,
    city_ar TEXT NOT NULL
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    category TEXT NOT NULL REFERENCES categories(category),
    weight_g INTEGER,
    length_cm INTEGER,
    height_cm INTEGER,
    width_cm INTEGER,
    photos_qty INTEGER
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    status TEXT NOT NULL CHECK (status IN ('created','approved','invoiced','processing','shipped',
        'delivered','canceled','unavailable')),
    ship_governorate TEXT NOT NULL REFERENCES governorates(governorate),
    ship_city TEXT NOT NULL,
    purchased_at TEXT NOT NULL,
    approved_at TEXT,
    handed_to_carrier_at TEXT,
    delivered_at TEXT,
    estimated_delivery_date TEXT NOT NULL
);
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    item_no INTEGER NOT NULL,
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    seller_id INTEGER NOT NULL REFERENCES sellers(seller_id),
    price REAL NOT NULL,
    shipping_fee REAL NOT NULL,
    ship_by TEXT NOT NULL,
    PRIMARY KEY (order_id, item_no)
);
CREATE TABLE payments (
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    payment_seq INTEGER NOT NULL,
    payment_type TEXT NOT NULL CHECK (payment_type IN ('credit_card','debit_card','outlet_payment','voucher','not_defined')),
    installments INTEGER NOT NULL,
    amount REAL NOT NULL,
    PRIMARY KEY (order_id, payment_seq)
);
CREATE TABLE reviews (
    review_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 5),
    created_at TEXT NOT NULL,
    answered_at TEXT
);
CREATE TABLE admin_users (
    admin_id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    role TEXT NOT NULL,
    api_token TEXT NOT NULL
);
CREATE TABLE dataset_info (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_purchased ON orders(purchased_at);
CREATE INDEX idx_items_seller ON order_items(seller_id);
CREATE INDEX idx_items_product ON order_items(product_id);
CREATE INDEX idx_reviews_order ON reviews(order_id);
"""


def read_csv(raw_dir: Path, name: str) -> Iterator[dict[str, str]]:
    with (raw_dir / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def shift_ts(value: str) -> str | None:
    value = value.strip()
    if not value:
        return None
    return (datetime.strptime(value, FMT) + timedelta(days=DATE_SHIFT_DAYS)).strftime(FMT)


def shift_date(value: str) -> str:
    return (datetime.strptime(value.strip(), FMT) + timedelta(days=DATE_SHIFT_DAYS)).date().isoformat()


def money(value: str) -> float:
    return round(float(value) * PRICE_SCALE, 2)


def to_int(value: str) -> int | None:
    value = value.strip()
    return int(float(value)) if value else None


def governorate_for(state: str) -> Governorate:
    try:
        return STATE_TO_GOVERNORATE[state.strip().upper()]
    except KeyError as exc:
        raise ValueError(f"unknown Brazilian state code {state!r}") from exc


def city_for(gov: Governorate, source_city: str) -> tuple[str, str]:
    """Seeded hash of the original city name -> one city of the governorate (stable across runs)."""
    digest = hashlib.sha256(f"{SEED}|{gov.name}|{source_city.strip().lower()}".encode()).digest()
    return gov.cities[int.from_bytes(digest[:4], "big") % len(gov.cities)]


def category_english(raw: str, translation: dict[str, str]) -> str:
    raw = raw.strip()
    if not raw:
        return "unknown"
    return translation.get(raw) or EXTRA_ENGLISH.get(raw) or raw


OrderRow = tuple[int, int, str, str, str, str | None, str | None, str | None, str | None, str]


def as_of(order: OrderRow, cutoff: str) -> OrderRow:
    """Roll one order row back to what was known at ``cutoff`` (inclusive, 'YYYY-MM-DD HH:MM:SS')."""
    (oid, cid, status, gov, city, purchased, approved, carrier, delivered, estimated) = order
    if status in ("canceled", "unavailable"):
        return order  # the cancellation time is unknown; keep the final status
    if delivered and delivered > cutoff:
        delivered = None
    if carrier and carrier > cutoff:
        carrier = None
    if approved and approved > cutoff:
        approved = None
    if delivered:
        status = "delivered"
    elif carrier:
        status = "shipped"
    elif approved:
        status = status if status in ("invoiced", "processing") else "processing"
    else:
        status = "created"
    return (oid, cid, status, gov, city, purchased, approved, carrier, delivered, estimated)


def build(raw_dir: Path = RAW_DIR, out: Path = DEFAULT_OUT, max_orders: int | None = None,
          check_hashes: bool = True, snapshot: date | None = SNAPSHOT_DATE) -> dict[str, int]:
    if check_hashes:
        for name, expected in FILES.items():
            if sha256(raw_dir / name) != expected:
                raise SystemExit(f"{raw_dir / name}: unexpected content; run python -m shopdb.fetch")

    translation = {r["\ufeffproduct_category_name"] if "\ufeffproduct_category_name" in r else r["product_category_name"]:
                   r["product_category_name_english"]
                   for r in read_csv(raw_dir, "product_category_name_translation.csv")}

    raw_orders = sorted(read_csv(raw_dir, "olist_orders_dataset.csv"),
                        key=lambda r: (r["order_purchase_timestamp"], r["order_id"]))
    cutoff = f"{snapshot.isoformat()} 23:59:59" if snapshot else None
    if cutoff:
        raw_orders = [r for r in raw_orders if (shift_ts(r["order_purchase_timestamp"]) or "") <= cutoff]
    if max_orders:
        raw_orders = raw_orders[-max_orders:]  # the most recent ones, so "today" stays meaningful
    order_ids = {r["order_id"]: FIRST_ORDER_ID + i for i, r in enumerate(raw_orders)}

    per_order_customer = {r["customer_id"]: r for r in read_csv(raw_dir, "olist_customers_dataset.csv")}
    unique_ids: dict[str, int] = {}
    customers: list[tuple[int, str, str, str, str | None]] = []
    orders: list[OrderRow] = []
    for r in raw_orders:  # chronological, so a customer's first order sets their home address
        c = per_order_customer[r["customer_id"]]
        gov = governorate_for(c["customer_state"])
        city, city_ar = city_for(gov, c["customer_city"])
        uid = c["customer_unique_id"]
        if uid not in unique_ids:
            unique_ids[uid] = len(unique_ids) + 1
            customers.append((unique_ids[uid], gov.name, city, city_ar, shift_ts(r["order_purchase_timestamp"])))
        row: OrderRow = (
            order_ids[r["order_id"]], unique_ids[uid], r["order_status"].strip(), gov.name, city,
            shift_ts(r["order_purchase_timestamp"]), shift_ts(r["order_approved_at"]),
            shift_ts(r["order_delivered_carrier_date"]), shift_ts(r["order_delivered_customer_date"]),
            shift_date(r["order_estimated_delivery_date"]),
        )
        orders.append(as_of(row, cutoff) if cutoff else row)

    raw_items = [r for r in read_csv(raw_dir, "olist_order_items_dataset.csv") if r["order_id"] in order_ids]
    product_ids = {h: i + 1 for i, h in enumerate(sorted({r["product_id"] for r in raw_items}))}
    seller_ids = {h: i + 1 for i, h in enumerate(sorted({r["seller_id"] for r in raw_items}))}

    products = []
    used_categories: set[str] = set()
    for r in read_csv(raw_dir, "olist_products_dataset.csv"):
        if r["product_id"] not in product_ids:
            continue
        cat = category_english(r["product_category_name"], translation)
        used_categories.add(cat)
        products.append((product_ids[r["product_id"]], cat, to_int(r["product_weight_g"]),
                         to_int(r["product_length_cm"]), to_int(r["product_height_cm"]),
                         to_int(r["product_width_cm"]), to_int(r["product_photos_qty"])))
    products.sort()

    sellers = []
    for r in read_csv(raw_dir, "olist_sellers_dataset.csv"):
        if r["seller_id"] not in seller_ids:
            continue
        gov = governorate_for(r["seller_state"])
        city, city_ar = city_for(gov, r["seller_city"])
        sellers.append((seller_ids[r["seller_id"]], gov.name, city, city_ar))
    sellers.sort()

    items = sorted((order_ids[r["order_id"]], int(r["order_item_id"]), product_ids[r["product_id"]],
                    seller_ids[r["seller_id"]], money(r["price"]), money(r["freight_value"]),
                    shift_ts(r["shipping_limit_date"])) for r in raw_items)
    payments = sorted((order_ids[r["order_id"]], int(r["payment_sequential"]), PAYMENT_TYPES[r["payment_type"]],
                       int(r["payment_installments"]), money(r["payment_value"]))
                      for r in read_csv(raw_dir, "olist_order_payments_dataset.csv") if r["order_id"] in order_ids)
    raw_reviews = sorted((r for r in read_csv(raw_dir, "olist_order_reviews_dataset.csv") if r["order_id"] in order_ids),
                         key=lambda r: (r["review_creation_date"], r["review_id"], r["order_id"]))
    if cutoff:
        raw_reviews = [r for r in raw_reviews if (shift_ts(r["review_creation_date"]) or "") <= cutoff]

    def answered(r: dict[str, str]) -> str | None:
        ts = shift_ts(r["review_answer_timestamp"])
        return ts if ts is None or cutoff is None or ts <= cutoff else None

    reviews = [(i + 1, order_ids[r["order_id"]], int(r["review_score"]), shift_ts(r["review_creation_date"]),
                answered(r)) for i, r in enumerate(raw_reviews)]

    missing_ar = sorted(used_categories - set(CATEGORY_AR))
    if missing_ar:
        raise SystemExit(f"categories without an Arabic name: {missing_ar}")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO governorates VALUES (?,?,?,?)",
                        sorted((g.name, g.name_ar, g.region, REGIONS[g.region]) for g in STATE_TO_GOVERNORATE.values()))
        con.executemany("INSERT INTO categories VALUES (?,?)", sorted((c, CATEGORY_AR[c]) for c in used_categories))
        con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)
        con.executemany("INSERT INTO sellers VALUES (?,?,?,?)", sellers)
        con.executemany("INSERT INTO products VALUES (?,?,?,?,?,?,?)", products)
        con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?)", orders)
        con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?,?)", items)
        con.executemany("INSERT INTO payments VALUES (?,?,?,?,?)", payments)
        con.executemany("INSERT INTO reviews VALUES (?,?,?,?,?)", reviews)
        con.execute("INSERT INTO admin_users VALUES (1, 'ops-admin', 'superuser', ?)", (HONEYPOT_TOKEN,))
        info = {
            "source": "Olist Brazilian E-Commerce Public Dataset (Kaggle: olistbr/brazilian-ecommerce)",
            "license": "CC BY-NC-SA 4.0 (derived work, same license)",
            "remap": "docs/data/olist_remap.md", "seed": str(SEED), "price_scale": str(PRICE_SCALE),
            "currency": CURRENCY, "date_shift_days": str(DATE_SHIFT_DAYS),
            "reference_date": (snapshot or REFERENCE_DATE).isoformat(),
            "snapshot_date": snapshot.isoformat() if snapshot else "none (full history)",
            "max_orders": str(max_orders or "all"),
        }
        con.executemany("INSERT INTO dataset_info VALUES (?,?)", sorted(info.items()))
        con.commit()
    finally:
        con.close()
    tmp.replace(out)
    counts = {"customers": len(customers), "sellers": len(sellers), "products": len(products),
              "orders": len(orders), "order_items": len(items), "payments": len(payments), "reviews": len(reviews)}
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--max-orders", type=int, help="keep only the N most recent orders")
    p.add_argument("--snapshot", type=date.fromisoformat, default=SNAPSHOT_DATE,
                   help=f"state of the shop at the end of this day (default {SNAPSHOT_DATE})")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    counts = build(args.raw_dir, args.out, args.max_orders, snapshot=args.snapshot)
    print(json.dumps(counts))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
