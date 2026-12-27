"""Domain packs: everything that changes when the assistant serves a different business.

The agent, router policy, RAG pipeline and SQL safety layers are shared. A domain only supplies data
(knowledge base, database, SQL allowlist) and wording (brand, assistant role, fixed messages).

* ``shop`` (default from v1.1): Delta Cart, a fictional Egyptian online marketplace. Orders come from
  the Olist dataset remapped to Egypt (docs/data/olist_remap.md).
* ``wallet``: Nile Wallet, the synthetic v1.0 domain, kept so v1 results stay reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from shopdb.build import REFERENCE_DATE as SHOP_REFERENCE_DATE
from shopdb.sql_schema import SHOP_SCHEMA
from sqltool.schema import WALLET_SCHEMA, SqlSchema
from supportdb.seed import REFERENCE_DATE as WALLET_REFERENCE_DATE

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Domain:
    name: str
    brand: str
    brand_ar: str
    official_domain: str
    assistant_role: str       # first line of the RAG system prompt
    kb_dir: Path
    db_path: Path
    dense_cache: Path
    sql_schema: SqlSchema
    reference_date: date
    kb_doc_count: int
    rewrite_queries: bool = False  # Egyptian and Arabizi -> Standard Arabic before the search (rag.dialect)
    router: str = "v1"        # default router; v2 (package routing) knows only the shop
    warmup_query: str = "what's the weather like in Cairo"  # refused by both routers: no LLM call


DOMAINS: dict[str, Domain] = {
    "shop": Domain(
        name="shop",
        brand="Delta Cart",
        brand_ar="دلتا كارت",
        official_domain="deltacart.example",
        assistant_role="You are the customer-support assistant of Delta Cart, an online marketplace in Egypt.",
        kb_dir=ROOT / "data" / "kb_shop" / "docs",
        db_path=ROOT / "data" / "db" / "shop.db",
        dense_cache=ROOT / "data" / "index" / "dense_bge-m3_shop.npz",
        sql_schema=SHOP_SCHEMA,
        reference_date=SHOP_REFERENCE_DATE,
        kb_doc_count=28,
        rewrite_queries=True,
        router="v2",          # since it passed docs/report/phase2_ship_rule.md
    ),
    "wallet": Domain(
        name="wallet",
        brand="Nile Wallet",
        brand_ar="نايل واليت",
        official_domain="nilewallet.example",
        assistant_role="You are the customer-support assistant of Nile Wallet, a digital wallet in Egypt.",
        kb_dir=ROOT / "data" / "kb" / "docs",
        db_path=ROOT / "data" / "db" / "support.db",
        dense_cache=ROOT / "data" / "index" / "dense_bge-m3.npz",
        sql_schema=WALLET_SCHEMA,
        reference_date=WALLET_REFERENCE_DATE,
        kb_doc_count=32,
    ),
}
DEFAULT_DOMAIN = "shop"
OFFICIAL_DOMAINS = frozenset(d.official_domain for d in DOMAINS.values())


def get_domain(name: str = DEFAULT_DOMAIN) -> Domain:
    try:
        return DOMAINS[name]
    except KeyError as exc:
        raise ValueError(f"unknown domain {name!r}; choose one of {sorted(DOMAINS)}") from exc
