"""Wire the real models and tools into a SupportAgent (used by the CLI now, the FastAPI lifespan later)."""
from __future__ import annotations

import asyncio
import contextvars
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from agent.core import AgentConfig, NewestOrders, OrderTool, SupportAgent, Tool
from domains import DEFAULT_DOMAIN, get_domain
from llm.client import DEFAULT_CACHE_DIR, LLMCall, LLMClient, LLMSettings
from llm.env import load_dotenv_file
from llm.fallback import ResilientLLM, backup_settings, with_backup
from rag.answer import DEFAULT_ROLE, LLMLike, RagOutcome, answer_question
from rag.context import CONTEXT_FETCH, DEFAULT_TAU, build_context
from rag.dates import name_last_year
from routing.llm_router import LLMRouter
from routing.router import DEFAULT_RUN, RUNS, load_router, model_id
from shopdb.order_facts import OrderFacts, newest_orders, order_facts
from shopdb.sql_schema import SHOP_CUSTOMER_SCHEMA
from sqltool.execute import fetch_sample_rows
from sqltool.format import refusal_text
from sqltool.generate import SqlOutcome, answer_sql_question
from sqltool.llm_adapter import Complete, make_complete_from
from sqltool.schema import WALLET_SCHEMA, SqlSchema, build_schema_prompt

if TYPE_CHECKING:
    from rag.retriever import HybridRetriever, RetrievalResult

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DB = get_domain(DEFAULT_DOMAIN).db_path


def pick_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def build_rag_tool(retriever: HybridRetriever, llm: LLMLike, *, tau: float = DEFAULT_TAU,
                   assistant_role: str = DEFAULT_ROLE, today: date | None = None) -> Tool:
    """retrieve (blocking, one at a time) -> evidence gate -> grounded answer."""
    # One search at a time, in a thread of its own. A request that gives up leaves the queue. With a semaphore and the shared threads it
    # left a running search behind, the next one started beside it, and under load the searches took all threads and nothing was answered.
    searcher = ThreadPoolExecutor(1, thread_name_prefix="search")

    def search(query: str, asked: float) -> tuple[RetrievalResult, float]:
        return retriever.retrieve(query, CONTEXT_FETCH), (time.perf_counter() - asked) * 1000

    async def rag_tool(query: str, language: str, *, facts: str = "") -> RagOutcome:
        """``facts``: the facts of the order that the question is about, for the LLM."""
        query = name_last_year(query, today)
        with_context = contextvars.copy_context().run  # a trace needs it: the search belongs to this request
        res, total_ms = await asyncio.get_running_loop().run_in_executor(searcher, with_context, search, query, time.perf_counter())
        ctx = build_context(res.final, query, tau=tau)
        outcome = await answer_question(query, ctx, llm, assistant_role=assistant_role, facts=facts)
        if isinstance(outcome, RagOutcome):
            outcome.search_ms = {"search_wait": max(0.0, total_ms - sum(res.timings_ms.values())), **{f"search_{k}": v for k, v in res.timings_ms.items()}}
        return outcome

    return rag_tool


def build_sql_tool(db_path: Path, complete: Complete, schema_prompt: str, *, timeout_s: float = 2.0,
                   schema: SqlSchema = WALLET_SCHEMA, customer_schema: SqlSchema | None = None,
                   today: date | None = None) -> Tool:
    """``schema_prompt`` and ``schema`` are for support agents. A customer gets ``customer_schema`` and only their own rows;
    without it (the wallet) customers get no data."""
    async def sql_tool(query: str, language: str, *, customer: int | None = None) -> SqlOutcome:
        lang = "ar" if language == "ar" else "en"
        if customer is not None:
            if customer_schema is None or today is None:
                return SqlOutcome("refused", refusal_text("policy", lang), refusal_reason="policy")
            examples = await asyncio.to_thread(fetch_sample_rows, db_path, customer_schema, customer)
            prompt = build_schema_prompt(examples, today=today, schema=customer_schema)
            return await answer_sql_question(query, prompt, db_path, complete, language=lang, timeout_s=timeout_s,
                                             schema=customer_schema, customer=customer)
        return await answer_sql_question(query, schema_prompt, db_path, complete,
                                         language=lang, timeout_s=timeout_s, schema=schema)

    return sql_tool


def build_order_tool(db_path: Path, today: date) -> OrderTool:
    async def order_tool(order: int, language: str, *, customer: int | None = None) -> OrderFacts:
        return await order_facts(order, language, db_path=db_path, today=today, customer=customer)

    return order_tool


def build_newest_orders(db_path: Path) -> NewestOrders:
    async def newest(customer: int) -> list[tuple[int, str, str]]:
        return await newest_orders(customer, db_path=db_path)

    return newest


@dataclass
class AgentBundle:
    agent: SupportAgent
    llm: LLMClient
    resilient: ResilientLLM | None = None  # in the service: the breaker and the backup around ``llm``
    versions: dict[str, str] = field(default_factory=dict)  # which router and which search index answer now

    async def aclose(self) -> None:
        await (self.resilient or self.llm).aclose()


def build_agent(*, config: AgentConfig | None = None, domain: str = DEFAULT_DOMAIN,
                db_path: Path | None = None, device: str | None = None, with_intent: bool = True,
                today: date | None = None, router: str | None = None, router_run: str = DEFAULT_RUN,
                search_models: str = "auto", resilient: bool = False,
                observe: Callable[[LLMCall], None] | None = None,
                transport: httpx.AsyncBaseTransport | None = None,
                backup_transport: httpx.AsyncBaseTransport | None = None) -> AgentBundle:
    """Wire the real models for one domain pack. ``db_path``, ``today`` and ``router`` default to the pack's own.
    ``router="v2"`` uses results/runs/<router_run> (package ``routing``), trained for the shop domain only.
    ``resilient``: for the service, with the circuit breaker and the backup LLM (llm.fallback). An evaluation leaves it out, so
    the answers of two models never mix in one score.
    ``transport`` and ``backup_transport``: another way to the first LLM and to the backup, used by the public demo."""
    pack = get_domain(domain)
    router = router or pack.router
    if router not in ("v1", "v2"):
        raise ValueError(f"router must be v1 or v2, got {router!r}")
    if router == "v2" and pack.name != "shop":
        raise ValueError("router v2 is trained for the shop domain only")
    config = config or AgentConfig(domain=pack.name)
    if config.domain != pack.name:
        raise ValueError(f"AgentConfig.domain={config.domain!r} but domain={pack.name!r}")
    db_path = db_path or pack.db_path
    today = today or pack.reference_date
    load_dotenv_file()
    settings = LLMSettings.from_env()
    if not settings.api_key:
        raise RuntimeError("no API key: set LLM_API_KEY or GROQ_API_KEY (in .env or the environment)")
    if not db_path.is_file():
        raise FileNotFoundError(f"{db_path} missing: build it (shop: python -m shopdb.fetch && python -m shopdb.build;"
                                f" wallet: python -m supportdb.seed)")
    dev = device or pick_device()

    # heavy imports live here so importing this module stays cheap
    from agent.models import INTENT_DIR, ROUTE_DIR, IntentClassifier, RouteClassifier
    from rag.bm25 import BM25Index
    from rag.chunking import load_chunks
    from rag.dense import DenseIndex
    from rag.dialect import to_search_query
    from rag.retriever import HybridRetriever, load_search_models

    chunks = load_chunks(pack.kb_dir)
    encoder, reranker = load_search_models(dev, search_models)
    index = DenseIndex(chunks, encoder, cache_path=pack.dense_cache)
    retriever = HybridRetriever(
        BM25Index(chunks),
        index,
        reranker,
        fetch_k=20, rerank_top=20, rewrite=to_search_query if pack.rewrite_queries else None,
    )
    route = RouteClassifier(ROUTE_DIR, dev) if router == "v1" else None
    intent = IntentClassifier(INTENT_DIR, dev) if with_intent else None
    schema_prompt = build_schema_prompt(fetch_sample_rows(db_path, pack.sql_schema), today=today,
                                        schema=pack.sql_schema)

    v2 = load_router(RUNS / router_run, dev) if router == "v2" else None

    backup = backup_settings(os.environ.get) if resilient else None  # the clients come last, so a failed load leaks nothing
    llm = LLMClient(with_backup(settings) if backup else settings, cache_dir=DEFAULT_CACHE_DIR, observe=observe, transport=transport)
    second = LLMClient(backup, cache_dir=DEFAULT_CACHE_DIR, observe=observe, transport=backup_transport) if backup else None
    safe = ResilientLLM(llm, second) if resilient else None
    if v2 is not None:
        v2.llm_router = LLMRouter(safe or llm)
    agent = SupportAgent(
        route, intent,
        build_rag_tool(retriever, safe or llm, assistant_role=pack.assistant_role, today=today),
        build_sql_tool(db_path, make_complete_from(safe.without_backup if safe else llm), schema_prompt, schema=pack.sql_schema,
                       customer_schema=SHOP_CUSTOMER_SCHEMA if pack.name == "shop" else None, today=today),
        config,
        router=v2,
        order_tool=build_order_tool(db_path, today) if pack.name == "shop" else None,
        newest_orders=build_newest_orders(db_path) if pack.name == "shop" else None,
    )
    model_dir = RUNS / router_run / "model" if router == "v2" else ROUTE_DIR
    versions = {"router": f"{model_dir.parent.name}@{model_id(model_dir)}", "index": index.fingerprint[:12]}
    return AgentBundle(agent=agent, llm=llm, resilient=safe, versions=versions)
