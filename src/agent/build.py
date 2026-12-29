"""Wire the real models and tools into a SupportAgent (used by the CLI now, the FastAPI lifespan later)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from agent.core import AgentConfig, OrderTool, SupportAgent, Tool
from domains import DEFAULT_DOMAIN, get_domain
from llm.client import DEFAULT_CACHE_DIR, LLMClient, LLMSettings
from llm.env import load_dotenv_file
from rag.answer import DEFAULT_ROLE, RagOutcome, answer_question
from rag.context import CONTEXT_FETCH, DEFAULT_TAU, build_context
from rag.dates import name_last_year
from routing.llm_router import LLMRouter
from routing.router import DEFAULT_RUN, RUNS, load_router
from shopdb.order_facts import OrderFacts, order_facts
from sqltool.execute import fetch_sample_rows
from sqltool.generate import SqlOutcome, answer_sql_question
from sqltool.llm_adapter import Complete, make_complete_from
from sqltool.schema import WALLET_SCHEMA, SqlSchema, build_schema_prompt

if TYPE_CHECKING:
    from rag.retriever import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DB = get_domain(DEFAULT_DOMAIN).db_path


def pick_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def build_rag_tool(retriever: HybridRetriever, llm: LLMClient, *, tau: float = DEFAULT_TAU,
                   assistant_role: str = DEFAULT_ROLE, today: date | None = None) -> Tool:
    """retrieve (blocking, one at a time) -> evidence gate -> grounded answer."""
    gate = asyncio.Semaphore(1)  # shared encoder/reranker thread-safety is UNVERIFIED: serialize retrieval

    async def rag_tool(query: str, language: str, *, facts: str = "") -> RagOutcome:
        """``facts``: the facts of the order that the question is about, for the LLM."""
        query = name_last_year(query, today)
        async with gate:
            res = await asyncio.to_thread(retriever.retrieve, query, CONTEXT_FETCH)
        ctx = build_context(res.final, query, tau=tau)
        return await answer_question(query, ctx, llm, assistant_role=assistant_role, facts=facts)

    return rag_tool


def build_sql_tool(db_path: Path, complete: Complete, schema_prompt: str, *, timeout_s: float = 2.0,
                   schema: SqlSchema = WALLET_SCHEMA) -> Tool:
    async def sql_tool(query: str, language: str) -> SqlOutcome:
        lang = "ar" if language == "ar" else "en"
        return await answer_sql_question(query, schema_prompt, db_path, complete,
                                         language=lang, timeout_s=timeout_s, schema=schema)

    return sql_tool


def build_order_tool(db_path: Path, today: date) -> OrderTool:
    async def order_tool(order: int, language: str) -> OrderFacts:
        return await order_facts(order, language, db_path=db_path, today=today)

    return order_tool


@dataclass
class AgentBundle:
    agent: SupportAgent
    llm: LLMClient

    async def aclose(self) -> None:
        await self.llm.aclose()


def build_agent(*, config: AgentConfig | None = None, domain: str = DEFAULT_DOMAIN,
                db_path: Path | None = None, device: str | None = None, with_intent: bool = True,
                today: date | None = None, router: str | None = None, router_run: str = DEFAULT_RUN) -> AgentBundle:
    """Wire the real models for one domain pack. ``db_path``, ``today`` and ``router`` default to the pack's own.
    ``router="v2"`` uses results/runs/<router_run> (package ``routing``), trained for the shop domain only."""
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
    from rag.dense import BgeM3Encoder, DenseIndex
    from rag.dialect import to_search_query
    from rag.rerank import CrossEncoderReranker
    from rag.retriever import HybridRetriever

    chunks = load_chunks(pack.kb_dir)
    retriever = HybridRetriever(
        BM25Index(chunks),
        DenseIndex(chunks, BgeM3Encoder(device=dev), cache_path=pack.dense_cache),
        CrossEncoderReranker(device=dev),
        fetch_k=20, rerank_top=20, rewrite=to_search_query if pack.rewrite_queries else None,
    )
    route = RouteClassifier(ROUTE_DIR, dev) if router == "v1" else None
    intent = IntentClassifier(INTENT_DIR, dev) if with_intent else None
    schema_prompt = build_schema_prompt(fetch_sample_rows(db_path, pack.sql_schema), today=today,
                                        schema=pack.sql_schema)

    v2 = load_router(RUNS / router_run, dev) if router == "v2" else None

    llm = LLMClient(settings, cache_dir=DEFAULT_CACHE_DIR)  # last, so a failed load leaks nothing
    if v2 is not None:
        v2.llm_router = LLMRouter(llm)
    agent = SupportAgent(
        route, intent,
        build_rag_tool(retriever, llm, assistant_role=pack.assistant_role, today=today),
        build_sql_tool(db_path, make_complete_from(llm), schema_prompt, schema=pack.sql_schema),
        config,
        router=v2,
        order_tool=build_order_tool(db_path, today) if pack.name == "shop" else None,
    )
    return AgentBundle(agent=agent, llm=llm)
