"""Hybrid retrieval: optional query rewrite -> BM25 + dense -> Reciprocal Rank Fusion -> optional cross-encoder rerank."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from rag.bm25 import Hit
from rag.chunking import Chunk
from rag.dense import Encoder

T = TypeVar("T")


class Searcher(Protocol):
    def search(self, query: str, k: int = 20) -> list[Hit]: ...


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


def rrf_fuse(rankings: Sequence[Sequence[Hit]], *, k: int = 60, top: int = 20) -> list[Hit]:
    """RRF(d) = sum over rankings of 1 / (k + rank). Ranks are 1-based; ties keep first-seen order."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    order: dict[str, int] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            chunks.setdefault(cid, hit.chunk)
            order.setdefault(cid, len(order))
    ranked = sorted(scores, key=lambda cid: (-scores[cid], order[cid]))[:top]
    return [Hit(chunks[cid], scores[cid]) for cid in ranked]


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    bm25: list[Hit]
    dense: list[Hit]
    fused: list[Hit]
    reranked: list[Hit] | None  # None when no reranker (ablation arm)
    final: list[Hit]            # what the answer step sees
    timings_ms: dict[str, float]
    search_query: str = ""      # what was searched for: the query after the rewrite step


class HybridRetriever:
    def __init__(self, bm25: Searcher, dense: Searcher, reranker: Reranker | None = None, *,
                 fetch_k: int = 20, rerank_top: int = 20,
                 rewrite: Callable[[str], str] | None = None) -> None:
        self.bm25, self.dense, self.reranker = bm25, dense, reranker
        self.fetch_k, self.rerank_top = fetch_k, rerank_top
        self.rewrite = rewrite

    def retrieve(self, query: str, final_k: int = 4) -> RetrievalResult:
        timings: dict[str, float] = {}

        def run(stage: str, fn: Callable[[], T]) -> T:
            start = time.perf_counter()
            out = fn()
            timings[stage] = (time.perf_counter() - start) * 1000
            return out

        rewrite = self.rewrite
        searched = query if rewrite is None else run("rewrite", lambda: rewrite(query))
        bm25_hits = run("bm25", lambda: self.bm25.search(searched, self.fetch_k))
        dense_hits = run("dense", lambda: self.dense.search(searched, self.fetch_k))
        fused = run("fuse", lambda: rrf_fuse([bm25_hits, dense_hits], top=self.fetch_k))
        reranked = None
        reranker = self.reranker
        if reranker is not None:
            reranked = run("rerank", lambda: reranker.rerank(searched, fused[:self.rerank_top], final_k))
        final = reranked if reranked is not None else fused[:final_k]
        return RetrievalResult(query, bm25_hits, dense_hits, fused, reranked, final, timings, searched)


def load_search_models(device: str = "auto", kind: str = "auto") -> tuple[Encoder, Reranker]:
    """bge-m3 and its reranker: ``full`` (PyTorch, CPU or GPU), ``onnx`` (8-bit, CPU), or ``auto``: onnx on a CPU, because it passed
    docs/report/phase6_onnx_rule.md, and full on a GPU."""
    if kind not in ("auto", "full", "onnx"):
        raise ValueError(f"search models must be auto, full or onnx, got {kind!r}")
    if kind == "auto":
        from rag.dense import resolve_device

        kind = "onnx" if resolve_device(device).type == "cpu" else "full"
    if kind == "onnx":
        from rag.onnx_models import OnnxEncoder, OnnxReranker

        return OnnxEncoder(), OnnxReranker()
    from rag.dense import BgeM3Encoder
    from rag.rerank import CrossEncoderReranker

    return BgeM3Encoder(device=device), CrossEncoderReranker(device=device)
