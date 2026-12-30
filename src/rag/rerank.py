"""Cross-encoder reranker (bge-reranker-v2-m3). Scores are raw logits; use sigmoid() for a probability."""
from __future__ import annotations

import math
from collections.abc import Callable

from rag.bm25 import Hit
from rag.dense import resolve_device

MODEL_NAME = "BAAI/bge-reranker-v2-m3"


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def by_length(texts: list[str], batch_size: int, run: Callable[[list[str]], list[float]]) -> list[float]:
    """Run the texts in batches of similar length, so short texts are not filled up to a long one. Scores in the order of ``texts``."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        for i, score in zip(batch, run([texts[i] for i in batch])):
            scores[i] = score
    return scores


def sort_hits(hits: list[Hit], scores: list[float], top_n: int) -> list[Hit]:
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))[:top_n]
    return [Hit(hits[i].chunk, scores[i]) for i in order]


class CrossEncoderReranker:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "auto", max_length: int = 512,
                 batch_size: int = 8) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name, self.max_length, self.batch_size = model_name, max_length, batch_size
        self.device = resolve_device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = (AutoModelForSequenceClassification.from_pretrained(model_name, dtype=dtype)
                      .to(self.device).eval())

    def score(self, query: str, texts: list[str]) -> list[float]:
        import torch

        def run(batch: list[str]) -> list[float]:
            enc = self.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt").to(self.device)
            logits: list[float] = self.model(**enc).logits.view(-1).float().cpu().tolist()
            return logits

        with torch.inference_mode():
            return by_length(texts, self.batch_size, run)

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        return sort_hits(hits, self.score(query, [h.chunk.index_text for h in hits]) if hits else [], top_n)
