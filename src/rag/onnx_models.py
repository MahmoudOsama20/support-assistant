"""The two search models with 8-bit weights, run by ONNX Runtime on the CPU.

They have the same interface as ``rag.dense.BgeM3Encoder`` and ``rag.rerank.CrossEncoderReranker``. The files are pinned to one
revision. With ``int8`` weights the products can overflow on processors without the VNNI instructions. ``SAFE_ON_OLD_CPUS`` makes ONNX
Runtime use a slower, exact way there, so two PCs agree.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from rag.bm25 import Hit
from rag.rerank import by_length, sort_hits

ONNX_FILE = "onnx/model_int8.onnx"
SAFE_ON_OLD_CPUS = ("session.x64quantprecision", "1")
THREADS = int(os.getenv("CPU_CORES") or 0)  # 0: one for each core. Hugging Face sets it: a Space may use fewer cores than its machine has
FILES = (ONNX_FILE, "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
ENCODER = ("Xenova/bge-m3", "4de13258303883538bd53b696b452bf8099f0858")
RERANKER = ("onnx-community/bge-reranker-v2-m3-ONNX", "6f5ff65298512715a1e669753bc754d2bc8f367b")


def download(model: tuple[str, str]) -> Path:
    """The folder with the files of a model. Only the first call needs the network (about 590 MB for each model)."""
    from huggingface_hub import snapshot_download

    repo, revision = model
    return Path(snapshot_download(repo, revision=revision, allow_patterns=list(FILES)))


class _OnnxModel:
    def __init__(self, model: tuple[str, str], max_length: int, batch_size: int, threads: int) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.name, self.max_length, self.batch_size = f"{model[0]}@{model[1][:8]}/int8", max_length, batch_size
        folder = download(model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry(*SAFE_ON_OLD_CPUS)
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.session = ort.InferenceSession(str(folder / ONNX_FILE), options, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.session.get_inputs()}

    def _run(self, output: str, *texts: Any) -> np.ndarray:
        enc = self.tokenizer(*texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="np")
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self._inputs}
        out: np.ndarray = self.session.run([output], feed)[0]
        return out


class OnnxEncoder(_OnnxModel):
    """bge-m3: the L2-normalised CLS vector."""

    def __init__(self, max_length: int = 512, batch_size: int = 16, threads: int = THREADS) -> None:
        super().__init__(ENCODER, max_length, batch_size, threads)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("encode() needs at least one text")
        rows = [self._run("last_hidden_state", texts[i:i + self.batch_size])[:, 0] for i in range(0, len(texts), self.batch_size)]
        cls = np.concatenate(rows).astype(np.float32)
        out: np.ndarray = cls / np.linalg.norm(cls, axis=1, keepdims=True)
        return out


class OnnxReranker(_OnnxModel):
    """bge-reranker-v2-m3: raw logits, like the full model."""

    def __init__(self, max_length: int = 512, batch_size: int = 8, threads: int = THREADS) -> None:
        super().__init__(RERANKER, max_length, batch_size, threads)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return by_length(texts, self.batch_size,
                         lambda batch: [float(x) for x in self._run("logits", [query] * len(batch), batch).reshape(-1)])

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        return sort_hits(hits, self.score(query, [h.chunk.index_text for h in hits]), top_n)
