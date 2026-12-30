"""The v2 router used by the agent: encoder -> calibration -> policy -> guard -> (only when unsure) LLM router."""
from __future__ import annotations

import asyncio
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from routing.calibration import Array, Calibrator
from routing.guard import guarded
from routing.labels import LABELS
from routing.policy import PolicyConfig, RouterDecision, apply_llm_choice, decide

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
RELEASE_FILE = Path(__file__).with_name("release.json")      # changed by mlops.release only
CALIBRATION_FILE = "router_calibration.json"
MAX_LENGTH = 64                      # tokens the router reads of a message, when its calibration file does not say


def read_release(path: Path = RELEASE_FILE) -> dict[str, Any]:
    release: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return release


DEFAULT_RUN: str = read_release()["run"]   # the released router: a folder under results/runs


@lru_cache(maxsize=8)
def _hash(path: Path, size: int, changed_ns: int) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_id(model_dir: Path) -> str:
    """12 characters that name a router: its weights and its calibration. Two routers with the same id decide the same."""
    weights, calibration = model_dir / "model.safetensors", model_dir / CALIBRATION_FILE
    stat = weights.stat()
    settings = json.dumps(json.loads(calibration.read_text(encoding="utf-8")), sort_keys=True) if calibration.is_file() else ""
    return hashlib.sha256(f"{_hash(weights, stat.st_size, stat.st_mtime_ns)}|{settings}".encode()).hexdigest()[:12]


class Encoder(Protocol):
    def logits(self, texts: list[str]) -> Array: ...


class Chooser(Protocol):
    async def choose(self, text: str) -> str | None: ...


class RouterEncoder:
    """The fine-tuned classifier; returns raw logits in the order of ``routing.labels.LABELS``."""

    def __init__(self, model_dir: Path, device: Any, max_length: int = MAX_LENGTH) -> None:
        from classifier.model import load_classifier

        self.model, self.tokenizer, labels = load_classifier(model_dir, device)
        if tuple(labels) != LABELS:
            raise ValueError(f"{model_dir}: labels {list(labels)} are not the v2 router labels")
        self.device, self.max_length = device, max_length

    def logits(self, texts: list[str]) -> Array:
        from route.train_route import collect_logits

        out: Array = collect_logits(self.model, self.tokenizer, texts, self.device, self.max_length, 64)
        return out


class RouterV2:
    def __init__(self, encoder: Encoder, calibrator: Calibrator, policy: PolicyConfig,
                 llm_router: Chooser | None = None) -> None:
        self.encoder, self.calibrator, self.policy, self.llm_router = encoder, calibrator, policy, llm_router

    def classify(self, text: str) -> RouterDecision:
        probs = self.calibrator.apply(np.asarray(self.encoder.logits([text]), dtype=np.float64))[0]
        return guarded(decide([float(p) for p in probs], self.policy), text)

    async def route(self, text: str) -> RouterDecision:
        decision = await asyncio.to_thread(self.classify, text)
        if decision.action != "ask_llm":
            return decision
        choice = await self.llm_router.choose(text) if self.llm_router else None
        return apply_llm_choice(decision, choice)


def load_router(run_dir: Path, device: Any, llm_router: Chooser | None = None) -> RouterV2:
    path = run_dir / "model" / CALIBRATION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: fetch the released router (python scripts/hf_models.py fetch), or "
                                "train your own (python -m routing.train, then python -m routing.calibrate)")
    cal = json.loads(path.read_text(encoding="utf-8"))
    return RouterV2(RouterEncoder(run_dir / "model", device, cal.get("max_length", MAX_LENGTH)), Calibrator.from_dict(cal["calibrator"]),
                    PolicyConfig(**cal["policy"]), llm_router)
