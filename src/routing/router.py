"""The v2 router used by the agent: encoder -> calibration -> policy -> guard -> (only when unsure) LLM router."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from routing.calibration import Array, Calibrator
from routing.guard import guarded
from routing.labels import LABELS
from routing.policy import PolicyConfig, RouterDecision, apply_llm_choice, decide

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
DEFAULT_RUN = "router-v2-small"      # the released router, see docs/report/phase2_ship_decision.md
CALIBRATION_FILE = "router_calibration.json"


class Encoder(Protocol):
    def logits(self, texts: list[str]) -> Array: ...


class Chooser(Protocol):
    async def choose(self, text: str) -> str | None: ...


class RouterEncoder:
    """The fine-tuned classifier; returns raw logits in the order of ``routing.labels.LABELS``."""

    def __init__(self, model_dir: Path, device: Any, max_length: int = 64) -> None:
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
    return RouterV2(RouterEncoder(run_dir / "model", device), Calibrator.from_dict(cal["calibrator"]),
                    PolicyConfig(**cal["policy"]), llm_router)
