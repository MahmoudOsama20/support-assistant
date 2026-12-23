"""Probability calibration and split-conformal label sets. Pure numpy: no model, no I/O."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def softmax(z: Array) -> Array:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    out: Array = e / e.sum(axis=1, keepdims=True)
    return out


def nll(probs: Array, y: IntArray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean())


def ece(probs: Array, y: IntArray, bins: int = 10) -> float:
    """Expected calibration error of the top-1 confidence, equal-width bins."""
    conf, correct = probs.max(axis=1), (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += float(mask.mean()) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return total


@dataclass(frozen=True)
class Calibrator:
    """Vector scaling: probabilities = softmax(scale * logits + bias). Temperature scaling is the case
    where every scale is 1/T and every bias is 0."""

    kind: str                   # "temperature" | "vector"
    scale: tuple[float, ...]
    bias: tuple[float, ...]

    def apply(self, logits: Array) -> Array:
        return softmax(logits * np.asarray(self.scale) + np.asarray(self.bias))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "scale": list(self.scale), "bias": list(self.bias)}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Calibrator:
        return Calibrator(d["kind"], tuple(float(x) for x in d["scale"]), tuple(float(x) for x in d["bias"]))


def fit_temperature(logits: Array, y: IntArray) -> Calibrator:
    grid = np.exp(np.linspace(math.log(0.2), math.log(10.0), 300))
    t = float(grid[int(np.argmin([nll(softmax(logits / g), y) for g in grid]))])
    k = logits.shape[1]
    return Calibrator("temperature", (1.0 / t,) * k, (0.0,) * k)


def fit_vector(logits: Array, y: IntArray, l2: float = 0.05, steps: int = 1500, lr: float = 0.02) -> Calibrator:
    """Per-class scale and bias, fitted by Adam from the temperature solution. The L2 pull towards that
    solution matters: there are 14 parameters and only a few hundred calibration rows."""
    start = np.asarray(fit_temperature(logits, y).scale)
    k = logits.shape[1]
    theta = np.concatenate([start, np.zeros(k)])
    anchor = theta.copy()
    onehot = np.eye(k)[y]
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    for t in range(1, steps + 1):
        p = softmax(logits * theta[:k] + theta[k:])
        err = (p - onehot) / len(y)
        grad = np.concatenate([(err * logits).sum(axis=0), err.sum(axis=0)]) + 2 * l2 * (theta - anchor)
        m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad**2
        theta -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return Calibrator("vector", tuple(theta[:k].tolist()), tuple(theta[k:].tolist()))


FITTERS = {"temperature": fit_temperature, "vector": fit_vector}


def conformal_threshold(probs: Array, y: IntArray, alpha: float) -> float:
    """Split conformal with the score 1 - p(true label).

    Returns the probability a label must reach to enter the set. For new queries drawn like the calibration
    rows, the set contains the true label with probability at least 1 - alpha.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(y)
    if n == 0:
        raise ValueError("no calibration rows")
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        return 0.0  # too few rows for this alpha: only the full label set keeps the promise
    scores = np.sort(1.0 - probs[np.arange(n), y])
    return float(1.0 - scores[rank - 1])


def label_set(probs: Array, threshold: float) -> list[int]:
    """Indices with p >= threshold, most likely first (may be empty)."""
    return [int(i) for i in np.argsort(-probs) if probs[i] >= threshold]
