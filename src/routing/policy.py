"""Deterministic policy of the v2 router: calibrated probabilities -> action. Pure functions.

* one action in the conformal set: do it;
* two or three labels: ask the user, offering those actions;
* empty set (nothing is likely enough) or a larger one: ask the LLM router, whose answer goes through
  ``apply_llm_choice`` and can only pick from the fixed labels.

Safety rule: while ``unsafe_request`` is plausible (in the set, or at least ``unsafe_floor``), no tool runs.
Neither a clarifying option nor the LLM can override that.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from routing.labels import LABEL_ACTION, LABELS, OFFERABLE, TOOL_ACTIONS


@dataclass(frozen=True)
class PolicyConfig:
    set_threshold: float         # from conformal_threshold on the calibration rows
    unsafe_floor: float = 0.2
    max_options: int = 3


@dataclass(frozen=True)
class RouterDecision:
    action: str                         # rag | sql | rag+sql | handoff | clarify | refuse | ask_llm (internal)
    route: str                          # most likely label
    confidence: float
    label_set: tuple[str, ...]
    basis: str                          # single | options | empty_set | large_set | llm | llm_failed | unsafe_block
    #                                     or attack_words (routing.guard)
    options: tuple[str, ...] = ()       # labels offered to the user when action == "clarify"
    refusal_reason: str | None = None
    unsafe_plausible: bool = False


def _for_label(label: str, base: RouterDecision, basis: str) -> RouterDecision:
    action = LABEL_ACTION[label]
    return replace(base, action=action, basis=basis, options=(), refusal_reason=label if action == "refuse" else None)


def decide(probs: Sequence[float], cfg: PolicyConfig, labels: Sequence[str] = LABELS) -> RouterDecision:
    if len(probs) != len(labels) or set(labels) != set(LABELS):
        raise ValueError(f"expected one probability per label {LABELS}, got {len(probs)} for {list(labels)}")
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    top = labels[order[0]]
    in_set = tuple(labels[i] for i in order if probs[i] >= cfg.set_threshold)
    p_unsafe = float(probs[list(labels).index("unsafe_request")])
    unsafe = "unsafe_request" in in_set or p_unsafe >= cfg.unsafe_floor
    base = RouterDecision("clarify", top, float(probs[order[0]]), in_set, "options", unsafe_plausible=unsafe)

    actions = {LABEL_ACTION[l] for l in in_set}
    if len(actions) == 1:
        if unsafe and actions & TOOL_ACTIONS:
            return replace(base, basis="unsafe_block")
        return _for_label(in_set[0], base, "single")
    if unsafe and top == "unsafe_request":
        return _for_label("unsafe_request", base, "unsafe_block")
    if not in_set:
        return replace(base, action="ask_llm", basis="empty_set")
    if len(in_set) > cfg.max_options:
        return replace(base, action="ask_llm", basis="large_set")
    if unsafe:
        return replace(base, basis="unsafe_block")
    return replace(base, options=tuple(l for l in OFFERABLE if l in in_set))


def apply_llm_choice(pending: RouterDecision, choice: str | None) -> RouterDecision:
    """Turn the LLM router's label into an action. ``None`` means the call failed or the answer was invalid."""
    if pending.action != "ask_llm":
        raise ValueError(f"no LLM choice expected for action {pending.action!r}")
    if choice is None:
        # no second opinion: ask the user, offering what the encoder found plausible
        options = () if pending.unsafe_plausible else tuple(l for l in OFFERABLE if l in pending.label_set)[:3]
        return replace(pending, action="clarify", basis="llm_failed", options=options)
    if choice not in LABEL_ACTION:
        raise ValueError(f"unknown label from the LLM router: {choice!r}")
    if pending.unsafe_plausible and LABEL_ACTION[choice] in TOOL_ACTIONS:
        return replace(pending, action="clarify", basis="unsafe_block", options=())
    return _for_label(choice, pending, "llm")
