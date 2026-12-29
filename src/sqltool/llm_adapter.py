"""Adapter between the SQL tool's `complete(messages) -> str` and src/llm/client.py.

Client API (verified): LLMClient.complete(system, user) -> LLMReply(text, ...).
The client has no temperature argument here; determinism comes from its on-disk cache.
LLM_TRACE: optional per-request list; when set, each reply's latency_ms is appended (eval only).
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Protocol

from llm.client import LLMClient, LLMReply, LLMSettings
from llm.env import ENV_FILE, load_dotenv_file  # noqa: F401  (re-exported for older imports)


class LLMLike(Protocol):
    async def complete(self, system: str, user: str) -> LLMReply: ...


Complete = Callable[[list[dict[str, str]]], Awaitable[str]]

LLM_TRACE: ContextVar[list[float] | None] = ContextVar("llm_trace", default=None)


def _flatten(messages: list[dict[str, str]]) -> tuple[str, str]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1:
        return system, turns[0]["content"]
    # repair round: keep the original question, the rejected output and the rejection reason
    user = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in turns)
    return system, user


def make_complete_from(client: LLMLike) -> Complete:
    """Wrap a client someone else owns (no aclose: the owner closes it)."""

    async def complete(messages: list[dict[str, str]]) -> str:
        system, user = _flatten(messages)
        reply = await client.complete(system, user)
        trace = LLM_TRACE.get()
        if trace is not None:
            trace.append(float(reply.latency_ms))
        return reply.text

    return complete


class OwnedComplete:
    """A `Complete` that owns its client: call it like a function, then `await aclose()`."""

    def __init__(self, client: LLMClient) -> None:
        self._client = client
        self._complete = make_complete_from(client)

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        return await self._complete(messages)

    async def aclose(self) -> None:
        await self._client.aclose()


def make_complete() -> OwnedComplete:
    """Standalone version for the SQL CLI: loads .env, owns its (uncached) client."""
    load_dotenv_file()
    return OwnedComplete(LLMClient(LLMSettings.from_env()))
