"""A second LLM for the times when the first one does not answer, and a circuit breaker so nobody waits for a dead provider.

``ResilientLLM`` is used like ``LLMClient``. The backup model writes policy answers and helps the router: code checks both (a quote for
each claim, a label from a fixed list). It does not write SQL. A small model writes SQL that runs and finds the wrong rows, and no check
sees that. ``without_backup`` is the client for the SQL tool: the first LLM or an error.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from llm.client import LLMClient, LLMRejected, LLMReply, LLMSettings, LLMUnavailable

log = logging.getLogger("llm.fallback")

# With a backup it is better to ask it than to wait. Two tries of 12 s leave time for the backup before the tool's limit of 45 s.
WITH_BACKUP = {"timeout_s": 12.0, "max_retries": 1, "max_wait_s": 3.0}


class Breaker:
    """Closed: calls go through. After ``threshold`` failures in a row, or when the provider names a waiting time, it opens and calls
    fail at once. When the time is over, one call tests the provider."""

    def __init__(self, threshold: int = 3, cooldown_s: float = 30.0, max_s: float = 900.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold, self.cooldown_s, self.max_s, self._clock = threshold, cooldown_s, max_s, clock
        self._failures, self._until, self._testing = 0, 0.0, False
        self.asked_to_wait = False  # open because the provider named a time, not because it is broken

    @property
    def state(self) -> str:
        if self._failures < self.threshold:
            return "closed"
        return "open" if self.wait_s() > 0 else "half_open"

    def wait_s(self) -> float:
        return max(0.0, self._until - self._clock())

    def allow(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open" or self._testing:
            return False
        self._testing = True
        return True

    def success(self) -> None:
        self._failures, self._until, self._testing, self.asked_to_wait = 0, 0.0, False, False

    def failure(self, wait_s: float | None = None) -> None:
        self._testing = False
        self._failures = self.threshold if wait_s is not None else self._failures + 1
        if self._failures >= self.threshold:
            self._until = self._clock() + min(wait_s if wait_s is not None else self.cooldown_s, self.max_s)
            self.asked_to_wait = wait_s is not None

    def cancelled(self) -> None:
        """The caller gave up. That says nothing about the provider, but the test call is over."""
        self._testing = False


class ResilientLLM:
    def __init__(self, primary: LLMClient, backup: LLMClient | None = None, breaker: Breaker | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, sql_wait_s: float = 20.0) -> None:
        self.primary, self.backup, self.breaker = primary, backup, breaker or Breaker()
        self._sleep, self.sql_wait_s = sleep, sql_wait_s

    async def _ask_primary(self, system: str, user: str, **kw: Any) -> LLMReply:
        if not self.breaker.allow():
            raise LLMUnavailable(f"no calls to {self.primary.settings.model} for {self.breaker.wait_s():.0f} s")
        try:
            reply = await self.primary.complete(system, user, **kw)
        except LLMUnavailable as exc:
            self.breaker.failure(exc.wait_s)
            raise
        except LLMRejected:
            self.breaker.failure()
            raise
        except asyncio.CancelledError:
            self.breaker.cancelled()
            raise
        except Exception:
            self.breaker.success()  # it answered, only not well
            raise
        self.breaker.success()
        return reply

    async def complete(self, system: str, user: str, **kw: Any) -> LLMReply:
        try:
            return await self._ask_primary(system, user, **kw)
        except (LLMUnavailable, LLMRejected) as exc:
            if self.backup is None:
                raise
            log.warning("backup LLM %s: %s", self.backup.settings.model, exc)
            return await self.backup.complete(system, user, **kw)

    @property
    def without_backup(self) -> _PrimaryOnly:
        return _PrimaryOnly(self)

    async def aclose(self) -> None:
        await self.primary.aclose()
        if self.backup is not None:
            await self.backup.aclose()


class _PrimaryOnly:
    """The first LLM only. When it asked for a short wait (a limit for each minute), this waits: there is nobody else to ask."""

    def __init__(self, llm: ResilientLLM) -> None:
        self._llm = llm

    async def complete(self, system: str, user: str, **kw: Any) -> LLMReply:
        llm, breaker = self._llm, self._llm.breaker
        for _ in range(2):
            if breaker.asked_to_wait and 0 < breaker.wait_s() <= llm.sql_wait_s:
                await llm._sleep(breaker.wait_s() + 0.1)
            try:
                return await llm._ask_primary(system, user, **kw)
            except LLMUnavailable:
                if not (breaker.asked_to_wait and 0 < breaker.wait_s() <= llm.sql_wait_s):
                    raise
        return await llm._ask_primary(system, user, **kw)


def backup_settings(env: Callable[..., str | None]) -> LLMSettings | None:
    """LLM_BACKUP_URL and LLM_BACKUP_MODEL, for example Ollama on the same PC. Without a URL there is no backup."""
    url = (env("LLM_BACKUP_URL") or "").rstrip("/")
    if not url:
        return None
    effort = (env("LLM_BACKUP_REASONING_EFFORT") or "none").strip().lower()  # sent as "none": Ollama turns the thinking off
    return LLMSettings(base_url=url, api_key=env("LLM_BACKUP_API_KEY") or "local", model=env("LLM_BACKUP_MODEL") or "qwen3:4b",
                       reasoning_effort=None if effort == "omit" else effort, timeout_s=40.0, max_retries=0)


def with_backup(settings: LLMSettings) -> LLMSettings:
    """The first LLM gives up sooner when there is a backup."""
    s = replace(settings, timeout_s=min(settings.timeout_s, WITH_BACKUP["timeout_s"]),
                max_wait_s=min(settings.max_wait_s, WITH_BACKUP["max_wait_s"]))
    return replace(s, max_retries=min(settings.max_retries, int(WITH_BACKUP["max_retries"])))
