from __future__ import annotations

import asyncio

import pytest

from llm.client import LLMError, LLMRejected, LLMReply, LLMSettings, LLMUnavailable
from llm.fallback import Breaker, ResilientLLM, backup_settings, with_backup


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeClient:
    def __init__(self, name: str, *outcomes: object) -> None:
        self.settings, self.outcomes, self.calls = LLMSettings(api_key="k", model=name), list(outcomes), 0

    async def complete(self, system: str, user: str, **kw: object) -> LLMReply:
        self.calls += 1
        out = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(out, BaseException):
            raise out
        return LLMReply(self.settings.model, "stop", 1, 1, 1.0)


def make(*outcomes: object, backup: bool = True) -> tuple[ResilientLLM, FakeClient, FakeClient | None, Clock]:
    clock, first, second = Clock(), FakeClient("first", *outcomes), FakeClient("second") if backup else None

    async def sleep(seconds: float) -> None:
        clock.now += seconds

    return ResilientLLM(first, second, Breaker(clock=clock), sleep), first, second, clock


def ask(llm: object) -> str:
    return asyncio.run(llm.complete("s", "u")).text


def test_backup_answers_and_the_breaker_opens_after_three_failures() -> None:
    llm, first, second, clock = make(*[LLMUnavailable("down")] * 4)
    assert [ask(llm) for _ in range(5)] == ["second"] * 5
    assert first.calls == 3 and llm.breaker.state == "open"
    clock.now += 31
    assert llm.breaker.state == "half_open"
    assert ask(llm) == "second" and first.calls == 4 and llm.breaker.state == "open"  # the test call failed too
    clock.now += 31
    assert ask(llm) == "first" and llm.breaker.state == "closed"


def test_a_named_waiting_time_opens_at_once_with_an_upper_limit() -> None:
    llm, first, _, clock = make(LLMUnavailable("limit", 864.0))
    assert ask(llm) == "second" and ask(llm) == "second" and first.calls == 1
    clock.now += 863
    assert llm.breaker.state == "open"
    llm.breaker.failure(100_000.0)
    assert llm.breaker.wait_s() == 900


def test_one_call_at_a_time_tests_the_provider() -> None:
    clock = Clock()
    b = Breaker(threshold=1, clock=clock)
    b.failure()
    clock.now += 31
    assert b.allow() and not b.allow()
    b.cancelled()  # the caller gave up: the next one may test
    assert b.allow()
    b.success()
    assert b.allow() and b.allow()


def test_a_wrong_key_uses_the_backup_and_a_bad_answer_does_not() -> None:
    llm, _, second, _ = make(LLMRejected("401"), LLMError("empty"))
    assert ask(llm) == "second"
    with pytest.raises(LLMError, match="empty"):
        ask(llm)
    assert second is not None and second.calls == 1


def test_without_a_backup_calls_fail_at_once_when_open() -> None:
    llm, first, _, _ = make(LLMUnavailable("limit", 300.0), backup=False)
    for _ in range(3):
        with pytest.raises(LLMUnavailable):
            ask(llm)
    assert first.calls == 1


def test_sql_never_goes_to_the_backup_and_waits_only_a_short_time() -> None:
    llm, first, second, clock = make(LLMUnavailable("a limit for each minute", 12.0))
    assert ask(llm.without_backup) == "first"
    assert clock.now == pytest.approx(112.1) and first.calls == 2
    llm, first, second, clock = make(LLMUnavailable("a limit for each day", 800.0))
    for _ in range(2):
        with pytest.raises(LLMUnavailable):
            ask(llm.without_backup)
    assert clock.now == 100 and first.calls == 1 and second is not None and second.calls == 0


def test_settings_of_the_backup() -> None:
    assert backup_settings({}.get) is None
    s = backup_settings({"LLM_BACKUP_URL": "http://localhost:11434/v1/"}.get)
    assert s is not None and (s.base_url, s.model, s.reasoning_effort) == ("http://localhost:11434/v1", "qwen3:4b", "none")
    quick = with_backup(LLMSettings(api_key="k"))
    assert (quick.timeout_s, quick.max_retries, quick.max_wait_s) == (12.0, 1, 3.0)
