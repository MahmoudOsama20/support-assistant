import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.user import User
from service import record_demo as rd

USERS = {"mona": User("mona", "customer", 7)}


def answer(degraded: bool = False) -> dict[str, Any]:
    return {"type": "rag_answer", "metadata": {"degraded": degraded}}


def fake(monkeypatch: pytest.MonkeyPatch, answers: list[dict[str, Any]]) -> Any:
    """An agent that gives these answers, and notes who asked."""
    asked: list[Any] = []

    async def handle(text: str, session: Any, user: User | None) -> dict[str, Any]:
        asked.append((text, session, user))
        return answers.pop(0)

    monkeypatch.setattr(rd, "to_response", lambda result, _: result)
    monkeypatch.setattr(rd, "RESPONSE_ADAPTER", SimpleNamespace(dump_python=lambda response, mode: response))
    return SimpleNamespace(handle=handle, asked=asked)


def test_a_conversation_keeps_its_memory_and_its_person(monkeypatch: pytest.MonkeyPatch) -> None:
    agent, done = fake(monkeypatch, [answer(), answer(), answer()]), []
    assert asyncio.run(rd.record(agent, [("mona", ["a", "b"]), ("guest", ["c"])], USERS, done, lambda: None))
    (_, s1, u1), (_, s2, _), (_, s3, u3) = agent.asked
    assert s1 is s2 and s3 is not s1 and u1 == USERS["mona"] and u3 is None
    assert [[t["question"] for t in c["turns"]] for c in done] == [["a", "b"], ["c"]]


@pytest.mark.parametrize("bad", [answer(degraded=True), {"type": "error"}])
def test_it_stops_at_a_bad_answer_and_goes_on_later(monkeypatch: pytest.MonkeyPatch, bad: dict[str, Any]) -> None:
    done: list[dict[str, Any]] = []
    plan = [("guest", ["a"]), ("guest", ["b"])]
    assert not asyncio.run(rd.record(fake(monkeypatch, [answer(), bad]), plan, USERS, done, lambda: None))
    assert [c["turns"][0]["question"] for c in done] == ["a"]
    again = fake(monkeypatch, [answer()])
    assert asyncio.run(rd.record(again, plan, USERS, done, lambda: None)) and [text for text, _, _ in again.asked] == ["b"]


def test_the_recording_in_the_repository() -> None:
    """Every planned conversation, no broken answer, and Karim gets nothing about an order of Mona."""
    if not rd.OUT.is_file():
        pytest.skip("not recorded yet: python -m service.record_demo")
    data = json.loads(Path(rd.OUT).read_text(encoding="utf-8"))
    assert [(c["who"], len(c["turns"])) for c in data["conversations"]] == [(who, len(texts)) for who, texts in rd.QUESTIONS]
    for conversation in data["conversations"]:
        for turn in conversation["turns"]:
            assert rd.usable(turn["answer"])
            assert conversation["who"] != "karim" or not turn["answer"].get("rows")
