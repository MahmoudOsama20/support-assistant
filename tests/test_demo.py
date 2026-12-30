"""The public demo (folder demo/): its limits, its backup LLM, what it shows, and which files it takes along."""
from __future__ import annotations

import asyncio
import importlib.util
import re
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError

from llm.client import LLMClient, LLMSettings, LLMUnavailable
from llm.fallback import ResilientLLM

ROOT = Path(__file__).resolve().parents[1]


def load(path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


parts, demo_space = load("demo/parts.py"), load("scripts/demo_space.py")
FAST = LLMSettings(base_url="http://first", api_key="x", max_retries=0, max_wait_s=1)


def reply(text: str) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}))


def test_the_daily_cap_starts_again_at_midnight() -> None:
    now = [datetime(2026, 12, 29, 23, 0, tzinfo=UTC)]

    async def run() -> None:
        cap = parts.DailyCap(2, reply("ok"), now=lambda: now[0])
        llm = LLMClient(FAST, transport=cap)
        assert [(await llm.complete("s", "u")).text for _ in range(2)] == ["ok", "ok"]
        with pytest.raises(LLMUnavailable) as no:
            await llm.complete("s", "u")
        assert no.value.wait_s == 3600  # until midnight
        now[0] += timedelta(hours=1)
        assert (await llm.complete("s", "u")).text == "ok" and cap.used == 1
        await llm.aclose()

    asyncio.run(run())


def test_the_open_model_answers_when_the_free_calls_are_used_up() -> None:
    asked: list[str] = []

    def write(messages: list[dict[str, str]], max_tokens: int) -> str:
        asked.append(messages[-1]["content"])
        if len(asked) > 1:
            raise RuntimeError("GPU quota exceeded")
        return "from the open model"

    async def run() -> None:
        first = LLMClient(FAST, transport=parts.DailyCap(0, reply("never")))
        llm = ResilientLLM(first, LLMClient(LLMSettings(base_url="http://lent-gpu", api_key="x", max_retries=0), transport=parts.LentGpu(write)))
        assert (await llm.complete("rules", "How long?")).text == "from the open model"
        with pytest.raises(LLMUnavailable):  # no GPU: the assistant shows the passage that fits best
            await llm.complete("rules", "And how long now?")
        with pytest.raises(LLMUnavailable):  # it never writes SQL
            await llm.without_backup.complete("rules", "SELECT?")
        await llm.aclose()

    asyncio.run(run())
    assert asked == ["How long?", "And how long now?"]


def test_an_answer_is_shown_as_text_with_marked_quotes() -> None:
    answer = {"type": "rag_answer", "answer": "<b>14 days</b>", "route": "rag", "route_confidence": 0.93,
              "metadata": {"degraded": False, "timings_ms": {"total": 1200.4}},
              "citations": [{"title": "Returns & refunds", "passage": "You have 14 days <after> delivery.", "snippet": "", "quotes": ["14 days <after>"]}]}
    text, sources, details = parts.as_messages(answer, ["some-model, ok, 1.0 s"])
    assert "&lt;b&gt;14 days&lt;/b&gt;" in text["content"] and "metadata" not in text
    assert "<mark>14 days &lt;after&gt;</mark> delivery." in sources["content"]
    assert sources["metadata"]["title"] == "Sources: Returns & refunds"
    assert "decision: rag (93%)" in details["content"] and "some-model, ok" in details["content"]


def test_rows_labels_and_a_missing_model_are_shown() -> None:
    meta = {"degraded": True, "timings_ms": {}}
    rows = [[i, None, "<i>"] for i in range(12)]
    text, details = parts.as_messages({"type": "sql_answer", "answer": "12 orders", "columns": ["a", "b", "c"], "rows": rows, "sql": "SELECT 1",
                                       "route": "sql", "route_confidence": 0.9, "metadata": meta})
    assert text["content"].count("<tr>") == 11 and "10 of 12 rows" in text["content"] and "<i>" not in text["content"]
    assert "No language model was free" in text["content"] and "SQL: SELECT 1" in details["content"]
    refused = parts.as_messages({"type": "refusal", "message": "No.", "route": "unsafe_request", "route_confidence": 1.0,
                                 "metadata": {"degraded": False, "timings_ms": {}}})
    assert "Not answered" in refused[0]["content"] and len(refused) == 2


def test_the_space_gets_the_code_and_the_data_and_nothing_private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    for name in ("demo/app.py", "demo/parts.py", "demo/requirements.txt", "demo/README.md", "src/agent/core.py", "src/eval/x.py",
                 "src/agent/__pycache__/core.pyc", "data/kb_shop/docs/returns.en.md", "data/db/shop.db", "data/db/accounts.db", ".env"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("x", encoding="utf-8")
    pack = SimpleNamespace(kb_dir=repo / "data/kb_shop/docs", db_path=repo / "data/db/shop.db", dense_cache=repo / "data/index/none.npz")
    monkeypatch.setattr(demo_space, "ROOT", repo)
    monkeypatch.setattr(demo_space, "get_domain", lambda _: pack)
    out = tmp_path / "space"
    out.mkdir()
    assert demo_space.put_together(out) == 7
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "README.md", "app.py", "data/db/shop.db", "data/kb_shop/docs/returns.en.md", "parts.py", "requirements.txt", "src/agent/core.py"]


class FakeHub:
    """What scripts/demo_space.py needs of huggingface_hub.HfApi."""

    refuse, stages, log = False, ["BUILDING", "RUNNING"], []

    def __init__(self, token: str) -> None:
        self.token = token

    def file_exists(self, repo: str, name: str) -> bool:
        return True

    def whoami(self) -> dict[str, str]:
        return {"name": "somebody"}

    def create_repo(self, repo: str, **kw: Any) -> None:
        if self.refuse:
            response = httpx.Response(402, request=httpx.Request("POST", "https://huggingface.co/api/repos/create"))
            raise HfHubHTTPError("402 Client Error\n\nSubscribe to PRO", response=response)
        self.log.append(f"create {repo} {kw['space_hardware'].value} {kw['exist_ok']}")

    def add_space_secret(self, repo: str, key: str, value: str) -> None:
        self.log.append(f"secret {key}={value}")

    def upload_folder(self, **kw: Any) -> None:
        self.log.append(f"upload {kw['repo_id']}")

    def get_space_runtime(self, repo: str) -> SimpleNamespace:
        return SimpleNamespace(stage=self.stages.pop(0))

    def fetch_space_logs(self, repo: str, build: bool) -> list[str]:
        return [f"line {i}\n" for i in range(100)]


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> type[FakeHub]:
    class Hub(FakeHub):
        refuse, stages, log = False, ["BUILDING", "RUNNING"], []

    (tmp_path / "README.md").write_text(demo_space.LINK_HERE, encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.HfApi", Hub)
    monkeypatch.setattr(demo_space, "ROOT", tmp_path)
    monkeypatch.setattr(demo_space, "put_together", lambda folder: 1)
    monkeypatch.setattr(demo_space, "load_dotenv_file", lambda: None)
    monkeypatch.setattr(demo_space.time, "sleep", lambda s: None)
    monkeypatch.setattr("sys.argv", ["demo_space.py"])
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("GROQ_API_KEY", "the-secret-key")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    return Hub


def test_the_script_makes_the_space_and_puts_the_link_into_the_readme(hub: type[FakeHub], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    demo_space.main()
    assert hub.log == ["create somebody/support-assistant zero-a10g True", "secret GROQ_API_KEY=the-secret-key", "upload somebody/support-assistant"]
    out = capsys.readouterr().out
    assert "DEMO OK: https://huggingface.co/spaces/somebody/support-assistant" in out and "the-secret-key" not in out
    assert "spaces/somebody/support-assistant" in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_no_free_space_or_a_broken_one_ends_with_the_reason(hub: type[FakeHub], tmp_path: Path) -> None:
    hub.stages[:] = ["BUILDING", "BUILD_ERROR"]
    with pytest.raises(SystemExit, match=r"line 60\n(line \d+\n)+DEMO NOT READY: BUILD_ERROR"):
        demo_space.main()
    hub.refuse, hub.log[:] = True, []
    with pytest.raises(SystemExit, match=r"DEMO NOT MADE.*\n.*Subscribe to PRO"):
        demo_space.main()
    assert not hub.log and (tmp_path / "README.md").read_text(encoding="utf-8") == demo_space.LINK_HERE


def test_the_link_comes_into_the_readme_once(tmp_path: Path) -> None:
    assert demo_space.LINK_HERE in (ROOT / "README.md").read_text(encoding="utf-8") or "huggingface.co/spaces/" in (
        ROOT / "README.md").read_text(encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n{demo_space.LINK_HERE}\n", encoding="utf-8")
    for _ in range(2):
        demo_space.link_in_readme(readme, "https://example.com/demo")
        assert readme.read_text(encoding="utf-8") == "# Title\n\n**[Try the live demo](https://example.com/demo)**\n"


def test_the_space_has_the_versions_of_the_lock_file() -> None:
    lock = {p["name"]: p.get("version") for p in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]}
    pins = dict(re.findall(r"^([a-z0-9-]+)==(\S+)$", (ROOT / "demo/requirements.txt").read_text(encoding="utf-8"), re.M))
    assert pins.pop("torch") == "2.13.0"  # the newest version of ZeroGPU, not the one of the lock file
    assert "transformers" in pins and pins == {name: lock[name] for name in pins}
    assert not {"pydantic", "httpx", "huggingface-hub", "numpy", "pyyaml"} & set(pins)  # Gradio decides about these
