"""service.quickstart: makes only what is missing."""
from __future__ import annotations

from pathlib import Path

import pytest

from service import quickstart


@pytest.fixture(autouse=True)
def no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GROQ_API_KEY", "LLM_API_KEY", "LLM_BASE_URL"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_settings_are_made_once_and_a_key_is_found(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("GROQ_API_KEY=\n", encoding="utf-8")
    env = tmp_path / ".env"
    assert not quickstart.settings(env) and env.is_file()
    env.write_text("GROQ_API_KEY=mine\n", encoding="utf-8")
    assert quickstart.settings(env) and env.read_text(encoding="utf-8") == "GROQ_API_KEY=mine\n"


def test_only_missing_models_are_downloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kw: calls.append(kw["allow_patterns"]))
    first, second = quickstart.MODELS
    for name in (first, second):
        quickstart.models(tmp_path)
        (tmp_path / name / "model").mkdir(parents=True)
        (tmp_path / name / "model" / "model.safetensors").write_bytes(b"x")
    quickstart.models(tmp_path)
    assert calls == [[f"{first}/model/*", f"{second}/model/*"], [f"{second}/model/*"]]


def test_a_database_and_accounts_that_are_there_stay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "there.db"
    file.write_bytes(b"x")
    quickstart.database(file, tmp_path)
    quickstart.accounts(file, file)
    assert file.read_bytes() == b"x" and "password: " not in capsys.readouterr().out
