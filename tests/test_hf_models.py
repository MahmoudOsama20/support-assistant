import importlib.util
from pathlib import Path

import pytest
import yaml

from routing.router import CALIBRATION_FILE, DEFAULT_RUN

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hf_models", ROOT / "scripts" / "hf_models.py")
hf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf)


def test_layout_matches_agent_constants():
    text = (ROOT / "src" / "agent" / "models.py").read_text(encoding="utf-8")
    assert DEFAULT_RUN in hf.MODELS
    for name in hf.MODELS:
        assert name in text or name == DEFAULT_RUN
        assert hf.model_dir(name) == ROOT / "results" / "runs" / name / "model"


def test_layout_matches_compose_mounts():
    """One folder for all models, so a new router needs no change in Docker."""
    volumes = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))["services"]["api"]["volumes"]
    assert "./results/runs:/app/results/runs:ro" in volumes


def test_fetch_can_get_an_older_router(tmp_path, monkeypatch):
    import huggingface_hub

    asked = []

    def fake(**kw):
        asked.extend(kw["allow_patterns"])
        for pattern in kw["allow_patterns"]:
            d = tmp_path / pattern.removesuffix("/*")
            d.mkdir(parents=True)
            for name in ("config.json", "model.safetensors", CALIBRATION_FILE):
                (d / name).write_text("{}")

    monkeypatch.setattr(hf, "RUNS", tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    hf.fetch("user/repo", ["router-v2-small"])
    assert asked == ["router-v2-small/model/*"]
    hf.fetch("user/repo", [m for m in hf.MODELS if m != "router-v2-small"])


def test_check_local_fails_loudly(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "RUNS", tmp_path)
    with pytest.raises(SystemExit):
        hf.check_local("m")                       # folder missing
    d = tmp_path / "m" / "model"
    d.mkdir(parents=True)
    with pytest.raises(SystemExit):
        hf.check_local("m")                       # no config.json
    (d / "config.json").write_text("{}")
    with pytest.raises(SystemExit):
        hf.check_local("m")                       # no weights
    (d / "model.safetensors").write_bytes(b"x")
    assert hf.check_local("m") == d


def test_router_v2_is_not_shared_without_its_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "RUNS", tmp_path)
    d = tmp_path / DEFAULT_RUN / "model"
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"x")
    with pytest.raises(SystemExit, match=r"routing\.calibrate"):
        hf.check_local(DEFAULT_RUN)
    (d / CALIBRATION_FILE).write_text("{}")
    assert hf.check_local(DEFAULT_RUN) == d


def test_upload_requires_token_before_any_network(monkeypatch):
    monkeypatch.setattr(hf, "load_dotenv_file", lambda: None)  # never use a real token from .env here
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        hf.upload("user/repo", public=False)


def test_upload_can_send_only_the_new_router(tmp_path, monkeypatch):
    import huggingface_hub

    sent = []

    class Api:
        def __init__(self, token):
            assert token == "x"

        def create_repo(self, *args, **kw):
            assert kw["private"] is False and kw["exist_ok"]

        def upload_folder(self, **kw):
            sent.append(kw["path_in_repo"])

    monkeypatch.setattr(hf, "load_dotenv_file", lambda: None)
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(hf, "RUNS", tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    d = tmp_path / "router-v3" / "model"
    d.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", CALIBRATION_FILE):
        (d / name).write_text("{}")
    hf.upload("user/repo", public=True, names=["router-v3"])
    assert sent == ["router-v3/model"]


def test_upload_checks_local_files_first(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "load_dotenv_file", lambda: None)
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(hf, "RUNS", tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        hf.upload("user/repo", public=False)


def test_card_is_the_page_of_the_models(monkeypatch, capsys):
    calls = []

    class Api:
        def __init__(self, token):
            assert token == "t"

        def upload_file(self, **kw):
            calls.append((kw["path_in_repo"], Path(kw["path_or_fileobj"])))

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr(hf, "load_dotenv_file", lambda: None)
    monkeypatch.setenv("HF_TOKEN", "t")
    hf.card("user/repo")
    assert calls == [("README.md", hf.CARD)] and "CARD OK" in capsys.readouterr().out
    text = hf.CARD.read_text(encoding="utf-8")
    assert yaml.safe_load(text.split("---")[1])["license"] == "mit" and all(f"`{name}`" in text for name in hf.MODELS)
