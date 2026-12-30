import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_compose() -> dict:
    return yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))


def test_api_healthcheck_has_start_period():
    hc = load_compose()["services"]["api"]["healthcheck"]
    assert hc["test"][0] == "CMD"
    assert "start_period" in hc


def test_db_and_model_mounts_are_read_only():
    volumes = load_compose()["services"]["api"]["volumes"]
    for target in ("/app/data/db", "results/runs/router-v2-small/model", "results/runs/route-e5small/model",
                   "results/runs/e5-small-e15/model"):
        mounts = [v for v in volumes if target in v]
        assert len(mounts) == 1, target
        assert mounts[0].endswith(":ro"), mounts[0]


def test_no_secrets_baked_in():
    api = load_compose()["services"]["api"]
    env_file = api["env_file"]
    assert ".env" in ([env_file] if isinstance(env_file, str) else env_file)
    for name in ("Dockerfile", "compose.yaml"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "API_KEY" not in text, name
    assert "COPY . " not in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_dockerignore_excludes_secrets_and_weights():
    lines = {ln.strip() for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()}
    assert {".env", "results", "venv", "data/db"} <= lines


def test_dockerfile_serves_on_all_interfaces():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "service.serve" in text and "0.0.0.0" in text


def test_dockerfile_installs_from_lock_with_cpu_torch():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "uv sync --frozen --no-dev --extra cpu" in text
    assert (ROOT / "uv.lock").is_file()


def test_service_dependencies_are_pinned():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps = [d.replace(" ", "").lower() for d in project["dependencies"]]
    for pkg in ("fastapi", "uvicorn", "transformers", "pydantic"):
        assert any(d.startswith(pkg + "==") for d in deps), f"{pkg} is not pinned"
    for extra in ("cpu", "cu126"):
        assert project["optional-dependencies"][extra] == ["torch==2.14.1"]


def test_every_port_is_open_on_this_pc_only():
    for name in ("compose.yaml", "compose.monitoring.yaml"):
        for service in yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"].values():
            assert all(str(p).startswith("127.0.0.1:") for p in service.get("ports", [])), name


def test_dashboard_and_alerts_use_metrics_that_exist():
    import json
    import re

    from service.metrics import Metrics

    known = {m.name for m in Metrics().registry.collect()} | {"up"}
    board = json.loads((ROOT / "deploy/grafana/dashboards/support-assistant.json").read_text(encoding="utf-8"))
    alerts = yaml.safe_load((ROOT / "deploy/alerts.yml").read_text(encoding="utf-8"))
    exprs = [t["expr"] for p in board["panels"] for t in p["targets"]] + [r["expr"] for g in alerts["groups"] for r in g["rules"]]
    for expr in exprs:
        names = re.findall(r"\b(?:assistant|router|llm|search)_\w+", expr)
        assert names, expr
        assert {re.sub(r"_(total|bucket)$", "", n) for n in names} <= known, expr
