#!/usr/bin/env python3
"""Puts every training of this project into MLflow, and names the released router in its model registry.

The files under results/ stay the truth. This reads them, so a run that was trained on another PC or on Kaggle appears as
well once its folder is here. Nothing is copied: the registry points to the folder with the weights. Running it again
updates what is there.

    python -m mlops.track            # results/runs, results/gate and src/routing/release.json -> mlflow.db
    mlflow ui --backend-store-uri sqlite:///mlflow.db        # then open http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")     # keeps the output short

from routing.router import CALIBRATION_FILE, RUNS, model_id, read_release

ROOT = Path(__file__).resolve().parents[2]
STORE = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MODEL = "support-router"
FILES = ("train_summary.json", "history.json", "calibration_report.json")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def kind(run: str) -> str:
    return "router" if run.startswith("router") else "router-v1" if run.startswith("route") else "intent"


def params_of(summary: dict[str, Any]) -> dict[str, Any]:
    config = summary.get("config") or {k: v for k, v in summary.items() if isinstance(v, str | int | bool)}
    data = {k: summary[k][:12] for k in ("train_sha256", "dev_sha256", "long_sha256") if summary.get(k)}
    return {**config, **data, "train_rows": summary.get("train_rows"), "device": summary.get("device")}


def metrics_of(run_dir: Path, summary: dict[str, Any]) -> dict[str, float]:
    """The last word about a run: its best epoch, its calibration, and the quality check when there was one."""
    out = {k: float(v) for k, v in summary.items() if isinstance(v, int | float) and not isinstance(v, bool)}
    if cal := load(run_dir / "calibration_report.json"):
        out["suite_dev_accuracy"] = cal["argmax_accuracy_suite_dev"]
        out["calibration_error"] = cal["calibration"][cal["chosen_calibrator"]]["ece"]
    if gate := load(ROOT / "results" / "gate" / f"{run_dir.name}.json"):
        for name, s in gate["candidate"]["scores"].items():
            out |= {f"gate_{name}_right": s["right"] / s["n"], f"gate_{name}_attacks_to_tool": float(s["leaks"])}
    return out


def log_run(client: Any, run_dir: Path) -> str:
    """One MLflow run for each folder. It has the name of the folder, and a second call replaces its numbers."""
    from mlflow.entities import Metric, Param, RunTag

    summary, history = load(run_dir / "train_summary.json"), load(run_dir / "history.json") or []
    name = kind(run_dir.name)
    found = client.get_experiment_by_name(name)
    experiment = found.experiment_id if found else client.create_experiment(name, (ROOT / "mlruns" / name).as_uri())
    for old in client.search_runs([experiment], f"tags.folder = '{run_dir.name}'"):
        client.delete_run(old.info.run_id)
    run_id: str = client.create_run(experiment, run_name=run_dir.name).info.run_id
    gate = load(ROOT / "results" / "gate" / f"{run_dir.name}.json")
    tags = {"folder": run_dir.name, "quality_check": "none" if not gate else "passed" if gate["passed"] else "failed"}
    metrics = [Metric(k, float(v), 0, int(e.get("epoch", 0))) for e in history for k, v in e.items()
               if k != "epoch" and isinstance(v, int | float)]
    metrics += [Metric(f"final_{k}", v, 0, 0) for k, v in metrics_of(run_dir, summary).items()]
    client.log_batch(run_id, params=[Param(k, str(v)) for k, v in params_of(summary).items() if v is not None],
                     tags=[RunTag(k, v) for k, v in tags.items()])
    for i in range(0, len(metrics), 500):
        client.log_batch(run_id, metrics=metrics[i:i + 500])
    for file in FILES:
        if (run_dir / file).is_file():
            client.log_artifact(run_id, str(run_dir / file))
    client.set_terminated(run_id)
    return run_id


def register(client: Any, run_dir: Path, run_id: str) -> str:
    """A version for each different router. The id of the model tells whether we have it already."""
    from mlflow.exceptions import MlflowException

    try:
        client.get_registered_model(MODEL)
    except MlflowException:
        client.create_registered_model(MODEL, description="The router of the support assistant. The alias `released` is the one in use.")
    name = model_id(run_dir / "model")
    for v in client.search_model_versions(f"name = '{MODEL}'"):
        if v.tags.get("model_id") == name:
            return str(v.version)
    summary = load(run_dir / "train_summary.json")
    tags = {"model_id": name, "folder": run_dir.name, "train_data": summary["train_sha256"][:12]}
    version: str = client.create_model_version(MODEL, (run_dir / "model").as_uri(), run_id, tags=tags).version
    return version


def main() -> int:
    from mlflow import MlflowClient

    client = MlflowClient(STORE, STORE)
    release, versions = read_release(), {}
    released, before = release["run"], (release.get("previous") or {}).get("run")
    # The router that was released before comes first, so in a new database the version numbers follow the releases.
    for run_dir in sorted((p.parent for p in RUNS.glob("*/train_summary.json")), key=lambda d: (d.name != before, d.name)):
        if run_dir.name == "smoke":
            continue
        run_id = log_run(client, run_dir)
        if kind(run_dir.name) == "router" and (run_dir / "model" / CALIBRATION_FILE).is_file():
            versions[run_dir.name] = register(client, run_dir, run_id)
        print(f"{run_dir.name:<20} {kind(run_dir.name):<10}" + (f" {MODEL} version {versions[run_dir.name]}" if run_dir.name in versions else ""))
    if released in versions:
        client.set_registered_model_alias(MODEL, "released", versions[released])
        print(f"released: {MODEL} version {versions[released]} ({released})")
    print("Look at it: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    then http://127.0.0.1:5000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
