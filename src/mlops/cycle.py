#!/usr/bin/env python3
"""The whole cycle of dvc.yaml in one command: drift check, training, quality check, report.

It looks at the disk, the released router and the line endings first. Then it runs ``dvc repro``, which skips every step
that is up to date. A failed step stops the rest.

    uv run --group mlops python -m mlops.cycle
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from mlops.release import GATES, ROOT
from mlops.report import PAGE
from routing.router import CALIBRATION_FILE, RUNS

OLD, NEW = "router-v2-small", "router-v2-long"
FREE_GB = 2.0          # the new router has 0.47 GB, and saving a better round writes it a second time before the first one goes
TEXT = {".py", ".json", ".jsonl", ".txt", ".yaml", ".md"}


def inputs(dvc_yaml: Path = ROOT / "dvc.yaml") -> list[Path]:
    """The files in git that the steps read."""
    stages = yaml.safe_load(dvc_yaml.read_text(encoding="utf-8"))["stages"]
    names = {dep for stage in stages.values() for dep in stage["deps"] if not dep.startswith("results/")}
    return sorted(ROOT / name for name in names)


def unix_lines(paths: list[Path]) -> int:
    """Windows may have stored a text file with other line endings, and then its hash in dvc.lock is true on this PC only.
    Git sees no change: it stores the text with the short ending on every system."""
    changed = 0
    for path in paths:
        data = path.read_bytes()
        if path.suffix in TEXT and b"\r\n" in data:
            path.write_bytes(data.replace(b"\r\n", b"\n"))
            changed += 1
    return changed


def ready() -> None:
    model = RUNS / OLD / "model"
    if not (model / "model.safetensors").is_file() or not (model / CALIBRATION_FILE).is_file():
        raise SystemExit(f"{model} is not complete: python scripts/hf_models.py fetch --repo-id USER/nile-wallet-classifiers --run {OLD}")
    free = shutil.disk_usage(RUNS).free / 1e9
    if free < FREE_GB:
        raise SystemExit(f"only {free:.1f} GB free on the disk of {RUNS}: {FREE_GB:.0f} GB are needed")


def main() -> int:
    ready()
    if n := unix_lines(inputs()):
        print(f"{n} files had Windows line endings and have the usual ones now")
    code = subprocess.run([sys.executable, "-m", "dvc", "repro"], cwd=ROOT).returncode
    gate = GATES / f"{NEW}.json"
    if gate.is_file():
        for c in json.loads(gate.read_text(encoding="utf-8"))["checks"]:
            print(f"{'pass' if c['passed'] else 'FAIL'}  {c['name']}: {c['measured']}")
    print(f"CYCLE OK: read {PAGE.relative_to(ROOT).as_posix()}" if code == 0 else "CYCLE STOPPED: the step above says why")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
