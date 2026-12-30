#!/usr/bin/env python3
"""Which router the assistant uses. The answer is one small file in git, src/routing/release.json.

``promote`` changes it, but only for a run that passed mlops.gate with exactly these weights. ``rollback`` goes back to the
router before. Nothing else has to change: the service, the evaluations and scripts/hf_models.py all read this file. Commit it,
and the history of the file is the history of the releases.

    python -m mlops.release show
    python -m mlops.release promote router-v2-long
    python -m mlops.release rollback
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from routing.router import CALIBRATION_FILE, RELEASE_FILE, RUNS, model_id, read_release

ROOT = Path(__file__).resolve().parents[2]
GATES = ROOT / "results" / "gate"


def entry(run: str, decision: str) -> dict[str, Any]:
    """What we want to know about a released router later: the weights, the data and the decision."""
    summary = json.loads((RUNS / run / "train_summary.json").read_text(encoding="utf-8"))
    return {"run": run, "model_id": model_id(RUNS / run / "model"), "train_data": summary["train_sha256"][:12],
            "long_messages": (summary.get("long_sha256") or "")[:12] or None, "decision": decision,
            "released": datetime.now(UTC).date().isoformat()}


def write(release: dict[str, Any], path: Path = RELEASE_FILE) -> None:
    path.write_text(json.dumps(release, indent=1) + "\n", encoding="utf-8", newline="\n")


def promote(run: str) -> dict[str, Any]:
    gate_file = GATES / f"{run}.json"
    if not gate_file.is_file():
        raise SystemExit(f"{run} has no result of the quality check: python -m mlops.gate --candidate {run}")
    gate = json.loads(gate_file.read_text(encoding="utf-8"))
    if not gate["passed"]:
        raise SystemExit(f"{run} did not pass the quality check. The released router stays.")
    if not (RUNS / run / "model" / CALIBRATION_FILE).is_file():
        raise SystemExit(f"{run} is not calibrated: python -m routing.calibrate --run {run}")
    if gate["candidate"]["model_id"] != model_id(RUNS / run / "model"):
        raise SystemExit(f"the weights of {run} are not the ones that were checked: run the quality check again")
    old = read_release()
    if old["run"] == run:
        raise SystemExit(f"{run} is the released router already")
    if gate["released"]["run"] != old["run"]:
        raise SystemExit(f"{run} was compared with {gate['released']['run']}, but the released router is {old['run']} now: check it again")
    new = {**entry(run, gate["report"]), "previous": {k: v for k, v in old.items() if k != "previous"}}
    write(new)
    return new


def rollback() -> dict[str, Any]:
    old = read_release()
    if not old.get("previous"):
        raise SystemExit("there is no router before this one")
    new = {**old["previous"], "previous": None}
    write(new)
    return new


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["show", "promote", "rollback"])
    ap.add_argument("run", nargs="?", help="run folder under results/runs, for promote")
    args = ap.parse_args()
    if args.cmd == "promote" and not args.run:
        ap.error("promote needs a run")
    release = read_release() if args.cmd == "show" else promote(args.run) if args.cmd == "promote" else rollback()
    print(json.dumps(release, indent=1))
    if args.cmd != "show":
        print(f"The assistant uses {release['run']} after its next start. Commit {RELEASE_FILE.relative_to(ROOT).as_posix()} to keep it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
