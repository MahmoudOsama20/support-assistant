#!/usr/bin/env python3
"""Make or update the public demo, a free "ZeroGPU" Space of Hugging Face (folder demo/).

    python scripts/demo_space.py                 # needs HF_TOKEN (a write token) and GROQ_API_KEY, .env works
    python scripts/demo_space.py --folder DIR    # only put the files together, to look at them or to run them on this PC

The Space gets the code, the documents, the shop database and the search index. It fetches the models itself. The Groq key becomes a
secret of the Space: the code there can use it, and nobody can read it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from domains import get_domain
from llm.env import load_dotenv_file
from routing.router import CALIBRATION_FILE, DEFAULT_RUN

ROOT = Path(__file__).resolve().parents[1]
ROUTERS = "MahmoudOsama20/nile-wallet-classifiers"  # scripts/hf_models.py puts the released router there
NAME = "support-assistant"
WAIT_S = 20 * 60
LOG_LINES = 40
LINK_HERE = "<!-- the link to the live demo comes here -->"
NOT_FREE = """DEMO NOT MADE: Hugging Face did not allow a free GPU Space for this account. It says:
  {error}
Free accounts need a confirmed email address and have to be older than 30 days, and they get two such Spaces. Nothing was changed."""


def put_together(folder: Path) -> int:
    """All files of the Space. Returns their size in bytes."""
    pack = get_domain("shop")
    if not pack.db_path.is_file():
        raise SystemExit(f"{pack.db_path} is missing: run python -m shopdb.fetch and python -m shopdb.build first")
    for file in ("app.py", "parts.py", "requirements.txt", "README.md"):
        shutil.copy2(ROOT / "demo" / file, folder / file)
    shutil.copytree(ROOT / "src", folder / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "eval", "mlops"))
    for path in (pack.kb_dir, pack.db_path, pack.dense_cache):
        target = folder / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            shutil.copytree(path, target)
        elif path.is_file():  # the search index may be missing: the Space builds it
            shutil.copy2(path, target)
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def wait_until_it_runs(api: Any, repo: str) -> str:
    """The last state of the Space: RUNNING, an error, or what it was when the time was over."""
    end, last = time.monotonic() + WAIT_S, ""
    while time.monotonic() < end:
        stage = str(api.get_space_runtime(repo).stage)
        if stage != last:
            print(f"  {time.strftime('%H:%M:%S')} {stage}", flush=True)
        if stage == "RUNNING" or "ERROR" in stage or stage in ("PAUSED", "STOPPED"):
            return stage
        last = stage
        time.sleep(10)
    return last


def link_in_readme(readme: Path, url: str) -> None:
    """README.md gets the link only when the page runs, so it never points to nothing."""
    text = readme.read_text(encoding="utf-8")
    readme.write_text(text.replace(LINK_HERE, f"**[Try the live demo]({url})**"), encoding="utf-8", newline="\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", type=Path, help="put the files here and stop")
    args = p.parse_args()
    if args.folder:
        args.folder.mkdir(parents=True)  # an error when it exists: old files must not stay in it
        print(f"{args.folder}: {put_together(args.folder) / 1e6:.0f} MB")
        return

    load_dotenv_file()
    token, key = os.getenv("HF_TOKEN"), os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
    if not token or not key:
        raise SystemExit("HF_TOKEN (a write token) and GROQ_API_KEY have to be in .env")
    from huggingface_hub import HfApi, SpaceHardware
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=token)
    if not api.file_exists(ROUTERS, f"{DEFAULT_RUN}/model/{CALIBRATION_FILE}"):
        raise SystemExit(f"{ROUTERS} does not have {DEFAULT_RUN} yet: run scripts/hf_models.py upload first")
    repo = f"{api.whoami()['name']}/{NAME}"
    try:
        api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware=SpaceHardware.ZERO_A10G, exist_ok=True)
    except HfHubHTTPError as exc:
        raise SystemExit(NOT_FREE.format(error=str(exc).strip().splitlines()[-1])) from exc
    api.add_space_secret(repo, "GROQ_API_KEY", key)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        print(f"uploading {put_together(folder) / 1e6:.0f} MB to {repo} ...", flush=True)
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=folder, commit_message="Update the demo", delete_patterns="*")
    time.sleep(15)  # until then an update still shows the state of the old version
    stage = wait_until_it_runs(api, repo)
    if stage != "RUNNING":
        lines = list(api.fetch_space_logs(repo, build="BUILD" in stage))[-LOG_LINES:]
        raise SystemExit("\n".join([*(line.rstrip() for line in lines), f"DEMO NOT READY: {stage}. The last lines of its log are above."]))
    link_in_readme(ROOT / "README.md", f"https://huggingface.co/spaces/{repo}")
    print(f"DEMO OK: https://huggingface.co/spaces/{repo} (the link is in README.md now)")


if __name__ == "__main__":
    main()
