"""Prepare what is missing and start the assistant: python -m service.quickstart

Each step is skipped when its files are there: the settings file, the fine-tuned models, the shop database and the demo
accounts. The first start also downloads the two search models. About 2.5 GB in all.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from llm.env import ENV_FILE, load_dotenv_file
from routing.router import DEFAULT_RUN, RUNS
from service.accounts import DEFAULT_ACCOUNTS, make_demo
from shopdb.build import DEFAULT_OUT, build
from shopdb.fetch import RAW_DIR, fetch

MODELS_REPO = "MahmoudOsama20/nile-wallet-classifiers"
MODELS = ("e5-small-e15", DEFAULT_RUN)  # the intent model and the released router
NO_KEY = f"""
NOT STARTED: everything is ready, but there is no key for the language model yet.
Get a free one: https://console.groq.com/keys. Write it in {ENV_FILE} after GROQ_API_KEY= and run this command again.
Or use Ollama on this computer: docs/commands.md, "Without a Groq key".
"""


def settings(env: Path = ENV_FILE) -> bool:
    """Makes .env from the example. False when no language model is set."""
    if not env.is_file():
        shutil.copyfile(env.with_name(".env.example"), env)
    load_dotenv_file(env)
    return bool(os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("LLM_BASE_URL"))


def models(runs: Path = RUNS) -> None:
    missing = [name for name in MODELS if not (runs / name / "model" / "model.safetensors").is_file()]
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=MODELS_REPO, local_dir=str(runs), allow_patterns=[f"{name}/model/*" for name in missing])


def database(db: Path = DEFAULT_OUT, raw: Path = RAW_DIR) -> None:
    if not db.is_file():
        fetch(raw)
        build(raw, db)


def accounts(file: Path = DEFAULT_ACCOUNTS, db: Path = DEFAULT_OUT) -> None:
    if file.is_file():
        print("The demo accounts are there. New passwords: python -m service.accounts demo")
    else:
        make_demo(file, db)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-start", action="store_true", help="only prepare")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    key = settings()
    steps: list[tuple[str, Callable[[], None]]] = [("models", models), ("shop database", database), ("demo accounts", accounts)]
    for n, (name, step) in enumerate(steps, 1):
        print(f"[{n}/3] {name}", flush=True)
        step()
    if not key:
        raise SystemExit(NO_KEY)
    if args.no_start:
        return
    print("Starting. When you see \"warm-up done\", open the web page (README, \"Run it\").", flush=True)
    from service import serve

    sys.argv = ["serve"]
    serve.main()


if __name__ == "__main__":
    main()
