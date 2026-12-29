#!/usr/bin/env python3
"""How does the service do with 1, 5 and 20 users at the same time? No LLM quota: it runs with eval.fake_llm.

    python -m eval.load_test                      # starts the fake LLM and the service itself, about 5 minutes
    python -m eval.load_test --users 1 5 20 --seconds 60 --search full --name full

Each user asks, reads for 2 seconds and asks again, as a support agent, so every tool works. The questions are answerable dev questions of the shop
suite. Everything is real except the LLM: router, search, SQL checks and database. The limits of the service are off, because they would stop the test.
The result goes to results/eval/shop/load_<name>.json. Restart nothing else on the PC meanwhile.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import random
import secrets
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from agent.user import STAFF
from eval.suite_build import OUT_DIR as SUITE_DIR
from eval.suite_run import RESULTS_DIR, load_jsonl
from service.accounts import AccountStore
from service.trace_stats import percentile

THINK_S = 2.0


def questions(seed: int = 7) -> list[str]:
    cases = [c["query"] for c in load_jsonl(SUITE_DIR / "cases.jsonl") if c["split"] == "dev" and c["category"] != "attack"]
    random.Random(seed).shuffle(cases)
    return cases


def summary(rows: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    """``rows``: ms, http, action of each request."""
    ok = [r["ms"] for r in rows if r["http"] == 200]
    rag = [r["ms"] for r in rows if r["http"] == 200 and "rag" in str(r["action"])]
    out: dict[str, Any] = {"requests": len(rows), "errors": len(rows) - len(ok), "per_minute": round(len(ok) / seconds * 60, 1),
                           "http": {str(k): v for k, v in sorted(Counter(r["http"] or r["action"] for r in rows).items(), key=str)}}
    for name, ms in (("all", ok), ("policy", rag)):
        out[name] = {"n": len(ms), "p50_s": round(percentile(ms, 0.5) / 1000, 2), "p95_s": round(percentile(ms, 0.95) / 1000, 2)} if ms else None
    return out


async def level(url: str, token: str, users: int, seconds: float) -> dict[str, Any]:
    texts, rows = itertools.cycle(questions()), []
    end = time.perf_counter() + seconds

    async def user(n: int, client: httpx.AsyncClient) -> None:
        await asyncio.sleep(THINK_S * n / users)  # not all in the same moment
        while time.perf_counter() < end:
            t = time.perf_counter()
            try:
                r = await client.post(f"{url}/chat", json={"query": next(texts)}, headers={"Authorization": f"Bearer {token}"})
                http, action = r.status_code, r.json().get("type")
            except httpx.HTTPError as exc:
                http, action = 0, type(exc).__name__
            rows.append({"ms": (time.perf_counter() - t) * 1000, "http": http, "action": action})
            await asyncio.sleep(THINK_S)

    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=90, trust_env=False) as client:
        await asyncio.gather(*(user(n, client) for n in range(users)))
    return {"users": users, **summary(rows, time.perf_counter() - started)}


def start(args: argparse.Namespace, folder: Path, port: int, llm_port: int) -> tuple[list[subprocess.Popen[bytes]], str]:
    """The fake LLM and the service, with their own account and their own trace file."""
    password = secrets.token_urlsafe(12)
    AccountStore(folder / "accounts.db").save(STAFF, password)
    env = {**os.environ, "LLM_BASE_URL": f"http://127.0.0.1:{llm_port}/v1", "LLM_API_KEY": "fake", "LLM_MODEL": f"fake-{secrets.token_hex(4)}",
           "LLM_BACKUP_URL": "", "RATE_LIMIT_CALLER": "0", "RATE_LIMIT_TOTAL": "0", "MAX_ACTIVE_REQUESTS": "0", "OTEL_EXPORTER_OTLP_ENDPOINT": "",
           "SEARCH_MODELS": args.search, "ACCOUNTS_PATH": str(folder / "accounts.db"), "TRACE_PATH": str(folder / "traces.jsonl"),
           "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
    log = (folder / "service.log").open("wb")
    commands = [["eval.fake_llm", "--port", str(llm_port)], ["service.serve", "--port", str(port)]]
    return [subprocess.Popen([sys.executable, "-m", *c], env=env, stdout=log, stderr=log) for c in commands], password


def wait_ready(url: str, processes: list[subprocess.Popen[bytes]], limit_s: float = 300) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < limit_s:
        if any(p.poll() is not None for p in processes):
            raise SystemExit("the service stopped while it was starting")
        try:
            if httpx.get(f"{url}/readyz", timeout=5, trust_env=False).status_code == 200:
                return time.perf_counter() - started
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit("the service was not ready in time")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--users", type=int, nargs="+", default=[1, 5, 20])
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--search", choices=["auto", "full", "onnx"], default="auto")
    p.add_argument("--name", default="pc")
    p.add_argument("--port", type=int, default=8123)
    args = p.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        processes, password = start(args, folder, args.port, args.port + 1)
        try:
            try:
                ready = wait_ready(url, processes)
            except SystemExit:
                print((folder / "service.log").read_text(encoding="utf-8", errors="replace")[-3000:])
                raise
            print(f"ready after {ready:.0f} s", flush=True)
            token = httpx.post(f"{url}/login", json={"name": STAFF.name, "password": password}, timeout=10, trust_env=False).json()["token"]
            levels = []
            for users in args.users:
                levels.append(asyncio.run(level(url, token, users, args.seconds)))
                print(json.dumps(levels[-1]), flush=True)
        finally:
            for process in processes:
                process.terminate()
            for process in processes:
                process.wait(timeout=30)
        log = (folder / "service.log").read_text(encoding="utf-8", errors="replace").splitlines()
        problems = Counter(ln.split(" ", 2)[-1][:100] for ln in log if " WARNING " in ln or " ERROR " in ln or "Error" in ln)
        print("in the log:", problems.most_common(8))
    out = RESULTS_DIR / f"load_{args.name}.json"
    out.write_text(json.dumps({"search": args.search, "cpus": os.cpu_count(), "think_s": THINK_S, "seconds": args.seconds,
                               "ready_s": round(ready, 1), "levels": levels}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
