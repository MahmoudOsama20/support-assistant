#!/usr/bin/env python3
"""A stand-in for the LLM provider, for load tests: the free tier allows 100 calls a day, a load test needs hundreds.

    python -m eval.fake_llm [--port 9999] [--fail-every N]

It speaks the same API, waits as long as the real calls did (the measured times in results/eval/shop/v2-agent.json, one after the
other), and gives replies that pass the checks of the assistant: a quote from the first passage, or SQL for the order in the
question. The answers are not good answers. They only make the assistant do all of its work.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import re
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from eval.suite_run import RESULTS_DIR

_PASSAGE = re.compile(r'<passage id="([^"]+)"[^>]*>\n(.*?)\n</passage>', re.S)
_ORDER = re.compile(r"(?<!\d)\d{6}(?!\d)")


def real_times(path: Path = RESULTS_DIR / "v2-agent.json") -> list[float]:
    """Seconds of each real LLM call of the last test run (the mean when a question needed two)."""
    raw = json.loads(path.read_text(encoding="utf-8"))["raw"]
    turns = [t for e in raw for t in e.get("turns", [e])]
    return [t["llm_ms"] / t["llm_calls"] / 1000 for t in turns if t.get("llm_calls")]


def reply_for(system: str, user: str) -> str:
    passage = _PASSAGE.search(user)
    if passage:
        lines = [ln.strip(" -*") for ln in passage[2].split("\n")[1:]]
        line = max(lines or [""], key=len)
        return json.dumps({"claims": [{"text": line, "chunk_id": passage[1], "quote": line}], "insufficient": False}, ensure_ascii=False)
    if '"label"' in system:
        return '{"label": "clarify"}'
    order = _ORDER.search(user)
    where = f" WHERE order_id = {order[0]}" if order else ""
    return json.dumps({"outcome": "sql", "sql": f"SELECT order_id, status FROM orders{where} LIMIT 5"})


def create_app(times: list[float], fail_every: int = 0) -> FastAPI:
    app, waits, count = FastAPI(), itertools.cycle(times), itertools.count(1)

    @app.post("/v1/chat/completions")
    async def complete(body: dict[str, Any]) -> JSONResponse:
        if fail_every and next(count) % fail_every == 0:
            return JSONResponse({"error": "limit"}, status_code=429, headers={"retry-after": "20"})
        await asyncio.sleep(next(waits))
        system, user = (m["content"] for m in body["messages"])
        text = reply_for(system, user)
        return JSONResponse({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": len(system + user) // 4, "completion_tokens": len(text) // 4}})

    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9999)
    p.add_argument("--fail-every", type=int, default=0, help="every Nth call gets 429 with a wait of 20 s")
    args = p.parse_args()
    uvicorn.run(create_app(real_times(), args.fail_every), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
