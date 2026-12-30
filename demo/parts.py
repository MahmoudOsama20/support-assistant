"""The parts of the demo that need neither Gradio nor a GPU, so that the tests can use them."""
from __future__ import annotations

import asyncio
import html
import json
import logging
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, time, timedelta
from typing import Any

import httpx

log = logging.getLogger("demo")
LABELS = {"clarification": "One question first", "handoff": "For our team", "refusal": "Not answered", "error": "Something went wrong"}
SHOWN_ROWS = 10


class DailyCap(httpx.AsyncBaseTransport):
    """Lets ``limit`` calls a day through to the provider. Then it answers as a provider without free calls does: come back tomorrow."""

    def __init__(self, limit: int, inner: httpx.AsyncBaseTransport | None = None,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self.limit, self.inner, self._now = limit, inner or httpx.AsyncHTTPTransport(), now
        self.day, self.used = now().date(), 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        now = self._now()
        if now.date() != self.day:
            self.day, self.used = now.date(), 0
        if self.used >= self.limit:
            left = datetime.combine(now.date() + timedelta(days=1), time.min, UTC) - now
            return httpx.Response(429, headers={"retry-after": str(math.ceil(left.total_seconds()))}, text="no more calls today")
        self.used += 1
        return await self.inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self.inner.aclose()


class LentGpu(httpx.AsyncBaseTransport):
    """The backup LLM. It runs in this process, and for the ``LLMClient`` it looks like a provider.
    ``write(messages, max_tokens)`` returns the text; it fails when no GPU is free or the visitor has used up their GPU time."""

    def __init__(self, write: Callable[[list[dict[str, str]], int], str]) -> None:
        self.write = write

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        try:
            text = await asyncio.to_thread(self.write, body["messages"], body["max_tokens"])  # keeps the context: whose GPU time it is
        except Exception as exc:
            log.warning("no answer from the lent GPU: %s", exc)
            return httpx.Response(503, text=type(exc).__name__)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def block(text: str, extra: str = "") -> str:
    """Text as it is, never as Markdown or HTML. Each block finds its own direction, for Arabic."""
    return f'<div dir="auto" style="white-space: pre-line;{extra}">{html.escape(text)}</div>'


def table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    one_line = ' style="white-space: nowrap; padding: 4px 10px"'
    head = "".join(f"<th{one_line}>{html.escape(str(c))}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td{one_line}>{'–' if v is None else html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in rows[:SHOWN_ROWS])
    more = block(f"{SHOWN_ROWS} of {len(rows)} rows are shown.") if len(rows) > SHOWN_ROWS else ""
    return f'<div dir="ltr" style="overflow-x: auto"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{more}'


def marked(passage: str, quotes: Sequence[str]) -> str:
    """The passage with the quotes of the answer in it marked."""
    text = html.escape(passage)
    for quote in sorted({html.escape(q) for q in quotes if q.strip()}, key=len, reverse=True):
        text = text.replace(quote, f"<mark>{quote}</mark>", 1)
    return f'<div dir="auto" style="white-space: pre-line">{text}</div>'


def said(content: str, title: str = "") -> dict[str, Any]:
    """A message of the assistant in the format of Gradio. One with a title is closed until somebody clicks on it."""
    return {"role": "assistant", "content": content, **({"metadata": {"title": title, "status": "done"}} if title else {})}


def as_messages(answer: dict[str, Any], calls: Sequence[str] = ()) -> list[dict[str, Any]]:
    """An answer of the assistant (the JSON of POST /chat) as chat messages: the text, the rows, the sources, the details."""
    label = LABELS.get(answer["type"])
    text = block(label, " font-size: 0.85em; opacity: 0.7") if label else ""
    text += block(answer.get("answer") or answer["message"])
    if answer.get("columns"):
        text += table(answer["columns"], answer["rows"])
    if answer["metadata"].get("degraded"):
        text += block("No language model was free, so this answer is short.", " font-size: 0.85em; opacity: 0.7")
    out = [said(text)]
    sources = answer.get("citations", [])
    if sources:
        out.append(said("".join(f"<p><b>{html.escape(c['title'])}</b></p>" + marked(c["passage"] or c["snippet"], c["quotes"]) for c in sources),
                        "Sources: " + ", ".join(dict.fromkeys(c["title"] for c in sources))))
    details = [f"decision: {answer['route']} ({answer['route_confidence']:.0%})",
               "time: " + ", ".join(f"{name} {ms:.0f} ms" for name, ms in answer["metadata"]["timings_ms"].items()),
               *(f"language model: {call}" for call in calls)]
    if answer.get("sql"):
        details.append(f"SQL: {answer['sql']}")
    out.append(said(f'<div dir="ltr" style="white-space: pre-wrap; font-family: monospace">{html.escape(chr(10).join(details))}</div>', "Details"))
    return out
