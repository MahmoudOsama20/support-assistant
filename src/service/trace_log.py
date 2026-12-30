"""JSONL request tracing: one line per /chat request."""
from __future__ import annotations

import asyncio
import json
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_PRIVATE = (
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[email]"),
    # Phone, card and order numbers: six digits or more, also with spaces or dashes in between. Dates stay.
    (re.compile(r"(?<![\w.])(?!\d{4}-\d\d-\d\d)\+?\d(?:[ -]?\d){5,}(?![\w])"), "[number]"),
)


def redact(value: Any) -> Any:
    """Emails and long numbers out of every text in ``value`` (a text, or lists and dicts with texts)."""
    if isinstance(value, str):
        for pattern, label in _PRIVATE:
            value = pattern.sub(label, value)
        return value
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


class TraceWriter:
    """Appends to one file. At ``max_bytes`` the file becomes ``<name>.1`` and a new one starts, so the disk cannot fill up."""

    def __init__(self, path: Path | str, max_bytes: int = 50_000_000) -> None:
        self.path, self.max_bytes = Path(path), max_bytes
        self._lock = threading.Lock()

    def _append(self, line: str) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file() and self.path.stat().st_size >= self.max_bytes:
                self.path.replace(self.path.with_name(self.path.name + ".1"))
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    async def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        await asyncio.to_thread(self._append, line)


def build_record(
    *,
    request_id: str,
    query: str,
    wall_ms: float,
    http_status: int,
    payload: dict[str, Any],
    result: Any | None,
    log_query: bool = False,
    role: str | None = None,
    user: str | None = None,
    router: str | None = None,
) -> dict[str, Any]:
    """Flatten the public response + AgentResult internals into one trace record. ``user`` is a code, not a name. For a
    customer the claims of the answer are left out: they say what happened to their order."""
    meta = payload.get("metadata") or {}
    detail = getattr(result, "detail", None) or {}
    if role == "customer" and isinstance(detail, dict):
        detail = {k: len(v) if k in ("claims", "dropped_claims") and v is not None else v for k, v in detail.items()}
    llm = detail.get("llm") if isinstance(detail, dict) else None
    llm = llm if isinstance(llm, dict) else None
    citations = [
        {"doc_id": c.get("doc_id"), "chunk_id": c.get("chunk_id")}
        for c in (getattr(result, "citations", None) or [])
    ]
    record: dict[str, Any] = {
        "request_id": request_id,
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "role": role,
        "user": user,
        "query_chars": len(query),
        "language": payload.get("language"),
        "intent": payload.get("intent"),
        "intent_confidence": payload.get("intent_confidence"),
        "route": payload.get("route"),
        "route_confidence": payload.get("route_confidence"),
        "type": payload.get("type"),
        "status": payload.get("status"),
        "tool": payload.get("tool"),
        "router": router,  # name and id of the model that decided
        "route_basis": getattr(result, "route_basis", None),  # router v2 only
        "route_set": getattr(result, "route_set", None),
        "link": getattr(result, "link", None),
        "options": payload.get("options"),
        "reason": payload.get("reason"),
        "error_code": payload.get("code"),
        "http_status": http_status,
        "flags": meta.get("flags"),
        "timings_ms": meta.get("timings_ms"),
        "total_latency_ms": round(wall_ms, 2),
        "degraded": meta.get("degraded"),
        "sql": redact(payload.get("sql")),
        "row_count": payload.get("row_count"),
        "citations": citations,
        "llm_cached": llm.get("cached") if llm else None,
        "llm_latency_ms": llm.get("latency_ms") if llm else None,
        "detail": redact(detail),
    }
    if log_query:
        record["query"] = redact(query)[:300]
    return record
