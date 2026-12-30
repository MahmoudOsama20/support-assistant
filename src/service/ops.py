"""What the ops page shows (GET /ops, for support agents only): the newest lines of the trace log, and the last drift check.

It reads files only, so it says the same after a restart. The trace log holds no names and no texts of customers.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from service.trace_stats import percentile

WINDOW, NEWEST = 500, 25          # requests in the numbers, and in the list
MAX_BYTES = 4_000_000             # of the end of the file: about 3,000 lines

Row = dict[str, Any]


def tail(path: Path, lines: int = WINDOW) -> list[Row]:
    """The last requests of the trace log, oldest first. A line that cannot be read is left out."""
    if not path.is_file():
        return []
    with path.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - MAX_BYTES))
        data = f.read()
    raw = data.split(b"\n")[1 if size > MAX_BYTES else 0:]          # the first one is cut
    rows = []
    for line in raw[-lines - 1:]:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("ts"):
            rows.append(row)
    return rows[-lines:]


def times(rows: list[Row]) -> dict[str, float | None]:
    ms = [float(r["total_latency_ms"]) for r in rows if r.get("total_latency_ms") is not None]
    return {"p50_ms": round(percentile(ms, 0.5)) if ms else None, "p95_ms": round(percentile(ms, 0.95)) if ms else None}


def short(row: Row) -> Row:
    """One request for the list. The steps are the parts of its time."""
    steps = {k: round(float(v)) for k, v in (row.get("timings_ms") or {}).items() if k != "total" and v}
    return {"id": row.get("request_id"), "ts": row["ts"], "status": row.get("status"), "error": row.get("error_code"), "route": row.get("route"),
            "confidence": row.get("route_confidence"), "basis": row.get("route_basis"), "language": row.get("language"), "chars": row.get("query_chars"),
            "ms": round(float(row.get("total_latency_ms") or 0)), "steps": steps, "cached": row.get("llm_cached"),
            "degraded": bool(row.get("degraded")), "router": row.get("router")}


def overview(rows: list[Row]) -> Row:
    by_route: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_route[str(r.get("route"))].append(r)
    status = Counter(str(r.get("status")) for r in rows)
    return {
        "requests": len(rows), "from": rows[0]["ts"] if rows else None, "to": rows[-1]["ts"] if rows else None, **times(rows),
        "status": dict(status.most_common()), "degraded": sum(bool(r.get("degraded")) for r in rows),
        "routes": [{"route": name, "requests": len(part), **times(part)} for name, part in sorted(by_route.items(), key=lambda x: -len(x[1]))],
        "newest": [short(r) for r in reversed(rows[-NEWEST:])],
    }


def last_drift(path: Path) -> Row | None:
    """The result of python -m mlops.drift check, when there is one."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return result if isinstance(result, dict) and "scores" in result else None
