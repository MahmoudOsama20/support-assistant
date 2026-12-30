"""The numbers behind the ops page."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_service import FakeAgent, make_result

from agent.user import User
from service import ops
from service.accounts import AccountStore
from service.app import create_app
from service.settings import Settings

PASSWORD = "a long password"


def line(n: int, **kw: Any) -> dict[str, Any]:
    return {"request_id": f"r{n:06d}", "ts": f"2027-01-04T10:{n // 60 % 60:02d}:{n % 60:02d}", "status": "success", "route": "rag", "route_confidence": 0.9,
            "route_basis": "single", "language": "ar", "query_chars": 40, "total_latency_ms": 100.0 + n, "timings_ms": {"router": 20.4, "total": 100.0},
            "degraded": False, "router": "router-x@abc", "detail": {"claims": ["private"]}, "sql": "SELECT 1", **kw}


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_tail_reads_the_end_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "t.jsonl"
    assert ops.tail(path) == []
    write(path, [line(n) for n in range(900)])
    with path.open("a", encoding="utf-8") as f:
        f.write('{"cut')                             # the service writes this line right now
    rows = ops.tail(path)
    assert len(rows) == ops.WINDOW and rows[-1]["request_id"] == "r000899"
    monkeypatch.setattr(ops, "MAX_BYTES", 5000)
    few = ops.tail(path)
    assert 5 < len(few) < 20 and few[-1]["request_id"] == "r000899"


def test_overview_counts_and_shows_no_texts() -> None:
    rows = [line(1), line(2, status="error", error_code="timeout", route="sql", total_latency_ms=45000.0), line(3, degraded=True)]
    r = ops.overview(rows)
    assert r["requests"] == 3 and r["status"] == {"success": 2, "error": 1} and r["degraded"] == 1
    assert [x["route"] for x in r["routes"]] == ["rag", "sql"] and r["routes"][1]["p95_ms"] == 45000
    assert r["newest"][0]["id"] == "r000003" and r["newest"][1]["error"] == "timeout" and r["newest"][0]["steps"] == {"router": 20}
    assert "private" not in json.dumps(r) and "SELECT" not in json.dumps(r)
    assert ops.overview([])["requests"] == 0 and ops.overview([])["p95_ms"] is None


def test_last_drift(tmp_path: Path) -> None:
    path = tmp_path / "drift.json"
    assert ops.last_drift(path) is None
    path.write_text("[1]", encoding="utf-8")
    assert ops.last_drift(path) is None
    path.write_text('{"scores": {"route": 0.1}, "alert": false}', encoding="utf-8")
    assert ops.last_drift(path) == {"scores": {"route": 0.1}, "alert": False}


def test_only_support_agents_see_the_page(tmp_path: Path) -> None:
    store = AccountStore(tmp_path / "accounts.db")
    store.save(User("mona", "customer", 1), PASSWORD)
    store.save(User("agent", "agent", None), PASSWORD)
    write(tmp_path / "t.jsonl", [line(1), line(2)])
    (tmp_path / "drift.json").write_text('{"scores": {"route": 0.3}, "alert": true}', encoding="utf-8")
    app = create_app(agent=FakeAgent(make_result()), trace_path=tmp_path / "t.jsonl", settings=Settings(_env_file=None, accounts_path=tmp_path / "accounts.db"))
    with TestClient(app) as client:
        def head(name: str) -> dict[str, str]:
            return {"Authorization": "Bearer " + client.post("/login", json={"name": name, "password": PASSWORD}).json()["token"]}

        assert client.get("/ops").status_code == 401 and client.get("/ops", headers={"Authorization": "Bearer x"}).status_code == 401
        assert client.get("/ops", headers=head("mona")).status_code == 403
        r = client.get("/ops", headers=head("agent"))
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
        body = r.json()
        assert body["requests"] == 2 and body["now"]["ready"] is True and body["drift"]["alert"] is True
