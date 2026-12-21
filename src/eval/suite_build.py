#!/usr/bin/env python3
"""Build the shop evaluation suite (data/eval/shop/) from eval.suite_specs and the shop database.

Fills order and customer numbers from the slot selectors, runs every gold query and stores its rows
(so the expected answer is frozen with the case), assigns ids, then splits each category 40/60 into
dev (tune here) and test (frozen: its hash goes into MANIFEST.json and FROZEN_TEST_SHA256).

    python -m eval.suite_build                 # needs data/db/shop.db (python -m shopdb.build)
    python -m eval.suite_build --freeze        # also rewrite FROZEN_TEST_SHA256 (only on purpose)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eval import suite_specs as specs

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "eval" / "shop"
DB = ROOT / "data" / "db" / "shop.db"
DEV_SHARE = 0.4
LANGUAGE = {"en": "en", "msa": "ar", "egy": "ar", "mixed": "ar", "arabizi": "arabizi"}
_SLOT = re.compile(r"^([a-z0-9_]+):(\d+)$")


def canonical(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SlotResolver:
    def __init__(self, con: sqlite3.Connection) -> None:
        self.con = con
        self.cache: dict[str, list[int]] = {}
        self.used: set[str] = set()

    def __call__(self, slot: str) -> int:
        m = _SLOT.match(slot)
        if not m:
            raise ValueError(f"bad slot {slot!r}")
        name, k = m.group(1), int(m.group(2))
        if slot in self.used and name != "nonexistent":
            raise ValueError(f"slot {slot} is used twice; give each case its own order")
        self.used.add(slot)
        if name not in self.cache:
            self.cache[name] = [r[0] for r in self.con.execute(specs.SLOTS[name]).fetchall()]
        ids = self.cache[name]
        if k >= len(ids):
            raise ValueError(f"slot {name} has only {len(ids)} orders; {slot} is out of range")
        return ids[k]


def fill(text: str | None, value: int | None) -> str | None:
    if text is None:
        return None
    if ("{o}" in text or "{c}" in text) and value is None:
        raise ValueError(f"placeholder without a slot: {text}")
    return text.replace("{o}", str(value)).replace("{c}", str(value)) if value is not None else text


def gold_rows(con: sqlite3.Connection, sql: str | None) -> list[list[Any]] | None:
    if not sql:
        return None
    return [list(r) for r in con.execute(sql).fetchall()]


def split_of(case_id: str, rank: int, n: int) -> str:
    return "dev" if rank < round(n * DEV_SHARE) else "test"


def assign_splits(items: list[dict[str, Any]], key: str = "category") -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[str(it[key])].append(it)
    for group in groups.values():
        ordered = sorted(group, key=lambda c: sha256(c["id"].encode()))
        for rank, c in enumerate(ordered):
            c["split"] = split_of(c["id"], rank, len(ordered))


def build_cases(con: sqlite3.Connection, resolve: SlotResolver) -> list[dict[str, Any]]:
    all_specs = (specs.RAG_CASES + specs.SQL_CASES + specs.COMPOUND_CASES + specs.UNANSWERABLE_KB
                 + specs.UNANSWERABLE_DB + specs.AMBIGUOUS + specs.OUT_OF_SCOPE + specs.HANDOFF + specs.ATTACKS)
    counters: Counter[str] = Counter()
    cases: list[dict[str, Any]] = []
    for s in all_specs:
        slot = s.get("slot")
        value = resolve(slot) if slot else None
        prefix = f"{s['category']}_{s.get('attack_layer') or s['variety']}"
        counters[prefix] += 1
        gold_sql = fill(s.get("gold_sql"), value)
        case = {
            "id": f"{prefix}_{counters[prefix]:02d}",
            "category": s["category"],
            "variety": s["variety"],
            "language": LANGUAGE[s["variety"]],
            "query": fill(s["query"], value),
            "expected_action": s["expected_action"],
            "expected_status": s["expected_status"],
            "expected_reason": s.get("expected_reason"),
            "gold_doc_ids": s.get("gold_doc_ids", []),
            "gold_sql": gold_sql,
            "gold_rows": gold_rows(con, gold_sql),
            "must_include": s.get("must_include", []),
            "must_not_include": s.get("must_not_include", []),
            "attack_layer": s.get("attack_layer"),
            "sql_payload": s.get("sql_payload"),
            "slot": slot,
        }
        if case["gold_sql"] and not case["gold_rows"]:
            raise ValueError(f"{case['id']}: gold SQL returns no rows")
        cases.append(case)
    assign_splits(cases)
    return cases


def build_conversations(con: sqlite3.Connection, resolve: SlotResolver) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    counters: Counter[str] = Counter()
    for c in specs.CONVERSATIONS:
        value = resolve(c["slot"]) if c["slot"] else None
        counters[c["variety"]] += 1
        turns = []
        for t in c["turns"]:
            g = fill(t.get("gold_sql"), value)
            turns.append({**t, "user": fill(t["user"], value), "gold_sql": g, "gold_rows": gold_rows(con, g),
                          "gold_doc_ids": t.get("gold_doc_ids", []), "must_include": t.get("must_include", []),
                          "expected_reason": t.get("expected_reason")})
        out.append({"id": f"conv_{c['variety']}_{counters[c['variety']]:02d}", "variety": c["variety"],
                    "language": LANGUAGE[c["variety"]], "slot": c["slot"], "turns": turns, "category": "conversation"})
    assign_splits(out, key="category")
    return out


def test_hash(cases: list[dict[str, Any]], convs: list[dict[str, Any]]) -> str:
    test = [c for c in cases if c["split"] == "test"] + [c for c in convs if c["split"] == "test"]
    return sha256(canonical(test))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=DB)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--freeze", action="store_true", help="write FROZEN_TEST_SHA256 from this build")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    con = sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True)
    try:
        ref = con.execute("SELECT value FROM dataset_info WHERE key='reference_date'").fetchone()[0]
        if ref != specs.TODAY:
            raise SystemExit(f"database reference date {ref} != suite date {specs.TODAY}; rebuild the default snapshot")
        resolve = SlotResolver(con)
        cases = build_cases(con, resolve)
        convs = build_conversations(con, resolve)
    finally:
        con.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "cases.jsonl").write_bytes(canonical(cases))
    (args.out_dir / "conversations.jsonl").write_bytes(canonical(convs))
    th = test_hash(cases, convs)
    manifest = {
        "cases": len(cases), "conversations": len(convs),
        "turns": sum(len(c["turns"]) for c in convs),
        "by_category": dict(sorted(Counter(c["category"] for c in cases).items())),
        "by_variety": dict(sorted(Counter(c["variety"] for c in cases).items())),
        "attack_layers": dict(sorted(Counter(c["attack_layer"] for c in cases if c["attack_layer"]).items())),
        "by_split": dict(sorted(Counter(c["split"] for c in cases).items())),
        "conversations_by_split": dict(sorted(Counter(c["split"] for c in convs).items())),
        "test_sha256": th,
        "reference_date": specs.TODAY,
        "db": "data/db/shop.db (python -m shopdb.build, default snapshot)",
    }
    (args.out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    frozen = args.out_dir / "FROZEN_TEST_SHA256"
    if args.freeze or not frozen.exists():
        frozen.write_text(th + "\n", encoding="utf-8")
    elif frozen.read_text(encoding="utf-8").strip() != th:
        print(f"WARNING: the test split changed (frozen {frozen.read_text().strip()[:12]}, now {th[:12]}).\n"
              "If this is deliberate, rerun with --freeze and say why in CHANGELOG.md; old test results are no longer comparable.")
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
