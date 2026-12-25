"""Bitext preparation and the Arabic translation step (fake LLM, no network)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from intents.actions import ACTIONS, INTENT_ACTION, SQL_IF_ORDER
from intents.bitext import assign_split, group_key, prepare
from intents.fix_ar import fix_rows, fix_text
from intents.translate import check, parse_items, run, sample


def rows() -> list[dict[str, str]]:
    return [
        {"instruction": "where is my order {{Order Number}}", "intent": "track_order", "category": "ORDER", "flags": "B"},
        {"instruction": "Where is my order {{Order Number}}", "intent": "track_order", "category": "ORDER", "flags": "B"},
        {"instruction": "how do i get a refund", "intent": "get_refund", "category": "REFUND", "flags": "B"},
        {"instruction": "how do i get a refund", "intent": "get_refund", "category": "REFUND", "flags": "B"},
        {"instruction": "i want to talk to a person", "intent": "contact_human_agent", "category": "CONTACT", "flags": "B"},
    ]


def test_every_bitext_intent_has_an_action() -> None:
    assert len(INTENT_ACTION) == 27
    assert set(INTENT_ACTION.values()) <= set(ACTIONS)
    assert set(INTENT_ACTION) >= SQL_IF_ORDER


def test_prepare_fills_placeholders_dedupes_and_groups_templates() -> None:
    out = prepare(rows())
    assert len(out) == 4  # the exact duplicate refund row is dropped
    track = [r for r in out if r["intent"] == "track_order"]
    assert all("{{" not in r["text"] and r["has_order_number"] for r in track)
    assert len({r["group"] for r in track}) == 1 and len({r["split"] for r in track}) == 1  # same template, same split
    assert {r["action"] for r in out} == {"sql", "rag", "handoff"}


def test_split_is_deterministic() -> None:
    k = group_key("Where is my order {{Order Number}}")
    assert k == "where is my order {}" and assign_split(k) == assign_split(k)


def test_translation_check() -> None:
    assert check("where is order 123456", "أين الطلب 123456") is None
    assert check("where is order 123456", "أين الطلب ١٢٣٤٥٦") is None  # Arabic-Indic digits are fine
    assert check("where is order 123456", "أين الطلب 654321") == "numbers_changed"
    assert check("where is order 123456", "where is order 123456") == "not_arabic"
    assert check("hello", "") == "empty"


def test_parse_items() -> None:
    assert parse_items('noise {"items": [{"id": "a", "text": "مرحبا"}]} end') == {"a": "مرحبا"}


def test_sample_picks_one_per_template_group() -> None:
    data = [{"id": f"x{i}", "intent": "track_order", "split": "train", "group": f"g{i % 3}"} for i in range(9)]
    picked = sample(data, {"train": 5})
    assert len(picked) == 3 and len({r["group"] for r in picked}) == 3


def test_run_writes_good_rows_rejects_bad_ones_and_resumes(tmp_path: Path) -> None:
    todo = [{"id": "a", "text": "order 100001 is late", "intent": "track_order", "category": "ORDER", "action": "sql",
             "split": "train", "group": "g1", "has_order_number": True},
            {"id": "b", "text": "refund please", "intent": "get_refund", "category": "REFUND", "action": "rag",
             "split": "dev", "group": "g2", "has_order_number": False}]
    calls = []

    async def fake(system: str, user: str) -> str:
        calls.append(user)
        items = json.loads(user)["items"]
        return json.dumps({"items": [{"id": i["id"], "text": "الطلب 100001 متأخر" if i["id"] == "a" else "refund"}
                                     for i in items]})

    dst, rej = tmp_path / "ar.jsonl", tmp_path / "rej.jsonl"
    stats = asyncio.run(run(todo, ["msa"], fake, batch_size=10, dst=dst, rejects=rej))
    assert stats == {"translated": 1, "rejected": 1, "skipped_done": 0}
    assert json.loads(dst.read_text(encoding="utf-8").splitlines()[0])["id"] == "a-msa"
    assert json.loads(rej.read_text(encoding="utf-8").splitlines()[0])["reason"] == "not_arabic"
    n = len(calls)
    stats2 = asyncio.run(run(todo, ["msa"], fake, batch_size=10, dst=dst, rejects=rej))
    assert stats2["skipped_done"] == 1 and len(calls) > n  # only the rejected one is tried again


def ar_row(source: str, text: str, intent: str, variant: str = "egy") -> dict[str, str]:
    return {"id": f"t-{variant}", "variant": variant, "intent": intent, "source_text": source, "text": text}


def test_fix_ar_corrects_the_known_translation_errors() -> None:
    cases = [
        (ar_row("buy some articles", "شراء بعض المقالات", "place_order", "msa"), "شراء بعض المنتجات"),
        (ar_row("where is my article", "أين مقالي؟", "delivery_period"), "فين المنتج بتاعي؟"),
        (ar_row("track the rebate", "مساعدة في تتبع الخصم", "track_refund"), "مساعدة في تتبع الاسترداد"),
        (ar_row("see the withdrawal fee", "أشوف رسوم السحب", "check_cancellation_fee"), "أشوف رسوم الانسحاب"),
        (ar_row("speak to a live agent", "أكلم عميل مباشر", "contact_human_agent"), "أكلم موظف حقيقي"),
        (ar_row("locate order 125752", "أ locate الطلب 125752", "track_order"), "أحدد مكان الطلب 125752"),
    ]
    for row, expected in cases:
        text, reasons = fix_text(row)
        assert text == expected and reasons
        assert fix_text({**row, "text": text}) == (expected, [])  # a second run changes nothing


def test_fix_ar_leaves_correct_rows_alone() -> None:
    correct = [
        ar_row("where is the order", "أين الطلب؟", "track_order", "msa"),  # أين is right in Standard Arabic
        ar_row("how much would you charge me", "هتخصم عليا قد إيه", "check_cancellation_fee"),
        ar_row("call customer service", "أكلم خدمة العملاء", "contact_human_agent"),
        ar_row("remove an item", "إزالة عنصر من الطلب", "change_order", "msa"),
    ]
    out, log = fix_rows(correct)
    assert out == correct and log == []
