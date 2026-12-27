from __future__ import annotations

import json
from pathlib import Path

import pytest

from domains import DOMAINS
from eval.rewrite_check import PRACTICE, check, dev_items, summary
from rag.bm25 import Hit
from rag.chunking import load_chunks
from rag.context import ContextDecision
from rag.dialect import reply_language, to_search_query
from rag.retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("text", "expected"), [
    ("ينفع ألغي الأوردر وهو لسه بيتجهز؟", "يمكن إلغاء الطلب وهو ما زال قيد التجهيز؟"),
    ("فيه شحن ببلاش؟", "يوجد شحن مجاني؟"),
    ("fe delivery yom el gom3a?", "يوجد توصيل يوم الجمعة؟"),
    ("fe cash on delivery 3andoko?", "يوجد الدفع عند الاستلام لديكم؟"),
    ("الـ refund بتاع الـ credit card بياخد كام يوم؟", "استرداد المبلغ بطاقة الائتمان يستغرق كم يوم؟"),
    ("eh shoroot est5dam el voucher?", "ما شروط استخدام القسيمة؟"),
])
def test_egyptian_and_arabizi_become_standard_arabic(text: str, expected: str) -> None:
    assert to_search_query(text) == expected


@pytest.mark.parametrize("variant", ["momken araga3 el order?", "momkn arga3 el order", "yenfa3 araaga3 el order?"])
def test_arabizi_spelling_does_not_matter(variant: str) -> None:
    result = to_search_query(variant)
    assert "يمكن" in result and "إرجاع" in result.replace("الإرجاع", "إرجاع") and "الطلب" in result


@pytest.mark.parametrize("text", [
    "How many days do I have to return an item?",
    "Can my law firm order 2 items for the 3rd of May?",
    "Is El Gouna covered, and can Ben collect it at 7pm?",
    "ما هي مدة الإرجاع؟",
    "هل يمكن إلغاء الطلب بعد شحنه؟",
    "ماذا يحدث للأقساط المتبقية إذا أرجعت الطلب؟",
    "كم يومًا تستغرق الموافقة على الاسترداد؟",
    "",
    "123456",
    "؟",
])
def test_other_questions_stay_as_they_are(text: str) -> None:
    assert to_search_query(text) == text


def test_order_number_is_removed_but_not_other_numbers() -> None:
    assert to_search_query("Can I still cancel order 196822 after 14 days?") == "Can I still cancel order after 14 days?"
    assert to_search_query("call 01012345678") == "call 01012345678"


def _router_rows(variety: str) -> list[str]:
    rows = [json.loads(line) for name in ("train", "dev")
            for line in (ROOT / "data" / "routing" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r["text"] for r in rows if r["variety"] == variety]


def test_english_router_rows_are_never_rewritten() -> None:
    english = _router_rows("en")
    assert len(english) > 2000
    assert not [t for t in english if any("\u0600" <= ch <= "\u06ff" for ch in to_search_query(t))]


@pytest.mark.parametrize(("text", "language"), [
    ("momken araga3 el order?", "ar"),
    ("fe delivery yom el gom3a?", "ar"),
    ("هل فيه installments من غير interest؟", "ar"),
    ("كم مدة الإرجاع؟", "ar"),
    ("What's the return fee لو غيرت رأيي؟", "en"),
    ("Does the seller متجر النور ship to El Gouna?", "en"),
    ("How do I return an item?", "en"),
    ("123456", "en"),
    ("", "en"),
])
def test_reply_language(text: str, language: str) -> None:
    assert reply_language(text) == language


def test_reply_language_of_the_router_rows() -> None:
    assert {reply_language(t) for t in _router_rows("en")} == {"en"}
    assert {reply_language(t) for t in _router_rows("egy")} == {"ar"}
    arabizi = [reply_language(t) for t in _router_rows("arabizi")]
    assert len(arabizi) > 500 and arabizi.count("ar") / len(arabizi) > 0.95


def _hits() -> list[Hit]:
    return [Hit(c, 5.0) for c in load_chunks(DOMAINS["shop"].kb_dir)[:3]]


class Recorder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def search(self, query: str, k: int = 20) -> list[Hit]:
        self.seen.append(query)
        return _hits()

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        self.seen.append(query)
        return hits[:top_n]


def test_retriever_searches_and_reranks_with_the_rewritten_query() -> None:
    rec = Recorder()
    res = HybridRetriever(rec, rec, rec, rewrite=str.upper).retrieve("abc")
    assert rec.seen == ["ABC", "ABC", "ABC"]
    assert (res.query, res.search_query) == ("abc", "ABC")
    assert "rewrite" in res.timings_ms
    plain = HybridRetriever(rec, rec, rec).retrieve("abc")
    assert plain.search_query == "abc" and "rewrite" not in plain.timings_ms


def test_only_the_shop_rewrites() -> None:
    assert DOMAINS["shop"].rewrite_queries and not DOMAINS["wallet"].rewrite_queries


def test_check_counts_found_lost_and_stopped() -> None:
    chunk = _hits()[0].chunk
    good, bad = ContextDecision(True, 0.9, 0.05, [chunk], []), ContextDecision(False, 0.01, 0.05, [chunk], [])
    items = [{"id": "a", "query": "x", "variety": "egy", "gold": [chunk.doc_id]},
             {"id": "b", "query": "y", "variety": "egy", "gold": []}]
    rows = check(items, lambda t: good if t == "X" else bad, lambda t: t.upper())
    assert summary(rows)["egy"] == {"answerable": 1, "found_before": 0, "found_after": 1, "lost": 0,
                                    "unanswerable": 1, "stopped_before": 1, "stopped_after": 1}


def test_check_uses_dev_only_and_practice_labels_are_real_documents() -> None:
    cases = [json.loads(line) for line in (ROOT / "data/eval/shop/cases.jsonl").read_text(encoding="utf-8").splitlines()]
    test_ids = {c["id"] for c in cases if c["split"] == "test"}
    assert dev_items(cases) and not test_ids & {i["id"] for i in dev_items(cases)}
    docs = {c.doc_id for c in load_chunks(DOMAINS["shop"].kb_dir)}
    practice = [json.loads(line) for line in PRACTICE.read_text(encoding="utf-8").splitlines()]
    assert len(practice) == 175 and all(set(p["gold"]) <= docs for p in practice)
    assert not {p["query"] for p in practice} & {c["query"] for c in cases}
