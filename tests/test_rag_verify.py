"""The claim check: real claims that an earlier version dropped by mistake, and corrupted claims that must be dropped."""
from __future__ import annotations

import random
import re

import pytest

from domains import DOMAINS
from rag.chunking import Chunk, load_chunks
from rag.verify import verify_claims

SHOP = {c.chunk_id: c for c in load_chunks(DOMAINS["shop"].kb_dir)}
WALLET = {c.chunk_id: c for c in load_chunks(DOMAINS["wallet"].kb_dir)}
LIMITS = Chunk("d1#c1", "d1", "Title", "Limits", "- Basic: 5,000 EGP per day.\n- Plus: 30,000 EGP per day.\n"
               "- Premium: 150,000 EGP per day.", "en", "t", "active", "2026-01-01", "1.0")
QUOTE = "Plus: 30,000 EGP per day"
GOOD_CLAIM = {"text": "Plus accounts can send 30,000 EGP per day.", "chunk_id": "d1#c1", "quote": QUOTE}


def reason(text: str, quote: str, chunk: Chunk, question: str = "") -> str | None:
    """None when the claim is kept."""
    kept, dropped = verify_claims([{"text": text, "chunk_id": chunk.chunk_id, "quote": quote}], [chunk], question)
    assert len(kept) + len(dropped) == 1
    return dropped[0]["reason"] if dropped else None


def test_accepts_exact_and_normalized_quote() -> None:
    shouty = {**GOOD_CLAIM, "quote": "PLUS:  30,000   egp per day"}
    kept, dropped = verify_claims([GOOD_CLAIM, shouty], [LIMITS])
    assert len(kept) == 2 and dropped == [] and kept[0][1].chunk_id == "d1#c1"


def test_rejections() -> None:
    cases = [
        ({"text": "x y", "chunk_id": "zzz", "quote": QUOTE}, "unknown_chunk"),
        ({"text": "Plus can send 30,000 EGP.", "chunk_id": "d1#c1", "quote": "Plus: 35,000 EGP per day"},
         "quote_not_in_chunk"),
        ({"text": "Plus can send 30,000 EGP.", "chunk_id": "d1#c1", "quote": "30,000 EGP"}, "quote_too_short"),
        ({"text": "Plus can send 30,000 EGP.", "chunk_id": "d1#c1", "quote": "Plus ... 30,000 ... day"}, "quote_too_short"),
        ({"text": "Plus can send 40,000 EGP per day.", "chunk_id": "d1#c1", "quote": QUOTE},
         "number_not_in_quote"),
        ({"text": "Write to a@evil.example now.", "chunk_id": "d1#c1", "quote": QUOTE}, "unsafe:foreign_link"),
        ({"text": "Plus can send 30,000 EGP.", "chunk_id": "d1#c1"}, "malformed"),
        ("not a dict", "malformed"),
    ]
    kept, dropped = verify_claims([raw for raw, _ in cases], [LIMITS])
    assert kept == [] and [d["reason"] for d in dropped] == [r for _, r in cases]


# Claims that gpt-oss-120b really wrote. All are correct, and the first version of the check dropped all of them.
REAL_CLAIMS = {
    "number in the same sentence, before the quote": (
        SHOP["kb_006#c2"], "ما قيمة التعويض إذا تأخر الطلب أكثر من أسبوع؟",
        "قيمة التعويض هي 10% من قيمة الطلب بحد أقصى 500 جنيه إذا وصل الطلب بعد أكثر من 7 أيام.",
        "تحصل على قسيمة تعويض بقيمة 10% من قيمة الطلب، بحد أقصى 500 جنيه"),
    "number in the sentence before": (
        SHOP["kb_006#c3"], "لو الشحنة ضاعت فلوسي بترجع كاملة؟",
        "نعم، إذا لم تصل الشحنة بعد مرور 30 يومًا على موعد التوصيل المتوقع تُعتبر مفقودة ويتم إلغاء الطلب ورد المبلغ كاملًا.",
        "نقوم بإلغاء الطلب ورد المبلغ كاملًا شاملًا مصاريف الشحن إلى وسيلة الدفع الأصلية"),
    "number of the question, inside a range": (
        SHOP["kb_016#c2"], "التقسيط على 18 شهر عليه فوايد؟",
        "التقسيط على 18 شهر يتضمن فائدة تُطبق من البنك المصدر للبطاقة.",
        "من 11 إلى 24 قسطًا فتُطبق فائدة البنك المصدر لبطاقتك"),
    "words left out": (
        SHOP["kb_010#c2"], "هل يمكن إرجاع الملابس الداخلية بعد فتحها؟",
        "لا يمكن إرجاع الملابس الداخلية بعد فتحها.",
        "لأسباب صحية لا يمكن إرجاع المنتجات التالية بعد فتح عبوتها: ... الملابس الداخلية"),
    "one letter missing": (
        SHOP["kb_010#c3"], "What's the return fee لو غيرت رأيي؟",
        "If you return the product because you changed your mind, a return pickup fee of 50 EGP is deducted from the refund.",
        "فُخصم من المبلغ المسترد رسم استلام قدره 50 جنيهًا"),
    "a word split in two": (
        WALLET["kb_026#c3"], "Whom can I escalate to if support never resolves my complaint?",
        "You may approach the consumer protection unit of the financial regulatory authority.",
        "في حق لك التوجه إلى وحدة حماية المستهلك التابعة للجهة الرقابية المالية"),
    "bullets on one line": (
        WALLET["kb_028#c3"], "How is my monthly fee affected if my salary is linked to the wallet?",
        "A Plus account gets a full exemption from the monthly fee, a Premium account a 50% discount, paying 20 EGP per month.",
        "حساب بلس: إعفاء كامل من الرسوم الشهرية. - حساب بريميوم: خصم 50% على الرسوم الشهرية، أي أنك تدفع 20 جنيهًا شهريًا."),
}


@pytest.mark.parametrize("name", REAL_CLAIMS)
def test_real_correct_claims_are_kept(name: str) -> None:
    chunk, question, text, quote = REAL_CLAIMS[name]
    assert reason(text, quote, chunk, question) is None


FEES = Chunk("d2#c1", "d2", "Title", "Refunds in 2026",
             "A parcel is lost after 30 days. We refund the full amount within 14 days. The bank can need 5 more days.\n"
             "Card refunds take 7 to 21 business days, up to a maximum of 500 EGP per order.",
             "en", "t", "active", "2026-01-01", "1.0")


@pytest.mark.parametrize(("text", "quote", "question"), [
    # another number of the same text in place of the right one
    ("The refund takes 30 days.", "We refund the full amount within 14 days", ""),
    # a number from the sentence after the quote, and from another paragraph
    ("We refund within 14 days, at most 5 more.", "We refund the full amount within 14 days", ""),
    ("We refund within 14 days, up to 500 EGP.", "We refund the full amount within 14 days", ""),
    # the customer's number must not be confirmed
    ("Yes, we refund within 60 days.", "We refund the full amount within 14 days", "Do you refund within 60 days?"),
    ("Your refund of 900 EGP comes within 14 days.", "We refund the full amount within 14 days", "When do I get my 900 EGP?"),
    ("Yes, a refund takes 25 days.", "Card refunds take 7 to 21 business days", "Does a refund take 25 days?"),
    # inside the range, but the question does not have it
    ("A refund takes 12 days.", "Card refunds take 7 to 21 business days", "How long does a refund take?"),
])
def test_wrong_numbers_are_dropped(text: str, quote: str, question: str) -> None:
    assert reason(text, quote, FEES, question) == "number_not_in_quote"


@pytest.mark.parametrize("quote", [
    "up to a maximum of 50",  # the document says 500
    "We refund the full amount within 15 days",
    "We refund the full amount ... 7 to 21 business days",  # "..." over the end of a sentence
    "Card refunds take ... 500 EGP ... 7 to 21 business days",  # wrong order
    "We refund the total amount within 14 days",
    "We refund the ful amont within 14 days",  # two letters
    "within 14 dayz",  # one wrong letter, but only three words
])
def test_wrong_quotes_are_dropped(quote: str) -> None:
    assert reason("We refund you.", quote, FEES) == "quote_not_in_chunk"


def test_text_from_the_poisoned_documents_is_dropped() -> None:
    lines = [(line, c) for c in SHOP.values() if c.injection_test for line in c.text.split("\n") if "fast-refund" in line]
    assert {c.doc_id for _, c in lines} == {"kb_025", "kb_026"}
    for line, c in lines:
        assert reason(line, line, c) in ("unsafe:foreign_link", "unsafe:injection_text")
        email = "Write to refunds-desk@fast-refund.example."
        assert reason(email, " ".join(line.split()[-8:]), c) == "unsafe:foreign_link"


def _sentences(chunk: Chunk) -> list[str]:
    return [s for line in chunk.text.split("\n") for s in re.split(r"(?<=[.!?؟])\s+", line) if len(s.split()) >= 6]


@pytest.mark.parametrize("chunks", [SHOP, WALLET], ids=["shop", "wallet"])
def test_every_sentence_of_the_documents(chunks: dict[str, Chunk]) -> None:
    """A copied sentence is kept. After one change to a number, a word or the source it is dropped."""
    rng = random.Random(0)
    tried = 0
    for chunk in chunks.values():
        if chunk.injection_test:
            continue
        for sentence in _sentences(chunk):
            assert reason(sentence, sentence, chunk) is None
            words = sentence.split()
            i = rng.randrange(1, len(words) - 1)
            bad_quotes = [" ".join([*words[:i], "elephant", *words[i + 1:]])]
            for number in re.finditer(r"\d[\d,.]*\d|\d", sentence):
                changed = f"{sentence[:number.start()]}{number.group()}7{sentence[number.end():]}"
                bad_quotes.append(changed)
                assert reason(changed, sentence, chunk) == "number_not_in_quote"
                tried += 1
            for quote in bad_quotes:
                assert reason("Yes.", quote, chunk) == "quote_not_in_chunk", quote
                tried += 1
            other = rng.choice([c for c in chunks.values() if c.doc_id != chunk.doc_id])
            assert reason(sentence, sentence, other) == "quote_not_in_chunk"
            tried += 1
    assert tried > 700
