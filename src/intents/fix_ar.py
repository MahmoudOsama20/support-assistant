#!/usr/bin/env python3
"""Correct the systematic errors of the LLM translation in data/intents/bitext_ar.jsonl.

``intents.translate`` checks script, numbers and length, so a fluent sentence with a wrong word passes. A scan of
the full output found a few words that are wrong every time, for example "article" (a product) became مقال, a
newspaper article, and "rebate" (Bitext's word for a refund) became خصم, a discount. Each rule below names the
error, the rows it may touch and the replacement. Rows no rule matches are left exactly as the LLM wrote them.

    python -m intents.fix_ar              # correct the file in place, write bitext_ar_fixes.csv (before / after)
    python -m intents.fix_ar --dry-run    # only print the counts

Running it twice changes nothing the second time. Check a sample by hand afterwards:
``python -m intents.translate --review 100``.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from intents.bitext import OUT_DIR
from intents.translate import DST, load_jsonl

FIXES = OUT_DIR / "bitext_ar_fixes.csv"
_AR = "\u0621-\u0652"

Row = dict[str, Any]


def _word(word: str) -> str:
    """Regex for a whole Arabic word."""
    return rf"(?<![{_AR}]){word}(?![{_AR}])"


@dataclass(frozen=True)
class Rule:
    reason: str
    subs: tuple[tuple[str, str], ...]     # (regex, replacement), applied in order
    source: str | None = None             # the English text must match
    variant: str | None = None            # msa or egy
    intents: tuple[str, ...] = ()         # empty = every intent

    def apply(self, row: Row, text: str) -> str:
        if self.variant and row["variant"] != self.variant:
            return text
        if self.intents and row["intent"] not in self.intents:
            return text
        if self.source and not re.search(self.source, row["source_text"], re.IGNORECASE):
            return text
        for pattern, new in self.subs:
            text = re.sub(pattern, new, text)
        return text


RULES = (
    # ---- wrong meaning
    Rule("article is a product, not a newspaper article", source=r"arti+cle", subs=(
        ("مقالاتكم", "منتجاتكم"), ("مقالات", "منتجات"), ("المقالة دي", "المنتج ده"), ("مقالة", "منتج"),
        ("المواد", "المنتجات"), (_word("مادة"), "منتج"))),
    Rule("article is a product, not a newspaper article", source=r"arti+cle", variant="egy",
         subs=((_word("مقالي"), "المنتج بتاعي"),)),
    Rule("article is a product, not a newspaper article", source=r"arti+cle", subs=(("مقال", "منتج"),)),
    Rule("rebate is a refund here, not a discount", intents=("get_refund", "track_refund"), subs=(
        ("خصمًا على أموالي", "استرداد أموالي"), ("خصومات", "استرداد"), ("للخصم", "للاسترداد"), ("الخصم", "الاسترداد"),
        ("خصمًا", "استردادًا"), ("خصم", "استرداد"))),
    Rule("reimbursement is a refund, not a payment", intents=("track_refund",), subs=(
        ("لسدادتي", "لاستردادي"), ("للسداد", "للاسترداد"), ("السداد", "الاسترداد"), (_word("سداد"), "استرداد"))),
    Rule("withdrawal from a contract, not of cash", source=r"withdraw", subs=(("السحب", "الانسحاب"),)),
    Rule("agent or operator is an employee, not a customer or a machine operator", intents=("contact_human_agent",),
         subs=(("عميل بشري دماغه حمراء", "موظف بشري"), ("عميل هوجن", "موظف بشري"), ("عميل خدمة", "موظف خدمة عملاء"),
               ("عميل مباشر", "موظف حقيقي"), (_word("عميل(?: لعين)?"), "موظف"),
               ("مشغ\u0651?ل(?: لعين)?", "موظف"))),
    Rule("an ordered item is a product", intents=("delivery_period", "place_order"), subs=(
        ("عناصركم", "منتجاتكم"), ("عناصر", "منتجات"), ("عنصر", "منتج"), (_word("غرضي"), "منتجي"),
        (_word("الغرض"), "المنتج"))),
    Rule("cannot afford", source=r"afford", variant="egy", subs=(
        ("أشتري الشراء", "أدفع تمن عملية الشراء"), ("أشتري الطلب", "أدفع تمن الطلب"),
        ("أتحمل الشراء", "أتحمل تكلفة عملية الشراء"), ("أتحمل الطلب", "أتحمل تكلفة الطلب"))),
    Rule("a purchase that arrives", intents=("delivery_period",), variant="msa",
         subs=((_word("شرائي"), "مشترياتي"),)),
    Rule("swear word translated as another meaning", subs=(
        ("شكوى غاضبة", "شكوى"), ("العملاء (?:الغاضب|الدامي|الغلطان)", "العملاء"), ("بريميوم غاضب", "بريميوم"),
        ("بشري ملعون", "بشري"), ("مساعد غير لائق", "مساعد"), ("بلس الوغد", "بلس اللعين"),
        (rf"(شكوى(?: عميل)?) لعين(?![{_AR}])", r"\1 لعينة"),
        (rf"(سياسة التعويض|الحالة الحالية) اللعين(?![{_AR}])", r"\1 اللعينة"), ("اللعينه", "اللعينة"))),
    Rule("wrong place name", intents=("delivery_options",), subs=(
        ("للمنطقة لأسوان", "للأقصر"), ("للمنطقة لخارجة", "للخارجة"), ("بورج العرب", "برج العرب"),
        ("الطلخا|طوخا", "طلخا"), (_word("إسن"), "إسنا"), ("منفالوت", "منفلوط"), ("الجرجا", "جرجا"))),
    # ---- not Egyptian, or not Arabic
    Rule("Egyptian says فين, not أين", variant="egy", subs=((_word("أين"), "فين"),)),
    Rule("Egyptian says إمتى, not أقرب إمتى", variant="egy", subs=(("أقرب إمتى", "إمتى"),)),
    Rule("English word left in the sentence", subs=(("أ locate", "أحدد مكان"), ("في locating", "في تحديد مكان"))),
    Rule("typing error", subs=(("للسترداد", "للاسترداد"),)),
)

# Single sentences that no rule covers: id -> (what the LLM wrote, correction).
SINGLE_FIXES = {
    "bx00943-egy": ("مش قادر أشتري الشراء 158744، إلغاؤه", "مش قادر أدفع تمن عملية الشراء 158744، الغيها"),
    "bx03874-egy": ("أين أستطيع رؤية رسوم الإنهاء المبكر؟", "فين أقدر أشوف رسوم الإنهاء المبكر؟"),
    "bx09630-egy": ("مش فاهم يا مساعدة، عايز أتكلم مع عميل مباشر", "مش فاهمك، عايز أتكلم مع موظف حقيقي"),
    "bx12912-egy": ("لازم أشوف إمتى الشراء هيوصل، ساعدني", "لازم أشوف إمتى المشتريات هتوصل، ساعدني"),
    "bx12987-egy": ("إزاي أتحقق إمتى هيوصل الشراء بتاعي", "إزاي أتحقق إمتى هتوصل المشتريات بتاعتي"),
    "bx13105-egy": ("محتاج أتحقق إمتى الطلب هيجيله", "محتاج أتحقق إمتى الطلب هيوصل"),
    "bx13311-egy": ("ممكن توريني إمتى أقدر أستنى الشراء؟", "ممكن توريني إمتى أقدر أستنى المشتريات؟"),
    "bx13410-egy": ("مش عارف أعمل إيه عشان أشوف الشراء هيوصل إمتى", "مش عارف أعمل إيه عشان أشوف المشتريات هتوصل إمتى"),
    "bx13492-egy": ("محتاج أشوف أقرب إمتى أقدر أتوقع الشراء بتاعي", "محتاج أشوف إمتى أقدر أتوقع المشتريات بتاعتي"),
    "bx13680-egy": ("عايز مساعدة أتحقق إمتى الشراء هيوصل", "عايز مساعدة أتحقق إمتى المشتريات هتوصل"),
    "bx15592-msa": ("هل يمكنك مساعدة السيد في تنزيل الفاتورة من محمد؟", "هل يمكنك مساعدتي في تنزيل الفاتورة من محمد؟"),
    "bx18245-msa": ("لديّ تقرير عن عطل في الدفع عبر الإنترنت", "عليّ الإبلاغ عن عطل في الدفع عبر الإنترنت"),
}


def fix_text(row: Row) -> tuple[str, list[str]]:
    """The corrected text of one translated row and the reasons (empty when nothing was wrong)."""
    text = row["text"]
    before, after = SINGLE_FIXES.get(row["id"], ("", ""))
    if before and text == before:
        return after, ["single sentence"]
    reasons: list[str] = []
    for rule in RULES:
        new = rule.apply(row, text)
        if new != text:
            text = new
            if rule.reason not in reasons:
                reasons.append(rule.reason)
    return text, reasons


def fix_rows(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    """(all rows with the corrections applied, log of the changed rows)."""
    out: list[Row] = []
    log: list[Row] = []
    for r in rows:
        text, reasons = fix_text(r)
        out.append({**r, "text": text} if reasons else r)
        if reasons:
            log.append({"id": r["id"], "intent": r["intent"], "source_text": r["source_text"], "before": r["text"],
                        "after": text, "reason": "; ".join(reasons)})
    return out, log


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", type=Path, default=DST)
    p.add_argument("--log", type=Path, default=FIXES)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = load_jsonl(args.file)
    if not rows:
        raise SystemExit(f"{args.file} missing: run python -m intents.translate first")
    fixed, log = fix_rows(rows)
    for reason, n in Counter(reason for r in log for reason in r["reason"].split("; ")).most_common():
        print(f"{n:>5}  {reason}")
    print(f"{len(log)} of {len(rows)} sentences corrected ({len(log) / len(rows):.1%})")
    if args.dry_run or not log:
        return
    tmp = args.file.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in fixed), encoding="utf-8")
    tmp.replace(args.file)
    with args.log.open("w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows Arabic correctly
        w = csv.DictWriter(f, ["id", "intent", "source_text", "before", "after", "reason"])
        w.writeheader()
        w.writerows(log)
    print(f"wrote {args.file} and {args.log}")


if __name__ == "__main__":
    main()
