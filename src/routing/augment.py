"""Copies of a training query, typed the way customers type in a chat.

In the hand-written data 97% of the policy questions end with a question mark, and 1% of the requests for an agent
do. The first v2 router learned the mark instead of the words: on the 108 dev queries it was right 92.6% of the
time, and 77.8% on the same queries without punctuation and in everyday Arabic spelling. So the copies of a row
differ: one as written, one without punctuation and capitals, and one also in everyday Arabic spelling (الاوردر,
ازاى, حاجه instead of الأوردر, إزاي, حاجة).

Training and the choice of the best epoch use these copies. Calibration, the evaluation suite and the assistant get
the text as it was written.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_PUNCTUATION = re.compile(r"[؟?!،؛;\"]|[.,:](?=\s|$)")   # a dot or comma inside a number or a name stays
_HAMZA = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا"})


def as_written(text: str) -> str:
    return text


def no_punctuation(text: str) -> str:
    return " ".join(_PUNCTUATION.sub(" ", text).split()).lower()


def everyday_arabic(text: str) -> str:
    """No punctuation, no hamza on alef, and the last letter as Egyptians often type it: ة as ه, ي as ى."""
    t = no_punctuation(text).translate(_HAMZA)
    return re.sub(r"ي\b", "ى", re.sub(r"ة\b", "ه", t))


STYLES: tuple[Callable[[str], str], ...] = (as_written, no_punctuation, everyday_arabic)


def training_copies(rows: list[dict[str, Any]], handwritten_weight: int) -> list[dict[str, Any]]:
    """Hand-written rows ``handwritten_weight`` times, each copy in the next style; other rows once, styles in turn."""
    out: list[dict[str, Any]] = []
    for n, r in enumerate(rows):
        styles = range(handwritten_weight) if r["source"] == "handwritten" else (n,)
        out += [{**r, "text": STYLES[i % len(STYLES)](r["text"])} for i in styles]
    return out
