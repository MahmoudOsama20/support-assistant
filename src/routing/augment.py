"""Copies of a training query, typed the way customers type in a chat.

In the hand-written data 97% of the policy questions end with a question mark, and 1% of the requests for an agent
do. The first v2 router learned the mark instead of the words: on the 108 dev queries it was right 92.6% of the
time, and 77.8% on the same queries without punctuation and in everyday Arabic spelling. So the copies of a row
differ: one as written, one without punctuation and capitals, and one also in everyday Arabic spelling (الاوردر,
ازاى, حاجه instead of الأوردر, إزاي, حاجة). Arabizi has no fixed spelling at all, so its third copy is spelled as
another person would type it (3ayez el order as 3ayz al order).

Training and the choice of the best epoch use these copies. Calibration, the evaluation suite and the assistant get
the text as it was written.
"""
from __future__ import annotations

import random
import re
from collections.abc import Callable
from typing import Any

_PUNCTUATION = re.compile(r"[؟?!،؛;\"]|[.,:](?=\s|$)")   # a dot or comma inside a number or a name stays
_HAMZA = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا"})
_NUMBER = re.compile(r"(?<![a-z0-9])\d+(?![a-z0-9])")      # an order number, not a digit that stands for a letter
# One spelling habit per line. A sentence gets about a third of them.
_ARABIZI_HABITS = tuple((re.compile(p), new) for p, new in (
    (r"5", "kh"), (r"7", "h"), (r"3(?=[a-z])", "a"), (r"2", ""), (r"8", "gh"),
    (r"\bel ", "al "), (r"\bel ", "il "), (r"\bel ", "el"),
    (r"\bmesh\b", "msh"), (r"\bmesh\b", "mish"), (r"\bw\b", "we"), (r"\bfe\b", "fi"), (r"\beh\b", "eih"),
    (r"\bleh\b", "leih"), (r"ee", "i"), (r"oo", "ou"), (r"oo", "o"), (r"([b-df-hj-np-tv-z])\1", r"\1"),
    (r"(?<=[a-z])e(?=[a-z]{2,}\b)", ""), (r"(?<=[a-z]{2})y\b", "i"),
))
HABIT_SHARE = 0.35


def as_written(text: str) -> str:
    return text


def no_punctuation(text: str) -> str:
    return " ".join(_PUNCTUATION.sub(" ", text).split()).lower()


def everyday_arabic(text: str) -> str:
    """No punctuation, no hamza on alef, and the last letter as Egyptians often type it: ة as ه, ي as ى."""
    t = no_punctuation(text).translate(_HAMZA)
    return re.sub(r"ي\b", "ى", re.sub(r"ة\b", "ه", t))


def other_arabizi(text: str) -> str:
    """No punctuation, and spelled as another person would type it. The same text always gives the same result."""
    rng, numbers = random.Random(text), _NUMBER.findall(no_punctuation(text))
    t = _NUMBER.sub("#", no_punctuation(text))
    for pattern, new in _ARABIZI_HABITS:
        if rng.random() < HABIT_SHARE:
            t = pattern.sub(new, t)
    for n in numbers:
        t = t.replace("#", n, 1)
    return t


Style = Callable[[str], str]
STYLES: tuple[Style, ...] = (as_written, no_punctuation, everyday_arabic)
ARABIZI_STYLES: tuple[Style, ...] = (as_written, no_punctuation, other_arabizi)


def training_copies(rows: list[dict[str, Any]], handwritten_weight: int) -> list[dict[str, Any]]:
    """Hand-written rows ``handwritten_weight`` times, each copy in the next style; other rows once, styles in turn."""
    out: list[dict[str, Any]] = []
    for n, r in enumerate(rows):
        styles = ARABIZI_STYLES if r["variety"] == "arabizi" else STYLES
        numbers = range(handwritten_weight) if r["source"] == "handwritten" else (n,)
        out += [{**r, "text": styles[i % len(styles)](r["text"])} for i in numbers]
    return out
