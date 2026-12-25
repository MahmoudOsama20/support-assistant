"""Text normalisation used only to compare queries (duplicates, leakage); the model sees the raw text."""
from __future__ import annotations

import re
import unicodedata

_DIACRITICS = re.compile("[\u064b-\u065f\u0670\u0640]")
_NUMBER = re.compile(r"\d+")
_NON_WORD = re.compile(r"[^\w]+")
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})


def plain(text: str) -> str:
    """Case, punctuation and Arabic spelling variants removed. Digits stay: in Arabizi they are letters."""
    t = unicodedata.normalize("NFKC", text).lower()
    return " ".join(_NON_WORD.sub(" ", _DIACRITICS.sub("", t).translate(_FOLD)).split())


def compare_key(text: str) -> str:
    """``plain`` with every number removed too, so templates collapse to one key."""
    return " ".join(_NUMBER.sub(" 0 ", plain(text)).split())


def char_ngrams(text: str, n: int = 3) -> frozenset[str]:
    padded = f" {compare_key(text)} "
    return frozenset(padded[i:i + n] for i in range(max(1, len(padded) - n + 1)))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0
