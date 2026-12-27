"""Relative years in a question. "Last year" gets its number, so the search finds the rules of that year, the filter for old
rules lets them through (see rag.context) and the LLM knows which year is meant."""
from __future__ import annotations

import re
from datetime import date

_LAST_YEAR = re.compile(
    r"\blast year\b"
    r"|(?:السن[ةه]|العام) (?:الل[يى] )?(?:فاتت?|الماضي[ةه]?|الماضى|السابق[ةه]?)\b"
    r"|\b(?:el ?)?sana (?:el|elly|elli|ely|eli|lly|lli) fat[ei]?t\b", re.IGNORECASE)


def name_last_year(text: str, today: date | None) -> str:
    """"What was the fee last year?" -> "What was the fee last year (2025)?" Without today's date nothing changes."""
    return _LAST_YEAR.sub(lambda m: f"{m.group()} ({today.year - 1})", text) if today else text
