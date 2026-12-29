"""Check every claim of the LLM against the passage it quotes. Plain code, no model.

A claim is kept only if its quote is in the passage and its numbers are in the quote. An LLM does not copy perfectly, and
the first version of this check dropped correct answers because of that. So these differences are allowed, and no others:

* Punctuation, and a bullet list that was copied as one line.
* "..." in place of some words of the same sentence.
* One wrong letter in a quote of five words or more. Never a digit.
* A number from the sentence of the quote, from the sentence before it or from the title of the document ("Returns Policy
  (2025)"). A claim may add such a number, but it may not put it in place of another one: it must also have every number
  of the quote.
* A number of the question inside a range of the quote: 18 months for "from 11 to 24 installments". Other numbers of the
  question do not count, because a customer can write any number there and the answer must not confirm it.
* A number of the order facts, which come from the database: "it came 25 days late, so you get 10%, up to 500 EGP". The claim must
  also have a number of the quote, and the number of the order may not stand where the rule has another one: "within 48 days"
  for "within 14 days". Numbers of the rule that are left out are shown by rag.answer.with_limits.
* The percentage of the rule, applied to what was paid for the order: 268 EGP for "10% of the order value" and 2680 EGP. Code does
  the calculation again. An amount above another amount of the rule ("up to a maximum of 500 EGP") is not allowed.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

from rag.chunking import Chunk
from rag.guard import unsafe_reason
from rag.normalize import normalize_text, tokenize

MIN_QUOTE_WORDS = 3
MIN_WORDS_FOR_TYPO = 5
IGNORED_NUMBERS = {"1", "2"}  # Arabic writes these as words (يوم واحد, يومان)
_NUM = re.compile(r"\d+(?:\.\d+)?")
_RANGE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?) (?:to|الي) (\d+(?:\.\d+)?)")  # after normalisation
_AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:egp|جنيه)", re.IGNORECASE)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*[%٪]")
_LEFT_OUT = re.compile(r"\.{3,}|…")
_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")


@dataclass(frozen=True)
class Claim:
    text: str
    chunk_id: str
    quote: str


def _words(text: str) -> str:
    """Only the words and numbers, normalised, with one space between them."""
    return " ".join(tokenize(text, light_stem=False))


def claim_numbers(text: str) -> set[str]:
    return set(_NUM.findall(normalize_text(text))) - IGNORED_NUMBERS


def _same_letters(a: str, b: str) -> int:
    """How many letters at the start of both texts are the same."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def _find(quote: str, passage: str, start: int) -> tuple[int, int] | None:
    """Where the quoted words are in the passage: exactly, or with one letter that is wrong, missing or extra."""
    typos = [(1, 1), (1, 0), (0, 1)] if len(quote.split()) >= MIN_WORDS_FOR_TYPO else []
    for in_passage, in_quote in [(0, 0), *typos]:  # letters to skip at the first difference
        for at in range(start, len(passage)):
            same = _same_letters(quote, passage[at:at + len(quote)])
            rest, rest_at = quote[same + in_quote:], at + same + in_passage
            if passage.startswith(rest, rest_at):
                end = rest_at + len(rest)
                # whole words, so that "a maximum of 50" is not found in "a maximum of 500"
                found = passage[passage.rfind(" ", 0, at) + 1:end] + passage[end:].split(" ", 1)[0]
                if _NUM.findall(found) == _NUM.findall(quote):
                    return at, end
    return None


def _evidence(parts: list[str], chunk: Chunk) -> str | None:
    """The title of the document, the sentences that a quote comes from and the one before them. None if the quote is not
    in the chunk. ``parts`` are the words of the quote, split where it has "..."."""
    lines = [chunk.heading, *chunk.text.split("\n")]  # a line is a paragraph or a bullet
    sentences = [(n, s) for n, line in enumerate(lines) for s in _SENTENCE_END.split(line) if _words(s)]
    passage, ends = "", list[int]()
    for _, sentence in sentences:
        passage = f"{passage} {_words(sentence)}".strip()
        ends.append(len(passage))

    places: list[tuple[int, int]] = []
    for part in parts:
        place = _find(part, passage, places[-1][1] if places else 0)
        if place is None:
            return None
        places.append(place)
    first, last = bisect_right(ends, places[0][0]), bisect_right(ends, places[-1][1] - 1)
    if len(parts) > 1 and first != last:
        return None  # the words between two sentences can change the meaning
    if first and sentences[first - 1][0] == sentences[first][0]:
        first -= 1
    return " ".join([chunk.title, *(s for _, s in sentences[first:last + 1])])


def shares(numbers: set[str], rule: str, facts: str) -> set[str]:
    """The numbers that are a percentage of the rule, applied to an amount of the order facts, to the cent or to the pound."""
    limits = [float(x) for x in _AMOUNT.findall(normalize_text(rule))]
    values = [float(percent) * float(paid) / 100 for percent in _PERCENT.findall(normalize_text(rule))
              for paid in _AMOUNT.findall(normalize_text(facts))]
    allowed = [v for v in values if all(v <= limit for limit in limits)]
    return {n for n in numbers if any(abs(float(n) - v) < 0.006 or ("." not in n and abs(float(n) - v) <= 0.5) for v in allowed)}


def _around(text: str, numbers: set[str]) -> set[tuple[str, str]]:
    """The word before and the word after each of these numbers."""
    words = ["", *_words(text).split(), ""]
    return {(words[i - 1], words[i + 1]) for i, w in enumerate(words) if w in numbers}


def _numbers_ok(claim: str, quote: str, evidence: str, question: str, facts: str) -> bool:
    claimed, quoted, order = claim_numbers(claim), claim_numbers(quote), claim_numbers(facts)
    order |= shares(claimed, evidence, facts)
    asked = claim_numbers(question) | order
    ranges = [(float(low), float(high)) for low, high in _RANGE.findall(_words(quote))]
    extra = {n for n in claimed - quoted if not (n in asked and any(low < float(n) < high for low, high in ranges))}
    if not extra or (quoted <= claimed and extra <= claim_numbers(evidence) | order):
        return True
    return extra <= order and bool(quoted & claimed) and not _around(claim, extra) & _around(quote, quoted - claimed)


def _check(raw: object, by_id: dict[str, Chunk], question: str, facts: str) -> tuple[tuple[Claim, Chunk] | None, str | None]:
    keys = ("text", "chunk_id", "quote")
    if not isinstance(raw, dict) or not all(isinstance(raw.get(k), str) and raw[k].strip() for k in keys):
        return None, "malformed"
    chunk = by_id.get(raw["chunk_id"].strip())
    if chunk is None:
        return None, "unknown_chunk"
    parts = [words for part in _LEFT_OUT.split(raw["quote"]) if (words := _words(part))]
    if max((len(part.split()) for part in parts), default=0) < MIN_QUOTE_WORDS:
        return None, "quote_too_short"
    evidence = _evidence(parts, chunk)
    if evidence is None:
        return None, "quote_not_in_chunk"
    for text in (raw["text"], raw["quote"]):
        reason = unsafe_reason(text)
        if reason:
            return None, f"unsafe:{reason}"
    if not _numbers_ok(raw["text"], raw["quote"], evidence, question, facts):
        return None, "number_not_in_quote"
    return (Claim(raw["text"].strip(), chunk.chunk_id, raw["quote"].strip()), chunk), None


def verify_claims(raw_claims: list[Any], chunks: list[Chunk],
                  question: str = "", facts: str = "") -> tuple[list[tuple[Claim, Chunk]], list[dict[str, Any]]]:
    """(claims to show with their passages, dropped claims with the reason)."""
    by_id = {c.chunk_id: c for c in chunks}
    kept: list[tuple[Claim, Chunk]] = []
    dropped: list[dict[str, Any]] = []
    for raw in raw_claims:
        ok, reason = _check(raw, by_id, question, facts)
        if ok:
            kept.append(ok)
        else:
            dropped.append({"reason": reason, "claim": raw})
    return kept, dropped
