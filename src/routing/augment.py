"""Copies of a training query, typed the way customers type in a chat.

In the hand-written data 97% of the policy questions end with a question mark, and 1% of the requests for an agent
do. The first v2 router learned the mark instead of the words: on the 108 dev queries it was right 92.6% of the
time, and 77.8% on the same queries without punctuation and in everyday Arabic spelling. So the copies of a row
differ: one as written, one without punctuation and capitals, and one also in everyday Arabic spelling (الاوردر,
ازاى, حاجه instead of الأوردر, إزاي, حاجة). Arabizi has no fixed spelling at all, so its third copy is spelled as
another person would type it (3ayez el order as 3ayz al order).

Training and the choice of the best epoch use these copies. Calibration, the evaluation suite and the assistant get
the text as it was written.

Long messages (``long_copies``): 94 of the 126 training rows over 60 characters are attacks, so the router took every
long message for an attack. A customer on WhatsApp starts with a greeting and a story. So a hand-written query is also
put into such a message: neutral phrases of data/routing/chatter.txt before and after it. The label stays the same.
Often one sentence says what it is about and another one asks ("It's order 123456. ... Is it on its way?"). Such pairs are in
data/routing/two_parts.txt, and a story can stand between the two.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from routing.data import DATA_DIR, fill_numbers, parse_handwritten, share
from routing.textnorm import compare_key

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


# ---------------------------------------------------------------- long messages

CHATTER = DATA_DIR / "chatter.txt"
TWO_PARTS = DATA_DIR / "two_parts.txt"
BREAK = "||"                                      # between the two sentences of a line in two_parts.txt
TWO_PARTS_WEIGHT = 3                              # there are few of them, so each one is used three times
MORE_COPIES = {"arabizi": 2}                      # everybody spells it in their own way, so it needs more examples
DEV_SHARE = 0.25
Phrases = dict[tuple[str, str], list[str]]        # (greeting | story | closing, variety) -> phrases
_SPEAKS = {"mixed": ("egy", "egy", "egy", "arabizi", "en")}  # the story of a mixed message is in one of these
_STORIES_BEFORE = (0, 1, 1, 2, 2, 2, 3, 3, 4, 5)  # how many phrases stand before the question, one picked at random
_STORIES_BETWEEN = (0, 0, 0, 0, 0, 1, 1, 1, 2, 2)
_STORIES_AFTER = (0, 0, 0, 0, 0, 1, 1, 1, 2, 2)


def _in_split(line: str, split: str) -> bool:
    """A line is in train or in dev, never in both."""
    return ("dev" if share(compare_key(line)) < DEV_SHARE else "train") == split


def load_chatter(split: str, path: Path = CHATTER) -> Phrases:
    """The neutral phrases of one split."""
    out: Phrases = defaultdict(list)
    kind = variety = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("##"):
            kind, variety = line[2:].split()
        elif line and _in_split(line, split):
            out[kind, variety].append(line)
    return out


def load_two_parts(split: str, path: Path = TWO_PARTS) -> list[dict[str, Any]]:
    """The questions in two sentences of one split, as rows. The break between the sentences is still in the text."""
    return [{"id": f"two-{n:03d}", "text": r["template"], "label": r["label"], "variety": r["variety"], "source": "two_parts"}
            for n, r in enumerate(parse_handwritten(path.read_text(encoding="utf-8"))) if _in_split(r["template"], split)]


def inside_a_long_message(text: str, variety: str, phrases: Phrases, seed: str = "") -> str:
    """``text`` with a greeting, a story and thanks around it. The same text and seed always give the same result."""
    rng = random.Random(f"{seed}|{text}")
    speaks = rng.choice(_SPEAKS.get(variety, (variety,)))

    def pick(kind: str, n: int) -> list[str]:
        pool = phrases[kind, speaks]
        return rng.sample(pool, min(n, len(pool)))

    sentences = [s.strip() for s in fill_numbers(text, rng).split(BREAK)]
    before = rng.choice(_STORIES_BEFORE)
    between = rng.choice(_STORIES_BETWEEN) if len(sentences) > 1 else 0
    after = max(rng.choice(_STORIES_AFTER), 1 if before + between == 0 else 0)
    story = pick("story", before + between + after)
    parts = [*(pick("greeting", 1) if rng.random() < 0.75 else []), *story[:before], sentences[0], *story[before:before + between],
             *sentences[1:], *story[before + between:], *(pick("closing", 1) if rng.random() < 0.55 else [])]
    comma = "، " if re.search("[\u0600-\u06ff]", text) else ", "
    joiner = rng.choice((". ", ". ", comma, comma, " ", "\n"))
    message = parts[0]
    for part in parts[1:]:
        message += (" " if message[-1] in ".!?؟" and joiner != "\n" else joiner) + part
    return message


def long_copies(rows: list[dict[str, Any]], split: str, copies: int = 1, seed: int = 0) -> list[dict[str, Any]]:
    """Each hand-written row ``copies`` times inside a long message, typed in the styles above, and each question in two
    sentences three times as often. Another seed gives other phrases and other order numbers."""
    if not copies:
        return []
    phrases, out = load_chatter(split), []
    for n, r in enumerate([x for x in rows if x["source"] == "handwritten"] + load_two_parts(split)):
        styles = ARABIZI_STYLES if r["variety"] == "arabizi" else STYLES
        more = MORE_COPIES.get(r["variety"], 1) if split == "train" else 1
        for c in range(copies * more * (TWO_PARTS_WEIGHT if r["source"] == "two_parts" else 1)):
            text = inside_a_long_message(r["text"], r["variety"], phrases, seed=f"{seed}-{c}")
            out.append({**r, "id": f"{r['id']}-long{c}", "text": styles[(n + c + seed) % len(styles)](text), "source": "long"})
    return out
