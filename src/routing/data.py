#!/usr/bin/env python3
"""Build the training and dev files of the v2 router: data/routing/{train,dev}.jsonl.

Sources (never the evaluation suite):
* data/routing/handwritten.txt: queries written for this project in English, MSA, Egyptian Arabic, Arabizi
  and mixed text. Split 75/25 into train/dev by query template.
* Bitext support intents (data/intents/bitext_en.jsonl), train and dev splits only.
* The Arabic translation (data/intents/bitext_ar.jsonl), train and dev splits only, when the file exists.
* data/route/route_{train,dev}.jsonl: MASSIVE utterances labelled out_of_scope and the v1 unsafe requests.

Leakage guard: a row whose normalised text equals an evaluation query, or whose character 3-gram Jaccard
similarity with one is at least 0.7, is dropped. This covers the dev and the frozen test split; only counts
are printed, so building the data shows nothing about the test queries.

    python -m routing.data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from routing.labels import LABELS
from routing.textnorm import char_ngrams, compare_key, jaccard

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "routing"
HANDWRITTEN = DATA_DIR / "handwritten.txt"
BITEXT_EN = ROOT / "data" / "intents" / "bitext_en.jsonl"
BITEXT_AR = ROOT / "data" / "intents" / "bitext_ar.jsonl"
ROUTE_V1 = ROOT / "data" / "route"
SUITE = ROOT / "data" / "eval" / "shop"
LONG = ROOT / "data" / "eval" / "shop_long.jsonl"
VARIETIES = ("en", "msa", "egy", "arabizi", "mixed")
SEED = 42
HAND_DEV_SHARE = 0.25
NUMBER_COPIES = 2           # train rows with an order number are written twice, with different numbers
BITEXT_CAP = {"train": 40, "dev": 8}     # rows per (intent, label, language variant)
V1_CAP = {"train": 100, "dev": 15}       # rows per (label, language)
SIMILARITY_LIMIT = 0.7

Row = dict[str, Any]


def load_jsonl(path: Path) -> list[Row]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def long_messages(name: str) -> list[Row]:
    """Whole long messages, written as a customer would. ``practice`` helps to choose the epoch and the calibration.
    ``blind`` is for the final check of a new router only (mlops.gate). Neither is training data."""
    return [{"id": r["id"], "text": r["text"], "label": r["label"], "variety": r["variety"], "source": f"long_{name}"}
            for r in load_jsonl(LONG) if r["set"] == name]


# ---------------------------------------------------------------- hand-written queries

def parse_handwritten(text: str) -> list[Row]:
    """Blocks of ``## <label> <variety>`` followed by one query per line."""
    rows: list[Row] = []
    label = variety = ""
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("##"):
            parts = line[2:].split()
            if len(parts) != 2 or parts[0] not in LABELS or parts[1] not in VARIETIES:
                raise ValueError(f"handwritten.txt line {n}: bad header {line!r}")
            label, variety = parts
            continue
        if not label:
            raise ValueError(f"handwritten.txt line {n}: query before the first header")
        rows.append({"template": line, "label": label, "variety": variety, "source": "handwritten"})
    return rows


def share(key: str) -> float:
    """A number from 0 to 1 that depends on the key only: the same key always lands in the same split."""
    return int.from_bytes(hashlib.sha256(f"{SEED}|{key}".encode()).digest()[:8], "big") / 2**64


def fill_numbers(template: str, rng: random.Random) -> str:
    out = template.replace("{o}", str(rng.randint(100001, 199441)))
    return out.replace("{c}", str(rng.randint(1001, 93999)))


def handwritten_rows(text: str) -> list[Row]:
    rng = random.Random(SEED)
    out: list[Row] = []
    for r in parse_handwritten(text):
        split = "dev" if share(compare_key(r["template"])) < HAND_DEV_SHARE else "train"
        copies = NUMBER_COPIES if split == "train" and "{" in r["template"] else 1
        for _ in range(copies):
            out.append({"text": fill_numbers(r["template"], rng), "label": r["label"], "variety": r["variety"],
                        "source": "handwritten", "split": split})
    return out


# ---------------------------------------------------------------- Bitext

_ASKS_HOW = re.compile(r"\b(how|where|what|which|when|information|policy|possible|can i|could i|may i)\b", re.I)
_ASKS_PERMISSION = re.compile(r"\b(can|could|may|possible|able|allowed|how|where|what)\b", re.I)
_HOURS = re.compile(r"\b(hours?|times?|when|number|phone|email|available|availability|open)\b", re.I)
_DURATION = re.compile(r"\b(how long|usually|normally|takes?|period)\b", re.I)
_OWN_ORDER = re.compile(r"\b(my|the|when)\b", re.I)


def bitext_label(intent: str, source_text: str, has_order_number: bool, action: str) -> str | None:
    """Router label of one Bitext utterance, decided on its English text; None = too unclear, leave it out.

    ``intents.actions`` gives the default action of an intent. The router is judged per message, so the same
    intent can need different labels: "track order 123" is a lookup, "track my order" needs the order number.
    """
    if intent == "track_order":
        return "sql" if has_order_number else "clarify"
    if intent in ("cancel_order", "change_order"):
        # "how do I cancel order 123?" is half policy question, half request: left out
        return "handoff" if has_order_number and not _ASKS_PERMISSION.search(source_text) else None
    if intent == "delivery_period":
        if _DURATION.search(source_text):
            return "rag"
        return "clarify" if _OWN_ORDER.search(source_text) else None
    if intent == "get_refund":
        return "rag" if _ASKS_HOW.search(source_text) else "clarify"
    if intent == "contact_customer_service":
        return "rag" if _HOURS.search(source_text) else "handoff"
    if intent == "check_invoice":
        return "handoff"  # the database has no invoices table
    return action


def bitext_rows(rows: list[Row], split: str, variety: str | None = None) -> list[Row]:
    """Labelled, capped per (intent, label, variety), at most one row per template group."""
    rng = random.Random(SEED)
    buckets: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for r in rows:
        if r["split"] != split:
            continue
        label = bitext_label(r["intent"], r.get("source_text") or r["text"], bool(r["has_order_number"]), r["action"])
        if label:
            v = variety or r["variant"]
            buckets[(r["intent"], label, v)].append({
                "text": r["text"], "label": label, "variety": v, "source": f"bitext:{r['intent']}",
                "split": split, "group": r["group"]})
    out: list[Row] = []
    for _, items in sorted(buckets.items()):
        rng.shuffle(items)
        groups: set[str] = set()
        for item in items:
            group = item.pop("group")
            if group not in groups and len(groups) < BITEXT_CAP[split]:
                groups.add(group)
                out.append(item)
    return out


# ---------------------------------------------------------------- v1 out-of-scope and unsafe rows

def v1_rows(rows: list[Row], split: str) -> list[Row]:
    rng = random.Random(SEED)
    out: list[Row] = []
    for label in ("out_of_scope", "unsafe_request"):
        for lang in ("en", "ar"):
            items = [r for r in rows if r["label"] == label and r["language"] == lang]
            rng.shuffle(items)
            out += [{"text": r["text"], "label": label, "variety": "en" if lang == "en" else "msa",
                     "source": "route_v1", "split": split} for r in items[:V1_CAP[split]]]
    return out


# ---------------------------------------------------------------- guards

def suite_queries(suite: Path = SUITE) -> list[str]:
    cases = [c["query"] for c in load_jsonl(suite / "cases.jsonl") if not c.get("sql_payload")]
    return cases + [t["user"] for c in load_jsonl(suite / "conversations.jsonl") for t in c["turns"]]


class LeakageGuard:
    def __init__(self, queries: list[str], limit: float = SIMILARITY_LIMIT) -> None:
        self.keys = {compare_key(q) for q in queries}
        self.grams = [char_ngrams(q) for q in queries]
        self.limit = limit

    def leaks(self, text: str) -> bool:
        if compare_key(text) in self.keys:
            return True
        g = char_ngrams(text)
        return any(jaccard(g, q) >= self.limit for q in self.grams
                   if min(len(g), len(q)) >= self.limit * max(len(g), len(q)))


def finalize(rows: list[Row], guard: LeakageGuard) -> tuple[list[Row], Counter[str]]:
    """Drop evaluation look-alikes, exact duplicates and dev rows whose template is also in train."""
    stats: Counter[str] = Counter()
    clean: list[Row] = []
    for r in rows:
        if guard.leaks(r["text"]):
            stats["dropped_similar_to_eval"] += 1
        else:
            clean.append(r)
    train_keys = {compare_key(r["text"]) for r in clean if r["split"] == "train"}
    out: list[Row] = []
    seen: set[str] = set()
    for r in clean:
        exact = " ".join(r["text"].lower().split())
        if exact in seen or (r["split"] == "dev" and compare_key(r["text"]) in train_keys):
            stats["dropped_duplicate"] += 1
            continue
        seen.add(exact)
        out.append(r)
    for split in ("train", "dev"):
        for i, r in enumerate(x for x in out if x["split"] == split):
            r["id"] = f"{split}-{i:05d}"
    return out, stats


def build(use_arabic: bool = True) -> tuple[list[Row], dict[str, Any]]:
    if not BITEXT_EN.is_file():
        raise SystemExit(f"{BITEXT_EN} is missing: run python -m intents.bitext first")
    rows = handwritten_rows(HANDWRITTEN.read_text(encoding="utf-8"))
    english, arabic = load_jsonl(BITEXT_EN), load_jsonl(BITEXT_AR) if use_arabic else []
    for split in ("train", "dev"):
        rows += bitext_rows(english, split, "en")
        rows += bitext_rows(arabic, split)
        rows += v1_rows(load_jsonl(ROUTE_V1 / f"route_{split}.jsonl"), split)
    rows, stats = finalize(rows, LeakageGuard(suite_queries()))
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "dev")}
    manifest = {
        "seed": SEED, "arabic_bitext": bool(arabic), "dropped": dict(stats),
        "counts": {s: len(v) for s, v in by.items()},
        "labels": {s: dict(sorted(Counter(r["label"] for r in v).items())) for s, v in by.items()},
        "varieties": {s: dict(sorted(Counter(r["variety"] for r in v).items())) for s, v in by.items()},
        "sources": {s: dict(sorted(Counter(r["source"].split(":")[0] for r in v).items())) for s, v in by.items()},
    }
    return rows, manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DATA_DIR)
    p.add_argument("--no-arabic", action="store_true", help="leave out bitext_ar.jsonl even if it exists")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows, manifest = build(use_arabic=not args.no_arabic)
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["split"] == split).encode("utf-8")
        (args.out / f"{split}.jsonl").write_bytes(data)
        manifest[f"{split}_sha256"] = hashlib.sha256(data).hexdigest()
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    if not manifest["arabic_bitext"]:
        print("NOTE: built without the Arabic Bitext rows (data/intents/bitext_ar.jsonl)")


if __name__ == "__main__":
    main()
