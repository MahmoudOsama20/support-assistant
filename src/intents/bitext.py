#!/usr/bin/env python3
"""Prepare the Bitext customer-support intents for the marketplace domain.

Source: Bitext, "Bitext Customer Support LLM Chatbot Training Dataset" (26,872 utterances, 27 intents,
10 categories), https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset,
license CDLA-Sharing 1.0. Files derived from it (data/intents/*) are shared under the same license.

Steps (deterministic):
1. download the CSV pinned to one commit and check its SHA-256;
2. fill the {{placeholders}} with Egyptian values from a seeded generator (order numbers in the
   shop database's range, Egyptian cities, EGP amounts, Egyptian first names);
3. drop exact duplicates (case and spacing ignored);
4. split 80/10/10 into train/dev/test by *template group*: utterances that differ only in a
   placeholder value or in case land in the same split, so near-copies cannot leak across splits;
5. attach the default action from intents.actions.

    python -m intents.bitext            # data/intents/bitext_en.jsonl + MANIFEST.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from intents.actions import INTENT_ACTION
from shopdb.geo import STATE_TO_GOVERNORATE

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "intents"
RAW_PATH = ROOT / "data" / "intents" / "raw" / "bitext_v11.csv"
URL = ("https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/"
       "430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv")
SHA256 = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"
SEED = 42
SPLITS = (("train", 0.8), ("dev", 0.1), ("test", 0.1))
LICENSE = "CDLA-Sharing-1.0 (derived from Bitext customer-support dataset)"

_PLACEHOLDER = re.compile(r"\{\{([^}]+)\}\}")
FIRST_NAMES = ("Ahmed", "Mohamed", "Mahmoud", "Youssef", "Omar", "Karim", "Mostafa", "Hassan", "Tarek", "Amr",
               "Fatma", "Mariam", "Nour", "Salma", "Aya", "Heba", "Dina", "Rana", "Yasmin", "Mona")
ACCOUNT_TYPES = ("Basic", "Plus", "Business", "Seller", "Premium", "Free")


def download(path: Path = RAW_PATH) -> Path:
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading Bitext CSV (19 MB) ...", flush=True)
    with urllib.request.urlopen(URL, timeout=120) as resp:
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != SHA256:
        raise SystemExit(f"Bitext CSV SHA-256 {got} does not match {SHA256}")
    path.write_bytes(data)
    return path


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [{"instruction": r["instruction"], "intent": r["intent"], "category": r["category"],
                 "flags": r["flags"]} for r in csv.DictReader(f)]


def make_filler(rng: random.Random) -> Any:
    cities = [c for g in STATE_TO_GOVERNORATE.values() for c, _ in g.cities]

    def fill(match: re.Match[str]) -> str:
        name = match.group(1).strip().lower()
        if name == "order number":
            return str(rng.randint(100001, 199441))
        if name == "invoice number":
            return f"INV-{rng.randint(100001, 199441)}"
        if name in ("refund amount",):
            return f"{rng.choice([150, 249.5, 480, 1200, 2350, 3999])}"
        if name == "currency symbol":
            return "EGP"
        if name == "delivery city":
            return rng.choice(cities)
        if name == "delivery country":
            return "Egypt"
        if name == "person name":
            return rng.choice(FIRST_NAMES)
        if name in ("account type", "account category"):
            return rng.choice(ACCOUNT_TYPES)
        return match.group(0)

    return fill


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def group_key(instruction: str) -> str:
    """Template identity: placeholders blanked, case and spacing ignored."""
    return norm(_PLACEHOLDER.sub("{}", instruction))


def assign_split(key: str) -> str:
    h = int.from_bytes(hashlib.sha256(f"{SEED}|{key}".encode()).digest()[:8], "big") / 2**64
    acc = 0.0
    for name, share in SPLITS:
        acc += share
        if h < acc:
            return name
    return SPLITS[-1][0]


def prepare(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    unknown = {r["intent"] for r in rows} - set(INTENT_ACTION)
    if unknown:
        raise SystemExit(f"intents without an action: {sorted(unknown)}")
    rng = random.Random(SEED)
    fill = make_filler(rng)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, r in enumerate(rows):
        text = " ".join(_PLACEHOLDER.sub(fill, r["instruction"]).split())
        if not text or norm(text) in seen:
            continue
        seen.add(norm(text))
        key = group_key(r["instruction"])
        out.append({"id": f"bx{i:05d}", "text": text, "intent": r["intent"], "category": r["category"],
                    "action": INTENT_ACTION[r["intent"]], "split": assign_split(key),
                    "group": hashlib.sha256(key.encode()).hexdigest()[:12],
                    "has_order_number": "{{Order Number}}" in r["instruction"], "flags": r["flags"]})
    return out


def write(rows: list[dict[str, Any]], out_dir: Path = OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    for r in rows:
        buf.write(json.dumps(r, ensure_ascii=False) + "\n")
    data = buf.getvalue().encode("utf-8")
    (out_dir / "bitext_en.jsonl").write_bytes(data)
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    for r in rows:
        by_split[r["split"]][r["intent"]] += 1
    manifest = {
        "source": URL, "source_sha256": SHA256, "license": LICENSE, "seed": SEED,
        "rows": len(rows), "sha256": hashlib.sha256(data).hexdigest(),
        "splits": {s: sum(c.values()) for s, c in sorted(by_split.items())},
        "actions": dict(sorted(Counter(r["action"] for r in rows).items())),
        "intents": len({r["intent"] for r in rows}),
        "min_per_intent_per_split": {s: min(c.values()) for s, c in sorted(by_split.items())},
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, help="use a local copy of the Bitext CSV (checked against the pinned hash)")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raw = args.raw or download()
    if hashlib.sha256(raw.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{raw}: unexpected content")
    manifest = write(prepare(load_rows(raw)))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
