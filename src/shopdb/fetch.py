#!/usr/bin/env python3
"""Download the Olist CSV files (CC BY-NC-SA 4.0) and check their SHA-256 hashes.

Original source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce (needs a Kaggle login).
By default the files come from a public Hugging Face mirror pinned to one commit; every file is
checked against the hashes below, which match the Kaggle files, so the mirror cannot change them.

    python -m shopdb.fetch                       # download into data/olist/raw (about 65 MB)
    python -m shopdb.fetch --from-dir C:\\dl\\olist  # use files you downloaded from Kaggle yourself
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "olist" / "raw"
MIRROR = "https://huggingface.co/datasets/bulutttt/olist-raw-data/resolve/5acf1f37d7197d4979e714721a1ec13a7c3da728"

# The geolocation file (61 MB) is not needed and is not downloaded.
FILES: dict[str, str] = {
    "olist_customers_dataset.csv": "983a422239e1712ded753b3bf9ecf47dc73f144d306029dcfa99e70a226883d2",
    "olist_order_items_dataset.csv": "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
    "olist_order_payments_dataset.csv": "4f713964f2815dbbaa40b9488268c55aac3627bfce5aa96cf58d1f3616de3cc0",
    "olist_order_reviews_dataset.csv": "012b61c7593e34f51fa614efdf802b9c7056ce6aae5307ddb93236e7cfc797d7",
    "olist_orders_dataset.csv": "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    "olist_products_dataset.csv": "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc",
    "olist_sellers_dataset.csv": "1f643d2b950373b85735e7794b20986f528d7a000432e7c6f9bcbb44d0846a0e",
    "product_category_name_translation.csv": "a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path: Path, expected: str) -> bool:
    return path.is_file() and sha256(path) == expected


def fetch(out_dir: Path = RAW_DIR, from_dir: Path | None = None, base_url: str = MIRROR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    done: list[Path] = []
    for name, expected in FILES.items():
        target = out_dir / name
        if is_valid(target, expected):
            print(f"ok (cached) {name}")
            done.append(target)
            continue
        tmp = target.with_suffix(".part")
        if from_dir is not None:
            src = from_dir / name
            if not src.is_file():
                raise SystemExit(f"{src} not found")
            shutil.copyfile(src, tmp)
        else:
            print(f"downloading {name} ...", flush=True)
            with urllib.request.urlopen(f"{base_url}/{name}", timeout=120) as resp, tmp.open("wb") as f:
                shutil.copyfileobj(resp, f)
        got = sha256(tmp)
        if got != expected:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f"{name}: SHA-256 {got} does not match the expected {expected}")
        tmp.replace(target)
        print(f"ok {name}")
        done.append(target)
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=RAW_DIR)
    p.add_argument("--from-dir", type=Path, help="copy from a folder with the Kaggle CSV files instead")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fetch(args.out_dir, args.from_dir)


if __name__ == "__main__":
    main()
