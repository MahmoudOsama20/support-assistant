"""Warm the Hugging Face cache (run once, with network):

python -m service.download_models          # the 8-bit models for a CPU, 1.2 GB
python -m service.download_models --full   # the full models for a GPU, about 5 GB
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

NEEDED_GB = 1.5  # the two 8-bit models have 1.2 GB
ENCODER = "BAAI/bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full", action="store_true")
    if not p.parse_args().full:
        from huggingface_hub.constants import HF_HUB_CACHE

        from rag import onnx_models

        folder = next(p for p in (Path(HF_HUB_CACHE), *Path(HF_HUB_CACHE).parents) if p.exists())
        free_gb = shutil.disk_usage(folder).free / 1e9
        if free_gb < NEEDED_GB:
            raise SystemExit(f"Only {free_gb:.1f} GB free at {HF_HUB_CACHE}, and {NEEDED_GB} GB are needed. Nothing was downloaded.")
        for model in (onnx_models.ENCODER, onnx_models.RERANKER):
            print(f"cached {onnx_models.download(model)}", flush=True)
        return
    # Same loading path as the service, so the same files (incl. converted safetensors) are cached.
    for name, model_cls in ((ENCODER, AutoModel), (RERANKER, AutoModelForSequenceClassification)):
        print(f"downloading {name} ...", flush=True)
        AutoTokenizer.from_pretrained(name)
        model_cls.from_pretrained(name)
        print(f"cached {name}", flush=True)


if __name__ == "__main__":
    main()
