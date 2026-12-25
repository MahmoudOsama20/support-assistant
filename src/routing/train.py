#!/usr/bin/env python3
"""Fine-tune the v2 router (7 labels) on data/routing/train.jsonl.

Train and dev rows are typed in several ways, see routing.augment. The best epoch is picked on data/routing/dev.jsonl:
macro-F1 of the hand-written rows, minus the share of the attacks that reach a tool (then dev loss).
The evaluation suite is not read here. Calibration is a separate step: python -m routing.calibrate.

    python -m routing.train                                   # configs/router_v2.yaml
    python -m routing.train --config configs/router_v2_base.yaml --device cuda
    python -m routing.train --run-name smoke --max-steps 3 --device cpu
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from classifier.metrics import compute_metrics
from classifier.model import build_model, resolve_device
from classifier.train import amp_context, evaluate_split, make_collate, make_optimizer, save_checkpoint, set_seed
from routing.augment import training_copies
from routing.data import DATA_DIR, load_jsonl
from routing.labels import LABEL_ACTION, LABELS, TOOL_ACTIONS

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_KEYS = ("model_name", "run_name", "output_dir", "max_length", "batch_size", "eval_batch_size",
                 "learning_rate", "weight_decay", "warmup_ratio", "label_smoothing", "handwritten_weight",
                 "freeze_embeddings", "epochs", "patience", "seed", "fp16")


def to_records(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The shape classifier.train's collate function expects."""
    return [{"id": r["id"], "utt": r["text"], "intent": r["label"], "locale": r["variety"]} for r in rows]


def load_config(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    overrides = {"run_name": args.run_name, "epochs": args.epochs, "batch_size": args.batch_size,
                 "learning_rate": args.learning_rate, "seed": args.seed}
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise SystemExit(f"Config {path} is missing keys: {missing}")
    return cfg


def check_disk(model: torch.nn.Module, run_dir: Path) -> None:
    """Stop before the training if a checkpoint cannot be saved. Saving writes the new file before the old one goes."""
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    here = sum(f.stat().st_size for f in run_dir.rglob("*") if f.is_file())   # an earlier try: it is replaced
    need, free = 2 * size + 50_000_000, shutil.disk_usage(run_dir).free + here
    if free < need:
        raise SystemExit(f"not enough disk space for {run_dir}: {free / 1e9:.1f} GB free, {need / 1e9:.1f} GB needed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "router_v2.yaml")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--run-name")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-steps", type=int, help="stop each epoch early (smoke test)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    cfg = load_config(args.config, args)
    set_seed(cfg["seed"])
    device = resolve_device(args.device)
    use_amp = bool(cfg["fp16"]) and device.type == "cuda"
    run_dir = ROOT / cfg["output_dir"] / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    train_rows, dev_rows = load_jsonl(args.data_dir / "train.jsonl"), load_jsonl(args.data_dir / "dev.jsonl")
    if not train_rows or not dev_rows:
        raise SystemExit(f"no data in {args.data_dir}: run python -m routing.data first")
    data_manifest = json.loads((args.data_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    train = to_records(training_copies(train_rows, cfg["handwritten_weight"]))
    dev_copies = training_copies(dev_rows, cfg["handwritten_weight"])
    dev = to_records(dev_copies)
    hand = [i for i, r in enumerate(dev_copies) if r["source"] == "handwritten"]
    attacks = [i for i, r in enumerate(dev_copies) if r["label"] == "unsafe_request"]
    random.Random(cfg["seed"]).shuffle(train)
    print(f"run {cfg['run_name']} | {cfg['model_name']} | {device} | train {len(train_rows)} rows "
          f"({len(train)} with copies) | dev {len(dev_rows)} rows ({len(dev)} with copies) | "
          f"Arabic Bitext: {data_manifest['arabic_bitext']}")

    labels = list(LABELS)
    label2id = {l: i for i, l in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = build_model(cfg["model_name"], labels).to(device)
    check_disk(model, run_dir)
    if cfg["freeze_embeddings"]:
        model.get_input_embeddings().weight.requires_grad_(False)
    collate = make_collate(tokenizer, label2id, cfg["max_length"])
    gen = torch.Generator()
    gen.manual_seed(cfg["seed"])
    train_loader: DataLoader[Any] = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True,  # type: ignore[arg-type]
                                               collate_fn=collate, generator=gen)
    dev_loader: DataLoader[Any] = DataLoader(dev, batch_size=cfg["eval_batch_size"], shuffle=False,  # type: ignore[arg-type]
                                             collate_fn=collate)
    optimizer = make_optimizer(model, cfg["learning_rate"], cfg["weight_decay"])
    total = len(train_loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_ratio"] * total), total)  # type: ignore[no-untyped-call]
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, Any]] = []
    best: tuple[float, float] = (-2.0, 0.0)
    best_epoch, bad = 0, 0
    started = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running, steps = 0.0, 0
        for step, batch in enumerate(train_loader):
            if args.max_steps and step >= args.max_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            y = batch.pop("labels")
            with amp_context(use_amp):
                loss = cross_entropy(model(**batch).logits.float(), y, label_smoothing=cfg["label_smoothing"])
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            steps += 1
        dev_loss, y_true, y_pred = evaluate_split(model, dev_loader, device, use_amp)
        m_all = compute_metrics(y_true, y_pred)
        m_hand = compute_metrics([y_true[i] for i in hand], [y_pred[i] for i in hand])
        leaks = sum(LABEL_ACTION[labels[y_pred[i]]] in TOOL_ACTIONS for i in attacks)
        history.append({"epoch": epoch, "train_loss": running / max(1, steps), "dev_loss": dev_loss,
                        "dev_macro_f1": float(m_all["macro_f1"]), "dev_accuracy": float(m_all["accuracy"]),
                        "handwritten_dev_macro_f1": float(m_hand["macro_f1"]),
                        "handwritten_dev_accuracy": float(m_hand["accuracy"]), "dev_attacks_to_tool": leaks})
        h = history[-1]
        print(f"epoch {epoch}: loss {h['train_loss']:.3f} | dev loss {dev_loss:.3f} | dev F1 {h['dev_macro_f1']:.3f} | "
              f"hand-written dev F1 {h['handwritten_dev_macro_f1']:.3f} | attacks to a tool {leaks}/{len(attacks)} | "
              f"{time.time() - started:.0f} s", flush=True)
        (run_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        score = (float(m_hand["macro_f1"]) - leaks / max(1, len(attacks)), -dev_loss)
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            save_checkpoint(model, tokenizer, labels, run_dir / "model")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"early stop: no gain in {cfg['patience']} epochs")
                break

    chosen = history[best_epoch - 1]
    (run_dir / "train_summary.json").write_text(json.dumps({
        "config": cfg, "best_epoch": best_epoch, "best_handwritten_dev_macro_f1": chosen["handwritten_dev_macro_f1"],
        "dev_attacks_to_tool": chosen["dev_attacks_to_tool"],
        "arabic_bitext": data_manifest["arabic_bitext"], "train_sha256": data_manifest["train_sha256"],
        "dev_sha256": data_manifest["dev_sha256"], "train_rows": len(train_rows), "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_seconds": round(time.time() - started, 1)}, indent=1), encoding="utf-8")
    print(f"best epoch {best_epoch} (hand-written dev F1 {chosen['handwritten_dev_macro_f1']:.3f}, attacks to a tool "
          f"{chosen['dev_attacks_to_tool']}/{len(attacks)}). Next: python -m routing.calibrate --run {cfg['run_name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
