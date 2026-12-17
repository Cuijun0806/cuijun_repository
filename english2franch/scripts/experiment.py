"""Paired attention ablation with train-only vocabularies and held-out sources."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batched_translation import (Translator, epoch_loss, evaluate, make_loader,
                                 read_pairs, split_pairs, vocabulary)


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    pairs = read_pairs(args.data, args.max_tokens)
    all_sources = sorted({s for s, _ in pairs})
    if args.max_sources:
        selected = set(random.Random(args.seed).sample(all_sources, min(args.max_sources, len(all_sources))))
        pairs = [p for p in pairs if p[0] in selected]
    train, val, test = split_pairs(pairs, args.seed)
    sv, tv = vocabulary(s for s, _ in train), vocabulary(t for _, t in train)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"purpose": args.purpose, "seed": args.seed, "device": str(device),
              "torch": torch.__version__, "epochs": args.epochs, "hidden": args.hidden,
              "batch_size": args.batch_size, "max_tokens": args.max_tokens,
              "teacher_forcing": args.teacher_forcing, "learning_rate": 0.001,
              "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(__file__), ROOT / "src/batched_translation.py"]},
              "pair_counts": dict(zip(["train", "validation", "test"], map(len, [train, val, test]))),
              "source_counts": {n: len({s for s, _ in part})
                                for n, part in zip(["train", "validation", "test"], [train, val, test])},
              "split_sha256": {n: hashlib.sha256(json.dumps(part, ensure_ascii=False).encode()).hexdigest()
                               for n, part in zip(["train", "validation", "test"], [train, val, test])},
              "vocabulary_sizes": {"source": len(sv), "target": len(tv)}, "models": {}}
    for attention in [True, False]:
        name = "attention" if attention else "no_attention"
        random.seed(args.seed); torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed); torch.cuda.reset_peak_memory_stats()
        train_loader = make_loader(train, sv, tv, args.batch_size, True)
        val_loader = make_loader(val, sv, tv, args.batch_size)
        model = Translator(len(sv), len(tv), args.hidden, use_attention=attention).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        history, best, best_epoch = [], float("inf"), 0
        checkpoint = args.output / f"{name}_best.pt"
        start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            tr = epoch_loss(model, train_loader, device, optimizer, args.teacher_forcing)
            va = epoch_loss(model, val_loader, device)
            if not (torch.isfinite(torch.tensor(tr)) and torch.isfinite(torch.tensor(va))):
                raise RuntimeError("Nonfinite training/validation loss")
            history.append({"epoch": epoch, "train_nll": tr, "validation_nll": va})
            print(json.dumps({"model": name, **history[-1]}), flush=True)
            if va < best:
                best, best_epoch = va, epoch
                torch.save({"state": model.state_dict(), "src_vocab": sv, "tgt_vocab": tv,
                            "hidden": args.hidden, "use_attention": attention, "seed": args.seed}, checkpoint)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state"])
        metrics = evaluate(model, test, sv, tv, device, args.max_tokens + 1, args.batch_size)
        report["models"][name] = {"best_epoch": best_epoch, "history": history, "test": metrics,
                                  "seconds": time.perf_counter() - start,
                                  "parameters": sum(p.numel() for p in model.parameters()),
                                  "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20
                                  if device.type == "cuda" else 0}
        del model, optimizer
        if device.type == "cuda": torch.cuda.empty_cache()
    report["seconds"] = time.perf_counter() - started
    report["rss_mib"] = psutil.Process().memory_info().rss / 2**20
    report["limitations"] = ["One seed; not a statistically powered comparison",
                              "No-attention retains decoder dimensions with zero per-step context",
                              "Train loss uses scheduled teacher forcing; validation uses full teacher forcing",
                              "Exact source groups separated; near-duplicate templates may remain",
                              "Smoke runs verify execution, not translation quality"]
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, result in report["models"].items():
        for ax, key in zip(axes, ["train_nll", "validation_nll"]):
            ax.plot([h["epoch"] for h in result["history"]], [h[key] for h in result["history"]], marker="o", label=name)
            ax.set_title(key); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(args.output / "curves.png", dpi=150); plt.close(fig)
    print(json.dumps({"seconds": report["seconds"], "rss_mib": report["rss_mib"],
                      "models": {n: {k: r[k] for k in ["best_epoch", "seconds", "peak_cuda_mib"]}
                                 for n, r in report["models"].items()}}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/eng-fra-v2.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=12)
    parser.add_argument("--max-sources", type=int, default=128, help="0 selects the full corpus")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-forcing", type=float, default=0.5)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--purpose", choices=["smoke", "benchmark"], default="smoke")
    args = parser.parse_args()
    if min(args.epochs, args.hidden, args.batch_size, args.max_tokens) < 1 or args.max_sources < 0:
        parser.error("Dimensions must be positive and max-sources nonnegative")
    if not 0 <= args.teacher_forcing <= 1: parser.error("teacher-forcing must be in [0, 1]")
    run(args)


if __name__ == "__main__":
    main()
