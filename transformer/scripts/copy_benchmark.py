"""Held-out variable-length copy task; sequence lengths are known at decoding."""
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
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dm10_use import build_transformer, greedy_decode, subsequent_mask, NoamOpt


def unique_sequences(count: int, seed: int, vocab: int = 16, max_length: int = 8):
    rng, sequences, seen = random.Random(seed), [], set()
    while len(sequences) < count:
        source = tuple(rng.randrange(2, vocab) for _ in range(rng.randint(3, max_length)))
        if source not in seen:
            seen.add(source); sequences.append(source)
    return sequences


def collate(batch):
    source = pad_sequence([torch.tensor(s) for s in batch], batch_first=True)
    target_input = torch.zeros_like(source)
    target_input[:, 0] = 1
    target_input[:, 1:] = source[:, :-1]
    return source, target_input


def loss_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for source, target in loader:
            source, target = source.to(device), target.to(device)
            mask = subsequent_mask(target.size(1)).to(device) & target.ne(0).unsqueeze(1)
            out = model(source, target, source.ne(0).unsqueeze(1), mask)
            loss = torch.nn.functional.nll_loss(out.flatten(0, 1), source.flatten(), ignore_index=0, reduction="sum")
            tokens = source.ne(0).sum()
            if optimizer is not None:
                optimizer.zero_grad(); (loss / tokens).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += loss.item(); count += tokens.item()
    return total / count


@torch.no_grad()
def evaluate_copy(model, loader, device):
    model.eval(); correct, tokens, exact, sequences = 0, 0, 0, 0
    for source, _ in loader:
        source = source.to(device)
        prediction = greedy_decode(model, source, source.ne(0).unsqueeze(1), source.size(1) + 1, 1)[:, 1:]
        valid = source.ne(0)
        matches = prediction.eq(source)
        correct += int((matches & valid).sum()); tokens += int(valid.sum())
        exact += int((matches | ~valid).all(1).sum()); sequences += source.size(0)
    return {"token_accuracy": correct / tokens, "sequence_accuracy": exact / sequences,
            "test_sequences": sequences, "test_tokens": tokens}


def run(args):
    start = time.perf_counter(); torch.set_num_threads(2); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    sequences = unique_sequences(args.train_size + 2 * args.holdout_size, args.seed)
    train = sequences[:args.train_size]
    val = sequences[args.train_size:args.train_size + args.holdout_size]
    test = sequences[args.train_size + args.holdout_size:]
    assert set(train).isdisjoint(val) and set(train).isdisjoint(test) and set(val).isdisjoint(test)
    loaders = [DataLoader(part, batch_size=args.batch_size, shuffle=(i == 0), collate_fn=collate)
               for i, part in enumerate([train, val, test])]
    model = build_transformer(16, 16, d_model=args.d_model, head=4,
                              d_ff=2 * args.d_model, N=1, dropout=0.0).to(device)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    optimizer = NoamOpt(args.d_model, 1, 80, torch.optim.Adam(
        model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9))
    args.output.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    checkpoint = args.output / "best.pt"
    for epoch in range(1, args.epochs + 1):
        tr = loss_epoch(model, loaders[0], device, optimizer)
        va = loss_epoch(model, loaders[1], device)
        if not all(map(lambda x: torch.isfinite(torch.tensor(x)), [tr, va])):
            raise RuntimeError("Nonfinite loss")
        history.append({"epoch": epoch, "train_nll": tr, "validation_nll": va})
        print(json.dumps(history[-1]), flush=True)
        if va < best:
            best = va; torch.save(model.state_dict(), checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = evaluate_copy(model, loaders[2], device)
    report = {"purpose": args.purpose, "seed": args.seed, "torch": torch.__version__,
              "device": str(device), "d_model": args.d_model, "head": 4, "layers": 1,
              "d_ff": args.d_model * 2, "dropout": 0, "vocab_size": 16,
              "optimizer": "Adam + Noam(factor=1,warmup=80,betas=(0.9,0.98),eps=1e-9)",
              "loss": "token-average NLL, ignore PAD=0", "batch_size": args.batch_size,
              "split_sizes": [len(train), len(val), len(test)], "history": history, "test": metrics,
              "split_sha256": {n: hashlib.sha256(json.dumps(p).encode()).hexdigest()
                               for n, p in zip(["train", "validation", "test"], [train, val, test])},
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(__file__), ROOT / "dm03_encoder_sublayer.py", ROOT / "dm10_use.py"]},
              "seconds": time.perf_counter() - start,
              "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0,
              "rss_mib": psutil.Process().memory_info().rss / 2**20,
              "limitations": ["Synthetic copy, not language understanding",
                              "Disjoint exact sequences; same synthetic distribution",
                              "Known target lengths; no EOS learning", "One seed only",
                              "Smoke verifies execution, not learned-task quality"]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in ["train_nll", "validation_nll"]:
        ax.plot([h["epoch"] for h in history], [h[name] for h in history], marker="o", label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("NLL per token"); ax.legend()
    fig.tight_layout(); fig.savefig(args.output / "curves.png", dpi=150); plt.close(fig)
    print(json.dumps({k: report[k] for k in ["test", "seconds", "peak_cuda_mib", "rss_mib"]}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--holdout-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--purpose", choices=["smoke", "benchmark"], default="smoke")
    args = parser.parse_args()
    if min(args.epochs, args.train_size, args.holdout_size, args.batch_size, args.d_model) < 1 or args.d_model % 4:
        parser.error("Sizes must be positive and d-model divisible by four")
    run(args)


if __name__ == "__main__": main()
