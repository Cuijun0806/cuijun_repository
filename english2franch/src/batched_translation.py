"""Batched GRU translation with held-out source groups and masked additive attention."""
import argparse
import json
import math
import random
import re
import unicodedata
from pathlib import Path

import sacrebleu
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

PAD, BOS, EOS, UNK = range(4)
SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")


def tokenize(text):
    return re.findall(r"[^\W_]+|[.!?,'’-]", unicodedata.normalize("NFC", text).lower())


def read_pairs(path, max_tokens=30):
    pairs = set()
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                continue
            source, target = map(lambda s: tuple(tokenize(s)), fields[:2])
            if source and target and max(len(source), len(target)) <= max_tokens:
                pairs.add((source, target))
    return sorted(pairs)


def split_pairs(pairs, seed=42):
    """Partition by normalized source sentence, so its alternative references stay together."""
    sources = sorted({source for source, _ in pairs})
    if len(sources) < 3:
        raise ValueError("Need at least three distinct source sentences")
    random.Random(seed).shuffle(sources)
    n_holdout = max(1, len(sources) // 10)
    val, test = set(sources[:n_holdout]), set(sources[n_holdout:2 * n_holdout])
    return (
        [p for p in pairs if p[0] not in val | test],
        [p for p in pairs if p[0] in val],
        [p for p in pairs if p[0] in test],
    )


def vocabulary(sentences):
    words = sorted({word for sentence in sentences for word in sentence} - set(SPECIAL))
    return {word: i for i, word in enumerate((*SPECIAL, *words))}


def encode(tokens, vocab):
    return [vocab.get(word, UNK) for word in tokens] + [EOS]


def make_loader(pairs, src_vocab, tgt_vocab, batch_size, shuffle=False):
    def collate(batch):
        src = [torch.tensor(encode(s, src_vocab)) for s, _ in batch]
        tgt = [torch.tensor(encode(t, tgt_vocab)) for _, t in batch]
        return (
            pad_sequence(src, batch_first=True, padding_value=PAD),
            pad_sequence(tgt, batch_first=True, padding_value=PAD),
        )
    return DataLoader(pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


class Translator(nn.Module):
    def __init__(self, src_size, tgt_size, hidden=128, use_attention=True):
        super().__init__()
        self.use_attention = use_attention
        self.src_embed = nn.Embedding(src_size, hidden, padding_idx=PAD)
        self.tgt_embed = nn.Embedding(tgt_size, hidden, padding_idx=PAD)
        self.encoder = nn.GRU(hidden, hidden, batch_first=True)
        self.decoder = nn.GRU(hidden * 2, hidden, batch_first=True)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.energy = nn.Linear(hidden, 1, bias=False)
        self.output = nn.Linear(hidden, tgt_size)

    def encode_source(self, src):
        mask = src.ne(PAD)
        lengths = mask.sum(1).cpu()
        packed = pack_padded_sequence(self.src_embed(src), lengths, batch_first=True, enforce_sorted=False)
        outputs, hidden = self.encoder(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=src.size(1))
        return outputs, hidden, mask

    def step(self, token, hidden, outputs, mask):
        if self.use_attention:
            scores = self.energy(torch.tanh(self.key(outputs) + self.query(hidden[-1]).unsqueeze(1))).squeeze(-1)
            weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(dim=-1)
            context = torch.bmm(weights.unsqueeze(1), outputs)
        else:
            # Same encoder/decoder dimensions and initialization; remove the
            # per-step source context. Encoder final state still initializes GRU.
            weights = outputs.new_zeros(mask.shape)
            context = outputs.new_zeros((outputs.size(0), 1, outputs.size(-1)))
        decoder_input = torch.cat([self.tgt_embed(token).unsqueeze(1), context], dim=-1)
        result, hidden = self.decoder(decoder_input, hidden)
        return self.output(result[:, 0]), hidden, weights

    def forward(self, src, target, teacher_forcing=1.0):
        outputs, hidden, mask = self.encode_source(src)
        token = torch.full((src.size(0),), BOS, device=src.device, dtype=torch.long)
        logits = []
        for t in range(target.size(1)):
            prediction, hidden, _ = self.step(token, hidden, outputs, mask)
            logits.append(prediction)
            token = target[:, t] if random.random() < teacher_forcing else prediction.argmax(-1)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def generate(self, src, max_steps=31):
        outputs, hidden, mask = self.encode_source(src)
        token = torch.full((src.size(0),), BOS, device=src.device, dtype=torch.long)
        finished = torch.zeros_like(token, dtype=torch.bool)
        result = []
        for _ in range(max_steps):
            logits, hidden, _ = self.step(token, hidden, outputs, mask)
            logits[:, [PAD, BOS]] = -torch.inf
            token = logits.argmax(-1)
            token = torch.where(finished, EOS, token)
            result.append(token)
            finished |= token.eq(EOS)
            if finished.all():
                break
        return torch.stack(result, dim=1)


def epoch_loss(model, loader, device, optimizer=None, teacher_forcing=0.5):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    total, tokens = 0.0, 0
    with torch.set_grad_enabled(training):
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            count = int(tgt.ne(PAD).sum())
            logits = model(src, tgt, teacher_forcing if training else 1.0)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
            if training:
                optimizer.zero_grad()
                (loss / count).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item()
            tokens += count
    return total / tokens


def decode(ids, inverse):
    words = []
    for idx in ids:
        if idx == EOS:
            break
        if idx not in (PAD, BOS):
            words.append(inverse[idx])
    return " ".join(words)


def metric_percent(score):
    """Normalize floating-point boundary noise, rejecting real invalid scores."""
    score = float(score)
    if not math.isfinite(score):
        raise ValueError('Metric score must be finite')
    if 0 <= score <= 100:
        return score
    for boundary in (0.0, 100.0):
        if math.isclose(score, boundary, rel_tol=0, abs_tol=1e-10):
            return boundary
    raise ValueError('Metric score is outside [0, 100] beyond rounding tolerance')


@torch.no_grad()
def evaluate(model, pairs, src_vocab, tgt_vocab, device, max_steps=31, batch_size=32):
    model.eval()
    inverse = {idx: word for word, idx in tgt_vocab.items()}
    # One prediction per unique source; allow all its observed reference translations.
    grouped = {}
    for source, target in pairs:
        grouped.setdefault(source, []).append(" ".join(target))
    if not grouped or batch_size < 1 or max_steps < 1:
        raise ValueError('Evaluation needs non-empty pairs and positive batch_size/max_steps')
    sources = list(grouped)
    hypotheses, references = [], list(grouped.values())
    for offset in range(0, len(sources), batch_size):
        batch = [torch.tensor(encode(source, src_vocab)) for source in sources[offset:offset + batch_size]]
        src = pad_sequence(batch, batch_first=True, padding_value=PAD).to(device)
        for ids in model.generate(src, max_steps).tolist():
            hypotheses.append(decode(ids, inverse))
    # SacreBLEU expects parallel reference streams; None represents a missing reference.
    streams = [[refs[i] if i < len(refs) else None for refs in references]
               for i in range(max(map(len, references)))]
    bleu = sacrebleu.metrics.BLEU(tokenize="none", effective_order=True)
    chrf = sacrebleu.metrics.CHRF()
    return {
        "source_sentences": len(grouped),
        "bleu": metric_percent(bleu.corpus_score(hypotheses, streams).score),
        "chrf": metric_percent(chrf.corpus_score(hypotheses, streams).score),
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
        "examples": [{"source": " ".join(source), "hypothesis": hypothesis, "references": refs}
                     for source, hypothesis, refs in list(zip(sources, hypotheses, references))[:10]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--data", type=Path, default=root / "data" / "eng-fra-v2.txt")
    parser.add_argument("--output", type=Path, default=root / "model" / "batched_best.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=30)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden, args.max_tokens) < 1:
        parser.error("epochs, batch-size, hidden and max-tokens must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test = split_pairs(read_pairs(args.data, args.max_tokens), args.seed)
    src_vocab = vocabulary(s for s, _ in train)
    tgt_vocab = vocabulary(t for _, t in train)
    train_loader = make_loader(train, src_vocab, tgt_vocab, args.batch_size, True)
    val_loader = make_loader(val, src_vocab, tgt_vocab, args.batch_size)
    model = Translator(len(src_vocab), len(tgt_vocab), args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(args.epochs):
        tr = epoch_loss(model, train_loader, device, optimizer)
        va = epoch_loss(model, val_loader, device)
        print(f"epoch={epoch + 1} train_nll={tr:.4f} val_nll={va:.4f}")
        if va < best:
            best = va
            torch.save({"state": model.state_dict(), "src_vocab": src_vocab,
                        "tgt_vocab": tgt_vocab, "hidden": args.hidden, "seed": args.seed,
                        "max_tokens": args.max_tokens}, args.output)
    model.load_state_dict(torch.load(args.output, map_location=device, weights_only=True)["state"])
    report = evaluate(model, test, src_vocab, tgt_vocab, device, args.max_tokens + 1)
    report["pair_counts"] = {"train": len(train), "validation": len(val), "test": len(test)}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
