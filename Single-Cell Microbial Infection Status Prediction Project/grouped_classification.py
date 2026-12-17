"""Leakage-aware FASTQ read classification; group labels come from a user manifest."""
import argparse
import csv
import gzip
import json
import math
from itertools import islice, product
from pathlib import Path

import numpy as np
from Bio import SeqIO
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract_features(sequence: str, k: int = 3) -> np.ndarray:
    """69 features for k=3; non-ACGT symbols count in length but not base counts."""
    if k < 1:
        raise ValueError("k must be positive")
    sequence = sequence.upper()
    bases = "ATCG"
    kmers = {"".join(p): i for i, p in enumerate(product(bases, repeat=k))}
    counts = np.zeros(len(kmers), dtype=float)
    for i in range(max(0, len(sequence) - k + 1)):
        idx = kmers.get(sequence[i:i + k])
        if idx is not None:
            counts[idx] += 1
    composition = np.array([sequence.count(b) for b in bases], dtype=float)
    composition /= max(1, len(sequence))
    counts /= max(1, len(sequence) - k + 1)
    return np.r_[composition[2] + composition[3], composition, counts]


def load_manifest(manifest: Path, max_reads: int = 1000):
    """CSV columns: path, sample_id, label. Paths are relative to the manifest."""
    if max_reads < 1:
        raise ValueError("max_reads must be positive")
    xs, ys, groups = [], [], []
    seen_paths, group_labels = set(), {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "sample_id", "label"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest needs path, sample_id, label columns")
        for row in reader:
            group = row["sample_id"].strip()
            label = int(row["label"])
            path = (manifest.parent / row["path"]).resolve()
            if not group or label not in (0, 1):
                raise ValueError("Each sample needs an ID and binary label")
            if path in seen_paths:
                raise ValueError("Duplicate FASTQ path in manifest")
            seen_paths.add(path)
            if group_labels.setdefault(group, label) != label:
                raise ValueError("Conflicting labels within a sample ID")
            opener = gzip.open if path.suffix.lower() == ".gz" else open
            count = 0
            with opener(path, "rt", encoding="ascii") as reads:
                for record in islice(SeqIO.parse(reads, "fastq"), max_reads):
                    xs.append(extract_features(str(record.seq)))
                    ys.append(label)
                    groups.append(group)
                    count += 1
            if not count:
                raise ValueError(f"No FASTQ reads in {path.name}")
    if not xs:
        raise ValueError("Manifest has no reads")
    return np.stack(xs), np.asarray(ys), np.asarray(groups)


def group_holdout(y, groups, test_fraction=0.2, seed=42):
    """Split independent biological groups, stratified by their binary labels."""
    y, groups = np.asarray(y), np.asarray(groups)
    if len(y) != len(groups) or not 0 < test_fraction < 1:
        raise ValueError("Invalid labels, groups or test fraction")
    labels = {}
    for group in np.unique(groups):
        values = np.unique(y[groups == group])
        if len(values) != 1 or values[0] not in (0, 1):
            raise ValueError("Each group must have one binary label")
        labels[group] = values[0]
    rng = np.random.default_rng(seed)
    held_out = []
    for label in (0, 1):
        candidates = sorted(g for g, v in labels.items() if v == label)
        if len(candidates) < 2:
            raise ValueError("Need at least two independent groups per class")
        count = min(len(candidates) - 1, max(1, math.ceil(len(candidates) * test_fraction)))
        held_out.extend(rng.permutation(candidates)[:count])
    test = np.isin(groups, held_out)
    return np.flatnonzero(~test), np.flatnonzero(test)


def metrics(y, probability):
    prediction = np.asarray(probability) >= 0.5
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
    }


def aggregate_groups(y, probability, groups):
    """Average held-out read probabilities within each sample; no test fitting."""
    labels, scores = [], []
    y, probability, groups = map(np.asarray, (y, probability, groups))
    for group in np.unique(groups):
        mask = groups == group
        values = np.unique(y[mask])
        if len(values) != 1:
            raise ValueError("Conflicting sample labels")
        labels.append(values[0])
        scores.append(probability[mask].mean())
    return np.asarray(labels), np.asarray(scores)


def evaluate(X, y, groups, test_fraction=0.2, seed=42):
    train, test = group_holdout(y, groups, test_fraction, seed)
    models = {
        "prior": DummyClassifier(strategy="prior"),
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=seed, n_jobs=-1),
    }
    report = {
        "train_reads": len(train), "test_reads": len(test),
        "train_groups": len(np.unique(groups[train])),
        "test_groups": len(np.unique(groups[test])),
        "seed": seed, "models": {},
    }
    for name, model in models.items():
        model.fit(X[train], y[train])
        probabilities = model.predict_proba(X[test])[:, 1]
        sy, sp = aggregate_groups(y[test], probabilities, groups[test])
        report["models"][name] = {
            "read_level": metrics(y[test], probabilities),
            "sample_level": metrics(sy, sp),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--max-reads", type=int, default=1000)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    X, y, groups = load_manifest(args.manifest, args.max_reads)
    print(json.dumps(evaluate(X, y, groups, args.test_fraction, args.seed), indent=2))


if __name__ == "__main__":
    main()
