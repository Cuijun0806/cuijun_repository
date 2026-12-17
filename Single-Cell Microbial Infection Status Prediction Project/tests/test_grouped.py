import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grouped_classification import extract_features, group_holdout, aggregate_groups, evaluate, load_manifest


def test_kmer_features():
    features = extract_features("ATCG")
    assert features.shape == (69,)
    np.testing.assert_allclose(features[:5], [0.5, 0.25, 0.25, 0.25, 0.25])
    assert features[5:].sum() == 1.0


def test_group_holdout_is_disjoint_and_reproducible():
    groups = np.repeat(["a", "b", "c", "d", "e", "f"], 3)
    y = np.repeat([0, 0, 0, 1, 1, 1], 3)
    tr, te = group_holdout(y, groups)
    assert set(groups[tr]).isdisjoint(groups[te])
    assert set(y[tr]) == set(y[te]) == {0, 1}
    np.testing.assert_array_equal(te, group_holdout(y, groups)[1])


def test_reject_conflicting_group_labels():
    with pytest.raises(ValueError):
        group_holdout([0, 1], ["same", "same"])


def test_group_probability_aggregation():
    labels, scores = aggregate_groups([0, 0, 1], [0.1, 0.3, 0.8], ["a", "a", "b"])
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_allclose(scores, [0.2, 0.8])


def test_manifest_and_models(tmp_path):
    rows = ["path,sample_id,label"]
    for i in range(4):
        seq = "AAAA" if i < 2 else "CCCC"
        path = tmp_path / f"{i}.fastq"
        path.write_text(f"@read\n{seq}\n+\nIIII\n", encoding="ascii")
        rows.append(f"{path.name},g{i},{int(i >= 2)}")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("\n".join(rows), encoding="utf-8")
    X, y, groups = load_manifest(manifest)
    report = evaluate(X, y, groups)
    assert report["train_groups"] == report["test_groups"] == 2
    assert set(report["models"]) == {"prior", "logistic_regression", "random_forest"}
    assert all(0 <= m["sample_level"]["roc_auc"] <= 1 for m in report["models"].values())
