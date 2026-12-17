"""Chronological, rolling one-hour-ahead load benchmark (no test-set tuning)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import feature_engineering


def read_observations(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    if not {"time", "power_load"}.issubset(data.columns):
        raise ValueError("CSV needs time and power_load")
    data = data[["time", "power_load"]].copy()
    data["time"] = pd.to_datetime(data["time"], format="mixed", errors="raise")
    data["power_load"] = pd.to_numeric(data["power_load"], errors="raise")
    if data.isna().any().any() or not np.isfinite(data.power_load).all():
        raise ValueError("Observations must have finite values and valid timestamps")
    if data.time.duplicated().any():
        raise ValueError("Duplicate timestamps in input file")
    return data.sort_values("time").reset_index(drop=True)


def prepare_partitions(train: pd.DataFrame, test: pd.DataFrame):
    """Verify overlap, reserve strictly later test times and build past-only lags."""
    overlap = train.merge(test, on="time", suffixes=("_train", "_test"))
    if len(overlap) and not np.array_equal(overlap.power_load_train, overlap.power_load_test):
        raise ValueError("Conflicting load values at overlapping timestamps")
    future = test.loc[test.time > train.time.max()].copy()
    if future.empty:
        raise ValueError("Test needs observations strictly after the training interval")
    combined = pd.concat([train, future], ignore_index=True)
    features, columns = feature_engineering(combined, logging.getLogger(__name__))
    times = pd.to_datetime(features.time)
    train_features = features.loc[times <= train.time.max()].reset_index(drop=True)
    test_features = features.loc[times > train.time.max()].reset_index(drop=True)
    if test_features.empty:
        raise ValueError("No complete test rows after timestamp-lag filtering")
    audit = {"overlap_rows_excluded": len(overlap),
             "train_raw_rows": len(train), "test_raw_rows": len(test),
             "train_valid_rows": len(train_features), "test_valid_rows": len(test_features),
             "future_test_rows": len(future),
             "test_coverage": len(test_features) / len(future),
             "train_start": str(train.time.min()), "train_end": str(train.time.max()),
             "test_start": str(future.time.min()), "test_end": str(future.time.max())}
    return train_features, test_features, columns, audit


def regression_metrics(actual, prediction) -> dict:
    actual, prediction = np.asarray(actual, dtype=float), np.asarray(prediction, dtype=float)
    if actual.shape != prediction.shape or not len(actual):
        raise ValueError("Predictions must match a non-empty target")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require finite predictions and targets")
    nonzero = np.abs(actual) > 1e-8
    return {"mae": float(mean_absolute_error(actual, prediction)),
            "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
            "mape_percent": float(np.mean(np.abs((actual[nonzero] - prediction[nonzero]) /
                                                   actual[nonzero])) * 100) if nonzero.any() else None,
            "mape_valid_rows": int(nonzero.sum()), "r2": float(r2_score(actual, prediction))}


def models(seed: int):
    from lightgbm import LGBMRegressor
    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "xgboost": XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1,
                                random_state=seed, n_jobs=2),
        "lightgbm": LGBMRegressor(n_estimators=100, max_depth=5, num_leaves=31,
                                  learning_rate=0.1, random_state=seed, n_jobs=2,
                                  verbosity=-1),
    }


def fit_predict(name, model, train, test, columns):
    if name == "persistence_1h":
        return test[columns[-4]].to_numpy(), 0.0
    if name == "persistence_24h":
        return test[columns[-1]].to_numpy(), 0.0
    start = time.perf_counter()
    model.fit(train[columns], train.power_load)
    return model.predict(test[columns]), time.perf_counter() - start


def run(train_path: Path, test_path: Path, output: Path, seed: int = 42, folds: int = 3):
    start = time.perf_counter()
    train, test, columns, audit = prepare_partitions(
        read_observations(train_path), read_observations(test_path))
    split = list(TimeSeriesSplit(n_splits=folds).split(train))
    cv_rows = []
    fold_audit = []
    for fold, (tr, va) in enumerate(split, 1):
        earlier, later = train.iloc[tr], train.iloc[va]
        assert earlier.time.max() < later.time.min()
        fold_audit.append({"fold": fold, "train_rows": len(tr), "validation_rows": len(va),
                           "train_end": earlier.time.max(), "validation_start": later.time.min(),
                           "validation_end": later.time.max()})
        for name, estimator in {**models(seed), "persistence_1h": None,
                                "persistence_24h": None}.items():
            prediction, seconds = fit_predict(name, estimator, earlier, later, columns)
            cv_rows.append({"fold": fold, "model": name, "fit_predict_seconds": seconds,
                            **regression_metrics(later.power_load, prediction)})
    cv = pd.DataFrame(cv_rows)
    # Model recommendation is fixed using development CV only, before any test results.
    selected = cv.groupby("model").rmse.mean().idxmin()
    test_rows, predictions = [], pd.DataFrame({"time": test.time, "actual": test.power_load})
    fitted = models(seed)
    for name, estimator in {**fitted, "persistence_1h": None, "persistence_24h": None}.items():
        prediction, seconds = fit_predict(name, estimator, train, test, columns)
        predictions[name] = prediction
        test_rows.append({"model": name, "fit_predict_seconds": seconds,
                          **regression_metrics(test.power_load, prediction)})
    # Ablations are evaluated only on development CV, keeping August out of feature selection.
    subsets = {"full": columns, "calendar_only": columns[:-4],
               "lags_only": columns[-4:], "without_24h": columns[:-1],
               "without_short_lags": columns[:-4] + columns[-1:]}
    ablations = []
    for feature_set, subset in subsets.items():
        for fold, (tr, va) in enumerate(split, 1):
            estimator = models(seed)["xgboost"]
            prediction, seconds = fit_predict("xgboost", estimator, train.iloc[tr], train.iloc[va], subset)
            ablations.append({"feature_set": feature_set, "features": len(subset), "fold": fold,
                              "fit_predict_seconds": seconds,
                              **regression_metrics(train.iloc[va].power_load, prediction)})
    output.mkdir(parents=True, exist_ok=True)
    cv.to_csv(output / "rolling_cv.csv", index=False)
    pd.DataFrame(test_rows).to_csv(output / "test_metrics.csv", index=False)
    pd.DataFrame(ablations).to_csv(output / "ablation_cv.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    versions = {p: importlib.metadata.version(p) for p in
                ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "matplotlib"]}
    manifest = {"protocol": "rolling one-hour-ahead; prior observed test targets become available",
                "selection": "fixed hyperparameters; recommendation by development mean CV RMSE",
                "selected_by_cv": selected, "seed": seed, "folds": fold_audit,
                "data_audit": audit, "feature_columns": columns,
                "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [train_path, test_path]},
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [Path(__file__), ROOT / "src/train.py"]},
                "models": {name: {k: v for k, v in model.get_params().items()
                                   if isinstance(v, (str, int, float, bool, type(None)))}
                           for name, model in fitted.items()},
                "versions": versions, "python": platform.python_version(),
                "git_revision": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "seconds": time.perf_counter() - start,
                "limitations": ["Data provenance/license not yet documented",
                                "One external month; no uncertainty intervals",
                                "Not a fixed-origin or day-ahead forecast"]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    # New models are local artifacts, not replacements for historical checkpoints.
    import joblib
    joblib.dump({"models": fitted, "features": columns, "manifest": manifest}, output / "models.joblib")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for name in ["actual", "xgboost", "persistence_1h"]:
        axes[0].plot(pd.to_datetime(predictions.time.iloc[:168]), predictions[name].iloc[:168], label=name)
    axes[0].set_title("First held-out week: rolling one-hour-ahead")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=25)
    pd.DataFrame(test_rows).set_index("model").rmse.plot.bar(ax=axes[1], rot=25)
    axes[1].set_title("August holdout RMSE (lower is better)")
    fig.tight_layout(); fig.savefig(output / "comparison.png", dpi=150); plt.close(fig)
    print(json.dumps({"audit": audit, "selected_by_cv": selected, "test_metrics": test_rows,
                      "seconds": manifest["seconds"]}, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "data/test.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=3)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("folds must be at least two")
    run(args.train, args.test, args.output, args.seed, args.folds)


if __name__ == "__main__":
    main()
