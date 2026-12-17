"""Shared paths, feature definitions and reproducible experiment settings."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "raw" / "ENB2012_data.xlsx"
OUTPUT_DIR = PROJECT_DIR / "outputs"
RANDOM_SEED = 42
MLP_MAX_ITER = 3000
GEOMETRY = ["X1", "X2", "X3", "X4", "X5"]
NUMERIC = [*GEOMETRY, "X7"]
CATEGORICAL = ["X6", "X8"]
FEATURES = [f"X{i}" for i in range(1, 9)]
