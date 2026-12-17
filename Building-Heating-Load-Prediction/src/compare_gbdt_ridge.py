"""Compare polynomial Ridge and GBDT with nested building-shape folds."""

from threadpoolctl import threadpool_limits

# Re-export the original helpers for existing local analysis scripts.
from config import CATEGORICAL, DATA_PATH, FEATURES, GEOMETRY, NUMERIC, PROJECT_DIR
from evaluation import RESULT_PATH, evaluate, score_models
from models import make_models

__all__ = [
    "CATEGORICAL",
    "DATA_PATH",
    "FEATURES",
    "GEOMETRY",
    "NUMERIC",
    "PROJECT_DIR",
    "RESULT_PATH",
    "evaluate",
    "score_models",
    "make_models",
]


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
