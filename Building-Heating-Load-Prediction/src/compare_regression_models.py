"""Compare Ridge, GBDT and compact MLP with nested building-shape folds."""

from threadpoolctl import threadpool_limits

from config import OUTPUT_DIR
from evaluation import evaluate
from models import MLP_HIDDEN_LAYERS, make_comparison_models, make_mlp

__all__ = ["MLP_HIDDEN_LAYERS", "make_comparison_models", "make_mlp"]

RESULT_PATH = OUTPUT_DIR / "regression_model_comparison_optimized.csv"


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate(make_comparison_models(), RESULT_PATH)
