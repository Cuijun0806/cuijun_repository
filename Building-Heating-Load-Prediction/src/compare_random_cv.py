import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from config import MLP_MAX_ITER, OUTPUT_DIR, RANDOM_SEED
from evaluation import score_models
from models import make_comparison_models
from preprocess_data import PROCESSED_PATH


RESULT_PATH = OUTPUT_DIR / "random_10fold_results.csv"


def run_random_cv():
    data = pd.read_csv(PROCESSED_PATH)
    models = make_comparison_models()
    models["mlp_compact"][0].set_params(
        transformedtargetregressor__regressor__max_iter=MLP_MAX_ITER
    )
    scores = score_models(
        data,
        models,
        KFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED),
        KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED),
        group_by_shape=False,
    )
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(RESULT_PATH, index=False, float_format="%.8f")
    print(
        scores.loc[
            scores["fold"].eq("overall"), ["model", "mae", "rmse", "r2"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run_random_cv()
