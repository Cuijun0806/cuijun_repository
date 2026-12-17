import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold
from threadpoolctl import threadpool_limits

from config import MLP_MAX_ITER, OUTPUT_DIR, RANDOM_SEED
from evaluation import score_models
from models import make_comparison_models
from preprocess_data import PROCESSED_PATH


METRICS = ["mae", "rmse", "r2"]


def make_cv_models():
    models = make_comparison_models()
    models["mlp_compact"][0].set_params(
        transformedtargetregressor__regressor__max_iter=MLP_MAX_ITER
    )
    models["random_forest"] = (
        RandomForestRegressor(n_estimators=300, random_state=RANDOM_SEED, n_jobs=1),
        {},
    )
    return models


def write_results(fold_results):
    overall = fold_results.loc[fold_results["fold"].eq("overall")].set_index("model")
    random_overall = overall.loc[overall["cv_strategy"].eq("row_random_10")]
    grouped_overall = overall.loc[overall["cv_strategy"].eq("shape_grouped_6")]
    comparison = pd.DataFrame(index=grouped_overall.index)
    for metric in METRICS:
        comparison[f"{metric}_shape_grouped_6"] = grouped_overall[metric]
        comparison[f"{metric}_row_random_10"] = random_overall[metric]
        comparison[f"{metric}_delta_random_minus_grouped"] = (
            random_overall[metric] - grouped_overall[metric]
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(
        OUTPUT_DIR / "cv_strategy_fold_results.csv", index=False, float_format="%.8f"
    )
    comparison.to_csv(OUTPUT_DIR / "cv_strategy_comparison.csv", float_format="%.8f")
    print(comparison.round(4).to_string())


def compare_strategies():
    data = pd.read_csv(PROCESSED_PATH)
    models = make_cv_models()
    print("Row-random 10-fold", flush=True)
    random_scores = score_models(
        data,
        models,
        KFold(n_splits=10, shuffle=True, random_state=RANDOM_SEED),
        KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED),
        group_by_shape=False,
    )
    print("Building-shape grouped 6-fold", flush=True)
    grouped_scores = score_models(
        data,
        models,
        GroupKFold(n_splits=6),
        GroupKFold(n_splits=5),
        group_by_shape=True,
    )
    fold_results = pd.concat(
        [
            random_scores.assign(cv_strategy="row_random_10"),
            grouped_scores.assign(cv_strategy="shape_grouped_6"),
        ],
        ignore_index=True,
    )
    write_results(fold_results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        compare_strategies()
