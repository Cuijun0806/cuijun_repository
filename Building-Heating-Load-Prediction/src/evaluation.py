"""Nested cross-validation shared by the experiment entry points."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from config import DATA_PATH, FEATURES, GEOMETRY, OUTPUT_DIR
from models import make_models

RESULT_PATH = OUTPUT_DIR / "gbdt_vs_ridge.csv"


def score_models(data, models, outer_cv, inner_cv, *, group_by_shape):
    features = data[FEATURES]
    target = data["Y1"].to_numpy()
    groups = features.groupby(GEOMETRY, sort=True).ngroup().to_numpy() + 1
    split_groups = groups if group_by_shape else None
    outer_splits = list(outer_cv.split(features, target, split_groups))
    results = []

    for model_name, (pipeline, parameter_grid) in models.items():
        predictions = np.empty(len(data))
        for fold, (train, held_out) in enumerate(outer_splits, start=1):
            train_features = features.iloc[train]
            train_target = target[train]
            if parameter_grid:
                search = GridSearchCV(
                    pipeline,
                    parameter_grid,
                    scoring="neg_mean_absolute_error",
                    cv=inner_cv,
                    error_score="raise",
                )
                train_groups = split_groups[train] if group_by_shape else None
                search.fit(train_features, train_target, groups=train_groups)
                fitted = search.best_estimator_
                parameters = search.best_params_
            else:
                fitted = clone(pipeline).fit(train_features, train_target)
                parameters = fitted.get_params()

            predicted = fitted.predict(features.iloc[held_out])
            predictions[held_out] = predicted
            results.append(
                {
                    "model": model_name,
                    "fold": str(fold),
                    "held_out_shape_ids": " ".join(
                        map(str, np.unique(groups[held_out]))
                    ),
                    "n_samples": len(held_out),
                    "mae": mean_absolute_error(target[held_out], predicted),
                    "rmse": np.sqrt(mean_squared_error(target[held_out], predicted)),
                    "r2": r2_score(target[held_out], predicted),
                    "best_parameters": json.dumps(parameters, sort_keys=True),
                }
            )
            print(f"{model_name} fold {fold}: MAE {results[-1]['mae']:.4f}", flush=True)

        results.append(
            {
                "model": model_name,
                "fold": "overall",
                "held_out_shape_ids": "",
                "n_samples": len(data),
                "mae": mean_absolute_error(target, predictions),
                "rmse": np.sqrt(mean_squared_error(target, predictions)),
                "r2": r2_score(target, predictions),
                "best_parameters": "",
            }
        )

    return pd.DataFrame(results)


def evaluate(models=None, result_path=RESULT_PATH):
    if models is None:
        models = make_models()

    columns = [*FEATURES, "Y1"]
    data = pd.read_excel(DATA_PATH, usecols=columns).dropna(how="all")
    scores = score_models(
        data,
        models,
        GroupKFold(n_splits=6),
        GroupKFold(n_splits=5),
        group_by_shape=True,
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(result_path, index=False, float_format="%.8f")
    overall = scores.loc[scores["fold"] == "overall", ["model", "mae", "rmse", "r2"]]
    print(overall.to_string(index=False))
    print(f"Saved {result_path}")
