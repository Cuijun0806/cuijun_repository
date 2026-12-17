"""Model pipelines and parameter grids used by the comparison scripts."""

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from config import CATEGORICAL, NUMERIC, RANDOM_SEED

MLP_HIDDEN_LAYERS = (8, 4)


def make_models():
    ridge_features = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(
                    PolynomialFeatures(degree=2, include_bias=False), StandardScaler()
                ),
                NUMERIC,
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    gbdt_features = ColumnTransformer(
        [
            ("numeric", "passthrough", NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )

    return {
        "ridge_degree_2": (
            make_pipeline(ridge_features, Ridge()),
            {"ridge__alpha": np.logspace(-4, 4, 17)},
        ),
        "gbdt_original": (
            make_pipeline(
                gbdt_features,
                GradientBoostingRegressor(random_state=RANDOM_SEED, min_samples_leaf=5),
            ),
            {
                "gradientboostingregressor__max_depth": [1, 2, 3],
                "gradientboostingregressor__n_estimators": [100, 200],
                "gradientboostingregressor__learning_rate": [0.05, 0.1],
            },
        ),
    }


def make_mlp():
    features = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ]
    )
    # The target scaler is fitted on the training subset of each fit.
    # TransformedTargetRegressor returns predictions in the original target scale.
    regressor = TransformedTargetRegressor(
        regressor=MLPRegressor(
            hidden_layer_sizes=MLP_HIDDEN_LAYERS,
            activation="tanh",
            solver="lbfgs",
            max_iter=1500,
            random_state=RANDOM_SEED,
        ),
        transformer=StandardScaler(),
    )
    return make_pipeline(features, regressor)


def make_comparison_models():
    models = make_models()
    models["mlp_compact"] = (
        make_mlp(),
        {
            "transformedtargetregressor__regressor__alpha": [
                1.0,
                10.0,
                50.0,
                100.0,
                200.0,
            ],
            "transformedtargetregressor__regressor__activation": ["tanh", "relu"],
        },
    )
    return models
