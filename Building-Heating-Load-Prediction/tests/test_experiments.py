"""Check cleaning, grouped evaluation and compatibility with saved results."""

import contextlib
import io
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import DATA_PATH, FEATURES, GEOMETRY, OUTPUT_DIR
from evaluation import score_models
from models import make_comparison_models, make_models
from preprocess_data import MODEL_COLUMNS, PROCESSED_PATH, clean_data


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_excel(DATA_PATH, usecols=MODEL_COLUMNS)
        cls.clean, cls.summary = clean_data(cls.raw)

    def test_cleaning_matches_published_data(self):
        self.assertEqual(self.summary["retained_rows"], 768)
        self.assertEqual(self.summary["building_shapes"], 12)
        self.assertEqual(self.summary["removed_rows"], 0)
        pd.testing.assert_frame_equal(self.clean, pd.read_csv(PROCESSED_PATH))

    def test_cleaning_rejects_invalid_records(self):
        bad = pd.concat([self.raw.iloc[[0]]] * 4, ignore_index=True)
        bad.loc[0, "X1"] = np.nan
        bad.loc[1, "X2"] = np.inf
        bad.loc[2, "X6"] = 99
        cleaned, summary = clean_data(pd.concat([self.raw, bad], ignore_index=True))
        self.assertEqual(len(cleaned), 769)
        self.assertEqual(summary["removed_missing"], 1)
        self.assertEqual(summary["removed_nonnumeric_or_nonfinite"], 1)
        self.assertEqual(summary["removed_invalid"], 1)

    def test_nested_group_folds_keep_shapes_separate(self):
        groups = self.clean.groupby(GEOMETRY, sort=True).ngroup().to_numpy()
        for train, test in GroupKFold(6).split(self.clean, groups=groups):
            self.assertTrue(set(groups[train]).isdisjoint(groups[test]))
            for inner_train, validation in GroupKFold(5).split(
                self.clean.iloc[train], groups=groups[train]
            ):
                self.assertTrue(
                    set(groups[train][inner_train]).isdisjoint(
                        groups[train][validation]
                    )
                )

    def test_refactored_ridge_reproduces_saved_grouped_results(self):
        model = {"ridge_degree_2": make_models()["ridge_degree_2"]}
        with contextlib.redirect_stdout(io.StringIO()), threadpool_limits(limits=1):
            scores = score_models(
                self.clean, model, GroupKFold(6), GroupKFold(5), group_by_shape=True
            )
        saved = pd.read_csv(OUTPUT_DIR / "regression_model_comparison_optimized.csv")
        saved = saved.loc[saved["model"].eq("ridge_degree_2")]
        np.testing.assert_allclose(
            scores[["mae", "rmse", "r2"]],
            saved[["mae", "rmse", "r2"]],
            rtol=0,
            atol=1e-7,
        )

    def test_each_pipeline_fits_and_predicts(self):
        with threadpool_limits(limits=1):
            for name, (model, _) in make_comparison_models().items():
                with self.subTest(model=name):
                    model.fit(self.clean[FEATURES], self.clean["Y1"])
                    self.assertTrue(
                        np.isfinite(model.predict(self.clean[FEATURES])).all()
                    )


if __name__ == "__main__":
    unittest.main()
