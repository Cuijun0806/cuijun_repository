import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import feature_engineering
from src.predict import pred_feature_extract

LOGGER = logging.getLogger(__name__)


def test_training_prediction_schema_and_lag_values_agree():
    times = pd.date_range("2025-01-01", periods=30, freq="h")
    data = pd.DataFrame({
        "time": times.strftime("%Y-%m-%d %H:%M:%S"),
        "power_load": range(30),
    })
    engineered, columns = feature_engineering(data, LOGGER)
    last = engineered.iloc[-1]
    past = data.iloc[:-1].set_index("time")["power_load"].to_dict()
    actual, prediction_columns = pred_feature_extract(past, data.iloc[-1]["time"], LOGGER)
    assert len(columns) == 40
    assert columns == prediction_columns
    assert last[columns].astype(float).tolist() == actual.iloc[0].astype(float).tolist()
    assert last[columns[-4:]].tolist() == [28, 27, 26, 5]


def test_gap_does_not_become_a_false_one_hour_lag():
    times = pd.date_range("2025-01-01", periods=31, freq="h")
    data = pd.DataFrame({
        "time": times.strftime("%Y-%m-%d %H:%M:%S"),
        "power_load": range(31),
    }).drop(index=28)
    engineered, _ = feature_engineering(data, LOGGER)
    assert times[29].strftime("%Y-%m-%d %H:%M:%S") not in set(engineered["time"])


def test_missing_history_is_not_silently_replaced():
    actual, columns = pred_feature_extract({}, "2025-01-02 00:00:00", LOGGER)
    assert actual[columns[-4:]].isna().all().all()
