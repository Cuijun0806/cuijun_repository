import logging
import sys
from pathlib import Path

import pandas as pd
import pytest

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


def test_noncanonical_dates_are_sorted_chronologically():
    times = pd.date_range('2025-01-01', periods=250, freq='h')
    data = pd.DataFrame({'time': [f'{t.year}/{t.month}/{t.day} {t.hour}:00' for t in times],
                         'power_load': range(len(times))}).sample(frac=1, random_state=1)
    frame, columns = feature_engineering(data, LOGGER)
    assert pd.to_datetime(frame.time).is_monotonic_increasing
    assert frame.iloc[-1][columns[-4:]].tolist() == [248, 247, 246, 225]


def test_duplicate_instants_with_different_formats_are_rejected():
    data = pd.DataFrame({'time': ['2025/1/1 0:00', '2025-01-01 00:00:00'],
                         'power_load': [1, 2]})
    with pytest.raises(ValueError, match='Duplicate timestamps'):
        feature_engineering(data, LOGGER)


def test_prediction_accepts_timestamp_and_noncanonical_date():
    times = pd.date_range('2025-01-01', periods=30, freq='h')
    history = dict(zip(times.strftime('%Y-%m-%d %H:%M:%S'), range(30)))
    expected, _ = pred_feature_extract(history, '2025-01-02 05:00:00', LOGGER)
    for instant in [times[-1], '2025/1/2 5:00']:
        actual, _ = pred_feature_extract(history, instant, LOGGER)
        pd.testing.assert_frame_equal(actual, expected)
