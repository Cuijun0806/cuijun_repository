import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "load_benchmark", Path(__file__).resolve().parents[1] / "scripts/benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_overlap_is_audited_and_lags_use_past_test_observations():
    times = pd.date_range('2025-01-01', periods=100, freq='h')
    all_data = pd.DataFrame({'time': times, 'power_load': np.arange(100, dtype=float)})
    train, test, columns, audit = benchmark.prepare_partitions(all_data.iloc[:72], all_data.iloc[48:])
    assert audit['overlap_rows_excluded'] == 24
    assert audit['future_test_rows'] == 28
    assert train.time.max() < test.time.min()
    assert test.iloc[1][columns[-4]] == 72
    assert audit['test_coverage'] == 1


def test_conflicting_overlap_is_rejected():
    times = pd.date_range('2025-01-01', periods=100, freq='h')
    data = pd.DataFrame({'time': times, 'power_load': np.arange(100, dtype=float)})
    test = data.iloc[48:].copy()
    test.loc[48, 'power_load'] = -1
    with pytest.raises(ValueError, match='Conflicting'):
        benchmark.prepare_partitions(data.iloc[:72], test)


def test_mape_excludes_and_reports_zero_denominators():
    metrics = benchmark.regression_metrics([0, 2, 4], [1, 1, 4])
    assert metrics['mape_percent'] == 25
    assert metrics['mape_valid_rows'] == 2
    with pytest.raises(ValueError, match='finite'):
        benchmark.regression_metrics([1, 2], [np.nan, 1])
