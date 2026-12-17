# Power Load Forecasting | 电力负荷单步预测

基于历史电力负荷及日历特征的 XGBoost 回归实验。任务是在预测时点 t 之前的观测值已知的条件下预测 t 时刻负荷；不是提前一次性预测整个未来区间。

## Structure

- data/: training and test CSV files (time, power_load)
- src/train.py: exploratory plots, feature engineering, chronological evaluation and model export
- src/predict.py: rolling one-step prediction using strictly earlier observations
- utils/: data preprocessing and logging
- fig/, log/, model/: historical artifacts or newly generated outputs

## Reproduce

From this project directory:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python src/train.py
python src/predict.py
```

The prediction script currently evaluates dates at or after 2015-08-01, as in the original project. Inspect the data range before changing it. Retrain before prediction; only load trusted joblib files.

## Features and evaluation

40 features: 24 hour indicators, 12 month indicators, and actual timestamp lags of 1, 2, 3 and 24 hours. Missing lag rows are excluded and prediction coverage is reported. Training uses the earliest 80% of valid rows and validation uses the final 20%. Baselines are 1-hour and 24-hour persistence. MAE, RMSE, MSE and MAPE are reported; MAPE can be unstable when actual load approaches zero.

This is a rolling one-step protocol: preceding validation/test observations become available before each subsequent forecast. It must not be interpreted as a fixed-origin multi-step forecast. For hyperparameter tuning, use time-ordered cross-validation within the training partition, and reserve an untouched later test set.

## Results and limitations

The original 2026-05-31 log records MAE 64.5572 under the original implementation. That number does not measure the revised code and should not be cited as its performance. Fresh experiments and checks for overlap between the training and test CSV time ranges are required before reporting results.

## Verified benchmark (2026-12-17)

```bash
python -m pip install -r PowerPredict_project/requirements-experiments.txt
python PowerPredict_project/scripts/benchmark.py --output results/load-benchmark
```

The input train CSV spans 2013-09-02 to 2015-07-31 (16,752 rows).
The supplied test CSV overlaps its last 24 hours; these identical observations
are explicitly audited and excluded from external evaluation. The untouched test
is 2015-08-01 through 2015-08-31: 744 valid hourly predictions, 100% coverage.
Conflicting overlapping observations cause an error instead of silent overwriting.

| Model | Test MAE | Test RMSE | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| Linear regression | 57.4704 | 94.4625 | 5.7273 | 0.7838 |
| XGBoost | 58.3860 | 95.1808 | 5.8361 | 0.7805 |
| LightGBM | 57.6527 | 94.3865 | 5.7464 | 0.7841 |
| Persistence, 1 hour | 58.9506 | 103.0624 | 6.1059 | 0.7426 |
| Persistence, 24 hours | 76.4798 | 125.3159 | 8.0038 | 0.6194 |

Fixed hyperparameters were declared before test evaluation. Three expanding
development folds select **linear regression** by mean validation RMSE (91.8003),
not LightGBM by its slightly lower test RMSE. The latter difference is not evidence
of statistical superiority from one month alone.

XGBoost feature ablation uses development folds only:

| Features | Mean validation RMSE |
|---|---:|
| Full 40 features | 106.8100 |
| Calendar only | 174.1024 |
| Lags only | 105.2832 |
| Without 24-hour lag | 110.2012 |
| Without short lags (1, 2, 3 hours) | 140.6783 |

The benchmark exports fold boundaries, configuration, dependency versions, input
SHA-256 hashes, predictions, metrics, ablations, a comparison plot and local model
artifacts. See [the checked-in summary](results/benchmark-2026-12-17/manifest.json).
Raw predictions and models stay local; historical model files are not overwritten.

### Mathematical protocol and limitations

Each prediction estimates `y_t = f(calendar_t, y_(t-1), y_(t-2), y_(t-3), y_(t-24))`.
At time `t`, previous observed test loads are available. This is a rolling **one-hour**
forecast, not a fixed-origin 744-hour forecast. The 1-hour persistence baseline is
`ŷ_t = y_(t-1)`. MAE is the mean absolute error; RMSE is the square root of mean
squared error, penalizing large misses more heavily. MAPE excludes near-zero
denominators and reports its valid row count. Dataset source, physical units,
license, weather covariates and temporal uncertainty remain unresolved.
