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

Next: add rolling-origin CV, feature ablation, model comparisons, configurable paths/horizon, and dataset provenance/licensing.
