# Machine Learning & AI Engineering Portfolio | 算法与 AI 工程作品集

This repository collects practical implementations of statistical learning, machine learning, deep learning, NLP and optimization.

本仓库记录从统计学习、机器学习、深度学习到 Transformer 的学习与工程实践。项目代码以教学复现、实验和算法理解为主；尚未完成的实验与生产化能力不作成果声明。

## Featured projects | 代表项目

| Project | 技术与任务 | 当前范围 |
|---|---|---|
| [Building Heating Load Prediction](Building-Heating-Load-Prediction/) | UCI Energy Efficiency、Ridge / GBDT / MLP / RF、嵌套交叉验证 | 随机十折与建筑形态分组六折对比；附数据、结果与课程论文 |
| [Power Load Forecasting](PowerPredict_project/) | XGBoost / LightGBM / linear regression、时序验证、持久性基线 | 实测 3 折滚动验证、744 小时独立测试及特征消融 |
| [Transformer from Scratch](transformer/) | PyTorch、multi-head attention、pre-norm、Noam | 输出/梯度参考测试及 GPU 复制任务 smoke；正式训练暂缓 |
| [English–French Translation](english2franch/) | GRU、masked attention、teacher forcing、BLEU/chrF | 有/无注意力 GPU smoke 完成；不声明完整模型质量 |
| [Bio-sequence Classification](Single-Cell%20Microbial%20Infection%20Status%20Prediction%20Project/) | FASTQ、K-mer、group holdout、LR / RF | 分组逻辑测试通过；原始数据已删除，真实实验跳过 |
| [TSP Optimization Solver](TSP-Optimization-Solver/) | Julia、GA、permutation PSO、SA | GUI 独立核心；同预算、10 随机种子合成基准 |
| [CuiAgent design](CuiAgent/) | Agent loop、MCP、adapter、permission/context/memory | 已完成设计规格；尚未实现或评测 |

## Learning notes | 学习记录

- [Classical machine learning](learning_code/): regression, classification, clustering, model selection.
- [Deep learning](DL_learning/): tensors, autograd, ANN, CNN, RNN and optimization.
- [Natural language processing](NLP/): tokenization, Word2Vec and embeddings.
- [Java learning and Swing games](JAVA/): language basics, object-oriented examples, Gomoku and sliding puzzle.

## Getting started | 快速开始

Use a separate Python virtual environment for each project. See the project README for dependencies and commands. Run scripts from the relevant project directory unless otherwise specified. Only load serialized models from trusted sources.

## Roadmap | 后续计划

- [x] Forecasting: chronological holdout and persistence baselines implemented.
- [x] Forecasting: rerun metrics, rolling CV and feature ablation.
- [x] Transformer: masking fixes, numerical tests and learnable toy task implemented.
- [x] Transformer: run component/reference tests and independent copy smoke.
- [ ] Transformer: full learning benchmark and real sequence modeling (deferred).
- [x] Translation: held-out evaluation, padding-aware training and BLEU/chrF implemented.
- [x] Translation: smoke attention/no-attention training and held-out evaluation.
- [ ] Translation: full training and multiple-seed quality study (deferred).
- [x] Bio-sequence: group-aware evaluation and baselines implemented.
- [ ] Bio-sequence: real sample experiments (skipped by user; source data unavailable).
- [x] TSP: independent solvers, invariants, same-budget seeded comparison.
- [x] Agent engineering: [concrete architecture and evaluation design](CuiAgent/).
- [ ] Agent engineering implementation and live integration (not yet implemented).

## Verified execution | 已验证范围

All 17 original regressions pass; the expanded Python suites have **32 passing
tests**, plus **127 Julia assertions**. Load forecasting uses an untouched August
2015 test interval after excluding 24 overlapping hours. Linear regression is
selected by development CV, with test MAE 57.4704. Deep learning smoke runs verify
execution only and show low-quality outputs; they are not full-training evidence.

See [validation details](docs/VALIDATION.md), [current tasks](TASKS.md) and the
[unpublished repository split plan](docs/REPOSITORY_SPLIT.md). No new public
repository was created and no original Git history was rewritten.

## Reproducibility & responsible use

Historical logs and checkpoints are not independently verified benchmark results. New code changes require fresh experiments before updating performance claims. Check dataset/model licenses and remove personal information or secrets before redistribution. Existing Git history is retained; this portfolio reorganization does not remove already tracked files or rewrite history.
