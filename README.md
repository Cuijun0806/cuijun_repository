# Machine Learning & AI Engineering Portfolio | 算法与 AI 工程作品集

This repository collects practical implementations of statistical learning, machine learning, deep learning, NLP and optimization.

本仓库记录从统计学习、机器学习、深度学习到 Transformer 的学习与工程实践。项目代码以教学复现、实验和算法理解为主；尚未完成的实验与生产化能力不作成果声明。

## Featured projects | 代表项目

| Project | 技术与任务 | 当前范围 |
|---|---|---|
| [Power Load Forecasting](PowerPredict_project/) | XGBoost、时间特征、历史负荷、单步预测 | 训练、预测、日志及可视化；需重新评估 |
| [Transformer from Scratch](transformer/) | PyTorch、multi-head attention、encoder-decoder、Noam、label smoothing | 组件实现与合成任务演示 |
| [English–French Translation](english2franch/) | GRU、Seq2Seq、attention、teacher forcing | 新增批量训练、独立测试集及 BLEU/chrF；待运行 |
| [Bio-sequence Classification](Single-Cell%20Microbial%20Infection%20Status%20Prediction%20Project/) | FASTQ、K-mer、logistic regression、random forest | 新增样本级分组验证与基线；需真实分组数据 |
| [TSP Optimization (historical)](https://github.com/Cuijun0806/cuijun_repository/commit/eddfcd2eaf6d6698d8023d731fe0301f979e87ca) | Julia、遗传算法、粒子群、模拟退火 | 历史课程设计，未重新运行 |

## Learning notes | 学习记录

- [Classical machine learning](learning_code/): regression, classification, clustering, model selection.
- [Deep learning](DL_learning/): tensors, autograd, ANN, CNN, RNN and optimization.
- [Natural language processing](NLP/): tokenization, Word2Vec and embeddings.

## Getting started | 快速开始

Use a separate Python virtual environment for each project. See the project README for dependencies and commands. Run scripts from the relevant project directory unless otherwise specified. Only load serialized models from trusted sources.

## Roadmap | 后续计划

- [x] Forecasting: chronological holdout and persistence baselines implemented.
- [ ] Forecasting: rerun metrics, rolling CV and feature ablation.
- [x] Transformer: masking fixes, numerical tests and learnable toy task implemented.
- [ ] Transformer: run tests/training and extend to real sequence modeling.
- [x] Translation: held-out evaluation, padding-aware training and BLEU/chrF implemented.
- [ ] Translation: rerun training and report held-out metrics.
- [x] Bio-sequence: group-aware evaluation and baselines implemented.
- [ ] Bio-sequence: obtain true sample metadata and rerun experiments.
- [ ] Agent engineering: tool calling, MCP, context management and evaluation (planned, not yet implemented here).

## Reproducibility & responsible use

Historical logs and checkpoints are not independently verified benchmark results. New code changes require fresh experiments before updating performance claims. Check dataset/model licenses and remove personal information or secrets before redistribution. Existing Git history is retained; this portfolio reorganization does not remove already tracked files or rewrite history.
