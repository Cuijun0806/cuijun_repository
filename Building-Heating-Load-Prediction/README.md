# 建筑供暖负荷预测

《大数据应用》课程论文回归第 17 题。根据建筑几何与设计参数预测供暖负荷（Heating Load）。

## 数据集

- 数据集为 UCI Energy Efficiency，由 Athanasios Tsanas 和 Angeliki Xifara 发布，采用 CC BY 4.0 许可。[UCI 数据集主页](https://archive.ics.uci.edu/dataset/242/energy%2Befficiency)
- 原始工作簿位于 [data/raw/ENB2012_data.xlsx](data/raw/ENB2012_data.xlsx)。论文可注明以下地址。[UCI 原始工作簿下载](https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx) · [UCI 官方 ZIP 下载](https://archive.ics.uci.edu/static/public/242/energy%2Befficiency.zip)
- 工作簿包含 768 条模拟记录。输入字段为 `X1` 至 `X8`，本题的目标字段为供暖负荷 `Y1`。原始表同时保留制冷负荷 `Y2`，训练时使用 `X1` 至 `X8` 作为特征。
- 引用格式为 Tsanas, A., & Xifara, A. (2012). *Energy Efficiency* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C51307](https://doi.org/10.24432/C51307)

同一建筑形态对应多条模拟记录。代码用 `X1` 至 `X5` 的几何组合识别 12 种建筑形态，比较随机十折与建筑形态分组六折两种嵌套交叉验证方案。两种方案内层均为五折，以 MAE 选参。标准化、多项式特征和类别编码均在训练折内拟合；MLP 的目标标准化同样只使用训练折。

## 安装与运行

建议使用独立环境。当前验证环境为 Python 3.13.9，依赖版本见 `requirements.txt`。以下命令在本项目目录执行；从整个作品集仓库开始时，先进入 `Building-Heating-Load-Prediction/`。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src/preprocess_data.py
.venv\Scripts\python src/compare_random_cv.py
```

在已有 Python 环境中，也可直接执行 `python -m pip install -r requirements.txt` 和 `python src/<脚本名>.py`。

| 脚本 | 实验与输出（位于 `outputs/`） |
| --- | --- |
| `preprocess_data.py` | 检查缺失、非数值、非有限值及物理约束；生成清洗 CSV 和 `data_cleaning_summary.json` |
| `compare_random_cv.py` | Ridge、GBDT、MLP 随机十折；`random_10fold_results.csv` |
| `compare_gbdt_ridge.py` | Ridge、GBDT 按形态分组六折；`gbdt_vs_ridge.csv` |
| `compare_regression_models.py` | Ridge、GBDT、MLP 按形态分组六折；`regression_model_comparison_optimized.csv` |
| `compare_cv_strategies.py` | 两种划分策略，额外加入随机森林；`cv_strategy_fold_results.csv`、`cv_strategy_comparison.csv` |

随机十折和策略对比读取清洗 CSV，先运行预处理。两个分组六折入口保留原实验流程，直接读取原始工作簿；当前 768 条记录全部通过清洗，输入一致。预处理中的 IQR 标记只用于诊断，不删除有效模拟记录。实验使用随机种子 42，数值计算线程限制为 1。完整嵌套选参需要一定时间，运行脚本会覆盖其对应 CSV。

## 现有结果与解释

下表摘自已保存的 `outputs/cv_strategy_comparison.csv`，展示全部折外预测合并后的 MAE；并非每折 MAE 的简单平均。

| 模型 | 随机十折 MAE | 按建筑形态分组六折 MAE |
| --- | ---: | ---: |
| 二次多项式 Ridge | 0.7225 | 3.2523 |
| GBDT | 0.3054 | 4.3294 |
| 紧凑 MLP | 0.4004 | 3.1982 |
| 随机森林 | 0.3097 | 4.0985 |

随机划分允许同一建筑形态同时出现在训练与测试折中；分组划分评估对未见建筑形态的泛化。因此两种方案回答不同的问题，随机十折指标不能直接解释为新建筑形态上的性能。CSV 同时保存逐折指标、选参结果和整体指标。当前论文采用随机十折主实验，并讨论分组结果。

MLP 隐藏层为 `(8, 4)`，特征和目标分别标准化。随机十折与策略对比将最大迭代次数设为 3000，独立分组模型对比保留 1500。`regression_model_comparison.csv` 是历史结果，当前分组入口输出带 `_optimized` 的文件；早期 `gbdt_vs_ridge.csv` 未包含 R²，重跑当前代码会补充该列。

## 验证

```powershell
python -m unittest discover -s tests -v
```

测试覆盖清洗结果一致性、异常记录处理、内外层分组隔离、三种模型拟合预测，以及 Ridge 六折嵌套评估与已有指标的一致性。完整 GBDT/MLP 网格实验的历史 CSV 予以保留，测试不会覆盖实验文件。

## 代码组织

- `src/config.py`：项目路径、特征列和公共实验设置。
- `src/models.py`：Ridge、GBDT、MLP 管线及参数网格。
- `src/evaluation.py`：嵌套交叉验证、折外预测汇总与结果导出。
- `src/compare_*.py`：各实验的命令行入口，原入口名称保持可用。
- `tests/`：基于标准库 `unittest` 的验证。

`.paper_build/`、`.vscode/`、虚拟环境、缓存和本地发布暂存目录已通过 `.gitignore` 排除。`report/` 保存论文交付件，`outputs/` 保存既有结果与图件。论文排版用的本地中间脚本不属于模型实验复现流程。

## 项目目录

| 路径 | 用途 |
| --- | --- |
| `data/raw/` | UCI 原始数据 |
| `docs/` | [课程论文任务书](docs/2026大数据应用-课程论文任务书.pdf) |
| `src/` | 数据处理和建模代码 |
| `outputs/` | 实验指标、表格与图件 |
| `report/` | 论文草稿与最终稿 |
