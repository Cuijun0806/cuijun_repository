# English–French Translation | 英法机器翻译

Measured smoke results and attention/no-attention commands are in the
[experiment protocol](docs/experiment-protocol.md). Full training is deferred;
the tiny smoke run is not a trained translation benchmark.

## Revised experiment (recommended)

The new entry point is `src/batched_translation.py`. It retains the GRU encoder–decoder idea but implements batched training, packed source sequences, masked Bahdanau-style additive attention and a padding-aware loss.

From this project directory:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python src/batched_translation.py --epochs 5 --batch-size 32 --seed 42
```

- Unicode normalization preserves French accents; tokenization and sequence length limits are explicit.
- Identical normalized sentence pairs are deduplicated. Splitting is by unique normalized English source, so alternative translations of the same sentence never cross train/validation/test partitions. The approximate group ratio is 80/10/10.
- Source and target vocabularies are fitted on training data only; PAD, BOS, EOS and UNK have distinct indices.
- Training uses teacher forcing, gradient clipping and token-normalized cross-entropy with PAD excluded. Validation uses teacher-forced NLL for checkpoint selection; final evaluation uses autoregressive greedy decoding on held-out sources.
- Corpus BLEU and chrF are reported on normalized/tokenized text, including multiple references and metric signatures. These scores are not directly comparable with raw-text official translation benchmarks.
- A new checkpoint `model/batched_best.pt` is saved with vocabulary and architecture metadata. It is incompatible with the legacy weights; retraining is necessary. Seeds improve repeatability but do not guarantee bitwise-identical GPU results.

No revised real-data metrics are available until training is rerun. Exact-source grouping does not eliminate all paraphrase or corpus-level duplicates. Dataset origin and redistribution rights still need verification.

## Historical implementation (preserved)

The following original documentation and figures describe the earlier single-example training version in `src/english2french.py`. They are retained for learning history, not as evidence of independent test performance.


本项目使用 **PyTorch** 实现了一个基于 **Seq2Seq（编码器-解码器）框架** 的英文翻译法文的机器翻译模型，并引入了**注意力机制（Attention）** 与 **Teacher Forcing** 技巧。代码结构清晰、注释详细，适合作为 NLP 序列到序列任务的入门学习案例。

---

## 一、项目简介

- **任务**：将英文句子翻译为法文句子
- **框架**：Seq2Seq（Encoder-Decoder）
- **编码器**：基于 GRU 的 `EncoderRNN`
- **解码器**：
  - 版本一：`DecoderRNN`（无注意力机制）
  - 版本二：`AttnDecoderRNN`（加性注意力机制，本项目实际使用）
- **训练技巧**：Teacher Forcing（教师强制）
- **支持设备**：自动检测 GPU / CPU

---

## 二、目录结构

```
英译法案例/
├── data/
│   └── eng-fra-v2.txt          # 英法平行语料（英文\t法文）
├── img/
│   └── seq2seq_loss.png        # 训练损失曲线
├── model/
│   ├── encoder_rnn_epoch{1..5}.pth      # 各轮训练后的编码器权重
│   └── attn_decoder_rnn_epoch{1..5}.pth # 各轮训练后的注意力解码器权重
├── src/
│   ├── english2french.py           # 主程序（数据处理、模型构建、训练、评估）
└── README.md                   # 本文档
```

---

## 三、核心原理

### 1. Seq2Seq 编码器-解码器框架

Seq2Seq 由两部分组成：

- **编码器（Encoder）**：读取输入英文句子，将其编码为一个上下文向量（隐藏状态），用于概括整个输入序列的信息。
- **解码器（Decoder）**：根据编码器的输出，逐步生成目标法文句子。

本项目采用**乘法思想**（即序列到序列的映射）完成翻译，代码注释中也提到"乘法思想和加法思想"，用于理解编码器输出与解码器输入之间的交互方式。

### 2. 注意力机制（加性注意力）

在 `AttnDecoderRNN` 中实现了**加性注意力**：

1. 将当前解码输入 `embedded`（Query）与上一时刻隐藏状态 `hidden`（Key）拼接；
2. 通过线性层 `attn` 计算注意力得分；
3. 经过 `softmax` 归一化得到注意力权重；
4. 用权重对编码器输出序列（Value）加权求和，得到注意力上下文向量；
5. 将上下文向量与输入拼接融合后，送入 GRU 解码。

注意力机制使模型在生成每个目标词时能够"聚焦"到输入序列中相关的部分，显著提升长句翻译质量。

### 3. Teacher Forcing（教师强制）

训练时，以概率 `teacher_forcing_ratio`（默认 0.5）决定：

- **使用教师强制**：将上一时间步的**真实标签**作为下一时间步的输入；
- **不使用教师强制**：将模型上一时间步的**预测结果**作为下一时间步的输入（自回归）。

**优点**：训练更快、更稳定，模型能学到更复杂的翻译规则。
**缺点**：存在 **Exposure Bias（暴露偏差）**，即训练与推理条件不一致，可能导致真实推理时表现下降。

---

## 四、数据说明

- **数据文件**：`data/eng-fra-v2.txt`
- **格式**：每行一个英法句对，用制表符 `\t` 分隔，例如：

```
i m ok .	je vais bien .
i m sad .	je suis triste .
```

- **预处理**（`normalize_string`）：
  1. 转为小写并去除首尾空格；
  2. 在 `.!?` 标点前后添加空格；
  3. 仅保留字母和标点，其余字符替换为空格；
  4. 过滤掉长度超过 `MAX_LENGTH`（10）的句子对。

- **特殊 Token**：
  - `SOS_TOKEN = 0`：开始符号
  - `EOS_TOKEN = 1`：结束符号
  - `PAD_TOKEN = 2`：填充符号

---

## 五、环境依赖

- Python 3.x
- PyTorch
- Matplotlib
- tqdm

安装依赖：

```bash
pip install torch matplotlib tqdm
```

---

## 六、代码流程说明

主程序 `english2french.py` 按以下步骤组织：

| 步骤 | 内容 | 对应函数/类 |
|------|------|-------------|
| step1 | 导包 + 工具函数 | 顶部 import |
| step2 | 数据预处理 | `normalize_string`、`my_getdata`、`MyDataset`、`get_dataloader` |
| step3 | 构建 GRU 编码器与解码器 | `EncoderRNN`、`DecoderRNN`、`AttnDecoderRNN` |
| step4 | 构建模型并训练 | `train_iters`（单批次训练）、`train_seq2seq`（多轮训练） |
| step5 | 构建评估函数并测试 + 注意力分析 | `evaluate_seq2seq`、`test_evaluate_seq2seq` |

### 1. 模型结构

- **编码器 `EncoderRNN`**
  - 输入维度：英文词汇表大小
  - 隐藏维度：256
  - 结构：`Embedding → GRU`

- **注意力解码器 `AttnDecoderRNN`**
  - 输出维度：法文词汇表大小
  - 隐藏维度：256
  - 结构：`Embedding → Dropout → Attention → GRU → Linear → LogSoftmax`

### 2. 训练参数

```python
my_lr = 1e-4                # 学习率
epoches = 5                 # 训练轮数
teacher_forcing_ratio = 0.5 # 教师强制比例
print_interval_num = 1000   # 每 1000 个批次打印一次损失
plot_interval_num = 100     # 每 100 个批次记录一次损失用于绘图
```

- 优化器：`Adam`
- 损失函数：`NLLLoss`（配合 `LogSoftmax` 使用）
- 每轮训练结束后保存模型权重到 `model/` 目录。

---

## 七、使用方法

### 1. 测试模型各模块

在 `english2french.py` 的 `__main__` 中调用 `test_all()`，可测试字符串规范化、数据处理、数据加载器、编码器、解码器等模块。

### 2. 训练模型

在 `__main__` 中调用 `train_seq2seq()`：

```python
plot_loss_list = train_seq2seq()
```

训练结束后会在 `img/seq2seq_loss.png` 保存损失曲线，并在 `model/` 目录保存各轮权重。

### 3. 预测 / 评估模型

在 `__main__` 中调用 `test_evaluate_seq2seq()`（默认已启用），加载 `epoch5` 的权重并对三条样例进行翻译：

```python
test_evaluate_seq2seq()
```

评估样例：

| 输入（英文） | 真实（法文） |
|--------------|--------------|
| i m impressed with your french . | je suis impressionné par votre français . |
| i m more than a friend . | je suis plus qu'un ami . |
| he is capable of doing it . | il est capable de le faire . |

---

## 八、结果展示

训练过程中绘制的损失曲线如下（保存在 `img/seq2seq_loss.png`）：

![Seq2Seq Loss](img/seq2seq_loss.png)

---

## 九、辅助文件说明

- **`view.py`**：独立演示脚本，用于说明 PyTorch 中 `view()` 改变张量形状（不改变数据）的用法，包括：
  - `view(row, col)`：按行列重塑
  - `view(1, -1)`、`view(-1)`、`view(1, -1)` 等自动推导维度写法
  - 该脚本帮助理解主程序中 `y.view(1)`、`input_y.view(1,-1)` 等形状变换的含义。

---

## 十、扩展方向

1. **GPU 加速**：代码已支持自动选择 GPU（`torch.device("cuda" if ...)`），在 CUDA 环境下可直接加速训练。
2. **Teacher Forcing 比例调度**：可尝试随训练轮数逐步降低 `teacher_forcing_ratio`，缓解暴露偏差。
3. **更复杂的注意力**：可替换为乘性注意力（Luong Attention）或 Transformer 的多头注意力。
4. **束搜索（Beam Search）**：在推理阶段使用束搜索替代贪心解码，提升翻译质量。
5. **增大数据与模型规模**：扩展词汇表、增加 GRU 层数或替换为 LSTM / Transformer。
