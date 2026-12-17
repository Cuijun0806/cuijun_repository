'''
Transformer模型完整训练流程
'''
import torch
import torch.nn as nn
import torch.optim as optim
import copy
import math
from dm09_transformer import *

def subsequent_mask(seq_len):
    """生成因果掩码（下三角矩阵），防止解码器看到未来信息"""
    attn_shape = (1, seq_len, seq_len)
    return torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8) == 0

class NoamOpt:
    """Noam学习率调度器（论文原始方案）"""
    def __init__(self, model_size, factor, warmup_steps, optimizer):
        self.model_size = model_size
        self.factor = factor
        self.warmup_steps = warmup_steps
        self.optimizer = optimizer
        self._step = 0
        self._rate = 0

    def step(self):
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        if step is None:
            step = self._step
        return self.factor * (self.model_size ** (-0.5) *
               min(step ** (-0.5), step * self.warmup_steps ** (-1.5)))

    def zero_grad(self):
        self.optimizer.zero_grad()

class LabelSmoothing(nn.Module):
    """标签平滑损失函数"""
    def __init__(self, vocab_size, padding_idx=0, smoothing=0.0):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.vocab_size = vocab_size

    def forward(self, pred, target):
        pred = pred.contiguous().view(-1, pred.size(-1))
        target = target.contiguous().view(-1)
        true_dist = pred.detach().clone()
        true_dist.fill_(self.smoothing / (self.vocab_size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        true_dist[target == self.padding_idx] = 0.0
        return self.criterion(pred, true_dist)

def greedy_decode(model, src, src_mask, max_len, start_symbol):
    """贪心解码：逐词生成目标序列"""
    memory = model.encode(src, src_mask)
    batch_size = src.size(0)
    ys = torch.ones(batch_size, 1).fill_(start_symbol).type_as(src)

    for i in range(max_len - 1):
        tgt_mask = subsequent_mask(ys.size(1)).type_as(src)
        out = model.decode(ys, memory, src_mask, tgt_mask)
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=-1)
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)
    return ys

def data_gen(vocab_size, batch_size, n_batches, max_seq_len=10):
    """Synthetic copy task: the target is the source, preceded by BOS=1."""
    for i in range(n_batches):
        seq_len = torch.randint(3, max_seq_len + 1, (1,)).item()
        src = torch.randint(2, vocab_size, (batch_size, seq_len))
        tgt = torch.cat([torch.ones(batch_size, 1, dtype=torch.long), src], dim=1)
        tgt_y = tgt[:, 1:]          # 目标输出（右移一位）
        tgt_input = tgt[:, :-1]     # 解码器输入
        yield src, tgt_input, tgt_y

def build_transformer(src_vocab_size=1000, tgt_vocab_size=1000,
                      d_model=512, head=8, d_ff=2048, N=6, dropout=0.1):
    """构建完整的Transformer模型"""
    c = copy.deepcopy

    source_embed = Embedding(src_vocab_size, d_model)
    source_position = PositionalEncoding(d_model, dropout)
    self_attn_encoder = MultiHeadAttention(d_model, head, dropout)
    ff_encoder = FeedForward(d_model, d_ff, dropout)
    encoder_layer = EncoderLayer(d_model, self_attn_encoder, ff_encoder, dropout)
    encoder = Encoder(encoder_layer, N)

    target_embed = Embedding(tgt_vocab_size, d_model)
    target_position = c(source_position)
    self_attn_decoder = c(self_attn_encoder)
    src_attn_decoder = c(self_attn_encoder)
    ff_decoder = c(ff_encoder)
    decoder_layer = DecoderLayer(d_model, self_attn_decoder,
                                 src_attn_decoder, ff_decoder, dropout)
    decoder = Decoder(decoder_layer, N)

    generator = Generator(d_model, tgt_vocab_size)

    model = EncoderDecoder(
        nn.Sequential(source_embed, source_position),
        encoder,
        nn.Sequential(target_embed, target_position),
        decoder,
        generator
    )
    return model

def train():
    """完整训练流程"""
    print('=' * 60)
    print('          Transformer 模型训练流程')
    print('=' * 60)

    torch.manual_seed(42)
    # ------------------ 超参数 ------------------
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    d_model = 512
    head = 8
    d_ff = 2048
    N = 2
    dropout = 0.1
    batch_size = 32
    n_batches = 100
    epochs = 20
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'\n超参数配置:')
    print(f'  词表大小: {src_vocab_size}')
    print(f'  d_model: {d_model}, head: {head}, d_ff: {d_ff}')
    print(f'  编码器/解码器层数: {N}')
    print(f'  Batch Size: {batch_size}, Epochs: {epochs}')
    print(f'  设备: {device}')

    # ------------------ 1. 构建模型 ------------------
    print(f'\n[1] 构建 Transformer 模型 ...')
    model = build_transformer(src_vocab_size, tgt_vocab_size,
                              d_model, head, d_ff, N, dropout).to(device)
    print(f'  模型参数量: {sum(p.numel() for p in model.parameters()):,}')

    # ------------------ 2. 损失函数 & 优化器 ------------------
    print(f'\n[2] 配置损失函数和优化器 ...')
    criterion = LabelSmoothing(tgt_vocab_size, padding_idx=0, smoothing=0.1)
    optimizer = NoamOpt(d_model, factor=1, warmup_steps=400,
                        optimizer=optim.Adam(model.parameters(), lr=0,
                                             betas=(0.9, 0.98), eps=1e-9))

    # ------------------ 3. 训练循环 ------------------
    print(f'\n[3] 开始训练 ...')
    print('-' * 60)
    model.train()

    for epoch in range(epochs):
        print(f'\n===== Epoch {epoch + 1}/{epochs} =====')
        epoch_loss = 0
        epoch_tokens = 0
        data_iter = data_gen(src_vocab_size, batch_size, n_batches)

        for i, (src, tgt_input, tgt_y) in enumerate(data_iter):
            src = src.to(device)
            tgt_input = tgt_input.to(device)
            tgt_y = tgt_y.to(device)

            # 构造掩码
            src_mask = (src != 0).unsqueeze(-2)
            tgt_mask = subsequent_mask(tgt_input.size(-1)).to(device)
            tgt_mask = tgt_mask & (tgt_input != 0).unsqueeze(-2)

            # 前向传播
            out = model(src, tgt_input, src_mask, tgt_mask)

            # 计算损失
            ntokens = (tgt_y != 0).data.sum().item()
            raw_loss = criterion(out, tgt_y)
            loss = raw_loss / ntokens

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += raw_loss.item()
            epoch_tokens += ntokens

            if i % 20 == 0:
                print(f'  Batch {i:3d}/{n_batches} | '
                      f'Loss: {loss.item():.3f} | '
                      f'LR: {optimizer._rate:.6f}')

        avg_loss = epoch_loss / epoch_tokens
        exp_loss = math.exp(min(avg_loss, 10))
        print(f'  >>> Epoch {epoch + 1} 完成 | '
              f'平均Loss: {avg_loss:.3f} | exp(smoothed KL): {exp_loss:.2f}')

    # ------------------ 4. 保存模型 ------------------
    print(f'\n[4] 保存模型 ...')
    save_path = 'transformer_model.pth'
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.optimizer.state_dict(),
    }, save_path)
    print(f'  模型已保存到: {save_path}')

    # ------------------ 5. 测试推理 ------------------
    print(f'\n[5] 测试推理（贪心解码）...')
    model.eval()
    test_src = torch.randint(2, src_vocab_size, (2, 8)).to(device)
    test_src_mask = (test_src != 0).unsqueeze(-2)
    with torch.no_grad():
        result = greedy_decode(model, test_src, test_src_mask,
                               max_len=test_src.size(1) + 1, start_symbol=1)
        print(f'  输入形状: {test_src.shape}')
        print(f'  输出形状: {result.shape}')
        print(f'  输入序列:  {test_src[0].tolist()}')
        print(f'  输出序列:  {result[0].tolist()}')
        print(f'  Copy token accuracy (2 examples): {(result[:, 1:] == test_src).float().mean().item():.4f}')

    print(f'\n{"=" * 60}')
    print(f'           训练完成!')
    print(f'{"=" * 60}')

if __name__ == '__main__':
    train()