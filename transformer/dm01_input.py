""" 
演示Transformer模型的输入层:词嵌入和位置编码
"""

import torch
import torch.nn as nn
import math
from torch.autograd import Variable
import numpy as np
import matplotlib.pyplot as plt

# todo1: 定义类，实现输入层
class Embedding(nn.Module):
    """ 
    演示Transformer模型的词嵌入:
        词嵌入：将词汇表中的每个词映射到一个固定维度的向量空间中。
        词嵌入矩阵：将词汇表中的每个词映射到一个固定维度的向量空间中。
        词嵌入向量：将每个词映射到一个固定维度的向量。
    """
    def __init__(self, vocab_size, d_model):
        """ 
        初始化参数 ：
        vocab_size: 词汇表大小
        d_model: 词嵌入维度
        """
        super().__init__()   # 调用父类nn.Module的__init__方法，初始化模块内部状态（参数、hooks等）
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embed = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        """ 前向传播 """
        # 缩放目的：平衡梯度，防止梯度消失或爆炸问题
        x = self.embed(x) * math.sqrt(self.d_model)
        return x

# todo2: 测试
def test_embedding():
    """ 测试前向传播 """
    vocab_size, d_model = 1000, 512

    my_embed = Embedding(vocab_size, d_model)

    x = torch.tensor([
        [100, 200, 300],
        [400, 500, 600],
        [700, 800, 900],
        ])
    result = my_embed(x)  # 调用实例触发__call__方法，内部自动调用forward方法
    # print(result.shape)

# todo3: 定义类，实现位置编码
class PositionalEncoding(nn.Module):
    """ 
    演示Transformer模型的位置编码:
        位置编码：将位置信息编码到词嵌入中，使模型能够理解序列的顺序和位置关系。
        PE: 位置编码函数    pos: 位置索引    2i: 维度
        公式:  
            偶数维度：PE(pos, 2i) = sin(pos/10000^(2i/d_model))
            奇数维度：PE(pos, 2i+1) = cos(pos/10000^(2i/d_model))
        10000^(2i/d_model)：周期缩放因子，用于调整位置编码的幅度，防止梯度消失或爆炸问题。i越大，周期越长。
    """
    def __init__(self, d_model=512, dropout=0.1, max_len=60):
        """ 
        初始化参数 ：
        d_model: 词嵌入维度
        dropout:  dropout概率
        max_len: 最大序列长度
        """
        super().__init__()
        self.max_len = max_len
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)  # 位置编码张量:[60,512]
        #定义一个位置列向量
        position = torch.arange(0, max_len).unsqueeze(1)  # [60,1]
        #定义一个变化矩阵
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))  # [1,256]

        # 计算位置编码：维度自匹配
        pe[:, 0::2] = torch.sin(position * div_term)  # [60,256]
        pe[:, 1::2] = torch.cos(position * div_term[:d_model // 2])  # [60,256]

        pe = pe.unsqueeze(0)  #升维

        self.register_buffer('pe', pe) # 注册缓冲区，位置编码张量不会被梯度更新
        

    def forward(self, x):
        """ 前向传播 """
        # 加入位置编码,把词向量和位置编码相加
        if x.size(1) > self.max_len:
            raise ValueError('Sequence exceeds positional encoding capacity')
        x = x + self.pe[:, :x.size(1)].to(dtype=x.dtype)
        return self.dropout(x)

# todo4: 测试
def use_position():
    """ 测试前向传播，返回加了位置编码的张量 """
    d_model, dropout, max_len = 512, 0.1, 60
    # 创建词嵌入
    vocab_size = 1000
    embed = Embedding(vocab_size, d_model)
    my_pos = PositionalEncoding(d_model, dropout, max_len)
    # 生成测试输入: (batch=2, seq_len=4)
    x = torch.randint(0, vocab_size, (2, 4))
    # 词嵌入 + 位置编码
    result = my_pos(embed(x))
    # print(result.shape)
    return result

if __name__ == '__main__':
    test_embedding()
    use_position()
