import torch
import torch.nn as nn
import math
from torch.autograd import Variable
import numpy as np
import matplotlib.pyplot as plt
import copy 
from dm01_input import *

# todo1: 测试上三角矩阵
def dm01_test_triu():
    """ 测试上三角矩阵 """
    arr = [
        [1,1,1,1,1],
        [2,2,2,2,2],
        [3,3,3,3,3],
        [4,4,4,4,4],
        [5,5,5,5,5]
    ]
    print(np.triu(arr, k=1))
    print("-"*30)
    print(np.triu(arr, k=2))
    print("-"*30)
    print(np.triu(arr, k=0))
    print("-"*30)
    print(np.triu(arr, k=-1))
    print("-"*30)

# todo2: 测试下三角矩阵
def dm02_test_tril():
    """ 测试下三角矩阵 """
    arr = [
        [1,1,1,1,1],
        [2,2,2,2,2],
        [3,3,3,3,3],
        [4,4,4,4,4],
        [5,5,5,5,5]
    ]
    print(np.tril(arr, k=1))
    print("-"*30)
    print(np.tril(arr, k=2))
    print("-"*30)
    print(np.tril(arr, k=0))
    print("-"*30)
    print(np.tril(arr, k=-1))
    print("-"*30)

# todo3: 测试掩码矩阵
def dm03_test_mask():
    """ 测试掩码矩阵 """
    plt.figure(figsize=(5, 5))
    plt.imshow(np.triu(np.ones((5, 5)), k=1))
    plt.show()

# todo4: 定义函数，进行注意力的计算
def dm04_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
        dropout: nn.Module = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    注意力机制：
        公式：softmax(Q*K^T / √d_k) * V
    """
    d_k = query.size(-1)  # 查询向量的维度

    #1，计算原始注意力分数：Q*K^T / √d_k
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # print(scores)

    #2， 应用掩码：softmax后被掩码的位置，注意力权重接近0
    if mask is not None:
        mask = mask.to(device=scores.device, dtype=torch.bool)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

    #3， 计算注意力权重：softmax(Q*K^T / √d_k)
    attention_weights = torch.softmax(scores, dim=-1)

    # Fully masked rows have zero attention, not a uniform distribution.
    if mask is not None:
        attention_weights = attention_weights.masked_fill(~mask, 0.0)

    weights = dropout(attention_weights) if dropout is not None else attention_weights
    output = torch.matmul(weights, value)
    return output, attention_weights

# todo5: 测试注意力机制
def dm05_test_attention():
    """ 测试注意力机制 """
    #1, 测试位置编码
    position_x = use_position()     # (2, 5, 512)
    #2, 定义查询、键、值
    query = key = value = position_x
    #3, 测试注意力机制（无mask）
    output, attention_weights = dm04_attention(query, key, value)
    # print('output:', output.shape)
    # print('attention_weights:', attention_weights.shape)
    #4, 测试掩码矩阵（seq_len=4 的注意力掩码）
    mask = torch.triu(torch.ones(4, 4), diagonal=1)    # 上三角为0的下三角掩码
    # print('mask:', mask)
    output2, attention_weights2 = dm04_attention(query, key, value, mask==0)
    # print('output2:', output2.shape)
    # print('attention_weights2:', attention_weights2.shape)

# todo6: 定义一个克隆函数，实现克隆指定的模块N次，返回一个包含N个模块的列表
def clones(module,N):
    '''
    克隆指定的模块N次，返回一个包含N个模块的列表，深拷贝，每个模块都是独立的，互不干扰。
    '''
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

# todo7：定义类，实现多头注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, head, dropout=0.1):
        super().__init__()

        assert embed_dim % head == 0   #只有当embed_dim能被head整除时，才成立，继续执行，否则报错
        self.head = head
        self.d_k = embed_dim // head
        self.dropout = nn.Dropout(dropout)

        # 定义4个线性层，分别用于查询、键、值和输出
        self.linears = clones(nn.Linear(embed_dim, embed_dim), 4)

        #随机失活层
        self.dropout = nn.Dropout(p=dropout)

        #保存注意力权重，用于可视化
        self.attention_weights = None

    def forward(self, query, key, value, mask=None):
        """
        前向传播
        """
        #判断是否要掩码，QKV的形状为(batch_size, seq_len, embed_dim)
        #mask的形状为(batch_size, seq_len, seq_len)
        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.ndim == 3:
                mask = mask.unsqueeze(1)
            elif mask.ndim != 4:
                raise ValueError('mask must have 2, 3 or 4 dimensions')

        #获取batch_size
        self.batch_size = query.size(0)
        #将QKV进行头分割
        #view作用：将QKV的形状从(batch_size, seq_len, embed_dim)转换为(batch_size, seq_len, head, d_k)
        query,key,value = [
            model(x).view(self.batch_size,-1,self.head,self.d_k).transpose(1,2) 
            for model,x in zip(self.linears,(query, key, value))
        ]

        #计算注意力机制
        x,self.attention_weights = dm04_attention(query,key,value,mask,self.dropout)

        #将注意力输出重新拼接
        x = x.transpose(1,2).contiguous().view(self.batch_size, -1, self.head * self.d_k)
        
        #应用线性层
        x = self.linears[3](x)
        return x
        
# todo8: 测试多头注意力机制
def use_mutihead():
    my_attention = MultiHeadAttention(512, 8)

    position_x = use_position()

    query = key = value = position_x

    mask = torch.ones(4, 4, dtype=torch.bool)

    result = my_attention(query, key, value, mask)

    # print(result.shape)

    return result
    
# todo9: 前馈全连接层
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        """ 前向传播 """
        x = self.w1(x)
        #激活（ReLU：负值为0，正值保持，增加非线性功能）+失活（dropout）
        x = self.dropout(torch.relu(x))
        x = self.w2(x)
        return x

# todo10: 测试前馈全连接层
def use_ff():
    my_ff = FeedForward(512, 2048)
    x = use_mutihead()
    result = my_ff(x)
    # print(result.shape)
    return result

# todo11:规范化层
class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.batch_size = 0
        self.eps = eps
        self.a = nn.Parameter(torch.ones(d_model))  # 可训练参数，用于缩放
        self.b = nn.Parameter(torch.zeros(d_model))  # 可训练参数，用于偏移

    def forward(self, x):
        """ 前向传播 """
        #计算最后一维度的均值和方差，保持维度不变
        x_mean = x.mean(dim=-1, keepdim=True) 
        x_var = x.var(dim=-1, keepdim=True, unbiased=False)
        self.batch_size = x.size(0)
        x = x - x_mean
        x = x / torch.sqrt(x_var + self.eps)
        x = self.a * x + self.b
        return x

# todo12: 测试规范化层
def use_layer_norm():
    ff_x = use_ff()
    my_layer_norm = LayerNorm(512)
    result = my_layer_norm(ff_x)
    # print(result.shape)
    return result

if __name__ == '__main__':
    # dm01_test_triu()
    # dm02_test_tril()
    # dm03_test_mask()
    # dm05_test_attention()
    # use_mutihead()
    # use_ff()
    use_layer_norm()