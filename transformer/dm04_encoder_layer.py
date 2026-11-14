'''
实现transformer模型的编码器层
    编码器流程：
        词向量->位置编码->多头注意力机制->add+norm->前馈全连接层->add+norm->...
'''
from dm01_input import *
from dm02_encoder_element import *
from dm03_encoder_sublayer import *
from dm04_encoder_layer import *

#todo1: 定义类，实现编码器层
class EncoderLayer(nn.Module):
    """ 
    演示Transformer模型的编码器层:
        编码器层：
            1. 多头注意力机制
            2. 前馈全连接层
            3. 层归一化
            4. 层归一化
    """
    def __init__(self, d_model, self_attn, feed_forward, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        #克隆子层
        self.sublayer = clones(SublayerConnection(d_model, dropout), 2)

    def forward(self, x, mask=None):
        """ 前向传播 """
        # 多头注意力机制
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        # 前馈全连接层
        x = self.sublayer[1](x, lambda x: self.feed_forward(x))
        return x

#todo2: 测试编码器层
def use_encoder_layer():
    """ 测试前向传播，返回编码器层输出 """
    d_model, head, dropout = 512, 8, 0.1
    # 定义多头注意力机制
    self_attn = MultiHeadAttention(d_model, head)
    # 定义前馈全连接层
    feed_forward = FeedForward(d_model, 2048)
    # 定义编码器层
    encoder_layer = EncoderLayer(d_model, self_attn, feed_forward, dropout)

    # 生成测试输入: (batch=2, seq_len=4)
    x = use_position()
    mask = torch.zeros(8, 4, 4)

    result = encoder_layer(x, mask)
    print(result.shape)

if __name__ == '__main__':
    use_encoder_layer()