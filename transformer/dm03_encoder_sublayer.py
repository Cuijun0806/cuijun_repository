'''
演示编码器子层代码实现

子层1：多头注意力机制+残差连接+层规范化

子层2：前馈全连接层+残差连接+层规范化
'''
#导包
from dm02_encoder_element import *
from dm01_input import *

#todo1：初始化子层连接结构
class SublayerConnection(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, sublayer):
        """ 
        前向传播 
        :param x: 输入张量
        :param sublayer: 子层函数
        :return: 输出张量
        """
        # Pre-norm: normalize the input to the sublayer, preserving an identity
        # residual path. The 2017 paper uses post-norm instead; see README.
        return x + self.dropout(sublayer(self.norm(x)))

#todo2：测试子层连接
def use_sublayer_connection():
    # 定义位置编码
    x = use_position()
    # 定义子层连接
    my_sublayer_connection = SublayerConnection(512)
    # 定义子层函数
    # #方式1
    # def sublayer(x):
    #     """ 子层函数：多头注意力机制 """
    #     multi_attn = MultiHeadAttention(512, 8)
    #     return multi_attn(x, x, x)

    # result_multi= my_sublayer_connection(x, sublayer)

    #方式2:使用lambda表达式定义子层函数
    result_multi = my_sublayer_connection(x, lambda x: MultiHeadAttention(512, 8)(x, x, x))

    result_ffn = my_sublayer_connection(result_multi, lambda x: FeedForward(512, 2048)(x))

    print(result_multi.shape, result_ffn.shape)

if __name__ == '__main__':
    use_sublayer_connection()
