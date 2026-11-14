'''
实现transformer模型的编码器
'''
from dm04_encoder_layer import *

#todo1: 定义类，实现编码器
class Encoder(nn.Module):
    def __init__(self, layer, N):
        '''
        初始化参数 ：
        layer: 编码器层模块
        N: 编码器层数
        '''
        super().__init__()
        self.layers = clones(layer, N)
        # 最后做一个层归一化
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, mask=None):
        """ 前向传播 """
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

#todo2: 测试编码器
def use_encoder():
    """ 测试编码器 """
    # 测试编码器层

    encoder_layer = EncoderLayer(
                        d_model=512, 
                        self_attn=MultiHeadAttention(512, 8), 
                        feed_forward=FeedForward(512, 2048), 
                        dropout=0.1
                        )
    encoder = Encoder(encoder_layer, 6)
    x = use_position()
    mask = torch.zeros(8, 4, 4)
    result = encoder(x, mask)
    print(result.shape)

if __name__ == "__main__":
    use_encoder()
