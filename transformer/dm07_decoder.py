'''
实现transformer模型的解码器
'''
from dm06_decoder_layer import *

#todo1: 定义类，实现解码器
class Decoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)
        # 最后做一个层归一化
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """ 前向传播 """
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)

#todo2: 测试解码器
def use_decoder():
    """ 测试解码器 """
    # 创建编码器层和编码器，产生 encoder_output
    encoder_layer = EncoderLayer(
                        d_model=512,
                        self_attn=MultiHeadAttention(512, 8),
                        feed_forward=FeedForward(512, 2048),
                        dropout=0.1
                        )
    encoder = Encoder(encoder_layer, N=1)

    x = use_position()
    encoder_output = encoder(x)

    # 创建解码器层
    decoder_layer = DecoderLayer(
                        d_model=512,
                        self_attn=MultiHeadAttention(512, 8),
                        src_attn=MultiHeadAttention(512, 8),
                        feed_forward=FeedForward(512, 2048),
                        dropout=0.1
                        )
    decoder = Decoder(decoder_layer, N=1)

    
    src_mask = torch.zeros(x.size(1), x.size(1))
    tgt_mask = torch.zeros(x.size(1), x.size(1))
    result = decoder(x, encoder_output, src_mask, tgt_mask)
    print(result.shape)

if __name__ == "__main__":
    use_decoder()   