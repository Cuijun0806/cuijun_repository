'''
实现transformer模型的解码器层
'''
from dm05_encoder import *

#todo1: 定义类，实现解码器层
class DecoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, src_attn, feed_forward, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        #定义子层连接结构
        self.sublayer = clones(SublayerConnection(d_model, dropout), 3)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """ 
        前向传播 参数
        x: 解码器输入
        encoder_output: 编码器输出
        src_mask: 源掩码
        tgt_mask: 目标掩码
        """
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, encoder_output, encoder_output, src_mask))
        x = self.sublayer[2](x, lambda x: self.feed_forward(x))
        return x

#todo2: 测试解码器层
def use_decoder_layer():
    """ 测试解码器层 """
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

    
    src_mask = torch.zeros(x.size(1), x.size(1))
    tgt_mask = torch.zeros(x.size(1), x.size(1))
    result = decoder_layer(x, encoder_output, src_mask, tgt_mask)
    print(result.shape)

if __name__ == "__main__":
    use_decoder_layer()