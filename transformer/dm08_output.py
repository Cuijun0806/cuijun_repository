'''
实现transformer模型的输出层：
    包括：线性层->softmax层
'''
from dm07_decoder import *

#todo1: 定义类，实现输出层
class Generator(nn.Module):
    def __init__(self, d_model, vocab_size):
        super(Generator, self).__init__()
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.linear(x)   #映射到词汇表大小
        x = nn.LogSoftmax(dim=-1)(x)    #输出词表中每个词的概率分布
        return x

#todo2: 测试输出层
def use_generator():
    """ 测试输出层 """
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
    decoder_result = decoder(x, encoder_output, src_mask, tgt_mask)
    # print(decoder_result.shape)
    d_model, vocab_size = 512, 1000
    generator = Generator(d_model, vocab_size)
    result = generator(decoder_result)
    print(result.shape)

if __name__ == '__main__':
    use_generator()