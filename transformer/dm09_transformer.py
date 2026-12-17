'''
实现transformer模型的完整版本
'''
#导包
from dm08_output import *

#todo1: 定义类，实现transformer模型
class EncoderDecoder(nn.Module):
    #1，初始化transformer模型的组件
    def __init__(self, source_embed, encoder, target_embed, decoder, generator):
        '''
        初始化transformer模型的组件：
        source_embed: 输入序列的嵌入层
        encoder: 编码器
        target_embed: 目标序列的嵌入层
        decoder: 解码器
        generator: 输出层
        '''
        super().__init__()
        self.source_embed = source_embed
        self.encoder = encoder
        self.target_embed = target_embed
        self.decoder = decoder
        self.generator = generator

    #2，前向传播
    def forward(self, src_x, tgt_y, src_mask, tgt_mask):
        '''
        前向传播参数:
        src_x: 输入序列
        tgt_y: 目标序列
        src_mask: 输入序列的掩码
        tgt_mask: 目标序列的掩码
        '''
        encoder_result = self.encode(src_x, src_mask)
        decoder_result = self.decode(tgt_y, encoder_result, src_mask, tgt_mask)
        output = self.generator(decoder_result)
        return output

    #3，得到编码器输出
    def encode(self, src_x, src_mask):
        """
        返回编码器输出结果
        """
        embed_x = self.source_embed(src_x)
        return self.encoder(embed_x, src_mask)

    #4，得到解码器输出
    def decode(self, tgt_y, encoder_result, src_mask, tgt_mask):
        """
        返回解码器输出结果
        """
        embed_y = self.target_embed(tgt_y)
        return self.decoder(embed_y, encoder_result, src_mask, tgt_mask)

#todo2: 测试transformer模型
def use_transformer():
    """ 测试transformer模型 """

    #1,定义深拷贝工具
    c = copy.deepcopy

    #-------------------------一,编码器层-------------------------
    #1,词嵌入层
    source_embed = Embedding(1000, 512)
    #2,位置编码层
    source_position = PositionalEncoding(512, 0.1)
    #3,多头注意力机制
    self_attn_encoder = MultiHeadAttention(512, 8)
    #4,前馈神经网络
    ff_encoder = FeedForward(512, 2048)
    #5,dropout层,用于防止过拟合
    dropout_encoder = 0.2
    #7,单个编码器层实例化
    my_encoder_layer = EncoderLayer(
                        d_model=512,
                        self_attn=self_attn_encoder,
                        feed_forward=ff_encoder,
                        dropout=dropout_encoder
                        )
    #8,编码器实例化
    my_encoder = Encoder(my_encoder_layer, N=6)  

    
    #-------------------------二,解码器层-------------------------
    #1,词嵌入层
    target_embed = c(source_embed)
    #2,位置编码层
    target_position = c(source_position)
    #3,多头注意力机制
    self_attn_decoder = c(self_attn_encoder) #解码器自注意力机制
    src_attn = c(self_attn_encoder) #解码器源注意力机制
    #4,前馈神经网络
    ff_decoder = c(ff_encoder)
    #5,dropout层,用于防止过拟合
    dropout_decoder = 0.2
    #6,单个解码器层实例化
    my_decoder_layer = DecoderLayer(
                        d_model=512,
                        self_attn=self_attn_decoder,
                        src_attn=src_attn,
                        feed_forward=ff_decoder,
                        dropout=dropout_decoder
                        )
    #7,解码器实例化
    my_decoder = Decoder(my_decoder_layer, N=6)  


    #--------------------------三,输出层--------------------------
    #1,输出层实例化
    generator = Generator(d_model= 512, vocab_size= 1000)


    #------------------------四,组装完整的transformer模型----------
    #1,初始化transformer模型
    transformer = EncoderDecoder(
                    nn.Sequential(source_embed, source_position), 
                    my_encoder, 
                    nn.Sequential(target_embed, target_position), 
                    my_decoder, 
                    generator
                    )
    
    #2,打印transformer模型
    # print(transformer)


    #------------------------五,测试transformer模型------------------------
    #1,构建测试输入数据 -> 源序列，两个句子，四个词
    src_x = torch.LongTensor([[1, 2, 3, 4], [5, 6, 7, 8]])

    #2,构建测试目标数据 -> 目标序列，两个句子，四个词
    tgt_y = torch.LongTensor([[9, 10, 11, 12], [13, 14, 15, 16]])

    #3,构建输入序列掩码 -> 两个句子，每个句子的掩码，用于填充padding
    src_mask = (src_x != 0).unsqueeze(-2)

    #4,构建目标序列掩码 -> 两个句子，每个句子的掩码，用于填充padding
    tgt_mask = torch.ones(tgt_y.size(1), tgt_y.size(1), dtype=torch.bool).tril()

    #5,前向传播
    output = transformer(src_x, tgt_y, src_mask, tgt_mask)
    print(output.shape)

if __name__ == '__main__':
    use_transformer()
    
