'''
英译法案例:
    基于seq2seq框架实现英文翻译法文，即乘法思想和加法思想
流程：
    step1:导包+工具函数
    step2:数据预处理
    step3:构建基于GRU的编码器和解码器
    step4:构建模型并训练
    step5:构建模型评估函数并测试以及注意力效果分析

扩展：
    1,设置程序在GPU上运行，提高训练速度
    2,teacher forcing：
        原理：即使上一个时间步的输出不是最优的，也使用上一时间步的真实标签作为输入用于生成下一步的输出 
        优点：可以提高模型的翻译质量，因为模型可以学习到更复杂的翻译规则。
              训练的更快，更稳定
        缺点：存在 exposure bias（暴露偏差），训练与推理条件不一致，
              模型可能在真实推理时表现下降。
'''
#导包
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import time
import random
import matplotlib.pyplot as plt
from tqdm import tqdm  # 进度条


# todo1:指定特定的token
SOS_TOKEN = 0  # 开始符号
EOS_TOKEN = 1  # 结束符号
PAD_TOKEN = 2  # 填充符号
MAX_LENGTH = 10  # 最大长度，包括标点
data_path = './data/eng-fra-v2.txt'  # 数据集路径



# todo2:环境配置
#设备选择，优先选择GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(device)
# print(torch.cuda.is_available())


# todo3:定义数据处理函数：字符串规范化
def normalize_string(s):
    '''
    字符串规范化:
        参数：s--原始字符串
        返回值：s--规范化后的字符串
    '''
    # 1.小写并去除前后空格
    s = s.lower().strip()

    # 2，在（.!?）之前，添加空格，通过正则表达式捕获替换
    #sub():参一：正则表达式模式，参二：替换字符串，参三：待处理字符串
    s = re.sub('([.!?])', r' \1 ', s)  # \1表示捕获组1，即.!?本身，并在之前添加空格

    # 3，保留字母和标点，其他字符替换为空格
    s = re.sub('[^a-zA-Z.!?]+', ' ', s)

    return s


# todo4:定义数据预处理函数
def my_getdata():
    # 1.读取数据集
    with open(data_path, 'r', encoding='utf-8') as src_f:
        lines = src_f.readlines()

        my_pairs = [[normalize_string(s) for s in line.split("\t")] for line in lines]
        # 过滤掉句子长度超过 MAX_LENGTH 的句子对（否则编码器输出序列会越界）
        my_pairs = [pair for pair in my_pairs
                    if len(pair[0].split(' ')) < MAX_LENGTH and len(pair[1].split(' ')) < MAX_LENGTH]
    my_english = [pair[0] for pair in my_pairs]
    my_french = [pair[1] for pair in my_pairs]
    # 2.初始化英语词汇表
    english_word2index = {'SOS':0, 'EOS':1}
    english_word_n = 2
    for sentence in my_english:
        for word in sentence.split(' '):
            if word not in english_word2index:
                english_word2index[word] = english_word_n
                english_word_n += 1
    english_index2word = {i:word for word, i in english_word2index.items()}

    # 3.初始化法文词汇表
    french_word2index = {'SOS':0, 'EOS':1}
    french_word_n = 2
    for sentence in my_french:
        for word in sentence.split(' '):
            if word not in french_word2index:
                french_word2index[word] = french_word_n
                french_word_n += 1
    french_index2word = {i:word for word, i in french_word2index.items()}

    return my_pairs, english_index2word, english_word_n, french_index2word, french_word_n


# todo5:定义数据集类
class MyDataset(Dataset):
    def __init__(self, pairs, english_index2word, french_index2word):
        self.pairs = pairs
        self.sample_len = len(self.pairs)
        self.english_index2word = english_index2word
        self.french_index2word = french_index2word
        self.english_word2index = {word: i for i, word in english_index2word.items()}
        self.french_word2index = {word: i for i, word in french_index2word.items()}

    def __len__(self):
        return self.sample_len

    def __getitem__(self, idx):
        # 确保索引在有效范围内
        index = min(max(idx, 0), self.sample_len-1)
        x = self.pairs[index][0]
        x = [self.english_word2index[word] for word in x.split(' ')] + [EOS_TOKEN]
        tensor_x = torch.tensor(x, dtype=torch.long, device=device)

        y = self.pairs[index][1]
        y = [self.french_word2index[word] for word in y.split(' ')] + [EOS_TOKEN]
        tensor_y = torch.tensor(y, dtype=torch.long, device=device)

        return tensor_x, tensor_y


# todo6:定义数据加载器
def get_dataloader(pairs, english_index2word, french_index2word, batch_size, shuffle=True):
    #实例化数据集对象
    my_dataset = MyDataset(pairs, english_index2word, french_index2word)
    #实例化数据加载器
    #参数：数据集对象，批量大小，是否随机打乱数据(训练时随机打乱，测试时不随机打乱)
    my_dataloader = DataLoader(my_dataset, batch_size=batch_size, shuffle=True)
    #返回数据加载器
    return my_dataloader


# todo7:构建基于GRU的编码器模型
class EncoderRNN(nn.Module):
    # 1.初始化模型参数
    def __init__(self, input_size, hidden_size):
        super(EncoderRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(input_size, hidden_size)
        # GRU层
        # 参数：输入维度，隐藏维度，是否将批次维度作为第一个维度
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)

    # 2.前向传播
    def forward(self, input, hidden):
        '''
        前向传播:
            参数：input--输入序列，hidden--初始隐藏状态
            返回值：output--编码后的输出序列，hidden--最终隐藏状态
        原理：
            1.将输入序列转换为嵌入表示
            2.通过GRU层进行编码
            3.返回编码后的输出序列和最终隐藏状态
        '''
        # 1.将输入序列转换为嵌入表示
        # 输入：(batch_size, seq_len)
        # 输出：(batch_size, seq_len, hidden_size)
        embedded = self.embedding(input)

        # 2.通过GRU层进行编码
        # 输入：
        # embedded：(batch_size, seq_len, hidden_size)
        # hidden：(1, batch_size, hidden_size)
        # 输出：
        # output：(batch_size, seq_len, hidden_size)
        # hidden：(1, batch_size, hidden_size)
        output, hidden = self.gru(embedded, hidden)

        # 3.返回编码后的输出序列和最终隐藏状态
        return output, hidden

    # 3.初始化隐藏状态参数
    def init_hidden(self):
        return torch.zeros(1, 1, self.hidden_size, device=device)


# todo8:构建基于GRU的解码器模型：版本一：无注意力机制
class DecoderRNN(nn.Module):
    def __init__(self, output_size, hidden_size):
        super(DecoderRNN, self).__init__()

        self.output_size = output_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(output_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        # 4.线性输出层
        self.out = nn.Linear(hidden_size, output_size)
        # 5.激活函数
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, input, hidden):
        '''
        前向传播:
            参数：input--输入序列，hidden--初始隐藏状态
            返回值：output--解码后的输出序列，hidden--最终隐藏状态
        原理：
            1.将输入序列转换为嵌入表示
            2.激活函数relu
            3.通过GRU层进行解码
            4.通过线性层进行输出
            5.激活函数softmax
            6.返回解码后的输出序列和最终隐藏状态
        '''
        # 1.将输入序列转换为嵌入表示
        # 输入：(batch_size, seq_len)
        # 输出：(batch_size, seq_len, hidden_size)
        embedded = self.embedding(input)
        # 2.激活函数
        embedded = F.relu(embedded)
        # 3.通过GRU层进行解码
        # 输入：
        # embedded：(batch_size, seq_len, hidden_size)
        # hidden：(1, batch_size, hidden_size)
        # 输出：
        # output：(batch_size, seq_len, hidden_size)
        # hidden：(1, batch_size, hidden_size)
        output, hidden = self.gru(embedded, hidden)
        # 4.通过线性层进行输出
        # 输入：(batch_size, seq_len, hidden_size)
        # 输出：(batch_size, seq_len, input_size)
        output = self.out(output)
        # 5.激活函数
        output = self.softmax(output)
        # 6.返回解码后的输出序列和最终隐藏状态
        return output, hidden

    def init_hidden(self):
        return torch.zeros(1, 1, self.hidden_size, device=device)


# todo9:构建基于GRU的解码器模型：版本二：注意力机制(加性注意力)
class AttnDecoderRNN(nn.Module):
    # 1.初始化模型参数
    def __init__(self, output_size, hidden_size,dropout_p=0.1,max_len=MAX_LENGTH):
        super().__init__()
        # 1.初始化模型参数
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.dropout_p = dropout_p
        self.max_len = max_len
        # 1.嵌入层 
        # [batch_size, seq_len]->[batch_size, seq_len, hidden_size]
        self.embedding = nn.Embedding(self.output_size, self.hidden_size)
        # 2.1.注意力机制 
        # [batch_size, seq_len, hidden_size*2]->[batch_size, seq_len, max_len]
        self.attn = nn.Linear(self.hidden_size*2, self.max_len)
        # 2.2.注意力融合层 
        # [batch_size, seq_len, hidden_size*2]->[batch_size, seq_len, hidden_size]
        self.attn_combine = nn.Linear(self.hidden_size * 2, self.hidden_size)
        # 3.随机dropout层
        self.dropout = nn.Dropout(self.dropout_p)
        # 4.GRU层 
        # [batch_size, seq_len, hidden_size]->[batch_size, seq_len, hidden_size]
        self.gru = nn.GRU(self.hidden_size, self.hidden_size, batch_first=True)
        # 5.线性输出层 
        # [batch_size, seq_len, hidden_size]->[batch_size, seq_len, output_size]
        self.out = nn.Linear(self.hidden_size, self.output_size)
        # 6.激活函数 
        # [batch_size, seq_len, output_size]->[batch_size, seq_len, output_size]
        self.softmax = nn.LogSoftmax(dim=-1)

    # 2.前向传播
    #                   Q      K          V
    def forward(self, input, hidden, encoder_outputs):
        '''
        前向传播:
            参数：input--输入序列（Q），hidden--初始隐藏状态（K），encoder_outputs--编码器输出序列（V）
            返回值：output--解码后的输出序列，hidden--最终隐藏状态，attn_weights--注意力权重(用于可视化)
        原理（包含注意力机制的解码器模型）：
            1.将输入序列input(Q)转换为嵌入表示（input_embedded）
            2.随机失活（dropout失活）
            3.将input_embedded（Q）和hidden(K)拼接后计算注意力权重（W）
            4.通过softmax函数将注意力权重归一化
            5.将注意力权重（W）和编码器输出序列encoder_outputs(V)拼接后计算注意力上下文（attn_applied）
            6.将注意力上下文（attn_applied） 和input_embedded（Q）拼接后融合压缩（attn_combined）
            7.激活函数relu
            8.通过GRU层进行解码
            9.通过线性层将GRU层的输出（hidden）转换为输出序列（output）
            10.激活函数softmax（归一化排序）
            11.返回解码后的输出序列（output）和最终隐藏状态（hidden），注意力权重（attn_weights）
        '''
        # 1.将输入序列转换为嵌入表示
        # 输入：(batch_size, seq_len)
        # 输出：(batch_size, seq_len, hidden_size)
        embedded = self.embedding(input)
        
        # 2.随机失活
        embedded = self.dropout(embedded)
        
        # 3.计算注意力权重
        # 输入：(batch_size, seq_len, hidden_size*2)
        # 输出：(batch_size, seq_len, max_len)
        attn_weights = self.attn(torch.cat((embedded[0], hidden[0]), dim=1))
        
        # 4.通过softmax函数将注意力权重归一化
        # 输入：(batch_size, seq_len, max_len)
        # 输出：(batch_size, seq_len, max_len)
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # 5.计算注意力上下文
        attn_applied = torch.bmm(attn_weights.unsqueeze(0), encoder_outputs.unsqueeze(0))
        
        # 6.融合注意力上下文
        attn_combined = self.attn_combine(torch.cat((embedded[0], attn_applied[0]), dim=1)).unsqueeze(0)
        
        # 7.激活函数
        embedded = F.relu(attn_combined)

        # 8.通过GRU层进行解码
        # 输入：
        # embedded：(batch_size, seq_len, hidden_size)
        # hidden：(1, batch_size, hidden_size)
        # 输出：
        # output：(batch_size, seq_len, hidden_size)
        # hidden：(1, batch_size, hidden_size)
        output, hidden = self.gru(embedded, hidden)
        
        # 9.通过线性层进行输出
        # 输入：(batch_size, seq_len, hidden_size)
        # 输出：(batch_size, seq_len, output_size)
        output = self.out(output[0])
        
        # 10.激活函数
        output = self.softmax(output)
        
        # 11.返回解码后的输出序列和最终隐藏状态
        return output, hidden, attn_weights

     #初始化隐藏状态
 
    # 3.初始化隐藏状态
    def init_hidden(self):
        return torch.zeros(1, 1, self.hidden_size).to(device)


# todo10:测试模型
def test_all():
    # 1.测试字符串规范化函数
    s = "Hello, I am a student."
    # print(normalize_string(s))   

    # 2.测试数据预处理函数
    my_pairs, english_index2word, english_word_n, french_index2word, french_word_n = my_getdata()
    # print(len(my_pairs))
    # print(english_word_n)
    # print(french_word_n)

    # 3.测试数据加载器
    my_dataloader = get_dataloader(my_pairs, english_index2word, french_index2word, batch_size=1)
    # 打印第一个批次的第一条数据
    # for i,(x, y) in enumerate(my_dataloader):
    #     print(x.shape)
    #     print(y.shape)
    #     break

    # 4.测试编码器模型
    encoder = EncoderRNN(input_size=english_word_n, hidden_size=256).to(device)
    # 初始化隐藏状态
    hidden0 = encoder.init_hidden()
    
    # 5.测试解码器模型（版本一：无注意力机制）
    decoder = DecoderRNN(output_size=french_word_n, hidden_size=256).to(device)
    # 初始化隐藏状态
    hidden1 = decoder.init_hidden()

        # 6.测试解码器模型（版本二：注意力机制）
    decoder_attn = AttnDecoderRNN(output_size=french_word_n, hidden_size=256).to(device)
    # 初始化隐藏状态
    hidden2 = decoder.init_hidden()

    #打印第一个批次的第一条数据的编码器输出序列
    for i,(x, y) in enumerate(my_dataloader):

        print(f"\n测试编码器模型：{encoder}")
        print("英语句子x尺寸:", x.shape)
        # 前向传播
        output, hidden0 = encoder(x, hidden0)
        # 打印隐藏状态形状
        print("hidden尺寸:", hidden0.shape)
        # 打印编码后的输出序列
        print("output尺寸:", output.shape)

        print(f"\n测试解码器模型（版本一：无注意力机制）：{decoder}")
        print("法语句子y尺寸:", y.shape)
        # 前向传播
        output, hidden1 = decoder(y, hidden1)
        # 打印隐藏状态形状
        print("hidden尺寸:", hidden1.shape)
        # 打印解码后的输出序列
        print("output尺寸:", output.shape)

        print(f"\n测试解码器模型（版本二：注意力机制）：{decoder_attn}")
        encoder_outputs = torch.zeros(MAX_LENGTH, encoder.hidden_size, device=device)
        # 前向传播（注意力解码器需逐时间步输入，每次只喂一个词）
        for t in range(y.size(1)):
            # 前向传播                                        Q           K            V
            output, hidden2, attn_weights = decoder_attn(y[:, t:t+1], hidden2, encoder_outputs)
            break
        # 打印隐藏状态形状
        print("hidden尺寸:", hidden2.shape)
        # 打印解码后的输出序列
        print("output尺寸:", output.shape)
        # 打印注意力权重
        print("attn_weights尺寸:", attn_weights.shape)
        break

    #


# todo11:构建模型内部迭代训练函数（完成单批次的训练过程）
# 11.1.定义模型参数:学习率，轮数，教师强制比例，打印间隔（每训练1000个批次打印一次损失），绘制间隔间隔数（每训练100个批次绘制一次损失曲线）
my_lr,epoches,teacher_forcing_ratio,print_interval_num,plot_interval_num = 1e-4,5,0.5,1000,100
# 11.2.定义训练函数
def train_iters(x,y,
                my_encoder_rnn,
                my_attn_decoder_rnn,
                myadam_encoder,
                myadam_decoder,
                my_crossentropy_loss,):
    '''
    实现：单批次训练，一个样本的 编码->解码->反向传播->优化参数
    参数：
    x：英语句子，(batch_size, seq_len)的张量
    y：法语句子，(batch_size, seq_len)的张量
    my_encoder_rnn：编码器模型
    my_attn_decoder_rnn：解码器模型（版本二：注意力机制）
    myadam_encoder：编码器优化器
    myadam_decoder：解码器优化器
    my_crossentropy_loss：交叉熵损失函数
    '''
    # 1.编码阶段，将输入序列转化为上下文向量，初始的隐藏状态为[1,1,256]
    encoder_hidden = my_encoder_rnn.init_hidden()
    # 编码器的前向传播
    encoder_outputs, encoder_hidden = my_encoder_rnn(x, encoder_hidden)

    # 2.解码阶段，将上下文向量作为输入，生成输出序列
    # 2.1构建编码器的输出序列，用于注意力机制的计算，[1,256]
    encoder_output_c = torch.zeros(MAX_LENGTH, my_encoder_rnn.hidden_size, device=device)

    # 2.2.实际的编码器输出->固定的编码器输出序列
    for idx in range(x.shape[1]):
        # 前向传播                                   
        encoder_output_c[idx]=encoder_outputs[0,idx]

    # 2.3.解码器初始化隐藏状态
    decoder_hidden = encoder_hidden

    # 2.4.解码器的初始输入
    input_y = torch.tensor([[SOS_TOKEN]], device=device)

    # 2.5.解码器的前向传播
    decoder_output, decoder_hidden, attn_weights = my_attn_decoder_rnn(input_y, decoder_hidden, encoder_output_c)

    # 3.初始化损失
    my_loss = 0
    y_len = y.shape[1]

    # 4.根据概率值确定是否使用教师强制
    use_teacher_forcing = True if random.random() < teacher_forcing_ratio else False
    if use_teacher_forcing:
        # 教师强制：使用真实目标作为下一个输入
        for i in range(y_len):
            # 前向传播
            output_y, decoder_hidden, attn_weights = my_attn_decoder_rnn(input_y, decoder_hidden, encoder_output_c)
            # 获取当前时间步的真实标签
            target_y = y[0][i].view(1)   #[119]
            # 计算损失
            my_loss += my_crossentropy_loss(output_y, target_y)
            # 更新输入
            input_y = y[0][i].view(1,-1)     #[1,1]
    else:
        for i in range(y_len):
            # 前向传播
            output_y, decoder_hidden, attn_weights = my_attn_decoder_rnn(input_y, decoder_hidden, encoder_output_c)
            # 获取当前时间步的真实标签
            target_y = y[0][i].view(1)   #[119]
            # 计算损失
            my_loss += my_crossentropy_loss(output_y, target_y)
            # 更新输入,获取概率最高的词和索引
            topv,topi = output_y.topk(1)
            if topi.squeeze().item() == EOS_TOKEN:
                break
            input_y = topi.detach()     #[1,1]
    # 5.反向传播和优化参数
    myadam_encoder.zero_grad()  # 清空编码器的梯度
    myadam_decoder.zero_grad()  # 清空解码器的梯度

    my_loss.backward()      # 反向传播  
    myadam_encoder.step()   # 更新编码器参数
    myadam_decoder.step()   # 更新解码器参数
    # 6.返回平均损失
    my_loss = my_loss.item()  / y_len
    return my_loss


# todo12:构建模型训练函数（完成多个批次的训练过程）
def train_seq2seq():
    #1,获取数据加载器对象
    my_pairs, english_index2word, english_word_n, french_index2word, french_word_n = my_getdata()
    my_dataloader = get_dataloader(my_pairs, english_index2word, french_index2word, batch_size=1)
    
    #2,模型初始化，把模型移动到GPU上
    #2.1.编码器模型：输入维度 = 英文词汇表长度，隐藏层维度 = 256
    my_encoder_rnn = EncoderRNN(english_word_n, 256).to(device)
    #2.2.解码器模型：输入维度 = 法文词汇表长度，隐藏层维度 = 256
    my_attn_decoder_rnn = AttnDecoderRNN(french_word_n, 256).to(device)
    
    #3.初始化优化器
    myadam_encoder = torch.optim.Adam(my_encoder_rnn.parameters(), lr=my_lr)
    myadam_decoder = torch.optim.Adam(my_attn_decoder_rnn.parameters(), lr=my_lr)

    #4.初始化损失函数
    my_crossentropy_loss = nn.NLLLoss()

    #5.训练参数初始化
    plot_loss_list = []   #存储绘图用的损失值

    #6.多轮训练
    for epoch_idx in range(1,epoches + 1):
        # 6.1.1.初始化损失累加器
        print_loss_total, plot_loss_total = 0.0, 0.0
        # 6.1.2.本轮开始时间
        start_time = time.time()

        # 6.2.内层循环，遍历数据加载器
        for item,(x,y) in enumerate(tqdm(my_dataloader, desc=f"Epoch {epoch_idx}/{epoches}"), start=1):  #start=1：item从1开始编号
            # 6.2.1.单批次训练，调用内部单批次训练函数
            my_loss = train_iters(x,y,
                                    my_encoder_rnn,
                                    my_attn_decoder_rnn,
                                    myadam_encoder,
                                    myadam_decoder,
                                    my_crossentropy_loss)
            # 6.2.2.更新损失
            print_loss_total += my_loss
            plot_loss_total += my_loss
            # 6.2.3.打印损失
            if item % print_interval_num == 0:
                print_loss_avg = print_loss_total/print_interval_num
                # 6.2.4重置print_loss_total
                print_loss_total = 0.0
                # 6.2.5.打印
                print(f"轮次：{epoch_idx}, 平均损失：{print_loss_avg:.4f}, 耗时：{time.time() - start_time:.2f} s!") 
            # 6.3.1.损失绘图
            if item % plot_interval_num == 0:
                plot_loss_avg = plot_loss_total/plot_interval_num
                plot_loss_list.append(plot_loss_avg)
                plot_loss_total = 0.0

            #每轮训练3000个样本后，自动结束训练（实际开发不需要）
            # if item >= 3000:
                # break

        # 一轮完毕，保存前面几轮的模型
        torch.save(my_encoder_rnn.state_dict(), f"./model/encoder_rnn_epoch{epoch_idx}.pth")
        torch.save(my_attn_decoder_rnn.state_dict(), f"./model/attn_decoder_rnn_epoch{epoch_idx}.pth")
        
    # 7.训练结束绘制损失曲线
    plt.figure()
    plt.plot(plot_loss_list,color="green")
    plt.title("Seq2Seq Loss")
    plt.xlabel("Batch/100")
    plt.ylabel("Loss")
    plt.savefig("./img/seq2seq_loss.png")
    plt.show()

    # 8.训练结束，返回结果:损失值列表（每100个样本的平均损失）
    return plot_loss_list


# todo13:构建模型评估函数
def evaluate_seq2seq(x, my_encoder_rnn, my_attn_decoder_rnn):
    # 准备数据
    my_pairs, english_index2word, english_word_n, french_index2word, french_word_n = my_getdata()
    # 0,关闭梯度计算
    with torch.no_grad():
        # 1.编码阶段：将英文输入转换为隐藏状态
        encoder_hidden = my_encoder_rnn.init_hidden()
        # 本次的输出，本次的隐藏状态 = 编码器（本次输入，上一时刻隐藏状态）
        encoder_output, encoder_hidden = my_encoder_rnn(x, encoder_hidden)

        # 2.解码器参数准备
        # 2.1.构建固定长度的编码器输出张量
        encoder_output_c = torch.zeros(MAX_LENGTH, my_encoder_rnn.hidden_size, device=device)
        for idx in range(x.shape[1]):
            encoder_output_c[idx] = encoder_output[0,idx]

    # 2.2 解码器的隐藏状态
    decoder_hidden = encoder_hidden

    # 2.3 解码器的输入
    input_y = torch.tensor([[SOS_TOKEN]], device=device)

    # 3.自回归解码过程（逐个生成目标句子）
    # 记录解码过程中的单词
    decode_words = []
    # 初始化注意力矩阵
    decoder_attentions = torch.zeros(MAX_LENGTH, MAX_LENGTH)
    for idx in range(MAX_LENGTH):
        # 3.1.解码器的输出，解码器的隐藏状态 = 解码器（本次输入，上一时刻隐藏状态）
        output_y, decoder_hidden,attn_weights = my_attn_decoder_rnn(input_y, decoder_hidden, encoder_output_c)
        # 3.2.记录注意力矩阵
        decoder_attentions[idx] = attn_weights
        # 3.3 预测下一个单词
        topv,topi = output_y.topk(1)
        if topi.squeeze().item() == EOS_TOKEN:
            break
        else:
            decode_words.append(french_index2word[topi.squeeze().item()])
        # 3.3.更新隐藏状态
        decoder_hidden = decoder_hidden
        # 3.4.更新输入
        input_y = topi.detach()
    # 4.返回解码结果
    return decode_words, decoder_attentions[:idx + 1]


PATH1 = "./model/encoder_rnn_epoch5.pth"
PATH2 = "./model/attn_decoder_rnn_epoch5.pth"
# todo14:测试模型评估函数
def test_evaluate_seq2seq():
    #1.实例化数据集对象
    my_pairs, english_index2word, english_word_n, french_index2word, french_word_n = my_getdata()
    english_word2index = {word:index for index,word in english_index2word.items()}

    #2.实例化编码器模型
    my_encoder_rnn = EncoderRNN(input_size=english_word_n, hidden_size=256).to(device)
    # 加载训练好的模型参数
    my_encoder_rnn.load_state_dict(torch.load(PATH1, map_location=lambda storage, loc: storage), strict=False)
    print("my_encoder_rnn模型结构:", my_encoder_rnn)

    #3.实例化解码器模型
    my_attn_decoder_rnn = AttnDecoderRNN(output_size=french_word_n, hidden_size=256).to(device)
    # 加载训练好的模型参数
    my_attn_decoder_rnn.load_state_dict(torch.load(PATH2, map_location=lambda storage, loc: storage), strict=False)
    print("my_attn_decoder_rnn模型结构:", my_attn_decoder_rnn)

    #4.评估模型
    # 4.1,准备数据
    my_samplepairs = [["i m impressed with your french .","je suis impressionné par votre français ."],
                      ["i m more than a friend .","je suis plus qu'un ami ."],
                      ["he is capable of doing it .","il est capable de le faire ."]]
    for index,pair in enumerate(my_samplepairs):
        x = pair[0]
        y = pair[1]
        tmpx = [english_word2index[word] for word in x.split(" ")]
        tmpx.append(EOS_TOKEN)
        tensoe_x = torch.tensor(tmpx,dtype=torch.long, device=device).view(1,-1)

        #模型评估
        decode_words, decoder_attentions = evaluate_seq2seq(tensoe_x, my_encoder_rnn, my_attn_decoder_rnn)
        output = " ".join(decode_words)
        print(f"输入:{x}")
        print(f"真实:{y}")
        print(f"预测译文:",output)
        print("---"*20)

if __name__ == '__main__':
    # 1.测试模型
    # test_all()

    # 2.训练模型
    # plot_loss_list = train_seq2seq()

    # 3.预测模型
    test_evaluate_seq2seq()