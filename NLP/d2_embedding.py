'''
使用tensorboard可视化词向量--word enbedding

可视化：命令行执行：（在runs所在路径下的沙箱中执行）
tensorboard --logdir==runs --host 0.0.0.0
'''
import os
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
# 放行OpenMP多库加载，解决libiomp5md.dll重复报错
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 可选：限定OMP线程数，减少多线程冲突
os.environ["OMP_NUM_THREADS"] = "1"
import torch
from tensorflow.keras.preprocessing.text import Tokenizer  #词汇映射器
from torch.utils.tensorboard import SummaryWriter
import torch.nn as nn
import jieba

#word embedding将文本转为词向量，并可视化
def dm01():
#1,定义变量
    sentence1='传智公司是一家上市公司，旗下有黑马程序员品牌。我在黑马这里学习人工智能'
    sentence2='我爱人工智能和自然语言处理'

#2,封装为列表
    sentences=[sentence1,sentence2]

#3,使用jieba进行分词
    word_list=[]
    for sentence in sentences:
        word_list.append(jieba.lcut(sentence))

    #打印分词结果
    # print(f'分词结果：{word_list}')

#4,构建词汇表，进行文本数值化
    #初始化词汇映射器
    my_tokenizer=Tokenizer()
    #拟合训练数据，统计词频，并构建词汇表
    my_tokenizer.fit_on_texts(word_list)
    #查看词与索引的映射关系
    # print(f'词与索引的映射关系:\n{my_tokenizer.word_index}')
    #获取去重后的所有词汇列表
    my_token_list=my_tokenizer.word_index.values()
    # print(f'词汇表：{my_token_list}')
    
    #分词后的文本  转为  数字序列
    seq1id=my_tokenizer.texts_to_sequences(word_list)
    # print(f'文本对应数字序列:\n{seq1id}')

#5,创建词嵌入层，把文本对应数字序列转为词向量
    #参一:词汇表大小    参二：词向量的维度
    embed=nn.Embedding(num_embeddings=len(my_token_list),embedding_dim=8)
    #查看词嵌入层的权重参数（即词向量）
    # print(f'权重维度：\n{embed.weight.data.shape}')

#6,词向量可视化
    #创建tensorboard写入器，将数据写入runs目录
    my_summary=SummaryWriter(log_dir='runs')
    #将词向量和对应词语添加到写入器中
    #参一：词向量矩阵    参二：对应的词语列表
    my_summary.add_embedding(embed.weight.data,my_token_list)
    #关闭写入器
    my_summary.close()

#7,查看每个词对应的词向量
    for idx in range(len(my_tokenizer.word_index)):
        #获取当前索引的对应的词向量
        temp_vector=embed(torch.tensor(idx))
        #获取当前索引对应的词
        word=my_tokenizer.index_word[idx+1]
        print(f'词：{word}, 对应的词向量：{temp_vector.detach().numpy()}')   #张量转为numpy（先除去梯度）

if __name__=='__main__':
    dm01()