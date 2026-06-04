'''
1，先将语料进行分词，构建词与索引的映射，我们把这个映射叫做词表，词表中每个词都对应一个唯一的索引
2，然后使用nn.Embedding构建词嵌入矩阵，词索引对应的向量即为该词对应的数值化后的向量表示
'''
import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'   #绕过老版本python报错
import torch
import torch.nn as nn
import jieba   #结巴分词器


text="北京冬奥会的进度条已经过半，不少外国运动员在完成自己的比赛后踏上归途"
words=jieba.lcut(text)
print(words)

#创建词嵌入层，参1：词表大小  参2：词向量的维度
embed=nn.Embedding(len(words),4)

for i,word in enumerate(words):
    word_vector=embed(torch.tensor(i))
    print(f'词索引：{i}\n词向量：{word_vector.shape}')