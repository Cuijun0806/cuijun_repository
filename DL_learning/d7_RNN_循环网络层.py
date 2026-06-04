'''
循环网络层  
逐步处理词向量，生成每个时间步的隐藏状态

#先创建循环网络对象
RNN=nn.RNN(input_size,hidden_size,num_layers)  参1：输入数据维度   参2：隐藏层维度  参3：隐藏层的层数
#调用
output,hn=RNN(x,h0)
x=[]
'''
import os
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'   #绕过老版本python报错
import torch
import torch.nn as nn

#参1：输入数据维度   参2：隐藏状态维度  参3：隐藏层的层数
rnn=nn.RNN(input_size=128,hidden_size=256,num_layers=1)

#定义变量，表示输入的x   (维度1：句子中词的长度   维度2：句子的数量   维度3：词向量的维度)
x=torch.randn(size=(5,32,128))

#定义变量，表示输入的隐藏状态   (维度1：隐藏层的层数（默认为1）   维度2：句子的数量   维度3：隐藏状态向量维度)
h0=torch.randn(size=(1,32,256))

#调用RNN处理，获取当前时刻的预测值 和 当前的隐藏状态
#output：

output,hn=rnn(x,h0)

print(f'当前时刻的预测值t:{output.shape}')
print(f'当前的隐藏状态:{hn.shape}')