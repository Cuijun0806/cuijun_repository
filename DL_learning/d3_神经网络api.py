'''
演示神经网络搭建流程：（无真实值，只进行参数初始化，没有梯度更新）
1，准备数据
2，搭建网络
3，模型训练
4，模型测试
(O为神经元，B为偏置)
O       O       
0 -->   O -->   O -->   O
0       O       O       O
B       B       B

'''
from torchsummary import summary    #计算模型参数，查看模型结构
import torch
import torch.nn as nn

#1，定义一个类，继承nn.module
class ModelDemo(nn.Module):
#   在__init__方法中，完成初始化父类成员，搭建神经网络
    def __init__(self):
        super().__init__()
        #搭建神经网络
        #隐藏层1，输入三个，输出三个
        self.linear1 = nn.Linear(3,3)
        #隐藏层2，输入三个，输出二个
        self.linear2 = nn.Linear(3,2)
        #输出层，输入二个，输出二个
        self.output = nn.Linear(2,2)

        #对隐藏层1进行参数初始化
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)

        #对隐藏层2进行参数初始化
        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

#   在forward方法中，完成前向传播
    def forward(self,x):   #父类中__call__函数会使类对象传入参x时自动调用forward()方法
        #第一层，隐藏层计算：加权求和+激活函数
        #分解法
        # x=self.linear1(x)   
        # x = torch.sigmoid(x)
        #合并版写法
        x = torch.sigmoid(self.linear1(x))

        #第二层，隐藏层计算：加权求和+激活函数
        x = torch.sigmoid(self.linear2(x))

        #第三层，输出层计算：加权求和+激活函数（Sofemax）  dim=-1:按行计算
        x = torch.softmax(self.output(x),dim=-1)

        return x
    
def train():
    my_model = ModelDemo()

    #创建数据集样本
    data=torch.randn(size=(5,3))

    #调用神经网络模型，进行训练
    output = my_model(data)
    print(output)

    #查看模型参数(每层的权重和偏置)
    #参1：模型对象  参2：输入数据维度
    summary(my_model,input_size=(5,3))

    for name,param in my_model.named_parameters():
        print(f'name:{name}')
        print(f'param{param}/n')

if __name__=='__main__':
    train()