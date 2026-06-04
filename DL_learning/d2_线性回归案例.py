import torch
from torch.utils.data import TensorDataset  #创造数据集对象
from torch.utils.data import DataLoader #数据加载器
from torch import nn  #nn中有平方损失函数和假设函数
from torch import optim #优化器
from sklearn.datasets import make_regression    #创建线性回归型数据集
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif']=['SimHei']   #显示中文标签
plt.rcParams['axes.unicode_minus']=False      #正常显示符号

#定义函数，创建线性回归样本数据
def create_dataset():
    x,y,coef=make_regression(
        n_samples=100,
        n_features=1,
        noise=10,
        coef=True,    #是否返回系数
        bias=14.5,     #偏置
        random_state=3
    )
    x=torch.tensor(x,dtype=torch.float32)
    y=torch.tensor(y,dtype=torch.float32)

    return x,y,coef

#模型训练
def train(x,y,coef):
    #创建数据集对象，把张量-》数据集对象-》数据加载器
    dataset=TensorDataset(x,y)
    #创建数据加载器对象，参1：数据集对象，参2：批次大小，参3：是否打乱数据
    dataloader=DataLoader(dataset,batch_size=16,shuffle=True)

    #创建初始线性回归模型,参1：输入特征维度，参2：输出特征维度
    model=nn.Linear(1,1)

    #创建损失函数对象
    criterion=nn.MSELoss()

    #创建优化器对象,参1：模型参数，参2：学习率
    optimizer=optim.SGD(model.parameters(),lr=0.1)

    #具体训练过程
    #定义训练轮数，每轮损失值，训练总损失值，训练的样本数
    epochs,loss_list,total_loss,total_sample=100,[],0.0,0
    for epoch in range(epochs):
        #每轮分批次训练，要从数据加载器中获取批次数据
        for train_x,train_y in dataloader:
            #模型预测
            y_pred=model(train_x)
            #计算(每批的平均损失)损失值
            loss=criterion(y_pred,train_y.reshape(-1,1))
            #计算总损失和样本数
            total_loss+=loss.item()
            total_sample+=1
            #梯度清0+反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()   #梯度更新
        #把本轮的平均损失值，添加到列表中
        loss_list.append(total_loss/total_sample)
        # print(f'轮数：{epoch+1},平均损失值：{total_loss/total_sample}')
    # print(f'{epochs}轮的平均损失分别时：{loss_list}')
    print(f'模型参数，权重：{model.weight},偏置：{model.bias}')

    #绘制损失曲线
    plt.figure(1,figsize=(8,5))
    plt.plot(range(epochs),loss_list)
    plt.title('损失值曲线变化')
    plt.grid()

    plt.figure(2,figsize=(8,5))
    plt.scatter(x,y)
    plt.show()

if __name__=='__main__':
    x,y,coef=create_dataset()
    train(x,y,coef)

