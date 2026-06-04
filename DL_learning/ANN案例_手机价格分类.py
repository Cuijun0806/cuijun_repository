"""
案例:
    ANN(人工神经网络)案例: 手机价格分类案例.
 
背景:
    基于手机的20列特征 -> 预测手机的价格区间(4个区间), 可以用机器学习做, 也可以用 深度学习做(推荐)
 
ANN案例的实现步骤:
    1. 构建数据集.
    2. 搭建神经网络.
    3. 模型训练.
    4. 模型测试.
"""
 
# 导包
import torch                                    # PyTorch框架, 封装了张量的各种操作
from torch.utils.data import TensorDataset      # 数据集对象.   数据 -> Tensor -> 数据集 -> 数据加载器
from torch.utils.data import DataLoader         # 数据加载器.
import torch.nn as nn                           # neural network, 封装了神经网络的各种操作
import torch.optim as optim                     # 优化器
from sklearn.model_selection import train_test_split    # 训练集和测试集的划分
import matplotlib.pyplot as plt                 # 绘图
import numpy as np                              # 数组(矩阵)操作
import pandas as pd                             # 数据处理
import time                                     # 时间模块
from torchsummary import summary                # 模型参数查看
from sklearn.preprocessing import StandardScaler

def create_dataset():
    data=pd.read_csv(r'C:\Users\cjjj\Desktop\code_learning\DL\data\手机价格预测.csv')
    x,y=data.iloc[:,:-1],data.iloc[:,-1]
    # print(x.shape)
    # print(x.head())
    # print(y.head())
    x=x.astype(np.float32)

    #最后一个参数：切分参考y，使每个标签都有
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
    
    transfer=StandardScaler()    #标准化后会自动将df转为nummpy数组
    x_train=transfer.fit_transform(x_train)
    x_test=transfer.transform(x_test)

    #把数据集封装成张量数据集。思路：数据->张量->数据集TensorDataset->数据加载器DataLoader
    train_dataset=TensorDataset(torch.tensor(x_train),torch.tensor(y_train.values))
    test_dataset=TensorDataset(torch.tensor(x_test),torch.tensor(y_test.values))

    #返回结果
    return train_dataset,test_dataset,x_train.shape[1],len(np.unique(y))

#搭建神经网络
class PhonePriceModel(nn.Module):
    def __init__(self,input_dim,output_dim):
        super().__init__()
        self.linear1=nn.Linear(input_dim,128)
        self.linear2=nn.Linear(128,256)
        self.output=nn.Linear(256,output_dim)

    def forward(self,x):
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        x=self.output(x)
        #返回处理结果
        return x

#模型训练
def train(train_dataset,input_dim,output_dim):
    #加载数据：参1：数据集对象  参2：批次大小    参3：是否打乱数据
    train_loader=DataLoader(train_dataset,batch_size=16,shuffle=True)

    model=PhonePriceModel(input_dim,output_dim)
    #定义损失函数，多分类交叉熵
    criterion=nn.CrossEntropyLoss()
    #创建优化器对象
    optimizer=optim.Adam(model.parameters(),lr=0.0001)
    #模型训练
    epochs=100
    for epoch in range(epochs):
        total_loss,batch_num=0.0,0
        start=time.time()
        for x,y in train_loader:
            model.train()  #模型训练模式
            y_pred=model(x)
            loss=criterion(y_pred,y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss+=loss.item()  #把每一批的平均损失加起来
            batch_num+=1
        # print(f'{epoch+1}轮损失为{total_loss/batch_num:.4f}')
    
    #保存模型参数
    #参1：模型对象参数，  参2：保存地址
    torch.save(model.state_dict(),'./model/phone.pkl')

#模型测试
def test(test_dataset,input_dim,output_dim):
    #创建模型对象，加载模型参数
    model=PhonePriceModel(input_dim,output_dim)
    model.load_state_dict(torch.load('./model/phone.pkl',weights_only=False))
    #创建测试集数据加载器对象
    test_loader=DataLoader(test_dataset,batch_size=16,shuffle=False)
    #定义变量，记录预测正确的样本数
    correct=0
    #从数据加载器中获取每批次的数据
    for x,y in test_loader:
        model.eval()   #模型测试模式
        y_pred=model(x)
        # y_pred=torch.softmax(y_pred,dim=1)
        # print(y_pred)
        y_pred=torch.argmax(y_pred,dim=1)
        # print(y_pred)
        correct+=(y_pred==y).sum()
    print(f'准确率：{correct/len(test_dataset):.4f}')



if __name__=='__main__':
    train_dataset,test_dataset,input_dim,output_dim=create_dataset()
    # print(input_dim)
    # print(output_dim)
    # model=PhonePriceModel(input_dim,output_dim)
    #查看模型参数
    # summary(model,input_size=(16,input_dim))
    #模型训练
    train(train_dataset,input_dim,output_dim)
    #模型测试
    test(test_dataset,input_dim,output_dim)

    