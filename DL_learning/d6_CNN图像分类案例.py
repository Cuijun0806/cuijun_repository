'''

输入层：3*32*32   三通道
隐藏层:  卷积层1：6个3*3   特征图：6个30*30  填充为0，步长为1
        池化层1：6个2*2    特征图：6个15*15  填充为0，步长为2
        卷积层2：16个3*3    特征图：16个13*13  填充为0，步长为1
        池化层2：16个2*2    特征图：16个6*6   填充为0，步长为2
全连接层：全连接层1：576*1   16个6*6
         全连接层2：120*1   
         全连接层3：84*1
输出层： 全连接层10*1
'''
from torchvision.transforms import ToTensor
from torchvision.datasets import CIFAR10
import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.utils.data import DataLoader
from torchsummary import summary

#全局指定GPU
device=torch.device("cuda")
# print(torch.cuda.is_available())   #是否使用GPU
# print(torch.cuda.get_device_name(0))  #设备名称

BATCH_SIZE=8   #每批次样本数

# 1，准备数据集
def create_dataset():
    #获取训练集（参1：路径  参2：是否是训练集  参3：数据预处理，转为张量数据  参4：是否联网）
    train_dataset=CIFAR10(root=r'C:\Users\cjjj\Desktop\code_learning\DL\data\cifar-10-batches-py',train=True,transform=ToTensor(),download=True)
    #获取测试集（参1：路径  参2：是否是训练集  参3：数据预处理，转为张量数据  参4：是否联网）
    test_dataset=CIFAR10(root=r'C:\Users\cjjj\Desktop\code_learning\DL\data\cifar-10-batches-py',train=False,transform=ToTensor(),download=True)
    #返回数据集
    return train_dataset,test_dataset

# 2，搭建神经网络
class ImageModelCase(nn.Module):
    def __init__(self):
        super().__init__()   #初始化父类成员
        #搭建神经网络
        #第一个卷积核池化层
        self.conv1=nn.Conv2d(3,6,3,1,0)  #参数：输入通道数，输出通道数，卷积核大小，步长，填充
        self.pool1=nn.MaxPool2d(2,2,0)  #参数：卷积核大小，步长，填充
        #第二个卷积池化层
        self.conv2=nn.Conv2d(6,16,3,1,0)  
        self.pool2=nn.MaxPool2d(2,2,0)
        #全连接层
        self.linear1=nn.Linear(576,120)
        self.linear2=nn.Linear(120,84)
        self.output=nn.Linear(84,10)   #最终为10个分类

        self.dropout=nn.Dropout(p=0.35)

    def forward(self,x):
        #第一层：卷积+激活+池化
        x=self.pool1(torch.relu(self.conv1(x)))
        
        #第二层：卷积+激活+池化
        x=self.pool2(torch.relu(self.conv2(x)))

        #数据形状调整+(全连接层+激活函数)
        #优化后添加dropout正则化
        x=x.reshape(x.size(0),-1)
        # print(x.shape)
        x=self.linear1(x)
        x=torch.relu(x)
        x=self.dropout(x)
        x=torch.relu(self.linear2(x))
        x=self.output(self.dropout(x))

        # x=self.output(torch.relu(self.linear2(torch.relu(self.linear1(x)))))

        return x    #这里不需要使用softmax激活函数，后续多分类交叉熵自带softmax

# 3，模型训练(model.train()训练状态)
def train(train_dataset):
    #创建数据加载器
    train_loader=DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
    #创建模型对象
    model=ImageModelCase().to(device)
    #创建损失函数
    criterion=nn.CrossEntropyLoss()   #softmax+损失计算
    #创建优化器对象
    optimizer=optim.Adam(model.parameters(),lr=1e-4)
    #循环遍历epoch，开始每轮训练
    epochs=15
    
    for epoch in range(epochs):
        #每轮总损失，总样本数，每轮正确率
        total_loss,total_samples,total_correct=0.0,0,0
        model.train()  #放外面，每轮只调用一次
        for x,y in train_loader:
            x=x.to(device)
            y=y.to(device)
            
            y_pred=model(x)
            loss=criterion(y_pred,y)
            #梯度清零+反向传播+参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss+=loss.item()*len(y)
            total_samples+=len(y)
            total_correct += (torch.argmax(y_pred, dim=-1) == y).sum()

        print(f'第{epoch}轮平均损失为：{total_loss/total_samples:.5f},正确率为{total_correct/total_samples:.5f}')
    
    torch.save(model.state_dict(), './model/image_model.pth')

# 4，模型测试(model.eval()测试状态)
def evaluate(test_dataset):
    dataloader=DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=False)
    model=ImageModelCase()
    model.load_state_dict(torch.load('./model/image_model.pth',map_location=device))  #map_location=device防止跨设备加载爆炸
    model=model.to(device)
    with torch.no_grad():  #计算时关闭梯度计算，加速
        total_correct,total_samples=0,0
        model.eval()   #放外面，只调用一次
        for x,y in dataloader:
            x=x.to(device)
            y=y.to(device)
            
            y_pred=model(x)
            y_pred=torch.argmax(y_pred,dim=-1)
            total_correct+=(y_pred==y).sum()
            total_samples+=len(y)
    print(f'准确率{total_correct/total_samples:.2f}')


# 5，测试
if __name__=='__main__':
    train_dataset,test_dataset=create_dataset()
    #查看大致数据
    # print(train_dataset.data.shape)
    # print(test_dataset.data.shape)

    # model=ImageModelCase()
    # summary(model,(3,32,32),batch_size=BATCH_SIZE)
    # model()
    #模型训练
    # train(train_dataset)
    #模型测试
    # evaluate(test_dataset)

