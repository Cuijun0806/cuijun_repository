import torch
import torch.nn as nn
def dm01():
    t1=torch.randint(0,10,size=(1,4)).float()
    
    #输入特征+输出特征
    linear1=nn.Linear(4,4)
    
    l1=linear1(t1)
    print(l1)

    output=torch.relu(l1)   #relu激活函数保留正值，负值为0
    print(output)

    #对激活值进行随机失活
    dropout=nn.Dropout(p=0.3)
    d1=dropout(output)   #会自动缩放，缩放比例为1/（1-p）
    print(d1)

def dm02():
    #创建图像样本数据
    input_2d=torch.randn(size=(1,3,3,4))*100
    print(input_2d)

    #创建批量归一化层
    #参1：输入特征数   参2：小常数  参3：动量值  参4：是否启用缩放平移系数，默认开启
    bn2d=nn.BatchNorm2d(num_features=3,eps=1e-5,momentum=0.1,affine=True)
    output_2d=bn2d(input_2d)
    print(output_2d)

def dm03():
    #创建样本数据
    input_1d=torch.randn(size=(2,2))
    print(input_1d)

    #
    linear1=nn.Linear(2,4)
    l1=linear1(input_1d)
    print(l1)

    #创建批量归一化层
    #参1：输入特征数   参2：小常数  参3：动量值  参4：是否启用缩放平移系数，默认开启
    bn1d=nn.BatchNorm1d(num_features=4,eps=1e-5,momentum=0.1,affine=True)
    output_1d=bn1d(l1)
    print(output_1d)


if __name__=='__main__':
    # dm01()
    # dm02()
    dm03()