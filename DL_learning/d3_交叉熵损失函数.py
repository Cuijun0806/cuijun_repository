'''
分类问题：
多分类交叉熵损失：CrossEntropyLoss 内部有激活函数
二分类交叉熵损失：BCELoss
回归问题：MAE,MSE,smooth L1
'''
import torch
import torch.nn as nn

#定义函数，多分类交叉熵损失
def dm01():
    # y_true=torch.tensor([[0,1,0],[0,0,1]],dtype=torch.float)  #one-hot型类别，浮点型
    y_true=torch.tensor([1,2])   #直接分类（从0开始，整形），1类和2类，
    
    y_pred=torch.tensor([[0.1,0.8,0.1],[0.7,0.2,0.1]],requires_grad=True,dtype=torch.float)

    #创建损失函数对象
    criterion=nn.CrossEntropyLoss()

    #计算损失
    loss=criterion(y_pred,y_true)
    print(f'{loss}')

#定义函数，二分类交叉熵损失
def dm02():
    y_pred=torch.tensor([0.6901,0.5459,0.2469],requires_grad=True,dtype=torch.float) 
    
    y_true=torch.tensor([0,1,0],dtype=torch.float)

    #创建损失函数对象
    criterion=nn.BCELoss()

    #计算损失
    loss=criterion(y_pred,y_true)
    print(f'{loss}')

#定义函数，回归交叉熵损失MAE(L1Loss)
def dm03():
    y_true=torch.tensor([2.0,2.0,2.0],dtype=torch.float)
    y_pred=torch.tensor([1.0,1.0,1.9],requires_grad=True)

    #创建损失函数对象
    criterion=nn.L1Loss()   #MAE

    #计算损失
    loss=criterion(y_pred,y_true)
    print(f'{loss}')

#定义函数，回归交叉熵损失MSE(L2loss)
def dm04():
    y_true=torch.tensor([2.0,2.0,2.0],dtype=torch.float)
    y_pred=torch.tensor([1.0,1.0,1.9],requires_grad=True)

    #创建损失函数对象
    criterion=nn.MSELoss()   #MSE

    #计算损失
    loss=criterion(y_pred,y_true)
    print(f'{loss}')

#定义函数，回归交叉熵损失smoothl1LOSS
def dm05():
    y_true=torch.tensor([2.0,2.0,2.0],dtype=torch.float)
    y_pred=torch.tensor([1.0,1.0,1.9],requires_grad=True)

    #创建损失函数对象
    criterion=nn.SmoothL1Loss()   #smoothl1

    #计算损失
    loss=criterion(y_pred,y_true)
    print(f'{loss}')

if __name__=='__main__':
    # dm01()
    # dm02()
    # dm03()
    # dm04()
    dm05()