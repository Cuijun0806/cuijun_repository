'''
学习率小，梯度下降缓慢
学习率大，梯度下降快，甚至梯度震荡或者梯度爆炸
'''
#学习率衰减策略：等间隔，指定间隔，指数等方式，来手动控制学习率
#但一般使用自动调整adam


import torch
import matplotlib.pyplot as plt
from torch import optim

# 等间隔：step_size:间隔的轮数，多少轮调整一次学习率
#        gamma:学习率衰减系数
# lr=lr*gamma
def dm01():
    #初始化参数：初始学习率，训练轮数，每轮批次数
    lr,epochs,iteration=0.1,200,10
    #创建数据集
    y_true=torch.tensor([0])

    x=torch.tensor([1.0],dtype=torch.float)

    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float)

    #创建优化器对象(动量法)
    #参1：待优化参数，参2：学习率，参3：动量系数
    optimizer=optim.SGD([w],lr=lr,momentum=0.9)

    #创建学习率衰减对象
    #1，等间隔:
    #参1：优化器对象
    #参2：step_size:间隔的轮数，多少轮调整一次学习率
    #参3：gamma:学习率衰减系数
    scheduler=optim.lr_scheduler.MultiStepLR(optimizer,step_size=50,gamma=0.5)

    #创建空列表，存训练轮数，每轮学习率
    lr_list,epoch_list=[],[]

    #循环遍历轮数，进行具体训练
    for epoch in range(epochs):
        epoch_list.append(epoch)
        lr_list.append(scheduler.get_last_lr())  #获取每等间隔轮最后的学习率
        #循环遍历批次，训练
        for batch in range(iteration):
            y_pred=w*x
            loss=(y_pred-y_true)**2
            #梯度清零+反向传播+优化器更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        #更新学习率
        scheduler.step()
    plt.plot(epoch_list,lr_list)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('MultiStepLR')
    plt.legend()
    plt.show()

#指定间隔调整学习率:lr=lr*gamma
def dm02():
    #初始化参数：初始学习率，训练轮数，每轮批次数
    lr,epochs,iteration=0.1,200,10

    y_true=torch.tensor([0])

    x=torch.tensor([1.0],dtype=torch.float)

    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float)

    #创建优化器对象(动量法)
    #参1：待优化参数，参2：学习率，参3：动量系数
    optimizer=optim.SGD([w],lr=lr,momentum=0.9)

    #创建学习率衰减对象
    #1，指定间隔:
    #参1：优化器对象
    #参2：miletones:指定要进行学习率更新的轮数
    #参3：gamma:学习率衰减系数
    # milestones=[50,100,150]
    milestones=[25,75,100,150]
    scheduler=optim.lr_scheduler.MultiStepLR(optimizer,milestones=milestones,gamma=0.5)

    #创建空列表，存训练轮数，每轮学习率
    lr_list,epoch_list=[],[]

    #循环遍历轮数，进行具体训练
    for epoch in range(epochs):
        epoch_list.append(epoch)
        lr_list.append(scheduler.get_last_lr())  #获取每等间隔轮最后的学习率
        #循环遍历批次，训练
        for batch in range(iteration):
            y_pred=w*x
            loss=(y_pred-y_true)**2
            #梯度清零+反向传播+优化器更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        #更新学习率
        scheduler.step()
    plt.plot(epoch_list,lr_list)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('MultiStepLR')
    plt.legend()
    plt.show()


#按指数调整学习率:lr=lr*gamma**epoch  ，更符合梯度下降规律
# 前期快，后期衰减慢
def dm03():
    #初始化参数：初始学习率，训练轮数，每轮批次数
    lr,epochs,iteration=0.1,200,10

    y_true=torch.tensor([0])

    x=torch.tensor([1.0],dtype=torch.float)

    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float)

    #创建优化器对象(动量法)
    #参1：待优化参数，参2：学习率，参3：动量系数
    optimizer=optim.SGD([w],lr=lr,momentum=0.9)

    #创建学习率衰减对象
    #1，指定间隔:
    #参1：优化器对象
    #参2：gamma:学习率衰减系数
    scheduler=optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.95)

    #创建空列表，存训练轮数，每轮学习率
    lr_list,epoch_list=[],[]

    #循环遍历轮数，进行具体训练
    for epoch in range(epochs):
        epoch_list.append(epoch)
        lr_list.append(scheduler.get_last_lr())  #获取每等间隔轮最后的学习率
        #循环遍历批次，训练
        for batch in range(iteration):
            y_pred=w*x
            loss=(y_pred-y_true)**2
            #梯度清零+反向传播+优化器更新参数
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        #更新学习率
        scheduler.step()
    plt.plot(epoch_list,lr_list)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('ExponentialLR')
    plt.legend()
    plt.show()

if __name__=='__main__':
    # dm01()
    # dm02()
    dm03()