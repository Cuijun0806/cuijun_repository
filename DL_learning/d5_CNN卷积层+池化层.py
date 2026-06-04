#卷积层API  用于提取图像局部特征，获取：特征图（feature map）
#池化层API：降低维度，减少计算量和内存消耗，提高模型的鲁棒性

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

def dm01():
    img = plt.imread('./data/a.jpg')
    # print(type(img))

    #把图像的形状（高，宽，通道）改为（通道，高，宽）
    img2 = torch.tensor(img,dtype=torch.float)
    img2 = img2.permute(2,0,1)   #转换维度
    # print(img2.shape)

    #增加维度，变为一张三通道的640*640图,即在0维上增加一个维度
    img3 = img2.unsqueeze(dim=0)
    # print(img3.shape)   (1,3,640,640)


###创建卷积层对象，提取特征图
    #参数：输入通道数（卷积核通道数），输出通道数（卷积核个数），卷积核尺寸，步长，填充
    conv = nn.Conv2d(3,4,3,2,0)
    conv_img = conv(img3)
    img4 = conv_img[0]
    # print(img4.shape)


    img5 = img4.permute(1,2,0) 
    # print(img5.shape)

    #转为numpy要先断梯度.detach()
    feature1 = img5[:,:,0].detach().numpy()
    feature2 = img5[:,:,1].detach().numpy()
    feature3 = img5[:,:,2].detach().numpy()
    
    plt.imshow(feature1)
    plt.show()

def dm02():
    img = plt.imread('./data/img.jpg')
    # print(type(img))

    #把图像的形状（高，宽，通道）改为（通道，高，宽）
    img2 = torch.tensor(img,dtype=torch.float)
    img2 = img2.permute(2,0,1)   #转换维度
    # print(img2.shape)

    #增加维度，变为一张三通道的640*640图,即在0维上增加一个维度
    img3 = img2.unsqueeze(dim=0)
    # print(img3.shape)   (1,3,640,640)


###创建池化层对象，压缩特征图(分为最大池化和平均池化)
    #参数：池化核尺寸，步长，填充
    pool1 = nn.MaxPool2d(3,2,0)
    pool2 = nn.AvgPool2d(3,2,0)

    pool_img1 = pool1(img3)
    img4 = pool_img1[0]
    # print(img4.shape)
    pool_img2 = pool2(img3)
    img6 = pool_img2[0]


    img5 = img4.permute(1,2,0) 
    # print(img5.shape)
    img7 = img6.permute(1,2,0) 
    # print(img7.shape)

    #转为numpy要先断梯度.detach()
    feature1 = img5[:,:,0].detach().numpy()
    feature2 = img5[:,:,1].detach().numpy()
    feature3 = img5[:,:,2].detach().numpy()

    feature4 = img7[:,:,0].detach().numpy()
    feature5 = img7[:,:,1].detach().numpy()
    feature6 = img7[:,:,2].detach().numpy()

    # plt.imshow(feature1)
    # plt.show()
    # plt.imshow(feature2)
    # plt.show()
    # plt.imshow(feature3)
    # plt.show()
    plt.imshow(feature4)
    plt.show()
    # plt.imshow(feature5)
    # plt.show()
    # plt.imshow(feature6)
    # plt.show()

def dm03():
    inputs=torch.tensor([
        [[0,1,2],
        [3,5,7],
        [4,6,5]],
        [[0,1,2],
        [3,5,7],
        [4,6,5]]
        ])
    # print(inputs.shape)
    inputs=inputs.type(torch.float)
    inputs1 = inputs.unsqueeze(dim=0)
    # print(inputs1.shape)

###创建池化层对象，压缩特征图(分为最大池化和平均池化)
    #参数：池化核尺寸(列表或整数)，步长，填充
    pool1=nn.MaxPool2d(2,1,0)
    outputs1=pool1(inputs1)
    print(outputs1)
    pool2=nn.AvgPool2d(2,1,0)
    outputs2=pool2(inputs1)
    print(outputs2)



if __name__=='__main__':
    # dm01()
    # dm02()
    dm03()