#图像基本概念
import numpy as np
import matplotlib.pyplot as plt

#定义全黑图片，像素0-255：黑-白
#  H,W,C：高度，宽度，通道
img1=np.zeros((200,100,3))
img2=np.ones((200,100,3))*128
img3=np.concatenate((img1,img2),axis=1)
# plt.imshow(img3)

img4=plt.imread(r'C:\Users\cjjj\Desktop\code_learning\DL\data\img.jpg')
# plt.imshow(img4)

img5=plt.imread(r'C:\Users\cjjj\Desktop\code_learning\DL\data\a.jpg')
plt.imshow(img5)


plt.show()