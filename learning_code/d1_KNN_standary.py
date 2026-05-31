#KNN算法
#1,导包
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor
import numpy as np
import pandas as pd
import matplotlib as mpt
import scipy as sc
#2,准备数据集
x_train=[[0,0],[1,1],[2,2],[3,3],[4,4]]      #训练集特征数据
y_train=[0,0,1,1,3]              #训练集标签数据
x_test=[[3.5,3.9]]                   #测试集特征数据
#3,创建（KNN分类模型）模型对象
estimator1 = KNeighborsClassifier(n_neighbors=3)
# 创建（KNN回归模型）模型对象
estimator2 = KNeighborsRegressor(n_neighbors=3)
#4,模型训练（拟合）
estimator1.fit(x_train,y_train)
estimator2.fit(x_train,y_train)
#5,模型预测
y_pre1=estimator1.predict(x_test)
y_pre2=estimator2.predict(x_test)
# print(f'分类预测值为：{y_pre1}')
# print(f'回归预测值为：{y_pre2}')


#归一化:(x-min)/(max-min)
#1,导包
from sklearn.preprocessing import MinMaxScaler
#2,准备数据
x_train2=np.array([[90,2,10,40],[60,4,15,45],[75,3,13,46]])
#3,创建归一化对象
#feature_range为归一化后数据范围
transfer=MinMaxScaler(feature_range=(1,2))
#4,对原数据进行归一化
x_train2_new=np.round(transfer.fit_transform(x_train2),2)     #round函数不对列表起作用，但可使用numpy数组，使用np.round函数
#4,打印归一化后的数据
# print('归一化后的数据为:\n')
# print(x_train2_new)



#标准化:(x-mean)/sta
#1,导包
from sklearn.preprocessing import StandardScaler
#2,准备数据集（归一化前的数据）
x_train3=np.array([[90,2,10,40],[60,4,15,45],[75,3,13,46]])
#3,创建标准化对象
transfer2=StandardScaler()
#4,对原数据进行标准化处理
x_train3_new=transfer2.fit_transform(x_train3)
#4,打印标准化后的数据
print('标准化后的数据为:\n')
print(x_train3_new)
#5,打印数据集的均值和方差,标准差
print(transfer2.mean_)
print(transfer2.var_)
print(transfer2.scale_)