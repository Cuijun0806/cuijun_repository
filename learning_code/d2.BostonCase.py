from sklearn.linear_model import LinearRegression,SGDRegressor   #线性回归（正规方程）和梯度下降模型类
from sklearn.preprocessing import StandardScaler     #特征处理
from sklearn.model_selection import train_test_split  #数据集划分
from sklearn.metrics import mean_squared_error,mean_absolute_error,root_mean_squared_error   #误差评估
from sklearn.linear_model import Ridge,RidgeCV
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#1,加载Boston房价数据集
data_url='http://lib.stat.cmu.edu/datasets/boston'
raw_df=pd.read_csv(data_url,sep="\s+",skiprows=22,header=None)   #跳过前22行数据
x=np.hstack([raw_df.values[::2,:],raw_df.values[1::2,:2]])   #特征数据 
y=raw_df.values[1::2,2]    #目标数据

#划分数据集
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=22)

#标准化
transfer=StandardScaler()
x_train_new=transfer.fit_transform(x_train)
x_test_new=transfer.transform(x_test)

#模型训练
#正规方程算法
estimator1=LinearRegression()
estimator1.fit(x_train_new,y_train)
y_pre1=estimator1.predict(x_test_new)   #预测
# print(f'1权重{estimator1.coef_}')
# print(f'1偏置{estimator1.intercept_}')

#梯度下降算法
estimator2=SGDRegressor()
estimator2.fit(x_train_new,y_train)
y_pre2=estimator2.predict(x_test_new)   #预测
# print(f'2权重{estimator2.coef_}')
# print(f'2偏置{estimator2.intercept_}')

# print(x_test)
# print(y_train[:20])
# print(y_test)
# plt.figure(1)
# plt.scatter(y_test,y_pre1,color='red')
# plt.scatter(y_test,y_pre2,color='blue')
# plt.show()

#模型评估
print(f'均方误差{mean_squared_error(y_test,y_pre1)}')
print(f'均方误差{mean_squared_error(y_test,y_pre2)}')
print(f'均方根误差{root_mean_squared_error(y_test,y_pre1)}')
print(f'均方根误差{root_mean_squared_error(y_test,y_pre2)}')
print(f'平均绝对误差{mean_absolute_error(y_test,y_pre1)}')
print(f'平均绝对误差{mean_absolute_error(y_test,y_pre2)}')