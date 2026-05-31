from sklearn.linear_model import LinearRegression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


#1,准备数据
x_train=np.array([[160],[166],[172],[174],[180]])
y_train=np.array([55,57.5,60,60.8,63.3])
x_test=np.array([[173],[170],[190]])

#2，数据预处理   这里量纲一样，不需要

#3，特征工程（特征提取，特征预处理），这里不需要

#4，模型训练
estimator = LinearRegression()
estimator.fit(x_train,y_train)     #可查看权重和偏置
print(f'权重{estimator.coef_}')
print(f'偏置{estimator.intercept_}')

#5,模型预测
y_pre=estimator.predict(x_test)
print(y_pre)

#6,直观图
plt.scatter(x_train,y_train)
plt.scatter(x_test,y_pre,colorizer='r')
plt.show()