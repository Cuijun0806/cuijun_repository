import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor   #分类决策树，回归决策树
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree      #树可视化
'''
#....省略
estimator=DecisionTreeClassifier(max_depth=10)   #max_depth为决策树的最大深度
#....省略
plt.figure(figsize=(30,20))   #保存分辨率为3000*2000
plot_tree(estimator,filled=True,max_deepth=10)
plt.savefig('图片保存路径')
plt.show()
'''


#决策回归树
x_train=np.array(list(range(1,11))).reshape(-1,1)
y_train=np.array([5.56,5.7,5.91,6.4,6.8,7.05,8.9,8.7,9,9.05])

estimator1=LinearRegression()
estimator2=DecisionTreeRegressor(max_depth=1)
estimator3=DecisionTreeRegressor(max_depth=3)

estimator1.fit(x_train,y_train)
estimator2.fit(x_train,y_train)
estimator3.fit(x_train,y_train)

x_test=np.arange(0,10,0.1).reshape(-1,1)

y_pre1=estimator1.predict(x_test)
y_pre2=estimator2.predict(x_test)
y_pre3=estimator3.predict(x_test)

# plt.scatter(x_train,y_train,c='gray')

# plt.plot(x_test,y_pre1,c='red',label='LinearRegression')
# plt.plot(x_test,y_pre2,c='blue',label='Max_depth=1')
# plt.plot(x_test,y_pre3,c='green',label='Max_depth=3')
# plt.legend()
plot_tree(estimator3,filled=True)
plt.show()