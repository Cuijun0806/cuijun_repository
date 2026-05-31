from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy as sc

iris_data=load_iris()

x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.15,random_state=23)

transfer=StandardScaler()
x_train_new=transfer.fit_transform(x_train) 
x_test_new=transfer.transform(x_test) 

estimator = KNeighborsClassifier()
param_dict = {'n_neighbors':[i for i in range(1,20,2)]}

#网格搜索+交叉验证
estimator=GridSearchCV(estimator,param_dict,cv=4)   #cv确定交叉验证分组
estimator.fit(x_train_new,y_train)
print(f'最有超参组合：{estimator.best_params_}')
print(f'具体交验结果：{estimator.cv_results_}')

