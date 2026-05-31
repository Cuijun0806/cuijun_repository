#导包
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score  #混淆矩阵,精确率，召回率,F1值
from sklearn.metrics import roc_auc_score,roc_curve  #计算auc，计算FPR和TPR
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
#数据加载
data=pd.read_csv('./data/breast-cancer-wisconsin.csv')
# data.info()   #查看数据大致内容

#数据预处理，把数据集空值（问号）删除
data.replace('?',np.nan,inplace=True)   #inplace=True为改变源数据，默认为False
data.dropna(axis=0,inplace=True)      #axis=0为按缺失值的行删除

#特征工程
x=data.iloc[:,1:-1]        #切片包左不包右，取到倒数第二行,iloc取的是pd的data的数据行，第0行为属性行，第0列为索引列，剩下的是数据
y=data['Class']   #通过索引列属性获得列

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)


transfer=StandardScaler()
x_train_new=transfer.fit_transform(x_train)
x_test_new=transfer.transform(x_test)

#模型训练
"""
创建逻辑回归模型对象，
参1：优化方法，liblinear适合小数据集训练更快,sag和saga适合大数据集更快
参2：正则化，sag和saga支持l2或无正则化，liblinear和saga支持L1正则化
参3：正则化力度,相当于惩罚系数
默认将类别少的当正例
"""
estimator=LogisticRegression(solver='liblinear',penalty='l2',C=1.0)   
estimator.fit(x_train_new,y_train)

#模型预测
y_pre=estimator.predict(x_test_new)

#模型评估(逻辑回归不能使用准确率来评估)
# print(f'预测前评估，正确率：{estimator.score(x_test,y_test)}')
# print(f'预测后评估，正确率：{accuracy_score(y_test,y_pre)}')

#使用混淆矩阵，计算精确率，召回率，F1值
label=[4,2]     #正例在前，反例在后
result1=confusion_matrix(y_test,y_pre,labels=label)
print(f'混淆矩阵：{result1}')
#pos_label=4指定反例
result2=precision_score(y_test,y_pre,pos_label=4)
print(f'精确率：{result2}')
result3=recall_score(y_test,y_pre,pos_label=4)
print(f'召回率：{result3}')
result4=f1_score(y_test,y_pre,pos_label=4)
print(f'f1值：{result4}')
