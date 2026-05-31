#导包
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score  #混淆矩阵,精确率，召回率,F1值
from sklearn.metrics import roc_auc_score,roc_curve,classification_report  #计算auc，计算FPR和TPR
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

def data_preprocess_visual_model():
    #数据加载
    data=pd.read_csv('./data/churn.csv')
    # data.info()   #查看数据大致内容
    #Churn和gender为字符串，所以要做one-hot独热编码处理，可以将分类字符串转换为0，1
    data=pd.get_dummies(data,columns=['Churn','gender'])
    # print(data.head(5))
    # data.info()
    #删除one-hot处理后无用的列
    data.drop(['Churn_No','gender_Male'],axis=1,inplace=True)
    #修改标签名
    data.rename(columns={'Churn_Yes':'flag'},inplace=True)
    # data.info()


    sns.countplot(data=data,y='Contract_Month',hue='flag')
    # plt.show()


    x=data[['Contract_Month','internet_other','PaymentElectronic']]
    y=data['flag']
    x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.3,random_state=42)
    estimator=LogisticRegression(solver='liblinear',penalty='l2',C=1.0)
    estimator.fit(x_train,y_train)
    y_pre=estimator.predict(x_test)
    print(f'测试前评估准确度：{estimator.score(x_test,y_test)}')
    print(f'测试后评估准确度：{accuracy_score(y_pre,y_test)}')
    #AUC值
    print(f'AUC值{roc_auc_score(y_test,y_pre)}')
    #分类评估报告
    print(f'分类评估报告:\n{classification_report(y_test,y_pre)}')


if '__main__'==__name__:
    data_preprocess_visual_model()