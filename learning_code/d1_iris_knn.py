from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy as sc

#1,定义函数，加载花数据集，并查看数据集
def dm01_loadiris():
    #加载数据集
    iris_data=load_iris()
    #查看数据集
    print(f'数据特征：{iris_data.data[:5]}')
    print(f'数据标签：{iris_data.target[:5]}')
    print(f'数据标签名称：{iris_data.target_names}')
    print(f'数据特征名称：{iris_data.feature_names}')

# 2,定义函数绘制数据集的散点图
def dm02_show_iris():
    #加载数据集
    iris_data=load_iris()
    #把数据集封装为dataframe
    iris_df=pd.DataFrame(iris_data.data,columns=iris_data.feature_names)
    #增加表签列
    iris_df['label']=iris_data.target
    #绘制散点图
    sns.lmplot(data=iris_df,x='sepal length (cm)',y='sepal width (cm)',hue='label',fit_reg=False)  #fit_reg为设置回归直线开关，默认开启
    plt.title('iris data')
    plt.show()

# 3,数据集划分
def dm03_traintest_split():
    #加载数据集
    iris_data=load_iris()
    #数据预处理：从数据集中按8：2比例,切分训练集和测试集
    #函数参数：参1：特征数据，参2：标签数据，参3：测试集的比例，参4：设置随机种子，固定切分结果
    #返回值：训练集的特征数据，测试集的特征数据，训练集的标签数据，测试集的标签数据
    x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.2,random_state=22)
    print(len(x_train))
    print(len(x_test))

# 4,KNN（分类模型）
def dm04_ml():
    #加载数据集
    iris_data=load_iris()
    #数据预处理：从数据集中按8：2比例,切分训练集和测试集
    x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.2,random_state=23)
    #标准化
    transfer=StandardScaler()
    x_train_new=transfer.fit_transform(x_train)    #fit.transform不仅标准化，还计算均值和方差
    x_test_new=transfer.transform(x_test)          #transform中测试集标准化使用训练集的均值和方差
    #KNN模型
    estimator = KNeighborsClassifier(n_neighbors=3)
    estimator.fit(x_train_new,y_train)
    y_pre=estimator.predict(x_test_new)
    print(y_pre)
    print(y_test)
    #自定义数据集
    # mydata=np.array([[4.3,2.0,1.0,0.1],[7.9,4.4,6.9,2.5],[5.9,3.6,4.3,1.6]])
    # mydata_new=transfer.transform(mydata)
    # mydata_pre=estimator.predict(mydata_new)
    # print(mydata_pre)
    #模型评估
    #1，基于训练集的特征与训练集的标签，不常用，因为训练集是机器已熟知的数据
    print(f'正确率：{estimator.score(x_train_new,y_train)}')
    # 基于训练集的特征与训练集的标签，常用，因为数据全新未知
    print(f'正确率：{estimator.score(x_test_new,y_test)}')
    #2，基于测试集的标签与预测结果进行评分
    print(f'正确率：{accuracy_score(y_test,y_pre)}')

if '__main__'==__name__:
    # dm01_loadiris()
    # dm02_show_iris()
    # dm03_traintest_split()
    dm04_ml()