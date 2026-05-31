from sklearn.linear_model import LinearRegression  #线性回归（正规方程）模型类
from sklearn.preprocessing import StandardScaler     #特征处理
from sklearn.metrics import mean_squared_error,mean_absolute_error,root_mean_squared_error   #误差评估
from sklearn.linear_model import Lasso,Ridge   #L1正则化,L2正则化（岭回归）
import numpy as np
import matplotlib.pyplot as plt

#欠拟合（特征少，模型过于简单）
def dm01_under_fitting():
    #1,准备数据
    #固定随机种子
    np.random.seed(42)
    #随机生成x轴（均匀分布），模拟特征
    x=np.random.uniform(-3,3,size=100)              #参数：最小值，最大值，生成个数
    #基于x轴，通过线性公式，随机生成y轴100个数据，模拟标签
    y=2*x**2+x+5+np.random.normal(0,1,size=100)     #参数：均值，标准差，生成个数
    #查看生成的x和y的数据
    # print(x)
    # print('-'*34)
    # print(y)
    # plt.figure(figsize=(8,5))
    # plt.scatter(x,y)
    # plt.show()

    #2,数据预处理
    X=x.reshape(-1,1)
    # print(x[:10])

    #3,特征工程（这里省略）

    #4,模型训练
    estimator = LinearRegression()       #正规方程线性回归
    estimator.fit(X,y)
    # print(f'权重：{estimator.coef_}')
    # print(f'偏置：{estimator.intercept_}')

    #5,模型预测
    y_pre=estimator.predict(X)
    plt.scatter(X,y_pre)
    plt.show()

    #6,模型评估
    # print(f'平均绝对误差：{mean_absolute_error(y,y_pre)}')
    # print(f'均方根误差：{root_mean_squared_error(y,y_pre)}')
    print(f'均方误差：{mean_squared_error(y,y_pre)}')

#正好拟合
def dm02_just_fitting():
    np.random.seed(42)
    x=np.random.uniform(-3,3,size=100)
    y=2*x**2+x+2+np.random.normal(0,1,size=100)

    #np.hstack()为矩阵左右拼接函数，矩阵行数必须一致
    #np.vstack()为矩阵上下拼接函数，矩阵列数必须一致
    X=x.reshape(-1,1)
    X2=np.hstack([X,X**2])    #将X和X**2都变为特征，可达到正好拟合效果

    estimator = LinearRegression()       #正规方程线性回归
    estimator.fit(X2,y)

    y_pre=estimator.predict(X2)

    #画图
    plt.scatter(X,y)
    #np.argsort()对输入数组进行排序，返回排序后的原数组索引
    plt.plot(np.sort(x),y_pre[np.argsort(x)],color='blue')
    plt.show()
    print(f'均方误差：{mean_squared_error(y,y_pre)}')
    print(f'权重：{estimator.coef_}')
    print(f'偏置：{estimator.intercept_}')

#过拟合(特征多模型过于复杂)
def dm03_over_fitting():
    np.random.seed(42)
    x=np.random.uniform(-3,3,size=100)
    y=2*x**2+x+2+np.random.normal(0,1,size=100)

    #np.hstack()为矩阵左右拼接函数，矩阵行数必须一致
    #np.vstack()为矩阵上下拼接函数，矩阵列数必须一致
    X=x.reshape(-1,1)
    X2=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])    #将X和X**2,X**3,X**4,X**5.....都变为特征，过拟合

    estimator = LinearRegression()       #正规方程线性回归
    estimator.fit(X2,y)

    y_pre=estimator.predict(X2)

    #画图
    plt.scatter(X,y)
    #np.argsort()对输入数组进行排序，返回排序后的原数组索引
    plt.plot(np.sort(x),y_pre[np.argsort(x)],color='blue')
    plt.show()
    print(f'均方误差：{mean_squared_error(y,y_pre)}')
    print(f'权重：{estimator.coef_}')
    print(f'偏置：{estimator.intercept_}')

#L1正则化
def dm04_l1_redularization():
    np.random.seed(41)
    x=np.random.uniform(-3,3,size=100)
    y=2*x**2+x+2+np.random.normal(0,1,size=100)

    X=x.reshape(-1,1)
    X2=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])    #将X和X**2,X**3,X**4,X**5.....都变为特征，过拟合

    #创建模型对象改为创建L1正则化对象
    # estimator = LinearRegression()       #正规方程线性回归
    estimator=Lasso(alpha=0.1)    #alpha为惩罚系数（正则化系数），默认为1.0
    estimator.fit(X2,y)

    y_pre=estimator.predict(X2)

    print(f'均方误差：{mean_squared_error(y,y_pre)}')
    #画图
    plt.figure(4)
    plt.scatter(X,y)
    plt.plot(np.sort(x),y_pre[np.argsort(x)],color='red')
    # plt.show()

#L2正则化
def dm05_l2_redularization():
    np.random.seed(41)
    x=np.random.uniform(-3,3,size=100)
    y=2*x**2+x+2+np.random.normal(0,1,size=100)

    X=x.reshape(-1,1)
    X2=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])    #将X和X**2,X**3,X**4,X**5.....都变为特征，过拟合

    #创建模型对象改为创建L2正则化对象
    # estimator = LinearRegression()       #正规方程线性回归
    estimator=Ridge(alpha=0.1)    #alpha为惩罚系数（正则化系数），默认为1.0
    estimator.fit(X2,y)

    y_pre=estimator.predict(X2)

    print(f'均方误差：{mean_squared_error(y,y_pre)}')
    #画图
    plt.figure(4)
    plt.scatter(X,y)
    plt.plot(np.sort(x),y_pre[np.argsort(x)],color='blue')
    # plt.show()

if __name__=='__main__':
    # dm01_under_fitting()
    # dm02_just_fitting()
    # dm03_over_fitting()
    dm04_l1_redularization()
    dm05_l2_redularization()
    plt.show()   #在所有制图后统一使用plt.show()可展示所有图
