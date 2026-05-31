import os
os.environ["OMP_NUM_THREADS"]="1"   #消除警告
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs   #生成模拟聚类数据集的函数
from sklearn.metrics import calinski_harabasz_score,silhouette_score  #评价指标(CH,SC)，值越大，聚类效果越好
import pandas as pd

'''
#返回值x为样本特征矩阵，y为每个样本的真实簇标签
x,y=make_blobs(n_samples=1000,          #总样本数
               n_features=2,            #特征维数
               centers=[[-1,-1],[0,0],[1,1],[2,2]], #簇数
               cluster_std=[0.4,0.2,0.2,0.2],       #每簇离散程度（标准差）
               random_state=42)
plt.figure(1)
plt.scatter(x[:,0],x[:,1],c=y,marker='o')

estimator=KMeans(n_clusters=4,random_state=42)
estimator.fit(x)
y_pre=estimator.predict(x)
plt.figure(2)
plt.scatter(x[:,0],x[:,1],c=y_pre,marker='o')
# plt.show()
print(calinski_harabasz_score(x,y_pre))
'''
#加载数据集
data=pd.read_csv('./data/customers.csv')

#数据预处理
x=data.iloc[:,3:5]

# 评估指标，找最优K
sse_list=[]
sc_list=[]

for k in range(2,20):
    estimator=KMeans(n_clusters=k,max_iter=100,random_state=42)
    estimator.fit(x)
    y_pre=estimator.predict(x)
    sc_list.append(silhouette_score(x,y_pre))
    sse_list.append(estimator.inertia_)

# plt.figure(1,figsize=(8,4))
# plt.plot(range(2,20),sc_list,c='blue',label='sc')   #越大越好
# plt.figure(2,figsize=(8,4))
# plt.plot(range(2,20),sse_list,c='red',label='sse')  #越小越好
# plt.show()
# 发现K=5聚类最好

estimator=KMeans(n_clusters=5,max_iter=100,random_state=42)
estimator.fit(x)
y_pre=estimator.predict(x)

plt.figure()
plt.scatter(x.iloc[:,0],x.iloc[:,1],c=y_pre,marker='o')
plt.scatter(estimator.cluster_centers_[:,0],estimator.cluster_centers_[:,1],s=50,c='red')
plt.legend(loc=7)   #图例位置
plt.show()
