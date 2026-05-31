import jieba  #分词器
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer    #词频统计包，把评论内容转为词频矩阵
from sklearn.naive_bayes import MultinomialNB       #朴素贝叶斯

df=pd.read_csv('./data/书籍评价.csv',encoding='gbk')
# df.info()

df['labels']=np.where(df['评价']=='好评',1,0)
# print(df.head(10))

y=df['labels']

#jieba分词
# print(jieba.lcut('我爱你，你爱我'))

#'连接符'.join(可迭代对象)   返回可迭代对象拼接后的新字符串
comment_list=[','.join(jieba.lcut(line)) for line in df['内容']]
# print(comment_list)

with open('./data/stopwords.txt','r',encoding='utf-8') as src_f:
    stopwords_list=src_f.readlines()
    stopwords_list=[line.strip() for line in stopwords_list]   #删除转义空白符，可指定
    stopwords_list=list(set(stopwords_list))    #用集合去重，再转为列表

#从评论词中删除停用词stopwords
transfer=CountVectorizer(stop_words=stopwords_list)
#形成词频矩阵
x=transfer.fit_transform(comment_list)
x=x.toarray()
print(x.shape)

#模型训练
x_train=x[1:10,:]
y_train=y[1:10]
x_test=x[10:,:]
y_test=y[10:]
estimator=MultinomialNB()
estimator.fit(x_train,y_train)
y_pre=estimator.predict(x)
print(estimator.score(x_test,y_test))

plt.plot(y,y_pre)
plt.show()


