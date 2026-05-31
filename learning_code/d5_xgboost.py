import joblib   #保存和加载模型
import numpy as np
import pandas as pd
import xgboost as xgb
from collections import Counter  #统计数据
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold   #分层K折交叉验证
from sklearn.metrics import classification_report
from sklearn.utils import class_weight
from sklearn.preprocessing import LabelEncoder

def model_use():
    classer_weights=class_weight.compute_sample_weight(class_weight='balanced',y=y_train)

    #object='multi:softmax'多分类模型
    estimator=xgb.XGBClassifier(n_estimators=100,object='multi:softmax',eval_metric='merror',
                                eta=0.1,use_label_encoder=False,random_state=42)
    estimator.fit(x_train,y_train,sample_weight=classer_weights)

if '__main__'==__name__:
    #加载数据
    data = pd.read_csv('./data/红酒品质分类.csv')
    # data.info()

    #数据预处理
    x=data.iloc[:,:-1]
    y=data.iloc[:,-1]
    # print(Counter(y))   #查看数据分类数量
    le=LabelEncoder()
    y=le.fit_transform(y)   #会把标签从3-8映射到0-5(XGBoost必要)

    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)   #最后一个参数：参考数据集的标签分布抽样

    #特征工程

    #模型训练
    

    #object='multi:softmax'多分类模型
    estimator=xgb.XGBClassifier(n_estimators=100,object='multi:softmax',random_state=42)
    estimator.fit(x_train,y_train)

    #模型预测
    y_pre=estimator.predict(x_test)

    #模型评估
    print(f'准确率：{estimator.score(x_test,y_test)}')

    #保存模型
    joblib.dump(estimator,'./model/xgboost_model.pkl')