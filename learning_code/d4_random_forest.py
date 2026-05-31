import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier  #随机森林算法（分类器）
from sklearn.ensemble import AdaBoostClassifier   #adaboost分类算法
from sklearn.model_selection import GridSearchCV   #网格搜索
import xgboost
'''
estimator=RandomForestClassifier()   #默认参数：弱学习器的个数n_estimators=100,树最大深度max_depth=None（无限制）
param_dict={'n_estimators':[30,50,60,90,110],'max_depth':[2,3,5,7]}
estimator=GridSearchCV(estimator,param_dict,cv=4)   #网格搜索
'''
