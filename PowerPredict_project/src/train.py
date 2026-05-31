import sys
import os
sys.path.insert(0,os.path.dirname(os.path.dirname(__file__)))   #添加路径，用于导包

import pandas as pd
import matplotlib.pyplot as plt
import datetime
from utils.log import Logger
from utils.common import data_preprocessing
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error,root_mean_squared_error,mean_absolute_percentage_error
import joblib

plt.rcParams['font.family'] = 'SimHei'    #避免画图使用中文出错
plt.rcParams['font.size'] = 15

#定义电力负荷模型类，配置日志，获取数据源
class PowerLoadModel():
    def __init__(self):
        logfile_name='train'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')
        self.logfile=Logger("",logfile_name).get_logger()
        # self.logfile.info('开始创建对象了')
        self.data_sourse=data_preprocessing('data/train.csv')

#查看数据整体分布情况
def ana_data(data):
    ana_data=data.copy()
    # ana_data.info()
    #创建画布
    fig=plt.figure(figsize=(20,40))
    #添加子图
    # 负荷整体分布情况
    ax1=fig.add_subplot(411)
    ax1.hist(ana_data['power_load'],bins=100)  #直方图，100个区间
    ax1.set_title('负荷整体分布情况')
    ax1.set_xlabel('负荷')

    #各小时平均负荷趋势，一天的变化
    ana_data['hour']=ana_data['time'].str[11:13]
    hour_load_mean=ana_data.groupby(['hour'],as_index=False)['power_load'].mean()
    ax2=fig.add_subplot(412)
    ax2.plot(hour_load_mean['hour'],hour_load_mean['power_load'])
    ax2.set_title('各小时平均负荷趋势')
    ax2.set_xlabel('小时')

    #各月份平均负荷趋势，一年的变化
    ana_data['month']=ana_data['time'].str[5:7]
    month_load_mean=ana_data.groupby(['month'],as_index=False)['power_load'].mean()
    ax3=fig.add_subplot(413)
    ax3.plot(month_load_mean['month'],month_load_mean['power_load'])
    ax3.set_title('各月份平均负荷趋势')
    ax3.set_xlabel('月份')

    #工作日和周末平均负荷
    ana_data['weekday']=ana_data['time'].apply(lambda x:pd.to_datetime(x).weekday())
    ana_data['holiday']=ana_data['weekday'].apply(lambda x:1 if x in [5,6] else 0)
    work_load_mean=ana_data[ana_data['holiday']==0].power_load.mean()
    holiday_load_mean=ana_data[ana_data['holiday']==1].power_load.mean()
    ax4=fig.add_subplot(414)
    ax4.bar(['工作日','周末'],[work_load_mean,holiday_load_mean])
    ax3.set_title('工作日和周末平均负荷')
    ax3.set_xlabel('月份')

    plt.savefig('../final_case/fig/total_condition.png')
    plt.show()


#特征工程
def feature_engineering(data,logger):
    feature_data=data.copy()
    feature_data['hour']=feature_data['time'].str[11:13]
    feature_data['month']=feature_data['time'].str[5:7]
    #热编码处理
    hour_month_data=pd.get_dummies(feature_data[['hour','month']])
    feature_data=pd.concat([feature_data,hour_month_data],axis=1)
    #提取相近时间窗口的负荷特征(滑动窗口)
    load_1h_data=feature_data['power_load'].shift(1)   #滑动一行
    load_2h_data=feature_data['power_load'].shift(2)   #滑动二行
    load_3h_data=feature_data['power_load'].shift(3)   #滑动三行
    #拼接到一起
    load_shift_data=pd.concat([load_1h_data,load_2h_data,load_3h_data],axis=1)
    load_shift_data.columns=['前一小时','前二小时','前三小时']
    feature_data=pd.concat([feature_data,load_shift_data],axis=1)
    #提取昨日同时刻负荷特征
    feature_data['yesterday_time']=feature_data['time'].apply(lambda x:(pd.to_datetime(x)-datetime.timedelta(days=1)).strftime('%Y-%m-%d %H:%M:%S'))
    time_load_dict=feature_data.set_index('time')['power_load'].to_dict()
    feature_data['yesterday_load']=feature_data['yesterday_time'].apply(lambda x:time_load_dict.get(x))

    # feature_data.info()
    #剔除空样本
    feature_data=feature_data.dropna()

    #整理时间特征并返回
    feature_columns=list(hour_month_data.columns)+list(load_shift_data.columns)+['yesterday_load']

    return feature_data,feature_columns

#模型训练,评估，保存
def model_train(data,features,logger):
    x=data[features]
    y=data['power_load']
    # print(x.head(10))
    # print(y.head(10))
    x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.2,random_state=42)

    # logger.info('------网格搜索+交叉验证  寻找最优超参组合------')
    # param_dict={
    #     'n_estimators':[50,100,150,200],
    #     'max_depth':[3,5,6,7],
    #     'learning_rate':[0.01,0.1]
    # }
    # #模型对象
    # estimator=XGBRegressor()
    # #网格搜索
    # gs=GridSearchCV(estimator=estimator,param_grid=param_dict,cv=5)
    # gs.fit(x_train,y_train)

    # #打印最优超参
    # logger.info(f'最优参数组合：{gs.best_params_}')
    # logger.info(f'结束时间：{datetime.datetime.now()}')

    estimator=XGBRegressor(n_estimators=100,max_depth=5,larning_rate=0.1)
    estimator.fit(x_train,y_train)
    y_pre=estimator.predict(x_test)

    #模型评估
    print(f'均方误差：{mean_squared_error(y_test,y_pre)}')
    print(f'均方根误差：{root_mean_squared_error(y_test,y_pre)}')
    print(f'平均绝对误差：{mean_absolute_error(y_test,y_pre)}')
    print(f'平均绝对百分比误差：{mean_absolute_percentage_error(y_test,y_pre)}')

    #模型保存
    joblib.dump(estimator,'model/power_load_model.pkl')


#测试
if __name__=='__main__':
    pm=PowerLoadModel()
    #查看数据分布
    ana_data(pm.data_sourse)
    #特征工程
    feature_data,feature_columns=feature_engineering(pm.data_sourse,pm.logfile)
    #模型训练
    model_train(feature_data,feature_columns,pm.logfile)

