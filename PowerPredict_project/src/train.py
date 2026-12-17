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
    ax4.set_title('工作日和周末平均负荷')
    ax4.set_xlabel('日期类型')

    os.makedirs('fig', exist_ok=True)
    plt.savefig('fig/total_condition.png')
    plt.show()


#特征工程
def feature_engineering(data,logger):
    # Fixed feature schema shared with the prediction script.
    feature_data = data.copy()
    # Normalize before sorting/deduplicating: lexical order is not temporal
    # order for dates such as 2025/1/2 and 2025/1/10.
    feature_data['time'] = pd.to_datetime(feature_data['time'], format='mixed', errors='raise')
    if feature_data['time'].isna().any():
        raise ValueError('Missing timestamps are not valid observations')
    feature_data = feature_data.sort_values('time').reset_index(drop=True)
    if feature_data['time'].duplicated().any():
        raise ValueError('Duplicate timestamps must be resolved before training')
    timestamps = feature_data['time']
    feature_columns = (
        [f'hour_{h:02d}' for h in range(24)]
        + [f'month_{m:02d}' for m in range(1, 13)]
        + ['前一小时', '前二小时', '前三小时', 'yesterday_load']
    )
    for h in range(24):
        feature_data[f'hour_{h:02d}'] = (timestamps.dt.hour == h).astype(int)
    for m in range(1, 13):
        feature_data[f'month_{m:02d}'] = (timestamps.dt.month == m).astype(int)
    history = pd.Series(feature_data['power_load'].to_numpy(), index=timestamps)
    for hours, name in zip((1, 2, 3, 24), feature_columns[-4:]):
        # Use actual timestamps, rather than assuming each row is one hour apart.
        feature_data[name] = (timestamps - pd.Timedelta(hours=hours)).map(history)
    feature_data = feature_data.dropna(subset=feature_columns + ['power_load'])
    feature_data['time'] = feature_data['time'].dt.strftime('%Y-%m-%d %H:%M:%S')
    logger.info('Valid feature rows: %s', len(feature_data))

    return feature_data,feature_columns

#模型训练,评估，保存
def model_train(data,features,logger):
    data = data.sort_values('time')
    x, y = data[features], data['power_load']
    if len(data) < 5:
        raise ValueError('Insufficient valid rows for chronological evaluation')
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, shuffle=False
    )
    estimator = XGBRegressor(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
    )
    estimator.fit(x_train, y_train)
    y_pre = estimator.predict(x_test)

    # Baselines use only actual observations available before the prediction time.
    for name, pred in (
        ('XGBoost', y_pre),
        ('Persistence (1h)', x_test['前一小时']),
        ('Seasonal persistence (24h)', x_test['yesterday_load']),
    ):
        metrics = {
            'MSE': mean_squared_error(y_test, pred),
            'RMSE': root_mean_squared_error(y_test, pred),
            'MAE': mean_absolute_error(y_test, pred),
            'MAPE': mean_absolute_percentage_error(y_test, pred),
        }
        logger.info('%s: %s', name, metrics)
        print(name, metrics)

    # This model is fitted only on the earlier training partition.
    os.makedirs('model', exist_ok=True)
    joblib.dump(estimator, 'model/power_load_model.pkl')


#测试
if __name__=='__main__':
    pm=PowerLoadModel()
    #查看数据分布
    ana_data(pm.data_sourse)
    #特征工程
    feature_data,feature_columns=feature_engineering(pm.data_sourse,pm.logfile)
    #模型训练
    model_train(feature_data,feature_columns,pm.logfile)

