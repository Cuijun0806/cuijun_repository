#导包
import numpy as pd
import pandas as pd

#该工具类的目的：数据预处理，时间格式化

def data_preprocessing(filename):
    data=pd.read_csv(filename)

    #时间格式化，转为：%Y-%m-%d %H:%M:%S
    data['time']=pd.to_datetime(data['time']).dt.strftime('%Y-%m-%d %H:%M:%S')
    # print(data.head)

    #按时间升序排列
    data.sort_values('time',ascending=True,inplace=True)

    #去重
    data.drop_duplicates(inplace=True)

    #打印返回
    # print(data)
    return data


# if __name__=='__main__':
#     data_preprocessing('../final_case/fig/train.csv')
