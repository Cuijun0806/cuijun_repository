import os
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import jieba
from tensorflow.keras.preprocessing.text import Tokenizer
import joblib



#1，获取独热编码
def dm01():
    #准备预料
    vocbs=['周杰伦','陈奕迅','王力宏','李宗盛','夯哥']
    #实例化词汇映射器
    my_tokenizer=Tokenizer()
    #在语料上进行训练
    my_tokenizer.fit_on_texts(vocbs)

    print(my_tokenizer.word_index)

    #对每个词进行独热编码
    for vocab in vocbs:
        zero_list=[0]*len(vocbs)
        idx=my_tokenizer.word_index[vocab]-1
        zero_list[idx]=1
        print(f'{vocab}的独热编码为:{zero_list}')
    joblib.dump(my_tokenizer,'model/my_tokenizer.pkl')


#2，使用独热编码
def dm02():
    my_tokenizer=joblib.load('model/my_tokenizer.pkl')
    zero_list=[0]*len(my_tokenizer.word_index)
    vocab='夯哥'
    idx=my_tokenizer.word_index[vocab]-1
    zero_list[idx]=1
    print(f'{vocab}的独热编码为:{zero_list}')


#3，独热编码简单版
def dm03():
    #准备预料
    vocabs=['周杰伦','陈奕迅','王力宏','李宗盛','夯哥']

    #对每个词进行独热编码
    for i in range(len(vocabs)):
        zero_list=[0]*len(vocabs)
        zero_list[i]=1
        print(f'{vocabs[i]}的独热编码为:{zero_list}')

if __name__=='__main__':
    # dm01()
    # dm02()
    dm03()