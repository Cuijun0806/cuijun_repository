'''
演示jieba分词库的应用
分词过程=找到分节符的过程
每个分词结果=1个Token
  常见分词器包：
    jieba:精确模式，全模式，搜索引擎模式，支持繁体字符，用户自定义字典
    IK分词器
    SnowNLP:基于概率算法的中文nlp工具包

jieba:支持精确模式，全模式（穷尽所有分词组合），搜索引擎模式，支持繁体字符，支持用户自定义字典
不同的分词模式，分词细度不同
'''
# import os
# # 放行OpenMP多库加载，解决libiomp5md.dll重复报错
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# # 可选：限定OMP线程数，减少多线程冲突
# os.environ["OMP_NUM_THREADS"] = "1"
import jieba
import jieba.posseg as pseg   #词性标注包

#精确模式分词：nlp常用，cut_all=False
def dm01():
    #1,定义带分词的文本内容
    content='今天是个好日子，天气晴朗，温度适宜，让我们一起出去尽情地玩耍吧'

    #2，使用jieba进行精确模式（默认模式）的分词
    result1=jieba.cut(content,cut_all=False)   #cut返回生成器，需要list转为列表

    print(next(result1))
    print(next(result1))   #next会让分词结果中指针后移，下次遍历从指针位置开始
    print(f'result1:{list(result1)}')    #list()中反复调用next()

    #lcut()支持繁体字
    result2=jieba.lcut(content,cut_all=False)   #lcut直接返回列表,cut_all=False表示精确模式
    
    print(f'result2:{result2}')

#全模式分词：用于找关键词,cut_all=True
def dm02():
    #1,定义带分词的文本内容
    content='今天是个好日子，天气晴朗，温度适宜，让我们一起出去尽情地玩耍吧'

    #2，使用jieba进行精确模式（默认模式）的分词
    result1=jieba.cut(content,cut_all=True)   #cut返回生成器，需要list转为列表

    print(next(result1))
    print(next(result1))   #next会让分词结果中指针后移，下次遍历从指针位置开始
    print(f'result1:{list(result1)}')    #list()中反复调用next()

    result2=jieba.lcut(content,cut_all=True)   #lcut直接返回列表
    
    print(f'result2:{result2}')

#搜索引擎模式：常用于文本匹配,用户搜索
def dm03():
    content='今天是个好日子，天气晴朗，温度适宜，让我们一起出去尽情地玩耍吧'
    result=jieba.cut_for_search(content)
    print(list(result))

#jieba支持用户自定义词典
def dm04():
    #一次性临时加词与删词
    # jieba.add_word('自然语言处理')
    # jieba.add_word('大数据')
    # jieba.del_word('自然语言处理')

    #词典加载
    jieba.load_userdict('data/userdict.txt')
    content='自然语言处理与人工智能,以及大数据'
    result=jieba.lcut(content)
    print(result)

#词性标注
def dm05():
    content='我爱河南南阳和烩面'
    result=pseg.lcut(content)   #返回值为word和flag
    for word,flag in result:
        print(f'词：{word:<10}词性：{flag:<4}')

if __name__=='__main__':
    # dm01()
    # dm02()
    # dm03()
    # dm04()
    dm05()