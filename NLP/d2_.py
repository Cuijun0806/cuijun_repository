# map()函数:使列表中每一个元素都作用某个函数，参一函数对象，可以为lambda函数，参二为目标列表
list1=[1,2,3,4]
#返回值为迭代器对象
for i in map(lambda x:x+2,list1):
    print(i)
list2=list(map(lambda x:x+2,list1))
print(list2)

#chain()函数：连接两个列表
from itertools import chain
import jieba
list3=['今天天气很好','今天天气很热']
tmp=map(lambda x:jieba.lcut(x),list3)
# print(list(tmp))
result=chain(*tmp)
print(list(result))