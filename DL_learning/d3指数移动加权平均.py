import matplotlib.pyplot as plt
import torch

element_number=30
torch.manual_seed=42
temperature = torch.randn(size=[element_number,])*5+20
days = torch.arange(1,element_number+1,1)
plt.plot(days,temperature,c='g')
plt.title('temperature')

#前面所有天平均
# avg_list=[]
# for i in days:
#     if i==1:
#         avg=temperature[0]
#     else:
#         avg=temperature[0:i].sum()/i
#     avg_list.append(avg)

# plt.plot(days,avg_list,c='r')

#指数加权平均(1)
exp_avg_list1=[temperature[1]]
b=0.8
for i in days:
    if i==1:
        continue
    exp_avg=b*exp_avg_list1[i-2]+(1-b)*temperature[i-1]
    exp_avg_list1.append(exp_avg)

plt.plot(days,exp_avg_list1,c='b')

#指数加权平均(2) 
exp_avg_list=[temperature[1]]
b=0.9
for i in days:
    if i==1:
        continue
    exp_avg=b*exp_avg_list[i-2]+(1-b)*temperature[i-1]
    exp_avg_list.append(exp_avg)

plt.plot(days,exp_avg_list,c='r')
plt.show()
