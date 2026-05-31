# 1. 导入库
import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 2. 加载数据集（二分类数据）
# X, y = datasets.make_blobs(n_samples=800, n_features=2, centers=2, random_state=42)
X, y = datasets.make_circles(n_samples=800, noise=0.1,factor=0.5,random_state=42)

# 3. 划分训练集、测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4. 初始化SVM模型
# kernel: linear线性核 / rbf高斯核 / poly多项式核
svm_model = SVC(
    kernel="rbf",   # 核函数
    C=1.0,              # 惩罚系数
    gamma=1.0,   #控制非线性边界弯曲程度
    random_state=42
)

# 5. 模型训练（拟合）
svm_model.fit(X_train, y_train)

# 6. 预测
y_pred = svm_model.predict(X_test)

# 7. 模型评估
print("准确率：", accuracy_score(y_test, y_pred))
print("\n分类报告：")
print(classification_report(y_test, y_pred))

# 8. 关键属性（对应前面学的知识点）
print("\n支持向量个数：", svm_model.n_support_)
# print("支持向量：\n", svm_model.support_vectors_)
# print("超平面w：", svm_model.coef_)
# print("偏置b：", svm_model.intercept_)

def plot_svm():
    # 建立SVM模型，线性核，指定惩罚系数C
    svm = SVC(kernel='linear', C=1.0)
    svm.fit(X, y)

    # 建立网格，用来绘制决策边界
    x_min, x_max = X[:, 0].min()-1, X[:, 0].max()+1
    y_min, y_max = X[:, 1].min()-1, X[:, 1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))

    # 预测网格点
    Z = svm.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    # 绘制样本点
    plt.scatter(X[:, 0], X[:, 1], c=y, s=50, cmap=plt.cm.coolwarm)
    # 圈出支持向量
    plt.scatter(svm.support_vectors_[:,0], svm.support_vectors_[:,1],
                s=150, edgecolors='black', facecolors='none', linewidths=2, label="支持向量")

    # 绘制超平面和间隔边界
    w = svm.coef_[0]
    b = svm.intercept_[0]
    
    # 超平面: w0*x + w1*y + b = 0
    # 间隔边界: w0*x + w1*y + b = ±1
    # def line(x, c):
    #     return (-w[0] * x - b + c) / w[1]

    # plt.plot(xx[0], line(xx[0], 0), 'k-', label="分割超平面")
    # plt.plot(xx[0], line(xx[0], 1), 'k--', alpha=0.6, label="间隔边界")
    # plt.plot(xx[0], line(xx[0], -1), 'k--', alpha=0.6)

    # plt.title(f"SVM 可视化")
    # plt.legend()
    plt.show()

def plot_nonlinear_svm(model, X, y):
    x_min, x_max = X[:,0].min()-0.5, X[:,0].max()+0.5
    y_min, y_max = X[:,1].min()-0.5, X[:,1].max()+0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(7,6))
    plt.contourf(xx, yy, Z, alpha=0.2, cmap="coolwarm")
    plt.scatter(X[:,0], X[:,1], c=y, s=40, cmap="coolwarm")
    # 圈出支持向量
    plt.scatter(model.support_vectors_[:,0], model.support_vectors_[:,1],
                s=120, edgecolors="black", facecolors="none", label="支持向量")
    plt.title("非线性SVM（RBF核）决策边界")
    plt.legend()
    plt.show()

plot_nonlinear_svm(svm_model, X, y)

# plot_svm()