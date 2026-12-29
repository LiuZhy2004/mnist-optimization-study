from src.data_loader import load_mnist
import numpy as np


# 加载数据
x_train, y_train, x_val, y_val, x_test, y_test = load_mnist()


# 输出数据形状
print("训练集:", x_train.shape, y_train.shape)
print("验证集:", x_val.shape, y_val.shape)
print("测试集:", x_test.shape, y_test.shape)


# 检查数据范围
print("\n像素范围:")
print("Min:", x_train.min())
print("Max:", x_train.max())


# 检查数据类型
print("\n数据类型:")
print("X:", x_train.dtype)
print("Y:", y_train.dtype)


# 检查类别分布
print("\n训练集类别分布:")
print(np.bincount(y_train))

print("\n验证集类别分布:")
print(np.bincount(y_val))


# 检查随机划分
print("\n数据划分检查:")
print("训练集数量:", len(x_train))
print("验证集数量:", len(x_val))
print("测试集数量:", len(x_test))