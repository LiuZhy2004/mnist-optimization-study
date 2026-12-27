import numpy as np


class SoftmaxRegression:

    def __init__(self, input_dim, num_classes, seed=42):
        """
        初始化模型参数

        input_dim: 输入特征维度
        num_classes: 分类类别数
        """

        rng = np.random.default_rng(seed)

        # 初始化权重矩阵和偏置向量
        self.W = rng.normal(
            0, 0.01, size=(input_dim, num_classes)
        )

        self.b = np.zeros(num_classes)

    def forward(self, X):
        """
        前向传播：计算每个类别的预测概率
        """

        z = X @ self.W + self.b

        # 数值稳定处理
        z = z - np.max(z, axis=1, keepdims=True)

        exp_z = np.exp(z)

        probabilities = exp_z / np.sum(
            exp_z, axis=1, keepdims=True
        )

        return probabilities