
import numpy as np

from src.models.softmax_regression import SoftmaxRegression


def check_gradients():
    # 1. 创建一个小规模测试数据集
    rng = np.random.default_rng(42)

    X = rng.random((8, 784), dtype=np.float32)
    y = rng.integers(0, 10, size=8, dtype=np.uint8)

    # 2. 初始化模型
    model = SoftmaxRegression()

    # 3. 计算解析梯度
    grad_W, grad_b = model.compute_gradients(X, y)

    # 4. 设置数值梯度检验参数
    epsilon = 1e-3

    # 选择几个权重和偏置进行检验
    W_indices = [(0, 0), (10, 3), (100, 5), (500, 8)]
    b_indices = [0, 3, 7]

    print("开始检验权重梯度：")

    for i, j in W_indices:
        original_value = model.W[i, j]

        # W[i,j] 增加 epsilon
        model.W[i, j] = original_value + epsilon
        loss_plus = model.compute_loss(X, y)

        # W[i,j] 减少 epsilon
        model.W[i, j] = original_value - epsilon
        loss_minus = model.compute_loss(X, y)

        # 恢复原始权重
        model.W[i, j] = original_value

        # 中心差分计算数值梯度
        numerical_grad = (loss_plus - loss_minus) / (2 * epsilon)

        analytical_grad = grad_W[i, j]

        print(
            f"W[{i},{j}]: "
            f"解析梯度={analytical_grad:.8f}, "
            f"数值梯度={numerical_grad:.8f}"
        )

        assert np.isclose(
            analytical_grad,
            numerical_grad,
            rtol=1e-2,
            atol=1e-3
        ), f"W[{i},{j}] 梯度检验失败！"

    print("\n开始检验偏置梯度：")

    for j in b_indices:
        original_value = model.b[j]

        model.b[j] = original_value + epsilon
        loss_plus = model.compute_loss(X, y)

        model.b[j] = original_value - epsilon
        loss_minus = model.compute_loss(X, y)

        model.b[j] = original_value

        numerical_grad = (loss_plus - loss_minus) / (2 * epsilon)

        analytical_grad = grad_b[j]

        print(
            f"b[{j}]: "
            f"解析梯度={analytical_grad:.8f}, "
            f"数值梯度={numerical_grad:.8f}"
        )

        assert np.isclose(
            analytical_grad,
            numerical_grad,
            rtol=1e-2,
            atol=1e-3
        ), f"b[{j}] 梯度检验失败！"

    print("\n所有梯度检验通过！")


if __name__ == "__main__":
    check_gradients()
