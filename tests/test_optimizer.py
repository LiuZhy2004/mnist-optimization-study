import numpy as np
from src.training.optimizers import SGD


def main():
    params = {
        "W": np.array([1.0, 2.0]),
        "b": np.array([3.0])
    }
    grads = {
        "W": np.array([0.1, 0.2]),
        "b": np.array([0.3])
    }
    optimizer = SGD(learning_rate=0.1)
    optimizer.step(params, grads)
    print("更新后的 W:", params["W"])
    print("更新后的 b:", params["b"])

if __name__ == "__main__":
    main()