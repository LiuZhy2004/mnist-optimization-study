
from src.data_loader import load_mnist
from src.models.softmax_regression import SoftmaxRegression

import numpy as np

x_train, y_train, x_val, y_val, x_test, y_test = load_mnist()

model = SoftmaxRegression()

X = x_train[:5]

logits = model.forward(X)

print("Logits shape:", logits.shape)

probabilities = model.predict_proba(X)

print("Probabilities shape:", probabilities.shape)
print("每张图片的概率之和:",np.sum(probabilities, axis=1))

predictions = model.predict(X)

print("预测结果:", predictions)
print("真实标签:", y_train[:5])

assert probabilities.shape == (5, 10)
assert np.allclose(np.sum(probabilities, axis=1), 1.0)
assert np.all(probabilities >= 0)
assert np.all(probabilities <= 1)

print("模型基础测试全部通过！")
