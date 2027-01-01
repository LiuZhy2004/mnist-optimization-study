import numpy as np

    # 计算交叉熵损失
def evaluate(model, X, y):
    loss = model.compute_loss(X, y)
    predictions = model.predict(X)
    accuracy = np.mean(predictions == y)
    return loss, accuracy