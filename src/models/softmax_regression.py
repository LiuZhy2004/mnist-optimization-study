
import numpy as np

class SoftmaxRegression:
    INPUT_DIM = 784
    NUM_CLASSES = 10
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        # 初始化
        self.W = rng.normal(
            loc=0.0,
            scale=0.01,
            size=(self.INPUT_DIM, self.NUM_CLASSES)
        ).astype(np.float32)
        self.b = np.zeros(self.NUM_CLASSES, dtype=np.float32)
        self.input_dim = self.INPUT_DIM
        self.num_classes = self.NUM_CLASSES

    def forward(self, X):
        X = np.asarray(X, dtype=np.float32)
        return X @ self.W + self.b

    def predict_proba(self, X):
        logits = self.forward(X)
        #减去最大值防止溢出
        logits = logits - np.max(logits, axis=1, keepdims=True)
        logits = np.exp(logits)
        probabilities = logits/ np.sum(logits, axis=1, keepdims=True)
        return probabilities

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return np.argmax(probabilities, axis=1)

    def compute_loss(self, X, y):
        y = np.asarray(y)
        logits = self.forward(X)
        batch_size = logits.shape[0]
        logits =logits - np.max(logits, axis=1, keepdims=True)

        logsumexp = np.log(np.sum(np.exp(logits), axis=1))
        correct_logits =logits[np.arange(batch_size), y]
        losses = logsumexp- correct_logits

        return float(np.mean(losses))

    def compute_gradients(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        probabilities = self.predict_proba(X)
        batch_size = probabilities.shape[0]

        grad = probabilities.copy()
        #Onehot编码的直接实现
        grad[np.arange(batch_size), y] -= 1.0
        grad /= batch_size

        gradW = X.T @ grad
        gradb = np.sum(grad, axis=0)

        return gradW, gradb
