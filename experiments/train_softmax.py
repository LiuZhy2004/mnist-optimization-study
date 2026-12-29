
import csv
import numpy as np
from pathlib import Path
from src.data_loader import load_mnist
from src.models.softmax_regression import SoftmaxRegression


def train_one_epoch(model, X, y, batch_size, learning_rate, rng):
    n_samples = X.shape[0]
    indices = rng.permutation(n_samples)

    for start in range(0, n_samples, batch_size):
        batch_indices = indices[start:start + batch_size]
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]
        grad_W, grad_b = model.compute_gradients(X_batch, y_batch)
        model.W -= learning_rate * grad_W
        model.b -= learning_rate * grad_b


def evaluate(model, X, y):
    loss = model.compute_loss(X, y)
    predictions = model.predict(X)
    accuracy = np.mean(predictions == y)
    return loss, accuracy


def main():
    x_train, y_train, x_val, y_val, _, _ = load_mnist()
    model = SoftmaxRegression(seed=42)
    epochs = 10
    batch_size = 128
    learning_rate = 0.1
    rng = np.random.default_rng(42)
    history = []

    print("开始训练")
    for epoch in range(epochs):
        train_one_epoch(
            model,
            x_train,
            y_train,
            batch_size,
            learning_rate,
            rng
        )
        train_loss, train_accuracy = evaluate(model, x_train, y_train)
        val_loss, val_accuracy = evaluate(model, x_val, y_val)

        history.append({
            "轮次": epoch + 1,
            "训练损失": train_loss,
            "训练准确率": train_accuracy,
            "验证损失": val_loss,
            "验证准确率": val_accuracy
        })

        print(
            f"第 {epoch + 1:02d}/{epochs:02d} 轮 | "
            f"训练损失: {train_loss:.4f} | "
            f"训练准确率: {train_accuracy:.2%} | "
            f"验证损失: {val_loss:.4f} | "
            f"验证准确率: {val_accuracy:.2%}"
        )

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "softmax_baseline.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)
    print(f"\n实验结果已保存至: {csv_path}")


if __name__ == "__main__":
    main()