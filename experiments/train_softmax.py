import csv
import numpy as np
from pathlib import Path
from src.data_loader import load_mnist
from src.models.softmax_regression import SoftmaxRegression
from src.training.trainer import fit
from src.training.optimizers import SGD

def main():
    x_train, y_train, x_val, y_val, _, _ = load_mnist()
    model = SoftmaxRegression(seed=42)
    epochs = 10
    batch_size = 128
    optimizer = SGD(learning_rate=0.1)
    rng = np.random.default_rng(42)

    history = fit(
        model=model,
        X_train=x_train,
        y_train=y_train,
        X_val=x_val,
        y_val=y_val,
        epochs=epochs,
        batch_size=batch_size,
        optimizer=optimizer,
        rng=rng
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