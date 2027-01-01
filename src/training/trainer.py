from src.training.metrics import evaluate

def train_one_epoch(model, X, y, batch_size, optimizer, rng):
    n_samples = X.shape[0]
    indices = rng.permutation(n_samples)
    params = {
        "W": model.W,
        "b": model.b
    }
    for start in range(0, n_samples, batch_size):
        batch_indices = indices[start:start + batch_size]
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]
        grad_W, grad_b = model.compute_gradients(X_batch, y_batch)
        grads = {
            "W": grad_W,
            "b": grad_b
        }
        optimizer.step(params, grads)

def fit(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs,
    batch_size,
    optimizer,
    rng
):
    #保存记录
    history = []

    print("开始训练")
    for epoch in range(epochs):
        train_one_epoch(
            model,
            X_train,
            y_train,
            batch_size,
            optimizer,
            rng
        )

        train_loss, train_accuracy = evaluate(model, X_train, y_train)
        val_loss, val_accuracy = evaluate(model, X_val, y_val)
        history.append({
            "轮次": epoch + 1,
            "训练损失": train_loss,
            "训练准确率": train_accuracy,
            "验证损失": val_loss,
            "验证准确率": val_accuracy
            })

        # 输出当前轮次结果
        print(
            f"第 {epoch + 1:02d}/{epochs:02d} 轮 | "
            f"训练集损失: {train_loss:.4f} | "
            f"训练准确率: {train_accuracy:.2%} | "
            f"验证集损失: {val_loss:.4f} | "
            f"验证准确率: {val_accuracy:.2%}"
        )

    return history