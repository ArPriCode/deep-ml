import torch

def gradient_descent(X: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, 
                     learning_rate: float, n_epochs: int, 
                     batch_size: int = 1, method: str = 'batch') -> torch.Tensor:
    """
    Implements three variants of gradient descent: Batch, Stochastic, and Mini-Batch.
    Uses Mean Squared Error (MSE) as the loss function.
    """
    w = weights.clone().float()
    X = X.float()
    y = y.float()
    m = X.shape[0]

    for _ in range(n_epochs):
        if method == 'batch':
            # Gradient over all m samples
            predictions = X @ w
            errors = predictions - y
            gradient = (2.0 / m) * (X.T @ errors)
            w = w - learning_rate * gradient

        elif method == 'stochastic':
            # Update sequentially for each sample (index 0, 1, ..., m-1)
            for i in range(m):
                X_i = X[i:i+1]  # shape (1, n)
                y_i = y[i:i+1]  # shape (1,)
                prediction = X_i @ w
                error = prediction - y_i
                gradient = 2.0 * (X_i.T @ error)
                w = w - learning_rate * gradient

        elif method == 'mini_batch':
            # Consecutive non-overlapping batches
            for i in range(0, m, batch_size):
                X_b = X[i:i+batch_size]
                y_b = y[i:i+batch_size]
                k = X_b.shape[0]
                predictions = X_b @ w
                errors = predictions - y_b
                gradient = (2.0 / k) * (X_b.T @ errors)
                w = w - learning_rate * gradient

        else:
            raise ValueError(f"Unknown method: {method}. Choose from 'batch', 'stochastic', or 'mini_batch'.")

    return w