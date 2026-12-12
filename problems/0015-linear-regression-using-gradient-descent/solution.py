import torch

def linear_regression_gradient_descent(X, y, alpha, iterations) -> torch.Tensor:
    X_t = torch.as_tensor(X, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.float32).view(-1)
    m, n = X_t.shape
    theta = torch.zeros(n, dtype=torch.float32, requires_grad=True)
    
    for _ in range(iterations):
        preds = X_t @ theta
        loss = torch.mean((preds - y_t) ** 2) / 2
        loss.backward()
        with torch.no_grad():
            theta -= alpha * theta.grad
            theta.grad.zero_()
            
    return torch.round(theta.detach(), decimals=4)