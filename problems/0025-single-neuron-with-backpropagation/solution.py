import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    features = features.float()
    labels = labels.float()
    weights = initial_weights.clone().detach().float().requires_grad_(True)
    bias = torch.tensor(float(initial_bias), dtype=torch.float32, requires_grad=True)
    mse_values = []

    for _ in range(epochs):
        z = features @ weights + bias
        predictions = torch.sigmoid(z)
        mse = torch.mean((predictions - labels) ** 2)
        mse_values.append(round(mse.item(), 4))

        mse.backward()
        with torch.no_grad():
            weights -= learning_rate * weights.grad
            bias -= learning_rate * bias.grad
            weights.grad.zero_()
            bias.grad.zero_()

    updated_weights = [round(w, 4) for w in weights.detach().tolist()]
    updated_bias = round(bias.item(), 4)
    return updated_weights, updated_bias, mse_values