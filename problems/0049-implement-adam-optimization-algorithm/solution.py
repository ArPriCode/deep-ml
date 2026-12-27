import torch


def adam_optimizer(
    f,
    grad,
    x0,
    learning_rate=0.001,
    beta1=0.9,
    beta2=0.999,
    epsilon=1e-8,
    num_iterations=10,
):
  x = x0.clone().detach().float().requires_grad_(True)
  m = torch.zeros_like(x)
  v = torch.zeros_like(x)

  for t in range(1, num_iterations + 1):
    loss = f(x)
    loss.backward()

    with torch.no_grad():
      g = x.grad
      m = beta1 * m + (1 - beta1) * g
      v = beta2 * v + (1 - beta2) * (g**2)

      m_hat = m / (1 - beta1**t)
      v_hat = v / (1 - beta2**t)

      x -= learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)
      x.grad.zero_()

  return x.detach()
  