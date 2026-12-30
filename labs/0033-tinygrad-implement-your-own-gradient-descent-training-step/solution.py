# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters

def train_step(model, x_batch, y_batch, lr):
    params = get_parameters(model)
    for p in params:
        p.requires_grad = True
        p.grad = None

    logits = model(x_batch)
    loss = logits.sparse_categorical_crossentropy(y_batch)
    loss.backward()

    for p in params:
        p.assign(p.detach() - lr * p.grad)

    Tensor.realize(*params)
    return loss.item()