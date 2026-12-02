# --- cell 1 ---
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    if not isinstance(X_train, Tensor):
        X_train = Tensor(X_train)
    if not isinstance(y_train, Tensor):
        y_train = Tensor(y_train)
    if not isinstance(X_val, Tensor):
        X_val = Tensor(X_val)
    if not isinstance(y_val, Tensor):
        y_val = Tensor(y_val)

    X_train = X_train.cast(dtypes.float32)
    X_val = X_val.cast(dtypes.float32)
    y_train = y_train.cast(dtypes.int)
    y_val = y_val.cast(dtypes.int)

    optimizer = Adam(get_parameters(model), lr=lr)
    history = []
    n_samples = X_train.shape[0]
    n_val = X_val.shape[0]

    for epoch in range(epochs):
        Tensor.training = True
        perm = np.random.permutation(n_samples)
        total_train_loss = 0.0

        for i in range(0, n_samples, batch_size):
            batch_idx = Tensor(perm[i:i + batch_size], dtype=dtypes.int)
            X_batch = X_train[batch_idx]
            y_batch = y_train[batch_idx]

            optimizer.zero_grad()
            out = model(X_batch)
            loss = out.sparse_categorical_crossentropy(y_batch)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * X_batch.shape[0]

        train_loss = total_train_loss / n_samples

        Tensor.training = False
        total_val_loss = 0.0
        total_correct = 0

        for i in range(0, n_val, batch_size):
            X_val_batch = X_val[i:i + batch_size]
            y_val_batch = y_val[i:i + batch_size]

            val_out = model(X_val_batch)
            val_loss_batch = val_out.sparse_categorical_crossentropy(y_val_batch)
            total_val_loss += val_loss_batch.item() * X_val_batch.shape[0]

            preds = val_out.argmax(axis=-1)
            total_correct += (preds == y_val_batch).sum().item()

        val_loss = total_val_loss / n_val
        val_accuracy = float(total_correct) / n_val

        history.append({
            'epoch': epoch + 1,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'val_accuracy': float(val_accuracy),
        })

    return history