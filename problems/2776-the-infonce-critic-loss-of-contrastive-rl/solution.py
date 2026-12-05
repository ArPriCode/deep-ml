import numpy as np

def infonce_critic_loss(F):
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 or F.shape[0] == 0 or F.shape[0] != F.shape[1]:
        raise ValueError("F must be a non-empty square 2D array.")
    row_max = np.max(F, axis=1, keepdims=True)
    logsumexp = row_max.squeeze(axis=1) + np.log(np.sum(np.exp(F - row_max), axis=1))
    per_row = logsumexp - np.diag(F)
    loss = float(np.sum(per_row))
    return loss, per_row