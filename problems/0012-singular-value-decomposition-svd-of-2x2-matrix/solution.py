import numpy as np

def svd_2x2_singular_values(A: np.ndarray) -> tuple:
    A = np.asarray(A, dtype=float)
    ATA = A.T @ A

    a, b, d = ATA[0, 0], ATA[0, 1], ATA[1, 1]
    if abs(b) < 1e-15:
        c, s = 1.0, 0.0
    else:
        theta = 0.5 * np.arctan2(2.0 * b, a - d)
        c, s = np.cos(theta), np.sin(theta)

    V = np.array([[c, -s],
                  [s,  c]])

    B = A @ V
    S = np.sqrt(np.sum(B ** 2, axis=0))
    U = B / S

    idx = np.argsort(S)[::-1]
    S = S[idx]
    
    U = U[:, idx]
    Vt = V[:, idx].T

    return U, S, Vt

