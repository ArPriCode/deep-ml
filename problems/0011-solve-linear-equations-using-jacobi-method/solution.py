import numpy as np

def solve_jacobi(A: np.ndarray, b: np.ndarray, n: int) -> list:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    x = np.zeros_like(b, dtype=float)
    d = np.diag(A)
    R = A - np.diagflat(d)
    for _ in range(n):
        x = (b - R @ x) / d
    return np.round(x, 4).tolist()