import numpy as np

def rref(matrix):
    # Work on a floating-point copy to avoid mutating input and support division
    A = np.array(matrix, dtype=float)
    rows, cols = A.shape
    r = 0  # Current pivot row

    for c in range(cols):
        if r >= rows:
            break

        # Find the row with the largest absolute value in column c (partial pivoting)
        pivot_row = r + np.argmax(np.abs(A[r:, c]))
        if np.isclose(A[pivot_row, c], 0.0):
            continue  # Entire column below row r is zero; skip to next column

        # Swap current row with pivot row
        if pivot_row != r:
            A[[r, pivot_row]] = A[[pivot_row, r]]

        # Scale pivot row so the leading entry is 1
        A[r] = A[r] / A[r, c]

        # Eliminate all other entries in column c
        for i in range(rows):
            if i != r and not np.isclose(A[i, c], 0.0):
                A[i] = A[i] - A[i, c] * A[r]

        r += 1

    return A