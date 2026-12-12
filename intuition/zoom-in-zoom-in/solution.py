def between(square, fx, fy):
    top = square[0][0] * (1 - fx) + square[0][1] * fx
    bottom = square[1][0] * (1 - fx) + square[1][1] * fx
    return top * (1 - fy) + bottom * fy