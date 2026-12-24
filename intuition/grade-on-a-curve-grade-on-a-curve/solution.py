import math

def push(rewards):
    n = len(rewards)
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std == 0:
        return [0.0] * n
    return [(r - mean) / std for r in rewards]