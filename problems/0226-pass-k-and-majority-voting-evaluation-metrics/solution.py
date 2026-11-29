import numpy as np
from collections import Counter

def pass_at_1(responses_correct: np.ndarray) -> float:
    return float(np.mean(responses_correct))

def majority_voting(responses: list[str]) -> str:
    counts = Counter(responses)
    return counts.most_common(1)[0][0]

def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))