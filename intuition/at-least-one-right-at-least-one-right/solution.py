import math

def pass_at_k(tries, correct, k):
    if tries - correct < k:
        return 1.0
    return 1.0 - math.comb(tries - correct, k) / math.comb(tries, k)