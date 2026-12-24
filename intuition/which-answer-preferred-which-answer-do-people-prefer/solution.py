import math

def chance_first_wins(score_first, score_second):
    diff = score_first - score_second
    if diff >= 0:
        return 1.0 / (1.0 + math.exp(-diff))
    exp_diff = math.exp(diff)
    return exp_diff / (1.0 + exp_diff)