import math

def wasted(true_chances, planned_chances):
    # true_chances: how often each outcome really happens
    # planned_chances: the chances you set your questions up for
    # return the extra yes/no questions per outcome, on average
    return sum(
        p * math.log2(p / q)
        for p, q in zip(true_chances, planned_chances)
        if p > 0
    )