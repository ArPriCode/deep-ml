import math

def surprise(heads, flips):
    # heads: how many of the flips came up heads
    # flips: how many times the coin was flipped
    # return 1 if a fair coin would do this easily, near 0 if it's very surprising
    dist = abs(heads - flips / 2)
    extreme_ways = sum(
        math.comb(flips, i)
        for i in range(flips + 1)
        if abs(i - flips / 2) >= dist
    )
    return extreme_ways / (2 ** flips)