def next_chances(counts):
    # counts[i]: how often letter i came after a "t" in training
    # letters, in order: a, e, h, i, o, u
    # return one chance per letter
    smoothed = [c + 1 for c in counts]
    total = sum(smoothed)
    return [c / total for c in smoothed]
