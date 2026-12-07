def most_frequent_pair(sequences):
    """
    Args:
        sequences: list[list[int]] - list of token ID sequences
    Returns:
        tuple(int, int) or None - the most frequent adjacent pair, with ties
        broken by first appearance. Returns None if no pair exists.
    """
    counts = {}
    best_pair = None
    best_count = 0

    for seq in sequences:
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            count = counts.get(pair, 0) + 1
            counts[pair] = count
            if count > best_count:
                best_count = count
                best_pair = pair

    return best_pair