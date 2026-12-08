import numpy as np

def chances(scores, temperature):
    # scores: one number per word, higher = more likely
    # temperature: how bold to be (1 = the model as it is)
    # return one chance per word
    scaled = np.array(scores) / temperature
    exp_scores = np.exp(scaled - np.max(scaled))  # subtract max for numerical stability
    return exp_scores / np.sum(exp_scores)
