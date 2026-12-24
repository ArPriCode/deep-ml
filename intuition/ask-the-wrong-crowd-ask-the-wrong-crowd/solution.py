def estimate(ratings, asked_chances, wanted_chances):
    weights = [w / a for w, a in zip(wanted_chances, asked_chances)]
    weighted_sum = sum(w * r for w, r in zip(weights, ratings))
    return weighted_sum / len(ratings)