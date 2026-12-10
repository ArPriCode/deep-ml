# --- cell 1 ---
import math
from collections import defaultdict, Counter

def train(text: str):
    vocab = sorted(set(text))
    vocab_size = len(vocab) + 1
    max_order = 6
    
    counts = [defaultdict(Counter) for _ in range(max_order + 1)]
    totals = [defaultdict(int) for _ in range(max_order + 1)]
    
    n = len(text)
    for i in range(n):
        c = text[i]
        counts[0][""][c] += 1
        totals[0][""] += 1
        limit = min(max_order, i)
        for order in range(1, limit + 1):
            ctx = text[i - order:i]
            counts[order][ctx][c] += 1
            totals[order][ctx] += 1
            
    return {
        "vocab": set(vocab),
        "vocab_size": vocab_size,
        "max_order": max_order,
        "counts": counts,
        "totals": totals,
    }

def logprob(model, seq: str) -> list[float]:
    vocab = model["vocab"]
    vocab_size = model["vocab_size"]
    max_order = model["max_order"]
    counts = model["counts"]
    totals = model["totals"]
    
    unseen_prob = 1e-6 / vocab_size
    base_prob = (1.0 - 1e-6) / vocab_size
    
    res = []
    for i, c in enumerate(seq):
        if c not in vocab:
            res.append(math.log(unseen_prob))
            continue
            
        p = base_prob
        limit = min(max_order, i)
        for order in range(limit + 1):
            ctx = "" if order == 0 else seq[i - order:i]
            tot = totals[order].get(ctx, 0)
            if tot > 0:
                cnt = counts[order][ctx].get(c, 0)
                alpha = 0.5 * (0.5 ** order)
                p_order = (cnt + alpha * vocab_size * p) / (tot + alpha * vocab_size)
                p = p_order
                
        p = min(max(p, 1e-12), 1.0)
        res.append(math.log(p))
        
    return res