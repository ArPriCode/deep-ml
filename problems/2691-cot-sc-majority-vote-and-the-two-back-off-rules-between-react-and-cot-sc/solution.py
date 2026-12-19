def _normalize(answer):
    if answer is None:
        return None
    return answer.strip().lower()


def majority(samples):
    """Return (most frequent answer, its count)."""
    counts = {}
    for s in samples:
        norm = _normalize(s)
        counts[norm] = counts.get(norm, 0) + 1
    return max(counts.items(), key=lambda item: item[1])


def react_then_cotsc(react_answer, samples):
    """Return (answer, source) for the ReAct -> CoT-SC rule."""
    if react_answer is None:
        ans, _ = majority(samples)
        return (ans, "cot-sc")
    return (_normalize(react_answer), "react")


def cotsc_then_react(samples, react_answer):
    """Return (answer, source) for the CoT-SC -> ReAct rule."""
    ans, count = majority(samples)
    if count < len(samples) / 2:
        return (_normalize(react_answer), "react")
    return (ans, "cot-sc")


def evaluate(examples, n):
    """Score ReAct, CoT-SC and both combinations using the first n samples."""
    total = len(examples)
    if total == 0:
        return {
            "em": {
                "react": 0.0,
                "cot_sc": 0.0,
                "react_to_cot_sc": 0.0,
                "cot_sc_to_react": 0.0,
            },
            "backoffs": {
                "react_to_cot_sc": 0,
                "cot_sc_to_react": 0,
            },
        }

    correct = {
        "react": 0,
        "cot_sc": 0,
        "react_to_cot_sc": 0,
        "cot_sc_to_react": 0,
    }
    backoffs = {
        "react_to_cot_sc": 0,
        "cot_sc_to_react": 0,
    }

    for ex in examples:
        gold = _normalize(ex["gold"])
        react_raw = ex["react"]
        samples = ex["samples"][:n]

        react_ans = _normalize(react_raw)
        cotsc_ans, _ = majority(samples)
        r2c_ans, r2c_src = react_then_cotsc(react_raw, samples)
        c2r_ans, c2r_src = cotsc_then_react(samples, react_raw)

        if react_ans is not None and react_ans == gold:
            correct["react"] += 1
        if cotsc_ans is not None and cotsc_ans == gold:
            correct["cot_sc"] += 1
        if r2c_ans is not None and r2c_ans == gold:
            correct["react_to_cot_sc"] += 1
        if c2r_ans is not None and c2r_ans == gold:
            correct["cot_sc_to_react"] += 1

        if r2c_src == "cot-sc":
            backoffs["react_to_cot_sc"] += 1
        if c2r_src == "react":
            backoffs["cot_sc_to_react"] += 1

    em = {k: round((v / total) * 100, 1) for k, v in correct.items()}
    return {"em": em, "backoffs": backoffs}