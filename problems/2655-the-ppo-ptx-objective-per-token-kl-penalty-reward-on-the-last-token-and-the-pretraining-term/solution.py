import numpy as np

def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    rewards = [-beta * (rl - sft) for rl, sft in zip(logp_rl, logp_sft)]
    rewards[-1] += score
    return [round(float(r), 6) for r in rewards]

def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp, beta=0.02, gamma=27.8):
    log_ratios = [
        sum(rl - sft for rl, sft in zip(r_list, s_list))
        for r_list, s_list in zip(logp_rl, logp_sft)
    ]
    mean_log_ratio = sum(log_ratios) / len(log_ratios)
    rl_term = sum(s - beta * lr for s, lr in zip(scores, log_ratios)) / len(scores)
    ptx_term = (
        sum(sum(seq) for seq in pretrain_logp) / len(pretrain_logp)
        if pretrain_logp
        else 0.0
    )
    objective = rl_term + gamma * ptx_term
    return {
        "mean_log_ratio": round(float(mean_log_ratio), 4),
        "rl_term": round(float(rl_term), 4),
        "ptx_term": round(float(ptx_term), 4),
        "objective": round(float(objective), 4),
    }

def rlhf_settings(iteration, n_episodes=256000):
    batch = 512
    minibatch = 64
    minibatches = batch // minibatch
    inner_epochs = 1
    iterations = n_episodes // batch
    gradient_steps = iterations * minibatches * inner_epochs
    lr_scale = 0.1 + 0.9 * (iteration / 10) if iteration < 10 else 1.0
    return {
        "batch": batch,
        "minibatch": minibatch,
        "minibatches": minibatches,
        "inner_epochs": inner_epochs,
        "iterations": iterations,
        "gradient_steps": gradient_steps,
        "beta": 0.02,
        "gamma": 27.8,
        "clip": 0.2,
        "ema_decay": 0.992,
        "pretrain_per_minibatch": 8 * minibatch,
        "pretrain_total": 8 * n_episodes,
        "lr_scale": round(float(lr_scale), 10),
    }

def ema_update(ema, params, decay=0.992):
    return [
        round(float(decay * e + (1 - decay) * p), 6)
        for e, p in zip(ema, params)
    ]