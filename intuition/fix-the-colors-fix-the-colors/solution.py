import numpy as np

def fix(photo):
    photo = photo.astype(np.float64)
    channel_means = photo.mean(axis=(0, 1))
    overall_mean = photo.mean()
    scale = overall_mean / channel_means
    fixed = photo * scale
    return np.clip(fixed, 0, 255)