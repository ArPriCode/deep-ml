import numpy as np


def tile_image(image, tile_size, max_tiles):
    img = np.asarray(image)
    H, W, C = img.shape
    target_ratio = H / W

    best_key = None
    best_grid = (1, 1)

    for n_h in range(1, max_tiles + 1):
        for n_w in range(1, (max_tiles // n_h) + 1):
            ratio_diff = abs((n_h / n_w) - target_ratio)
            key = (ratio_diff, n_h * n_w, n_h)
            if best_key is None or key < best_key:
                best_key = key
                best_grid = (n_h, n_w)

    n_h, n_w = best_grid
    new_H = n_h * tile_size
    new_W = n_w * tile_size

    row_idx = np.minimum((np.arange(new_H) * H) // new_H, H - 1)
    col_idx = np.minimum((np.arange(new_W) * W) // new_W, W - 1)

    resized = img[np.ix_(row_idx, col_idx)]

    tiles = (
        resized.reshape(n_h, tile_size, n_w, tile_size, C)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n_h * n_w, tile_size, tile_size, C)
    )

    return tiles.tolist()