import torch
from typing import Optional

def to_categorical(x: torch.Tensor, n_col: Optional[int] = None) -> torch.Tensor:
    if n_col is None:
        n_col = int(torch.max(x).item()) + 1
    return torch.nn.functional.one_hot(x.long(), num_classes=n_col).float()