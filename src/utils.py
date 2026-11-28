"""Small shared helpers: reproducibility, checkpoints, saving image grids."""

import random
from pathlib import Path

import numpy as np
import torch
import torchvision.utils as vutils


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (CPU + CUDA); optionally make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def denorm(x: torch.Tensor) -> torch.Tensor:
    """Map images from [-1, 1] back to [0, 1] for saving/display."""
    return (x.clamp(-1, 1) + 1) / 2


def save_image_grid(images: torch.Tensor, path: str, nrow: int = 8) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    grid = vutils.make_grid(denorm(images.cpu()), nrow=nrow, padding=2)
    vutils.save_image(grid, path)


def save_checkpoint(state: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    # Our checkpoints hold only tensors + a plain config dict, so the safe
    # weights_only loader (default since torch 2.6) works; be explicit about it.
    return torch.load(path, map_location=map_location, weights_only=True)


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
