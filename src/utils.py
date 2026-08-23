"""Small shared helpers: reproducibility, checkpoints, saving image grids."""

import random
from pathlib import Path

import numpy as np
import torch
import torchvision.utils as vutils


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    return torch.load(path, map_location=map_location)


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
