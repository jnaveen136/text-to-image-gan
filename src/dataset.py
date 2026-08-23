"""
Dataset that serves precomputed image tensors and caption embeddings.

We precompute (see src/precompute.py) two tensors:
    images.pt      : (N, 3, 64, 64) float in [-1, 1]
    embeddings.pt  : (N, C, 512)    float — C captions per image, CLIP-encoded

Precomputing the CLIP embeddings once (instead of running CLIP every step)
keeps the training loop fast and lets it run on a modest free GPU. Each
__getitem__ returns:
    - the image,
    - one randomly chosen caption embedding for that image ("right" text),
    - a caption embedding from a *different* image ("wrong" text), which the
      matching-aware discriminator needs for the GAN-CLS loss.
"""

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset


class TextImageDataset(Dataset):
    def __init__(self, data_dir: str):
        data_dir = Path(data_dir)
        img_path = data_dir / "images.pt"
        emb_path = data_dir / "embeddings.pt"
        if not img_path.exists() or not emb_path.exists():
            raise FileNotFoundError(
                f"Expected images.pt and embeddings.pt in {data_dir}. "
                "Run `python -m src.precompute` first (see README)."
            )
        self.images = torch.load(img_path)          # (N, 3, 64, 64)
        self.embeddings = torch.load(emb_path)      # (N, C, 512)
        assert self.images.size(0) == self.embeddings.size(0), (
            "images and embeddings must have the same N"
        )
        self.n = self.images.size(0)
        self.n_caps = self.embeddings.size(1)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        img = self.images[idx]
        # "right" caption: a random caption belonging to this image.
        cap_idx = random.randint(0, self.n_caps - 1)
        right = self.embeddings[idx, cap_idx]

        # "wrong" caption: a caption from a different image.
        wrong_idx = random.randint(0, self.n - 1)
        while wrong_idx == idx:
            wrong_idx = random.randint(0, self.n - 1)
        wrong_cap_idx = random.randint(0, self.n_caps - 1)
        wrong = self.embeddings[wrong_idx, wrong_cap_idx]

        return img, right, wrong
