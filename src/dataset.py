"""
Dataset that serves precomputed images + CLIP caption embeddings for one split.

Files written by src/precompute.py:
    images.pt      (N, 3, 64, 64) uint8
    embeddings.pt  (N, C, 512)    float -- C captions per image, CLIP-encoded
    labels.pt      (N,)           class id 0..101
    splits.json    index lists: source_train / source_test / target_train / target_test

Each item is (image in [-1,1] at `img_size`, right caption emb, wrong caption emb).

"wrong" caption = a caption of an image from a DIFFERENT CLASS. (The original
code only required a different *image*; with ~80 images per class that often
picked a same-class caption, i.e. a caption that is actually correct for the
image, and then told the matching-aware discriminator to call that pair fake.)

All randomness goes through a seeded numpy Generator, so a run is reproducible
(num_workers=0; the whole dataset lives in RAM, so workers are not needed).
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def load_split_indices(data_dir: str, split: str):
    splits = json.loads((Path(data_dir) / "splits.json").read_text())
    if split == "all":
        return None
    parts = split.split("+")                    # e.g. "source_train+target_train"
    idx = []
    for p in parts:
        idx += splits[p]
    return sorted(idx)


class TextImageDataset(Dataset):
    def __init__(self, data_dir: str, split: str = "source_train", img_size: int = 64,
                 hflip: bool = True, seed: int = 0):
        data_dir = Path(data_dir)
        for f in ("images.pt", "embeddings.pt"):
            if not (data_dir / f).exists():
                raise FileNotFoundError(f"{data_dir / f} missing. Run `python -m src.precompute` first.")
        images = torch.load(data_dir / "images.pt")
        embeddings = torch.load(data_dir / "embeddings.pt").float()
        labels_path = data_dir / "labels.pt"
        labels = torch.load(labels_path) if labels_path.exists() else torch.arange(images.size(0))
        assert images.size(0) == embeddings.size(0) == labels.size(0)

        idx = load_split_indices(str(data_dir), split) if (data_dir / "splits.json").exists() else None
        if idx is not None:
            idx = torch.tensor(idx)
            images, embeddings, labels = images[idx], embeddings[idx], labels[idx]
            self.global_idx = idx
        else:
            self.global_idx = torch.arange(images.size(0))

        images = images.float() / 127.5 - 1.0 if images.dtype == torch.uint8 else images.float()
        if img_size != images.size(-1):
            images = F.interpolate(images, size=(img_size, img_size), mode="area")
        self.images, self.embeddings, self.labels = images, embeddings, labels.long()
        self.n, self.n_caps = self.images.size(0), self.embeddings.size(1)
        self.hflip = hflip
        self.rng = np.random.default_rng(seed)
        # per-class index pools for different-class "wrong" sampling
        lab = self.labels.numpy()
        self._other = {c: np.where(lab != c)[0] for c in np.unique(lab)}
        if len(self._other) < 2:     # degenerate (e.g. smoke test): fall back to different image
            self._other = None

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        img = self.images[i]
        if self.hflip and self.rng.random() < 0.5:
            img = img.flip(-1)
        right = self.embeddings[i, self.rng.integers(self.n_caps)]
        if self._other is not None:
            j = int(self.rng.choice(self._other[int(self.labels[i])]))
        else:
            j = int(self.rng.integers(self.n - 1))
            j = j + 1 if j >= i else j
        wrong = self.embeddings[j, self.rng.integers(self.n_caps)]
        return img, right, wrong
