"""
Step 3 - how good are the images? Three numbers, always on HELD-OUT data.

FID (Frechet Inception Distance, lower = better)
    Run real and generated images through a pretrained Inception-v3 network
    and take its 2048-d "pool" features. Fit a Gaussian (mean + covariance) to
    each set; FID is the distance between the two Gaussians:
        FID = |mu_r - mu_g|^2 + Tr(S_r + S_g - 2 (S_r S_g)^1/2)
    0 = identical statistics. Only comparable within this repo (same image
    size, same number of images).

Diversity (mode-collapse alarm)
    Generate 8 images for the SAME caption with different noise and measure the
    average pixel distance between them. If the generator ignores the noise
    (mode collapse) this drops towards 0. Alarm if < 30 % of the same number
    measured on random real images.

CLIP score (higher = better)
    100 x cosine(CLIP image vector, CLIP caption vector): does the picture
    match the caption? Optimistic here, because our generator is conditioned on
    the same CLIP text space.
"""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from models import Z_DIM


@lru_cache(maxsize=1)
def _inception():
    from pytorch_fid.inception import InceptionV3
    return InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=True).eval()


@torch.no_grad()
def inception_features(images: torch.Tensor, bs: int = 200) -> np.ndarray:
    """images in [-1, 1] (N, 3, H, W) -> (N, 2048) features."""
    net = _inception()
    feats = [net((images[i:i + bs] + 1) / 2)[0].flatten(1) for i in range(0, len(images), bs)]
    return torch.cat(feats).double().numpy()


def fid(real_f: np.ndarray, fake_f: np.ndarray) -> float:
    """
    FID with the trace term computed exactly through an SVD:
    the eigenvalues of S_r S_g are the squared singular values of A B^T / sqrt((n-1)(m-1)),
    where A, B are the centred feature matrices. Same result as scipy's sqrtm, much faster.
    """
    mu_r, mu_g = real_f.mean(0), fake_f.mean(0)
    A, B = real_f - mu_r, fake_f - mu_g
    n, m = len(A), len(B)
    tr_r, tr_g = (A * A).sum() / (n - 1), (B * B).sum() / (m - 1)
    tr_sqrt = np.linalg.svd(A @ B.T / np.sqrt((n - 1) * (m - 1)), compute_uv=False).sum()
    return float(((mu_r - mu_g) ** 2).sum() + tr_r + tr_g - 2 * tr_sqrt)


def pairwise_rms(x: torch.Tensor) -> float:
    """Mean RMS pixel distance over all pairs of rows of x (N, D)."""
    d = torch.cdist(x, x) / x.size(1) ** 0.5
    return float(d.sum() / (len(x) * (len(x) - 1)))


class Evaluator:
    """Caches the real held-out features once, then scores any sampler(z, text) -> 32x32 images."""

    def __init__(self, test: dict, seed: int = 1234):
        self.test = test
        self.real_feats = inception_features(test["img32"])
        g = torch.Generator().manual_seed(seed)                 # fixed noise -> comparable over time
        self.z = torch.randn(len(test["img32"]), Z_DIM, generator=g)
        self.z_div = torch.randn(8, Z_DIM, generator=g)
        self.text = test["emb"][:, 0]                           # each held-out image's own caption
        idx = torch.randperm(len(test["img32"]), generator=g)[:200]
        self.real_div = pairwise_rms(test["img32"][idx].flatten(1))

    @torch.no_grad()
    def generate(self, sampler) -> torch.Tensor:
        return torch.cat([sampler(self.z[i:i + 500], self.text[i:i + 500])
                          for i in range(0, len(self.z), 500)])

    @torch.no_grad()
    def diversity(self, sampler, n_captions: int = 16) -> float:
        picks = torch.linspace(0, len(self.text) - 1, n_captions).long()
        return float(np.mean([pairwise_rms(sampler(self.z_div, self.text[i].expand(8, -1)).flatten(1))
                              for i in picks]))

    def __call__(self, sampler) -> dict:
        fake = self.generate(sampler)
        div = self.diversity(sampler)
        return {"fid": round(fid(self.real_feats, inception_features(fake)), 2),
                "diversity": round(div, 4),
                "collapse_alarm": bool(div < 0.3 * self.real_div)}


@torch.no_grad()
def clip_score(images: torch.Tensor, text_emb: torch.Tensor, bs: int = 256) -> float:
    """100 x mean cosine similarity between CLIP image and CLIP caption embeddings."""
    from transformers import CLIPModel
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    mean = torch.tensor([0.4815, 0.4578, 0.4082])[None, :, None, None]
    std = torch.tensor([0.2686, 0.2613, 0.2758])[None, :, None, None]
    sims = []
    for i in range(0, len(images), bs):
        x = F.interpolate((images[i:i + bs] + 1) / 2, size=224, mode="bicubic").clamp(0, 1)
        f = model.get_image_features(pixel_values=(x - mean) / std)
        if not torch.is_tensor(f):
            f = f.image_embeds
        f = f / f.norm(dim=-1, keepdim=True)
        sims.append((f * text_emb[i:i + bs]).sum(-1))
    return round(100 * float(torch.cat(sims).mean()), 2)
