"""
Evaluation metrics for the text-to-image GAN.

* FID  (Frechet Inception Distance, lower = better): compares the mean and
  covariance of Inception-v3 pool features (2048-d) of real vs generated
  images. We use pytorch-fid's Inception weights (the TF-FID port).
* KID  (Kernel Inception Distance, lower = better): same features, unbiased
  polynomial-kernel MMD. More reliable than FID for the small held-out sets
  used here (a few hundred images), so we report both.
* CLIP score (higher = better): 100 * cosine(CLIP image emb, CLIP text emb),
  i.e. "does the picture match the caption". Caveat: the generator was
  conditioned on the same CLIP text space, so this is optimistic.
* Diversity: mean pairwise RMS pixel distance between images generated for
  the SAME caption with different noise. If it collapses towards 0 the
  generator ignores z -> mode collapse.

Leakage rule: generated images are conditioned on captions of HELD-OUT test
images and compared with those held-out real images only.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg


# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _inception(device: str):
    from pytorch_fid.inception import InceptionV3
    m = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], resize_input=True,
                    normalize_input=True).to(device).eval()
    return m


@torch.no_grad()
def inception_feats(images: torch.Tensor, device: str = "cpu", bs: int = 100) -> np.ndarray:
    """images in [-1, 1], any size -> (N, 2048) float64 features."""
    m = _inception(device)
    out = []
    for i in range(0, images.size(0), bs):
        x = ((images[i:i + bs].to(device) + 1) / 2).clamp(0, 1)
        out.append(m(x)[0].squeeze(-1).squeeze(-1).cpu().double())
    return torch.cat(out).numpy()


def fid_from_feats(f1: np.ndarray, f2: np.ndarray) -> float:
    """
    FID = |mu1 - mu2|^2 + Tr(S1) + Tr(S2) - 2 Tr(sqrt(S1 S2)).

    Tr(sqrt(S1 S2)) is computed exactly without a 2048x2048 matrix square root:
    with centred feature matrices A (n1 x d) and B (n2 x d), S1 = A'A/(n1-1),
    S2 = B'B/(n2-1), and the eigenvalues of S1 S2 are the squared singular values
    of A B' / sqrt((n1-1)(n2-1)). So Tr(sqrt(S1 S2)) = sum of those singular values.
    Same number as scipy.linalg.sqrtm (checked in tests), ~100x faster on CPU.
    """
    mu1, mu2 = f1.mean(0), f2.mean(0)
    A, B = f1 - mu1, f2 - mu2
    n1, n2 = len(f1), len(f2)
    tr1 = (A * A).sum() / (n1 - 1)
    tr2 = (B * B).sum() / (n2 - 1)
    sv = np.linalg.svd(A @ B.T / np.sqrt((n1 - 1) * (n2 - 1)), compute_uv=False)
    return float(((mu1 - mu2) ** 2).sum() + tr1 + tr2 - 2 * sv.sum())


def fid_from_feats_scipy(f1: np.ndarray, f2: np.ndarray) -> float:
    """Reference implementation (slow): explicit matrix square root."""
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((s1 + eps).dot(s2 + eps))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean.real))


def kid_from_feats(f1: np.ndarray, f2: np.ndarray, n_subsets: int = 50,
                   subset_size: int = 200, seed: int = 0) -> float:
    """Unbiased MMD^2 with kernel k(x,y) = (x.y/d + 1)^3, averaged over subsets."""
    rng = np.random.default_rng(seed)
    d = f1.shape[1]
    m = min(subset_size, len(f1), len(f2))
    vals = []
    for _ in range(n_subsets):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
                    + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


def real_feats_cached(ds, cache_path: Path, device: str = "cpu") -> np.ndarray:
    cache_path = Path(cache_path)
    if cache_path.exists():
        return np.load(cache_path)
    f = inception_feats(ds.images, device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, f)
    return f


# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate_for_split(sample_fn, ds, z_dim: int, n_per_image: int = 2, seed: int = 1234,
                       device: str = "cpu", bs: int = 256):
    """
    One generated image per (held-out image, caption slot): caption k of image i
    is used for its k-th sample. Fixed noise seed -> comparable across epochs.
    Returns (images, text_embs).
    """
    g = torch.Generator().manual_seed(seed)
    texts = []
    for k in range(n_per_image):
        texts.append(ds.embeddings[:, k % ds.n_caps])
    texts = torch.cat(texts)
    z = torch.randn(texts.size(0), z_dim, generator=g)
    imgs = [sample_fn(z[i:i + bs].to(device), texts[i:i + bs].to(device)).cpu()
            for i in range(0, texts.size(0), bs)]
    return torch.cat(imgs), texts


@torch.no_grad()
def diversity(sample_fn, ds, z_dim: int, n_caps: int = 16, n_z: int = 8, seed: int = 99,
              device: str = "cpu") -> float:
    """Mean pairwise RMS distance between n_z samples of the same caption."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.linspace(0, ds.n - 1, n_caps).long()
    d = []
    for i in idx:
        t = ds.embeddings[i, 0].expand(n_z, -1).to(device)
        x = sample_fn(torch.randn(n_z, z_dim, generator=g).to(device), t).flatten(1).cpu()
        dist = torch.cdist(x, x) / x.size(1) ** 0.5
        d.append(dist.sum() / (n_z * (n_z - 1)))
    return float(torch.stack(d).mean())


def real_diversity(ds, n: int = 200, seed: int = 0) -> float:
    """Same statistic on random pairs of real held-out images (reference scale)."""
    g = torch.Generator().manual_seed(seed)
    x = ds.images[torch.randperm(ds.n, generator=g)[:n]].flatten(1)
    dist = torch.cdist(x, x) / x.size(1) ** 0.5
    return float(dist.sum() / (len(x) * (len(x) - 1)))


@lru_cache(maxsize=1)
def _clip_vision(device: str):
    from src.text_encoder import _load_clip
    model, _ = _load_clip(device)
    return model


@torch.no_grad()
def clip_score(images: torch.Tensor, text_embs: torch.Tensor, device: str = "cpu",
               bs: int = 128) -> float:
    """100 * mean cosine(CLIP image feature, CLIP text feature)."""
    model = _clip_vision(device)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device)[None, :, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device)[None, :, None, None]
    sims = []
    for i in range(0, images.size(0), bs):
        x = ((images[i:i + bs].to(device) + 1) / 2).clamp(0, 1)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
        f = model.get_image_features(pixel_values=(x - mean) / std)
        if not torch.is_tensor(f):
            f = f.image_embeds
        f = f / f.norm(dim=-1, keepdim=True)
        t = text_embs[i:i + bs].to(device)
        t = t / t.norm(dim=-1, keepdim=True)
        sims.append((f * t).sum(-1).clamp_min(0).cpu())
    return float(100 * torch.cat(sims).mean())
