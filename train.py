"""
Step 4 - training. One function trains one stage; `train_pipeline` trains
Stage-I and then Stage-II (with Stage-I frozen). The same code is used for
pretraining on the 82 source classes and for the transfer experiment on the 20
target classes (with or without starting from the pretrained weights).

GAN-CLS loss (Reed et al. 2016), with sigmoid cross-entropy (BCE):
    D learns:  (real image, right caption) -> real   (target 0.9: label smoothing)
               (real image, WRONG caption) -> fake   <- "matching-aware"
               (fake image, right caption) -> fake
    G learns:  make D say "real" for (fake image, right caption)
               (non-saturating loss: maximise log D(G(z)) instead of minimising log(1 - D(G(z))))
    GAN-INT:   Stage-I's G also gets captions halfway between two real captions,
               so it learns a smooth text -> image mapping (Stage-II skips it to stay fast).
"""

import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from models import Z_DIM, Discriminator, StageIGenerator, StageIIGenerator

DATA = "data/flowers32.pt"
LR, BETA1, BATCH, LABEL_SMOOTH = 2e-4, 0.5, 64, 0.9


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(name: str, data=None) -> dict:
    """Tensors for one split: 32px and 16px images in [-1, 1], CLIP caption vectors, labels."""
    data = data or torch.load(DATA)
    idx = data["splits"][name]
    img32 = data["images"][idx].float() / 127.5 - 1
    return {"img32": img32,
            "img16": F.avg_pool2d(img32, 2),                 # 32 -> 16 by averaging 2x2 blocks
            "emb": data["emb"][idx].float(),                 # (N, 3 captions, 512)
            "labels": data["labels"][idx],
            "captions": [data["captions"][i] for i in idx.tolist()]}


def wrong_captions(labels: torch.Tensor, batch_labels: torch.Tensor, emb: torch.Tensor,
                   g: torch.Generator) -> torch.Tensor:
    """For every item, a caption of a random image from a DIFFERENT class."""
    assert len(labels.unique()) > 1, "need at least 2 classes to draw a wrong caption"
    j = torch.randint(len(labels), (len(batch_labels),), generator=g)
    same = labels[j] == batch_labels
    while same.any():                                    # redraw the ones that hit the same class
        j[same] = torch.randint(len(labels), (int(same.sum()),), generator=g)
        same = labels[j] == batch_labels
    return emb[j, torch.randint(emb.size(1), (len(j),), generator=g)]


def train_stage(stage: int, G, D, train: dict, epochs: int, seed: int, G1=None,
                eval_fn=None, eval_every: int = 0, eval_at_start: bool = True,
                lr_g: float = LR, lr_d: float = LR, log=print):
    """
    Train one stage for `epochs` epochs. Stage 1: G(z, t) -> 16px. Stage 2: G(G1(z, t), t) -> 32px,
    with G1 frozen. Returns (history of evaluations, total training seconds). Times count
    TRAINING ONLY - evaluation time is excluded.
    """
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    real_all = train["img16"] if stage == 1 else train["img32"]
    emb, labels = train["emb"], train["labels"]
    n = len(real_all)
    optG = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(BETA1, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(BETA1, 0.999))
    bce = F.binary_cross_entropy_with_logits

    def fake_images(z, t):
        if stage == 1:
            return G(z, t)
        with torch.no_grad():
            coarse = G1(z, t)                             # frozen Stage-I output
        return G(coarse, t)

    history, train_s = [], 0.0
    if eval_fn and eval_every and eval_at_start:
        history.append({"epoch": 0, "train_s": 0.0, **eval_fn()})
    for epoch in range(1, epochs + 1):
        G.train(); D.train()
        t0 = time.time()
        perm = torch.randperm(n, generator=g)
        for b in range(0, n - BATCH + 1, BATCH):          # drop the last incomplete batch
            i = perm[b:b + BATCH]
            real = real_all[i]
            flip = torch.rand(len(i), generator=g) < 0.5  # random horizontal flip (augmentation)
            real = torch.where(flip[:, None, None, None], real.flip(-1), real)
            right = emb[i, torch.randint(emb.size(1), (len(i),), generator=g)]
            wrong = wrong_captions(labels, labels[i], emb, g)
            ones, zeros = torch.ones(len(i)), torch.zeros(len(i))

            # ---- discriminator step ----
            fake = fake_images(torch.randn(len(i), Z_DIM, generator=g), right)
            lossD = (bce(D(real, right), ones * LABEL_SMOOTH)          # real + right  -> real
                     + 0.5 * bce(D(real, wrong), zeros)                # real + wrong  -> fake
                     + 0.5 * bce(D(fake.detach(), right), zeros))      # fake + right  -> fake
            optD.zero_grad(); lossD.backward(); optD.step()

            # ---- generator step (non-saturating) ----
            lossG = bce(D(fake, right), ones)
            if stage == 1:                                             # GAN-INT (Stage-I only)
                mix = 0.5 * (right + right.roll(1, 0))                 # interpolated captions
                lossG = lossG + bce(D(G(torch.randn(len(i), Z_DIM, generator=g), mix), mix), ones)
            optG.zero_grad(); lossG.backward(); optG.step()
        train_s += time.time() - t0

        msg = f"  stage {stage} epoch {epoch:3d}/{epochs}  D {lossD.item():.3f}  G {lossG.item():.3f}  t={train_s:.0f}s"
        if eval_fn and eval_every and (epoch % eval_every == 0 or epoch == epochs):
            G.eval()                                      # BatchNorm uses running stats when sampling
            row = {"epoch": epoch, "train_s": round(train_s, 1), **eval_fn()}
            history.append(row)
            msg += f"  FID {row['fid']}  div {row['diversity']}" + ("  MODE-COLLAPSE ALARM" if row["collapse_alarm"] else "")
        log(msg)
    G.eval(); D.eval()
    return history, train_s


def stage1_sampler(G1):
    """Stage-I output, upsampled 16 -> 32 so it can be compared with 32px images."""
    return lambda z, t: F.interpolate(G1(z, t), scale_factor=2, mode="bilinear", align_corners=False)


def pipeline_sampler(G1, G2):
    return lambda z, t: G2(G1(z, t), t)


def train_stage1(train: dict, epochs: int, seed: int, init: dict = None,
                 evaluator=None, eval_every: int = 0, log=print):
    """Stage-I only. init = pretrained weights -> fine-tuning (every layer trains)."""
    set_seed(seed)                                        # same random init for the same seed
    G1, D1 = StageIGenerator(), Discriminator(16)
    if init is not None:
        G1.load_state_dict(init["G1"]); D1.load_state_dict(init["D1"])
    G1.eval()
    ev = (lambda: evaluator(stage1_sampler(G1))) if evaluator else None
    history, seconds = train_stage(1, G1, D1, train, epochs, seed, eval_fn=ev,
                                   eval_every=eval_every, log=log)
    return G1, D1, history, seconds


def train_pipeline(train: dict, epochs1: int, epochs2: int, seed: int = 0, log=print) -> dict:
    """
    Progressive (staged, coarse-to-fine) training:
      1. train Stage-I (16px G1 + D1);
      2. FREEZE G1, then train Stage-II (32px G2 + D2 with spectral norm) on top of it.
    """
    G1, D1, _, t1 = train_stage1(train, epochs1, seed, log=log)
    G1.requires_grad_(False)                              # Stage-I is frozen from here on
    set_seed(seed + 1)
    G2, D2 = StageIIGenerator(), Discriminator(32, use_sn=True)
    _, t2 = train_stage(2, G2, D2, train, epochs2, seed + 1, G1=G1, log=log)
    G1.requires_grad_(True)
    return {"G1": G1, "G2": G2,
            "train_s": {"stage1": round(t1, 1), "stage2": round(t2, 1), "total": round(t1 + t2, 1)},
            "state": {"G1": G1.state_dict(), "D1": D1.state_dict(),
                      "G2": G2.state_dict(), "D2": D2.state_dict()}}
