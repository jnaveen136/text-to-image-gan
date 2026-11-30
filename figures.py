"""Figures for the README (called at the end of run_all.py)."""

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from models import Z_DIM


def to_np(img):                                   # [-1, 1] (3, H, W) -> (H, W, 3) in [0, 1]
    return ((img.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()


@torch.no_grad()
def prompt_grid(test, columns, path, n_rows=5, n_samples=3, title=""):
    """Each row: a held-out real image, then n_samples per model for that image's own caption."""
    rows = torch.linspace(0, len(test["img32"]) - 1, n_rows).long()
    n_cols = 1 + n_samples * len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.25 * n_cols, 1.55 * n_rows))
    z = torch.randn(n_samples, Z_DIM, generator=torch.Generator().manual_seed(7))
    for r, i in enumerate(rows.tolist()):
        t = test["emb"][i, 0].expand(n_samples, -1)
        imgs = [test["img32"][i]]
        for _, sampler in columns:
            imgs += list(sampler(z, t))
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(to_np(img), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title("real" if c == 0 else columns[(c - 1) // n_samples][0], fontsize=8)
        axes[r, 0].set_ylabel("\n".join(textwrap.wrap(test["captions"][i][0], 22)[:4]),
                              fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fid_curves(runs, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = {"scratch": "#d1495b", "finetune": "#00798c"}
    for name, hist in runs.items():
        cond, seed = name.split("_s")
        ax.plot([r["train_s"] for r in hist], [r["fid"] for r in hist], marker="o", ms=4,
                color=colors[cond], ls="-" if seed == "0" else "--", label=f"{cond} (seed {seed})")
    ax.set_xlabel("training seconds on the 20 target classes (CPU; evaluation time excluded)")
    ax.set_ylabel("FID on held-out target images (lower = better)")
    ax.set_title("Transfer learning (Stage-I): fine-tune vs from scratch", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def up(G1):
    """Stage-I 16px output shown at 32px (nearest neighbour, so the real pixels stay visible)."""
    return lambda z, t: F.interpolate(G1(z, t), scale_factor=2, mode="nearest")


def make_all(runs, src, models, split, out="assets"):
    fid_curves(runs, f"{out}/transfer_fid.png")
    G1, G2 = src["G1"], src["G2"]
    prompt_grid(split["source_test"], [("Stage-I 16px", up(G1)), ("Stage-I+II 32px", lambda z, t: G2(G1(z, t), t))],
                f"{out}/stage_samples.png",
                title="Held-out source captions: real | Stage-I (16px, enlarged) | Stage-I + Stage-II (32px)")
    prompt_grid(split["target_test"], [("scratch", up(models["scratch_s0"])),
                                       ("fine-tuned", up(models["finetune_s0"]))],
                f"{out}/transfer_samples.png",
                title="Unseen target classes, held-out captions: real | Stage-I from scratch | Stage-I fine-tuned (seed 0)")
    print(f"figures saved to {out}/")
