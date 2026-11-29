"""
Final, like-for-like evaluation of trained checkpoints + README figures.

All models are scored against the SAME held-out real images at 64x64
(Stage-I 32px outputs are bilinearly upsampled to 64 so the comparison asks
"does the Stage-II refiner add anything over just upscaling Stage-I?").

Metrics: FID, KID (Inception), CLIP score (caption match), diversity.
Also writes:
  assets/prompts_<name>.png  held-out captions -> real image + 6 generated
  results/final_eval.json

    python scripts/final_eval.py \
        --ckpt stage1=outputs/stage1_source/checkpoints/last.pt \
        --ckpt stage2=outputs/stage2_source/checkpoints/last.pt \
        --ckpt dcgan64=outputs/dcgan64_source/checkpoints/last.pt
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import TextImageDataset  # noqa: E402
from src.evaluate import (clip_score, diversity, fid_from_feats, generate_for_split,  # noqa: E402
                          inception_feats, kid_from_feats, real_diversity, real_feats_cached)
from src.generate import build_sampler_from_ckpt  # noqa: E402
from src.utils import denorm, load_checkpoint, set_seed  # noqa: E402


def to64(fn):
    def g(z, t):
        x = fn(z, t)
        return F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False) if x.size(-1) != 64 else x
    return g


def prompt_figure(fn, z_dim, ds, captions, gidx, dest, n_rows=5, n_cols=6, seed=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = torch.Generator().manual_seed(seed)
    rows = torch.linspace(0, ds.n - 1, n_rows + 2).long()[1:-1]
    fig, axes = plt.subplots(n_rows, n_cols + 1, figsize=(1.25 * (n_cols + 1), 1.45 * n_rows))
    for r, i in enumerate(rows):
        t = ds.embeddings[i, 0].expand(n_cols, -1)
        with torch.no_grad():
            imgs = denorm(fn(torch.randn(n_cols, z_dim, generator=g), t))
        axes[r, 0].imshow(denorm(ds.images[i]).permute(1, 2, 0).numpy())
        axes[r, 0].set_title("real (held-out)", fontsize=6)
        for c in range(n_cols):
            axes[r, c + 1].imshow(imgs[c].permute(1, 2, 0).numpy())
        cap = captions[int(gidx[i])][0]
        axes[r, 1].set_title('"' + textwrap.shorten(cap, 110) + '"', fontsize=7, loc="left")
        for a in axes[r]:
            a.axis("off")
    # no tight_layout: a long caption title would squeeze every image to a thumbnail
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.06, hspace=0.32)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="name=path")
    ap.add_argument("--data_dir", default="data/flowers")
    ap.add_argument("--split", default="source_test")
    ap.add_argument("--n_per_image", type=int, default=1)
    ap.add_argument("--out", default="results/final_eval.json")
    ap.add_argument("--figures_only", action="store_true", help="only redraw assets/prompts_*.png")
    args = ap.parse_args()

    set_seed(0)
    torch.set_grad_enabled(False)
    ds = TextImageDataset(args.data_dir, args.split, 64, hflip=False)
    captions = json.loads((Path(args.data_dir) / "captions.json").read_text())
    real_f = real_feats_cached(ds, Path(args.data_dir) / "fid_cache" / f"{args.split}_64.npy")
    res = {"split": args.split, "n_real": ds.n, "n_generated": ds.n * args.n_per_image,
           "real_diversity_64": round(real_diversity(ds), 4), "models": {}}
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        ck = load_checkpoint(path)
        fn, z_dim = build_sampler_from_ckpt(ck, "cpu")
        if args.figures_only:
            prompt_figure(fn, z_dim, ds, captions, ds.global_idx, Path(f"assets/prompts_{name}.png"))
            continue
        fn64 = to64(fn)
        imgs, texts = generate_for_split(fn64, ds, z_dim, args.n_per_image)
        f = inception_feats(imgs)
        res["models"][name] = {
            "checkpoint": path, "arch": ck.get("arch"), "epochs": ck.get("epoch"),
            "fid": round(fid_from_feats(real_f, f), 2), "kid": round(kid_from_feats(real_f, f), 5),
            "clip_score": round(clip_score(imgs, texts), 2),
            "diversity": round(diversity(fn64, ds, z_dim), 4),
        }
        print(name, res["models"][name], flush=True)
        prompt_figure(fn, z_dim, ds, captions, ds.global_idx, Path(f"assets/prompts_{name}.png"))
    if args.figures_only:
        return
    # reference: CLIP score of the REAL held-out images with their own captions
    res["real_clip_score"] = round(clip_score(ds.images, ds.embeddings[:, 0]), 2)
    # and with shuffled captions (chance level)
    res["real_clip_score_shuffled_captions"] = round(
        clip_score(ds.images, ds.embeddings[torch.randperm(ds.n, generator=torch.Generator().manual_seed(0)), 0]), 2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
