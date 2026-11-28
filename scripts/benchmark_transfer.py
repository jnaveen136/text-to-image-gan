"""
Measure the speed-up from CACHING frozen-CLIP caption embeddings.

NOTE: this does NOT measure training time to reach a quality level. It only
measures per-step time saved by encoding captions once instead of every step.
The transfer-learning time-to-quality experiment is scripts/transfer_experiment.py.

The repo uses a FROZEN, PRETRAINED CLIP text encoder and PRECOMPUTES the
caption embeddings once. The alternative is to run a text encoder on every
training step. This script times both paths over a fixed number of steps and
reports the measured per-step speedup, so you can cite a *real* number
(from your own hardware) rather than a guessed one.

    # cached (transfer) path only — always works, even on CPU:
    python scripts/benchmark_transfer.py --steps 50

    # compare against re-encoding with CLIP every step (needs transformers + a
    # GPU to be meaningful; run this on Colab):
    python scripts/benchmark_transfer.py --steps 50 --compare_live_clip

The printed "reduction" is: 1 - (cached_time / live_time).
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import Discriminator, Generator  # noqa: E402


def time_cached_path(steps: int, bs: int, device: str) -> float:
    """Training steps using precomputed (cached) text embeddings."""
    G, D = Generator().to(device), Discriminator().to(device)
    optG = torch.optim.Adam(G.parameters(), 2e-4)
    optD = torch.optim.Adam(D.parameters(), 2e-4)
    bce = torch.nn.BCEWithLogitsLoss()

    imgs = torch.randn(bs, 3, 64, 64, device=device)
    emb = torch.randn(bs, 512, device=device)   # already-computed embeddings
    ones, zeros = torch.ones(bs, device=device), torch.zeros(bs, device=device)

    torch.cuda.synchronize() if device == "cuda" else None
    t0 = time.time()
    for _ in range(steps):
        z = torch.randn(bs, 100, device=device)
        fake = G(z, emb)
        optD.zero_grad()
        lossD = bce(D(imgs, emb), ones) + bce(D(fake.detach(), emb), zeros)
        lossD.backward(); optD.step()
        optG.zero_grad()
        lossG = bce(D(fake, emb), ones)
        lossG.backward(); optG.step()
    torch.cuda.synchronize() if device == "cuda" else None
    return time.time() - t0


def time_live_clip_path(steps: int, bs: int, device: str) -> float:
    """Same, but re-encode captions with CLIP every step (no transfer caching)."""
    from transformers import CLIPModel, CLIPTokenizer

    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    caps = ["a beautiful flower in bloom"] * bs

    G, D = Generator().to(device), Discriminator().to(device)
    optG = torch.optim.Adam(G.parameters(), 2e-4)
    optD = torch.optim.Adam(D.parameters(), 2e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    imgs = torch.randn(bs, 3, 64, 64, device=device)
    ones, zeros = torch.ones(bs, device=device), torch.zeros(bs, device=device)

    torch.cuda.synchronize() if device == "cuda" else None
    t0 = time.time()
    for _ in range(steps):
        toks = tok(caps, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = clip.get_text_features(**toks)
            emb = emb / emb.norm(dim=-1, keepdim=True)   # same L2-normalisation as training
        z = torch.randn(bs, 100, device=device)
        fake = G(z, emb)
        optD.zero_grad()
        lossD = bce(D(imgs, emb), ones) + bce(D(fake.detach(), emb), zeros)
        lossD.backward(); optD.step()
        optG.zero_grad()
        lossG = bce(D(fake, emb), ones)
        lossG.backward(); optG.step()
    torch.cuda.synchronize() if device == "cuda" else None
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--compare_live_clip", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}, batch_size: {args.batch_size}, steps: {args.steps}")

    cached = time_cached_path(args.steps, args.batch_size, device)
    print(f"cached (transfer) path : {cached:.2f}s  "
          f"({1000 * cached / args.steps:.1f} ms/step)")

    if args.compare_live_clip:
        live = time_live_clip_path(args.steps, args.batch_size, device)
        print(f"live-CLIP (no transfer): {live:.2f}s  "
              f"({1000 * live / args.steps:.1f} ms/step)")
        reduction = 100 * (1 - cached / live)
        print(f"\n==> caching CLIP embeddings reduces per-step time by {reduction:.0f}%")
    else:
        print("(run with --compare_live_clip on Colab to get the % reduction)")


if __name__ == "__main__":
    main()
