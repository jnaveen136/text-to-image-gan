"""
Generate images from a text prompt using a trained checkpoint.

Works for every architecture: a stage2 checkpoint also contains its frozen
Stage-I generator, so one file runs the full 32px -> 64px pipeline.

    python -m src.generate --checkpoint outputs/stage2/checkpoints/last.pt \
        --prompt "this flower has bright yellow petals and a dark brown center" \
        --n 8 --out samples/yellow.png

--embedding lets you pass a precomputed (D,) / (1,D) .pt embedding instead of
a prompt (no CLIP download needed; used by the smoke test).
"""

import argparse

import torch

from src.models import Generator, StageIIGenerator
from src.utils import load_checkpoint, save_image_grid, set_seed


def _g1(cfg, state, img_size):
    G = Generator(cfg["z_dim"], cfg["text_dim"], cfg["text_proj"], cfg["ngf"], img_size=img_size)
    G.load_state_dict(state)
    return G


def build_sampler_from_ckpt(ckpt: dict, device: str):
    """Returns (sample_fn(z, text) -> images, z_dim)."""
    cfg, arch = ckpt["cfg"], ckpt.get("arch", "dcgan64")
    if arch == "stage2":
        G1 = _g1(ckpt["cfg1"], ckpt["G1"], 32).to(device).eval()
        G2 = StageIIGenerator(cfg["text_dim"], cfg["text_proj"], cfg["ngf2"])
        G2.load_state_dict(ckpt["G"])
        G2 = G2.to(device).eval()
        return (lambda z, t: G2(G1(z, t), t)), cfg["z_dim"]
    G = _g1(cfg, ckpt["G"], 32 if arch == "stage1" else 64).to(device).eval()
    return (lambda z, t: G(z, t)), cfg["z_dim"]


def build_generator_from_ckpt(ckpt: dict, device: str) -> Generator:
    """Back-compat helper for single-stage checkpoints (original API)."""
    cfg = ckpt["cfg"]
    arch = ckpt.get("arch", "dcgan64")
    return _g1(cfg, ckpt["G"], 32 if arch == "stage1" else 64).to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", default=None, help="text prompt to visualise")
    ap.add_argument("--embedding", default=None, help="precomputed (D,) or (1,D) embedding .pt")
    ap.add_argument("--n", type=int, default=8, help="images to generate")
    ap.add_argument("--out", default="samples/generated.png")
    ap.add_argument("--seed", type=int, default=0, help="noise seed (reproducible by default)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sample_fn, z_dim = build_sampler_from_ckpt(load_checkpoint(args.checkpoint, device), device)

    if args.embedding is not None:
        text = torch.load(args.embedding).float()
        text = text.unsqueeze(0) if text.dim() == 1 else text
    elif args.prompt is not None:
        from src.text_encoder import encode_texts
        text = encode_texts([args.prompt], device=device)
    else:
        raise SystemExit("Provide either --prompt or --embedding.")

    text = text.to(device).expand(args.n, -1)
    z = torch.randn(args.n, z_dim, device=device)
    with torch.no_grad():
        imgs = sample_fn(z, text)
    save_image_grid(imgs, args.out, nrow=min(args.n, 8))
    print(f"Saved {args.n} images to {args.out}")


if __name__ == "__main__":
    main()
