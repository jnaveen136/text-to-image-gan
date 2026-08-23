"""
Generate images from a text prompt using a trained checkpoint.

Normal use (encodes your prompt with CLIP on the fly):
    python -m src.generate \
        --checkpoint outputs/flowers64/checkpoints/gan_epoch_199.pt \
        --prompt "a bright yellow flower with a dark center" \
        --n 8 --out samples/yellow.png

The --embedding option lets you pass a precomputed .pt embedding instead of a
prompt (used by the smoke test so it can run without the CLIP dependency).
"""

import argparse

import torch

from src.models import Generator
from src.utils import load_checkpoint, save_image_grid, set_seed


def build_generator_from_ckpt(ckpt: dict, device: str) -> Generator:
    cfg = ckpt["cfg"]
    G = Generator(
        z_dim=cfg["z_dim"],
        text_dim=cfg["text_dim"],
        text_proj=cfg["text_proj"],
        ngf=cfg["ngf"],
    ).to(device)
    G.load_state_dict(ckpt["G"])
    G.eval()
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt", default=None, help="text prompt to visualise")
    ap.add_argument(
        "--embedding",
        default=None,
        help="path to a precomputed (D,) or (1,D) text embedding .pt file",
    )
    ap.add_argument("--n", type=int, default=8, help="images to generate")
    ap.add_argument("--out", default="samples/generated.png")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    G = build_generator_from_ckpt(ckpt, device)
    z_dim = ckpt["cfg"]["z_dim"]

    if args.embedding is not None:
        text = torch.load(args.embedding).float()
        if text.dim() == 1:
            text = text.unsqueeze(0)
    elif args.prompt is not None:
        from src.text_encoder import encode_texts

        text = encode_texts([args.prompt], device=device)  # (1, 512)
    else:
        raise SystemExit("Provide either --prompt or --embedding.")

    text = text.to(device).expand(args.n, -1)          # same caption, n samples
    z = torch.randn(args.n, z_dim, device=device)
    with torch.no_grad():
        imgs = G(z, text)

    save_image_grid(imgs, args.out, nrow=min(args.n, 8))
    print(f"Saved {args.n} images to {args.out}")


if __name__ == "__main__":
    main()
