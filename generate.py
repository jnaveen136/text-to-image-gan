"""
Generate flowers from your own caption with the pretrained 2-stage model.

    python generate.py "this flower has bright yellow petals and a dark center"
    python generate.py "a pink flower with many layered petals" --n 8 --seed 3 --out pink.png

Needs runs/source.pt (written by run_all.py).
"""

import argparse

import torch
from torchvision.utils import save_image

from models import Z_DIM, StageIGenerator, StageIIGenerator
from prepare_data import encode_captions


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caption")
    ap.add_argument("--n", type=int, default=8, help="how many images (different noise)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sample.png")
    args = ap.parse_args()

    state = torch.load("runs/source.pt")
    G1, G2 = StageIGenerator(), StageIIGenerator()
    G1.load_state_dict(state["G1"]); G2.load_state_dict(state["G2"])
    G1.eval(); G2.eval()

    text = encode_captions([args.caption]).expand(args.n, -1)       # same CLIP encoder as training
    z = torch.randn(args.n, Z_DIM, generator=torch.Generator().manual_seed(args.seed))
    images = G2(G1(z, text), text)                                     # 16px draft -> 32px
    save_image((images + 1) / 2, args.out, nrow=args.n)
    print(f"saved {args.n} images for {args.caption!r} -> {args.out}")


if __name__ == "__main__":
    main()
