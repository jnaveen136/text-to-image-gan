"""
Gradio demo: type a prompt, get generated flower images, in a browser.

Run locally or in Colab:
    python scripts/app_gradio.py --checkpoint outputs/stage2_source/checkpoints/last.pt

In Colab, add `--share` to get a public link you can put on your resume/README
(works even though the notebook itself isn't public).
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generate import build_sampler_from_ckpt
from src.utils import denorm, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = ap.parse_args()

    import gradio as gr
    import numpy as np
    import torchvision.utils as vutils

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading checkpoint on {device}...")
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    sample_fn, z_dim = build_sampler_from_ckpt(ckpt, device)

    # Lazy import: only needed once the user actually clicks "Generate"
    from src.text_encoder import encode_texts

    def generate(prompt: str, n_images: int, seed: int):
        if not prompt or not prompt.strip():
            return None
        if seed is not None and seed >= 0:
            torch.manual_seed(int(seed))
        text = encode_texts([prompt], device=device).expand(int(n_images), -1)
        z = torch.randn(int(n_images), z_dim, device=device)
        with torch.no_grad():
            imgs = sample_fn(z, text)
        grid = vutils.make_grid(denorm(imgs.cpu()), nrow=min(int(n_images), 4), padding=4)
        arr = (grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return arr

    demo = gr.Interface(
        fn=generate,
        inputs=[
            gr.Textbox(
                label="Describe a flower",
                placeholder="a bright yellow flower with a dark center",
            ),
            gr.Slider(1, 8, value=4, step=1, label="Number of images"),
            gr.Number(value=-1, label="Seed (-1 = random)"),
        ],
        outputs=gr.Image(label="Generated"),
        title="Text-to-Image GAN — Flower Generator",
        description=(
            "Two-stage conditional GAN (GAN-CLS + StackGAN-style refiner) trained on "
            "Oxford-102 Flowers, conditioned on a frozen CLIP text encoder. Type a description "
            "and generate matching flower images."
        ),
        examples=[
            ["a bright yellow flower with a dark center", 4, 0],
            ["a purple flower with many thin petals", 4, 1],
            ["a red rose in full bloom", 4, 2],
        ],
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
