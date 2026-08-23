"""
Train the text-to-image GAN with the GAN-CLS matching-aware loss.

Discriminator sees three kinds of pairs:
    (real image, right text)  -> should say REAL
    (real image, wrong text)  -> should say FAKE   (image ok, caption mismatched)
    (fake image, right text)  -> should say FAKE   (caption ok, image is generated)

Generator tries to make (fake image, right text) be called REAL.

Run:
    python -m src.train --config configs/flowers64.yaml
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.dataset import TextImageDataset
from src.models import Discriminator, Generator
from src.utils import (
    count_params,
    save_checkpoint,
    save_image_grid,
    set_seed,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train(cfg: dict) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    set_seed(cfg.get("seed", 42))

    ds = TextImageDataset(cfg["data_dir"])
    loader = DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg.get("num_workers", 2),
        drop_last=True,
        pin_memory=(device == "cuda"),
    )
    print(f"Dataset: {len(ds)} images, {ds.n_caps} captions each")

    G = Generator(
        z_dim=cfg["z_dim"],
        text_dim=cfg["text_dim"],
        text_proj=cfg["text_proj"],
        ngf=cfg["ngf"],
    ).to(device)
    D = Discriminator(
        text_dim=cfg["text_dim"],
        text_proj=cfg["text_proj"],
        ndf=cfg["ndf"],
    ).to(device)
    print(f"Generator params:     {count_params(G):,}")
    print(f"Discriminator params: {count_params(D):,}")

    optG = torch.optim.Adam(
        G.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], 0.999)
    )
    optD = torch.optim.Adam(
        D.parameters(), lr=cfg["lr"], betas=(cfg["beta1"], 0.999)
    )
    bce = nn.BCEWithLogitsLoss()

    out_dir = Path(cfg["out_dir"])
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    # A fixed batch so sample images across epochs are directly comparable.
    fixed_z = torch.randn(cfg["sample_n"], cfg["z_dim"], device=device)
    fixed_text = next(iter(loader))[1][: cfg["sample_n"]].to(device)

    step = 0
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        for real_img, right_txt, wrong_txt in loader:
            bs = real_img.size(0)
            real_img = real_img.to(device)
            right_txt = right_txt.to(device)
            wrong_txt = wrong_txt.to(device)

            real_labels = torch.ones(bs, device=device)
            fake_labels = torch.zeros(bs, device=device)

            # ---------------- Train Discriminator ----------------
            optD.zero_grad()
            # real image + right text -> real
            d_real = D(real_img, right_txt)
            loss_real = bce(d_real, real_labels)
            # real image + wrong text -> fake (mismatch)
            d_wrong = D(real_img, wrong_txt)
            loss_wrong = bce(d_wrong, fake_labels)
            # fake image + right text -> fake
            z = torch.randn(bs, cfg["z_dim"], device=device)
            fake_img = G(z, right_txt)
            d_fake = D(fake_img.detach(), right_txt)
            loss_fake = bce(d_fake, fake_labels)

            lossD = loss_real + 0.5 * (loss_wrong + loss_fake)
            lossD.backward()
            optD.step()

            # ---------------- Train Generator ----------------
            optG.zero_grad()
            d_fake_for_g = D(fake_img, right_txt)
            lossG = bce(d_fake_for_g, real_labels)
            lossG.backward()
            optG.step()

            if step % cfg.get("log_every", 100) == 0:
                print(
                    f"ep {epoch:03d} step {step:06d} | "
                    f"D {lossD.item():.3f} (real {loss_real.item():.2f} "
                    f"wrong {loss_wrong.item():.2f} fake {loss_fake.item():.2f}) "
                    f"| G {lossG.item():.3f}"
                )
            step += 1

        # ---- end of epoch: save samples + checkpoint ----
        G.eval()
        with torch.no_grad():
            samples = G(fixed_z, fixed_text)
        save_image_grid(
            samples,
            str(out_dir / "samples" / f"epoch_{epoch:03d}.png"),
            nrow=cfg.get("sample_nrow", 4),
        )
        G.train()

        if (epoch + 1) % cfg.get("ckpt_every", 10) == 0 or epoch + 1 == cfg["epochs"]:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "G": G.state_dict(),
                    "D": D.state_dict(),
                    "cfg": cfg,
                },
                str(out_dir / "checkpoints" / f"gan_epoch_{epoch:03d}.pt"),
            )
        print(f"epoch {epoch} done in {time.time() - t0:.1f}s")

    print("Training complete. Latest checkpoint + samples in:", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flowers64.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
