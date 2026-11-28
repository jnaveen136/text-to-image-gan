"""
Train the text-to-image GAN with the GAN-CLS matching-aware loss.

Discriminator sees three kinds of pairs (Reed et al. 2016):
    (real image, right text)  -> REAL
    (real image, wrong text)  -> FAKE   (image fine, caption from another class)
    (fake image, right text)  -> FAKE
    lossD = L(real) + 0.5 * (L(wrong) + L(fake))
Generator (non-saturating loss) tries to make (fake, right text) look REAL,
plus GAN-INT: also on captions interpolated between two batch captions.

Architectures (cfg["arch"]):
    stage1  : 32x32 Generator + 32x32 D              (StackGAN Stage-I)
    stage2  : frozen Stage-I G -> StageIIGenerator -> 64x64, 64x64 D
    dcgan64 : the original single-stage 64x64 model (baseline)

Stability / transfer options: label_smooth (one-sided), spectral_norm (D),
lr_g != lr_d (TTUR), init_from (warm-start G and D from a checkpoint =
transfer learning), freeze_d (FreezeD: freeze first k D blocks).

Every `eval_every` epochs: FID / KID on the held-out split + diversity, logged
to metrics.csv with the cumulative *training* wall-clock (eval time excluded).

    python -m src.train --config configs/flowers_stage1.yaml
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.dataset import TextImageDataset
from src.evaluate import (diversity, fid_from_feats, generate_for_split, inception_feats,
                          kid_from_feats, real_diversity, real_feats_cached)
from src.models import Discriminator, Generator, StageIIGenerator, freeze_d_blocks
from src.utils import count_params, load_checkpoint, save_checkpoint, save_image_grid, set_seed

DEFAULTS = dict(
    arch="stage1", split="source_train", eval_split="source_test",
    z_dim=100, text_dim=512, text_proj=128, ngf=64, ndf=64, ngf2=32, ndf2=32,
    lr_g=2e-4, lr_d=2e-4, beta1=0.5, batch_size=64, epochs=50, seed=0,
    label_smooth=0.9, spectral_norm=False, gan_int=1.0,
    init_from=None, stage1_ckpt=None, freeze_d=0,
    eval_every=5, eval_n_per_image=2, log_every=100, ckpt_every=0,
    sample_n=16, sample_nrow=4, hflip=True, num_threads=None,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_models(cfg: dict, device: str):
    """Returns (G, D, G1 or None). G1 = frozen Stage-I generator for stage2."""
    G1 = None
    if cfg["arch"] == "stage1":
        G = Generator(cfg["z_dim"], cfg["text_dim"], cfg["text_proj"], cfg["ngf"], img_size=32)
        D = Discriminator(cfg["text_dim"], cfg["text_proj"], cfg["ndf"], 32, cfg["spectral_norm"])
    elif cfg["arch"] == "dcgan64":
        G = Generator(cfg["z_dim"], cfg["text_dim"], cfg["text_proj"], cfg["ngf"], img_size=64)
        D = Discriminator(cfg["text_dim"], cfg["text_proj"], cfg["ndf"], 64, cfg["spectral_norm"])
    elif cfg["arch"] == "stage2":
        ck1 = load_checkpoint(cfg["stage1_ckpt"])
        c1 = ck1["cfg"]
        G1 = Generator(c1["z_dim"], c1["text_dim"], c1["text_proj"], c1["ngf"], img_size=32)
        G1.load_state_dict(ck1["G"])
        G1.eval().requires_grad_(False)
        G1 = G1.to(device)
        G = StageIIGenerator(cfg["text_dim"], cfg["text_proj"], cfg["ngf2"])
        D = Discriminator(cfg["text_dim"], cfg["text_proj"], cfg["ndf2"], 64, cfg["spectral_norm"])
    else:
        raise ValueError(cfg["arch"])
    return G.to(device), D.to(device), G1


def make_sample_fn(G, G1=None):
    """(z, text) -> image, through both stages when G1 is given."""
    def fn(z, t):
        if G1 is None:
            return G(z, t)
        return G(G1(z, t), t)
    return fn


def train(cfg: dict) -> dict:
    cfg = {**DEFAULTS, **cfg}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg["num_threads"]:
        torch.set_num_threads(cfg["num_threads"])
    set_seed(cfg["seed"])
    img_size = 32 if cfg["arch"] == "stage1" else 64

    ds = TextImageDataset(cfg["data_dir"], cfg["split"], img_size, hflip=cfg["hflip"], seed=cfg["seed"])
    ds_eval = TextImageDataset(cfg["data_dir"], cfg["eval_split"], img_size, hflip=False, seed=0)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0,
                        drop_last=True, generator=torch.Generator().manual_seed(cfg["seed"]))
    print(f"[{cfg['arch']}] device={device} train={cfg['split']} ({len(ds)} imgs) "
          f"eval={cfg['eval_split']} ({len(ds_eval)} imgs) {img_size}px")

    G, D, G1 = build_models(cfg, device)
    if cfg["init_from"]:                       # transfer learning: warm start
        ck = load_checkpoint(cfg["init_from"])
        G.load_state_dict(ck["G"])
        D.load_state_dict(ck["D"])
        print(f"  initialised G and D from {cfg['init_from']}")
    if cfg["freeze_d"]:
        freeze_d_blocks(D, cfg["freeze_d"])
        print(f"  FreezeD: first {cfg['freeze_d']} D blocks frozen")
    print(f"  G params {count_params(G):,} | D params {count_params(D):,}")

    optG = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=(cfg["beta1"], 0.999))
    optD = torch.optim.Adam([p for p in D.parameters() if p.requires_grad],
                            lr=cfg["lr_d"], betas=(cfg["beta1"], 0.999))
    bce = nn.BCEWithLogitsLoss()
    sample_fn = make_sample_fn(G, G1)

    out_dir = Path(cfg["out_dir"])
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # fixed noise + fixed HELD-OUT captions, so sample grids are comparable across epochs
    g = torch.Generator().manual_seed(1)
    fixed_z = torch.randn(cfg["sample_n"], cfg["z_dim"], generator=g).to(device)
    pick = torch.linspace(0, ds_eval.n - 1, cfg["sample_n"]).long()
    fixed_text = ds_eval.embeddings[pick, 0].to(device)

    real_f = real_feats_cached(ds_eval, Path(cfg["data_dir"]) / "fid_cache" /
                               f"{cfg['eval_split']}_{img_size}.npy", device)
    real_div = real_diversity(ds_eval)

    metrics_path = out_dir / "metrics.csv"
    fields = ["epoch", "train_seconds", "lossD", "lossG", "fid", "kid", "diversity", "real_diversity"]
    with open(metrics_path, "w", newline="") as f:
        csv.DictWriter(f, fields).writeheader()

    def evaluate(epoch, train_s, lD, lG):
        G.eval()
        imgs, _ = generate_for_split(sample_fn, ds_eval, cfg["z_dim"], cfg["eval_n_per_image"],
                                     device=device)
        fake_f = inception_feats(imgs, device)
        row = dict(epoch=epoch, train_seconds=round(train_s, 1), lossD=round(lD, 4), lossG=round(lG, 4),
                   fid=round(fid_from_feats(real_f, fake_f), 2),
                   kid=round(kid_from_feats(real_f, fake_f), 5),
                   diversity=round(diversity(sample_fn, ds_eval, cfg["z_dim"], device=device), 4),
                   real_diversity=round(real_div, 4))
        G.train()
        if G1 is not None:
            G1.eval()
        with open(metrics_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        alarm = "  <-- MODE COLLAPSE ALARM (diversity < 30% of real)" \
            if epoch > 0 and row["diversity"] < 0.3 * real_div else ""
        print(f"  [eval] ep {epoch} t={train_s:.0f}s FID {row['fid']} KID {row['kid']} "
              f"div {row['diversity']} (real {row['real_diversity']}){alarm}")
        return row

    history = [evaluate(0, 0.0, float("nan"), float("nan"))] if cfg["eval_every"] else []
    train_s, step = 0.0, 0
    real_target = cfg["label_smooth"]
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        sumD = sumG = 0.0
        nb = 0
        for real_img, right_txt, wrong_txt in loader:
            bs = real_img.size(0)
            real_img, right_txt, wrong_txt = real_img.to(device), right_txt.to(device), wrong_txt.to(device)
            ones_s = torch.full((bs,), real_target, device=device)   # one-sided smoothing
            ones = torch.ones(bs, device=device)
            zeros = torch.zeros(bs, device=device)

            # ---------------- Discriminator ----------------
            z = torch.randn(bs, cfg["z_dim"], device=device)
            fake_img = sample_fn(z, right_txt)
            optD.zero_grad(set_to_none=True)
            loss_real = bce(D(real_img, right_txt), ones_s)
            loss_wrong = bce(D(real_img, wrong_txt), zeros)
            loss_fake = bce(D(fake_img.detach(), right_txt), zeros)
            lossD = loss_real + 0.5 * (loss_wrong + loss_fake)
            lossD.backward()
            optD.step()

            # ---------------- Generator (non-saturating) ----------------
            optG.zero_grad(set_to_none=True)
            lossG = bce(D(fake_img, right_txt), ones)
            if cfg["gan_int"]:
                # GAN-INT: captions halfway between two real captions
                t_int = 0.5 * (right_txt + right_txt.roll(1, 0))
                z2 = torch.randn(bs, cfg["z_dim"], device=device)
                lossG = lossG + cfg["gan_int"] * bce(D(sample_fn(z2, t_int), t_int), ones)
            lossG.backward()
            optG.step()

            sumD += lossD.item(); sumG += lossG.item(); nb += 1
            if cfg["log_every"] and step % cfg["log_every"] == 0:
                print(f"ep {epoch:03d} step {step:06d} | D {lossD.item():.3f} (real {loss_real.item():.2f} "
                      f"wrong {loss_wrong.item():.2f} fake {loss_fake.item():.2f}) | G {lossG.item():.3f}")
            step += 1
        train_s += time.time() - t0

        G.eval()
        with torch.no_grad():
            save_image_grid(sample_fn(fixed_z, fixed_text),
                            str(out_dir / "samples" / f"epoch_{epoch:03d}.png"), nrow=cfg["sample_nrow"])
        G.train()

        if cfg["eval_every"] and (epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]):
            history.append(evaluate(epoch, train_s, sumD / max(nb, 1), sumG / max(nb, 1)))
        last = epoch == cfg["epochs"]
        if last or (cfg["ckpt_every"] and epoch % cfg["ckpt_every"] == 0):
            state = {"epoch": epoch, "arch": cfg["arch"], "G": G.state_dict(), "D": D.state_dict(), "cfg": cfg}
            if G1 is not None:
                state["G1"] = G1.state_dict()
                state["cfg1"] = load_checkpoint(cfg["stage1_ckpt"])["cfg"]
            save_checkpoint(state, str(out_dir / "checkpoints" / f"gan_epoch_{epoch:03d}.pt"))
            if last:
                save_checkpoint(state, str(out_dir / "checkpoints" / "last.pt"))
    print(f"Training complete ({train_s:.0f}s of training). Outputs in {out_dir}")
    return {"history": history, "train_seconds": train_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flowers_stage1.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="override config: key=value (YAML-parsed)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    train(cfg)


if __name__ == "__main__":
    main()
