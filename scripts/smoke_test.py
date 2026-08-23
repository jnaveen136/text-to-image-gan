"""
End-to-end smoke test that runs on CPU with random data in a few seconds.

It fabricates tiny images.pt / embeddings.pt, runs a couple of real training
steps through the actual training code path, saves a checkpoint, and then runs
the generate script from a precomputed embedding. This verifies every tensor
shape and the full train->checkpoint->generate loop without needing a GPU,
the real dataset, or the CLIP download.

    python scripts/smoke_test.py
"""

import sys
import tempfile
from pathlib import Path

import torch

# make `import src...` work when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import TextImageDataset
from src.generate import build_generator_from_ckpt
from src.models import Discriminator, Generator
from src.train import train
from src.utils import count_params, load_checkpoint


def main():
    tmp = Path(tempfile.mkdtemp())
    data_dir = tmp / "data"
    data_dir.mkdir()
    out_dir = tmp / "out"

    N, C, D = 24, 3, 512
    print(f"[setup] fabricating {N} random images + {C} captions each")
    torch.save(torch.randn(N, 3, 64, 64).clamp(-1, 1), data_dir / "images.pt")
    torch.save(torch.randn(N, C, D), data_dir / "embeddings.pt")

    # 1) dataset returns the right shapes
    ds = TextImageDataset(str(data_dir))
    img, right, wrong = ds[0]
    assert img.shape == (3, 64, 64), img.shape
    assert right.shape == (D,) and wrong.shape == (D,)
    print(f"[ok] dataset item shapes: img {tuple(img.shape)}, text {tuple(right.shape)}")

    # 2) model forward passes
    G = Generator(text_dim=D)
    Dnet = Discriminator(text_dim=D)
    z = torch.randn(4, 100)
    t = torch.randn(4, D)
    fake = G(z, t)
    logits = Dnet(fake, t)
    assert fake.shape == (4, 3, 64, 64), fake.shape
    assert logits.shape == (4,), logits.shape
    print(f"[ok] G params {count_params(G):,} | D params {count_params(Dnet):,}")
    print(f"[ok] G(z,t)->{tuple(fake.shape)}  D(img,t)->{tuple(logits.shape)}")

    # 3) a couple of real training steps via the actual train() function
    cfg = dict(
        data_dir=str(data_dir), out_dir=str(out_dir),
        z_dim=100, text_dim=D, text_proj=128, ngf=64, ndf=64,
        lr=2e-4, beta1=0.5, batch_size=8, epochs=1, num_workers=0, seed=0,
        log_every=1, ckpt_every=1, sample_n=8, sample_nrow=4,
    )
    print("[run] two-epoch mini training...")
    cfg["epochs"] = 2
    train(cfg)

    ckpts = sorted((out_dir / "checkpoints").glob("*.pt"))
    samples = sorted((out_dir / "samples").glob("*.png"))
    assert ckpts, "no checkpoint written"
    assert samples, "no sample image written"
    print(f"[ok] wrote {len(ckpts)} checkpoint(s), {len(samples)} sample grid(s)")

    # 4) generate from the checkpoint using a precomputed embedding
    ckpt = load_checkpoint(str(ckpts[-1]))
    G2 = build_generator_from_ckpt(ckpt, "cpu")
    emb = torch.randn(1, D)
    with torch.no_grad():
        out = G2(torch.randn(6, 100), emb.expand(6, -1))
    assert out.shape == (6, 3, 64, 64)
    print(f"[ok] generate path produced {tuple(out.shape)} from a text embedding")

    print("\nSMOKE TEST PASSED ✅  — full train->checkpoint->generate loop works.")


if __name__ == "__main__":
    main()
