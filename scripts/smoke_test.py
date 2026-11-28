"""
End-to-end smoke test on CPU with random data (about a minute, no downloads
except the Inception weights used for FID on first run).

Fabricates a tiny dataset (images, embeddings, labels, splits), then runs the
real code paths: dataset (incl. different-class wrong captions), Stage-I,
Stage-II on top of the frozen Stage-I, the dcgan64 baseline, a transfer
warm-start with FreezeD, checkpoints, and generation from a checkpoint.

    python scripts/smoke_test.py
"""

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import TextImageDataset  # noqa: E402
from src.generate import build_sampler_from_ckpt  # noqa: E402
from src.models import Discriminator, Generator, StageIIGenerator  # noqa: E402
from src.precompute import make_splits  # noqa: E402
from src.train import train  # noqa: E402
from src.utils import load_checkpoint  # noqa: E402


def main():
    torch.manual_seed(0)
    tmp = Path(tempfile.mkdtemp())
    data = tmp / "data"
    data.mkdir()
    N, C, Dm, K = 120, 3, 512, 10                 # 10 classes x 12 images
    labels = torch.arange(N) % K
    torch.save((torch.rand(N, 3, 64, 64) * 255).to(torch.uint8), data / "images.pt")
    torch.save(torch.randn(N, C, Dm), data / "embeddings.pt")
    torch.save(labels, data / "labels.pt")
    splits = make_splits(labels.numpy(), n_target_classes=3, test_frac=0.25, seed=0)
    (data / "splits.json").write_text(json.dumps(splits))
    print("[ok] splits:", {k: len(v) for k, v in splits.items() if k.endswith(("train", "test"))})

    ds = TextImageDataset(str(data), "source_train", img_size=32)
    img, right, wrong = ds[0]
    assert img.shape == (3, 32, 32) and right.shape == (Dm,) and wrong.shape == (Dm,)
    # wrong caption must come from another class
    for i in range(50):
        ds.rng = __import__("numpy").random.default_rng(i)
        _, _, w = ds[3]
        j = (ds.embeddings == w).all(-1).any(-1).nonzero()[0].item()
        assert ds.labels[j] != ds.labels[3], "wrong caption from the same class!"
    print("[ok] dataset shapes + different-class wrong captions")

    z, t = torch.randn(4, 100), torch.randn(4, Dm)
    assert Generator(img_size=32)(z, t).shape == (4, 3, 32, 32)
    assert Generator(img_size=64)(z, t).shape == (4, 3, 64, 64)
    assert StageIIGenerator()(torch.randn(4, 3, 32, 32), t).shape == (4, 3, 64, 64)
    assert Discriminator(img_size=32)(torch.randn(4, 3, 32, 32), t).shape == (4,)
    assert Discriminator(img_size=64, spectral_norm=True)(torch.randn(4, 3, 64, 64), t).shape == (4,)
    print("[ok] model shapes")

    common = dict(data_dir=str(data), batch_size=8, epochs=2, eval_every=1, eval_n_per_image=1,
                  log_every=0, sample_n=4, sample_nrow=2, ngf=16, ndf=16, ngf2=8, ndf2=8)
    s1 = tmp / "s1"
    train(dict(common, arch="stage1", out_dir=str(s1)))
    s1_ckpt = str(s1 / "checkpoints" / "last.pt")
    train(dict(common, arch="stage2", out_dir=str(tmp / "s2"), stage1_ckpt=s1_ckpt, spectral_norm=True))
    train(dict(common, arch="dcgan64", out_dir=str(tmp / "d64"), epochs=1))
    train(dict(common, arch="stage1", out_dir=str(tmp / "ft"), split="target_train",
               eval_split="target_test", init_from=s1_ckpt, freeze_d=2))
    print("[ok] stage1, stage2, dcgan64 and transfer (FreezeD) training ran")

    for run, size in (("s1", 32), ("s2", 64), ("d64", 64)):
        fn, zd = build_sampler_from_ckpt(load_checkpoint(str(tmp / run / "checkpoints" / "last.pt")), "cpu")
        with torch.no_grad():
            out = fn(torch.randn(3, zd), torch.randn(1, Dm).expand(3, -1))
        assert out.shape == (3, 3, size, size), out.shape
    print("[ok] generate from every checkpoint type")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
