"""
Step 1 - prepare the data (run once, ~3-4 min on CPU).

Oxford-102 Flowers: 8,189 photos of 102 flower species. Each photo has 10
human-written captions (Reed et al., 2016), e.g. "this flower has large pink
petals and a yellow center". We download the images and captions from a
Hugging Face mirror, then:

  1. centre-crop every photo to a square and resize it to 32x32
     (centre-crop, not a squash, so the flowers keep their shape);
  2. keep 3 of the 10 captions per image (enough variety, 3x faster to encode);
  3. turn every caption into a 512-number vector with a FROZEN, PRETRAINED
     CLIP text encoder (transfer learning #1: we reuse a model trained on
     400M image-text pairs instead of training a text encoder ourselves);
  4. build leakage-free splits:
       - 82 "source" classes / 20 "target" classes (the target classes are
         used only for the transfer-learning experiment),
       - inside every class: 80 % train / 20 % held-out test.
     Held-out images and their captions are NEVER used for training.

Output: data/flowers32.pt (a single file, ~25 MB).

    python prepare_data.py
"""

import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HF_REPO = "TienAnh/Oxford102_Flower_Images_Captions_EN_VI"
CLIP_NAME = "openai/clip-vit-base-patch32"
OUT = Path("data/flowers32.pt")
CAPTIONS_PER_IMAGE = 3


def centre_crop_resize(img: Image.Image, size: int = 32) -> torch.Tensor:
    """Square centre crop, then resize. Returns a (3, size, size) uint8 tensor."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


def download_flowers(raw: Path):
    """Images, 0-indexed class labels and captions, matched by file name."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, snapshot_download

    pq = hf_hub_download(HF_REPO, "data/train-00000-of-00001.parquet",
                         repo_type="dataset", local_dir=str(raw))
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=str(raw),
                      allow_patterns=["images/*"], max_workers=32)
    df = pd.read_parquet(pq).sort_values("img").reset_index(drop=True)
    assert df["img"].is_unique and len(df) == 8189, "expected 8,189 unique images"

    images, captions = [], []
    for r in df.itertuples():
        # each parquet row names its own image file -> caption/image pairing is by name
        images.append(centre_crop_resize(Image.open(raw / "images" / r.img)))
        caps = [re.sub(r"^en:\s*", "", c).strip() for c in r.text]   # mirror adds "en: "
        captions.append((caps * CAPTIONS_PER_IMAGE)[:CAPTIONS_PER_IMAGE])
    labels = torch.tensor(df["class"].to_numpy().astype(int) - 1)
    return torch.stack(images), labels, captions


@torch.no_grad()
def encode_captions(texts, batch_size: int = 256) -> torch.Tensor:
    """Frozen CLIP text encoder -> (len(texts), 512), L2-normalised."""
    from transformers import CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(CLIP_NAME).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
    # sort by length so each batch needs almost no padding (same result, much faster)
    lengths = [len(x) for x in tok(texts, truncation=True)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    out = torch.empty(len(texts), 512)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        batch = tok([texts[j] for j in idx], padding=True, truncation=True, return_tensors="pt")
        f = model.get_text_features(**batch)
        if not torch.is_tensor(f):                      # some transformers versions
            f = f.text_embeds
        out[idx] = f / f.norm(dim=-1, keepdim=True)
    return out


def make_splits(labels: torch.Tensor, n_target: int = 20, test_frac: float = 0.2, seed: int = 0):
    """Class-level 82/20 split, then a per-class 80/20 image split. All disjoint."""
    rng = np.random.RandomState(seed)
    lab = labels.numpy()
    classes = rng.permutation(np.unique(lab))
    groups = {"target": sorted(classes[:n_target].tolist()), "source": sorted(classes[n_target:].tolist())}
    splits = {f"{g}_{part}": [] for g in groups for part in ("train", "test")}
    for g, cls in groups.items():
        for c in cls:
            idx = rng.permutation(np.where(lab == c)[0])
            n_test = max(1, round(test_frac * len(idx)))
            splits[f"{g}_test"] += idx[:n_test].tolist()
            splits[f"{g}_train"] += idx[n_test:].tolist()
    # leakage checks: no image in two splits, every image somewhere, classes disjoint
    all_idx = sum(splits.values(), [])
    assert len(all_idx) == len(set(all_idx)) == len(lab), "splits overlap or miss images"
    assert not set(groups["source"]) & set(groups["target"])
    return {k: torch.tensor(sorted(v)) for k, v in splits.items()}, groups


def main():
    t0 = time.time()
    print("[1/3] downloading + resizing images to 32x32 ...", flush=True)
    images, labels, captions = download_flowers(Path("data/raw"))
    print(f"      {tuple(images.shape)} images, {len(captions[0])} captions each "
          f"({time.time() - t0:.0f}s)")

    print("[2/3] encoding captions with the frozen CLIP text encoder ...", flush=True)
    flat = [c for caps in captions for c in caps]
    emb = encode_captions(flat).view(len(captions), CAPTIONS_PER_IMAGE, 512)
    print(f"      {len(flat)} captions -> {tuple(emb.shape)} ({time.time() - t0:.0f}s)")

    print("[3/3] leakage-free splits ...")
    splits, groups = make_splits(labels)
    for k, v in splits.items():
        print(f"      {k:13s} {len(v):5d} images")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": images, "labels": labels, "emb": emb, "captions": captions,
                "splits": splits, "classes": groups}, OUT)
    print(f"saved {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
