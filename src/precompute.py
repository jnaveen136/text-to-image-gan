"""
Prepare Oxford-102 Flowers (+ captions) for training.

Steps:
  1. get the 8,189 flower images and their class labels,
  2. get captions (Reed et al. 2016 human captions, or class-name templates),
  3. centre-crop + resize every image to 64x64 (stored as uint8),
  4. encode every caption once with the frozen CLIP text encoder,
  5. build leakage-free splits and save everything to --data_dir.

Sources (--source):
  hf      (default) Hugging Face mirror `TienAnh/Oxford102_Flower_Images_Captions_EN_VI`:
          the original image files (image_00001.jpg ...) + class + the 10 Reed
          captions per image. Works anywhere huggingface.co is reachable.
  oxford  the official VGG files (102flowers.tgz + imagelabels.mat) with
          --caption_mode template, or --caption_mode reed --captions_dir pointing
          at Reed's extracted `text_c10/` folder.

Splits (saved to splits.json, all disjoint, fixed by --split_seed):
  * class level: 82 "source" classes / 20 "target" classes (Reed-style 82/20
    zero-shot split; the class list is drawn at random with the seed, it is
    NOT Reed's exact list).
  * image level, inside each class: 80% train / 20% held-out test.
  -> source_train, source_test, target_train, target_test.
  Held-out test images AND their captions are never used for training; FID is
  computed only on them.

    python -m src.precompute --data_dir data/flowers
"""

import argparse
import io
import json
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# the VGG site now redirects www.robots.ox.ac.uk -> thor.robots.ox.ac.uk
IMAGES_URL = "https://thor.robots.ox.ac.uk/flowers/102/102flowers.tgz"
LABELS_URL = "https://thor.robots.ox.ac.uk/flowers/102/imagelabels.mat"
HF_REPO = "TienAnh/Oxford102_Flower_Images_Captions_EN_VI"

# Canonical Oxford-102 flower class names (index 0 == class label 1).
FLOWER_NAMES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells",
    "sweet pea", "english marigold", "tiger lily", "moon orchid",
    "bird of paradise", "monkshood", "globe thistle", "snapdragon",
    "colt's foot", "king protea", "spear thistle", "yellow iris",
    "globe-flower", "purple coneflower", "peruvian lily", "balloon flower",
    "giant white arum lily", "fire lily", "pincushion flower", "fritillary",
    "red ginger", "grape hyacinth", "corn poppy", "prince of wales feathers",
    "stemless gentian", "artichoke", "sweet william", "carnation",
    "garden phlox", "love in the mist", "mexican aster", "alpine sea holly",
    "ruby-lipped cattleya", "cape flower", "great masterwort", "siam tulip",
    "lenten rose", "barbeton daisy", "daffodil", "sword lily", "poinsettia",
    "bolero deep blue", "wallflower", "marigold", "buttercup", "oxeye daisy",
    "common dandelion", "petunia", "wild pansy", "primula", "sunflower",
    "pelargonium", "bishop of llandaff", "gaura", "geranium", "orange dahlia",
    "pink-yellow dahlia", "cautleya spicata", "japanese anemone",
    "black-eyed susan", "silverbush", "californian poppy", "osteospermum",
    "spring crocus", "bearded iris", "windflower", "tree poppy", "gazania",
    "azalea", "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani",
    "clematis", "hibiscus", "columbine", "desert-rose", "tree mallow",
    "magnolia", "cyclamen", "watercress", "canna lily", "hippeastrum",
    "bee balm", "ball moss", "foxglove", "bougainvillea", "camellia",
    "mallow", "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily",
]

CAPTION_TEMPLATES = [
    "a photo of a {name}, a type of flower",
    "a close-up of a {name} flower",
    "a beautiful {name} in bloom",
    "an image of a {name}",
    "a {name} with colourful petals",
]


# --------------------------------------------------------------------------- #
def to_square_uint8(img: Image.Image, size: int) -> torch.Tensor:
    """Centre-crop to a square, then resize (no aspect-ratio squashing)."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"  already have {dest.name}")
        return
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, dest)


def _image_id(name: str) -> str:
    m = re.search(r"image_(\d{5})", name)
    if not m:
        raise ValueError(f"unexpected file name {name}")
    return m.group(1)


def load_from_hf(raw: Path, size: int):
    """Images, labels (0-indexed), filenames and Reed captions from the HF mirror."""
    import pandas as pd
    from huggingface_hub import hf_hub_download, snapshot_download

    pq = hf_hub_download(HF_REPO, "data/train-00000-of-00001.parquet",
                         repo_type="dataset", local_dir=str(raw))
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=str(raw),
                      allow_patterns=["images/*"], max_workers=32)
    df = pd.read_parquet(pq).sort_values("img").reset_index(drop=True)
    assert df["img"].is_unique and len(df) == 8189, "expected 8,189 unique images"

    imgs, caps = [], []
    for i, r in enumerate(df.itertuples()):
        imgs.append(to_square_uint8(Image.open(raw / "images" / r.img), size))
        # strip the "en: " prefix the mirror adds to each Reed caption
        caps.append([re.sub(r"^en:\s*", "", c).strip() for c in r.text])
        if (i + 1) % 2000 == 0:
            print(f"  processed {i + 1} images")
    labels = df["class"].to_numpy().astype(int) - 1
    return torch.stack(imgs), labels, df["img"].tolist(), caps


def load_from_oxford(raw: Path, size: int, caption_mode: str, captions_dir):
    from scipy.io import loadmat

    tgz, mat = raw / "102flowers.tgz", raw / "imagelabels.mat"
    _download(IMAGES_URL, tgz)
    _download(LABELS_URL, mat)
    labels_all = loadmat(str(mat))["labels"].squeeze().astype(int) - 1   # (8189,)

    imgs, names = [], []
    with tarfile.open(tgz, "r:gz") as tar:
        members = sorted((m for m in tar.getmembers() if m.name.endswith(".jpg")),
                         key=lambda m: m.name)
        for i, m in enumerate(members):
            imgs.append(to_square_uint8(Image.open(io.BytesIO(tar.extractfile(m).read())), size))
            names.append(Path(m.name).name)
    # imagelabels.mat is ordered by image id (image_00001 -> index 0)
    labels = np.array([labels_all[int(_image_id(n)) - 1] for n in names])

    if caption_mode == "template":
        caps = [[t.format(name=FLOWER_NAMES[l]) for t in CAPTION_TEMPLATES] for l in labels]
    else:
        # Reed's text_c10/class_XXXXX/image_XXXXX.txt -- match by image id,
        # never by two independent sort orders.
        by_id = {_image_id(p.name): p for p in Path(captions_dir).rglob("image_*.txt")}
        missing = [n for n in names if _image_id(n) not in by_id]
        assert not missing, f"{len(missing)} images have no caption file, e.g. {missing[:3]}"
        caps = [[ln.strip() for ln in by_id[_image_id(n)].read_text().splitlines() if ln.strip()]
                for n in names]
    return torch.stack(imgs), labels, names, caps


def make_splits(labels: np.ndarray, n_target_classes: int, test_frac: float, seed: int) -> dict:
    rng = np.random.RandomState(seed)
    classes = rng.permutation(np.unique(labels))
    target_cls = sorted(int(c) for c in classes[:n_target_classes])
    source_cls = sorted(int(c) for c in classes[n_target_classes:])
    out = {"source_classes": source_cls, "target_classes": target_cls,
           "source_train": [], "source_test": [], "target_train": [], "target_test": []}
    for group, cls_list in (("source", source_cls), ("target", target_cls)):
        for c in cls_list:
            idx = rng.permutation(np.where(labels == c)[0])
            n_test = max(1, int(round(test_frac * len(idx))))
            out[f"{group}_test"] += sorted(int(i) for i in idx[:n_test])
            out[f"{group}_train"] += sorted(int(i) for i in idx[n_test:])
    # leakage checks
    sets = {k: set(out[k]) for k in ("source_train", "source_test", "target_train", "target_test")}
    keys = list(sets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not (sets[keys[i]] & sets[keys[j]]), f"overlap {keys[i]} / {keys[j]}"
    assert sum(len(s) for s in sets.values()) == len(labels)
    assert not set(source_cls) & set(target_cls)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/flowers")
    ap.add_argument("--source", choices=["hf", "oxford"], default="hf")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--caption_mode", choices=["template", "reed"], default="reed",
                    help="only used with --source oxford (hf always has Reed captions)")
    ap.add_argument("--captions_dir", default=None, help="Reed text_c10/ dir (oxford + reed)")
    ap.add_argument("--max_captions", type=int, default=10)
    ap.add_argument("--n_target_classes", type=int, default=20)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--split_seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    raw = data_dir / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading images + captions (source={args.source})...")
    if args.source == "hf":
        images, labels, names, captions = load_from_hf(raw, args.size)
    else:
        images, labels, names, captions = load_from_oxford(raw, args.size, args.caption_mode,
                                                           args.captions_dir)
    assert len(captions) == images.size(0) == len(labels), "captions/images/labels mismatch"
    C = args.max_captions
    captions = [(c * C)[:C] for c in captions]      # repeat short lists, cut long ones
    print(f"  images {tuple(images.shape)} uint8, {len(set(labels.tolist()))} classes, {C} captions/img")

    print("[2/4] Building leakage-free splits...")
    splits = make_splits(labels, args.n_target_classes, args.test_frac, args.split_seed)
    for k in ("source_train", "source_test", "target_train", "target_test"):
        print(f"  {k:13s}: {len(splits[k]):5d} images")

    print("[3/4] Encoding captions with frozen CLIP...")
    from src.text_encoder import encode_texts
    device = "cuda" if torch.cuda.is_available() else "cpu"
    flat = [cap for group in captions for cap in group]
    embeddings = encode_texts(flat, device=device, verbose=True).view(images.size(0), C, -1)

    print("[4/4] Saving...")
    torch.save(images, data_dir / "images.pt")              # (N,3,64,64) uint8
    torch.save(embeddings, data_dir / "embeddings.pt")      # (N,C,512) float32, L2-normalised
    torch.save(torch.from_numpy(labels), data_dir / "labels.pt")
    (data_dir / "splits.json").write_text(json.dumps(splits))
    (data_dir / "captions.json").write_text(json.dumps(captions))
    (data_dir / "filenames.json").write_text(json.dumps(names))
    print(f"Done -> {data_dir}")


if __name__ == "__main__":
    main()
