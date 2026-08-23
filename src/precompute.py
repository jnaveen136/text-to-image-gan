"""
Prepare the Oxford-102 Flowers dataset for training.

This script:
  1. downloads the Oxford-102 flower images (public, ~330 MB),
  2. builds a set of captions per image,
  3. resizes images to 64x64 and normalises to [-1, 1],
  4. encodes captions with the frozen CLIP text encoder,
  5. saves images.pt and embeddings.pt into the data directory.

Two caption modes:
  - "reed"     : use the real per-image captions from Reed et al. (ICML 2016),
                 if you point --captions_dir at their extracted text files.
                 This is the recommended, higher-quality option.
  - "template" : (default fallback) build captions from the flower class label,
                 e.g. "a photo of a pink primrose, a type of flower".
                 Fully self-contained — nothing to download beyond the labels.

Run on a machine with internet + a GPU (e.g. free Google Colab):
    python -m src.precompute --data_dir data/flowers --caption_mode template
"""

import argparse
import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGES_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz"
LABELS_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat"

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


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  already have {dest.name}")
        return
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, dest)


def _load_labels(mat_path: Path) -> np.ndarray:
    """Read the 1-indexed class label for each image from imagelabels.mat."""
    from scipy.io import loadmat

    labels = loadmat(str(mat_path))["labels"].squeeze()  # shape (8189,)
    return labels.astype(int)


def build_template_captions(labels: np.ndarray) -> list:
    """One list of captions per image, derived from its class name."""
    caps = []
    for lab in labels:
        name = FLOWER_NAMES[lab - 1]  # labels are 1-indexed
        caps.append([t.format(name=name) for t in CAPTION_TEMPLATES])
    return caps


def load_images(images_tgz: Path, size: int = 64) -> torch.Tensor:
    """Extract, resize and normalise all flower images to [-1, 1]."""
    imgs = []
    with tarfile.open(images_tgz, "r:gz") as tar:
        members = sorted(
            (m for m in tar.getmembers() if m.name.endswith(".jpg")),
            key=lambda m: m.name,
        )
        for i, m in enumerate(members):
            f = tar.extractfile(m)
            img = Image.open(io.BytesIO(f.read())).convert("RGB").resize(
                (size, size), Image.BICUBIC
            )
            arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
            imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
            if (i + 1) % 1000 == 0:
                print(f"  processed {i + 1} images")
    return torch.stack(imgs)  # (N, 3, size, size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/flowers")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument(
        "--caption_mode", choices=["template", "reed"], default="template"
    )
    ap.add_argument(
        "--captions_dir",
        default=None,
        help="dir of Reed et al. per-image caption .txt files (mode=reed)",
    )
    ap.add_argument("--max_captions", type=int, default=5)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    raw = data_dir / "raw"

    print("[1/4] Downloading dataset...")
    tgz = raw / "102flowers.tgz"
    mat = raw / "imagelabels.mat"
    _download(IMAGES_URL, tgz)
    _download(LABELS_URL, mat)

    print("[2/4] Loading + resizing images...")
    images = load_images(tgz, size=args.size)
    print(f"  images tensor: {tuple(images.shape)}")

    print("[3/4] Building captions...")
    labels = _load_labels(mat)
    if args.caption_mode == "template":
        captions = build_template_captions(labels)
    else:
        # Reed captions: one .txt per image (filenames sorted the same way).
        cap_dir = Path(args.captions_dir)
        txts = sorted(cap_dir.glob("*.txt"))
        captions = []
        for t in txts:
            lines = [ln.strip() for ln in t.read_text().splitlines() if ln.strip()]
            captions.append(lines[: args.max_captions])
    # pad/truncate every image to exactly max_captions captions
    C = args.max_captions
    captions = [
        (c * C)[:C] if len(c) < C else c[:C] for c in captions
    ]
    assert len(captions) == images.size(0), "captions/images count mismatch"

    print("[4/4] Encoding captions with frozen CLIP...")
    from src.text_encoder import encode_texts

    device = "cuda" if torch.cuda.is_available() else "cpu"
    flat = [cap for group in captions for cap in group]     # N*C strings
    flat_emb = encode_texts(flat, device=device)            # (N*C, 512)
    embeddings = flat_emb.view(images.size(0), C, -1)       # (N, C, 512)

    torch.save(images, data_dir / "images.pt")
    torch.save(embeddings, data_dir / "embeddings.pt")
    (data_dir / "captions.json").write_text(json.dumps(captions[:50], indent=2))
    print(
        f"Done. Saved images.pt {tuple(images.shape)} and "
        f"embeddings.pt {tuple(embeddings.shape)} to {data_dir}"
    )


if __name__ == "__main__":
    main()
