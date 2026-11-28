"""
Frozen, pretrained CLIP text encoder.

This is the *transfer learning* piece of the project. Instead of training a
text encoder from scratch (which needs a lot of data and time), we reuse
OpenAI's CLIP ViT-B/32 text tower, which was pretrained on 400M image-text
pairs. We freeze it and only use it to turn captions into 512-d embeddings.

The heavy `transformers` import is done lazily so that the rest of the repo
(training, generation from cached embeddings, the smoke test) can run without
this dependency installed.
"""

from functools import lru_cache
from typing import List

import torch

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBED_DIM = 512  # CLIP ViT-B/32 text embedding dimension


@lru_cache(maxsize=1)
def _load_clip(device: str):
    """Load and cache the CLIP model + tokenizer (downloaded once)."""
    from transformers import CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)  # frozen
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL_NAME)
    return model, tokenizer


@torch.no_grad()
def encode_texts(
    texts: List[str],
    device: str = "cpu",
    batch_size: int = 256,
    normalize: bool = True,
    verbose: bool = False,
) -> torch.Tensor:
    """
    Encode a list of captions into a (len(texts), 512) float tensor.

    Args:
        texts: raw caption strings.
        device: "cuda" or "cpu".
        batch_size: how many captions to encode at once.
        normalize: L2-normalise embeddings (recommended, stabilises training).
    """
    model, tokenizer = _load_clip(device)
    # Encode in order of token length so each batch needs almost no padding
    # (identical embeddings, several times faster on CPU), then restore order.
    lengths = [len(ids) for ids in tokenizer(list(texts), truncation=True)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    out = torch.empty(len(texts), EMBED_DIM)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        tokens = tokenizer(
            [texts[j] for j in idx], padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        feats = model.get_text_features(**tokens)  # (B, 512)
        if not torch.is_tensor(feats):  # newer transformers return a ModelOutput
            te = getattr(feats, "text_embeds", None)
            feats = te if te is not None else feats.pooler_output
        if normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        out[idx] = feats.float().cpu()
        if verbose and (i // batch_size) % 20 == 0:
            print(f"  encoded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return out
