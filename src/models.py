"""
Conditional GAN models for text-to-image synthesis.

Architecture follows Reed et al., "Generative Adversarial Text to Image
Synthesis" (ICML 2016) -- GAN-CLS -- extended StackGAN-style
(Zhang et al., ICCV 2017) with a second, refining generator:

    Stage-I  : Generator(img_size=32)      text + noise  -> 32x32 coarse image
    Stage-II : StageIIGenerator            32x32 image + text -> 64x64 image

Both stages are CNN generators (transposed / upsampling convolutions) and they
are trained progressively: Stage-I first, then Stage-I is frozen and Stage-II
learns to refine its outputs. A single-stage 64x64 DCGAN generator
(Generator(img_size=64), the original model) is kept as a baseline.

Every discriminator is *matching-aware*: it scores an (image, text) pair, so it
can reject a realistic image that does not match its caption.

Text embeddings come from a frozen, pretrained CLIP text encoder
(src/text_encoder.py) -- the first transfer-learning component.
"""

import math

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm as _sn


def _weights_init(m: nn.Module) -> None:
    """DCGAN weight initialisation (mean 0, std 0.02)."""
    classname = m.__class__.__name__
    if "Conv" in classname or classname == "Linear":
        w = getattr(m, "weight_orig", m.weight)  # spectral-norm keeps weight_orig
        nn.init.normal_(w.data, 0.0, 0.02)
        if getattr(m, "bias", None) is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


class TextProjection(nn.Module):
    """Compress the 512-d CLIP embedding to a small conditioning vector."""

    def __init__(self, text_dim: int, text_proj: int, sn: bool = False):
        super().__init__()
        lin = nn.Linear(text_dim, text_proj)
        self.net = nn.Sequential(_sn(lin) if sn else lin, nn.LeakyReLU(0.2, inplace=True))

    def forward(self, t):
        return self.net(t)


# --------------------------------------------------------------------------- #
#  Stage-I / single-stage DCGAN generator
# --------------------------------------------------------------------------- #
class Generator(nn.Module):
    """
    Maps (noise z, text embedding t) -> img_size x img_size RGB image in [-1, 1].

    (z ++ proj(t)) is reshaped to (C, 1, 1) and upsampled 1 -> 4 -> 8 -> ...
    with stride-2 transposed convolutions (DCGAN). img_size=64 reproduces the
    original model exactly; img_size=32 is the Stage-I generator.
    """

    def __init__(self, z_dim: int = 100, text_dim: int = 512, text_proj: int = 128,
                 ngf: int = 64, img_size: int = 64) -> None:
        super().__init__()
        assert img_size in (32, 64), "img_size must be 32 or 64"
        self.z_dim, self.text_dim, self.text_proj, self.img_size = z_dim, text_dim, text_proj, img_size
        self.text_reduce = TextProjection(text_dim, text_proj)

        n_up = int(math.log2(img_size)) - 2          # 4 -> img_size doublings
        mult = 2 ** (n_up - 1)                       # 64px: 8, 32px: 4
        layers = [nn.ConvTranspose2d(z_dim + text_proj, ngf * mult, 4, 1, 0, bias=False),
                  nn.BatchNorm2d(ngf * mult), nn.ReLU(True)]
        for _ in range(n_up - 1):
            layers += [nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(ngf * mult // 2), nn.ReLU(True)]
            mult //= 2
        layers += [nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.apply(_weights_init)

    def forward(self, z: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        t = self.text_reduce(text)
        x = torch.cat([z, t], dim=1).unsqueeze(-1).unsqueeze(-1)
        return self.net(x)


# --------------------------------------------------------------------------- #
#  Stage-II generator (StackGAN-style refiner)
# --------------------------------------------------------------------------- #
class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(True)

    def forward(self, x):
        return self.act(x + self.block(x))


class StageIIGenerator(nn.Module):
    """
    Refines a 32x32 Stage-I image into a 64x64 image, conditioned on text again.

    encoder: 32x32 -> 16x16 features; concat tiled text; 2 residual blocks;
    decoder: nearest-upsample + conv, 16 -> 32 -> 64.
    """

    def __init__(self, text_dim: int = 512, text_proj: int = 128, ngf: int = 32,
                 n_res: int = 2) -> None:
        super().__init__()
        self.text_dim, self.img_size = text_dim, 64
        self.text_reduce = TextProjection(text_dim, text_proj)
        c = ngf * 4
        self.encode = nn.Sequential(
            nn.Conv2d(3, ngf * 2, 3, 1, 1, bias=False), nn.ReLU(True),          # 32x32
            nn.Conv2d(ngf * 2, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),  # 16x16
        )
        self.joint = nn.Sequential(
            nn.Conv2d(c + text_proj, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),
            *[_ResBlock(c) for _ in range(n_res)],
        )

        def up(cin, cout):
            return [nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True)]

        self.decode = nn.Sequential(*up(c, ngf * 2), *up(ngf * 2, ngf),   # 32, 64
                                    nn.Conv2d(ngf, 3, 3, 1, 1), nn.Tanh())
        self.apply(_weights_init)

    def forward(self, img32: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        h = self.encode(img32)
        t = self.text_reduce(text)[:, :, None, None].expand(-1, -1, h.size(2), h.size(3))
        return self.decode(self.joint(torch.cat([h, t], dim=1)))


# --------------------------------------------------------------------------- #
#  Matching-aware discriminator (any resolution, optional spectral norm)
# --------------------------------------------------------------------------- #
class Discriminator(nn.Module):
    """
    Scores an (image, text) pair with one raw logit.

    The image is downsampled to a 4x4 feature map; the projected text is tiled
    to 4x4 and concatenated, so the decision depends jointly on both.

    spectral_norm=True wraps every conv/linear with spectral normalisation
    (Miyato et al. 2018) and drops BatchNorm -- a standard GAN stabiliser.
    `blocks` lists the downsampling blocks in order, which is what FreezeD
    (freeze the first k blocks while fine-tuning) operates on.
    """

    def __init__(self, text_dim: int = 512, text_proj: int = 128, ndf: int = 64,
                 img_size: int = 64, spectral_norm: bool = False) -> None:
        super().__init__()
        assert img_size in (32, 64)
        sn = (lambda m: _sn(m)) if spectral_norm else (lambda m: m)
        norm = (lambda c: nn.Identity()) if spectral_norm else (lambda c: nn.BatchNorm2d(c))
        self.text_reduce = TextProjection(text_dim, text_proj, sn=spectral_norm)

        n_down = int(math.log2(img_size)) - 2        # img_size -> 4
        blocks = [nn.Sequential(sn(nn.Conv2d(3, ndf, 4, 2, 1, bias=False)),
                                nn.LeakyReLU(0.2, inplace=True))]
        ch = ndf
        for _ in range(n_down - 1):
            blocks.append(nn.Sequential(sn(nn.Conv2d(ch, ch * 2, 4, 2, 1, bias=False)),
                                        norm(ch * 2), nn.LeakyReLU(0.2, inplace=True)))
            ch *= 2
        self.blocks = nn.ModuleList(blocks)
        self.joint = nn.Sequential(
            sn(nn.Conv2d(ch + text_proj, ch, 1, 1, 0, bias=False)), norm(ch),
            nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(ch, 1, 4, 1, 0, bias=False)),
        )
        self.apply(_weights_init)

    def forward(self, img: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        feat = img
        for b in self.blocks:
            feat = b(feat)
        t = self.text_reduce(text)[:, :, None, None].expand(-1, -1, feat.size(2), feat.size(3))
        return self.joint(torch.cat([feat, t], dim=1)).view(-1)


def freeze_d_blocks(D: Discriminator, k: int) -> None:
    """FreezeD (Mo et al., 2020): freeze the first k image blocks of D."""
    for b in D.blocks[:k]:
        for p in b.parameters():
            p.requires_grad_(False)
