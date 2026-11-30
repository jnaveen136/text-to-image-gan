"""
Step 2 - the networks. A conditional GAN in two stages (StackGAN-style):

    caption --CLIP--> 512-d text vector t
    Stage-I  generator : (noise z, t)        -> 16x16 coarse image (colours + layout)
    Stage-II generator : (16x16 image, t)    -> 32x32 refined image (adds a correction)

Both generators are CNNs (transposed convolutions / upsample + conv).
Each stage has its own discriminator, and every discriminator is
"matching-aware" (GAN-CLS, Reed et al. 2016): it scores an (image, caption)
PAIR, so it can say "nice flower, wrong caption" -> fake.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

Z_DIM, TEXT_DIM, TEXT_PROJ = 100, 512, 128


def dcgan_init(m: nn.Module) -> None:
    """DCGAN paper: all conv / linear weights ~ N(0, 0.02), BatchNorm gamma ~ N(1, 0.02)."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(getattr(m, "weight_orig", m.weight), 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


def text_projection(sn: bool = False) -> nn.Module:
    """Squeeze the 512-d CLIP vector to 128-d (fewer parameters, learned per network)."""
    lin = nn.Linear(TEXT_DIM, TEXT_PROJ)
    return nn.Sequential(spectral_norm(lin) if sn else lin, nn.LeakyReLU(0.2))


def tile(t: torch.Tensor, size: int) -> torch.Tensor:
    """(B, C) -> (B, C, size, size): copy the text vector to every pixel position."""
    return t[:, :, None, None].expand(-1, -1, size, size)


class StageIGenerator(nn.Module):
    """(z, text) -> 16x16 RGB image in [-1, 1]. Plain DCGAN generator."""

    def __init__(self, ngf: int = 64):
        super().__init__()
        self.text = text_projection()
        self.net = nn.Sequential(
            # input: (Z_DIM + TEXT_PROJ) x 1 x 1
            nn.ConvTranspose2d(Z_DIM + TEXT_PROJ, ngf * 4, 4, 1, 0, bias=False),  # -> 4x4
            nn.BatchNorm2d(ngf * 4), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),            # -> 8x8
            nn.BatchNorm2d(ngf * 2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, 3, 4, 2, 1),                              # -> 16x16
            nn.Tanh(),
        )
        self.apply(dcgan_init)

    def forward(self, z, text):
        x = torch.cat([z, self.text(text)], dim=1)[:, :, None, None]
        return self.net(x)


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        return torch.relu(x + self.body(x))          # skip connection: learn a correction


class StageIIGenerator(nn.Module):
    """
    (16x16 Stage-I image, text) -> 32x32 image. Encoder -> text fusion -> decoder.
    RESIDUAL refiner: output = upsampled Stage-I image + a learned correction.
    At initialisation the correction is ~0, so Stage-II starts as "Stage-I, enlarged"
    and only has to learn detail (a plain refiner first has to re-learn the whole image,
    and in our runs it collapsed to one colour).
    """

    def __init__(self, ngf: int = 32):
        super().__init__()
        c = ngf * 4
        self.text = text_projection()
        self.encode = nn.Sequential(                                   # 16x16 -> 8x8
            nn.Conv2d(3, ngf * 2, 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(ngf * 2, c, 4, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True))
        self.fuse = nn.Sequential(                                     # image features + text
            nn.Conv2d(c + TEXT_PROJ, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True),
            ResBlock(c))
        self.decode = nn.Sequential(                                   # 8 -> 16 -> 32
            nn.Upsample(scale_factor=2), nn.Conv2d(c, ngf * 2, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ngf * 2), nn.ReLU(True),
            nn.Upsample(scale_factor=2), nn.Conv2d(ngf * 2, ngf, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ngf), nn.ReLU(True),
            nn.Conv2d(ngf, 3, 3, 1, 1))                                # correction, no Tanh
        self.apply(dcgan_init)

    def forward(self, img16, text):
        h = self.encode(img16)
        h = self.fuse(torch.cat([h, tile(self.text(text), h.size(-1))], dim=1))
        base = F.interpolate(img16, scale_factor=2, mode="bilinear", align_corners=False)
        return (base + self.decode(h)).clamp(-1, 1)


class Discriminator(nn.Module):
    """
    Matching-aware discriminator for 16x16 or 32x32 images.
    image -> conv blocks (stride 2) -> 4x4 features, concat tiled text -> 1 logit.
    With use_sn=True every layer gets spectral normalisation (and no BatchNorm).
    """

    def __init__(self, img_size: int, ndf: int = 64, use_sn: bool = False):
        super().__init__()
        sn = spectral_norm if use_sn else (lambda m: m)
        norm = (lambda c: nn.Identity()) if use_sn else nn.BatchNorm2d
        self.text = text_projection(use_sn)
        layers, ch = [sn(nn.Conv2d(3, ndf, 4, 2, 1)), nn.LeakyReLU(0.2)], ndf
        size = img_size // 2
        while size > 4:                                  # halve until 4x4
            layers += [sn(nn.Conv2d(ch, ch * 2, 4, 2, 1, bias=False)), norm(ch * 2), nn.LeakyReLU(0.2)]
            ch, size = ch * 2, size // 2
        self.image = nn.Sequential(*layers)
        self.joint = nn.Sequential(
            sn(nn.Conv2d(ch + TEXT_PROJ, ch, 1, bias=False)), norm(ch), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch, 1, 4)))                     # 4x4 -> 1x1 logit
        self.apply(dcgan_init)

    def forward(self, img, text):
        h = self.image(img)
        return self.joint(torch.cat([h, tile(self.text(text), 4)], dim=1)).view(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":       # quick shape check: python models.py
    z, t = torch.randn(2, Z_DIM), torch.randn(2, TEXT_DIM)
    G1, G2 = StageIGenerator(), StageIIGenerator()
    x16 = G1(z, t)
    x32 = G2(x16, t)
    print("Stage-I", tuple(x16.shape), "Stage-II", tuple(x32.shape))
    print("D16", Discriminator(16)(x16, t).shape, "D32", Discriminator(32, use_sn=True)(x32, t).shape)
    for name, m in [("G1", G1), ("G2", G2), ("D16", Discriminator(16)), ("D32", Discriminator(32, use_sn=True))]:
        print(f"{name}: {n_params(m):,} params")
