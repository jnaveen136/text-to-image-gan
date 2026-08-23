"""
Conditional GAN models for text-to-image synthesis at 64x64.

Architecture follows Reed et al., "Generative Adversarial Text to Image
Synthesis" (ICML 2016) — the original text-to-image GAN (a.k.a. GAN-CLS).
The novelty over a vanilla DCGAN is that BOTH the generator and the
discriminator are *conditioned* on a text embedding, and the discriminator
is trained to be "matching aware": it must tell apart not only real vs. fake
images, but also whether an image matches its caption.

Text embeddings are produced by a frozen, pretrained CLIP text encoder
(see src/text_encoder.py). Because that encoder already understands language,
the GAN never has to learn language from scratch — this is the transfer
learning component of the project.
"""

import torch
import torch.nn as nn


def _weights_init(m: nn.Module) -> None:
    """DCGAN weight initialisation (mean 0, std 0.02)."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


class Generator(nn.Module):
    """
    Maps (noise z, text embedding t) -> 64x64 RGB image in [-1, 1].

    The text embedding is projected to a small vector, concatenated with the
    noise, and then upsampled with a stack of transposed convolutions.
    """

    def __init__(
        self,
        z_dim: int = 100,
        text_dim: int = 512,
        text_proj: int = 128,
        ngf: int = 64,
    ) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.text_dim = text_dim
        self.text_proj = text_proj

        # Compress the (large) CLIP embedding into a compact conditioning vector.
        self.text_reduce = nn.Sequential(
            nn.Linear(text_dim, text_proj),
            nn.LeakyReLU(0.2, inplace=True),
        )

        in_dim = z_dim + text_proj
        self.net = nn.Sequential(
            # input: (in_dim, 1, 1) -> (ngf*8, 4, 4)
            nn.ConvTranspose2d(in_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # (ngf*8, 4, 4) -> (ngf*4, 8, 8)
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # (ngf*4, 8, 8) -> (ngf*2, 16, 16)
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # (ngf*2, 16, 16) -> (ngf, 32, 32)
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # (ngf, 32, 32) -> (3, 64, 64)
            nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        )
        self.apply(_weights_init)

    def forward(self, z: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        t = self.text_reduce(text)                 # (N, text_proj)
        x = torch.cat([z, t], dim=1)               # (N, z_dim + text_proj)
        x = x.unsqueeze(-1).unsqueeze(-1)          # (N, C, 1, 1)
        return self.net(x)                         # (N, 3, 64, 64)


class Discriminator(nn.Module):
    """
    Matching-aware discriminator.

    Takes an image and a text embedding and outputs a single real/fake logit
    for the (image, text) *pair*. The image is downsampled to a 4x4 feature
    map; the projected text is spatially tiled to 4x4 and concatenated, so the
    final decision depends jointly on image content and caption.
    """

    def __init__(
        self,
        text_dim: int = 512,
        text_proj: int = 128,
        ndf: int = 64,
    ) -> None:
        super().__init__()
        self.text_reduce = nn.Sequential(
            nn.Linear(text_dim, text_proj),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.img_encoder = nn.Sequential(
            # (3, 64, 64) -> (ndf, 32, 32)
            nn.Conv2d(3, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf, 32, 32) -> (ndf*2, 16, 16)
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf*2, 16, 16) -> (ndf*4, 8, 8)
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # (ndf*4, 8, 8) -> (ndf*8, 4, 4)
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # After concatenating tiled text (text_proj channels) with the 4x4 map.
        self.joint = nn.Sequential(
            nn.Conv2d(ndf * 8 + text_proj, ndf * 8, 1, 1, 0, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),  # -> (N, 1, 1, 1)
        )
        self.apply(_weights_init)

    def forward(self, img: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        feat = self.img_encoder(img)               # (N, ndf*8, 4, 4)
        t = self.text_reduce(text)                 # (N, text_proj)
        t = t.unsqueeze(-1).unsqueeze(-1)          # (N, text_proj, 1, 1)
        t = t.expand(-1, -1, feat.size(2), feat.size(3))  # tile to 4x4
        joint = torch.cat([feat, t], dim=1)        # (N, ndf*8 + text_proj, 4, 4)
        out = self.joint(joint)                    # (N, 1, 1, 1)
        return out.view(-1)                        # (N,) raw logits
