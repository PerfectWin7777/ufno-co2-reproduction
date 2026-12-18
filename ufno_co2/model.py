"""U-FNO (Wen et al., 2022, Fig. 2) and its plain-FNO baseline.

Data flow for one sample, official sizes:

    a (96, 200, 24, 12)
      -> pad          (104, 208, 32, 12)   R and T: replicate, Z: zeros   [official Net3d]
      -> P  lifting   (104, 208, 32, 36)   Linear 12 -> width
      -> 3 x Fourier layer     sigma( K(v) + W(v) )
      -> 3 x U-Fourier layer   sigma( K(v) + U(v) + W(v) )               [Eq. 11]
      -> Q  projection (104, 208, 32, 1)   Linear width -> 128 -> 1
      -> crop         (96, 200, 24)

K = spectral convolution (keeps the lowest ``modes`` frequencies per axis),
U = mini 3D U-Net, W = 1x1x1 convolution (a per-cell linear map).

Why the padding: the FFT assumes the field is periodic. Without padding the
model must make the far edge of the reservoir and the well column agree,
and the last time step and the first one agree, which is physically wrong.
Padding by 8 cells gives the Fourier layers room to be non-periodic.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .spectral_conv import SpectralConv3d
from .unet3d import UNet3d


class FourierLayer3d(nn.Module):
    """sigma(K(v) + W(v)) -- Fig. 2b."""

    def __init__(self, width: int, modes: tuple[int, int, int]) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv3d(width, width, *modes)
        self.w = nn.Conv3d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.spectral_conv(x) + self.w(x))


class UFourierLayer3d(nn.Module):
    """sigma(K(v) + U(v) + W(v)) -- Fig. 2c, Eq. 11."""

    def __init__(self, width: int, modes: tuple[int, int, int], dropout: float = 0.0) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv3d(width, width, *modes)
        self.unet = UNet3d(width, dropout=dropout)
        self.w = nn.Conv3d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.spectral_conv(x) + self.unet(x) + self.w(x))


class UFNO3d(nn.Module):
    """U-FNO. ``n_fourier=6, n_ufourier=0`` gives the FNO baseline of the paper.

    Input  ``(B, Z, R, T, in_channels)``, output ``(B, Z, R, T)``.
    """

    def __init__(
        self,
        in_channels: int = 12,
        width: int = 36,
        modes: tuple[int, int, int] = (10, 10, 10),
        n_fourier: int = 3,
        n_ufourier: int = 3,
        padding: int = 8,
        dropout: float = 0.0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.padding = padding
        self.grad_checkpointing = grad_checkpointing
        self.config = dict(
            in_channels=in_channels, width=width, modes=tuple(modes), n_fourier=n_fourier,
            n_ufourier=n_ufourier, padding=padding, dropout=dropout,
        )

        self.fc0 = nn.Linear(in_channels, width)
        layers: list[nn.Module] = [FourierLayer3d(width, modes) for _ in range(n_fourier)]
        layers += [UFourierLayer3d(width, modes, dropout) for _ in range(n_ufourier)]
        self.layers = nn.ModuleList(layers)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        p = self.padding
        if p == 0:
            return x
        # Same as the official Net3d: replicate along R and T, zeros along Z.
        x = F.pad(x, (0, 0, 0, p, 0, p), mode="replicate")
        return F.pad(x, (0, 0, 0, 0, 0, 0, 0, p), mode="constant", value=0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nz, nr, nt = x.shape[1:4]
        x = self._pad(x)

        x = self.fc0(x).permute(0, 4, 1, 2, 3)          # (B, width, Z, R, T)
        for layer in self.layers:
            if self.grad_checkpointing and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        x = x.permute(0, 2, 3, 4, 1)                    # (B, Z, R, T, width)
        x = self.fc2(F.relu(self.fc1(x))).squeeze(-1)   # (B, Z, R, T)
        return x[:, :nz, :nr, :nt]

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(arch: str = "ufno", **kwargs) -> UFNO3d:
    """``arch``: 'ufno' (3 Fourier + 3 U-Fourier) or 'fno' (6 Fourier layers)."""
    if arch == "ufno":
        return UFNO3d(n_fourier=3, n_ufourier=3, **kwargs)
    if arch == "fno":
        return UFNO3d(n_fourier=6, n_ufourier=0, **kwargs)
    raise ValueError(f"unknown arch {arch!r}")
