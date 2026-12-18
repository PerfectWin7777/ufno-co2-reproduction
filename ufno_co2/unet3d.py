"""Mini 3D U-Net used inside every U-Fourier layer (orange "U" path in Fig. 2c).

The layout follows the authors' reference implementation (gegewen/ufno, ``U_net``):
three stride-2 encoder stages (the last two followed by a stride-1 refinement
convolution), three transposed-convolution decoder stages with skip connections,
and a final 3x3x3 convolution over ``concat(input, decoder output)``.

Its job is to give back the high-frequency detail (plume front, thin layers)
that the Fourier path throws away when it truncates the spectrum.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Crop or zero-pad ``x`` so that its 3 spatial dims equal those of ``ref``.

    With the official padded grid (104 x 208 x 32) every size is divisible by 8
    and this is a no-op. It only matters for other grid sizes (tests, other
    datasets), where odd sizes would otherwise break the skip connections.
    """
    if x.shape[-3:] == ref.shape[-3:]:
        return x
    x = x[..., : ref.shape[-3], : ref.shape[-2], : ref.shape[-1]]
    pad = []
    for dim in (-1, -2, -3):
        pad += [0, ref.shape[dim] - x.shape[dim]]
    return F.pad(x, pad)


class UNet3d(nn.Module):
    def __init__(self, channels: int = 36, kernel_size: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        c = channels
        self.conv1 = self._conv(c, c, kernel_size, 2, dropout)
        self.conv2 = self._conv(c, c, kernel_size, 2, dropout)
        self.conv2_1 = self._conv(c, c, kernel_size, 1, dropout)
        self.conv3 = self._conv(c, c, kernel_size, 2, dropout)
        self.conv3_1 = self._conv(c, c, kernel_size, 1, dropout)

        self.deconv2 = self._deconv(c, c)
        self.deconv1 = self._deconv(2 * c, c)
        self.deconv0 = self._deconv(2 * c, c)

        self.output_layer = nn.Conv3d(2 * c, c, kernel_size, stride=1, padding=(kernel_size - 1) // 2)

    @staticmethod
    def _conv(c_in: int, c_out: int, k: int, stride: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv3d(c_in, c_out, k, stride=stride, padding=(k - 1) // 2, bias=False),
            nn.BatchNorm3d(c_out),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _deconv(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose3d(c_in, c_out, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.conv1(x)                       # 1/2 resolution
        e2 = self.conv2_1(self.conv2(e1))        # 1/4
        e3 = self.conv3_1(self.conv3(e2))        # 1/8 (bottleneck)

        d2 = _match(self.deconv2(e3), e2)                          # back to 1/4
        d1 = _match(self.deconv1(torch.cat([e2, d2], dim=1)), e1)  # back to 1/2
        d0 = _match(self.deconv0(torch.cat([e1, d1], dim=1)), x)   # full resolution
        return self.output_layer(torch.cat([x, d0], dim=1))
