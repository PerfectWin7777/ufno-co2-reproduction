import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from src.spectral_conv import SpectralConv3d
from .unet3d import UNet3d


class FourierLayer3d(nn.Module):
    """Standard Fourier layer (Figure 2b): Fourier branch + linear branch W."""

    def __init__(self, width: int, modes1: int, modes2: int, modes3: int) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv3d(width, width, modes1, modes2, modes3)
        self.w = nn.Conv3d(width, width, kernel_size=1)  # Local linear operator W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.spectral_conv(x) + self.w(x))


class UFourierLayer3d(nn.Module):
    """U-Fourier layer (Figure 2c, Eq. 11): Fourier + U-Net + linear W."""

    def __init__(self, width: int, modes1: int, modes2: int, modes3: int) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv3d(width, width, modes1, modes2, modes3)
        self.unet = UNet3d(width)
        self.w = nn.Conv3d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Equation (11), component by component: sigma(K(v) + U(v) + W(v))
        return F.relu(self.spectral_conv(x) + self.unet(x) + self.w(x))


class UFNO3d(nn.Module):
    """Complete 3D U-FNO architecture (Figure 2a).

    It can also serve as a pure FNO baseline by setting n_fourier=6 and n_ufourier=0.
    """

    def __init__(
        self,
        in_channels: int = 12,
        out_channels: int = 1,
        width: int = 36,
        modes1: int = 10,
        modes2: int = 10,
        modes3: int = 10,
        n_fourier: int = 3,
        n_ufourier: int = 3,
    ) -> None:
        super().__init__()

        # 1. Lifting P (MLP: 12 input channels -> 36 hidden channels)
        self.fc0 = nn.Linear(in_channels, width)

        # 2. Sequence of Fourier layers followed by U-Fourier layers
        layers = [FourierLayer3d(width, modes1, modes2, modes3) for _ in range(n_fourier)]
        layers += [UFourierLayer3d(width, modes1, modes2, modes3) for _ in range(n_ufourier)]
        self.layers = nn.ModuleList(layers)

        # 3. Projection Q (MLP: 36 -> 128 -> 1 output channel)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x: (Batch, Z=96, R=200, T=24, C=12)
        x = self.fc0(x)                     # (B, 96, 200, 24, 36)
        x = x.permute(0, 4, 1, 2, 3)        # -> (B, 36, 96, 200, 24) for Conv3d / FFT

        for layer in self.layers:
            x = layer(x)

        x = x.permute(0, 2, 3, 4, 1)        # -> (B, 96, 200, 24, 36) for Linear Q
        x = F.relu(self.fc1(x))             # (B, 96, 200, 24, 128)
        x = self.fc2(x)                     # (B, 96, 200, 24, 1)
        return x.squeeze(-1)                # -> (B, 96, 200, 24), matching sg_u / dP_u


if __name__ == "__main__":
    # Complete CPU test using exactly the real sg_a -> sg_u format
    model = UFNO3d(in_channels=12, out_channels=1, width=36, n_fourier=3, n_ufourier=3)
    x_dummy = torch.randn(2, 96, 200, 24, 12)
    y_dummy = model(x_dummy)

    n_params = sum(p.numel() for p in model.parameters())
    logger.success(f"Input a: {tuple(x_dummy.shape)} -> Output u: {tuple(y_dummy.shape)}")
    logger.info(f"Total parameters in the complete U-FNO model: {n_params:,}")