import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from src.spectral_conv import SpectralConv3d
from .unet3d import UNet3d


class FourierLayer3d(nn.Module):
    """Couche Fourier classique (Figure 2b) : branche Fourier + branche linéaire W."""

    def __init__(self, width: int, modes1: int, modes2: int, modes3: int) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv3d(width, width, modes1, modes2, modes3)
        self.w = nn.Conv3d(width, width, kernel_size=1)  # Opérateur linéaire local W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.spectral_conv(x) + self.w(x))


class UFourierLayer3d(nn.Module):
    """Couche U-Fourier (Figure 2c, Éq. 11) : Fourier + U-Net + linéaire W."""

    def __init__(self, width: int, modes1: int, modes2: int, modes3: int) -> None:
        super().__init__()
        self.spectral_conv = SpectralConv3d(width, width, modes1, modes2, modes3)
        self.unet = UNet3d(width)
        self.w = nn.Conv3d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Équation (11) ligne pour ligne : sigma( K(v) + U(v) + W(v) )
        return F.relu(self.spectral_conv(x) + self.unet(x) + self.w(x))


class UFNO3d(nn.Module):
    """Architecture complète U-FNO 3D (Figure 2a).

    Peut aussi servir de FNO pur (baseline) en mettant n_fourier=6, n_ufourier=0.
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

        # 1. Lifting P (MLP : 12 canaux d'entrée -> 36 canaux cachés)
        self.fc0 = nn.Linear(in_channels, width)

        # 2. Séquence de couches Fourier puis U-Fourier
        layers = [FourierLayer3d(width, modes1, modes2, modes3) for _ in range(n_fourier)]
        layers += [UFourierLayer3d(width, modes1, modes2, modes3) for _ in range(n_ufourier)]
        self.layers = nn.ModuleList(layers)

        # 3. Projection Q (MLP : 36 -> 128 -> 1 canal de sortie)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Entrée x : (Batch, Z=96, R=200, T=24, C=12)
        x = self.fc0(x)                     # (B, 96, 200, 24, 36)
        x = x.permute(0, 4, 1, 2, 3)        # -> (B, 36, 96, 200, 24) pour Conv3d / FFT

        for layer in self.layers:
            x = layer(x)

        x = x.permute(0, 2, 3, 4, 1)        # -> (B, 96, 200, 24, 36) pour Linear Q
        x = F.relu(self.fc1(x))             # (B, 96, 200, 24, 128)
        x = self.fc2(x)                     # (B, 96, 200, 24, 1)
        return x.squeeze(-1)                # -> (B, 96, 200, 24), identique à sg_u / dP_u !


if __name__ == "__main__":
    # Test complet sur CPU avec exactement le format réel de sg_a -> sg_u
    model = UFNO3d(in_channels=12, out_channels=1, width=36, n_fourier=3, n_ufourier=3)
    x_dummy = torch.randn(2, 96, 200, 24, 12)
    y_dummy = model(x_dummy)

    n_params = sum(p.numel() for p in model.parameters())
    logger.success(f"Entrée a : {tuple(x_dummy.shape)} -> Sortie u : {tuple(y_dummy.shape)}")
    logger.info(f"Total des paramètres du modèle U-FNO complet : {n_params:,}")