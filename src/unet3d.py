import torch
import torch.nn as nn
from loguru import logger


class UNet3d(nn.Module):
    """Mini U-Net 3D à 2 étages (branche orange U de la Figure 2c).

    Rôle : capturer les détails fins locaux (bords du panache de CO2, hétérogénéités)
    perdus par la troncature des hautes fréquences dans Fourier.
    """

    def __init__(self, channels: int = 36) -> None:
        super().__init__()

        # --- Descente (Encodeur : rétrécit l'image par 2 à chaque étape avec stride=2) ---
        self.enc1 = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # --- Remontée (Décodeur : ré-agrandit par 2 avec ConvTranspose3d) ---
        self.dec2 = nn.Sequential(
            nn.ConvTranspose3d(channels, channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        # *2 canaux en entrée car on recolle la "skip connection" de enc1 (36 + 36 = 72)
        self.dec1 = nn.Sequential(
            nn.ConvTranspose3d(channels * 2, channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # --- Couche finale : mélange entrée + sortie remontée (36 + 36 = 72 -> 36) ---
        self.out_conv = nn.Conv3d(channels * 2, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Descente (compression)
        e1 = self.enc1(x)   # (B, 36, 48, 100, 12)
        e2 = self.enc2(e1)  # (B, 36, 24,  50,  6)

        # 2. Remontée + raccourcis ("skip connections")
        d2 = self.dec2(e2)                  # (B, 36, 48, 100, 12)
        d2_cat = torch.cat([d2, e1], dim=1) # (B, 72, 48, 100, 12)

        d1 = self.dec1(d2_cat)              # (B, 36, 96, 200, 24)
        d1_cat = torch.cat([d1, x], dim=1)  # (B, 72, 96, 200, 24)

        return self.out_conv(d1_cat)        # (B, 36, 96, 200, 24)


if __name__ == "__main__":
    unet = UNet3d(channels=36)
    x_dummy = torch.randn(2, 36, 96, 200, 24)
    y_dummy = unet(x_dummy)

    n_params = sum(p.numel() for p in unet.parameters())
    logger.success(f"Entrée : {tuple(x_dummy.shape)} -> Sortie : {tuple(y_dummy.shape)}")
    logger.info(f"Paramètres du mini U-Net : {n_params:,}")