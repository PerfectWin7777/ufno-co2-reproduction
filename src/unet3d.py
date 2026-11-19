import torch
import torch.nn as nn
from loguru import logger


class UNet3d(nn.Module):
    """Two-stage mini 3D U-Net (orange U branch in Figure 2c).

    Role: capture fine local details (CO2 plume boundaries and heterogeneities)
    lost through high-frequency truncation in Fourier space.
    """

    def __init__(self, channels: int = 36) -> None:
        super().__init__()

        # --- Downsampling (Encoder: halves the image at each stride=2 step) ---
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

        # --- Upsampling (Decoder: doubles the size with ConvTranspose3d) ---
        self.dec2 = nn.Sequential(
            nn.ConvTranspose3d(channels, channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        # *2 input channels because the enc1 skip connection is concatenated (36 + 36 = 72)
        self.dec1 = nn.Sequential(
            nn.ConvTranspose3d(channels * 2, channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # --- Final layer: combines the input and decoder output (36 + 36 = 72 -> 36) ---
        self.out_conv = nn.Conv3d(channels * 2, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Downsampling (compression)
        e1 = self.enc1(x)   # (B, 36, 48, 100, 12)
        e2 = self.enc2(e1)  # (B, 36, 24,  50,  6)

        # 2. Upsampling + skip connections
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
    logger.success(f"Input: {tuple(x_dummy.shape)} -> Output: {tuple(y_dummy.shape)}")
    logger.info(f"Mini U-Net parameters: {n_params:,}")