import torch
import torch.nn as nn
from loguru import logger


class SpectralConv3d(nn.Module):
    """Couche de convolution spectrale 3D (branche Fourier du FNO / U-FNO).

    Correspond à l'opération : F^{-1}( R * F(v) ) sur les modes basses fréquences.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int,
        modes2: int,
        modes3: int,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Modes gardés selon Z (profondeur)
        self.modes2 = modes2  # Modes gardés selon R (rayon)
        self.modes3 = modes3  # Modes gardés selon T (temps)

        scale = 1.0 / (in_channels * out_channels)
        shape = (in_channels, out_channels, modes1, modes2, modes3)

        # Les 4 coins de basses fréquences dans l'espace de Fourier 3D (tenseur R, Éq. 10)
        self.weights1 = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(scale * torch.rand(shape, dtype=torch.cfloat))

    @staticmethod
    def compl_mul3d(input_ft: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Multiplication complexe entre canaux pour chaque fréquence (Équation 10)."""
        # (batch, in_c, x, y, z) * (in_c, out_c, x, y, z) -> (batch, out_c, x, y, z)
        return torch.einsum("bixyz,ioxyz->boxyz", input_ft, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, size_z, size_r, size_t = x.shape

        # 1. Passer dans l'espace des fréquences 3D (F)
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])

        # 2. Spectre de sortie vide (les hautes fréquences restent à 0 = troncature)
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            size_z,
            size_r,
            size_t // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        # 3. Multiplier uniquement les 4 coins basses fréquences par les poids appris R
        m1, m2, m3 = self.modes1, self.modes2, self.modes3
        out_ft[:, :, :m1, :m2, :m3] = self.compl_mul3d(x_ft[:, :, :m1, :m2, :m3], self.weights1)
        out_ft[:, :, -m1:, :m2, :m3] = self.compl_mul3d(x_ft[:, :, -m1:, :m2, :m3], self.weights2)
        out_ft[:, :, :m1, -m2:, :m3] = self.compl_mul3d(x_ft[:, :, :m1, -m2:, :m3], self.weights3)
        out_ft[:, :, -m1:, -m2:, :m3] = self.compl_mul3d(x_ft[:, :, -m1:, -m2:, :m3], self.weights4)

        # 4. Revenir dans l'espace géologique réel (F^{-1})
        x_out = torch.fft.irfftn(out_ft, s=(size_z, size_r, size_t))
        return x_out


if __name__ == "__main__":
    # Test unitaire local sur CPU avec les vraies dimensions de U-FNO : (Batch=2, C=36, Z=96, R=200, T=24)
    layer = SpectralConv3d(in_channels=36, out_channels=36, modes1=10, modes2=10, modes3=10)
    x_dummy = torch.randn(2, 36, 96, 200, 24)
    y_dummy = layer(x_dummy)

    n_params = sum(p.numel() for p in layer.parameters())
    logger.success(f"Entrée : {tuple(x_dummy.shape)} -> Sortie : {tuple(y_dummy.shape)}")
    logger.info(f"Paramètres complexes appris dans cette couche : {n_params:,}")