import torch
from torch.utils.data import Dataset, DataLoader
from loguru import logger


class UFNODataset(Dataset):
    """Dataset PyTorch pour U-FNO (supporte le format brut 5D ou notre format compact 25x plus léger).

    Reconstruit à la volée chaque exemple (96, 200, 24, 12) + le masque actif (porosité > 0).
    """

    def __init__(self, a_data: torch.Tensor | dict[str, torch.Tensor], u_data: torch.Tensor) -> None:
        self.u_data = u_data

        if isinstance(a_data, dict):
            # Format compact : {"static_2d": (N, 96, 200, 11), "time_1d": (N, 24)}
            self.is_compact = True
            self.static_2d = a_data["static_2d"]
            self.time_1d = a_data["time_1d"]
        else:
            # Format brut (ex: lite10) : (N, 96, 200, 24, 12)
            self.is_compact = False
            self.a_raw = a_data

    def __len__(self) -> int:
        return self.u_data.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_compact:
            s = self.static_2d[idx]  # (96, 200, 11)
            t = self.time_1d[idx]    # (24,)
            n_t = t.shape[0]

            # Étendre sans copier inutilement en mémoire, puis assembler les 12 canaux
            s_exp = s.unsqueeze(2).expand(-1, -1, n_t, -1)                 # (96, 200, 24, 11)
            t_exp = t.view(1, 1, n_t, 1).expand(s.shape[0], s.shape[1], -1, -1)
            a = torch.cat([s_exp, t_exp], dim=-1)                          # (96, 200, 24, 12)
        else:
            a = self.a_raw[idx]

        u = self.u_data[idx]  # (96, 200, 24)

        # Masque actif : 1.0 dans la vraie roche (porosité Canal 2 > 0), 0.0 dans le zero-padding
        mask = (a[:, :, :, 2] > 0).float()

        return a, u, mask


if __name__ == "__main__":
    # Test local sur CPU avec 5 faux réservoirs (dont 20 lignes de zero-padding en bas)
    static_fake = torch.rand(5, 96, 200, 11)
    static_fake[:, 76:, :, 2] = 0.0  # Simule un réservoir de 76 lignes sur 96
    time_fake = torch.linspace(0.0, 1.0, 24).repeat(5, 1)
    u_fake = torch.rand(5, 96, 200, 24)

    ds = UFNODataset({"static_2d": static_fake, "time_1d": time_fake}, u_fake)
    loader = DataLoader(ds, batch_size=2, shuffle=True)

    a_b, u_b, mask_b = next(iter(loader))
    logger.success(f"Batch prêt -> a: {tuple(a_b.shape)}, u: {tuple(u_b.shape)}, mask: {tuple(mask_b.shape)}")
    logger.info(f"Fraction active du réservoir dans le batch : {mask_b.mean().item() * 100:.1f}% (attendu ~79.2%)")