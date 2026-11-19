import torch
from torch.utils.data import Dataset, DataLoader
from loguru import logger


class UFNODataset(Dataset):
    """PyTorch dataset for U-FNO (supports the raw 5D format or the compact format, 25x smaller).

    Reconstructs each example on the fly as (96, 200, 24, 12), plus the active mask (porosity > 0).
    """

    def __init__(self, a_data: torch.Tensor | dict[str, torch.Tensor], u_data: torch.Tensor) -> None:
        self.u_data = u_data

        if isinstance(a_data, dict):
            # Compact format: {"static_2d": (N, 96, 200, 11), "time_1d": (N, 24)}
            self.is_compact = True
            self.static_2d = a_data["static_2d"]
            self.time_1d = a_data["time_1d"]
        else:
            # Raw format (e.g., lite10): (N, 96, 200, 24, 12)
            self.is_compact = False
            self.a_raw = a_data

    def __len__(self) -> int:
        return self.u_data.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.is_compact:
            s = self.static_2d[idx]  # (96, 200, 11)
            t = self.time_1d[idx]    # (24,)
            n_t = t.shape[0]

            # Broadcast without unnecessary memory copies, then assemble the 12 channels
            s_exp = s.unsqueeze(2).expand(-1, -1, n_t, -1)                 # (96, 200, 24, 11)
            t_exp = t.view(1, 1, n_t, 1).expand(s.shape[0], s.shape[1], -1, -1)
            a = torch.cat([s_exp, t_exp], dim=-1)                          # (96, 200, 24, 12)
        else:
            a = self.a_raw[idx]

        u = self.u_data[idx]  # (96, 200, 24)

        # Active mask: 1.0 in the actual rock (channel 2 porosity > 0), 0.0 in zero-padding
        mask = (a[:, :, :, 2] > 0).float()

        return a, u, mask


if __name__ == "__main__":
    # Local CPU test with 5 synthetic reservoirs (including 20 zero-padded rows at the bottom)
    static_fake = torch.rand(5, 96, 200, 11)
    static_fake[:, 76:, :, 2] = 0.0  # Simulate a 76-row reservoir within 96 rows
    time_fake = torch.linspace(0.0, 1.0, 24).repeat(5, 1)
    u_fake = torch.rand(5, 96, 200, 24)

    ds = UFNODataset({"static_2d": static_fake, "time_1d": time_fake}, u_fake)
    loader = DataLoader(ds, batch_size=2, shuffle=True)

    a_b, u_b, mask_b = next(iter(loader))
    logger.success(f"Batch ready -> a: {tuple(a_b.shape)}, u: {tuple(u_b.shape)}, mask: {tuple(mask_b.shape)}")
    logger.info(f"Active reservoir fraction in the batch: {mask_b.mean().item() * 100:.1f}% (expected ~79.2%)")