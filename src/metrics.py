import torch
from loguru import logger


@torch.no_grad()
def compute_plume_metrics(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute MPE (%) and R2_plume inside the CO2 plume (Section 4.1, Fig. 4A)."""
    # 1. Restrict calculations to the active reservoir
    active = (mask > 0) if mask is not None else torch.ones_like(y_true, dtype=torch.bool)

    # 2. "In-plume" mask (nonzero values in the ground truth OR prediction)
    plume = active & ((y_true > 1e-3) | (y_pred > 1e-3))

    if plume.sum() == 0:
        return {"mpe_pct": 0.0, "r2_plume": 1.0}

    yt = y_true[plume]
    yp = y_pred[plume].clamp(0.0, 1.0)  # Physical saturation remains between 0 and 1

    # MPE (%) : mean absolute error * 100
    mpe_pct = (yt - yp).abs().mean().item() * 100.0

    # R² inside the plume
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    r2_plume = (1.0 - ss_res / (ss_tot + 1e-8)).item()

    return {"mpe_pct": mpe_pct, "r2_plume": r2_plume}


if __name__ == "__main__":
    y_true = torch.zeros(2, 96, 200, 24)
    y_true[:, :40, :60, :] = torch.rand(2, 40, 60, 24) * 0.8 + 0.1
    mask = torch.ones_like(y_true)

    perfect = compute_plume_metrics(y_true, y_true, mask)
    noisy = compute_plume_metrics(y_true + 0.02 * torch.randn_like(y_true), y_true, mask)

    logger.success(f"Perfect prediction -> MPE: {perfect['mpe_pct']:.2f}% | R2: {perfect['r2_plume']:.4f}")
    logger.info(f"Noisy prediction -> MPE: {noisy['mpe_pct']:.2f}% | R2: {noisy['r2_plume']:.4f}")