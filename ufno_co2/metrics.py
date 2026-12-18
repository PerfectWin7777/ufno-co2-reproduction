"""Evaluation metrics.

Gas saturation (Section 4.1 of the paper): metrics are computed "within the
plume", defined as cells that are non-zero in either the data or the prediction,
because SG is exactly 0 everywhere else and would inflate any score.
A network never outputs an exact 0, so a small threshold (``plume_eps``) stands
in for "non-zero" on the prediction side.

* ``mpe``      plume mean absolute error, in saturation points (x100).
* ``r2_plume`` R^2 inside the plume.

Pressure buildup: the paper reports a field "mean relative error" (MRE). Its
exact normalisation is not given in the text we could check, so we report
the relative L2 error (same as the loss) and an MRE normalised per sample by
max|dP|, and say so in the output. Do not compare the MRE digit-for-digit with
the paper before checking its definition.

Physics diagnostic (our addition): the CO2 pore volume sum(SG * phi * r * dr)
per time step. A model can have a small pixel error and still get the stored
volume wrong; this checks the quantity an engineer actually cares about.
"""

from __future__ import annotations

import torch

from .physics import CH, co2_pore_volume
from .losses import relative_l2


@torch.no_grad()
def sg_metrics(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor,
               plume_eps: float = 1e-3) -> dict[str, float]:
    active = mask > 0
    plume = active & ((true.abs() > 0) | (pred.abs() > plume_eps))
    if plume.sum() == 0:
        return {"mpe": 0.0, "r2_plume": 1.0}
    yt = true[plume]
    yp = pred[plume].clamp(0.0, 1.0)
    mpe = (yt - yp).abs().mean().item() * 100.0
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    return {"mpe": mpe, "r2_plume": (1 - ss_res / ss_tot).item()}


@torch.no_grad()
def dp_metrics(pred: torch.Tensor, true: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    active = mask > 0
    b = pred.shape[0]
    err = (pred - true).abs() * active
    scale = (true.abs() * active).reshape(b, -1).amax(dim=1).clamp_min(1e-12)
    mre = (err.reshape(b, -1).sum(1) / active.reshape(b, -1).sum(1) / scale).mean().item()
    yt, yp = true[active], pred[active]
    r2 = (1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()).item()
    return {"mre_over_max": mre, "r2_field": r2}


@torch.no_grad()
def pore_volume_error(pred: torch.Tensor, true: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Relative error on the CO2 pore volume, per sample and time step: (B, T)."""
    phi = a[:, :, :, 0, CH["porosity"]] * (a[:, :, :, 0, CH["kr"]] != 0)
    v_true = co2_pore_volume(true, phi)
    v_pred = co2_pore_volume(pred.clamp(0.0, 1.0), phi)
    return (v_pred - v_true).abs() / v_true.clamp_min(1e-12)


class MetricAccumulator:
    """Pools statistics over a whole split, so R^2 and MPE are computed over all
    plume cells at once (not averaged batch by batch)."""

    def __init__(self, target: str, plume_eps: float = 1e-3) -> None:
        self.target = target
        self.plume_eps = plume_eps
        self.n = 0.0          # cells in the evaluation region
        self.abs_err = 0.0
        self.sq_err = 0.0
        self.sum_y = 0.0
        self.sum_y2 = 0.0
        self.rel_l2: list[torch.Tensor] = []
        self.extra: list[torch.Tensor] = []   # pore-volume error (sg) or per-sample MRE (dp)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, true: torch.Tensor, a: torch.Tensor, mask: torch.Tensor) -> None:
        pred, true, a, mask = pred.float().cpu(), true.float().cpu(), a.float().cpu(), mask.float().cpu()
        self.rel_l2.append(relative_l2(pred, true, mask))
        active = mask > 0
        if self.target == "sg":
            region = active & ((true.abs() > 0) | (pred.abs() > self.plume_eps))
            yp = pred.clamp(0.0, 1.0)[region]
            self.extra.append(pore_volume_error(pred, true, a))
        else:
            region = active
            yp = pred[region]
            b = pred.shape[0]
            err = ((pred - true).abs() * active).reshape(b, -1).sum(1) / active.reshape(b, -1).sum(1)
            scale = (true.abs() * active).reshape(b, -1).amax(1).clamp_min(1e-12)
            self.extra.append(err / scale)
        yt = true[region]
        self.n += yt.numel()
        self.abs_err += (yt - yp).abs().sum().item()
        self.sq_err += ((yt - yp) ** 2).sum().item()
        self.sum_y += yt.sum().item()
        self.sum_y2 += (yt ** 2).sum().item()

    def compute(self) -> dict[str, float]:
        n = max(self.n, 1.0)
        ss_tot = self.sum_y2 - self.sum_y ** 2 / n
        r2 = 1.0 - self.sq_err / ss_tot if ss_tot > 0 else float("nan")
        out = {"rel_l2": torch.cat(self.rel_l2).mean().item() if self.rel_l2 else float("nan")}
        if self.target == "sg":
            pv = torch.cat(self.extra) if self.extra else torch.zeros(1, 24)
            out.update(
                mpe=self.abs_err / n * 100.0,
                r2_plume=r2,
                pore_volume_err_last=pv[:, -1].mean().item(),
                pore_volume_err_mean=pv.mean().item(),
            )
        else:
            out.update(mre_over_max=torch.cat(self.extra).mean().item() if self.extra else float("nan"),
                       r2_field=r2)
        return out
