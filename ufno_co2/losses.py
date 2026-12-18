"""Training loss of the paper (Section 3.5, Eq. 12), as implemented by the authors.

    L(y, y_hat) = ||y - y_hat||_2 / ||y||_2  +  beta * ||dy/dr - dy_hat/dr||_2 / ||dy/dr||_2

Details that matter and that follow the official training notebooks:

* Both norms are taken only over reservoir cells (``kr != 0``); zero-padded rows
  below thinner reservoirs are excluded.
* ``dy/dr`` is a central difference divided by the physical distance between
  the centres of cells i-1 and i+1 (see ``physics.radial_spacing``). The radial
  grid is strongly non-uniform, so this weights the near-well region, where the
  plume front is sharp, much more than a plain index difference would.
* The per-sample relative errors are SUMMED over the batch (``LpLoss(size_average=False)``).
  With Adam this barely changes the step, but it does change how strong the
  weight decay is relative to the gradient, so ``reduction='sum'`` is the default.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def relative_l2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None,
                eps: float = 1e-12) -> torch.Tensor:
    """Per-sample ||target - pred|| / ||target||, over masked cells. Returns (B,)."""
    if mask is not None:
        pred = pred * mask
        target = target * mask
    b = pred.shape[0]
    num = torch.linalg.vector_norm((target - pred).reshape(b, -1), dim=1)
    den = torch.linalg.vector_norm(target.reshape(b, -1), dim=1)
    return num / (den + eps)


def radial_derivative(y: torch.Tensor, spacing: torch.Tensor | None) -> torch.Tensor:
    """Central difference along R (axis 2) of (B, Z, R, T). Output has R - 2 cells.

    ``spacing`` (R - 2,) is the physical distance between neighbours i-1 and i+1.
    ``None`` falls back to an index difference (uniform grid).
    """
    dy = y[:, :, 2:, :] - y[:, :, :-2, :]
    if spacing is not None:
        dy = dy / spacing.view(1, 1, -1, 1)
    return dy


class UFNOLoss(nn.Module):
    def __init__(self, beta: float = 0.5, reduction: str = "sum", physical_gradient: bool = True) -> None:
        super().__init__()
        self.physical_gradient = physical_gradient
        if reduction not in ("sum", "mean"):
            raise ValueError("reduction must be 'sum' or 'mean'")
        self.beta = beta
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        spacing: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value = relative_l2(pred, target, mask)
        if self.beta:
            dmask = mask[:, :, 1:-1, :] if mask is not None else None
            grad = relative_l2(radial_derivative(pred, spacing), radial_derivative(target, spacing), dmask)
            value = value + self.beta * grad
        return value.sum() if self.reduction == "sum" else value.mean()
