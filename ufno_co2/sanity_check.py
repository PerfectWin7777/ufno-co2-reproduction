"""Overfit one synthetic plume on CPU: proves the forward pass, the loss and the
optimiser are wired correctly before spending GPU time.

    python -m ufno_co2.sanity_check
"""

import torch
from loguru import logger

from .losses import UFNOLoss
from .model import build_model


def synthetic_batch(b: int = 2, nz: int = 24, nr: int = 40, nt: int = 8):
    """Small reservoir with a radial plume whose front moves out with time."""
    a = torch.rand(b, nz, nr, nt, 12)
    a[:, nz - 4:, :, :, 0] = 0.0                       # zero-padded rows (kr == 0)
    r = torch.linspace(0, 1, nr).view(1, 1, nr, 1)
    t = torch.linspace(0.1, 1, nt).view(1, 1, 1, nt)
    a[..., 11] = t.expand(b, nz, nr, nt)
    a[..., 9] = 1.0                                    # uniform radial cell size
    mask = (a[..., 0] != 0).float()
    u = torch.sigmoid(20 * (0.6 * t - r)) * mask
    return a, u, mask


def run(steps: int = 30, seed: int = 0) -> tuple[float, float]:
    torch.manual_seed(seed)
    a, u, mask = synthetic_batch()
    model = build_model("ufno", width=12, modes=(4, 4, 3), padding=8)
    loss_fn = UFNOLoss()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = last = None
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = loss_fn(model(a), u, mask, None)
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
        if step % 5 == 0:
            logger.info(f"step {step:02d} | loss {last:.4f}")
    return first, last


if __name__ == "__main__":
    f, l_ = run()
    (logger.success if l_ < 0.5 * f else logger.error)(f"loss {f:.3f} -> {l_:.3f}")
