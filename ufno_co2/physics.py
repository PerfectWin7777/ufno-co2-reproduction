"""Physical layout of the CO2 storage dataset (Wen et al., 2022).

Everything here comes from the authors' evaluation notebooks (gegewen/ufno) or
from the paper (Section 3): the 12 input channels, the radial and time grids,
and the formulas that turn normalised scalars back into physical units.

Grid conventions
----------------
* Tensors are laid out as ``(batch, Z=96, R=200, T=24, channel)``.
* ``Z`` is depth: 96 cells of 2.08 m (200 m). Thinner reservoirs are zero-padded,
  and the padding is where ``kr`` (channel 0) is exactly 0.
* ``R`` is the radial distance from the injection well. The simulator uses 200
  gradually coarsened cells; the dataset stores them on a uniform index grid
  (logarithmic conversion, Section 3.4), so one index step is NOT one fixed
  distance. Cell centres grow from ~3.7 m to ~100 km.
* ``T`` holds 24 snapshots on a geometric time grid (1 day to 30 years).
"""

from __future__ import annotations

import numpy as np
import torch

# Order taken from the docstring of SimpleBlock3d in the official ufno.py.
CHANNELS: tuple[str, ...] = (
    "kr",           # 0  horizontal (radial) permeability, log-scaled (k = exp(15 * value) mD)
    "kz",           # 1  vertical permeability, log-scaled
    "porosity",     # 2
    "inj_loc",      # 3  perforation map
    "inj_rate",     # 4  normalised injection rate (scalar broadcast)
    "pressure",     # 5  see note below
    "temperature",  # 6  see note below
    "swi",          # 7  irreducible water saturation
    "lam",          # 8  capillary-pressure scaling factor
    "grid_x",       # 9  radial cell size (used for the dy/dr loss term)
    "grid_y",       # 10 vertical grid
    "grid_t",       # 11 time (the only channel that varies along T)
)
# Note: the official docstring lists (pressure, temperature) as channels 5, 6 but its
# evaluation notebook de-normalises channel 5 as temperature and 6 as pressure.
# The model does not care; only the plotting labels below depend on it.

CH = {name: i for i, name in enumerate(CHANNELS)}
TIME_CHANNEL = CH["grid_t"]
RADIAL_SIZE_CHANNEL = CH["grid_x"]
MASK_CHANNEL = CH["kr"]

DZ_M = 200.0 / 96  # vertical cell size, metres

# Radial cell centres (m) and time snapshots (days), from the official eval notebooks.
R_CENTERS_M = np.cumsum(3.5938 * np.power(1.035012, np.arange(200))) + 0.1
TIMES_DAYS = np.cumsum(np.power(1.421245, np.arange(24)))


def radial_cell_widths_m() -> np.ndarray:
    """Width of each radial cell, from the distance between neighbouring centres."""
    edges = np.concatenate([[0.0], 0.5 * (R_CENTERS_M[1:] + R_CENTERS_M[:-1])])
    edges = np.concatenate([edges, [R_CENTERS_M[-1] + 0.5 * (R_CENTERS_M[-1] - R_CENTERS_M[-2])]])
    return np.diff(edges)


def time_labels() -> list[str]:
    out = []
    for t in TIMES_DAYS:
        out.append(f"{int(t)} d" if t < 365 else f"{round(int(t) / 365, 1)} y")
    return out


# De-normalisation of the scalar inputs (official eval notebook).
DENORM = {
    "inj_rate_mt_per_year": lambda a: (a * (3e6 - 3e5) + 3e5) / (1e6 / 365 * 1000 / 1.862),
    "temperature_c": lambda a: a * (180 - 30) + 30,
    "pressure_bar": lambda a: a * (300 - 100) + 100,
    "lam": lambda a: a * 0.4 + 0.3,
    "swi": lambda a: a * 0.2 + 0.1,
}


def denorm_dp_bar(dp: torch.Tensor | np.ndarray):
    """Pressure buildup output back to bar (official eval notebook)."""
    return dp * 18.772821433027488 + 4.172939172019009


def active_mask(a: torch.Tensor) -> torch.Tensor:
    """Reservoir cells, as in the official training loop: ``kr != 0``.

    ``a`` has shape (B, Z, R, T, C) or (Z, R, T, C); the result drops the channel axis.
    """
    return (a[..., MASK_CHANNEL] != 0).to(a.dtype)


def radial_spacing(a: torch.Tensor) -> torch.Tensor:
    """Distance used in the official central difference dy/dr.

    The official notebooks compute, from channel ``grid_x`` (cell sizes ``d_i``):
        grid_dx_i = d_{i-1} / 2 + d_i + d_{i+1} / 2   for i = 1 .. R-2
    which is the distance between the centres of cells i-1 and i+1.
    Returns a tensor of shape (R - 2,). ``a`` is a single sample (Z, R, T, C)
    or a batch, in which case the first sample is used (the grid is shared).
    """
    if a.dim() == 5:
        a = a[0]
    d = a[0, :, 0, RADIAL_SIZE_CHANNEL]
    return d[1:-1] + d[:-2] / 2 + d[2:] / 2


def co2_pore_volume(sg: torch.Tensor, porosity: torch.Tensor) -> torch.Tensor:
    """Relative CO2 pore volume per time step, sum(SG * phi * r * dr * dz).

    A physically meaningful scalar per snapshot: how much pore space the plume
    occupies. Constant factors (2*pi, dz) cancel in relative comparisons.
    ``sg``: (B, Z, R, T). ``porosity``: (B, Z, R). Returns (B, T).
    """
    nr = sg.shape[2]
    if nr == len(R_CENTERS_M):
        r = torch.as_tensor(R_CENTERS_M, dtype=sg.dtype, device=sg.device)
        dr = torch.as_tensor(radial_cell_widths_m(), dtype=sg.dtype, device=sg.device)
    else:  # not the official grid (tests, toy data): fall back to unit-spaced cells
        r = torch.arange(nr, dtype=sg.dtype, device=sg.device) + 0.5
        dr = torch.ones(nr, dtype=sg.dtype, device=sg.device)
    w = porosity * (r * dr).view(1, 1, -1)              # (B, Z, R)
    return (sg * w.unsqueeze(-1)).sum(dim=(1, 2))
