"""Draw every figure of docs/blog/ufno-co2-explained.md.

All figures are drawn from scratch: from public data (NOAA), from classical
analytical solutions, from the grid used by the dataset, and from this
repository's own model. None is a copy of a figure of Wen et al. (2022).

    python scripts/make_blog_figures.py            # writes docs/blog/figures/*.png
    python scripts/make_blog_figures.py --out DIR

Results figures that need a trained model are produced by ``ufno-evaluate``,
not here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from ufno_co2.physics import R_CENTERS_M, TIMES_DAYS, radial_cell_widths_m  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLOG = ROOT / "docs" / "blog"

# Palette: categorical slots in fixed order, one sequential ramp, neutral inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SEQ = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]   # light -> dark, one hue
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

YEAR_S = 365.25 * 86400.0


def note(fig, text: str) -> None:
    fig.text(0.0, -0.07, text, ha="left", va="top", fontsize=9, color=INK2)


# --------------------------------------------------------------------------
# Analytical physics used for illustration (sections 2 and 3 of the post)
# --------------------------------------------------------------------------
# A plausible deep saline aquifer. These are illustrative values, not the
# parameters of any sample in the dataset.
PHYS = dict(
    rate_mt_per_year=1.0,      # injected CO2
    rho_co2=700.0,             # kg/m3, supercritical
    mu_co2=5e-5,               # Pa s
    mu_w=6e-4,                 # Pa s
    swr=0.2,                   # residual water saturation
    corey=2.0,                 # Corey exponent, both phases
    h=100.0,                   # m, thickness
    phi=0.2,                   # porosity
    k=100 * 9.869233e-16,      # 100 mD in m2
    ct=1e-9,                   # 1/Pa, total compressibility
)


def q_reservoir() -> float:
    """Volumetric CO2 rate at reservoir conditions, m3/s."""
    return PHYS["rate_mt_per_year"] * 1e9 / PHYS["rho_co2"] / YEAR_S


def fractional_flow(s: np.ndarray) -> np.ndarray:
    """CO2 fractional flow f(S) with Corey relative permeabilities, no gravity."""
    sn = np.clip(s / (1 - PHYS["swr"]), 0, 1)
    krg = sn ** PHYS["corey"]
    krw = (1 - sn) ** PHYS["corey"]
    mg, mw = krg / PHYS["mu_co2"], krw / PHYS["mu_w"]
    return mg / (mg + mw + 1e-300)


def buckley_leverett_radial(r: np.ndarray, t_s: float) -> np.ndarray:
    """Radial Buckley-Leverett saturation S(r, t) (Welge construction)."""
    s = np.linspace(1e-6, 1 - PHYS["swr"] - 1e-6, 4000)
    f = fractional_flow(s)
    df = np.gradient(f, s)
    sf = s[np.argmax(f / s)]                     # shock: tangent from (0, 0)
    behind = s >= sf
    s_b, df_b = s[behind], df[behind]            # df decreases with s behind the front
    vol = q_reservoir() * t_s / (np.pi * PHYS["h"] * PHYS["phi"])
    r_of_s = np.sqrt(vol * df_b)                 # r^2 = Q t f'(S) / (pi h phi)
    order = np.argsort(r_of_s)
    out = np.interp(r, r_of_s[order], s_b[order], left=s_b[order][0], right=0.0)
    out[r > r_of_s.max()] = 0.0
    return out


def e1(x: np.ndarray) -> np.ndarray:
    """Exponential integral E1, by quadrature in log space (no SciPy needed)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x)
    for i, xi in enumerate(x):
        y = np.linspace(np.log(xi), np.log(xi + 60.0), 3000)
        out[i] = np.trapezoid(np.exp(-np.exp(y)), y)
    return out


def theis_dp_bar(r: np.ndarray, t_s: float) -> np.ndarray:
    """Pressure buildup of a constant-rate well in an infinite aquifer (Theis), bar."""
    p = PHYS
    u = r ** 2 * p["phi"] * p["mu_w"] * p["ct"] / (4 * p["k"] * t_s)
    return q_reservoir() * p["mu_w"] / (4 * np.pi * p["k"] * p["h"]) * e1(u) / 1e5


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_keeling(out: Path) -> None:
    data = np.loadtxt(BLOG / "data" / "noaa_co2_annmean_mlo.csv", delimiter=",",
                      comments="#", skiprows=4)
    year, co2 = data[:, 0], data[:, 1]
    forcing = 5.35 * np.log(co2 / 278.0)          # W/m2, Myhre et al. (1998)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.2), sharex=True,
                                 gridspec_kw=dict(hspace=0.35))
    a1.plot(year, co2, color=BLUE)
    a1.axhline(278, color=AXIS, lw=1, ls="--")
    a1.text(1960, 282, "pre-industrial level, about 278 ppm", color=INK2, fontsize=9)
    a1.set_ylim(260, 440)
    a1.set_ylabel("CO$_2$ (ppm)")
    a1.set_title("Atmospheric CO$_2$ at Mauna Loa, annual mean")
    a1.annotate(f"{co2[-1]:.0f} ppm in {int(year[-1])}", (year[-1], co2[-1]),
                xytext=(-120, 6), textcoords="offset points", color=INK, fontsize=10)

    a2.plot(year, forcing, color=ORANGE)
    a2.set_ylim(0, 2.6)
    a2.set_ylabel("W m$^{-2}$")
    a2.set_title(r"Radiative forcing from CO$_2$ alone, $\Delta F = 5.35\,\ln(C/C_0)$")
    a2.annotate(f"{forcing[-1]:.2f} W m$^{{-2}}$", (year[-1], forcing[-1]),
                xytext=(-80, 6), textcoords="offset points", color=INK, fontsize=10)
    a2.set_xlim(1958, 2025)
    note(fig, "Data: NOAA Global Monitoring Laboratory. Forcing formula: Myhre et al. (1998), "
              "with C0 = 278 ppm.")
    fig.savefig(out / "fig1_co2_and_forcing.png")
    plt.close(fig)


def fig_storage_sketch(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.08)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    layers = [  # (y0, y1, colour, label)
        (5.0, 6.0, "#f4f1ea", "surface and shallow aquifers"),
        (3.6, 5.0, "#e9e5dc", "overburden"),
        (2.9, 3.6, "#b9b3a8", "caprock (shale, low permeability)"),
        (0.9, 2.9, "#f6e7c8", "storage reservoir (porous sandstone, brine filled)"),
        (0.0, 0.9, "#b9b3a8", "base seal"),
    ]
    for y0, y1, c, lab in layers:
        ax.add_patch(Rectangle((0, y0), 10, y1 - y0, color=c, lw=0))
        ax.text(9.9, (y0 + y1) / 2 + (0.15 if y0 == 0.0 else 0), lab, ha="right",
                va="center", fontsize=9, color=INK)
    # well and perforations
    ax.add_patch(Rectangle((1.0, 1.5), 0.12, 4.5, color="#4a4a4a", lw=0))
    ax.add_patch(Rectangle((0.98, 1.5), 0.16, 0.9, color=ORANGE, lw=0))
    ax.text(1.25, 5.55, "injection well", fontsize=9, color=INK)
    ax.text(1.25, 1.05, "perforated interval (orange)", fontsize=8, color=INK2)
    # plume: buoyant, spreads under the caprock
    plume = Polygon([(1.14, 1.5), (2.3, 1.62), (3.3, 2.1), (4.6, 2.55), (6.6, 2.75),
                     (7.2, 2.88), (1.14, 2.88)], closed=True, fc=BLUE, alpha=0.55, lw=0)
    ax.add_patch(plume)
    ax.text(3.0, 2.5, "CO$_2$ plume", fontsize=10, color="white", weight="bold")
    # radius axis, drawn in the overburden
    ax.annotate("", xy=(1.14, 4.15), xytext=(8.6, 4.15),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
    ax.text(4.9, 4.22, "radius r (the model's horizontal axis, up to 100 km)",
            fontsize=8.5, color=INK2, ha="center", va="bottom")
    # thickness
    ax.annotate("", xy=(0.45, 0.9), xytext=(0.45, 2.9),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
    ax.text(0.3, 1.9, "z", fontsize=10, color=INK2, ha="right", va="center")
    # pressure footprint, drawn in the base seal row
    ax.add_patch(FancyArrowPatch((1.14, 0.62), (7.4, 0.62), arrowstyle="-|>",
                                 mutation_scale=10, color=INK2, lw=1))
    ax.text(1.2, 0.22, "pressure buildup reaches much farther than the plume", fontsize=8.5,
            color=INK2)
    fig.text(0.01, 0.02, "Sketch, not to scale. Radial symmetry around the well turns a 3D "
                         "reservoir into a 2D (r, z) section.", fontsize=9, color=INK2)
    fig.savefig(out / "fig2_storage_sketch.png")
    plt.close(fig)


def fig_grid(out: Path) -> None:
    widths = radial_cell_widths_m()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(wspace=0.3))
    idx = np.arange(len(R_CENTERS_M))
    a1.semilogy(idx, R_CENTERS_M, color=BLUE, label="cell centre r")
    a1.semilogy(idx, widths, color=ORANGE, label="cell width")
    a1.set_xlabel("radial index i (what the network sees)")
    a1.set_ylabel("metres")
    a1.set_title("Radial grid: 200 cells, from 3.7 m to 100 km")
    a1.text(95, 1e4, "cell centre r", color=INK, fontsize=9, ha="right")
    a1.text(135, 70, "cell width", color=INK, fontsize=9, ha="left")
    a1.grid(True, which="both", lw=0.5)

    days = TIMES_DAYS
    a2.semilogy(np.arange(len(days)), days / 365.25, "o", color=BLUE, ms=6)
    a2.set_xlabel("snapshot index")
    a2.set_ylabel("years since injection began")
    a2.set_title("Time grid: 24 snapshots, 1 day to 30 years")
    for j in (0, 10, 23):
        a2.annotate(f"{days[j]:.0f} d" if days[j] < 365 else f"{days[j] / 365.25:.1f} y",
                    (j, days[j] / 365.25), xytext=(8, -4), textcoords="offset points",
                    fontsize=9, color=INK)
    a2.grid(True, which="both", lw=0.5)
    note(fig, "Cell widths grow by 3.5 % per cell and snapshot intervals by 42 % per step, so one "
              "index step is not a fixed distance or duration. Grids from the authors' "
              "evaluation notebooks.")
    fig.savefig(out / "fig4_grids.png")
    plt.close(fig)


def fig_two_scales(out: Path) -> None:
    r = np.logspace(-1, 5, 1200)
    times = [30 / 365.25, 1.0, 10.0, 30.0]
    labels = ["1 month", "1 year", "10 years", "30 years"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(wspace=0.28))
    fronts, reach = [], []
    for t, lab, c in zip(times, labels, SEQ):
        s = buckley_leverett_radial(r, t * YEAR_S)
        dp = theis_dp_bar(r, t * YEAR_S)
        a1.semilogx(r, s, color=c, label=lab)
        a2.semilogx(r, dp, color=c, label=lab)
        fronts.append(r[np.nonzero(s)[0].max()])
        reach.append(r[np.argmin(np.abs(dp - 0.1))])
    a1.set_xlim(0.1, 1e5)
    a2.set_xlim(0.1, 1e5)
    a1.set_ylim(0, 0.85)
    a1.set_xlabel("distance from the well r (m)")
    a2.set_xlabel("distance from the well r (m)")
    a1.set_ylabel("CO$_2$ saturation")
    a2.set_ylabel("pressure buildup (bar)")
    a1.set_title("Saturation: a sharp front that moves slowly")
    a2.set_title("Pressure: a smooth signal that travels far")
    a1.legend(loc="upper right", fontsize=9)
    a2.legend(loc="upper right", fontsize=9)
    a1.annotate(f"front at {fronts[-1] / 1000:.1f} km\nafter 30 years", (fronts[-1], 0.25),
                xytext=(20, 70), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a2.annotate(f"0.1 bar reaches {reach[-1] / 1000:.0f} km", (reach[-1], 0.1),
                xytext=(-110, 120), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    note(fig, "Analytical illustration, not the dataset: radial Buckley-Leverett (left, no gravity "
              "or capillarity) and Theis (right, single phase, infinite aquifer). 1 Mt/yr, "
              "h = 100 m, 100 mD, porosity 0.2.")
    fig.savefig(out / "fig3_two_scales.png")
    plt.close(fig)
    return fronts[-1], reach[-1]


def truncate_modes(y: np.ndarray, k: int, pad: int = 8) -> np.ndarray:
    """Keep the k lowest Fourier modes, with the model's replicate padding."""
    yp = np.concatenate([y, np.full(pad, y[-1])])
    c = np.fft.rfft(yp)
    c[k:] = 0
    return np.fft.irfft(c, n=len(yp))[: len(y)]


def truncate_modes_mirror(y: np.ndarray, k: int) -> np.ndarray:
    """Same truncation on the even (mirrored) extension: no jump where the period wraps."""
    yp = np.concatenate([y, y[::-1]])
    c = np.fft.rfft(yp)
    c[k:] = 0
    return np.fft.irfft(c, n=len(yp))[: len(y)]


def fig_fourier(out: Path) -> dict:
    r = R_CENTERS_M
    idx = np.arange(len(r))
    t = 10 * YEAR_S
    sat = buckley_leverett_radial(r, t)
    dp = theis_dp_bar(r, t)
    kept = 10

    ks = np.arange(1, 61)

    def err(fn, y, k):
        return np.linalg.norm(fn(y, k) - y) / np.linalg.norm(y)

    e = {
        (name, ext): np.array([err(fn, y, k) for k in ks])
        for name, y in (("saturation", sat), ("pressure", dp))
        for ext, fn in (("pad8", truncate_modes), ("mirror", truncate_modes_mirror))
    }

    fig = plt.figure(figsize=(11, 3.9))
    gs = fig.add_gridspec(1, 3, wspace=0.32)
    a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    for ax, y, title in ((a1, sat, "Saturation, 10 years"),
                         (a2, dp, "Pressure buildup (bar), 10 years")):
        ax.plot(idx, y, color=INK, lw=1.4, label="exact")
        ax.plot(idx, truncate_modes(y, kept), color=ORANGE, lw=1.6,
                label=f"{kept} modes, padding 8")
        ax.plot(idx, truncate_modes_mirror(y, kept), color=BLUE, lw=1.6,
                label=f"{kept} modes, mirrored")
        ax.set_title(title)
        ax.set_xlabel("radial index i")
    a1.legend(fontsize=8.5, loc="upper right")
    for (name, ext), v in e.items():
        a3.semilogy(ks, v, color=BLUE if ext == "mirror" else ORANGE,
                    ls="-" if name == "saturation" else "--",
                    label=f"{name}, {'mirrored' if ext == 'mirror' else 'padding 8'}")
    a3.axvline(kept, color=AXIS, ls=":", lw=1)
    a3.text(kept + 1.5, 0.012, "modes kept\nby the model", fontsize=9, color=INK2)
    a3.set_title("Error left by truncation")
    a3.set_xlabel("Fourier modes kept along r")
    a3.set_ylabel("relative L2 error")
    a3.legend(fontsize=8, loc="upper right")
    a3.set_ylim(1e-2, 1.5)
    note(fig, "Profiles of Figure 3 sampled on the dataset's radial grid. Orange: the model's "
              "replicate padding of 8 cells. Blue: a mirrored copy, which removes the jump where "
              "the Fourier period wraps around.\nA 1D linear illustration only: the real layer "
              "is 3D, adds the W and U-Net branches, and is followed by a non-linearity.")
    fig.savefig(out / "fig5_fourier_truncation.png")
    plt.close(fig)
    return {f"{n}_{x}_10": float(v[kept - 1]) for (n, x), v in e.items()}


def _box(ax, x, y, w, h, text, fc, ec=None, fs=9.5, color=INK, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec or fc, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            weight=weight)


def _arrow(ax, p, q, color=INK2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.2))


def fig_architecture(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    # top row: the whole network
    y, h = 4.6, 0.9
    blocks = [
        (0.1, 1.25, "input a\n12 channels", "#eef3fb"),
        (1.65, 1.15, "lift P\n12 to 36", "#dbe8fa"),
        (3.1, 1.65, "Fourier layer\n× 3", "#b6d5f8"),
        (5.05, 1.85, "U-Fourier layer\n× 3", "#84b9f3"),
        (7.2, 1.35, "project Q\n36 to 128 to 1", "#dbe8fa"),
        (8.85, 2.05, "output u\nCO$_2$ saturation or\npressure buildup", "#eef3fb"),
    ]
    for x, w, t, c in blocks:
        _box(ax, x, y, w, h, t, c)
    for (x0, w0, *_), (x1, *_) in zip(blocks[:-1], blocks[1:]):
        _arrow(ax, (x0 + w0 + 0.02, y + h / 2), (x1 - 0.02, y + h / 2))
    ax.text(0.1, 5.85, "Whole network, one 3D field in and one 3D field out "
                       "(96 × 200 × 24, padded to 104 × 208 × 32 inside)",
            fontsize=10.5, color=INK, weight="semibold")

    # bottom: zoom on one U-Fourier layer
    ax.add_patch(Rectangle((0.1, 0.15), 10.8, 3.95, fc="#f7f9fc", ec=GRID, lw=1))
    ax.text(0.3, 3.82, "Inside one U-Fourier layer (a Fourier layer is the same without "
                       "the U-Net branch)", fontsize=10.5, color=INK, weight="semibold")
    ax.plot([5.97, 5.97], [4.6, 4.1], color=INK2, lw=1, ls=":")
    _box(ax, 0.4, 1.55, 1.2, 0.9, "$v_l$\n36 channels", "#dbe8fa")
    rows = [  # y, boxes along the branch
        (2.65, [("FFT in z, r, t", 1.5), ("keep 10×10×10\nlowest modes,\nmultiply by $R$", 1.9),
                ("inverse FFT", 1.4)], "global: Fourier branch $\\mathcal{K}v$"),
        (1.55, [("1×1×1 convolution $W$", 2.4)], "pointwise: linear branch $Wv$"),
        (0.45, [("3-level 3D U-Net", 2.6)], "local: U-Net branch, "
                                                         "sharp features"),
    ]
    for yy, bxs, lab in rows:
        x = 2.15
        prev = None
        for t, w in bxs:
            _box(ax, x, yy, w, 0.8, t, "white", ec=AXIS, fs=9)
            if prev is not None:
                _arrow(ax, (prev, yy + 0.4), (x - 0.02, yy + 0.4))
            prev = x + w
            x += w + 0.35
        _arrow(ax, (1.6, 2.0), (2.13, yy + 0.4))
        _arrow(ax, (prev + 0.02, yy + 0.4), (7.7, 2.0))
        ax.text(2.15, yy + 0.86, lab, fontsize=8.5, color=INK2)
    ax.add_patch(plt.Circle((7.85, 2.0), 0.17, fc="white", ec=INK, lw=1.2))
    ax.text(7.85, 2.0, "+", ha="center", va="center", fontsize=13, color=INK)
    _box(ax, 8.3, 1.6, 0.95, 0.8, "ReLU", "white", ec=AXIS)
    _arrow(ax, (8.02, 2.0), (8.28, 2.0))
    _box(ax, 9.65, 1.55, 1.1, 0.9, "$v_{l+1}$", "#dbe8fa")
    _arrow(ax, (9.27, 2.0), (9.63, 2.0))
    fig.savefig(out / "fig6_architecture.png")
    plt.close(fig)


def fig_params(out: Path) -> dict:
    import torch  # noqa: F401  (imported lazily: the other figures do not need it)

    from ufno_co2.model import build_model

    ufno, fno = build_model("ufno"), build_model("fno")
    groups = {
        "Fourier weights R (6 layers)": 0, "U-Nets (3 layers)": 0,
        "pointwise W (6 layers)": 0, "lift P and projection Q": 0,
    }
    for name, p in ufno.named_parameters():
        n = p.numel()
        if "spectral" in name:
            groups["Fourier weights R (6 layers)"] += n
        elif "unet" in name:
            groups["U-Nets (3 layers)"] += n
        elif name.startswith("layers"):
            groups["pointwise W (6 layers)"] += n
        else:
            groups["lift P and projection Q"] += n
    total = ufno.count_params()
    assert sum(groups.values()) == total

    fig, ax = plt.subplots(figsize=(9, 2.9))
    names = list(groups)[::-1]
    vals = [groups[k] for k in names]
    bars = ax.barh(names, vals, color=[BLUE] * len(vals), height=0.55)
    ax.set_xscale("log")
    ax.set_xlim(1e3, 1e8)
    for b, v in zip(bars, vals):
        ax.text(v * 1.15, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=9.5,
                color=INK)
    ax.set_title(f"Where the {total:,} parameters of U-FNO sit "
                 f"(FNO baseline: {fno.count_params():,})")
    ax.set_xlabel("parameters (log scale); complex Fourier weights count once each")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "fig7_parameters.png")
    plt.close(fig)
    return {"ufno": total, "fno": fno.count_params(), **groups}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=BLOG / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_keeling(args.out)
    fig_storage_sketch(args.out)
    fig_grid(args.out)
    front, reach = fig_two_scales(args.out)
    errs = fig_fourier(args.out)
    fig_architecture(args.out)
    params = fig_params(args.out)
    print(f"plume front after 30 y: {front:.0f} m; 0.1 bar reach after 30 y: {reach:.0f} m")
    print("truncation error with 10 modes:", {k: round(v, 4) for k, v in errs.items()})
    print("parameters:", params)
    print(f"figures written to {args.out}")


if __name__ == "__main__":
    main()
