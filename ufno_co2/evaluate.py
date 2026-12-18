"""Evaluate a trained model on a split and save metrics and figures.

    python -m ufno_co2.evaluate --checkpoint runs/<run>/best.pt --data /path/to/official/files
    python -m ufno_co2.evaluate --official-model sg_UFNO_4500_trained --official-repo ../ufno --data ...

Writes ``metrics.json`` (pooled metrics + error per time step) and a few
comparison figures in physical units (metres, days/years).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from loguru import logger
from torch.utils.data import DataLoader

from .data import hf_splits, load_split
from .losses import relative_l2
from .metrics import MetricAccumulator
from .model import UFNO3d


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[UFNO3d, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["model_config"])
    cfg["modes"] = tuple(cfg["modes"])
    model = UFNO3d(**cfg)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


@torch.no_grad()
def evaluate(model: UFNO3d, dataset, target: str, device, batch_size: int = 4, keep: int = 3):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    acc = MetricAccumulator(target)
    per_t_num = per_t_den = None
    examples = []
    model.to(device).eval()
    for a, u, mask in loader:
        a, u, mask = a.to(device), u.to(device), mask.to(device)
        pred = model(a)
        acc.update(pred, u, a, mask)
        # relative L2 error per time snapshot, pooled over samples
        num = (((pred - u) * mask) ** 2).sum(dim=(1, 2)).sum(0).cpu()
        den = ((u * mask) ** 2).sum(dim=(1, 2)).sum(0).cpu()
        per_t_num = num if per_t_num is None else per_t_num + num
        per_t_den = den if per_t_den is None else per_t_den + den
        if len(examples) < keep:
            examples.append((a[0].cpu(), u[0].cpu(), pred[0].cpu(), relative_l2(pred[:1], u[:1], mask[:1]).item()))
    metrics = acc.compute()
    metrics["rel_l2_per_time"] = (per_t_num.sqrt() / per_t_den.clamp_min(1e-12).sqrt()).tolist()
    return metrics, examples


def plot_examples(examples, target: str, out_dir: Path, times=(14, 20, 23)) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from .physics import R_CENTERS_M, denorm_dp_bar, time_labels

    labels = time_labels()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for n, (a, u, p, err) in enumerate(examples):
        rows = np.where((a[:, 0, 0, 0] != 0).numpy())[0]   # reservoir rows (kr != 0)
        depth = rows * 200.0 / 96
        official_grid = u.shape[1] == len(R_CENTERS_M)
        r = R_CENTERS_M if official_grid else np.arange(u.shape[1])
        if target == "dp":
            u, p = denorm_dp_bar(u), denorm_dp_bar(p)
        fig, axes = plt.subplots(3, len(times), figsize=(5 * len(times), 8), constrained_layout=True)
        for j, t in enumerate(times):
            yt, yp = u[rows, :, t].numpy(), p[rows, :, t].numpy()
            vmax = max(yt.max(), yp.max())
            for row, (img, title, cmap, lim) in enumerate([
                (yt, "simulation", "viridis", (0, vmax)),
                (yp, "U-FNO", "viridis", (0, vmax)),
                (yp - yt, "error", "RdBu_r", (-abs(yp - yt).max(), abs(yp - yt).max())),
            ]):
                ax = axes[row, j]
                im = ax.pcolormesh(r, depth, img, cmap=cmap, vmin=lim[0], vmax=lim[1], shading="auto")
                if official_grid:
                    ax.set_xlim(0, 3500)   # the plume never goes further in 30 years
                ax.invert_yaxis()
                ax.set_title(f"{title}, t = {labels[t] if official_grid else t}")
                ax.set_xlabel("r (m)" if official_grid else "radial index")
                ax.set_ylabel("depth (m)")
                fig.colorbar(im, ax=ax, fraction=0.03)
        fig.suptitle(f"{'Gas saturation' if target == 'sg' else 'Pressure buildup (bar)'} | sample {n} | rel. L2 = {err:.3f}")
        path = out_dir / f"example_{n}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Evaluate a U-FNO checkpoint")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint")
    src.add_argument("--official-model", help="pickled model from the authors")
    p.add_argument("--official-repo", default="../ufno", help="clone of gegewen/ufno (needed to unpickle)")
    p.add_argument("--data", required=True, help="hf-lite | hf-val | folder with official files")
    p.add_argument("--target", choices=["sg", "dp"], default="sg")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out", default="eval")
    p.add_argument("--cache-dir", default="data/hf_cache")
    a = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.checkpoint:
        model, _ = load_checkpoint(a.checkpoint, device)
    else:
        from .official import load_official_model
        model = load_official_model(a.official_model, a.official_repo, map_location=str(device))

    if a.data in ("hf-lite", "hf-val"):
        splits = hf_splits(a.data[3:], a.cache_dir, target=a.target)
        dataset = getattr(splits, a.split) or splits.val
        source = splits.source
    else:
        dataset = load_split(a.data, a.target, a.split)
        source = f"official {a.split} split in {a.data}"

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics, examples = evaluate(model, dataset, a.target, device, a.batch_size)
    metrics.update(data=source, split=a.split, n_samples=len(dataset))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_examples(examples, a.target, out)
    logger.success({k: v for k, v in metrics.items() if k != "rel_l2_per_time"})


if __name__ == "__main__":
    main()
