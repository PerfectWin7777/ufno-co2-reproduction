"""Training entry point.

    python -m ufno_co2.train --data hf-lite                      # smoke test (10 cases)
    python -m ufno_co2.train --data hf-val                       # 400/50/50 from the validation set
    python -m ufno_co2.train --data /path/to/official/files      # paper setting (4500/500/500)
    python -m ufno_co2.train ... --resume runs/<name>/last.pt     # continue after a Kaggle time-out

Defaults reproduce the authors' notebooks: width 36, 10 modes per axis, batch 4,
Adam lr 1e-3 with weight decay 1e-4, StepLR (step 2, gamma 0.9, 100 epochs) for
gas saturation and (step 4, gamma 0.85, 140 epochs) for pressure buildup,
loss = relative L2 + 0.5 * relative L2 of dy/dr, summed over the batch.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader

from .data import Splits, hf_splits, official_splits
from .losses import UFNOLoss
from .metrics import MetricAccumulator
from .model import UFNO3d, build_model
from .physics import radial_spacing

PRESETS = {
    "sg": dict(epochs=100, scheduler_step=2, scheduler_gamma=0.9),
    "dp": dict(epochs=140, scheduler_step=4, scheduler_gamma=0.85),
}


@dataclass
class TrainConfig:
    data: str = "hf-lite"
    target: str = "sg"
    arch: str = "ufno"
    width: int = 36
    modes: tuple[int, int, int] = (10, 10, 10)
    padding: int = 8
    epochs: int | None = None
    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler_step: int | None = None
    scheduler_gamma: float | None = None
    beta: float = 0.5
    physical_gradient: bool = True
    loss_reduction: str = "sum"
    seed: int = 0
    grad_checkpointing: bool = False
    max_hours: float | None = None
    num_workers: int = 2
    out_dir: str = "runs"
    run_name: str | None = None
    cache_dir: str = "data/hf_cache"
    extra: dict = field(default_factory=dict)

    def resolved(self) -> "TrainConfig":
        p = PRESETS[self.target]
        if self.epochs is None:
            self.epochs = p["epochs"]
        if self.scheduler_step is None:
            self.scheduler_step = p["scheduler_step"]
        if self.scheduler_gamma is None:
            self.scheduler_gamma = p["scheduler_gamma"]
        if self.run_name is None:
            self.run_name = f"{self.target}_{self.arch}_w{self.width}_{self.data.replace('/', '_').strip('_')[-24:]}"
        return self


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_splits(cfg: TrainConfig) -> Splits:
    if cfg.data == "hf-lite":
        return hf_splits("lite", cfg.cache_dir, target=cfg.target)
    if cfg.data == "hf-val":
        return hf_splits("val", cfg.cache_dir, target=cfg.target)
    return official_splits(cfg.data, cfg.target)


def make_model(cfg: TrainConfig) -> UFNO3d:
    return build_model(cfg.arch, width=cfg.width, modes=tuple(cfg.modes), padding=cfg.padding,
                       grad_checkpointing=cfg.grad_checkpointing)


def run_epoch(model, loader, criterion, device, optimizer=None, log_every: int = 50,
              epoch: int = 0, target: str = "sg") -> tuple[float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    total, n_seen = 0.0, 0
    acc = None if training else MetricAccumulator(target)
    t0 = time.time()
    for i, (a, u, mask) in enumerate(loader, start=1):
        a, u, mask = a.to(device, non_blocking=True), u.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        spacing = radial_spacing(a) if criterion.physical_gradient else None
        with torch.set_grad_enabled(training):
            pred = model(a)
            loss = criterion(pred, u, mask, spacing)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if i % log_every == 0 or i == len(loader):
                logger.info(f"  epoch {epoch:03d} | batch {i:04d}/{len(loader):04d} | "
                            f"loss/sample {loss.item() / a.shape[0]:.4f} | {time.time() - t0:.0f}s")
        else:
            acc.update(pred, u, a, mask)
        # Always report the per-sample loss, whatever the reduction used for the gradient.
        per_sample = loss.item() if criterion.reduction == "mean" else loss.item() / a.shape[0]
        total += per_sample * a.shape[0]
        n_seen += a.shape[0]
    metrics = acc.compute() if acc is not None else {}
    return total / max(n_seen, 1), metrics


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best: float,
                    cfg: TrainConfig, history: list) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "model_config": model.config,
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "epoch": epoch, "best_val_loss": best, "train_config": asdict(cfg), "history": history,
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()},
    }, tmp)
    tmp.replace(path)  # atomic: a time-out mid-write never corrupts the last good checkpoint


def train(cfg: TrainConfig, resume: str | None = None) -> Path:
    cfg = cfg.resolved()
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.out_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    splits = get_splits(cfg)
    if not splits.comparable_to_paper:
        logger.warning(f"Data: {splits.source}. Results will NOT be comparable to the paper.")
    else:
        logger.info(f"Data: {splits.source}")
    g = torch.Generator().manual_seed(cfg.seed)
    pin = device.type == "cuda"
    train_loader = DataLoader(splits.train, batch_size=cfg.batch_size, shuffle=True, generator=g,
                              num_workers=cfg.num_workers, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(splits.val, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=pin)

    model = make_model(cfg).to(device)
    criterion = UFNOLoss(beta=cfg.beta, reduction=cfg.loss_reduction, physical_gradient=cfg.physical_gradient)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.scheduler_step, gamma=cfg.scheduler_gamma)

    start_epoch, best, history = 1, float("inf"), []
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best_val_loss"], ck["history"]
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        logger.info(f"Resumed from {resume} at epoch {start_epoch}")

    meta = {"config": asdict(cfg), "data_source": splits.source, "comparable_to_paper": splits.comparable_to_paper,
            "n_params": model.count_params(), "device": str(device), "torch": torch.__version__}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))
    logger.info(f"{cfg.arch.upper()} | {model.count_params():,} parameters | device {device} | run {run_dir}")

    t_start = time.time()
    epoch_times: list[float] = []
    for epoch in range(start_epoch, cfg.epochs + 1):
        t_ep = time.time()
        train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer, epoch=epoch, target=cfg.target)
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, device, target=cfg.target)
        scheduler.step()
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": train_loss,
               "val_loss": val_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "model_config": model.config, "epoch": epoch,
                        "val_loss": val_loss, "train_config": asdict(cfg)}, run_dir / "best.pt")
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, epoch, best, cfg, history)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))
        logger.success(" | ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        epoch_times.append(time.time() - t_ep)
        if cfg.max_hours is not None:
            elapsed = (time.time() - t_start) / 3600
            if elapsed + 1.2 * max(epoch_times) / 3600 > cfg.max_hours:
                logger.warning(f"Stopping after epoch {epoch} to stay under {cfg.max_hours} h. "
                               f"Resume with --resume {run_dir / 'last.pt'}")
                break
    logger.success(f"Done. Best val loss {best:.4f}. Files in {run_dir}")
    return run_dir


def parse_args(argv=None) -> tuple[TrainConfig, str | None]:
    p = argparse.ArgumentParser(description="Train U-FNO / FNO on the CO2 storage dataset")
    p.add_argument("--data", default="hf-lite", help="hf-lite | hf-val | path to a folder with the official .pt files")
    p.add_argument("--target", choices=["sg", "dp"], default="sg", help="gas saturation or pressure buildup")
    p.add_argument("--arch", choices=["ufno", "fno"], default="ufno")
    p.add_argument("--width", type=int, default=36)
    p.add_argument("--modes", type=int, nargs=3, default=[10, 10, 10])
    p.add_argument("--padding", type=int, default=8)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--scheduler-step", type=int)
    p.add_argument("--scheduler-gamma", type=float)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--index-gradient", action="store_true", help="dy/dr on the index grid instead of physical spacing")
    p.add_argument("--loss-reduction", choices=["sum", "mean"], default="sum")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--grad-checkpointing", action="store_true", help="trade compute for GPU memory")
    p.add_argument("--max-hours", type=float, help="stop cleanly before this wall-clock budget")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--run-name")
    p.add_argument("--cache-dir", default="data/hf_cache")
    p.add_argument("--resume")
    a = p.parse_args(argv)
    cfg = TrainConfig(
        data=a.data, target=a.target, arch=a.arch, width=a.width, modes=tuple(a.modes), padding=a.padding,
        epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, weight_decay=a.weight_decay,
        scheduler_step=a.scheduler_step, scheduler_gamma=a.scheduler_gamma, beta=a.beta,
        physical_gradient=not a.index_gradient, loss_reduction=a.loss_reduction, seed=a.seed,
        grad_checkpointing=a.grad_checkpointing, max_hours=a.max_hours, num_workers=a.num_workers,
        out_dir=a.out_dir, run_name=a.run_name, cache_dir=a.cache_dir,
    )
    return cfg, a.resume


def main(argv=None) -> None:
    cfg, resume = parse_args(argv)
    train(cfg, resume)


if __name__ == "__main__":
    main()
