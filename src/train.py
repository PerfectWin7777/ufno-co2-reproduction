import argparse
import json
import time
from pathlib import Path

import torch
from loguru import logger
from torch.utils.data import DataLoader, Subset

from .dataset import UFNODataset
from .losses import UFNOLoss
from .metrics import compute_plume_metrics
from .model import UFNO3d


def load_hf_data(mode: str, repo_id: str, cache_dir: Path) -> tuple[UFNODataset, Subset, Subset, Subset | None]:
    """Télécharge les données depuis Hugging Face et prépare les splits Train / Val / Test."""
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    if mode == "lite":
        logger.info("Chargement de lite_dataset (10 cas) depuis Hugging Face...")
        pa = hf_hub_download(repo_id, "lite_dataset/sg_val_a_lite10.pt", repo_type="dataset", local_dir=str(cache_dir))
        pu = hf_hub_download(repo_id, "lite_dataset/sg_val_u_lite10.pt", repo_type="dataset", local_dir=str(cache_dir))
        a_data = torch.load(pa, map_location="cpu", weights_only=True)
        u_data = torch.load(pu, map_location="cpu", weights_only=True)
        full_ds = UFNODataset(a_data, u_data)
        return full_ds, Subset(full_ds, range(0, 8)), Subset(full_ds, range(8, 10)), None

    logger.info("Chargement du dataset compact (500 cas) depuis Hugging Face...")
    pa = hf_hub_download(repo_id, "val/sg_val_a_compact.pt", repo_type="dataset", local_dir=str(cache_dir))
    pu = hf_hub_download(repo_id, "val/sg_val_u.pt", repo_type="dataset", local_dir=str(cache_dir))
    a_data = torch.load(pa, map_location="cpu", weights_only=True)
    u_data = torch.load(pu, map_location="cpu", weights_only=True)
    full_ds = UFNODataset(a_data, u_data)

    perm = torch.randperm(len(full_ds), generator=torch.Generator().manual_seed(42)).tolist()
    train_ds = Subset(full_ds, perm[:400])
    val_ds = Subset(full_ds, perm[400:450])
    test_ds = Subset(full_ds, perm[450:])
    return full_ds, train_ds, val_ds, test_ds


def train_one_epoch(
    model: UFNO3d,
    loader: DataLoader,
    criterion: UFNOLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for a_b, u_b, mask_b in loader:
        a_b, u_b, mask_b = a_b.to(device), u_b.to(device), mask_b.to(device)
        optimizer.zero_grad()
        pred = model(a_b)
        loss = criterion(pred, u_b, mask=mask_b)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * a_b.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: UFNO3d,
    loader: DataLoader,
    criterion: UFNOLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    preds, trues, masks = [], [], []
    for a_b, u_b, mask_b in loader:
        a_b, u_b, mask_b = a_b.to(device), u_b.to(device), mask_b.to(device)
        pred = model(a_b)
        loss = criterion(pred, u_b, mask=mask_b)
        total_loss += loss.item() * a_b.size(0)
        preds.append(pred.cpu())
        trues.append(u_b.cpu())
        masks.append(mask_b.cpu())

    metrics = compute_plume_metrics(torch.cat(preds), torch.cat(trues), torch.cat(masks))
    metrics["loss"] = total_loss / len(loader.dataset)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement FNO vs U-FNO sur CO2 (SG)")
    parser.add_argument("--arch", choices=["fno", "ufno"], default="ufno")
    parser.add_argument("--mode", choices=["lite", "full"], default="lite")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--repo-id", type=str, default="PerfectWin/ufno-co2-multiphase")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Architecture: {args.arch.upper()} | Mode: {args.mode} | Device: {device}")

    _, train_ds, val_ds, _ = load_hf_data(args.mode, args.repo_id, Path("/tmp/ufno_data/hf_cache"))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    n_fourier, n_ufourier = (6, 0) if args.arch == "fno" else (3, 3)
    model = UFNO3d(in_channels=12, out_channels=1, width=36, n_fourier=n_fourier, n_ufourier=n_ufourier).to(device)
    criterion = UFNOLoss(beta=args.beta)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.epochs // 3), gamma=0.5)

    Path("checkpoints").mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_stats = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_stats["loss"],
            "val_mpe_pct": val_stats["mpe_pct"],
            "val_r2": val_stats["r2_plume"],
        }
        history.append(row)

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            torch.save(model.state_dict(), f"checkpoints/{args.arch}_{args.mode}_best.pt")

        logger.info(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_stats['loss']:.4f} | "
            f"val_MPE={val_stats['mpe_pct']:.2f}% | val_R2={val_stats['r2_plume']:.4f}"
        )

    elapsed = time.time() - t0
    with open(f"logs/history_{args.arch}_{args.mode}.json", "w") as f:
        json.dump(history, f, indent=2)
    logger.success(f"Terminé en {elapsed:.1f}s ! Meilleure val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()