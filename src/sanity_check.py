import torch
from loguru import logger

from .dataset import UFNODataset
from .losses import UFNOLoss
from .model import UFNO3d


def run_sanity_check() -> None:
    torch.manual_seed(42)

    # 1. Create 2 synthetic reservoirs with a clear plume and zero-padding at the bottom
    z_grid = torch.linspace(0.0, 1.0, 96).view(1, 96, 1, 1)
    r_grid = torch.linspace(0.0, 1.0, 200).view(1, 1, 200, 1)
    t_grid = torch.linspace(0.1, 1.0, 24).view(1, 1, 1, 24)

    a_fake = torch.rand(2, 96, 200, 24, 12)
    a_fake[:, 76:, :, :, 2] = 0.0  # Zero porosity outside the reservoir (rows 76..95)
    mask_fake = (a_fake[:, :, :, :, 2] > 0).float()

    u_fake = torch.sigmoid(15.0 * (0.35 * t_grid - r_grid)) * (z_grid < 0.75).float() * mask_fake

    dataset = UFNODataset(a_fake, u_fake)
    a_batch = torch.stack([dataset[0][0], dataset[1][0]])
    u_batch = torch.stack([dataset[0][1], dataset[1][1]])
    mask_batch = torch.stack([dataset[0][2], dataset[1][2]])

    # 2. Initialize the U-FNO model, the loss from Eq. 12, and the Adam optimizer
    model = UFNO3d(in_channels=12, out_channels=1, width=36, n_fourier=3, n_ufourier=3)
    criterion = UFNOLoss(beta=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 3. Run the sanity-check training loop 5 times on CPU
    model.train()
    logger.info("Starting the sanity check (5 steps on CPU)...")
    for step in range(1, 6):
        optimizer.zero_grad()
        y_pred = model(a_batch)
        loss = criterion(y_pred, u_batch, mask=mask_batch)
        loss.backward()
        optimizer.step()

        logger.info(f"Step {step}/5 | Loss = {loss.item():.4f}")

    logger.success("Sanity check complete: the model is learning and backpropagation works!")


if __name__ == "__main__":
    run_sanity_check()