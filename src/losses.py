import torch
import torch.nn as nn
from loguru import logger


class UFNOLoss(nn.Module):
    """Fonction de perte hybride de l'article U-FNO (Section 3.5, Équation 12).

    L(y, y_hat) = ||y - y_hat||_2 / ||y||_2 + beta * ||dy/dr - dy_hat/dr||_2 / ||dy/dr||_2
    Avec support optionnel du masque actif (exclut les mailles de zero-padding).
    """

    def __init__(self, beta: float = 0.5, eps: float = 1e-8) -> None:
        super().__init__()
        self.beta = beta
        self.eps = eps

    def _rel_l2(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Erreur relative l2 moyenne sur le batch : ||target - pred||_2 / ||target||_2."""
        batch_size = pred.shape[0]
        diff_norm = torch.linalg.vector_norm((target - pred).reshape(batch_size, -1), ord=2, dim=1)
        target_norm = torch.linalg.vector_norm(target.reshape(batch_size, -1), ord=2, dim=1)
        return (diff_norm / (target_norm + self.eps)).mean()

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 1. Appliquer le masque actif si fourni (1 dans le réservoir, 0 dans le padding)
        if mask is not None:
            y_pred_m = y_pred * mask
            y_true_m = y_true * mask
        else:
            y_pred_m = y_pred
            y_true_m = y_true

        # 2. Terme 1 : Erreur relative globale
        loss_val = self._rel_l2(y_pred_m, y_true_m)

        # 3. Terme 2 : Erreur relative sur la pente radiale (pixel droite - pixel gauche selon R)
        dy_pred = y_pred_m[:, :, 1:, :] - y_pred_m[:, :, :-1, :]
        dy_true = y_true_m[:, :, 1:, :] - y_true_m[:, :, :-1, :]
        loss_grad = self._rel_l2(dy_pred, dy_true)

        return loss_val + self.beta * loss_grad


if __name__ == "__main__":
    criterion = UFNOLoss(beta=0.5)

    # Test 1 : Prédiction parfaite -> la loss doit valoir exactement 0
    y_true = torch.rand(2, 96, 200, 24)
    loss_zero = criterion(y_true, y_true)

    # Test 2 : Prédiction bruitée avec masque (seules les 70 premières lignes actives)
    mask = torch.zeros(2, 96, 200, 24)
    mask[:, :70, :, :] = 1.0
    y_pred_noisy = y_true + 0.1 * torch.randn_like(y_true)
    loss_noisy = criterion(y_pred_noisy, y_true, mask=mask)

    logger.success(f"Loss si prédiction parfaite : {loss_zero.item():.6f}")
    logger.info(f"Loss avec bruit (et masque actif) : {loss_noisy.item():.4f}")