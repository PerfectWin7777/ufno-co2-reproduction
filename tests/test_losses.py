import torch

from ufno_co2.losses import UFNOLoss, radial_derivative, relative_l2
from ufno_co2.physics import radial_spacing


def test_perfect_prediction_has_zero_loss(batch):
    a, u, mask = batch
    loss = UFNOLoss()(u.clone(), u, mask, radial_spacing(a))
    assert loss.item() < 1e-6


def test_padding_rows_are_ignored(batch):
    a, u, mask = batch
    pred = u.clone()
    pred[mask == 0] = 123.0            # garbage below the reservoir
    assert UFNOLoss()(pred, u, mask, radial_spacing(a)).item() < 1e-6


def test_relative_l2_known_value():
    target = torch.ones(1, 2, 2, 2)
    pred = torch.zeros(1, 2, 2, 2)
    assert torch.isclose(relative_l2(pred, target), torch.tensor([1.0])).all()


def test_sum_reduction_is_batch_size_times_mean(batch):
    a, u, mask = batch
    pred = u + 0.1 * torch.randn_like(u)
    s = UFNOLoss(reduction="sum")(pred, u, mask, None)
    m = UFNOLoss(reduction="mean")(pred, u, mask, None)
    assert torch.isclose(s, m * u.shape[0])


def test_physical_derivative_of_a_linear_profile():
    # y = r on a non-uniform grid: the central difference divided by the
    # distance between neighbouring centres must give exactly 1.
    widths = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    centres = torch.cumsum(widths, 0) - widths / 2
    a = torch.zeros(1, 1, 6, 1, 12)
    a[..., 9] = widths.view(1, 1, 6, 1)
    y = centres.view(1, 1, 6, 1)
    d = radial_derivative(y, radial_spacing(a))
    assert torch.allclose(d, torch.ones_like(d))


def test_index_gradient_differs_on_non_uniform_grid(batch):
    a, u, mask = batch
    a[..., 9] = torch.linspace(1, 50, a.shape[2]).view(1, 1, -1, 1)
    pred = u + 0.05 * torch.randn_like(u)
    phys = UFNOLoss()(pred, u, mask, radial_spacing(a))
    idx = UFNOLoss()(pred, u, mask, None)
    assert not torch.isclose(phys, idx)
