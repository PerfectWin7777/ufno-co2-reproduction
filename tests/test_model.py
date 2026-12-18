import pytest
import torch

from ufno_co2.model import UFNO3d, build_model
from ufno_co2.unet3d import UNet3d


@pytest.mark.parametrize("shape", [(1, 16, 24, 8), (2, 13, 21, 7), (1, 96 // 4, 200 // 4, 24 // 2)])
def test_output_shape_matches_input_grid(shape):
    model = build_model("ufno", width=8, modes=(3, 3, 3)).eval()
    a = torch.rand(*shape, 12)
    with torch.no_grad():
        out = model(a)
    assert out.shape == shape


def test_fno_has_no_unet_and_fewer_params():
    ufno = build_model("ufno", width=8, modes=(3, 3, 3))
    fno = build_model("fno", width=8, modes=(3, 3, 3))
    assert not any(hasattr(layer, "unet") for layer in fno.layers)
    assert sum(hasattr(layer, "unet") for layer in ufno.layers) == 3
    assert fno.count_params() < ufno.count_params()


def test_full_size_parameter_count():
    # Width 36, 10 modes: same parameter count as the official Net3d.
    model = UFNO3d()
    assert model.count_params() == 33_097_829


def test_padding_replicates_r_and_t_zero_pads_z():
    model = UFNO3d(width=4, modes=(2, 2, 2), padding=3)
    x = torch.rand(1, 5, 6, 4, 4)
    p = model._pad(x)
    assert p.shape == (1, 8, 9, 7, 4)
    assert torch.equal(p[:, 5:], torch.zeros_like(p[:, 5:]))                 # Z: zeros
    assert torch.equal(p[:, :5, 6:], p[:, :5, 5:6].expand(-1, -1, 3, -1, -1))  # R: replicate
    assert torch.equal(p[:, :5, :6, 4:], p[:, :5, :6, 3:4].expand(-1, -1, -1, 3, -1))  # T: replicate


@pytest.mark.parametrize("size", [(16, 16, 8), (13, 21, 7)])
def test_unet_keeps_size(size):
    net = UNet3d(6, dropout=0.0).eval()
    x = torch.rand(1, 6, *size)
    with torch.no_grad():
        assert net(x).shape == x.shape


def test_gradient_checkpointing_gives_same_gradients():
    torch.manual_seed(0)
    a = torch.rand(1, 16, 24, 8, 12)
    m1 = build_model("ufno", width=6, modes=(3, 3, 3))
    m2 = build_model("ufno", width=6, modes=(3, 3, 3), grad_checkpointing=True)
    m2.load_state_dict(m1.state_dict())
    m1.train(); m2.train()
    m1(a).sum().backward()
    m2(a).sum().backward()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4)
