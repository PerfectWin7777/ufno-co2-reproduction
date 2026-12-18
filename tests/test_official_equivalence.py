"""Our UFNO3d against the authors' Net3d, with the same weights.

Needs a clone of https://github.com/gegewen/ufno; point UFNO_OFFICIAL_DIR at it.
The official code is CC BY-NC-ND 4.0, so it is never copied into this repo.
"""
import os
import sys

import pytest
import torch

from ufno_co2.model import UFNO3d
from ufno_co2.official import convert_state_dict

OFFICIAL = os.environ.get("UFNO_OFFICIAL_DIR")
pytestmark = pytest.mark.skipif(not OFFICIAL, reason="set UFNO_OFFICIAL_DIR to a clone of gegewen/ufno")


@pytest.fixture(scope="module")
def ufno_module():
    sys.path.insert(0, OFFICIAL)
    import ufno  # noqa: PLC0415
    return ufno


@pytest.mark.parametrize("width,modes", [(8, (4, 4, 4)), (36, (10, 10, 10))])
def test_same_weights_same_output(ufno_module, width, modes):
    torch.manual_seed(0)
    official = ufno_module.Net3d(*modes, width).eval()
    ours = UFNO3d(width=width, modes=modes).eval()
    ours.load_state_dict(convert_state_dict(official.state_dict()), strict=True)
    shape = (2, 16, 24, 8) if width == 8 else (1, 24, 40, 16)
    x = torch.rand(*shape, 12)
    with torch.no_grad():
        y_off = official(x)
        y_ours = ours(x)
    assert y_ours.shape == shape
    assert torch.allclose(y_off.reshape(shape), y_ours, atol=1e-5, rtol=1e-4)


def test_parameter_counts_match(ufno_module):
    official = ufno_module.Net3d(10, 10, 10, 36)
    assert sum(p.numel() for p in official.parameters()) == UFNO3d().count_params()
