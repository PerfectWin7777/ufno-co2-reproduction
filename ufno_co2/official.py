"""Load the authors' pre-trained models into ``UFNO3d``.

The authors publish two trained models (gas saturation and pressure buildup,
4,500 training cases) as whole pickled ``Net3d`` objects; see the README of
gegewen/ufno for the link. Our ``UFNO3d`` has exactly the same parameters, so
their weights map one-to-one onto ours. That gives a reference point that
costs no training: evaluate their model with our evaluation code, and our
pipeline is validated before we spend GPU hours on our own runs.

The official code is under CC BY-NC-ND 4.0, so it is NOT copied here. To read
the pickled models, clone https://github.com/gegewen/ufno next to this repo and
pass its path; Python needs its ``ufno.py`` to rebuild the pickled classes.
Unpickling runs code from the file, so only load files from the authors' link.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import torch

from .model import UFNO3d


def convert_state_dict(official: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename official ``Net3d`` keys to ``UFNO3d`` keys and reshape the 1x1 convs.

    Official layout (inside ``Net3d.conv1``): conv0..5 (spectral), w0..5 (Conv1d),
    unet3..5, fc0, fc1, fc2. Ours: layers[i].spectral_conv / .w (Conv3d) / .unet.
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in official.items():
        k = re.sub(r"^conv1\.", "", key)          # strip the Net3d wrapper
        m = re.match(r"^conv(\d)\.(weights\d)$", k)
        if m:
            out[f"layers.{m[1]}.spectral_conv.{m[2]}"] = value
            continue
        m = re.match(r"^w(\d)\.(weight|bias)$", k)
        if m:
            if m[2] == "weight":
                value = value.reshape(*value.shape[:2], 1, 1, 1)   # Conv1d(k=1) -> Conv3d(k=1)
            out[f"layers.{m[1]}.w.{m[2]}"] = value
            continue
        m = re.match(r"^unet(\d)\.(.*)$", k)
        if m:
            out[f"layers.{m[1]}.unet.{m[2]}"] = value
            continue
        if k.startswith(("fc0.", "fc1.", "fc2.")):
            out[k] = value
            continue
        raise KeyError(f"unexpected key in official checkpoint: {key}")
    return out


def load_official_model(path: str | Path, official_repo: str | Path, map_location: str = "cpu") -> UFNO3d:
    """Read a pickled official model and return an equivalent ``UFNO3d`` (eval mode)."""
    repo = str(Path(official_repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    obj = torch.load(path, map_location=map_location, weights_only=False)
    sd = obj.state_dict() if hasattr(obj, "state_dict") else obj
    model = UFNO3d()
    model.load_state_dict(convert_state_dict(sd), strict=True)
    return model.eval()
