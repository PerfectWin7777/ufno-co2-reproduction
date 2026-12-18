"""Data loading for the CO2 storage dataset.

Two storage formats are supported:

* **raw** -- the official tensors, ``a``: (N, 96, 200, 24, 12), ``u``: (N, 96, 200, 24).
  The official training set ``sg_train_a.pt`` is about 100 GB in this format.
* **compact** -- 11 of the 12 input channels do not change with time, so we store
  ``static_2d``: (N, 96, 200, 11) and ``time_1d``: (N, 24) and rebuild the 5D
  tensor on the fly. About 25x smaller (4 GB for the full training set) and
  bit-exact (``scripts/compact_dataset.py`` verifies this while converting).

Splits: the paper uses 4,500 train / 500 validation / 500 test cases. Files are
looked up as ``{prefix}_{split}_a[_compact].pt`` and ``{prefix}_{split}_u.pt``,
with prefix ``sg`` or ``dP`` as in the authors' files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from .physics import MASK_CHANNEL, TIME_CHANNEL

Compact = dict[str, torch.Tensor]


def _load(path: Path):
    # mmap keeps multi-GB tensors on disk and only reads the samples we touch.
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # old (non-zip) serialisation cannot be memory-mapped
        return torch.load(path, map_location="cpu", weights_only=True)


def compact_inputs(a: torch.Tensor, check: bool = True) -> Compact:
    """(N, Z, R, T, C) -> {'static_2d': (N, Z, R, C-1), 'time_1d': (N, T)}.

    With ``check=True`` this raises if any channel other than ``grid_t`` varies
    along T, or if ``grid_t`` varies in space, i.e. if the compaction would lose
    information.
    """
    static = torch.cat([a[..., :TIME_CHANNEL], a[..., TIME_CHANNEL + 1:]], dim=-1)
    if check:
        ref = static[:, :, :, :1, :]
        if not torch.equal(static, ref.expand_as(static)):
            raise ValueError("a static channel varies with time: compaction would lose data")
        t = a[..., TIME_CHANNEL]
        if not torch.equal(t, t[:, :1, :1, :].expand_as(t)):
            raise ValueError("grid_t varies in space: compaction would lose data")
    return {"static_2d": static[:, :, :, 0, :].contiguous(), "time_1d": a[:, 0, 0, :, TIME_CHANNEL].contiguous()}


def expand_inputs(static_2d: torch.Tensor, time_1d: torch.Tensor) -> torch.Tensor:
    """Inverse of ``compact_inputs`` for one sample: (Z, R, C-1), (T,) -> (Z, R, T, C)."""
    nz, nr, _ = static_2d.shape
    nt = time_1d.shape[0]
    s = static_2d.unsqueeze(2).expand(nz, nr, nt, -1)
    t = time_1d.view(1, 1, nt, 1).expand(nz, nr, nt, 1)
    return torch.cat([s[..., :TIME_CHANNEL], t, s[..., TIME_CHANNEL:]], dim=-1)


class UFNODataset(Dataset):
    """Returns ``(a, u, mask)``: input (Z, R, T, 12), target (Z, R, T), reservoir mask (Z, R, T)."""

    def __init__(self, a: torch.Tensor | Compact, u: torch.Tensor) -> None:
        self.compact = isinstance(a, dict)
        self.a = a
        self.u = u
        n_a = a["static_2d"].shape[0] if self.compact else a.shape[0]
        if n_a != u.shape[0]:
            raise ValueError(f"inputs have {n_a} samples but targets have {u.shape[0]}")

    def __len__(self) -> int:
        return self.u.shape[0]

    def __getitem__(self, idx: int):
        if self.compact:
            a = expand_inputs(self.a["static_2d"][idx], self.a["time_1d"][idx])
        else:
            a = self.a[idx]
        a = a.float()
        u = self.u[idx].float()
        mask = (a[..., MASK_CHANNEL] != 0).float()
        return a, u, mask


# File prefixes used by the authors: "sg_..." and "dP_..." (capital P).
FILE_PREFIX = {"sg": "sg", "dp": "dP"}


def load_split(data_dir: str | Path, target: str, split: str) -> UFNODataset:
    """Load ``{prefix}_{split}`` from a local folder, preferring the compact file."""
    d = Path(data_dir)
    t = FILE_PREFIX.get(target, target)
    u_path = d / f"{t}_{split}_u.pt"
    for name in (f"{t}_{split}_a_compact.pt", f"{t}_{split}_a.pt"):
        if (d / name).exists():
            return UFNODataset(_load(d / name), _load(u_path))
    raise FileNotFoundError(f"no input file for {target}/{split} in {d}")


@dataclass
class Splits:
    train: Dataset
    val: Dataset
    test: Dataset | None
    source: str          # human-readable description, saved with every run
    comparable_to_paper: bool


def official_splits(data_dir: str | Path, target: str) -> Splits:
    d = Path(data_dir)
    test = None
    try:
        test = load_split(d, target, "test")
    except FileNotFoundError:
        pass
    return Splits(load_split(d, target, "train"), load_split(d, target, "val"), test,
                  source=f"official 4500/500/500 files in {d}", comparable_to_paper=test is not None)


def val_only_splits(dataset: UFNODataset, seed: int = 42) -> Splits:
    """Fallback when only the 500 validation cases are available: 400/50/50.

    Useful to debug the pipeline. Numbers obtained this way are NOT comparable
    to the paper (9x less training data, test cases drawn from its validation set).
    """
    n = len(dataset)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    return Splits(Subset(dataset, perm[:n_tr]), Subset(dataset, perm[n_tr:n_tr + n_va]),
                  Subset(dataset, perm[n_tr + n_va:]),
                  source=f"official validation set only, split {n_tr}/{n_va}/{n - n_tr - n_va}",
                  comparable_to_paper=False)


HF_REPO = "PerfectWin/ufno-co2-multiphase"


def hf_splits(mode: str, cache_dir: str | Path, repo_id: str = HF_REPO, target: str = "sg") -> Splits:
    """Data published on Hugging Face. ``mode``: 'lite' (10 cases) or 'val' (500 cases)."""
    from huggingface_hub import hf_hub_download

    get = lambda f: Path(hf_hub_download(repo_id, f, repo_type="dataset", local_dir=str(cache_dir)))  # noqa: E731
    if mode == "lite":
        split = "val" if target == "sg" else "test"
        t = FILE_PREFIX[target]
        ds = UFNODataset(_load(get(f"lite_dataset/{t}_{split}_a_lite10.pt")),
                         _load(get(f"lite_dataset/{t}_{split}_u_lite10.pt")))
        return Splits(Subset(ds, range(8)), Subset(ds, range(8, 10)), None,
                      source="lite (10 cases), smoke test only", comparable_to_paper=False)
    if mode == "val":
        if target != "sg":
            raise ValueError("only gas saturation (sg) is published in compact form on the Hub")
        ds = UFNODataset(_load(get("val/sg_val_a_compact.pt")), _load(get("val/sg_val_u.pt")))
        return val_only_splits(ds)
    raise ValueError(f"unknown Hugging Face mode {mode!r}")
