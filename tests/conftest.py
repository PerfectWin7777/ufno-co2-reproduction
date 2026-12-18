import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ufno_co2.sanity_check import synthetic_batch  # noqa: E402


@pytest.fixture
def batch():
    torch.manual_seed(0)
    return synthetic_batch(b=2, nz=16, nr=24, nt=8)


def write_official_folder(folder: Path, target: str = "sg", n_train: int = 4, n_val: int = 2,
                          n_test: int = 2, compact: bool = False) -> Path:
    """Tiny dataset in the official file layout ({target}_{split}_a.pt / _u.pt)."""
    from ufno_co2.data import compact_inputs

    folder.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        a, u, _ = synthetic_batch(b=n, nz=16, nr=24, nt=8)
        a[..., :11] = a[:, :, :, :1, :11]          # static channels constant in time, as in the real data
        if compact:
            torch.save(compact_inputs(a), folder / f"{target}_{split}_a_compact.pt")
        else:
            torch.save(a, folder / f"{target}_{split}_a.pt")
        torch.save(u, folder / f"{target}_{split}_u.pt")
    return folder
