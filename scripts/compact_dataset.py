"""Convert official raw input files to the compact format, chunk by chunk.

    python scripts/compact_dataset.py /data/sg_train_a.pt /data/sg_train_a_compact.pt

The raw training input is ~100 GB, more than most machines can hold in RAM.
The file is memory-mapped and converted in chunks; every chunk is checked to
be losslessly compactable (``compact_inputs(check=True)``), and a few random
samples are rebuilt and compared bit for bit at the end.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ufno_co2.data import compact_inputs, expand_inputs  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--verify", type=int, default=20, help="random samples re-expanded and compared")
    a = p.parse_args()

    raw = torch.load(a.src, map_location="cpu", weights_only=True, mmap=True)
    n = raw.shape[0]
    static, times = [], []
    for start in range(0, n, a.chunk):
        c = compact_inputs(raw[start:start + a.chunk].clone(), check=True)
        static.append(c["static_2d"])
        times.append(c["time_1d"])
        print(f"{min(start + a.chunk, n)}/{n}", flush=True)
    out = {"static_2d": torch.cat(static), "time_1d": torch.cat(times)}

    g = torch.Generator().manual_seed(0)
    for i in torch.randint(0, n, (min(a.verify, n),), generator=g).tolist():
        if not torch.equal(expand_inputs(out["static_2d"][i], out["time_1d"][i]), raw[i]):
            raise SystemExit(f"sample {i} does not round-trip: compact file NOT written")
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.dst)
    print(f"wrote {a.dst}: static_2d {tuple(out['static_2d'].shape)}, time_1d {tuple(out['time_1d'].shape)}")


if __name__ == "__main__":
    main()
