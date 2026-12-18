"""Turn the authors' pickled model into a checkpoint of this repo.

    git clone https://github.com/gegewen/ufno ../ufno
    python scripts/convert_official_checkpoint.py sg_UFNO_4500_trained runs/official_sg.pt --official-repo ../ufno

The output loads with ``ufno_co2.evaluate.load_checkpoint`` and can be used to
evaluate, plot, or fine-tune from the published weights.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ufno_co2.official import load_official_model  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--official-repo", default="../ufno")
    a = p.parse_args()
    model = load_official_model(a.src, a.official_repo)
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": model.config, "source": f"official {a.src}"}, a.dst)
    print(f"wrote {a.dst} ({model.count_params():,} parameters)")


if __name__ == "__main__":
    main()
