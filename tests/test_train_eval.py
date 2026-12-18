import json

import torch

from ufno_co2.evaluate import evaluate, load_checkpoint, plot_examples
from ufno_co2.data import load_split
from ufno_co2.train import TrainConfig, train

from conftest import write_official_folder


def _cfg(data, out, epochs):
    return TrainConfig(data=str(data), target="sg", width=6, modes=(3, 3, 3), epochs=epochs, batch_size=2,
                       num_workers=0, out_dir=str(out), run_name="smoke", seed=0)


def test_train_resume_and_evaluate(tmp_path):
    torch.manual_seed(0)
    data = write_official_folder(tmp_path / "data", compact=True)
    run = train(_cfg(data, tmp_path / "runs", 1))
    hist = json.loads((run / "history.json").read_text())
    assert len(hist) == 1 and "val_mpe" in hist[0]
    meta = json.loads((run / "run.json").read_text())
    assert meta["comparable_to_paper"] is True

    run = train(_cfg(data, tmp_path / "runs", 2), resume=str(run / "last.pt"))
    hist = json.loads((run / "history.json").read_text())
    assert [h["epoch"] for h in hist] == [1, 2]
    # the scheduler state survives the restart: lr after epoch 2 = lr0 * 0.9 (step size 2)
    assert abs(hist[1]["lr"] - 1e-3 * 0.9) < 1e-9

    model, _ = load_checkpoint(run / "best.pt")
    metrics, examples = evaluate(model, load_split(data, "sg", "test"), "sg", "cpu", batch_size=2)
    assert len(metrics["rel_l2_per_time"]) == 8
    paths = plot_examples(examples, "sg", tmp_path / "eval", times=(2, 5, 7))
    assert all(p.exists() for p in paths)
