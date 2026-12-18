# U-FNO reproduction: CO2 plume and pressure buildup

A clean, tested PyTorch reimplementation of

> Wen, G., Li, Z., Azizzadenesheli, K., Anandkumar, A., & Benson, S. M. (2022).
> *U-FNO — An enhanced Fourier neural operator-based deep-learning model for multiphase flow.*
> Advances in Water Resources, 163, 104180. [arXiv:2109.03697](https://arxiv.org/abs/2109.03697)

The model predicts, from a radial 2D reservoir description, how the CO2 gas
saturation (SG) and the pressure buildup (dP) evolve over 30 years of injection,
orders of magnitude faster than the numerical simulator it was trained on.

The goal of this repository is a reproduction whose numbers can be **compared
with the paper**: same architecture, same loss, same optimisation, same data
splits, and a way to load the authors' published weights to check the whole
evaluation pipeline before spending any GPU time.

A detailed walk-through of the model and the pipeline is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
A longer explainer, from the greenhouse effect to U-FNO with the equations step by
step, is in [docs/blog/ufno-co2-explained.md](docs/blog/ufno-co2-explained.md). Its
figures are redrawn by `python scripts/make_blog_figures.py`.

## What is in this version

* **Architecture identical to the authors' `Net3d`.** Proven by a test: with the
  same weights, our `UFNO3d` and their model give the same output (to 1e-5), and
  they have the same number of parameters (33,097,829 at width 36, 10 modes).
* **Loss of the paper as the authors implement it**: relative L2 on reservoir
  cells + 0.5 x relative L2 of dy/dr, with r in metres (the radial grid is very
  non-uniform, so this matters).
* **Training recipe of the paper**: Adam (lr 1e-3, weight decay 1e-4), batch 4,
  StepLR (SG: every 2 epochs x 0.9, 100 epochs; dP: every 4 epochs x 0.85, 140 epochs).
* **Data**: official 4,500 / 500 / 500 splits when the files are present;
  a 25x smaller *compact* format, bit-exact; memory-mapped loading.
  Every run records where its data came from and whether its numbers are
  comparable to the paper.
* **Training you can stop and resume** (Kaggle, Colab): atomic checkpoints with
  optimiser, scheduler and random states; `--max-hours` stops cleanly before a
  session limit; optional gradient checkpointing for small GPUs.
* **Evaluation**: plume metrics of the paper, pooled over the whole split,
  error per time step, figures in metres and days/years, plus a physical
  check of our own (CO2 pore volume).
* **Official weights**: convert the authors' pre-trained models and evaluate
  them with this code.
* **30 tests** (CPU, a few seconds) and a GitHub Actions workflow.

## What changed compared with version 0.1

| Topic | v0.1 (`src/`) | v0.2 (`ufno_co2/`) | Official code |
|---|---|---|---|
| Padding | not the official one | +8 cells: replicate on R and T, zeros on Z, cropped after | same |
| U-Net path | 2 levels | 3 levels, BatchNorm, LeakyReLU 0.1, same layer names | same |
| dy/dr in the loss | index difference | central difference / distance between cell centres (m) | same |
| Loss reduction | mean over batch | sum over batch (`--loss-reduction mean` available) | sum |
| Optimiser | Adam, no weight decay | Adam, weight decay 1e-4 | same |
| Scheduler | StepLR max(5, ep/3), x0.5 | SG 2 / 0.9, dP 4 / 0.85 | same |
| Default width | 24 | 36 | 36 |
| Splits | 400/50/50 drawn from the 500 validation cases | official 4500/500/500 (val-only mode kept, flagged) | 4500/500/500 |
| Pressure files | `dp_...` | `dP_...`, as published | `dP_...` |
| Resume after a time-out | no | yes | no |
| Tests | none | 30 | none |

## Install

```bash
git clone https://github.com/PerfectWin7777/ufno-co2-reproduction
cd ufno-co2-reproduction
pip install -e ".[dev]"
pytest -q                       # CPU, a few seconds
python -m ufno_co2.sanity_check # overfits a synthetic plume in 30 steps
```

To also run the equivalence tests against the authors' model, clone their code
next to this one and point the tests at it (it is only read, never copied):

```bash
git clone https://github.com/gegewen/ufno ../ufno
UFNO_OFFICIAL_DIR=../ufno pytest -q
```

## Data

The dataset is published by the authors; the download link is in the README of
[gegewen/ufno](https://github.com/gegewen/ufno). Expected files in one folder:

```
sg_train_a.pt  sg_train_u.pt  sg_val_a.pt  sg_val_u.pt  sg_test_a.pt  sg_test_u.pt
dP_train_a.pt  dP_train_u.pt  dP_val_a.pt  dP_val_u.pt  dP_test_a.pt  dP_test_u.pt
```

`a` is `(N, 96, 200, 24, 12)`: depth x radius x time x 12 input channels.
`u` is `(N, 96, 200, 24)`. `sg_train_a.pt` alone is about 100 GB.

**Compact format.** 11 of the 12 channels do not change with time. Store them
once and rebuild the tensor on the fly; the script checks the conversion is
exact before writing:

```bash
python scripts/compact_dataset.py /data/sg_train_a.pt /data/sg_train_a_compact.pt
```

The loader prefers `<prefix>_<split>_a_compact.pt` when it exists.

**Hugging Face.** A subset is on the Hub at
[PerfectWin/ufno-co2-multiphase](https://huggingface.co/datasets/PerfectWin/ufno-co2-multiphase):
`--data hf-lite` (10 cases, smoke test) and `--data hf-val` (the 500 SG
validation cases, split 400/50/50). Both are useful to debug; neither gives
numbers comparable to the paper, and the run says so in `run.json`.

## Train

```bash
# smoke test, any machine
python -m ufno_co2.train --data hf-lite --epochs 2 --width 12

# the paper's SG run
python -m ufno_co2.train --data /data --target sg

# the paper's dP run
python -m ufno_co2.train --data /data --target dp

# FNO baseline with the same budget
python -m ufno_co2.train --data /data --target sg --arch fno
```

Each run writes `runs/<name>/run.json` (config, data source, parameter count),
`history.json` (losses and validation metrics per epoch), `best.pt` and `last.pt`.

**On Kaggle or Colab**, stop before the session limit and resume in the next one:

```bash
python -m ufno_co2.train --data /data --target sg --max-hours 11.5
python -m ufno_co2.train --data /data --target sg --max-hours 11.5 --resume runs/<name>/last.pt
```

`notebooks/kaggle_train.ipynb` does exactly this.

**Memory.** Measured on CPU, one full-size sample (96 x 200 x 24) needs about
2.9 GB of activations for a training step (about 2.0 GB with
`--grad-checkpointing`). Batch 4 is therefore around 12 GB plus the model and
Adam state: it should fit on a 16 GB GPU, with little margin. If it does not,
add `--grad-checkpointing` and/or `--batch-size 2`. Not yet measured on a GPU.

## Evaluate

```bash
python -m ufno_co2.evaluate --checkpoint runs/<name>/best.pt --data /data --split test
```

Writes `eval/metrics.json` and comparison figures.

**With the authors' pre-trained models** (link in the README of
gegewen/ufno), no training needed:

```bash
python -m ufno_co2.evaluate --official-model sg_UFNO_4500_trained --official-repo ../ufno \
    --data /data --target sg --split test
# or convert once and use as a normal checkpoint (also to fine-tune)
python scripts/convert_official_checkpoint.py sg_UFNO_4500_trained runs/official_sg.pt --official-repo ../ufno
```

The pickled files rebuild Python objects when they are read, so only load
the files from the authors' own link.

## Metrics

| Target | Metric | Meaning |
|---|---|---|
| SG | `mpe` | plume mean absolute error, in saturation points (x100). Plume = cells non-zero in the simulation or the prediction (paper, Section 4.1) |
| SG | `r2_plume` | R^2 inside the plume |
| SG | `pore_volume_err_last` | relative error on the CO2 pore volume sum(SG phi r dr) at 30 years (our addition) |
| dP | `mre_over_max` | mean absolute error / max abs(dP), per sample (see below) |
| dP | `r2_field` | R^2 over reservoir cells |
| both | `rel_l2` | relative L2 error, the first term of the loss |

All metrics are pooled over the whole split, not averaged batch by batch.

## Verified and not verified

Verified (tests in `tests/`, CPU):

* same output and parameter count as the authors' `Net3d` with the same weights;
* a pickled official model loads into `UFNO3d` and gives the same metrics
  through both evaluation routes;
* the radial derivative of a linear profile on a non-uniform grid is exactly 1;
* compact format round-trips bit-exactly and refuses lossy input;
* training runs, stops, resumes with the scheduler state intact, and evaluates.

Not verified yet:

* nothing has been trained on a GPU or on the full 4,500 cases;
* the channel order and the compaction have only been checked on synthetic
  tensors, not on the real files;
* the exact normalisation of the paper's dP "mean relative error": do not
  compare `mre_over_max` digit-for-digit with the paper before checking it;
* the authors' pre-trained weights have not been evaluated with this code yet;
* GPU memory on a 16 GB card (see Memory above).

## Layout

```
ufno_co2/
  spectral_conv.py  Fourier layer (FFT, keep low modes, complex weights, inverse FFT)
  unet3d.py         3-level 3D U-Net used in the last three layers
  model.py          UFNO3d: lift, 3 Fourier + 3 U-Fourier layers, projection
  physics.py        channel names, radial and time grids, unit conversions
  losses.py         relative L2 + radial derivative term
  metrics.py        plume metrics, pore volume, pooled accumulator
  data.py           raw / compact loading, official and Hub splits
  train.py          training loop, checkpoints, resume, CLI
  evaluate.py       metrics.json and figures, CLI
  official.py       authors' weights -> UFNO3d
  sanity_check.py   synthetic overfit test
scripts/            compact_dataset.py, convert_official_checkpoint.py
notebooks/          kaggle_train.ipynb
tests/              pytest suite
docs/               ARCHITECTURE.md
```

## License

The code in this repository is released under the [MIT License](LICENSE),
copyright (c) 2026 Winter Tony.

It is a reimplementation: no file from the official repository
([gegewen/ufno](https://github.com/gegewen/ufno), CC BY-NC-ND 4.0) is included.
The tests and the weight converter only read a separate clone of it on your
machine. The MIT License covers this code only. The authors' dataset, their
pretrained weights and their own code keep the terms their authors set, so
check those terms before you redistribute them or use them commercially.

If you use this work, cite the original paper:

```bibtex
@article{wen2022ufno,
  title   = {U-FNO--An enhanced Fourier neural operator-based deep-learning model for multiphase flow},
  author  = {Wen, Gege and Li, Zongyi and Azizzadenesheli, Kamyar and Anandkumar, Anima and Benson, Sally M.},
  journal = {Advances in Water Resources},
  volume  = {163},
  pages   = {104180},
  year    = {2022}
}
```
