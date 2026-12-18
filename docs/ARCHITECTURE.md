# How this repository works

This document follows one sample from the files on disk to the numbers in
`metrics.json`. Sizes are those of the official dataset.

## 1. The physical problem

CO2 is injected for 30 years through a vertical well into a saline aquifer.
The numerical simulator is run on a **radially symmetric**
reservoir, so a 2D section (depth x distance from the well) describes the
whole 3D volume. For each of 5,500 random reservoirs the dataset stores:

* the inputs: permeability field, porosity, where the well is perforated,
  injection rate, initial pressure and temperature, and two multiphase
  parameters (irreducible water saturation, capillary scaling);
* the outputs: gas saturation SG and pressure buildup dP at 24 times.

The network learns the map inputs -> outputs. Once trained it answers in a
fraction of a second where the simulator takes minutes to hours.

## 2. Tensors and grids

```
a : (N, Z=96, R=200, T=24, C=12)      u : (N, Z=96, R=200, T=24)
```

| Axis | Size | Meaning |
|---|---|---|
| Z | 96 | depth, 2.08 m per cell (200 m). Thinner reservoirs are zero-padded at the bottom |
| R | 200 | distance from the well. cell sizes grow geometrically (5.6 m to 3.4 km); centres from ~3.7 m to ~100 km |
| T | 24 | time, geometric: 1 day to 30 years |
| C | 12 | input channels, below |

| # | Channel | Varies with |
|---|---|---|
| 0 | `kr` radial permeability (log) | Z, R. Exactly 0 in padded rows: this is the **reservoir mask** |
| 1 | `kz` vertical permeability (log) | Z, R |
| 2 | porosity | Z, R |
| 3 | perforation map | Z |
| 4 | injection rate | scalar |
| 5, 6 | initial pressure / temperature | scalars |
| 7 | irreducible water saturation | scalar |
| 8 | capillary scaling (lambda) | scalar |
| 9 | `grid_x`: radial **cell size** | R |
| 10 | `grid_y`: vertical grid | Z |
| 11 | `grid_t`: time | T only |

Only channel 11 changes along T. That is what makes the **compact format**
possible: store `(N, 96, 200, 11)` once plus `(N, 24)` for time, and rebuild
the 5D tensor when a sample is read (`data.expand_inputs`). 25 times smaller,
bit-exact, and `compact_inputs` refuses to convert data that would not
round-trip.

The radial grid matters twice: the loss derivative uses it (section 5) and
the figures are drawn against it. Cell centres and times come from the
authors' notebooks and live in `physics.py`.

## 3. The model

```
a (96, 200, 24, 12)
  -> pad                     (104, 208, 32, 12)
  -> P: Linear 12 -> 36      (104, 208, 32, 36)
  -> Fourier layer x 3       sigma( K(v) + W(v) )
  -> U-Fourier layer x 3     sigma( K(v) + U(v) + W(v) )
  -> Q: Linear 36 -> 128 -> ReLU -> 1
  -> crop                    (96, 200, 24)
```

### Padding (`UFNO3d._pad`)

The FFT treats the field as periodic: the far edge of the reservoir would be
glued to the well, and year 30 to day 1. Adding 8 cells gives the network
room to break that. Exactly as in the authors' `Net3d`:

* R and T: the last cell is **repeated** 8 times;
* Z: 8 rows of **zeros** are added (like the existing padding below thin reservoirs);
* the output is cropped back to 96 x 200 x 24.

104 x 208 x 32 is divisible by 8, which the U-Net needs (three halvings).

### Fourier path K (`spectral_conv.py`)

1. `rfftn` over (Z, R, T).
2. Keep only the 10 lowest frequencies on each axis. Because the spectrum is
   symmetric on the last axis, there are 4 "corners" to keep, each with its own
   complex weight tensor (36 x 36 x 10 x 10 x 10).
3. Multiply channels by those weights, frequency by frequency.
4. Set every other frequency to zero and `irfftn` back.

This is a global convolution: every cell sees the whole reservoir in one
layer. It is also smooth by construction, which is its weakness: a sharp
plume front needs high frequencies that step 4 has just thrown away.

### Linear path W

A 1x1x1 convolution: the same 36 x 36 matrix applied in every cell. It keeps
the local, non-periodic part of the signal (and the boundaries).

### U-Net path U (`unet3d.py`), the "U" of U-FNO

```
x (36, 104, 208, 32)
  conv1   stride 2              e1  (36, 52, 104, 16)
  conv2   stride 2, conv2_1     e2  (36, 26, 52, 8)
  conv3   stride 2, conv3_1     e3  (36, 13, 26, 4)
  deconv2(e3)            -> d2  (36, 26, 52, 8)
  deconv1([e2, d2])      -> d1  (36, 52, 104, 16)
  deconv0([e1, d1])      -> d0  (36, 104, 208, 32)
  output_layer([x, d0])  -> (36, 104, 208, 32)
```

Encoder blocks: Conv3d 3x3x3 (no bias), BatchNorm, LeakyReLU(0.1), Dropout.
Decoder blocks: ConvTranspose3d 4x4x4 stride 2, LeakyReLU(0.1).
Convolutions are local: they restore the sharp, high-frequency detail the
Fourier path discards. The paper shows this is where U-FNO beats FNO on the
plume front. Layer names match the authors' code, so their weights load as is.

### Parameters (width 36, 10 modes)

| Part | Parameters |
|---|---|
| Lifting P | 468 |
| One spectral convolution K (complex) | 5,184,000 |
| One W | 1,332 |
| One U-Net | 660,168 |
| Projection Q | 4,865 |
| **U-FNO total** (6 K, 6 W, 3 U) | **33,097,829** |
| FNO baseline (6 K, 6 W) | 31,117,325 |

The U-Net adds 6% parameters. Almost everything sits in the spectral weights.

## 4. Equivalence with the authors' code

`official.convert_state_dict` renames the keys of the authors' `Net3d`
(`conv1.conv3.weights1` -> `layers.3.spectral_conv.weights1`,
`conv1.w4.weight` -> `layers.4.w.weight` reshaped from Conv1d to Conv3d,
`conv1.unet5.*` -> `layers.5.unet.*`). `tests/test_official_equivalence.py`
builds their model from a local clone, copies its random weights into ours,
and checks that both give the same output to 1e-5, at small and at full width.
This is what allows evaluating their published weights with our code.

## 5. The loss (`losses.py`)

```
L = ||y - y_hat|| / ||y||  +  beta * ||dy/dr - dy_hat/dr|| / ||dy/dr||,   beta = 0.5
```

* Norms over **reservoir cells only** (`kr != 0`), per sample.
* `dy/dr = (y[i+1] - y[i-1]) / d_i`, where `d_i = s_{i-1}/2 + s_i + s_{i+1}/2`
  is the distance between the centres of cells i-1 and i+1 (`s` = cell sizes,
  channel 9). Near the well cells are a few metres wide; far away, kilometres.
  Dividing by the real distance puts the weight where the plume front is.
* Per-sample values are **summed** over the batch, as in the authors' code.

## 6. Training (`train.py`)

| | SG | dP |
|---|---|---|
| Optimiser | Adam, lr 1e-3, weight decay 1e-4 | same |
| Batch | 4 | 4 |
| Scheduler | StepLR, every 2 epochs x 0.9 | every 4 epochs x 0.85 |
| Epochs | 100 | 140 |
| Data | 4,500 train / 500 val / 500 test | same |

Each epoch: train, then validation loss and metrics, then the scheduler. The
run folder holds:

* `run.json`: full config, data source, `comparable_to_paper`, parameter count;
* `history.json`: one row per epoch;
* `best.pt`: weights with the best validation loss;
* `last.pt`: everything needed to continue (model, optimiser, scheduler,
  epoch, history, random states). Written to a temporary file then renamed,
  so a session killed mid-write never corrupts it.

`--max-hours H` measures epoch time and stops cleanly when the next epoch
would not fit; `--resume runs/<name>/last.pt` continues where it stopped.
`--grad-checkpointing` recomputes each layer during the backward pass to save
memory.

Data sources: a folder with the official files (`comparable_to_paper = true`
when train, val and test are all there), or the Hugging Face subsets
(`hf-lite`, `hf-val`), always flagged as not comparable.

## 7. Evaluation (`metrics.py`, `evaluate.py`)

**Gas saturation.** Outside the plume SG is exactly 0, which would make any
model look good. The paper therefore measures inside the plume: cells non-zero
in the simulation or in the prediction (a prediction is never exactly 0, so
we use > 1e-3).

* `mpe`: mean absolute error in the plume, in saturation points;
* `r2_plume`: R^2 in the plume;
* `pore_volume_err_*`: our addition. The CO2 pore volume
  sum(SG x porosity x r x dr) per time step is what a storage engineer cares
  about; a model can have a small pixel error and still get the stored volume
  wrong.

**Pressure buildup.** `r2_field` over the reservoir, and `mre_over_max`: mean
absolute error divided by max|dP| per sample. The paper's exact normalisation
for its "mean relative error" was not confirmed, so this number is not
claimed to be the paper's.

All metrics pool every cell of the split before dividing (an R^2 averaged
batch by batch would be biased). `evaluate.py` also writes the relative error
per time step and figures (simulation / prediction / error at three times,
against r in metres and depth).

## 8. Files

| File | Role |
|---|---|
| `ufno_co2/physics.py` | channels, grids, unit conversions, mask, radial spacing, pore volume |
| `ufno_co2/spectral_conv.py` | Fourier path K |
| `ufno_co2/unet3d.py` | U-Net path U |
| `ufno_co2/model.py` | `UFNO3d`, `build_model('ufno' / 'fno')` |
| `ufno_co2/losses.py` | relative L2 + derivative term |
| `ufno_co2/metrics.py` | metrics and pooled accumulator |
| `ufno_co2/data.py` | raw / compact loading, official and Hub splits |
| `ufno_co2/train.py` | training loop and CLI |
| `ufno_co2/evaluate.py` | evaluation and figures CLI |
| `ufno_co2/official.py` | authors' weights -> `UFNO3d` |
| `ufno_co2/sanity_check.py` | overfit a synthetic plume |
| `scripts/compact_dataset.py` | raw -> compact, verified |
| `scripts/convert_official_checkpoint.py` | authors' pickled model -> checkpoint |
| `tests/` | 30 tests, CPU |
