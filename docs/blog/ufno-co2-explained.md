---
title: "From the greenhouse effect to U-FNO"
subtitle: "How a neural operator learns to predict where stored CO₂ goes. An explanation and independent reproduction of Wen et al. (2022)."
author: "Tony Winter"
---

# From the greenhouse effect to U-FNO

*How a neural operator learns to predict where stored CO₂ goes. An explanation and independent reproduction of Wen et al. (2022).*

> **What this post is, and is not.** The method, the dataset and the published results are the work of
> Gege Wen, Zongyi Li, Kamyar Azizzadenesheli, Anima Anandkumar and Sally M. Benson:
> *U-FNO — An enhanced Fourier neural operator-based deep-learning model for multiphase flow*,
> Advances in Water Resources 163 (2022) 104180, [arXiv:2109.03697](https://arxiv.org/abs/2109.03697).
> This post explains their work from first principles and documents my own reimplementation in
> [`ufno-co2-reproduction`](https://github.com/PerfectWin7777/ufno-co2-reproduction).
> Every figure here is redrawn from public data, from classical analytical solutions or from my code;
> none is copied from the paper. Where a number comes from the paper, it is cited as such.
> Places marked **[YOUR RESULT]** are waiting for my own training runs.

---

## 1. The problem starts in the atmosphere

### 1.1 Why Earth is warmer than a bare rock

A planet in equilibrium radiates to space as much energy as it absorbs from the Sun.
Earth intercepts sunlight over a disc of area $\pi R^2$ but radiates from a sphere of area $4\pi R^2$,
and it reflects a fraction $\alpha \approx 0.3$ (its albedo). With the solar constant
$S \approx 1361\ \mathrm{W\,m^{-2}}$ and the Stefan–Boltzmann law $\sigma T^4$:

$$
\underbrace{S(1-\alpha)\,\pi R^2}_{\text{absorbed}} \;=\; \underbrace{4\pi R^2\,\sigma T_e^4}_{\text{emitted}}
\qquad\Longrightarrow\qquad
T_e = \left(\frac{S(1-\alpha)}{4\sigma}\right)^{1/4} \approx 255\ \mathrm{K}.
$$

That is about −18 °C. The measured mean surface temperature is about 288 K (+15 °C).
The 33 K difference is the **greenhouse effect**: water vapour, CO₂ and other gases are transparent to
most incoming sunlight but absorb part of the infrared that the surface sends back. CO₂ absorbs
strongly around 15 µm, close to the peak of Earth's thermal emission.

### 1.2 How much extra CO₂ matters

Adding CO₂ makes the atmosphere more opaque in those infrared bands and reduces the energy that
escapes to space. This imbalance is the **radiative forcing** $\Delta F$. For CO₂ a widely used
fit (Myhre et al., 1998) is logarithmic in concentration $C$:

$$
\Delta F = 5.35\,\ln\!\frac{C}{C_0}\ \ \mathrm{W\,m^{-2}}, \qquad C_0 \approx 278\ \text{ppm (pre-industrial)}.
$$

Doubling CO₂ gives $5.35 \ln 2 \approx 3.7\ \mathrm{W\,m^{-2}}$. The surface warms until the imbalance
is gone, $\Delta T \approx \lambda\,\Delta F$, where the climate sensitivity parameter $\lambda$ includes
the feedbacks (water vapour, ice, clouds).

![Atmospheric CO₂ at Mauna Loa and the forcing it implies](figures/fig1_co2_and_forcing.png)

*Figure 1. Annual mean CO₂ at Mauna Loa (NOAA Global Monitoring Laboratory) rose from 316 ppm in
1959 to 421 ppm in 2023. Through the formula above, that is a forcing from CO₂ alone of about
2.2 W m⁻² relative to pre-industrial levels. Data: `docs/blog/data/noaa_co2_annmean_mlo.csv`.*

Cutting emissions is the first answer. For some sources (cement, steel, gas processing, and power
plants that will keep running for decades) the CO₂ can instead be captured and stored.

---

## 2. Storing CO₂ underground

### 2.1 Where it goes

**Carbon capture and storage (CCS)** compresses the captured CO₂ and injects it through a well into a
deep porous formation, usually a **saline aquifer**: a sandstone whose pores hold salty water, sealed
above by a low-permeability **caprock** such as shale. Below about 800 m, pressure and temperature
are above CO₂'s critical point (31.1 °C, 73.8 bar), so it is stored as a dense *supercritical* fluid.

![Sketch of a storage site](figures/fig2_storage_sketch.png)

*Figure 2. Sketch, not to scale. CO₂ is lighter than brine, so it rises and spreads under the caprock.
The pressure disturbance it creates reaches much farther than the CO₂ itself.*

Over time the CO₂ is held by four mechanisms: under the caprock (**structural**), as small blobs left
behind in the pores (**residual**), dissolved in the brine (**solubility**) and finally as new
carbonate minerals (**mineral**).

### 2.2 The two questions every project must answer

1. **Where is the plume?** The CO₂ saturation $S_g(r,z,t)$ decides the monitoring area, the risk of
   reaching a fault or an old well, and how much of the pore space is used.
2. **How much does the pressure rise?** The pressure buildup $\Delta P(r,z,t)$ must stay below the
   pressure that would fracture the caprock or reactivate faults, and it can push brine into
   neighbouring formations.

Both must be answered not once but **thousands of times**: for every plausible geology (we never know
the permeability everywhere), for every injection plan, and again each time new monitoring data
arrives. That is where the cost comes from.

---

## 3. The physics, and why it is hard to learn

### 3.1 Two-phase flow in porous rock

For each phase $\alpha \in \{w, g\}$ (brine and CO₂), mass is conserved:

$$
\frac{\partial}{\partial t}\big(\phi\,\rho_\alpha S_\alpha\big) + \nabla\cdot\big(\rho_\alpha\,\mathbf u_\alpha\big) = q_\alpha ,
$$

and each phase moves according to the multiphase **Darcy law**:

$$
\mathbf u_\alpha = -\,\frac{k\,k_{r\alpha}(S_\alpha)}{\mu_\alpha}\,\big(\nabla p_\alpha - \rho_\alpha\,g\,\nabla z\big).
$$

Here $\phi$ is porosity, $k$ the (anisotropic) permeability, $k_{r\alpha}$ the relative permeability,
$\mu_\alpha$ the viscosity and $\rho_\alpha$ the density. The system is closed by
$S_w + S_g = 1$ and the capillary pressure $p_g - p_w = p_c(S_w)$.
When the well sits in the middle of a laterally uniform reservoir, the problem is **radially
symmetric**: everything depends on the distance $r$ to the well, the depth $z$ and time $t$.
Wen et al. solved it with the ECLIPSE simulator (e300) on a 2D $(r, z)$ grid.

### 3.2 One dataset, two very different behaviours

Two classical simplifications show why this is a demanding target for a neural network.

**Saturation is hyperbolic: a sharp front.** Ignore gravity, capillarity and compressibility, and keep
only the radial direction. With an injection rate $Q$ (m³/s at reservoir conditions) spread over a
thickness $h$, the saturation obeys the Buckley–Leverett equation

$$
\frac{\partial S}{\partial t} + \frac{Q}{2\pi r h \phi}\,\frac{\partial f(S)}{\partial r} = 0,
\qquad
f(S) = \frac{k_{rg}/\mu_g}{k_{rg}/\mu_g + k_{rw}/\mu_w},
$$

where $f$ is the fractional flow of CO₂. Writing $\xi = r^2$ turns it into a 1D conservation law whose
characteristics are straight lines: each saturation value $S$ travels to

$$
r^2(S,t) = r_w^2 + \frac{Q\,t}{\pi h \phi}\,f'(S).
$$

Because $f'$ is not monotonic, the solution contains a **shock**: a front where $S$ jumps from a value
$S_f$ to zero. $S_f$ is found with the Welge tangent construction, $f(S_f)/S_f = f'(S_f)$.

**Pressure is parabolic: a smooth signal that travels far.** For a single phase of total compressibility
$c_t$, the pressure obeys a diffusion equation with diffusivity $D = k/(\phi\,\mu\,c_t)$:

$$
\frac{\partial p}{\partial t} = \frac{D}{r}\,\frac{\partial}{\partial r}\!\left(r\,\frac{\partial p}{\partial r}\right),
\qquad
\Delta p(r,t) = \frac{Q\mu}{4\pi k h}\,E_1\!\left(\frac{r^2}{4Dt}\right)
\quad\text{(Theis, 1935)},
$$

with $E_1(x)=\int_x^\infty e^{-s}/s\,ds$. Its reach grows like $\sqrt{4Dt}$, not like $\sqrt{Qt}$.

![Saturation front and pressure buildup from analytical solutions](figures/fig3_two_scales.png)

*Figure 3. Analytical illustration, not the dataset: 1 Mt/yr of CO₂ into a 100 m thick, 100 mD,
20 % porosity aquifer. After 30 years the saturation front sits at about 1.4 km, while a 0.1 bar
pressure rise reaches about 80 km. The real problem adds gravity (the plume rises and thins under the
caprock), capillarity and heterogeneity, but the contrast in scales remains.*

This is the key to the whole architecture. A model of this problem must represent, **in the same
network**, a sharp, local, slowly moving front and a smooth field that spans five orders of magnitude
in distance.

### 3.3 Why simulation is the bottleneck

A simulator solves these coupled, non-linear equations implicitly, time step after time step, on a grid
that must be fine near the well to capture the front. One run is affordable. The thousands of runs
needed for uncertainty quantification, injection optimisation or history matching are not. A model that
maps inputs to the full space–time solution in one forward pass changes what can be explored.

---

## 4. The dataset of Wen et al.

The authors generated **5,500** radially symmetric simulations (4,500 for training, 500 for validation,
500 for testing). According to the paper, each sample varies:

| Input | Range in the paper |
|---|---|
| Reservoir thickness | 12.5 to 200 m (2.08 m cells, so up to 96 cells in $z$) |
| Permeability field | heterogeneous, from 0.001 mD to 10 D; 1 to 6 materials; anisotropy $k_r/k_z$ from 1 to 150 |
| Porosity | derived from permeability (Pape et al.) plus a small random perturbation |
| Injection | 0.2 to 2 Mt/yr for 30 years, through a perforated interval placed at random |
| Initial pressure, temperature | 100 to 300 bar at the top; 35 to 170 °C |
| Rock–fluid properties | irreducible water saturation and a capillary-pressure scaling factor |

Each sample becomes a tensor of shape $(96 \times 200 \times 24 \times 12)$: 96 cells in depth, 200 in
radius, 24 snapshots in time, and 12 input channels (permeability in $r$ and in $z$, porosity, the
perforation map, injection rate, temperature, pressure, irreducible water saturation, the capillary
factor, and three grid channels). The output is one field of the same size, $S_g$ or $\Delta P$;
the authors train one model for each.

![Radial and time grids](figures/fig4_grids.png)

*Figure 4. The radial grid starts with 5.6 m wide cells at the well and ends with 3.4 km wide cells at
100 km. The 24 snapshots go from 1 day to 30 years. The network sees only indices, so one step to the
right means a few metres near the well and kilometres far away. This matters for the loss (Section 6).*

---

## 5. From neural networks to neural operators

### 5.1 Learning a map between functions

A convolutional network learns a map between arrays of a fixed size. A **neural operator** aims at the
map between the underlying functions,

$$
\mathcal G : a(x) \longmapsto u(x), \qquad x = (z, r, t),
$$

where $a$ collects the input fields and $u$ is $S_g$ or $\Delta P$. It is built as a stack of layers that
each act on a whole field:

$$
v_0 = P\,a, \qquad
v_{l+1} = \sigma\big(W_l\,v_l + \mathcal K_l v_l\big), \qquad
u = Q\,v_L .
$$

$P$ lifts the 12 input channels to a wider latent space (36 channels here), $Q$ projects back to one
channel, $W_l$ is a pointwise linear map (a $1\times1\times1$ convolution), $\sigma$ is a non-linearity
(ReLU in the reference code), and $\mathcal K_l$ is a **kernel integral operator**:

$$
(\mathcal K v)(x) = \int \kappa(x - y)\,v(y)\,dy .
$$

### 5.2 The Fourier trick

An integral with a translation-invariant kernel is a convolution, and the **convolution theorem** turns
it into a product in Fourier space:

$$
\mathcal K v = \mathcal F^{-1}\!\big(R_\theta \cdot \mathcal F v\big).
$$

The **Fourier neural operator** (FNO; Li et al., 2021) learns $R_\theta$ directly, and only for the lowest
frequencies. For a field with $c$ channels and $k_1\times k_2\times k_3$ retained modes,

$$
\big(R_\theta \cdot \hat v\big)_{\mathbf k, j} = \sum_{i=1}^{c} R_{\mathbf k, j, i}\,\hat v_{\mathbf k, i},
\qquad k_1, k_2 \in \{-10,\dots,9\},\ \ k_3 \in \{0,\dots,9\} .
$$

Three consequences:

- **Global receptive field in one layer.** Every Fourier mode spans the whole domain, so one layer
  connects the well to the outer boundary. That suits the far-reaching pressure.
- **Resolution-independent weights.** $R_\theta$ lives on frequencies, not on grid cells.
- **A built-in low-pass filter.** Everything above the retained modes is set to zero inside
  $\mathcal K$. Sharp features must be carried by $W$ and by the non-linearity.

With $c = 36$ channels and $10\times10\times10$ modes, the real FFT along the last axis keeps 4 blocks of
modes (positive and negative frequencies in $z$ and $r$), so each Fourier layer holds
$4 \times 10^3 \times 36^2 = 5{,}184{,}000$ complex weights.

![What 10 Fourier modes can represent](figures/fig5_fourier_truncation.png)

*Figure 5. A 1D experiment of mine on the analytical profiles of Figure 3, sampled on the dataset's
radial grid. Keeping 10 modes with the model's padding of 8 cells leaves a 14.6 % error on the
saturation profile and about 16 % on the pressure profile. Much of it is not the front: it is the jump where
the Fourier period wraps from the well to the outer boundary. A mirrored copy removes that jump and
halves the saturation error (7.2 %) and cuts the pressure error by two-thirds (5.3 %). This is a linear
1D illustration only; the real layer is 3D, has the $W$ and U-Net branches and a non-linearity.*

### 5.3 U-FNO: adding a local path

Wen et al. observed that the plain FNO under-fits the sharp features of this problem. Their fix,
**U-FNO**, adds a small 3D **U-Net** $\mathcal U$ (Ronneberger et al., 2015) inside the last Fourier
layers:

$$
v_{l+1} = \sigma\big(W_l\,v_l + \mathcal K_l v_l + \mathcal U_l v_l\big).
$$

The U-Net works on the grid itself, with small convolution kernels, downsampling and skip connections,
so it can represent the sharp, local structure that the truncated spectrum drops. The network uses
three plain Fourier layers followed by three U-Fourier layers.

![U-FNO architecture](figures/fig6_architecture.png)

*Figure 6. U-FNO as implemented in this repository, layer for layer equivalent to the authors' code.
Inputs are padded by 8 cells along $r$ and $t$ (replicated values) and along $z$ (zeros) before the
Fourier layers, then cropped back.*

![Parameter count](figures/fig7_parameters.png)

*Figure 7. Counted from the model in this repository. The three U-Nets add only 6 % to the FNO
baseline: 33,097,829 parameters against 31,117,325. Almost all the capacity sits in the Fourier
weights.*

---

## 6. Training

### 6.1 A loss that knows about the grid

The loss is a relative $L_2$ error on the field, plus the same error on its radial derivative:

$$
\mathcal L(y,\hat y) =
\frac{\lVert y - \hat y \rVert_2}{\lVert y \rVert_2}
\;+\; \beta\,
\frac{\lVert \partial_r y - \partial_r \hat y \rVert_2}{\lVert \partial_r y \rVert_2},
\qquad \beta = 0.5 .
$$

Norms are taken only over cells that belong to the reservoir (thin reservoirs are zero-padded to 96
cells), per sample, and summed over the batch. The derivative is a central difference divided by the
**physical** distance between neighbouring cell centres:

$$
(\partial_r y)_i \approx \frac{y_{i+1} - y_{i-1}}{\tfrac12\Delta r_{i-1} + \Delta r_i + \tfrac12\Delta r_{i+1}} .
$$

Because the cells near the well are hundreds of times smaller than those far away (Figure 4), this term
weights the near-well region, where the front is sharp, much more than an index difference would.
My first version of the code used the index difference; matching the authors' formula was one of the
corrections in this reproduction.

### 6.2 Recipe

Following the authors' code: Adam with learning rate $10^{-3}$ and weight decay $10^{-4}$, batch size 4,
step decay of the learning rate, 100 epochs for $S_g$ and 140 epochs for $\Delta P$.

| Setting | This reproduction | Status |
|---|---|---|
| Architecture and parameter count | identical to the authors' model | verified by an automated test |
| Training on the full dataset | Kaggle notebook ready | **[YOUR RESULT: GPU, hours per epoch, epochs run]** |
| Authors' pre-trained weights | loader written and tested on a pickled model | **[YOUR RESULT: metrics with the official weights]** |

---

## 7. How results are measured

For saturation, errors are computed inside the **plume**: cells where the simulation or the prediction is
non-zero. With $\Omega_p$ the plume cells,

$$
\text{MPE} = \frac{1}{|\Omega_p|}\sum_{x\in\Omega_p} \big|\hat S_g(x) - S_g(x)\big|,
\qquad
R^2_{\text{plume}} = 1 - \frac{\sum_{\Omega_p}(S_g - \hat S_g)^2}{\sum_{\Omega_p}(S_g - \bar S_g)^2}.
$$

For pressure buildup the paper reports a mean relative error (MRE) over the reservoir, following an
earlier study by the same group. My code currently reports the mean absolute error divided by the
sample's maximum buildup; **whether this is exactly the paper's normalisation is still to be confirmed**.

---

## 8. Results

The paper reports its comparisons mostly as figures. The numbers stated in its text are:

| Quantity (test set) | Paper: CNN baseline | Paper: U-FNO | This reproduction |
|---|---|---|---|
| Gas saturation, $R^2_{\text{plume}}$ | 0.955 | 0.981 | **[YOUR RESULT]** |
| Gas saturation, plume MPE | reference | 46 % lower than CNN | **[YOUR RESULT]** |
| Pressure buildup, MRE | reference | 24 % lower than CNN | **[YOUR RESULT]** |
| Training data for equal accuracy | up to 3.4× more (saturation), 2.4× more (pressure, at 1 % MRE) | 1× | **[YOUR RESULT]** |

**[YOUR RESULT: FIGURE — simulated and predicted $S_g$ for three test samples at 1 year, 10 years and
30 years, produced by `ufno-evaluate --plot`]**

**[YOUR RESULT: FIGURE — the same for $\Delta P$]**

**[YOUR RESULT: FIGURE — training and validation loss against epochs, from `history.json`]**

**[YOUR RESULT: one paragraph on where my numbers match the paper, where they differ, and why]**

---

## 9. Going further: ideas to test

These are hypotheses for my next experiments, not results.

1. **Fix the wrap-around.** Figure 5 suggests that a mirrored extension (or more padding) along $r$ and
   $t$ could remove a large error source at no cost in parameters. A clean ablation: same training,
   padding of 8 against mirrored inputs.
2. **Check conservation.** The CO₂ volume implied by a prediction, $\sum S_g\,\phi\,r\,\Delta r\,\Delta z$,
   must grow with the injected mass. Measuring this on the test set says whether the model is
   physically consistent; adding it as a loss term is the next step.
3. **Error bars.** Train a small ensemble (or use dropout at test time) and check whether the predicted
   spread matches the real error. A surrogate is only useful for risk if it knows when it is wrong.
4. **Out-of-distribution tests.** Hold out the thickest reservoirs or the highest injection rates during
   training and measure how fast accuracy degrades.
5. **Reproduce the data-efficiency curve** with 500, 1,000, 2,000 and 4,500 training samples.
6. **Speed.** Time one GPU forward pass against the simulator to quantify the speed-up on my hardware.
7. **A regional case.** Saline aquifers of the Douala basin or the wider Gulf of Guinea as a test case,
   if suitable geological data can be assembled.

---

## References

- Wen, G., Li, Z., Azizzadenesheli, K., Anandkumar, A., Benson, S. M. (2022). U-FNO — An enhanced Fourier
  neural operator-based deep-learning model for multiphase flow. *Advances in Water Resources*, 163,
  104180. [arXiv:2109.03697](https://arxiv.org/abs/2109.03697). Code: [github.com/gegewen/ufno](https://github.com/gegewen/ufno)
  (CC BY-NC-ND 4.0; not copied here, the model in this repository is a reimplementation).
- Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., Anandkumar, A. (2021).
  Fourier neural operator for parametric partial differential equations. *ICLR 2021*.
  [arXiv:2010.08895](https://arxiv.org/abs/2010.08895).
- Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: Convolutional networks for biomedical image
  segmentation. *MICCAI 2015*.
- Myhre, G., Highwood, E. J., Shine, K. P., Stordal, F. (1998). New estimates of radiative forcing due to
  well mixed greenhouse gases. *Geophysical Research Letters*, 25(14), 2715–2718.
- Buckley, S. E., Leverett, M. C. (1942). Mechanism of fluid displacement in sands. *Transactions of the
  AIME*, 146, 107–116.
- Theis, C. V. (1935). The relation between the lowering of the piezometric surface and the rate and
  duration of discharge of a well using ground-water storage. *Transactions of the American Geophysical
  Union*, 16, 519–524.
- NOAA Global Monitoring Laboratory. Trends in atmospheric carbon dioxide, Mauna Loa annual means.
  [gml.noaa.gov/ccgg/trends](https://gml.noaa.gov/ccgg/trends/).

## Reproducing the figures

```bash
pip install -e .
python scripts/make_blog_figures.py   # writes docs/blog/figures/*.png
```

Figures 1 to 7 need no dataset and no GPU. The results figures of Section 8 come from `ufno-evaluate`
once a model is trained.
