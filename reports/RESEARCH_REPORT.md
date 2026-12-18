# Adaptive physics-informed digital twins for cell invasion and tumour growth — research report

Status date: 2026-12-13. Scope: Track A (MDCK barrier assays, 8 experiments),
Track B as far as the released data allow (MV3 spheroid invasion; interstitial-flow
reporter kinetics; tumour–stroma data catalogued but cross-sectional), and
Track C (PREDICT-GBM recurrence benchmark, 234 scorable patients). See
`docs/TRACKS_B_C_STATUS.md` for what each dataset supports and
`docs/SPEC_COMPLIANCE.md` for a section-by-section account against the project
specification. MDCK barrier assays are in-vitro epithelial experiments; nothing
here is a clinical model or has been clinically validated.

## Summary of findings

- **Track A (MDCK).** The best forecaster is Fisher–KPP with pooled training
  parameters, restarted from the latest frame and corrected by a geometry-
  conditioned discrepancy model (mean RMSE 310 cells mm⁻², vs 326 uncorrected
  and 513–768 for persistence). Sequential parameter assimilation did not beat
  it on RMSE or front position; the PI-DeepONet is worse than persistence.
  The correction's advantage holds under nested, cross-fitted validation
  (protocol v2: 310.1 vs 325.7, all 8 folds improved). Calibrated with
  experiments as the units, intervals cover 91–95 % of held-out pixels; the
  supported experiment-level level is 0.875, not 90 % (protocol v2).

> **Phase 2.** `reports/PHASE2_EVALUATION.md` compares all nine baselines under one
> pre-specified, nested protocol. Twin + nested correction: 347.5. It improves the twin
> in 7/8 folds, but is worse than offline + correction (310.1) in 8/8. DeepONets on
> experiments 2 and 7: data-only 556.5, physics-informed 821.1, vs solver 311.9.
>
> **Phases 3–5 (robustness).** These are stacked on Phase 2 and remain under review.
>
> - **Twin (`reports/PHASE3_TWIN_ROBUSTNESS.md`).** A pre-specified nested search of twin
>   settings chose *no parameter updates* in all 8 folds. The diagnostics explain why: D is
>   not learnable from 20-min updates, r and K drift with the model misfit, and the state +
>   parameter EnKF is inconsistent even on synthetic data (NIS 18). The improved twin
>   scores 335.2 ± 8.8 (seed SD), against 355.3 for the old twin and 325.7 offline. Its raw
>   90 % intervals cover 92 %, against 66 %.
> - **Correction (`reports/PHASE4_DISCREPANCY_ROBUSTNESS.md`).** The correction's gain is
>   unchanged across five residual samples (SD 0.07). It improves 40/40 fold–seed cases
>   and uses an interior penalty. It does not extrapolate beyond its training horizons, and
>   the residuals stay correlated in space and time.
> - **Operator (`reports/PHASE5_OPERATOR_VALIDATION.md`).** The operator's failure is
>   traced to its input encoding: about 500 error at horizon 0, of which the POD floor is
>   268. A residual form removes that error (588 ± 11 vs 784 ± 39). It is still about 2×
>   the solver's error, and its learned r sensitivity has the wrong sign.
>
> **Phase 7 (limited observations; under review).** In `reports/PHASE7_ADAPTIVE_TWIN.md`,
> sparse and noisy observations are simulated from the MDCK frames (7 settings, 3 seeds,
> 8 folds, pre-registered in `configs/phase7_limited_obs.yaml`).
>
> - **What works.** A reduced-rank Kalman twin with Fisher–KPP dynamics and
>   training-estimated process noise reconstructs the current field 18–31 % more accurately
>   than a memoryless reconstruction from random pixels. It forecasts better up to about
>   12 h ahead.
> - **Primary candidate not promoted.** The candidate adds an AR(1) discrepancy state and
>   identifiability-gated parameters. It is not promoted in any setting: offline + nested
>   correction remains best (e.g. 399.4 vs 440.1 at 10 % random pixels).
> - **Other results.** The gate kept every parameter fixed. The dynamic discrepancy state
>   worsens long horizons, and updating all parameters worsens forecasts.
>
> **Protocol v2.** `reports/PHASE1_PROTOCOL_V2.md` corrects the MDCK grid
> spacing, the operator-twin fold exclusions, the discrepancy model selection
> and the calibration unit. Sections 4.1–4.14 below are historical (pre-v2)
> unless marked; v2 results are in `reports/experiments/v2/`.
- **Track B (MV3).** A constant-speed front is rejected; fronts decelerate, and
  diffusive (r → 0 Fisher–KPP) spreading explains most of the slowdown. The
  pooled population curve forecasts better than per-spheroid updating.
  Reporter signalling rate rises with interstitial-flow pressure.
- **Track C (PREDICT-GBM).** A heterogeneous Fisher–KPP plan ties the standard
  margin plan on recurrence coverage (0.792 vs 0.786, p = 0.36); two published
  learning/hybrid plans (U-Net, GliODIL) are significantly better.
- **Scheduling.** Information-based observation schedules gave no forecast
  benefit over uniform schedules at equal budgets.

## 1. Questions

1. Does sequential assimilation of revealed frames improve forecasts of
   future density fields over a physics model run without assimilation?
2. Are Fisher–KPP parameters identifiable from these data, and do online
   estimates converge?
3. Under a fixed number of observed frames, do uncertainty- or
   identifiability-driven schedules beat uniform or random ones?
4. Can a function-to-function PI-DeepONet replace the numerical solver as the
   twin's forecaster?
5. Can the same engine, with domain-specific observation models and PDEs, be
   applied to cancer-spheroid invasion and to glioblastoma MRI without sharing
   physical parameters across domains?

No novelty is claimed for the components (Fisher–KPP, DeepONet, EnKF,
information-based design, conformal calibration); the contribution is a
tested, leakage-free implementation and an honest evaluation on these data.

## 1A. Context from the literature

This is a short orientation, not a systematic review; full entries are in
`REFERENCES.md`.

- **Reaction–diffusion models of invasion.** Fisher–KPP has been used to read
  cell diffusivity and proliferation off wound-healing and barrier assays since
  Maini et al. (2004), who interpreted a constant-speed front through Fisher's
  equation. The MDCK data used here come from Liu et al. (2024), who compared
  four Fisher–KPP extensions by profile likelihood and found that more complex
  models are less identifiable; Simpson et al. (2020) earlier argued for
  profile-likelihood screening of practical identifiability in such models. This
  project therefore keeps the three-parameter model and treats drift in online
  estimates as evidence of misfit rather than adding terms.
- **Operator learning.** DeepONet (Lu et al., 2021) and its physics-informed
  variant (Wang, Wang & Perdikaris, 2021) learn solution operators of parametric
  PDEs; the original PI-DeepONet project audited here applied that idea to the
  MDCK data.
- **Data assimilation and design.** The stochastic EnKF follows Evensen (1994)
  and Burgers et al. (1998); expected information gain and posterior log-det
  reduction are standard Bayesian design criteria (Chaloner & Verdinelli,
  1995). Split-conformal calibration follows the presentation of Angelopoulos
  & Bates (2021); its exchangeability assumption is only approximate here.
- **Digital twins in oncology.** Wu et al. (2022) review image-guided,
  mechanism-based digital twins in oncology, and the US National Academies
  (2024) report stresses verification, validation and uncertainty
  quantification as preconditions for trusting any digital twin. Both shaped
  the emphasis on leakage-free replay and calibrated uncertainty.
- **Glioma growth.** Heterogeneous diffusion with faster motility in white
  matter goes back to Swanson, Alvord & Murray (2000). Bayesian calibration
  from multimodal scans (Lipková et al., 2019), learned inverse models
  (Learn-Morph-Infer; Ezhov et al., 2023) and physics-regularised assimilation
  (GliODIL; Balcerak et al.) are among the plans that PREDICT-GBM benchmarks,
  and that Track C compares against.

## 2. Data

Eight MDCK experiments (4 circular, 4 triangular initial colonies), 77 frames
each on a 150 × 150 grid (Liu et al., Zenodo, CC BY 4.0), obtained from the
original PI-DeepONet repository and checked frame by frame against the official
Zenodo CSV export. The dataset paper confirms 20-min frames over a 4380 µm
field of view; nuclei were counted in 58.4 µm boxes with 50 % overlap, so
densities are cells mm⁻² (one cell per box = 293.2). All experiments here use
3 × 3 block averages (50 × 50, dx = 88.2 µm).

## 3. Methods

**Physics.** `u_t = D Δu + r u (1 − u/K)` with log-parameters exponentiated
inside the residual, explicit Euler on a domain padded by 12 cells of zero
density with zero flux at the outer edge (no condition at the image edge,
where cells leave the field of view in circular experiments). Verified by an
exact travelling-wave solution, conservation, logistic ODE and
grid-convergence tests (`tests/test_physics.py`).

**Twin.** An ensemble of 40 members carries full density fields and
log-parameters. Observations are full frames reduced to their leading 20 POD
coefficients (POD fitted on the seven training experiments of each fold), with
observation noise σ estimated from second temporal differences of training
experiments (141 density units in every fold). Variants:

| Name | State update | Parameter update |
|---|---|---|
| `enkf_state` | EnKF on POD-resolved part + static update of unresolved part | none (prior draws) |
| `enkf_state_params` | as above | EnKF |
| `pod_enkf_reduced` | plain POD-EnKF, state truncated to POD space | EnKF |
| `twin_param` | observed frame inserted as state | EnKF |

Multiplicative inflation 1.05, log-parameter jitter 0.01 per analysis,
prior SD (0.5, 0.5, 0.3) on log (D, r, K) around the mean of the training
experiments' least-squares fits. A `ReplayStream` refuses access to unrevealed
frames; a test checks that corrupting future frames does not change the
assimilated parameters.

**Protocol.** Leave-one-experiment-out over all eight experiments. Forecast
origins at 2, 4, 8, 12 and 16 h; each method uses frames up to the origin and
forecasts to the last frame (25.3 h). Baselines: persistence of the last
frame, and Fisher–KPP from the last frame with prior-mean parameters
(`offline_pde`). POD, prior and noise level come from training experiments
only.

**PI-DeepONet.** Branch: 100 POD coefficients of the current field plus
standardised log-parameters; trunk: (x, y, Δt) nondimensionalised by the
field width, 4 h and the training maximum density. Losses: data pairs from
training experiments at each experiment's fitted θ, initial condition, and
zero-target Fisher–KPP residual for θ drawn from a box around the training
fits. Width 64, depth 3, latent 64, 10 000 Adam steps; one fold (test
experiments 2 and 7).

**Scheduling.** Each schedule spends B ∈ {4, 8, 16} frames in 0–16 h, always
including the 16 h frame, then forecasts 16–25.3 h. Uniform, random (three
seeds), uncertainty (full-state log-det information gain per frame waited) and
identifiability (parameter log-det reduction per frame waited) schedules use
the `twin_param` filter. This is retrospective simulated sensing.

## 4. Results

### 4.1 Audit of the original implementation
The original notebook cannot forecast: its branch receives the target value,
so the published-style relative L2 error (6.9 % in our rerun) is worse than
the identity map (0 %); fed an earlier frame instead it scores 79 %, the same
as persistence. Further errors: the residual is regressed onto density, log
parameters are used without exponentiation (r = −1.19 in the residual), sign
errors in three PDE variants, and train/test normalised separately. Details:
`reports/audit/AUDIT.md`.

### 4.2 Forecasting with assimilation (8 folds, `reports/experiments/twin_fd_loo*.{json,csv}`)

Mean over folds of the RMSE averaged over all horizons from the origin to the
last frame (density units; circular | triangular means in brackets):

| Origin | Persistence | Offline Fisher–KPP | EnKF state | EnKF state+par | POD-EnKF reduced | Twin (insert + par) |
|---|---|---|---|---|---|---|
| 2 h | 768 | **324** [343 \| 304] | 745 | 549 | 570 | 399 [466 \| 332] |
| 4 h | 745 | **326** [346 \| 305] | 692 | 571 | 547 | 368 [374 \| 361] |
| 8 h | 673 | **327** [353 \| 300] | 577 | 488 | 473 | 359 [354 \| 363] |
| 12 h | 599 | **326** [365 \| 287] | 457 | 464 | 439 | 332 [359 \| 306] |
| 16 h | 513 | 326 [377 \| 275] | 379 | 387 | 426 | **321** [339 \| 303] |

One-frame-ahead RMSE (mean over folds and origins): persistence 144.9,
offline 136.0, twin 136.9, EnKF state 164.7, EnKF state+par 181.2, reduced
POD-EnKF 336.5.

![Forecast error by horizon](figures/forecast_rmse_by_horizon.png)

Mean ± SD across the eight held-out experiments.

Findings:

- **No assimilation variant reliably beats the offline physics model.** The
  frame-insertion twin is better by mean RMSE in 9 of 40 fold × origin cases.
  It helps for circular colonies from 8 h onwards (16 h origin: 339 vs 377)
  and hurts for triangular ones (303 vs 275).
- **Plain POD-EnKF is limited by its basis.** POD built from other
  experiments reconstructs a held-out experiment with RMSE 267–522 at rank 20,
  and 233 even at rank 500 (experiment 3), above the one-frame model error; the
  reduced filter's one-frame error (337) reflects that floor. Keeping full
  member fields removes the floor, but the analysis still smooths away
  persistent cell-scale texture that the raw frame retains, so EnKF state
  updates lose to re-initialising from the observed frame.
- **Pixel-space assimilation diverged** in development runs (parameter
  ensemble collapse to log-SD 0.002 and errors > 1000), caused by sampling
  noise in 2500 cross-covariances with 40 members; projecting observations
  onto POD coefficients fixed this. These runs are not part of the reported
  tables.
- **Uncertainty is under-dispersed.** 90 % pixel-level predictive intervals
  covered 51–66 % of observations (twin 65.5 %, mean width 488); see 4.7 and
  protocol v2 for calibration.

### 4.3 Parameters

Least-squares fits on full records give D 1146–1950 µm² h⁻¹, r 0.221–0.315 h⁻¹,
K 2292–2789. Gauss–Newton standard errors are ≈ 0.5 % in log D and
correlations |ρ(r, K)| ≈ 0.53–0.65, so locally all three are identifiable;
these errors ignore spatial and temporal residual correlation and are far
smaller than the between-experiment spread.

Online estimates from the twin do not settle (figure below): D rises to a
maximum near 7 h and falls, r increases after a dip in the first hours, and
triangular experiments end with r ≈ 0.32–0.39 h⁻¹ and K ≈ 2180–2330 against
2470–2830 for circular ones. With constant-coefficient Fisher–KPP this drift
is evidence of model inadequacy (e.g. an early lag phase or
density-dependent motility), not of time-varying biology, which this study
does not test.

Phase 10 (`reports/PHASE10_PARAMETER_ESTIMATION.md`) revisits this with a windowed
estimator and cluster-robust uncertainty. The independent-pixel standard errors above are
9–24× too small. Within a window, all three parameters are determined; across windows they
drift in the same direction in all 8 experiments (constant r and K rejected in 8/8), and
the between-experiment spread is small next to the drift. A leakage-free leave-one-out
test of a hierarchical, gated parameter-adaptive twin found no setting where adaptation
improves forecasts by the pre-registered rule. The step-rule fix of Phase 10 does not
change the numbers in this section by more than rounding.

![Online parameter estimates](figures/parameter_trajectories.png)

Ensemble mean and approximate 90 % band of each physical parameter after each
analysis, per held-out experiment.

### 4.4 Observation scheduling (`reports/experiments/active_sensing*.{json,csv}`)

Forecast RMSE over 16–25.3 h, mean over 8 experiments (SD across experiments ≈ 28–35):

| Budget | Uniform | Random (3 seeds) | Uncertainty | Identifiability |
|---|---|---|---|---|
| 4 | 336.5 | **333.1** | 339.2 | 364.5 |
| 8 | **320.1** | 323.2 | 326.8 | 328.6 |
| 16 | **318.5** | 320.3 | 319.0 | 319.1 |

![Scheduling](figures/active_sensing.png)

Adaptive schedules place their frames early (frames 1, 2, 5 … under the
per-frame-waited criterion) and do not improve forecasts at any budget; the
differences are small relative to between-experiment variation. The posterior
SD of log D is lowest for identifiability-driven schedules at B = 8 (0.032 vs
0.047 uniform) but grows with budget for every strategy, because each analysis
adds random-walk jitter and inflation; with these filter settings parameter SD
is not a clean measure of information. A scheduling benefit is not shown.

### 4.5 PI-DeepONet (`reports/experiments/operator_*.json`)

Training losses after 10 000 steps (nondimensional MSE): data 0.0137, initial
condition 0.0191, PDE residual 0.0041. At the 4 h horizon on held-out
experiments the operator's RMSE is 470–558, worse than persistence (337–474)
and the solver (215–300). One-frame autoregressive rollouts are worse still
(529–894). Doubling D, r or K changes the operator's forecast in directions
uncorrelated or anti-correlated with the solver's response (correlation 0.06 /
−0.03 for D, −0.28 / −0.40 for r in experiments 2 / 7), so the operator has
not learned the parameter dependence that parameter assimilation needs.
Inference took about 25 ms per direct forecast, against 2–400 ms for the
solver (the larger values include JIT compilation). Running the twin with the operator as forecaster
(`run_digital_twin.py --forecaster operator`,
`reports/experiments/twin_operator_loo.json`) confirms this: from the 16 h
origin every operator-driven method is worse than persistence (experiment 2:
best 646 vs 560; experiment 7: best 512 vs 443), whereas solver-driven
methods beat persistence. The numerical solver remains the twin's forecaster.

### 4.6 Track B: MV3 spheroid invasion (`reports/experiments/spheroid_*`)

Data: van der Net, Rahman et al. (4TU, CC BY 4.0). Only MV3 in 2.4 mg/mL
collagen has raw hourly time-lapse (26 frames, same spheroid followed); A549
and other matrices are analysis outputs only, so A549 forecasting and
A549↔MV3 transfer are not possible with this release.

Observation model: effective radius √(area/π) of the texture-segmented cell
region (pixels; no pixel size in the files), relative to frame 0. For control
spheroids the final radius ratio correlates with the authors' normalised
effective diameter (r = 0.75, n = 5) but is larger (1.49–2.07 vs 1.18–1.35),
consistent with our mask including attached invading cells. On synthetic
discs the mask reads 3–5 px large. Quality control (radius drop > 15 % of R₀
between frames) excluded 2 of 7 MMP-inhibitor series (frame-0 illumination
artefact) and 4 of 5 TGF-β series (cells disperse into disconnected pieces);
TGF-β was therefore not evaluated.

Models (`spheroid_twin.py`): (i) constant speed after onset, the asymptotic
Fisher–KPP front (c = 2√(Dr); only c and t_on identifiable from R, not D, r);
(ii) decelerating, front speed c·e^{−t/τ_d}, phenomenological. Priors come from
the other accepted spheroids of the same condition. A second observable, the
radius enclosing 90 % of textured pixels ("extent"), was added because it does
not require cells to stay connected; it keeps 3 TGF-β series but excludes 4
others (control S1, MMP S2, TGF-β S1, S5) on the same QC rule and is noisier.

Mean |forecast error| / R₀ from each origin to the last frame
(`reports/experiments/spheroid_twin_summary.csv`):

| Observable | Model | Condition | n | Fit RMSE (px) | Origin | Persistence | Linear | Prior | Twin | Twin cov. 90 % |
|---|---|---|---|---|---|---|---|---|---|---|
| effective | constant | control | 5 | 12.5 | 3 h | 0.478 | 0.549 | 0.150 | 0.150 | 0.84 |
| effective | constant | control | 5 | 12.5 | 15 h | 0.077 | 0.048 | 0.161 | 0.241 | 0.46 |
| effective | decelerating | control | 5 | 3.2 | 3 h | 0.478 | 0.549 | **0.117** | 0.160 | 0.56 |
| effective | decelerating | control | 5 | 3.2 | 9 h | 0.198 | 0.206 | **0.048** | 0.103 | 0.84 |
| effective | decelerating | control | 5 | 3.2 | 15 h | 0.077 | 0.048 | **0.031** | 0.043 | 0.84 |
| effective | decelerating | MMP inh. | 5 | 2.2 | 3 h | 0.333 | 0.322 | **0.078** | 0.103 | 0.69 |
| effective | decelerating | MMP inh. | 5 | 2.2 | 15 h | 0.074 | 0.071 | **0.030** | 0.050 | 0.58 |
| extent | decelerating | TGF-β | 3 | 14.5 | 3 h | 0.183 | 0.994 | 0.175 | **0.120** | 0.79 |
| extent | decelerating | TGF-β | 3 | 14.5 | 15 h | 0.081 | 0.095 | 0.081 | **0.074** | 0.97 |

![MV3 spheroids](figures/spheroid_twin.png)

Left: effective radius relative to frame 0 (dashed: excluded by QC). Middle
and right: forecast error by origin (log scale), mean over accepted spheroids.

Findings:

- The constant-speed front is rejected: every fitted onset sits at its lower
  bound, residual SD is 12.5 px (control), and sequential updates under this
  misfit make forecasts worse than the prior.
- The decelerating model fits 4× better (3.2 and 2.2 px) and its pooled prior
  is the best forecaster at every origin for control and MMP-inhibitor
  spheroids (control, 15 h: 0.031 vs 0.077 persistence, 0.048 linear). The
  sequential twin beats persistence and linear extrapolation at most origins
  but not the pooled prior: with five spheroids per condition the population
  curve already carries most of the information, and one radius per hour adds
  noise to the two parameters.
- With the extent observable, the decelerating twin is best for TGF-β (n = 3),
  but the observable is noisy and the numbers are small.
- Fitted constant-speed estimates were lower with the MMP inhibitor (mean
  2.35 vs 3.84 px h⁻¹, n = 5 each); descriptive only.
- **Mechanism test (phase 7).** The r → 0 limit of Fisher–KPP, spreading by
  motility without net proliferation over the imaging window
  (R = R₀ + sqrt(a² + 4Dt) − a), fits much better than constant speed (5.5 vs
  12.5 px control; 2.9 vs 6.0 px MMP inhibitor) but worse than the exponential
  slowdown (3.2 / 2.2 px). Motility-dominated sqrt(t) spreading therefore
  accounts for most of the deceleration; the remainder is unexplained. Fitted
  motility is lower with the MMP inhibitor (D = 33–60 vs 51–134 px² h⁻¹, means
  43 vs 87, n = 5 each; groups do not overlap). Pixel size could not be
  determined: the methods give a 5×/0.16 objective for the spheroid time-lapse
  but no camera or pixel size (the 0.62 µm pixel stated in the paper belongs to
  the microfluidic setup), so values stay in pixels.

### 4.7 Calibrated forecast intervals, Track A (`reports/experiments/conformal_twin.json`) — historical, superseded

*Superseded by protocol v2 (`reports/PHASE1_PROTOCOL_V2.md` §4.4). The method
below pools pixel scores; correlated pixels are not exchangeable units, so the
coverage below is an empirical pixel coverage, not a 90 % guarantee. With seven
calibration experiments, the largest supported experiment-level level is 0.875.*

The twin's raw 90 % intervals covered 45–66 % of held-out pixels. For each
held-out experiment, a multiplier q on the predictive SD (ensemble variance +
observation noise) was taken from the normalised errors of the other seven
experiments at the same origin and horizon (split-conformal quantile,
1500 occupied pixels per experiment, origins 4–16 h, horizons 1, 4, 8 h).

| Origin | Horizon | Raw coverage | Raw width | Calibrated coverage | Calibrated width |
|---|---|---|---|---|---|
| 4 h | 1 h | 0.598 | 473 | 0.898 | 1003 |
| 4 h | 8 h | 0.535 | 558 | 0.899 | 1409 |
| 16 h | 1 h | 0.595 | 468 | 0.900 | 980 |
| 16 h | 8 h | 0.451 | 494 | 0.900 | 1492 |

Mean coverage over experiments is 0.90 in every cell; per experiment it
ranges 0.82–0.96 (6 of 96 experiment × cell values below 0.85; experiment 3
lowest at 0.86 on average). The multipliers (3.3–5.1, vs 1.645 for a Gaussian)
show the ensemble spread underestimates error by a factor of 2–3. Pixels
within a field are correlated and only eight experiments are exchangeable, so
this is an empirical calibration, not a coverage guarantee.

### 4.8 Seed robustness, Track A (`reports/experiments/twin_seed_robustness.csv`)

The leave-one-out evaluation was repeated with filter seeds 0, 1, 2. Mean RMSE
over folds and horizons (mean ± SD across seeds):

| Origin | Offline Fisher–KPP | Twin (insert + par) | EnKF state+par | EnKF state |
|---|---|---|---|---|
| 2 h | 323.6 | 404.0 ± 8.3 | 551.6 ± 14.0 | 787.1 ± 68.9 |
| 8 h | 326.5 | 354.7 ± 4.7 | 471.4 ± 28.2 | 623.5 ± 51.4 |
| 16 h | 326.4 | 319.1 ± 1.6 | 378.8 ± 17.9 | 408.2 ± 25.6 |

The frame-insertion twin wins against the offline model in 8.3 ± 1.2 of 40
fold × origin cases. The conclusions of 4.2 do not depend on the seed; the
EnKF state-update variants are the most seed-sensitive.

### 4.9 Model-discrepancy correction, Track A (`reports/experiments/discrepancy*.json`) — historical

*Pre-v2 protocol: residuals used an in-sample prior and the geometry-conditioned
variant was chosen after seeing outer results. Under nested, cross-fitted
validation (protocol v2, §4.3 of `reports/PHASE1_PROTOCOL_V2.md`) inner
selection picks the geometry-conditioned correction in all 8 folds, with mean
RMSE 310.1 vs 325.7 uncorrected.*

A ridge correction δ(features of the PDE forecast: density, its square,
Laplacian, products with horizon) is fitted to observed − forecast residuals of
training experiments only (penalty by leave-one-training-experiment-out CV;
grid 10⁻⁴–10³, interior optimum in every fold), and applied to forecasts of the
held-out experiment (prior-mean parameters, origins 2–16 h). Mean RMSE over
origins and horizons:

| Held-out | Geometry | Fisher–KPP | + correction (all 7) | + correction (same geometry) |
|---|---|---|---|---|
| 1 | circular | 353.1 | 343.6 | 329.9 |
| 2 | circular | 336.4 | 326.2 | 323.9 |
| 3 | triangular | 303.0 | 308.6 | 299.7 |
| 4 | triangular | 302.1 | 310.8 | 297.7 |
| 5 | circular | 350.1 | 342.8 | 336.0 |
| 6 | circular | 388.4 | 362.3 | 336.9 |
| 7 | triangular | 290.3 | 299.1 | 285.8 |
| 8 | triangular | 282.0 | 293.2 | 272.8 |
| mean | | 325.7 | 323.3 | 310.3 |

A correction pooled over both geometries helps every circular experiment and
hurts every triangular one (−0.7 % overall). Trained only on the three other
experiments of the same initial geometry, a known experimental condition, it
improves all eight (−4.7 %), giving the best Track A forecaster in this study.
The correction depends only on the local forecast state, so it cannot replay
experiment-specific noise; its size (RMS 55–140 cells mm⁻²) and the geometry
dependence say the Fisher–KPP misfit is systematic and shape-dependent.

### 4.10 Interstitial-flow reporter, Track B (`reports/experiments/reporter_kinetics.json`)

Thirteen per-spheroid CAGA12-GFP time series (every 5 h to 65–70 h) were parsed
from the authors' Figure 2 tables; the 30 mbar / 0.1 ng mL⁻¹ table has
endpoints only and is not used. An independent ROI measurement from the raw
TIFFs (30 mbar, 10 ng mL⁻¹, experiment 1) correlates 0.995 with the authors'
values but rises more (19.7× vs 14.8× by 70 h; background subtraction differs).
First-order kinetics F = 1 + A(1 − e^(−t/τ)) do not saturate within 70 h for
10 of 13 series, so only the initial rate A/τ is identifiable. At 10 ng mL⁻¹
TGF-β it increases with the pressure drop: 0.042 h⁻¹ (0 mbar, n = 3),
0.127 h⁻¹ (20 mbar, n = 1), 0.191 h⁻¹ (30 mbar, n = 8); end-point fold change
3.6 vs 12.7 for 0 vs 30 mbar, consistent with the authors' conclusion that
flow potentiates TGF-β/Smad signalling (descriptive; flow itself is simulated).
Forecasting 25–70 h from the first 20 h: linear extrapolation 0.107 mean
relative error, kinetic model 0.27, persistence 0.51.

### 4.11 PREDICT-GBM recurrence benchmark, Track C (`reports/experiments/gbm_benchmark*.{json,csv}`)

Model (`physics/glioma.py`): heterogeneous Fisher–KPP, c_t = ∇·(D(x)∇c) + ρc(1−c),
D = D_w(P_wm + 0.1 P_gm) (white/grey ratio assumed), zero flux at the brain
boundary, 2 mm grid. From one pre-operative scan only the infiltration length
λ = sqrt(D_w/ρ) is identifiable: growth is seeded at the core centroid and run
until the simulated core (c ≥ 0.7) matches the segmented necrotic + enhancing
volume, and λ ∈ {1, 2, 3, 5, 8, 12, 16} mm is chosen by Dice of c ≥ 0.25 with
the whole pre-operative tumour. The plan is the region of highest c with the
standard plan's volume. Recurrence labels are used only for scoring.

All 243 patient folders in the archive (142 TUM, 61 LUMIERE-derived
"Patient-…", 40 RHUH; the dataset card states 253) were streamed one at a time
and deleted after scoring; 5 had no tumour core in the pre-operative
segmentation and 4 no necrotic or enhancing recurrence, leaving 234.
Pre-operative fit: median Dice 0.71 (whole tumour) and 0.74 (core); chosen λ
1–5 mm in 208 patients, 8 mm in 26, 12 mm in 4.

| Plan (same volume) | n | Mean coverage | Median | Better / worse than standard | Wilcoxon p vs standard |
|---|---|---|---|---|---|
| standard | 234 | 0.786 | 0.966 | — | — |
| this work (Fisher–KPP) | 234 | 0.792 | 0.972 | 74 / 74 | 0.36 |
| U-Net | 234 | 0.808 | 0.975 | 95 / 58 | 1.5 × 10⁻⁵ |
| GliODIL | 234 | 0.803 | 0.974 | 92 / 65 | 7.2 × 10⁻⁴ |
| SBTC | 234 | 0.799 | 0.948 | 76 / 82 | 0.76 |
| PINN-GBM | 234 | 0.794 | 0.978 | 80 / 73 | 0.11 |
| GliomaP (TUM only) | 109 | 0.850 | 0.978 | 37 / 31 | 0.85 |
| LMI | 233 | 0.680 | 0.797 | 48 / 151 | 2.3 × 10⁻¹³ |

![PREDICT-GBM coverage](figures/gbm_coverage.png)

Coverage of necrotic + enhancing recurrence by each iso-volumetric plan, per
patient; bars are medians.

On the full archive the heterogeneous Fisher–KPP plan is not distinguishable
from the standard margin plan (74 better, 74 worse, p = 0.36). U-Net and
GliODIL are better than standard and survive a Bonferroni correction for seven
comparisons (threshold 0.007); LMI is worse. (On the first 120 patients
alone, U-Net and GliODIL did not pass the correction; the larger cohort
resolves that.) Coverage is bimodal: most recurrences lie inside every plan,
and a minority lie largely outside all of them, which no growth model fitted
to the pre-operative scan alone captured. The metric is our reimplementation;
the official PredictGBM pipeline was not run. Not a clinical tool.

### 4.12 Twin combined with the discrepancy correction, Track A (`reports/experiments/twin_discrepancy.json`) — historical

*Not re-evaluated under protocol v2: the offline residuals here use an
in-sample prior and the inner penalty selection is not nested.*

The geometry-conditioned correction of 4.9 was retrained on residuals of twin
(frame insertion + parameter EnKF) forecasts of the same-geometry training
experiments, whose priors exclude the held-out experiment, and applied to the
held-out twin forecasts. Mean RMSE over origins (2–16 h) and horizons:

| Held-out | Geometry | Offline Fisher–KPP | Offline + correction | Twin | Twin + correction |
|---|---|---|---|---|---|
| 1 | circular | 353.1 | 329.9 | 384.9 | 378.7 |
| 2 | circular | 336.4 | 323.9 | 358.5 | 350.2 |
| 3 | triangular | 303.0 | 299.7 | 347.6 | 331.1 |
| 4 | triangular | 302.1 | 297.6 | 353.9 | 343.5 |
| 5 | circular | 350.1 | 336.1 | 408.9 | 404.1 |
| 6 | circular | 388.4 | 337.1 | 360.6 | 364.1 |
| 7 | triangular | 290.3 | 285.7 | 306.9 | 302.0 |
| 8 | triangular | 282.0 | 272.8 | 323.1 | 315.0 |
| mean | | 325.7 | **310.4** | 355.6 | 348.6 |

The correction improves the twin in 7 of 8 experiments (−2 % on average),
but the corrected twin stays well behind the corrected offline model. On these
data, re-estimating parameters from 20-min-ahead innovations adds more error
than it removes; the best Track A forecaster is Fisher–KPP with pooled
parameters, restarted from the latest frame and corrected for its
geometry-dependent misfit.

### 4.13 Front position and latency, Track A (`reports/experiments/twin_fd_loo*.{json,csv}`)

Front error is the symmetric mean distance (µm) between the 1000 cells mm⁻²
contours of forecast and observation (`metrics.front_distance`), averaged over
horizons from the origin to the last frame and then over the eight held-out
experiments:

| Origin | Persistence | Offline Fisher–KPP | EnKF state | EnKF state+par | POD-EnKF reduced | Twin (insert + par) |
|---|---|---|---|---|---|---|
| 2 h | 274.6 | **61.1** | 331.3 | 187.8 | 204.1 | 99.6 |
| 4 h | 253.9 | **61.6** | 299.7 | 203.5 | 180.3 | 83.9 |
| 8 h | 210.0 | **59.6** | 223.4 | 143.8 | 107.9 | 78.3 |
| 12 h | 161.0 | **56.1** | 118.1 | 122.5 | 97.7 | 56.9 |
| 16 h | 111.8 | **51.7** | 56.7 | 66.7 | 90.7 | 53.2 |

The front metric agrees with RMSE: the offline model places the front best at
every origin (within one grid cell, 88 µm, at all origins), and the twin
catches up only from 12 h. Mean wall time per frame on 2 CPU cores (40
members, 50 × 50 grid): forecast 14 ms and analysis 6 ms for the twin; EnKF
state updates cost 33–36 ms per analysis because they update full member
fields. Both are far below the 20-min frame interval.

### 4.14 Data-only DeepONet ablation, Track A (`reports/experiments/operator_*_nopde.json`)

The operator of 4.5 was retrained with the PDE-residual weight set to zero
(`train_operator.py --w-pde 0`), with everything else unchanged: same fold
(test experiments 2 and 7), architecture, data, initial-condition loss, seed
and 10 000 steps. RMSE at the 4 h horizon from origins 4, 8 and 12 h (the
origins used in 4.5):

| Held-out | Physics-informed | Data only | Solver | Persistence |
|---|---|---|---|---|
| 2 (circular) | 470–543 | 473–561 | 263–300 | 409–474 |
| 7 (triangular) | 471–558 | 387–437 | 215–266 | 337–372 |

Final training losses: data 0.0134 vs 0.0123, PDE residual 0.0044 vs 0.0476
(physics-informed vs data only). The physics loss lowers the residual tenfold
but does not improve accuracy; on experiment 7 the data-only operator is
better, and both remain worse than persistence and far worse than the solver.
It does change how the operator uses the parameters. When D, r or K is
doubled, the data-only operator's forecast moves by only 1–10 % of the
solver's change (it largely ignores θ). The physics-informed operator's
forecast moves by 24 % to 5 times the solver's change, but the direction of
the change is uncorrelated or anti-correlated with the solver's (r: −0.28 and −0.40).
Neither has learned a parameter dependence that parameter assimilation could
use. One seed and one fold, so this is indicative only.

## 5. Status of specified features

| Feature | Status |
|---|---|
| Forensic audit with evidence | implemented, run |
| Verified MDCK adapter, manifests, checksums | implemented, tested |
| Fisher–KPP residual, nondimensionalisation, padded solver | implemented, tested |
| Function-to-function PI-DeepONet | implemented, tested; 3 training seeds per variant, residual (exact-IC) form and checkpoint selection evaluated on one fold (Phase 5); fails accuracy and parameter-sensitivity checks |
| POD, EnKF (stochastic, ensemble/observation space) | implemented, tested against exact Kalman update |
| Sequential twin with leakage guard | implemented, tested, evaluated (8 folds); per-analysis consistency diagnostics and a nested search of its settings (Phase 3) |
| Parameter estimation and local identifiability | implemented, run; profile likelihoods, window dependence and synthetic recovery (Phase 3) |
| Ensemble UQ and interval coverage | implemented, evaluated (under-dispersed) |
| Information-based scheduling, equal budgets | implemented, tested, evaluated |
| Direct vs autoregressive operator rollouts | evaluated (one fold) |
| Model-discrepancy correction | implemented, evaluated (geometry-conditioned version improves all 8 folds; stable over 5 residual samples, feature subsets and two forecasters; does not extrapolate in horizon — Phase 4) |
| Conformal calibration | experiment-level (protocol v2), evaluated (Track A); 90 % experiment-level level unsupported with 8 experiments |
| Extended PDEs (haptotaxis, ECM, flow, multi-population) | not implemented; not supported by MDCK data |
| Track B, MV3 spheroids | implemented, tested, evaluated: constant-speed model rejected; decelerating model and dispersal-robust observable added |
| Track B, A549 / cross-matrix / transfer | not possible: no raw A549 or other-matrix time-lapse in the release |
| Track B, interstitial flow | reporter observation model and kinetics evaluated |
| Track B, tumour–stroma | cross-sectional; excluded from forecasting |
| Track C, PREDICT-GBM | heterogeneous Fisher–KPP model evaluated on all 243 archive patients (234 scorable) |
| Streamlit replay interface | implemented (`app/streamlit_app.py`), headless test; Track A only |
| Multiple seeds | filter seeds 0–2 for Track A LOO; residual-sampling seeds 0–4 for the correction; operator training seeds 0–2 |
| Data-only DeepONet ablation (no PDE loss) | evaluated (one fold, 4.14) |
| Front-position error and latency | evaluated (4.13) |
| Literature context | short review (1A) |
| SSIM, official PredictGBM pipeline, patient-specific GBM diffusivity ratios | not done |
| Continuous integration | GitHub Actions: ruff and pytest on Python 3.12 and 3.13, without datasets (dataset tests skip) |
| Limited-observation benchmark and adaptive twin | implemented, tested, evaluated (Phase 7; 8 folds × 7 settings × 3 seeds); candidate not promoted |

A section-by-section account against the specification is in
`docs/SPEC_COMPLIANCE.md`.

## 6. Limitations

- One operator fold (experiments 2 and 7 withheld); three operator training seeds per main
  variant (Phase 5). Filter results checked over three seeds; the improved twin's seed SD
  (8.8) is comparable to its gap to the offline model (9.5).
- POD rank 20 and filter settings were fixed beforehand; ranks 10/20/40 were
  compared on experiment 3 during development without a consistent winner,
  and experiment 3 is also part of the reported folds.
- The noise estimate is pooled and homoscedastic; empty background has none.
- RMSE is dominated by occupied regions and the front; front distance (4.13)
  uses a single density threshold.
- All results are on 50 × 50 block averages.
- SSIM was not computed; Dice is used only for the GBM segmentation fit.
- Track B: one cell line (MV3), one matrix, radius in pixels; Track C: our
  reimplementation of the coverage metric, not the official pipeline, and one
  assumed white/grey diffusivity ratio for all patients.
- Cross-domain transfer (MDCK ↔ cancer, A549 ↔ MV3) was not attempted: the
  domains share no observable (density field, radius in pixels, MRI labels),
  and A549 has no time-lapse in the release.

## 7. Reproduce

```bash
pip install -e ".[dev]"
python scripts/download_datasets.py mdck a549_mv3 interstitial_flow
python scripts/inspect_mdck.py
python scripts/train_operator.py                 # ~17 min on 2 CPU cores
python scripts/evaluate_operator.py
python scripts/train_operator.py --w-pde 0 --tag fold_2_7_nopde   # data-only ablation, ~13 min
python scripts/evaluate_operator.py --tag fold_2_7_nopde
python scripts/run_digital_twin.py               # ~6 min
python scripts/run_digital_twin.py --forecaster operator
PYTHONPATH=scripts python scripts/benchmark_active_sensing.py   # ~4 min
python scripts/run_digital_twin.py --seed 1 --out reports/experiments/twin_fd_loo_seed1.json
python scripts/run_digital_twin.py --seed 2 --out reports/experiments/twin_fd_loo_seed2.json
PYTHONPATH=scripts python scripts/conformal_calibration.py
python scripts/run_spheroid_twin.py
python scripts/evaluate_discrepancy.py
python scripts/evaluate_discrepancy.py --by-geometry --out reports/experiments/discrepancy_by_geometry.json
python scripts/download_datasets.py predict_gbm && python scripts/inspect_gbm.py   # needs nibabel
python scripts/run_gbm_benchmark.py --max-patients 400                               # ~1.7 h, streams data
python scripts/run_reporter_analysis.py
python scripts/summarize_results.py
streamlit run app/streamlit_app.py                                                  # optional
pytest -q
```

Protocol-v2 and Phases 2–5: the commands, configurations and run times are in each
phase report's reproduction section, and are collected per experiment in
`docs/REPRODUCIBILITY.md`.
