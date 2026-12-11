# Adaptive physics-informed digital twin for MDCK cell invasion — research report

Status date: 2026-12-11. Scope: Track A (MDCK) and the part of Track B that the
released data support (MV3 spheroid invasion). Other datasets were inspected
and catalogued; see `docs/TRACKS_B_C_STATUS.md`. MDCK barrier assays are in-vitro epithelial
experiments; nothing here is a tumour or clinical model.

## 1. Questions

1. Does sequential assimilation of revealed frames improve forecasts of
   future density fields over a physics model run without assimilation?
2. Are Fisher–KPP parameters identifiable from these data, and do online
   estimates converge?
3. Under a fixed number of observed frames, do uncertainty- or
   identifiability-driven schedules beat uniform or random ones?
4. Can a function-to-function PI-DeepONet replace the numerical solver as the
   twin's forecaster?

No novelty is claimed for the components (Fisher–KPP, DeepONet, EnKF,
information-based design); the contribution is a tested, leakage-free
implementation and an honest evaluation on these data. A literature review
was not carried out in this session.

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
  covered 51–66 % of observations (twin 65.5 %, mean width 488).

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

Model: Fisher–KPP fronts move at c = 2√(Dr) after onset, giving
R(t) = R₀ + c·τ·log(1 + e^{(t−t_on)/τ}); only c and t_on are identifiable
from R, not D and r. Priors come from the other accepted spheroids of the same
condition. Fitted speeds were lower with the MMP inhibitor (mean 2.35 vs
3.84 px h⁻¹, n = 5 each; descriptive). Every fitted onset sat at its lower
bound and residual SD was 11–13 px (control): the data decelerate, which a
constant-speed front cannot follow.

Mean |forecast error| / R₀ from each origin to the last frame:

| Condition | Origin | Persistence | Linear (3 pts) | Prior model | Twin | Twin 90 % coverage |
|---|---|---|---|---|---|---|
| control | 3 h | 0.478 | 0.549 | 0.150 | 0.150 | 0.84 |
| control | 9 h | 0.198 | 0.206 | 0.168 | 0.305 | 0.46 |
| control | 15 h | 0.077 | 0.048 | 0.161 | 0.241 | 0.46 |
| mmp inhibitor | 3 h | 0.333 | 0.322 | 0.095 | 0.100 | 0.80 |
| mmp inhibitor | 9 h | 0.152 | 0.203 | 0.090 | 0.190 | 0.44 |
| mmp inhibitor | 15 h | 0.074 | 0.071 | 0.084 | 0.133 | 0.52 |

![MV3 spheroids](figures/spheroid_twin.png)

Left: effective radius relative to frame 0 for all spheroids (dashed: excluded
by QC). Middle and right: forecast error by origin, mean over accepted spheroids.

The pooled prior curve is the best forecaster early; persistence and linear
extrapolation are best late. Sequential updating makes forecasts worse,
because assimilation pushes a mis-specified constant-speed model to fit
recent, decelerating data. This is a negative result for the model, not for
assimilation as such.

## 5. Status of specified features

| Feature | Status |
|---|---|
| Forensic audit with evidence | implemented, run |
| Verified MDCK adapter, manifests, checksums | implemented, tested |
| Fisher–KPP residual, nondimensionalisation, padded solver | implemented, tested |
| Function-to-function PI-DeepONet | implemented, tested (unit), trained on one fold; fails accuracy and parameter-sensitivity checks |
| POD, EnKF (stochastic, ensemble/observation space) | implemented, tested against exact Kalman update |
| Sequential twin with leakage guard | implemented, tested, evaluated (8 folds) |
| Parameter estimation and local identifiability | implemented, run |
| Ensemble UQ and interval coverage | implemented, evaluated (under-dispersed) |
| Information-based scheduling, equal budgets | implemented, tested, evaluated |
| Direct vs autoregressive operator rollouts | evaluated (one fold) |
| Model-discrepancy correction | not implemented (future work; residual drift in 4.3 motivates it) |
| Conformal calibration | not implemented |
| Extended PDEs (haptotaxis, ECM, flow, multi-population) | not implemented; not supported by MDCK data |
| Track B, MV3 spheroids | implemented, tested, evaluated (constant-speed model rejected by data) |
| Track B, A549 / cross-matrix / transfer | not possible: no raw A549 or other-matrix time-lapse in the release |
| Track B, interstitial flow | data inspected (reporter, simulated flow); not modelled |
| Track B, tumour–stroma | cross-sectional; excluded from forecasting |
| Track C, PREDICT-GBM | metadata checked; not started |
| Streamlit interface | not implemented |
| Multiple seeds for training and filters | not run (single seed) |

## 6. Limitations

- Single random seed for the filter and for operator training; one operator fold.
- POD rank 20 and filter settings were fixed beforehand; ranks 10/20/40 were
  compared on experiment 3 during development without a consistent winner,
  and experiment 3 is also part of the reported folds.
- The noise estimate is pooled and homoscedastic; empty background has none.
- RMSE is dominated by occupied regions and the front; front-distance scores
  are stored in the JSON files but not summarised here.
- All results are on 50 × 50 block averages.

## 7. Reproduce

```bash
pip install -e ".[dev]"
python scripts/download_datasets.py mdck a549_mv3 interstitial_flow
python scripts/inspect_mdck.py
python scripts/train_operator.py                 # ~17 min on 2 CPU cores
python scripts/evaluate_operator.py
python scripts/run_digital_twin.py               # ~6 min
python scripts/run_digital_twin.py --forecaster operator
PYTHONPATH=scripts python scripts/benchmark_active_sensing.py   # ~4 min
python scripts/run_spheroid_twin.py
python scripts/summarize_results.py
pytest -q
```
