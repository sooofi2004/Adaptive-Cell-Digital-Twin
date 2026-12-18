# Phase 10: parameter estimation for the Track A Fisher–KPP twin

Branch `research/phase-10-parameter-estimation`, based on
`research/hybrid-identifiability-twin` at `0959575`. Pre-registration: commit `bc050de`
(`configs/phase10_parameter_estimation.yaml`), amendment A1 in `e50219f` before any
leave-one-out run. Track A (MDCK) only; Tracks B and C are not touched, and no parameter
or assumption is moved between MV3, CAGA12-GFP and GBM.

## Summary

| Claim | Verdict | Evidence |
|---|---|---|
| A. Numerical correctness | **Shown, after one fix.** The explicit step rule violated the discrete maximum principle at the edge of the parameter range; fixed and covered by 15 tests. Forecast metrics move by at most 0.3 %. | §3 |
| B. Parameter estimation | **Partly.** Within a window, from an exactly known initial field, D, r and K are recovered to a few per cent. From an estimated initial field (the twin's real situation) D and r are biased by 0.3–1.3 log units, in opposite directions; front speed c = 2√(Dr) survives (error 0.13–0.27), the front width ℓ = √(D/r) does not. On real MDCK data, window estimates are locally well determined but drift systematically over time in every experiment, and differences between experiments are small next to that drift. | §4, §5 |
| C. Predictive utility of adaptation | **Not demonstrated.** The pre-registered adaptive twin is not promoted in any of 7 settings (criterion (b) holds in 0). Gains over fixed parameters are 0.8–7.2 cells mm⁻² where they occur, come almost entirely from using population *future-window* parameters (a common time trend), and reverse beyond 16 h. It stays behind the matched corrected baselines and the Phase 9 nested method in every setting. | §6 |

Phase 8 found rank zero in all 152 records and Phase 9 kept D, r, K fixed (promoted for
rand10 and rand02 only, §6.4). Phase 9 is therefore **not** evidence that the twin can
estimate D, r or K, and neither is any Phase 10 forecast gain unless §6 says so.

## 1. Root cause of rank zero in Phase 8

The Phase 8 screen (preserved unchanged in `reports/experiments/phase8_artifact/`)
accepted a direction of (log D, log r, log K) only if (i) its scaled Cramér–Rao SD was
below 0.5 prior SD and (ii) estimates from consecutive training windows agreed within
0.5 prior SD. In fold 1, rand10, all three directions pass (i) (scaled SD 0.03–0.16)
and all three fail (ii): the window-to-window drift is 0.76, 1.23 and 3.0 prior SDs.
The same holds in every record. Rank zero therefore had two causes, both confirmed here:

1. **The estimates are window dependent.** On the real data, constant parameters across
   six 4-h sliding windows are rejected (robust χ² test, p < 0.01) for log r and log K
   in 8/8 experiments, and for log c in 5/8 (`real/tables.md`; fig. 4). r falls by
   0.55 log units on average from the first to the last window, K rises by 0.20, ℓ rises
   by 0.33. This is a property of the data under this model, not of the screen.
2. **The independent-pixel information is far too optimistic.** Residuals are
   correlated in space and time. The cluster-robust SD is 9–24 times the naive SD on the
   real windows (median over experiments, growing windows 0–12 to 0–76). A moving-block
   bootstrap (experiments 1 and 3, window 0–24, 30 replicates) gives SDs 3–12 times the
   naive SD and 0.2–0.7 times the cluster-robust SD, so the naive CRLB used in Phase 8
   is wrong by roughly an order of magnitude and the robust one errs on the safe side.
   Criterion (i) was passing for the wrong reason.

A third cause was found in synthetic tests (§4): **initial-state error**. The twin's
analysis at the window start has spurious low density in empty regions; those seeds
grow exponentially in the forecast, and the least-squares fit compensates by trading D
up against r down. With full observations and an initial-state error of RMS 42 cells
mm⁻² (the twin's actual origin error), the window 0–36 fit errs by (+0.31, −0.30, +0.07)
in (log D, log r, log K); the same error confined to cells with u > 50 gives
(−0.01, +0.01, −0.00), and an exact initial state gives (−0.004, +0.002, −0.001).

Neither raising the screen threshold nor forcing three-parameter updates addresses any of
these, and Phase 10 does neither.

## 2. Mathematical set-up

Model: u_t = D Δu + r u (1 − u/K) on the 50 × 50 Track A grid (dx = 87.6 µm, block
average of the 150 × 150 frames at 29.2 µm), 20-min frames, zero-flux five-point
Laplacian on a domain padded by 12 zero cells (open edge), explicit Euler.

**Parameters** are estimated as φ = (log D, log r, log K) within bounds
(D 10–2·10⁴ µm² h⁻¹, r 10⁻⁴–2 h⁻¹, K 500–10⁵ cells mm⁻², unchanged from `mdck.yaml`).
The travelling-front solution depends on D and r through c = 2√(Dr) (speed) and
ℓ = √(D/r) (width), so we also report ψ = (log c, log ℓ, log K) = Aφ + b with
A = [[½, ½, 0], [½, −½, 0], [0, 0, 1]], b = (log 2, 0, 0). The transformation is linear,
so covariances map exactly (Σψ = AΣφAᵀ).

**Window estimator** (`param_estimation.fit_window`). Given the state at the window
start s and observations of frames s+1..o (only those revealed by the stream by time o),
minimise ½Σ((ŷ − y)/σ)² + ½Σ((φ − m)/(w·s₀))², a weak Gaussian prior (w = 10 times the
prior SD s₀) that only keeps the problem bounded. Two starts. Reported:

- naive information H·(σ/σ̂)² (Gauss–Newton, fitted residual variance);
- cluster-robust covariance H⁻¹ΩH⁻¹ with Ω summed over 10 × 10-pixel spatial tiles
  (each tile holds all frames of the window), with a G/(G − 1) factor. A Newey–West
  temporal version was rejected during development because it returned robust SDs of
  about 0.4 times the naive SD under independent noise (false precision);
- initial-state uncertainty (amendment A1): refits from 4 draws of the twin's analysis
  distribution at s, whose covariance is added;
- correlations, condition numbers and numerical rank in φ and ψ.

**Separating prior from data** (`gated_update`). In the prior-whitened eigenbasis of the
robust information, a direction is *informed* if its eigenvalue λ ≥ 1 (data at least as
informative as the prior). Informed directions get the Gaussian update; uninformed
directions keep the prior mean and variance exactly. The number of informed directions
is the reported rank. The posterior moves only through information in the observations;
there is no parameter jitter.

**Static vs time-varying parameters.** Because §1 shows that parameters drift, the
estimate of the past window [o − 12, o] is not assumed to hold for the future. The
primary candidate (`twin_param_hier`) predicts the *future-window* parameters [o, 76]
from the past-window estimate with a bivariate hierarchical model per ψ coordinate,
learned on the training experiments only: future = μ_f + β (past − μ_p), with the
correlation shrunk by 0.5 and the past estimate's own variance in the denominator, so an
uninformative estimate gives β → 0 and the population future value. Each ψ coordinate is
used only where its data variance is below the training-population variance.

## 3. Solver verification (claim A)

`tests/test_numerics_fkpp.py`, 15 tests, all pass (float64):

| Test | Result |
|---|---|
| 1 logistic growth vs analytic solution | relative error < 1 %; first-order convergence in time (error ratio 1.8–2.2 when h halves) |
| 2 pure diffusion | mass conserved to 10⁻¹⁰ on a closed domain; variance grows by 2Dt within 2 %; mass loss through the open padded edge as designed |
| 3 homogeneity | a uniform field stays uniform exactly |
| 4 positivity and boundedness | 0 ≤ u ≤ K at the four corners of the parameter range, with the step rule |
| 4b regression | one step from the analytic worst case overshoots K with the old rule and not with the new |
| 5 convergence | second-order in space (error ratio > 3 when dx halves); front position converges under time refinement |
| 6 interventions | frames before the intervention identical; the new parameters act from the next step; compounding interventions keep the state continuous |

**Bug found and fixed.** The old rule chose h = min(0.9 dx²/(4 D_max), 0.5/r_max),
limiting diffusion and reaction separately. The discrete maximum principle for one
explicit step needs h(4D/dx² + r) ≤ 1. On the Track A grid with the supported
D_max and r_max the old rule gave 1.035 with 4 substeps, so densities could exceed K at
the edge of the range. The new rule h = 0.9/(4 D_max/dx² + r_max) (and ≤ 0.5/r_max)
gives 5 substeps per frame. The physical model and units are unchanged.

Effect on earlier results, recomputed with the new solver: offline Fisher–KPP 325.7 and
offline + nested correction 310.1 (unchanged at one decimal; per-experiment changes
≤ 0.1). The Phase 7 twin methods change by at most 1.36 cells mm⁻² (≈ 0.3 %), e.g.
kf_state rand10 410.1 → 410.8. Historical artifacts are kept as they were.

Replay guards: `ObservationStream.observe` and `ReplayStream.get` now reject negative,
fractional and boolean frame indices (`observe(-1)` previously returned the last frame,
a future-data leak; no Phase 7–9 code called it that way). The Streamlit scenario
laboratory uses `simulate_scenario`, which takes the new step rule (§9).

## 4. Synthetic recovery benchmark

620 fits, pre-registered design: three true parameter sets (typical 1200 µm² h⁻¹,
0.30 h⁻¹, 3000; fast 400, 0.60, 2500; diffusive 3000, 0.15, 3500), noise SD 50/141/300,
observation patterns full, random 10 %, random 2 %, fixed rows 10 %, random 10 % hourly,
windows 0–12, 24–36, 0–36, 4 seeds, initial-state error with the RMS of the twin's own
origin reconstruction for that pattern. Truth integrated with 4× finer time steps. Plus
three geometries, exact initial state, a deliberately unidentifiable K, and a
misspecified truth with r(t) falling 0.45 → 0.15 h⁻¹. Tables:
`reports/experiments/phase10/synthetic/tables.md`; fig. 1, 2, 8b.

Main grid (540 fits), error = estimate − truth in log units:

| pattern | bias log D | bias log r | RMSE log K | RMSE log c | RMSE log ℓ | robust cov90 D / r / K | naive cov90 D / r / K |
|---|---|---|---|---|---|---|---|
| full | +0.33 | −0.22 | 0.04 | 0.13 | 0.42 | 0.31 / 0.31 / 0.31 | 0.06 / 0.07 / 0.08 |
| rand10 | +0.89 | −0.75 | 0.30 | 0.25 | 0.93 | 0.14 / 0.38 / 0.61 | 0.00 / 0.06 / 0.02 |
| rand10 hourly | +0.94 | −0.83 | 0.37 | 0.27 | 1.00 | 0.18 / 0.39 / 0.72 | 0.03 / 0.06 / 0.05 |
| rand02 | +1.03 | −0.91 | 0.68 | 0.26 | 1.07 | 0.07 / 0.42 / 0.80 | 0.01 / 0.06 / 0.18 |
| rows10 | +1.10 | −1.02 | 0.96 | 0.22 | 1.20 | 0.19 / 0.50 / 0.99 | 0.03 / 0.01 / 0.06 |

Findings:

- **Exact initial state: recovery works.** Biases ≤ 0.03 and RMSE ≤ 0.04 in all three
  log parameters, full and rand10, all windows; coverage 0.75–1.0 from 4 seeds each.
  The estimator, the solver and the bounds are not the problem.
- **Bias is set by the initial state, not by noise.** Bias and RMSE are the same at noise
  SD 50, 141 and 300 (log D bias 0.86, 0.86, 0.85). Errors in D and r are opposite in
  sign; the product Dr (front speed) is preserved and the ratio D/r (front width) absorbs
  the error. c is the best-determined combination (RMSE 0.13–0.27), ℓ the worst.
- **Correlation and conditioning.** corr(log D, log r) is −0.5 to −0.8. The front
  coordinates do not decorrelate the problem in general (corr(log c, log ℓ) −0.67 to
  +0.16; on the real data +0.59 to +0.79, fig. 2) and improve the condition number by a
  factor of only 1.1–1.9. They are reported because c is the identifiable quantity, not
  because they orthogonalise the posterior.
- **No false precision from the naive covariance is acceptable here**: naive 90 %
  intervals cover the truth in 0–18 % of fits. The cluster-robust intervals are wider
  but still under-cover (7–99 %), because the dominant error is a bias from the initial
  state, which no residual covariance can see. Amendment A1 adds initial-state
  uncertainty; its check is in §4.1.
- **Unidentifiable K is detected.** With peak density 8 % of K over 2 h, the gated rank
  drops to 2 (full) or 1 (rand10) and K is frozen at its prior. D in that case still hits
  its upper bound with an SD of 0.22–0.33: the gate cannot see a bias.
- **Misspecification is absorbed into the estimate.** With r(t) falling 0.45 → 0.15,
  each window's estimate of r tracks the local value (full observations: bias −0.15,
  −0.03, +0.02 in windows 0–12, 24–36, 48–60); a static-parameter model fitted to one
  window does not describe the next.
- Multistart spread is 0 in every fit (no multimodality within bounds).

### 4.1 Amendment A1 check

For the 180 medium-noise main fits, 4 refits from independent draws of the known
initial-state error model were added to the robust covariance (post hoc check of the
amendment, synthetic only). 90 % coverage of the combined interval:

| pattern | log D | log r | log K | mean informed rank |
|---|---|---|---|---|
| full | 0.42 (0.31 robust only) | 0.44 (0.31) | 0.47 (0.31) | 3.0 |
| rand10 | 0.14 (0.14) | 0.47 (0.38) | 0.75 (0.61) | 2.6 |
| rand10 hourly | 0.19 (0.18) | 0.44 (0.39) | 0.83 (0.72) | 2.6 |
| rand02 | 0.11 (0.07) | 0.50 (0.42) | 0.89 (0.80) | 2.4 |
| rows10 | 0.31 (0.19) | 0.72 (0.50) | 1.00 (0.99) | 1.6 |

(robust-only coverage over all noise levels in brackets). The added uncertainty lowers
the informed rank where it should (rows10: 1.6) and raises coverage, but intervals for
log D and log r still miss the truth in most fits. Four draws of a smooth error field
under-represent the bias mechanism of §1 (seeds in empty regions). **Parameter intervals
from this estimator are therefore not calibrated for D and r**, and are reported as lower
bounds on uncertainty. log K is close to nominal with sparse observations.

## 5. Identifiability on the real MDCK experiments

Each fit uses one experiment's recorded frames only, starting from the recorded frame at
the window start (`reports/experiments/phase10/real/`; fig. 3–5).

- **Locally, all three parameters are determined.** Jacobian rank 3 in every window;
  the prior-whitened robust information (prior SD 0.5) has all three eigenvalues above 5
  already in window 0–12 (fig. 3a). The weakest direction is almost pure log ℓ (mean |loading| 0.93), the
  strongest mostly log K. Robust-adjusted profile likelihoods are closed within ±1 log
  unit for log c and log ℓ in every experiment (fig. 5); median 95 % widths 0.20 / 0.50
  (log c / log ℓ, window 0–24) and 0.07 / 0.37 (0–76). Naive widths are 0.000–0.004,
  the false precision the task warns against. Two profiles are not valid beyond the
  optimum: log K in window 0–24 for experiments whose refit pins another parameter to a
  bound (flat plateaus, fig. 5c), and log c for experiment 1 (refit failure left of the
  estimate, fig. 5a).
- **Globally, the parameters are not constant.** Sliding-window estimates drift in the
  same direction in all experiments (fig. 4): r and c fall after 6 h, ℓ and K rise.
  Constant parameters are rejected for log r and log K in 8/8 experiments.
- **Between-experiment variation is small next to the drift.** Over the full window,
  the between-experiment SD is 0.04 (log c), 0.14 (log ℓ) and 0.07 (log K), against a
  median within-experiment drift range (sliding windows) of 0.27, 0.29 and 0.22. Hierarchical pooling would
  shrink an individual full-window estimate 34–40 % towards the population for log c and
  log ℓ; there is little experiment-specific signal to learn.
- Geometry (circular vs triangular wound) shifts the population means by 0.07 (log c),
  0.11 (log ℓ) and 0.11 (log K).

Conclusion for claim B on real data: D, r, K (or c, ℓ, K) are *practically identifiable
within a window*, but they are window-dependent effective parameters of a model that does
not describe the whole experiment with constant values. Only c is stable enough across
windows and experiments to be called a property of the experiment (SD 0.04 between
experiments, 0.05 within-window robust SD), and it is the one the forecasts already get
right from the population.

## 6. Leave-one-experiment-out evaluation

Protocol: as Phase 7. For each held-out experiment, setting and seed (full observations:
seed 0), the Phase 7 state twin (`kf_state`, Phase 10 solver) assimilates the simulated
observation stream; at origins 6, 12, 24, 36, 48 the window [o − 12, o] is fitted from
the twin's analysis using only frames revealed by the stream (the script asserts this).
The held-out experiment contributes nothing to priors, hierarchical statistics, noise
settings or model choice: training past- and future-window fits come from the 7 other
experiments. Its own future-window fit is read only to score parameter prediction, after
the forecast. All five methods start from the same analysis with the same masks, origins
and seeds. 152 records (`reports/experiments/phase10/loo/`, tables in `tables.md`).

### 6.1 Methods compared

| # (task list) | method | source |
|---|---|---|
| 1 | persistence | Phase 7/9 artifact |
| 2 | offline static | Phase 7/9 artifact |
| 3 | strongest matched corrected baseline (raw-frame corrected for full, static corrected otherwise) | Phase 7/9 artifact |
| 4 | fixed-parameter state twin `kf_state` | recomputed |
| 5 | subspace twin `kf_state_subspace` (rank 0 everywhere, so identical to 4) | Phase 8/9 artifact |
| 6 | **`twin_param_hier`** (primary), plus ablations `twin_pop_future`, `twin_param_window`, `twin_param_all` | new |
| 7 | Phase 9 nested twin + correction | Phase 9 artifact |
| 8 | adaptive + correction | **not run**: pre-registered only if (b) held in ≥ 2 settings; it held in 0 |

### 6.2 Primary RMSE (cells mm⁻²)

| setting | 1 persist. | 3 matched corr. | 4 kf_state | pop. future | window, gated | window, ungated | **6 hier.** | 7 Phase 9 nested |
|---|---|---|---|---|---|---|---|---|
| full | 642.0 | 310.1 | 330.7 | 327.0 | 414.9 | 386.2 | **323.5** | 318.1 |
| rand10 | 661.2 | 399.4 | 410.8 | 413.9 | 582.3 | 468.3 | **410.0** | 372.8 |
| rand02 | 671.8 | 434.9 | 506.6 | 512.1 | 712.5 | 530.3 | **510.5** | 414.5 |
| rows10 | 671.2 | 419.5 | 583.7 | 590.8 | 765.1 | 635.0 | **587.3** | 450.8 |
| rand10 noisy | 660.2 | 420.6 | 514.8 | 519.7 | 716.1 | 499.5 | **517.5** | 411.7 |
| rand10 hourly | 661.2 | 399.4 | 452.1 | 455.8 | 632.8 | 463.2 | **452.7** | 392.0 |
| rand30 hourly | 654.7 | 379.2 | 394.3 | 396.6 | 531.8 | 432.4 | **392.3** | 360.0 |

Per-experiment values, horizon bins and origins: `loo/tables.md`, `per_experiment.csv`,
`per_horizon.csv`; fig. 7.

### 6.3 Pre-registered promotion rule

| setting | (a) folds with rank > 0 at ≥ ½ origins | (b) Δ vs kf_state, experiments better, every seed | promoted |
|---|---|---|---|
| full | 8 ✓ | −7.2, 4/8, yes ✗ | no |
| rand10 | 8 ✓ | −0.8, 4/8, yes ✗ | no |
| rand02 | 4 ✗ | +3.9, 2/8, no ✗ | no |
| rows10 | 8 ✓ | +3.6, 2/8, no ✗ | no |
| rand10 noisy | 5 ✗ | +2.6, 2/8, no ✗ | no |
| rand10 hourly | 5 ✗ | +0.6, 3/8, no ✗ | no |
| rand30 hourly | 8 ✓ | −2.0, 4/8, yes ✗ | no |

Against the matched corrected baseline `twin_param_hier` is worse by 10.6–167.8 (better in
0–3 of 8 experiments); against the Phase 9 nested method worse by 5.4–136.5 (better in
0–1 of 8). Criterion (a) is met where it is met mostly through log K: the past-window
estimate of log c is informed relative to the training population at no sparse-setting
origin and log ℓ almost never (`identifiability_by_origin.csv`).

### 6.4 What the adaptive methods actually learn

- **Past-window estimates do not predict the future-window c and ℓ.** The training-set
  regression slopes of future on past log c and log ℓ are 0.00–0.07 at every origin and
  setting, so the hierarchical predictor returns the population future value for them.
  Only log K carries experiment-specific information forward (slope 0.06–0.49 from
  origin 24 on).
- **Parameter prediction error** against the held-out experiment's own future-window fit
  (mean absolute, log units): fixed prior 0.068 / 0.124 / 0.082 (log c / log ℓ / log K);
  population future 0.031 / 0.064 / 0.077; hierarchical 0.031 / 0.064–0.066 /
  0.061–0.071. The individual update improves K prediction by 8–21 %; c and ℓ improve
  only through the population time trend. This is the only real per-experiment parameter
  learning found, and it is small.
- **Using the window estimate directly for the future is harmful**: the gated window
  posterior is worse than fixed parameters by 84–206, the ungated estimate by 11–58 in
  six settings (it is better only in rand10 noisy, −15.3, 4/8), because of the drift in
  §5.
- **By origin and horizon** (`tables.md`, fig. 7): adapted parameters lose at early
  origins (6, 12) and win at late ones (36, 48; e.g. rand10 −14.7 and −28.0), and win at
  4–16 h but lose at 16–24 h (e.g. rand10 0–4 h 272.7 vs 274.5, 16–24 h 719.6 vs 682.3).
  These effects nearly cancel in the primary metric.

Answer to "is adaptation demonstrated?": **no.** On real MDCK data the observations do
move the posterior (the update is data-driven, not jitter, and it is frozen where the
data are uninformative), but what they reveal is a time trend shared by all experiments
plus a small experiment-specific K. That does not improve the full-horizon forecast.

## 7. Uncertainty and calibration

Uncertainty sources are kept separate in the records: observation noise (estimated per
experiment from second temporal differences), state uncertainty (twin analysis
covariance), process noise (twin `Q`), parameter uncertainty (robust + initial-state
covariance of the window estimate, or the hierarchical predictive variance) and
discrepancy (not modelled in Phase 10 forecasts; Phase 9's correction is a point
correction).

- **Forecast intervals** (nominal 90 %, pixel coverage): the fixed-parameter twin covers
  0.86 (full) to 0.65 (rows10); adding parameter variance raises this to 0.89 / 0.68 with
  0.17–0.22 of the forecast variance coming from parameters, at the cost of 7–11 % wider
  intervals. Coverage falls with horizon in every method (rand10, hierarchical: 0.90 at
  0–4 h, 0.60 at 16–24 h; fig. 8a): the intervals miss model discrepancy, which
  parameter variance cannot stand in for. The ungated estimate reaches higher coverage
  (0.75–0.85) only through 1.1–1.9× wider intervals and worse point forecasts.
- **Spread–error correlation** rises from 0.13–0.48 (fixed) to 0.19–0.49 (hierarchical).
- **Parameter intervals**: synthetic coverage in §4 and §4.1 (fig. 8b): naive intervals
  0–18 %; cluster-robust 7–99 %; with initial-state uncertainty 11–100 %, still well below
  nominal for log D and log r. Future-parameter intervals of the hierarchical predictor
  cover the held-out experiment's own future fit in 85 % (log c, log ℓ) and 91–95 %
  (log K) of origins.
- **The correction does not hide parameter failure here**: no correction was trained on
  top of the adaptive method (pre-registered condition not met), and the Phase 9 nested
  method uses fixed parameters, as its report now states.

## 8. Limitations

- Track A only, 8 experiments; between-experiment statistics rest on 7 training
  experiments per fold.
- The forward model is fixed: constant-coefficient Fisher–KPP with an open padded edge.
  Drift of the fitted parameters is evidence of model discrepancy (e.g. density-dependent
  motility, contact inhibition, time-varying proliferation), which Phase 10 documents but
  does not model. A time-varying or density-dependent model would be a new physical
  model and needs its own pre-registration.
- Initial-state error dominates parameter error; better state estimation (or estimating
  the initial state jointly) is the most direct route to better D and r.
- The cluster-robust covariance with 10 × 10 tiles is conservative on the bootstrap
  check (robust SD 1.4–5× the block-bootstrap SD); the bootstrap covered two experiments.
- Coverage figures from 4 seeds per cell (exact-state, geometry cases) are coarse.
- The Phase 7/9 comparison rows come from artifacts computed with the previous step
  rule (≤ 0.3 % difference, §3).

## 9. Reproducing

```bash
pip install -e ".[app]"
python scripts/download_datasets.py mdck
pytest tests/test_numerics_fkpp.py tests/test_param_estimation.py
# synthetic benchmark (2 shards, ~14 min each on 2 cores) and A1 check
PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part main --shard 0/2
PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part main --shard 1/2
PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part ic --shard 0/1
# real-data identifiability (~25 min)
for p in windows loo_fits bootstrap profiles; do
  PYTHONPATH=src python scripts/phase10_identifiability.py --part $p; done
# leave-one-out (~2 h per process on 2 cores with the other running)
PYTHONPATH=src python scripts/phase10_loo.py --part main --settings rand10 full rand02 rows10
PYTHONPATH=src python scripts/phase10_loo.py --part main \
    --settings rand10_noisy rand10_hourly rand30_hourly
# tables and figures
PYTHONPATH=src python scripts/phase10_summary.py all
PYTHONPATH=src python scripts/phase10_figures.py
```

The Streamlit app (`streamlit run app/streamlit_app.py`) runs on the fixed solver;
`tests/test_app.py` passes.

## Figures

All in `reports/figures/phase10/` (made by `scripts/phase10_figures.py`).

1. `fig1_synthetic_recovery.png` — estimated vs true log D, log r, log K, log c, log ℓ
   (540 main + 24 exact-state fits; truth jittered); f: RMSE by observation pattern.
2. `fig2_correlations.png` — robust posterior correlation of (log D, log r) and
   (log c, log ℓ), synthetic (540) and real (72 windows).
3. `fig3_information_spectrum.png` — prior-whitened robust information eigenvalues of
   growing real windows (8 experiments) and mean |loadings| of the eigenvectors in
   (log c, log ℓ, log K) for window 0–76.
4. `fig4_parameter_trajectories.png` — sliding-window estimates ± robust SD, 8 real
   experiments: the posterior trajectories over time.
5. `fig5_profiles.png` — robust-adjusted profile likelihoods over each front coordinate,
   windows 0–24 and 0–76; dashed line 1.92 (95 %). Flat plateaus in c are refits pinned
   at a bound; experiment 1 in a is a refit failure left of the estimate.
6. `fig6_fields.png` — observed vs forecast fields, experiment 3, full observations,
   origin 8 h, +8 h and +16 h, from the recorded frame with the parameters each method
   chose; right: difference (≤ ~150 cells mm⁻², concentrated at the front).
7. `fig7_error_by_horizon.png` — leave-one-out RMSE by horizon in four settings; the
   population-future curve lies under the hierarchical one. Steps at 9.3, 13.3 and 17.3 h
   are where origins drop out of the average (later origins have shorter horizons).
8. `fig8_coverage.png` — a: forecast pixel coverage by horizon, rand10 (steps as in
   fig. 7); b: synthetic parameter-interval coverage, independent-pixel vs
   cluster-robust.
