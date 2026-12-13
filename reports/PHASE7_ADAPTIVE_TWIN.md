# Phase 7: an adaptive twin under limited observations (Track A, MDCK)

Branch `research/phase-7-adaptive-twin`, based on `research/phase-6-reproducibility` at
`367136072564084c9fb4ecb725b1a359e3f76f43` (PR #15). Status date 2026-12-13.

MDCK is an in-vitro epithelial barrier assay. Nothing here concerns cancer, patients or
clinical validation, and nothing here describes a live connection to an experiment. All
"observations" are simulated from recorded frames. Tracks B and C are unchanged.

## 1. Research question and hypotheses

Can a carefully designed adaptive digital twin forecast better than the offline Fisher–KPP
model when observations are sparse, noisy or incomplete?

With full frames, Phases 2–3 found no benefit from sequential assimilation. The obvious
reason is that the state at the forecast origin is then observed almost exactly, so there
is nothing for a filter to add. Phase 7 therefore simulates incomplete measurements and
tests four hypotheses:

- **H1 (state memory).** Assimilating past sparse observations through the Fisher–KPP model
  gives a better origin state, and better forecasts, than a reconstruction from the current
  observations alone.
- **H2 (dynamic discrepancy).** Representing model discrepancy as an evolving latent state
  (AR(1) coefficients on a training basis) improves on a state-only twin.
- **H3 (gated parameters).** Updating only parameters that the training experiments show to
  be identifiable and stable helps; updating all of them does not.
- **H4 (cadence).** At equal observation budget, dense snapshots and frequent sparse ones
  differ.

The pre-registered primary candidate combines H1–H3 (`kf_disc_gated`). The pre-registered
strongest baseline is offline Fisher–KPP from the same observations with the nested
discrepancy correction (`offline_static_corrected`).

## 2. Stage A: repository state and baseline verification

**Repository state.**
- PRs #10–#15 are open and unmerged.
- The remote `research/phase-6-reproducibility` tip equals the reference SHA `3671360`.
- All worktrees were clean, and `research/phase-7-adaptive-twin` did not exist.
- An unrelated historical branch, `research/phase-7-open-items` (first specification,
  already in `main`), was left untouched.

**Baseline reproduced from scratch at `3671360`.**
- Command: `python scripts/evaluate_discrepancy.py --out /tmp/p7_baseline_disc.json`, no
  cache, 237 s.
- Offline Fisher–KPP: 325.7. Offline + nested correction: 310.1.
- All eight per-experiment values match `reports/PHASE2_EVALUATION.md`, e.g. experiment 1:
  353.1 → 330.5.
- Kept as `reports/experiments/phase7/baseline_reproduction.json`.

**Technical assessment before implementation.**
- **What exists.** Track A has:
  - a padded finite-difference Fisher–KPP solver;
  - per-experiment least-squares fits;
  - a POD-EnKF twin (frame insertion or hybrid state update) with a future-access guard;
  - nested cross-fitted ridge correction;
  - experiment-level conformal calibration;
  - a PI-DeepONet that fails held-out checks (Phase 5).

  Every Track A protocol-v2 number is reproducible from committed configurations and the
  Zenodo data (`docs/REPRODUCIBILITY.md`). Two exceptions are recorded there: Phase 3
  diagnostics whose run commit was not stored, and operator checkpoints, which must be
  retrained.
- **Strongest baseline.** Offline Fisher–KPP + nested geometry-conditioned correction, 310.1.
- **Bottleneck.** Model misspecification with window-dependent parameters (Phase 3: D and r
  drift with the observation window; r and K drift to follow the misfit). In addition, with
  full frames the origin state is already known, so a filter can only add parameter learning,
  which those diagnostics argue against.
- **What to test first.** H1 is the hypothesis worth testing first. It is the only
  mechanism by which a twin can add information the offline model lacks, and it needs no
  parameter learning.

## 3. Formulation (`src/digital_twin/limited_obs.py`)

**Measurement process.**
- y_k = d_k[idx_k] + ε_k, where d_k is the 50 × 50 frame (hidden truth) and
  ε_k ~ N(0, σ_add²).
- Random masks are redrawn at every observation time. The structured setting uses fixed
  sensor rows (rows 5, 15, …, 45).
- Masks and noise come from `default_rng([seed, experiment, frame, tag])`. They do not
  depend on the data, so every method sees identical observations.
- The recorded frames themselves carry measurement noise (σ̂ ≈ 141 cells mm⁻², the
  training estimate). The scored "truth" is the recorded frame, as in Phases 1–6.

**Prior (climatology).** Built from training experiments only:
- m_t: the mean of training frame t;
- Φ: an orthonormal basis of rank 20 for the deviations d_j[t] − m_t (rank as
  `configs/mdck.yaml`, not re-chosen);
- λ: coefficient variances;
- s: per-pixel variance outside span(Φ).

**Static reconstruction** (memoryless). The exact Bayesian posterior of the field at time t
given only that time's observations:
- prior N(m_t, Φ diag(λ) Φᵀ + diag(s));
- noise variance σ̂² + σ_add²;
- computed with the Woodbury identity.

This is the state estimate behind persistence, `offline_static` and
`offline_static_corrected`.

**Reduced-rank Kalman twin.**
- State: x = [u (full field), c (m = 3 discrepancy coefficients), φ_open (open
  log-parameters)].
- Mean dynamics: u_{k+1} = F(u_k; φ) + Φ_d c_k and c_{k+1} = μ_c + ρ ⊙ (c_k − μ_c). F is one
  20-min Fisher–KPP step (identity in the ablation).
- Covariance: P = L Ω Lᵀ + diag(d), with a low-rank part over (POD coefficients, c, φ_open)
  and a diagonal part for the field outside span(Φ). The diagonal part is capped at s.
- Error dynamics: a persistence tangent for the field, plus the known couplings
  e_a ← e_a + Φᵀ Φ_d e_c + Φᵀ (∂F/∂φ) e_φ. Over one frame F is close to the identity:
  diffusion moves about √(2·D·Δt) ≈ 30 µm against a grid spacing of 88 µm.
- Analysis: the mean update is the exact Kalman update for this covariance (tested against
  dense linear algebra). The covariance update is exact in the low-rank block and per-pixel
  in the diagonal block, and both stay positive semidefinite.
- Process noise and discrepancy model come from cross-fitted one-step residuals of the
  training experiments, d_j[k+1] − F(d_j[k]):
  - parameters from fits that exclude both the held-out experiment and j;
  - Q_a and q_u: second moments of the residuals in and outside span(Φ);
  - Φ_d: the three leading uncentred residual directions;
  - μ_c, ρ: AR(1) mean and lag-1 coefficient of their coefficients;
  - Q_c = (1 − ρ²) var(c).

  Residuals include observation noise in two frames, so Q is an upper bound. That is
  intended to be conservative, and was not tuned.

**Parameter gate** (`parameter_gate`). It uses the Phase 3 per-experiment identifiability
record, restricted to each fold's training experiments; each entry uses only its own
experiment. A parameter opens only if both hold:
- the median |φ(24 frames) − φ(76 frames)| is below 0.5 × the between-experiment SD;
- the median Cramér–Rao SD at 24 frames, scaled to the setting's observation count and
  noise, is below 0.5 × that SD.

**Variants.**

| Name | Dynamics | Process noise | Discrepancy state | Parameters | Role |
|---|---|---|---|---|---|
| `kf_identity` | identity | yes | no | fixed | temporal pooling without physics |
| `kf_noQ` | Fisher–KPP | no | no | fixed | analogue of the existing state-only EnKF |
| `kf_state` | Fisher–KPP | yes | no | fixed | H1 |
| `kf_disc` | Fisher–KPP | yes | yes | fixed | H2 |
| `kf_disc_gated` | Fisher–KPP | yes | yes | gate-selected | **primary candidate** (H1–H3) |
| `kf_disc_allparams` | Fisher–KPP | yes | yes | all three | analogue of the state + parameter EnKF |

## 4. Data flow and leakage controls

1. **Training-only quantities.** Everything an estimator of held-out experiment k uses is
   built from the other seven experiments. That covers parameter prior and SD, noise level,
   climatology, process noise, discrepancy basis and AR(1) model, the gate, and the
   correction's residual blocks. The `Fold` class in `scripts/phase7_limited_obs.py`
   constructs it from `exclude = {k}`.
2. **Revealed observations only.** Experiment k reaches an estimator only through
   `ObservationStream`. It reveals simulated observations in chronological order, raises
   `FutureAccessError` for unrevealed frames, and never exposes a full frame. Full frames
   are used only by the scoring code after a forecast is made.
3. **Tests** (`tests/test_limited_obs.py`, 16):
   - the twin requests observations 0…origin, in order;
   - perturbing frames after the origin leaves the forecast bit-identical;
   - masks do not depend on data values, and masks and noise are seeded;
   - static reconstruction and the Kalman mean update equal dense Bayes and Kalman algebra;
   - covariances stay symmetric and positive semidefinite, with finite, non-negative
     forecasts;
   - AR(1) mean reversion is exact, and the AR coefficient is recovered on synthetic data;
   - parameter bounds and frozen parameters hold, and the gate ignores non-training
     experiments;
   - climatology depends only on the experiments it is given.

   The definitive run also asserts that no twin read beyond its last origin.
4. **Corrected baseline.** It is fitted with the protocol-v2 nested machinery
   (`digital_twin.nested`) on residuals of the same sparse-observation pipeline applied to
   training experiments (cross-fitted). Its selection never sees the held-out experiment.

## 5. Protocol and pre-registration

- **Pre-registration.** Configuration `configs/phase7_limited_obs.yaml`. It was committed
  at `3faec82` together with the code and tests, before any Phase 7 computation on
  held-out data. It fixes:
  - the seven settings;
  - seeds 0–2 (the full setting is deterministic and uses seed 0);
  - basis ranks, gate rule and method list;
  - the primary candidate, the strongest baseline and the promotion rule. The candidate is
    promoted for a setting only if its eight-experiment mean is lower, it is lower in ≥ 6/8
    experiments, and it is lower for every seed.
- **Evaluation protocol** (`configs/track_a_protocol.yaml`):
  - leave one experiment out;
  - origins 6, 12, 24, 36, 48;
  - primary metric = mean over origins of the mean RMSE over horizons to frame 76;
  - experiments weighted equally;
  - seeds averaged within an experiment.

| Setting | Observations | Budget (pixels per hour) |
|---|---|---:|
| `full` | every pixel, every 20 min | 7 500 |
| `rand30_hourly` | random 30 %, hourly | 750 |
| `rand10` | random 10 %, every 20 min | 750 |
| `rand10_hourly` | random 10 %, hourly | 250 |
| `rand10_noisy` | random 10 %, every 20 min, + N(0, 300²) | 750 |
| `rows10` | fixed rows 5, 15, …, 45 (10 %), every 20 min | 750 |
| `rand02` | random 2 %, every 20 min | 150 |

- **Pilot.** One fold (experiment 1, `rand10`, seed 0) was run once at `3faec82`, to check
  that the code runs (5 s). Its numbers were seen. No configuration or code changed between
  the pilot and the definitive run, which re-ran that fold.
- **Gate outcome**, computed before the definitive run, from training data only
  (`phase7/gate.json`): closed for all three parameters in all 8 folds and 7 settings.
  - The medians of the training experiments' window drift (D 0.25, r 0.37, K 0.06 log
    units) exceed half the between-experiment SD (about 0.09, 0.06, 0.035).
  - The information criterion alone would have opened all three (scaled Cramér–Rao SD
    0.0008–0.054).
  - So `kf_disc_gated` is identical to `kf_disc` everywhere. H3 reduces to "gate closed vs
    all open".

## 6. Results (`reports/experiments/phase7/tables.md`)

Primary RMSE in cells mm⁻², mean over the 8 held-out experiments; ± is the SD over the three
mask/noise seeds of the eight-experiment mean. "vs baseline" is the difference from
`offline_static_corrected` in the same setting, with the count of experiments where the
method is better/worse.

| Setting | Persistence | Offline (static) | **Offline + correction (baseline)** | `kf_noQ` | `kf_state` | `kf_disc` = `kf_disc_gated` | `kf_disc_allparams` |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 642.0 | 370.0 | **348.0** | 368.7 (1/7) | 330.6 (6/2) | 381.9 (3/5) | 382.0 (4/4) |
| rand30_hourly | 654.7 | 428.6 | **379.2 ± 2.8** | 447.4 (0/8) | 393.7 ± 3.8 (1/7) | 421.5 ± 5.9 (1/7) | 449.1 (2/6) |
| rand10 | 661.2 | 459.0 | **399.4 ± 0.9** | 460.7 (1/7) | 410.1 ± 0.9 (2/6) | 440.1 ± 3.5 (3/5) | 494.3 (1/7) |
| rand10_hourly | 661.2 | 459.0 | **399.4 ± 0.9** | 510.2 (0/8) | 451.3 ± 4.3 (0/8) | 471.9 ± 3.0 (0/8) | 494.9 (1/7) |
| rand10_noisy | 660.2 | 490.0 | **420.6 ± 4.4** | 582.0 (0/8) | 513.8 ± 14.0 (0/8) | 537.2 ± 16.4 (0/8) | 598.8 (1/7) |
| rows10 | 671.2 | 476.5 | **419.5** | 663.2 (0/8) | 582.8 (0/8) | 602.2 (0/8) | 623.4 (0/8) |
| rand02 | 671.8 | 508.4 | **434.9 ± 8.5** | 571.4 (0/8) | 505.6 ± 9.4 (0/8) | 525.4 ± 11.6 (0/8) | 549.6 (0/8) |

Full-frame references (same protocol):

| Method | Primary RMSE |
|---|---:|
| Offline from the raw frame | 325.7 |
| Offline from the raw frame + correction (Phase 2) | 310.1 |
| Reference insertion twin (Phase 3) | 355.3 ± 2.1 |
| Improved twin (Phase 3) | 335.2 ± 8.8 |
| State + parameter EnKF (Phase 3) | 486.0 |
| State-only EnKF (Phase 3) | 610.9 |

Figure: `reports/figures/phase7_limited_obs.png`. Panel b averages over origins, so
horizons beyond 16 h come only from origins 6 and 12.

### 6.1 Pre-registered decision

**The primary candidate is not promoted in any setting.** It fails all three criteria
everywhere; it is better in at most 3 of 8 experiments. Phase 7's adaptive twin does not
provide a reproducible forecasting advantage over the strongest baseline.

### 6.2 What the twin does provide: state reconstruction (H1, partly supported)

RMSE of the state estimate at the forecast origin, against the recorded frame (mean over
experiments, origins, seeds):

| Setting | Static reconstruction | `kf_state` | `kf_state` 90 % coverage |
|---|---:|---:|---:|
| full | 93.3 | 42.0 | 0.999 |
| rand30_hourly | 286.7 | 207.7 (−28 %) | 0.937 |
| rand10 | 329.4 | 227.9 (−31 %) | 0.925 |
| rand10_hourly | 329.4 | 270.0 (−18 %) | 0.891 |
| rand10_noisy | 341.4 | 267.3 (−22 %) | 0.885 |
| rand02 | 378.3 | 294.3 (−22 %) | 0.872 |
| rows10 | 349.8 | 350.8 (0 %) | 0.829 |

- **Reconstruction.** With randomly placed sparse observations, assimilating the history
  through Fisher–KPP reconstructs the current field 18–31 % more accurately than the
  memoryless reconstruction. Its pointwise 90 % intervals cover 87–94 % of pixels.
- **Fixed rows.** It brings nothing: pixels between the rows are never observed, and the
  low-rank basis carries the information only weakly.
- **Physics matters.** Temporal pooling without physics (`kf_identity`) also reconstructs
  better than the static method (`rand10`: 279.6 vs 329.4), but less well than with
  Fisher–KPP dynamics (227.9). Its forecasts are persistence forecasts (684.6).
- **Short-horizon forecasts.** The better origin state carries into forecasts:

| Horizon (`rand10`) | `kf_state` | Baseline |
|---|---:|---:|
| ≤ 1 h | 248 | 312 |
| 1–2 h | 267 | 314 |
| 2–4 h | 291 | 326 |
| 4–8 h | 336 | 358 |
| 8–12 h | 398 | 404 |
| 12–16 h | 495 | 453 |
| 16–24 h | 704 | 539 |

  `rand30_hourly` shows the same pattern.
- **Where it loses.** The twin's uncorrected forecasts lose beyond about 12 h, where the
  baseline's discrepancy correction removes the growing growth bias (Phase 4).
- **Full frames.** `kf_state` (330.6) beats the static-reconstruction pipelines and its
  corrected version (348.0, 6/8 experiments). It does not beat the raw frame with the
  correction (310.1).
  - The static Bayesian reconstruction shrinks a fully observed frame towards climatology,
    which costs 44 (370.0 vs 325.7).
  - σ̂ is a deliberate upper bound (`metrics.noise_sd_estimate`), so the prior is trusted
    too much there.
- **By experiment.** In `rand10`, `kf_state` beats the baseline in circular experiments 1
  and 5 and is within 10 in experiments 2 and 6. It loses in all four triangular
  experiments, by 6–55, where the correction is largest.

### 6.3 Dynamic discrepancy (H2): rejected

`kf_disc` is worse than `kf_state` in every setting: by 51 (full), 30 (`rand10`) and 28
(`rand30_hourly`).

- The loss comes entirely from long horizons: 704 vs 449 at 16–24 h with full frames.
- At the origin, the two reconstruct equally well (42.0 vs 42.4).
- **Mechanism.** The leading discrepancy mode is very persistent (ρ ≈ 0.94) with a large
  mean. The discrepancy basis and its AR(1) model were estimated from one-step residuals
  started on observed frames. In a free forecast the correction is added at every step and
  accumulates: it over-corrects the growth bias, instead of matching the horizon-dependent
  bias that the static correction learns directly.
- **Conclusion.** A one-step discrepancy model is not a forecast-horizon discrepancy model.
- **Caveat.** The variant tested is the single pre-registered one (3 modes, AR(1)). Other
  forms (horizon-trained bases, smaller ρ) were not tried.

### 6.4 Parameter updates (H3)

- **Gate.** Closed everywhere, for a reason fixed in advance from training data: window
  drift exceeds half the population spread.
- **Updating all three parameters** (`kf_disc_allparams`) is worse than keeping them fixed
  in every sparse setting:
  - by 23–62 in the random settings (`rand10` 494.3 vs 440.1), and by 21 with fixed rows;
  - with the largest seed variability (seed SD up to 22).
- **Drift.** In `rand10`, the updated r drifts by 1.6 prior SDs on average (the same sign
  in most folds). This reproduces the Phase 3 finding with a different filter and with
  sparse data.

### 6.5 Uncertainty and filter consistency

| Setting | `kf_state` forecast coverage (nominal 0.90) | Spread–error correlation | Median NIS |
|---|---:|---:|---:|
| full | 0.86 | 0.48 | 0.25 |
| rand10 | 0.77 | 0.32 | 0.65 |
| rand30_hourly | 0.79 | 0.35 | 0.68 |
| rand10_hourly | 0.74 | 0.27 | 0.86 |
| rand10_noisy | 0.68 | 0.14 | 1.03 |
| rows10 | 0.65 | 0.20 | 0.28 |
| rand02 | 0.69 | 0.19 | 0.91 |

- **Forecast intervals are too narrow.** Coverage is below nominal in every setting,
  increasingly so with fewer or noisier observations.
- **Spread tracks error only partly.** The pixel-wise correlation between predicted SD and
  absolute error is 0.14–0.48.
- **Analyses are consistent or conservative.** Median NIS is 0.25–1.03; mean NIS exceeds 1
  only slightly, in `rand10_hourly` (1.07), `rand10_noisy` (1.08) and `rand02` (1.20). So the under-coverage arises in the forecast. The persistence tangent model and
  the training-estimated Q do not capture the growth of misfit with horizon, which is
  again the bias the correction removes.
- **Without process noise** (`kf_noQ`) the filter is overconfident: median NIS 1.3–3.0,
  forecast coverage 0.50–0.59. It is 38–80 worse than `kf_state` in every setting,
  reproducing the Phase 3 collapse of the state-only EnKF.
- **Numerics.**
  - Every covariance stayed positive semidefinite in all 912 twin runs (6 variants × 152). The minimum eigenvalue of Ω is 4.3 × 10² for `kf_noQ` and 2.2 × 10⁴ or more
    for the other fixed-parameter variants. It is 1.6 × 10⁻⁴ for the all-parameter variant,
    whose parameter block is small, and stays positive.
  - All forecasts are finite and non-negative.

### 6.6 Observation budget (H4)

| Comparison | Baseline | `kf_state` |
|---|---:|---:|
| Same 750 px/h: 30 % hourly vs 10 % every 20 min | 379.2 vs 399.4 | 393.7 vs 410.1 |
| One third of the budget: `rand10_hourly` vs `rand10` | 399.4 vs 399.4 | 451.3 vs 410.1 |
| Fixed rows vs random pixels at the same budget | 419.5 vs 399.4 | 582.8 vs 410.1 |

- **Equal budget.** Denser hourly snapshots beat sparser 20-min ones for both methods, by
  16–20.
- **One third of the budget.** The baseline is unaffected, because it uses only the origin
  observation, and the origin frames get identical masks. The twin loses 41: it is the only
  method that uses the intermediate observations.
- **Fixed rows.** Structured fixed rows are worse than random pixels for every method.
- No observation scheduler was run in this phase (§10).

## 7. Comparison with the strongest existing baseline

Under every limited-observation setting, the best forecaster is still offline Fisher–KPP
plus nested correction, now from the static reconstruction: 379–435 depending on the
setting. With full frames, the raw-frame version stays best at 310.1.

The best twin variant, `kf_state`:
- comes within 11–15 of the baseline at 750 px/h of random pixels, and is ahead in 1–2 of 8
  experiments;
- is ahead at horizons up to 12 h (by 5–64 cells mm⁻² in `rand10`, 3–49 in
  `rand30_hourly`);
- is behind at longer horizons.

That `kf_state` does best is an observation from an ablation, not a pre-registered claim.
It may not be presented as a confirmed improvement.

## 8. Ablations and sensitivity

All are in the tables above and in `phase7/tables.md`:
- dynamics: identity vs Fisher–KPP;
- process noise: on vs off;
- discrepancy state: on vs off;
- parameters: closed vs all open;
- seven observation settings;
- three mask/noise seeds. The seed SD of the eight-experiment mean is 0.9–22 cells mm⁻²,
  far smaller than the SD over experiments (24–123).

## 9. Runtime and cost

2-core Intel Xeon at 2.1 GHz, no GPU.

| Run | Time |
|---|---|
| Fold set-up (climatology, cross-fitted residuals, process models) | a few seconds per fold |
| One twin run, per held-out experiment (5 origins) | 0.13–0.35 s; up to 1.2 s with full frames |
| Static reconstruction + offline forecast | 0.08–0.27 s |
| Nested correction, per fold, including all training residual blocks | 20–77 s |
| Definitive main run (152 fold × setting × seed combinations, all variants) | 489 s |
| Corrected baseline (152 nested folds) | 3 552 s |
| Gate | 13 s |

## 10. Not implemented, and why

- **Observation scheduling.** Not revisited. The pre-registered candidate failed Gate C, and
  the specification asks for a scheduler only on top of a validated twin. A new scheduler
  would need its own pre-registration; repeating the Phase 2-era information-based
  experiment unchanged would not be new.
- **Twin + correction** (`kf_state` with the nested correction). The comparison above
  suggests that their strengths are complementary: short horizons for the twin, long ones for
  the correction. That suggestion was made after seeing test results. Running it now on the
  same eight experiments would be a post-hoc search, so it is left as the next
  pre-registered test (§12).
- **Streamlit app.** Unchanged. The app is a retrospective replay monitor. The specification
  allows updates only for validated capabilities, and no Phase 7 forecaster passed
  validation.
- **PI-DeepONet (Stage D).** Reviewed, not changed.
  - The original repository is still at `d89460f5` and has no licence file. Its data files
    are byte-identical to the Zenodo release.
  - Its only correct, reusable piece is a generic MLP, which the current code already has.
  - Nothing was copied (`CODE_PROVENANCE.md`).
  - Phase 5's open problems (gradient balance, branch encoding, r sensitivity) remain. They
    are not needed for the Phase 7 question and would confound it.
- **Tracks B and C.** No changes and no new experiments; no bug or misleading statement was
  found that needed fixing.

## 11. Limitations

- **Small sample.** Eight experiments from one cell line and one lab; comparisons are
  descriptive.
- **Simulated measurements.** Sparse observations are simulated from recorded frames, which
  carry their own noise. The scored "truth" is that noisy frame, not a latent density.
- **No tuning.** The twin's Q, s and basis rank were estimated or carried over, not tuned. A
  tuned twin might do better, but tuning would need inner-fold selection, which this phase
  did not pre-register.
- **Covariance approximations.** The persistence tangent and the per-pixel diagonal update
  are approximations. They are tested to keep the covariance PSD and the mean update exact.
- **Gate inputs.** The gate reuses Phase 3 identifiability results, from full frames with
  their own noise estimate, scaled to sparse settings by observation count.
- **Fixed-row pattern.** One row spacing and offset; the conclusion about structured masks
  is limited to that layout.

## 12. What is and is not established

Established, on 8 held-out MDCK experiments with simulated sparse observations:
1. A reduced-rank Kalman twin with Fisher–KPP dynamics and training-estimated process noise
   reconstructs the current field 18–31 % more accurately than a memoryless Bayesian
   reconstruction when random pixels are observed. It gives the better forecasts up to about
   8 h ahead.
2. It does not beat the offline model with the nested discrepancy correction on the
   protocol's primary metric in any setting. The pre-registered candidate is not promoted.
3. The pre-registered dynamic-discrepancy state makes long-horizon forecasts worse.
   Parameter updates make forecasts worse; the identifiability gate keeps them closed.
4. Without process noise the filter is overconfident, and forecast intervals of all twin
   variants under-cover.

Not established:
- any benefit of the twin with real sparse measurements;
- any benefit outside MDCK;
- any clinical or live-experiment capability;
- any benefit of the twin combined with the correction (untested);
- any observation-scheduling gain.

**Next scientifically justified step.** Pre-register `kf_state` + nested correction, with
the correction trained on the twin's own cross-fitted forecasts, as a single confirmatory
hypothesis. Ideally test it on data not used here: further MDCK experiments of the same
assay, or a held-back acquisition. Fix its interval calibration in the same plan
(experiment-level conformal; supported level ≤ 0.875 with seven calibration experiments).

## 13. Reproduce

```bash
export PYTHONPATH=src
python scripts/evaluate_discrepancy.py --out reports/experiments/phase7/baseline_reproduction.json  # 237 s
python scripts/phase7_limited_obs.py --part gate                                   # 13 s
python scripts/phase7_limited_obs.py --part main                                   # 489 s
python scripts/phase7_limited_obs.py --part corrected --cache-dir ~/.cache/adt_phase7   # 3 552 s
python scripts/phase7_limited_obs.py --part summary
python scripts/phase7_figures.py
pytest -q && ruff check .
```

| Item | Value |
|---|---|
| Definitive runs | commit `3faec82` (exit 0); outputs in `reports/experiments/phase7/{gate.json, fits.json, main/, corrected/}`. The per-fold JSON files were afterwards gzip-compressed losslessly (`*.json.gz`; tables regenerated byte-identical). The summary, figure and documentation were added in later commits and change no computation |
| Data | MDCK `U_total_1..8.mat`, SHA-256 in `data/manifests/checksums.json` |
| Configuration | `configs/phase7_limited_obs.yaml`, `configs/track_a_protocol.yaml`, `configs/mdck.yaml` |
| Seeds | masks and noise 0–2; correction pixel sampling 0 (protocol) |
| Software | Python 3.13.18, JAX 0.12.1, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5 |
