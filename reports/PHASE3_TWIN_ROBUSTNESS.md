# Phase 3: Digital Twin and EnKF robustness (Track A, MDCK)

Starting point: `research/phase-2-evaluation-framework` at `69e1df2`, verified identical
locally and on `origin`. PR #10 (Phase 1) and PR #11 (Phase 2) are open and unmerged.
Branch: `research/phase-3-twin-robustness`; PR base: `research/phase-2-evaluation-framework`.
Baseline before any change: `pytest -q` 76 passed, `ruff check .` clean.

MDCK barrier assays are in-vitro epithelial experiments, not cancer or clinical data.

## 1. Implemented state-space model

Notation: N members, q POD modes, a 50 × 50 field u, observed frame y_k every 20 min.

| Element | Implementation (`src/digital_twin/twin.py`, `assimilation.py`) |
|---|---|
| State | z = [a₁…a_q, log D, log r, log K] per member (q = 20, so dim 23). A full member field uᵢ is also kept, so the forecast is not truncated to the POD span |
| POD | ū and orthonormal modes Φ (2500 × q) from the training experiments' frames (fold-specific); a = Φᵀ(u − ū) |
| Model transition | uᵢ ← M(uᵢ; exp φᵢ): explicit Euler Fisher–KPP on a padded domain (`fisher_kpp.make_simulator`), deterministic. Parameters: φᵢ ← φᵢ + ηᵢ, ηᵢ ~ N(0, j² I) with j = `param_jitter` when parameters are updated |
| Process noise | none on the state. Model error enters only through multiplicative inflation λ of the forecast anomalies (z and predicted observations) at analysis time |
| Observation operator | H(u) = Φᵀ(u − ū): the POD coefficients of the observed frame, with the same projection applied to members, so H is consistent with the state representation |
| Observation noise | R = σ² I_q. σ is estimated per fold from second temporal differences of the training experiments (`metrics.noise_sd_estimate`, 141 cells mm⁻²). White pixel noise stays white under the orthonormal projection |
| Initial ensemble | a from the first frame (no state perturbation); φᵢ ~ N(φ̄, diag(s²)), φ̄ = mean of training-experiment fits, s = [0.5, 0.5, 0.3] |
| Analysis | stochastic EnKF with perturbed observations, ensemble space (Woodbury): zᵢᵃ = zᵢᶠ + Z′Sᵀ(I + SSᵀ)⁻¹(y + εᵢ − Hzᵢᶠ)/σ√(N−1), with Z′ and S the inflated state anomalies and whitened observation anomalies. State and parameters are updated jointly through their sample cross-covariance |
| "Twin" (frame insertion) | after the joint analysis the observed frame replaces every member's field; only the parameter part of the analysis is kept. Forecast spread then comes from parameter spread alone |
| State + parameter EnKF ("hybrid") | the state analysis is applied to the fields, plus a scalar Kalman update of the component outside the POD span |
| Parameter constraints | positivity through the log transform; `to_physical` exponentiates before every use. There are no upper bounds, while the explicit scheme is only stable for D ≤ 2×10⁴ µm² h⁻¹ and r ≤ 2 h⁻¹ |

Checks of the implementation against this formulation:

- **Log transform.** It is applied consistently: the fits, the prior, the filter and the
  simulator all use φ = log θ, and `to_physical` is the only inverse
  (`tests/test_physics.py`).
- **Covariance stability.** The analysis never forms an m × m covariance. When the POD dimension
  is at most N it solves (I + SᵀS); otherwise it uses the Woodbury identity. The sample
  parameter covariance was positive definite at every one of the 2 432 recorded analyses
  (smallest eigenvalue 1.05 × 10⁻⁴).
- **Stability bounds.** No member ever left the scheme's stability region in the recorded runs:
  D ≤ 1.0 × 10⁴, r ≤ 0.89. The missing bounds are therefore a latent risk, not an active failure.
  This phase adds an optional projection (`TwinConfig.param_bounds`, default off) and a
  diagnostic that counts excursions; it does not enable the projection, because nothing it
  would fix was observed.
- **Test for update masks.** Added: `tests/test_assimilation.py::test_update_mask_freezes_selected_parameters`.

## 2. Diagnostics over time (`scripts/twin_diagnostics.py`)

Every analysis now records (`DigitalTwin._diagnose`, enabled by `TwinConfig.record`):

- **innovation consistency:** normalised innovation squared NIS = d̄ᵀ(P_yy + R)⁻¹d̄ / q;
- **error scales:** innovation and predicted-spread size;
- **parameter behaviour:** means, forecast and analysis spreads, increments, correlations, the
  raw (unprojected) range, and covariance eigenvalues with a positive-definiteness check;
- **ensemble collapse:** the effective rank of the state anomalies;
- **one-step forecast:** error and spread.

Each of the 8 experiments is run under its leave-one-out fold twice:

- on real data;
- on synthetic data the model represents exactly: Fisher–KPP from the real first frame
  with the experiment's own full-window fit as the truth, plus white noise at σ.

Medians over the 8 experiments:

| Data / method | Median NIS | 90th pct NIS | Innovation / σ | Predicted spread / σ | \|final error\| / final SD: D, r, K |
|---|---:|---:|---:|---:|---|
| real, twin (insertion) | 1.9 | 3.1 | 1.41 | 0.20 | 2.2, 4.1, 9.9 |
| synthetic, twin | 1.5 | 2.3 | 1.28 | 0.19 | 2.1, 0.7, 0.5 |
| real, state + parameter EnKF | 57.7 | 90.4 | 7.75 | 0.35 | 6.5, 23.8, 15.4 |
| synthetic, state + parameter EnKF | 17.9 | 30.2 | 4.35 | 0.36 | 1.8, 5.4, 0.9 |

Final log-parameter error, |twin estimate − experiment's own full-window fit|, median:

| Data / method | D | r | K |
|---|---:|---:|---:|
| prior mean (no assimilation) | 0.11 | 0.09 | 0.07 |
| real, twin | 0.83 | 0.23 | 0.18 |
| synthetic, twin | 0.47 | 0.04 | 0.008 |
| real, state + parameter EnKF | 0.50 | 0.53 | 0.28 |
| synthetic, state + parameter EnKF | 0.16 | 0.13 | 0.02 |

Figure: `reports/figures/phase3_twin_diagnostics.png`.

Failure modes identified:

1. **State + parameter EnKF diverges even when the model is exact.** NIS is 18 on synthetic
   data and 58 on real data. The filter has no state process noise, and 5 % inflation does not
   make up for the state-error growth between frames. The ensemble therefore believes it is
   ~4–8 times more certain than it is, and the analysis pulls the state and parameters too
   hard. This explains its poor forecasts (486 in Phase 2).
2. **D is not learnable from 20-minute insertion updates.** Even on exact synthetic data the
   twin's D wanders about 0.5 log units from the truth, while r and K converge to within 4 %
   and 1 %. Over one frame, diffusion changes the field far less than proliferation does, so
   the cross-covariance between D and the predicted observations is weak and noisy.
3. **Misspecification on real data.**
   - The twin's r and K are well calibrated on synthetic data, with errors of 0.7 and 0.5
     SDs, but on real data they end 4 and 10 SDs from the full-window fit.
   - NIS rises from 1.5 to 1.9, and innovations are 1.4σ against 0.2σ of predicted spread.
   - The filter treats systematic Fisher–KPP misfit as information about the parameters, and
     the parameters track it.
4. **No covariance collapse, loss of positive-definiteness or numerical instability** was
   seen. The state effective rank of the twin is low, 2.4 of 20, by construction: after
   insertion all members share the observed field.

## 3. Identifiability (`scripts/identifiability_analysis.py`)

Fits from frame 0 to frames 1..L (`identifiability.json`, figure
`reports/figures/phase3_identifiability.png`). Medians over the 8 experiments:

| Window L (h) | Jacobian condition number | Cramér–Rao SD of log D, log r, log K | corr(D, r) | corr(D, K) | corr(r, K) |
|---|---:|---|---:|---:|---:|
| 4 | 12.3 | 0.014, 0.009, 0.0014 | −0.55 | 0.33 | −0.51 |
| 8 | 11.8 | 0.007, 0.004, 0.0008 | −0.76 | 0.39 | −0.54 |
| 12 | 11.6 | 0.005, 0.003, 0.0006 | −0.83 | 0.41 | −0.55 |
| 16 | 11.3 | 0.004, 0.002, 0.0005 | −0.88 | 0.43 | −0.55 |
| 25.3 | 11.0 | 0.0023, 0.0013, 0.0003 | −0.92 | 0.46 | −0.57 |

- **Local (Fisher information).** All three log-parameters are locally identifiable: the
  Jacobian is well conditioned and the Cramér–Rao SDs are below 0.3 %. These bounds assume
  independent residuals and a correct model, neither of which holds. The weakest direction is
  (0.88, −0.48, 0.06) in (log D, log r, log K): more diffusion traded for less proliferation,
  close to a direction of constant front speed. It is the same in every experiment.
- **Profiles.** Refitting the other two parameters, the cost rises by less than 1 % across a
  span of 0.33 in log D (±18 % in D). For r and K the same 1 % is exceeded within the grid's
  finest step of 0.17. D is the practically weakest parameter. Nominal likelihood-ratio
  intervals (independent errors, n = 190 000 residuals) have zero width on this grid; they
  are meaningless here and are reported only to show why the Cramér–Rao bounds are not usable
  as uncertainty.
- **Across experiments.** The SD of fitted log-parameters across the 8 experiments is 0.17
  (D), 0.12 (r) and 0.07 (K), 50–200 times the Cramér–Rao SDs. The across-experiment
  correlation of (log D, log r) is −0.88, the same trade-off.
- **Window dependence.** With longer windows, the fitted D rises from a median of 847 to
  1284 µm² h⁻¹ and r falls from 0.44 to 0.28 h⁻¹, consistently across experiments. A
  constant-parameter Fisher–KPP model does not describe the whole 25 h. Any sequential
  estimator therefore sees apparently time-varying parameters, which is what the twin's
  parameters do on real data (§2).
- **Synthetic recovery.** With the experiment's own fit as truth and white noise, refits
  recover log D, log r and log K with RMS errors of 0.031, 0.010 and 0.002 from 8 h of data,
  and 0.024, 0.011 and 0.001 from 25 h. That is ~10× the Cramér–Rao bound, mainly from the
  non-negativity clipping of the added noise. Estimation is numerically sound.

**Conclusion.** K and r are practically identifiable from these fields, and D only in
combination with r. The estimated values depend on the observation window, because the model
is misspecified. They are not stable biological constants, and this report does not interpret
them as such.

## 4. Nested search of twin settings (`scripts/twin_nested_search.py`)

### 4.1 Protocol

The candidate settings were fixed in `configs/phase3_twin_search.yaml` before the search was
run (commit `bce51d3`). Each targets one failure mode from §2:

- the update set: r and K only, or no parameter updates;
- R inflated 2, 4 or 8 times, to absorb model error;
- random-walk jitter 0 or 0.003;
- prior SD halved or doubled;
- assimilation every 3 or 6 frames;
- the state + parameter ("hybrid") update;
- inflation 1.0 or 1.1;
- 80 members;
- POD rank 10 or 40.

For each outer fold, i.e. each held-out experiment:

1. **Inner scoring.** Every candidate is scored on the seven training experiments, each held
   out in turn. The twin's prior, POD basis and noise level come from the other six. The
   score is the protocol-v2 primary metric with ensemble seed 0.
2. **Stage 1.** One factor at a time from the reference settings. **Stage 2:** greedy
   addition of other improving factors, kept only on strict improvement, at most three.
3. **Outer scoring.** The selected settings are scored once on the held-out experiment with
   ensemble seeds 0, 1 and 2. That experiment plays no part in the selection.

Inner scores are cached (`twin_search/inner_cache.json`).

Execution notes:

- Folds 1–2 ran at commit `bce51d3`. The run was then stopped, because every twin recompiled
  its simulator.
- Folds 3–8 ran at `1ab5f54`, which caches the compiled ensemble simulator. That commit
  changes no numerical path:
  - four cached inner scores were recomputed bit-for-bit (e.g. 359.535351, 304.804397);
  - the reference twin reproduces Phase 2's `twin_param` exactly, for every fold and seed;
  - so do the state and state + parameter EnKFs.
- Run time: 11 347 s for folds 3–8 (2 CPU cores, shared with the Phase 5 trainings), plus
  2 976 s for folds 1–2.

### 4.2 Selections

| Held-out experiment | Selected | Inner score: reference → selected | Stage-1 runner-up | Hybrid (stage 1) |
|---|---|---:|---|---:|
| 1 | no parameter updates | 350.8 → 322.1 | R × 8 (330.2) | 473.2 |
| 2 | no parameter updates | 354.6 → 323.8 | R × 8 (333.8) | 485.3 |
| 3 | no parameter updates | 349.8 → 326.8 | R × 8 (330.9) | 493.4 |
| 4 | no parameter updates | 356.3 → 326.1 | R × 8 (329.6) | 500.1 |
| 5 | no parameter updates | 347.1 → 321.9 | R × 8 (332.6) | 447.2 |
| 6 | no parameter updates + prior SD × 0.5 | 350.0 → 317.8 | R × 8 (330.6) | 488.1 |
| 7 | no parameter updates | 352.9 → 327.9 | R × 4 (337.8) | 484.1 |
| 8 | no parameter updates | 359.9 → 328.4 | R × 8 (337.2) | 494.5 |

- **The selection is completely stable.** Every fold picks "no parameter updates".
- **The runners-up point the same way.** Each is the next-weakest parameter update (R inflated
  8 or 4 times). Updating only r and K (345–364) and every other factor are worse.
- **Stage 2 changes almost nothing.** Once updates are off, the factors that act on the update
  (R, jitter, inflation) have no effect and tie exactly. The strict-improvement rule rejects
  them. The only accepted addition is a narrower prior in fold 6 (inner gain 0.2).
- **Hybrid is worst.** The state + parameter update is the worst candidate in every fold.

The search therefore does not find a better way to assimilate. It finds that, for these
data, the best twin is one that does not learn its parameters from the stream.

## 5. Comparison of all Track A forecasters (`scripts/phase3_compare.py`)

Protocol v2, 8 outer folds; the full tables are in `reports/experiments/phase3/comparison.md`.
Stochastic methods are seed means; "SD over seeds" is the SD of the eight-fold mean across
seeds.

| Forecaster | Seeds | Primary RMSE | SD over seeds | Δ vs offline | Folds better / worse | MAE | Rel. L2 | Front error (µm) | Raw 90 % coverage | Raw 90 % width |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| persistence | — | 659.6 | — | +333.9 | 0 / 8 | 409.4 | 0.419 | 200.9 | — | — |
| offline Fisher–KPP | — | 325.7 | — | 0 | — | 205.6 | 0.211 | 57.6 | — | — |
| offline + correction | — | 310.1 | — | −15.6 | 8 / 0 | 197.2 | 0.203 | 56.3 | — | — |
| reference twin (Phase 2) | 3 | 355.3 | 2.1 | +29.6 | 1 / 7 | 228.7 | 0.230 | 73.9 | 0.655 | 487 |
| reference twin + correction | 1 | 347.5 | — | +21.8 | 1 / 7 | 225.4 | 0.225 | 71.5 | — | — |
| state EnKF (fixed parameters) | 3 | 610.9 | 47.6 | +285.2 | 0 / 8 | 518.1 | 0.399 | 232.9 | 0.685 | 1559 |
| state + parameter EnKF | 3 | 486.0 | 9.7 | +160.3 | 0 / 8 | 362.1 | 0.313 | 140.4 | 0.507 | 459 |
| improved twin (nested selection) | 3 | 335.2 | 8.8 | +9.5 | 1 / 7 | 222.9 | 0.218 | 57.0 | 0.918 | 1113 |
| improved twin + correction | 1 | 311.6 | — | −14.1 | 8 / 0 | 199.4 | 0.204 | 56.7 | — | — |

Figure: `reports/figures/phase3_comparison.png` (per-experiment values).

- **Improved twin vs reference.** It is better than the Phase 2 twin by 20 cells mm⁻² and
  better in 6 of 8 folds. It is still 9.5 worse than the offline Fisher–KPP model (worse in
  7 of 8 folds).
  - With parameter updates off, it is the offline model run as a 40-member ensemble from
    prior draws, so the remaining gap is ensemble noise.
  - The ensemble mean of a nonlinear model over random parameter draws is a noisier and
    slightly biased point forecast, compared with the model at the prior mean.
  - The seed-to-seed range within a fold reaches 40 (fold 7: 296–339; fold 8: 289–336).
  - Seed 0 alone scores 325.5, level with offline. The seed mean is the honest figure.
- **Where it differs from offline: uncertainty.**
  - Its raw 90 % intervals cover 91.8 % of held-out pixels, against 65.5 % for the reference
    twin.
  - Coverage holds at long horizons: 0.94 at 16–24 h, against 0.57.
  - The cost is width: the intervals are 2.3 times wider.
  - Coverage is lowest in experiment 6 (0.73–0.80).
  - These are uncalibrated ensemble intervals. The calibrated experiment-level intervals of
    Phase 2 remain the ones to use.
- **Improved twin + correction** (seed 0 forecasts; the nested correction picks the
  geometry-conditioned model in all 8 folds) reaches 311.6.
  - That is 1.5 behind offline + correction (310.1), worse in 7 of 8 folds, by 0.1–2.6.
  - It adds nothing to the simpler model.
- **Both EnKF variants stay far behind** at every horizon, consistent with the divergence
  diagnosed in §2:
  - state + parameter: 486;
  - state only, with fixed parameters: 611.

By horizon (mean over experiments, origins and seeds; cells mm⁻²):

| Forecaster | ≤ 1 h | 1–2 h | 2–4 h | 4–8 h | 8–12 h | 12–16 h | 16–24 h |
|---|---:|---:|---:|---:|---:|---:|---:|
| offline Fisher–KPP | 167.5 | 228.3 | 263.1 | 306.7 | 344.5 | 374.9 | 417.1 |
| offline + correction | 172.5 | 228.9 | 260.0 | 297.2 | 328.6 | 351.5 | 382.4 |
| reference twin | 168.6 | 228.6 | 262.1 | 309.6 | 372.9 | 450.3 | 538.1 |
| improved twin | 168.4 | 229.8 | 265.7 | 310.2 | 352.1 | 391.5 | 452.6 |

The twins match the offline model for the first 4 h. The reference twin's parameter drift
(§2) costs it increasingly after that. The improved twin's ensemble-mean penalty also grows
with horizon, because parameter spread matters more the further the forecast runs.

## 6. Negative results

1. **Sequential parameter estimation from 20-minute frames does not help forecasting here.**
   Of 17 pre-specified changes, the nested search found the best to be turning it off, in
   all 8 folds. The diagnostics (§2) and identifiability (§3) explain why:
   - D is not learnable from one-step innovations;
   - r and K drift to follow a misspecified model;
   - the fitted parameters depend on the observation window.
2. **Assimilating the state does not help either.** The state + parameter EnKF is
   overconfident by a factor of 4–8 even on synthetic data (NIS 18). It is the worst
   candidate in every fold, and 160 worse than offline on the outer folds.
3. **No twin beats the offline model with the discrepancy correction.** The best Track A
   forecaster is still offline Fisher–KPP + nested geometry-conditioned correction (310.1).

## 7. Limitations

- **Number of experiments.** Eight, so all comparisons are descriptive. The differences
  between the offline model, the improved twin and their corrected versions (1.5–9.5) are
  smaller than the between-experiment SD (24–37) and, for the twin, the seed SD (8.8).
- **Candidate set.** Pre-specified and finite. Untried: state process noise, adaptive
  inflation, smoothers, time-varying parameter models. The diagnostics suggest the first
  two would be needed to make a state-updating filter consistent.
- **Seeds for corrected variants.** The improved twin + correction uses seed-0 forecasts
  only (residual blocks for sampling seeds 1–4 are cached from the same forecasts for
  Phase 4).
- **Shared inner folds.** The twin settings and the correction share the same inner
  validation experiments, so the correction's inner scores are not independent of the twin
  selection. The outer experiment is untouched by both.
- **Uncalibrated intervals.** The improved twin's raw intervals are wide, and their coverage
  was not recalibrated in this phase.
- **Data.** MDCK epithelial monolayers; nothing here concerns cancer or clinical data.

## 8. Reproduce

```bash
export PYTHONPATH=src
python scripts/twin_diagnostics.py                       # §2
python scripts/identifiability_analysis.py               # §3
python scripts/twin_nested_search.py                     # §4, ~4 h on 2 cores (resumable)
python scripts/phase3_twin_corrected.py --cache-dir ~/.cache/adt_phase2   # 1 107 s
python scripts/phase3_compare.py                         # §5 tables
python scripts/phase3_figures.py
```

- **Configuration:** `configs/phase3_twin_search.yaml`, `configs/track_a_protocol.yaml`,
  `configs/mdck.yaml`.
- **Phase 2 inputs:** the comparison reads persistence, offline and corrected results from
  `reports/experiments/phase2/loo`.
- **Hardware:** 2-core Intel Xeon at 2.1 GHz, 7 GB RAM, no GPU.
- **Software:** Python 3.13.18, JAX 0.12.1, NumPy 2.5.3, SciPy 1.18.1.
