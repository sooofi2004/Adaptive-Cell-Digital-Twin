# Phase 5: PI-DeepONet scientific validation (Track A, MDCK)

Branch `research/phase-5-operator-validation`, stacked on
`research/phase-4-discrepancy-robustness` (PR #13). The plan (runs, seeds, evaluation) was fixed
in `configs/phase5_operator.yaml` before training. Every run withholds experiments 2
and 7 (`configs/mdck.yaml: operator.test_experiments`). The evaluation is
`scripts/operator_validation.py`; results are in
`reports/experiments/phase5/operator_validation.json`.

## 1. Architecture and data flow (as implemented)

| Element | Implementation (`models/deeponet.py`, `models/training.py`) |
|---|---|
| Operator | ũ(x̃, ỹ, t̃) = Σᵢ bᵢ(a_k, θ̃) τᵢ(x̃, ỹ, t̃) + b₀, nondimensional |
| Branch input | a_k: 100 POD coefficients of the current field ũ_k = u_k/U, with POD fitted on the training experiments' frames (97.9 % of their variance). θ̃: standardised log-parameters (D, r, K), with the standardisation box built from the training fits |
| Trunk input | (x̃, ỹ, t̃) = (x/L, y/L, h/H), with L = 4380 µm, H = 12 frames (4 h), cell-centre coordinates |
| Networks | tanh MLPs, width 64, depth 3, latent 64; branch 19 136 and trunk 12 736 parameters; Adam with cosine decay from 10⁻³; 10 000 steps; 16 inputs × 128 points per batch |
| Scales | L = 4380 µm; T = H·Δt = 4 h; U = maximum density over training experiments |
| Forecast | direct for h ≤ 12 frames. Longer horizons chain 4 h blocks: each block's last frame is re-encoded and fed back in |

Leakage audit:

- **Held-out experiments.** Experiments 2 and 7 enter no part of training: not the POD, the
  density scale U, the θ box, the parameter fits, the data, IC or PDE batches, or checkpoint
  selection. `operator_validation.py` refuses a checkpoint whose training record lists a held
  experiment.
- **No pixel-level split.** No random pixel-level train/test split is used; evaluation is on
  whole held-out experiments.
- **Targets.** Targets are frames k + h of training experiments. The branch receives only
  frame k, so no target enters the input.
- **Train/deployment mismatch** (a design weakness, not leakage). The data term pairs each
  training experiment with its own full-window Fisher–KPP fit θ̂_e, which is fitted on
  frames that include the targets. At deployment the operator receives the pooled training
  prior instead. Within training, θ̂_e therefore works partly as an experiment label rather
  than as a physical input. The PDE term is meant to supply the θ dependence.
- **Checkpoint selection.** Before this phase there was none: the last step was used. That
  cannot leak test data, and it also cannot guard against overfitting. This phase adds
  optional selection on an inner validation experiment drawn from the training side
  (§4).

## 2. Physics-informed objective

All three terms are mean squared errors in nondimensional units:

- **Data:** (G(a_k, θ̂_e; x, y, h/H) − ũ_{k+h})², for random training experiment, origin,
  horizon 1–12 and 128 pixels.
- **Initial condition:** (G(a_k, θ; x, y, 0) − ũ_k)², with θ drawn uniformly from the box.
- **PDE:** R² with R = ũ_t − A Δũ − B ũ (1 − C ũ), where A = DT/L², B = rT and C = U/K
  (`Scales.coefficients`). It is evaluated at uniform random (x̃, ỹ, t̃) in the field and the
  4 h window, for θ from the box. Derivatives are taken by automatic differentiation of the
  trunk (`trunk_derivatives`), and the target is zero.
- **Consistency with Fisher–KPP.** The residual is u_t − DΔu − ru(1 − u/K) in physical units
  times T/U (`tests/test_physics.py::test_nondimensional_residual_matches_dimensional`;
  autodiff vs finite differences:
  `tests/test_operator_and_pod.py::test_autodiff_derivatives_match_finite_differences`).
- **No other terms.** No spatial boundary term (the image edge is not a physical boundary);
  no additional regularisation.

## 3. Audit findings that shaped the experiments

1. **The operator cannot reproduce its own input.** At horizon 0 the existing operators miss
   the current field by 466–517 cells mm⁻² on the withheld experiments
   (`direct_h0`, seeds 0–2). The persistence forecast one frame ahead errs by only 143.
   - Part of this is the branch input: the 100-mode POD reconstruction of the same fields
     already errs by 268 (`pod_reconstruction`, computed in `operator_validation.py`).
   - The rest, about 200, is lost by the networks themselves.
   - Every forecast, at every horizon, inherits this floor. That is why the Phase 2
     operator was worse than persistence.
2. **The initial-condition loss does not fix it.** The IC term asks the operator to return
   its input, but only up to what the POD branch can encode. Raising its weight cannot
   push the error below 268.
3. **Intervention.** One pre-specified change addresses findings 1 and 2: a residual form,
   ũ(t̃) = ũ_k + t̃ · G(a_k, θ̃; x̃, ỹ, t̃).
   - It is exact at t̃ = 0 by construction (`direct_h0` = 7 × 10⁻¹⁴), so the IC term is
     dropped.
   - The PDE residual needs Δũ_k, which is not available from the trunk. It is taken by
     the five-point stencil at interior grid nodes (`training._laplacian_nd`), and the PDE
     collocation points of the residual model are those nodes.
   - Test: `tests/test_operator_and_pod.py::test_residual_operator_is_exact_at_horizon_zero_and_logs_diagnostics`.
4. **Single-seed results.** Before this phase every operator number came from one training
   seed. This phase trains three seeds of each of the four main variants (one for residual
   data-only, for compute).
5. **No checkpoint selection, no gradient diagnostics.** Before this phase neither existed.
   This phase adds optional selection on an inner validation experiment, and logs the global,
   branch and trunk gradient norms of each loss term every 500 steps (`term_grad_norms`).

What was not changed: the architecture, optimiser, schedule, step count, batch sizes and loss
weights (`configs/mdck.yaml`). Tuning them on experiments 2 and 7 would use the test data.
There is no inner-validation budget large enough for a fair search here; a single run takes
about 17 minutes on the two available CPU cores.

## 4. Results (`scripts/operator_validation.py`, `scripts/phase5_summary.py`)

All numbers are for the withheld experiments 2 and 7, in cells mm⁻². Two experiments is the
whole test set: none of the comparisons below can be called significant. They are
descriptive, and the seed spread is the only uncertainty available. The full tables are in
`reports/experiments/phase5/tables.md`, and the figure is
`reports/figures/phase5_operator_validation.png`.

### 4.1 Accuracy (mean over training seeds; SD over seeds)

| Model | Seeds | Primary RMSE | Direct, 0 frames | Direct, 1 frame (20 min) | Direct, 12 frames (4 h) | 48-step single-frame rollout |
|---|---:|---:|---:|---:|---:|---:|
| PI-DeepONet (Phase 2 form) | 3 | 784 ± 39 | 509 ± 11 | 509 ± 11 | 527 ± 5 | 765 ± 68 |
| data-only DeepONet | 3 | 609 ± 46 | 475 ± 11 | 477 ± 11 | 481 ± 10 | 787 ± 36 |
| residual PI-DeepONet | 3 | 588 ± 11 | 0 | 143.2 ± 0.2 | 381 ± 2 | 526 ± 10 |
| residual data-only | 1 | 527 | 0 | 142.9 | 369 | 497 |
| Fisher–KPP solver (pooled training prior) | — | 312 | 0 | 134.7 | 264 | 272 |
| persistence | — | 638 | 0 | 143.4 | 398 | 552 |

"Primary" is the protocol-v2 metric (origins 6–48, chained 4 h blocks), the same as in
Phase 2. For the solver and persistence, the rollout column is their own 1–48-frame
forecast from frame 6.

- **Residual form.**
  - It removes the horizon-0 floor.
  - It lowers the primary RMSE by 196 (PI) and 82 (data-only).
  - It reduces the PI seed spread from 39 to 11.
- **Versus persistence.**
  - The residual operators beat persistence by 50–111 on the primary metric.
  - They do not beat it one frame ahead: 143.2 vs 143.4. The learned increment is nearly
    zero at 20 min.
- **Versus the solver.** Every operator stays far behind the solver it is meant to emulate:
  - 1.7–2.5 times its primary error;
  - 1.4 times its 4 h direct error for the best one.
- **Physics term.** It hurts in both forms: by 175 without the residual form (seed means)
  and by 58 with it (seed 0: 584.6 vs 526.9). The residual data-only run is a single seed.
  It lies 51 below the best of the three residual PI seeds (578–600), more than their SD
  of 11, but one seed cannot show its own spread.
- **Rollouts.** Under single-frame rollout every operator's error grows much faster than
  the solver's. The non-residual operators start above persistence and stay there. The
  residual ones track persistence closely: 880–922 after 16 h against 949 (data-only
  residual: 790), against the solver's 356.

### 4.2 Physical consistency: parameter sensitivity

Finite-difference sensitivities ∂u(4 h)/∂log θ of each operator were compared with those of
the solver at the same inputs (2 experiments × 2 origins; step 0.05 in log θ). Shown: mean
correlation of the two sensitivity fields, and the ratio of their norms (1 = right
magnitude).

| Model (seeds) | corr D | corr r | corr K | norm ratio D | norm ratio r | norm ratio K |
|---|---:|---:|---:|---:|---:|---:|
| PI-DeepONet (3) | −0.01 to 0.01 | −0.37 to −0.36 | 0.69–0.79 | 0.09–0.33 | 3.6–4.9 | 0.92–1.00 |
| data-only (3) | −0.04 to −0.01 | −0.07 to 0.26 | −0.44 to −0.32 | 0.11–0.16 | 0.03–0.11 | 0.01–0.03 |
| residual PI (3) | −0.03 to −0.02 | −0.39 to −0.19 | 0.58–0.78 | 0.48–0.73 | 1.08–1.29 | 1.21–1.35 |
| residual data-only (1) | 0.03 | −0.38 | −0.14 | 0.21 | 0.09 | 0.04 |

- **Data-only operators** have essentially no parameter dependence: norm ratios 0.01–0.16,
  uncorrelated in shape. They treat θ as an input that does not matter. This is consistent
  with the training design (§1): θ̂_e is constant within an experiment, so it identifies the
  experiment rather than varying physically.
- **The PDE term teaches the operators the K dependence.** The shape correlates 0.6–0.8 and
  the magnitude is about right.
- **It does not teach D or r.**
  - The D sensitivity is uncorrelated with the solver's in every run.
  - The r sensitivity has the wrong sign (correlation about −0.35) and, for the
    non-residual form, 4–5 times the solver's magnitude.
  - An operator whose forecasts respond to proliferation in the wrong direction cannot be
    used to infer r. Inside the twin, its parameter updates would be wrong.
- **Not identifiability.** This failure is not explained by identifiability. The solver
  itself has well-defined D and r sensitivities at these inputs (§3 of the Phase 3 report).
  The operators simply have not learned them.

### 4.3 Robustness to input noise

RMSE between 4 h forecasts from the clean field and from the field plus white noise at the
estimated observation level (σ = 141; 5 origins × 3 replicates per experiment):

- non-residual operators: 40–67;
- residual operators: 114–119.

The non-residual operators look robust only because their POD branch discards most of the
input, noise and signal alike. The residual form passes the input through. It damps the
noise somewhat (114–119 < 141), but it does not smooth it the way a diffusive solver
would.

### 4.4 Training dynamics and checkpoint selection

Median gradient norms over training, measured every 500 steps (training records in
`reports/experiments/operator_training_fold_2_7_*.json`):

| Model | median ‖∇ data‖ | median ‖∇ PDE‖ | median PDE / data ratio |
|---|---:|---:|---:|
| PI-DeepONet (seeds 1, 2; val run) | 0.14–0.17 | 0.16–0.23 | 1.1–1.4 |
| residual PI-DeepONet (seeds 0–2; val run) | 0.014–0.023 | 0.10–0.13 | 4.6–7.6 |

- **Gradient balance.** In the residual form the data gradient shrinks tenfold, because
  the data term is already small once the input is passed through. The PDE term then
  dominates the update direction 5–8 to 1. That is consistent with the PDE term costing
  accuracy there.
- **Possible remedy.** A gradient-balanced weighting is the obvious next intervention. It
  was not tried, because choosing its form or weights needs a validation budget this phase
  did not have.

Checkpoint selection on validation experiment 6 (both runs train on 1, 3, 4, 5, 8):

| Run | Best validation step | Validation RMSE, best / final | Withheld primary, selected / final step |
|---|---:|---:|---:|
| PI-DeepONet | 9 999 (end) | 606 / 606 | 818 / 807 |
| residual PI-DeepONet | 6 000 | 380 / 391 | 584 / 606 |

- **PI-DeepONet.** Validation error keeps falling to the end, so selection changes nothing.
- **Residual form.** Selection picks step 6 000, and the withheld error is 22 lower than at
  the final step.
- **How much to read into it.** With one validation experiment and one seed, it is evidence
  of mild late overfitting at most.
- **Extra training data?** Training on one experiment fewer did not visibly hurt: 584 vs
  588 ± 11 for the three full-data residual seeds.

## 5. Conclusions

1. **Diagnosis.** The Phase 2 operator's failure is diagnosed. It could not represent its
   own input: a horizon-0 error of about 500, of which the POD branch accounts for 268.
2. **Fix and its limit.** The residual form removes that error and makes training more
   reproducible across seeds. It still does not make the operator competitive. It beats
   persistence overall but not at short horizons, and it stays about twice as bad as the
   Fisher–KPP solver it should emulate.
3. **Physics term.** The PDE residual term gives the operator the right dependence on K,
   but the wrong dependence on r and none on D, and it costs accuracy. "Physics-informed"
   does not mean physically consistent here.
4. **Recommendation.** The operator is not usable as a surrogate inside the twin. The
   explicit solver is already cheap on this 50 × 50 grid; the whole Phase 2 baseline
   evaluation of a fold takes about 100 s on two CPU cores. No speed case for a surrogate
   has been shown either. Any further work should be selected on an inner
   validation split, never on experiments 2 and 7. Candidates:
   - gradient-balanced loss weights;
   - a branch that sees the full field (a convolutional encoder);
   - training pairs that vary θ within an experiment, simulated by the solver.

## 6. Limitations

- **Test set.** Two withheld experiments, one per geometry. Every comparison is
  descriptive.
- **Seeds.** Three training seeds per main variant, and one for residual data-only and for
  each validation run.
- **Hyperparameters.** Unchanged from Phase 2 by design (§3); the conclusions hold for
  this configuration only.
- **Sensitivity comparison.** It is local (four inputs, one step size, one horizon) and
  measures agreement with the solver, not with biology.
- **Commit difference.** The trainings ran at commit `ec4ff9d`, before the Phase 3
  simulator-caching fix (`1ab5f54`) was in this branch's history. That fix touches only
  the twin's ensemble propagator, which no training or validation step uses. The
  validation was re-run at `fc2e3cd` (rebased onto the final Phase 4 branch) and gave a
  byte-identical `operator_validation.json`.

## 7. Reproduce

```bash
export PYTHONPATH=src
# trainings (about 17-19 min each on 2 CPU cores; seed-0 non-residual runs are the
# Phase 2 checkpoints fold_2_7_v2 and fold_2_7_nopde_v2)
python scripts/train_operator.py --residual --seed 0 --tag fold_2_7_res_pi_s0
python scripts/train_operator.py --residual --seed 0 --w-pde 0 --tag fold_2_7_res_data_s0
python scripts/train_operator.py --seed 1 --tag fold_2_7_pi_s1        # and --seed 2
python scripts/train_operator.py --seed 1 --w-pde 0 --tag fold_2_7_data_s1   # and --seed 2
python scripts/train_operator.py --residual --seed 1 --tag fold_2_7_res_pi_s1  # and --seed 2
python scripts/train_operator.py --seed 0 --val-experiments 6 --tag fold_2_7_pi_val6_s0
python scripts/train_operator.py --residual --seed 0 --val-experiments 6 --tag fold_2_7_res_pi_val6_s0
python scripts/operator_validation.py      # 52 s
python scripts/phase5_summary.py
python scripts/phase5_figures.py
```

Configuration: `configs/phase5_operator.yaml` (fixed before the runs) and
`configs/mdck.yaml`. Hardware: 2-core Intel Xeon at 2.1 GHz, 7 GB RAM, no GPU. Software:
Python 3.13.18, JAX 0.12.1, NumPy 2.5.3, SciPy 1.18.1, optax 0.2.9.
