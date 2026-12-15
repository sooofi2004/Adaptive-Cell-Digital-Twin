# Model integrity review — 15 December 2026

## Scope and status

This branch is a correctness and reproducibility hardening pass over the adaptive
cell Digital Twin. It is not a new performance claim, and it does not replace
the previous Phase 7 benchmark results. It keeps the three biological tracks
separate:

- **Track A — MDCK epithelial barrier assays:** Fisher–KPP reaction–diffusion,
  POD state representation, chronological observations and Kalman assimilation.
- **Track B — MV3 spheroid invasion:** image-derived effective/extent radii and
  front-kinetics models. These are not cell-density fields.
- **Track C — PREDICT-GBM:** heterogeneous 3-D Fisher–KPP with patient-specific
  infiltration length. It is a retrospective benchmark, not a clinical tool.

The shared code is infrastructure only. It does not share biological parameter
values, priors or PDE parameters across the tracks.

## Main correctness changes

### Chronological data access

Both the full-frame replay and sparse-observation streams reject negative,
out-of-range, boolean and non-integer frame indices. This closes a Python
negative-indexing path in which frame `-1` could expose the final future frame.
Streams take private snapshots of their data and return independent observation
arrays, so callers cannot mutate unrevealed data through an external reference.

### State estimation and identifiability

The limited-observation filter validates the observation design, data shapes,
finite values, noise levels, process covariance and parameter basis. The
identity-dynamics model now has exactly zero physical-parameter sensitivity.
Zero-variance discrepancy directions receive an AR coefficient of zero; the
AR(1) fit is computed in the projected discrepancy-coefficient space rather
than in pixel space.

The Phase 8 parameter-subspace calculation now consumes the local Fisher
information matrix
`F = J^T J / sigma^2` directly. It does not infer certainty from zero
eigenvalues of a Moore–Penrose covariance. Candidate parameter combinations
are expressed in prior-standardised log-parameter coordinates, and a direction
with a component in the Fisher null-space receives infinite directional
uncertainty. Only training-fold records enter the selection. Previously stored
CRLB-only identifiability files are intentionally rejected; regenerate them
with the current `scripts/identifiability_analysis.py` before running the
subspace experiment.

### Numerical and PDE integrity

- Explicit Fisher–KPP time-step selection handles zero diffusion/growth bounds
  and rejects invalid discretisations.
- The DeepONet training path checks the normalisation contract between the
  training fields and POD basis, validates grid geometry and time cadence, and
  uses the correct anisotropic finite-difference Laplacian for unequal
  x/y spacing.
- A DeepONet forecast at zero time returns the input field, up to floating-point
  round-off.
- POD construction, projection and reconstruction now validate ranks, shapes
  and finite values.
- The glioma solver uses harmonic face diffusivity, which makes the flux
  exactly zero across faces adjacent to zero diffusivity (including the
  brain/CSF boundary).
- The spheroid replay uses time relative to the first observation, so shifting
  the absolute time origin does not change the predicted trajectory. Parameter
  bounds are enforced without clipping-induced point masses in the prior.

## Automated validation

GitHub Actions passed on both supported CI interpreters:

| Environment | Lint | Tests |
|---|---|---:|
| Python 3.12 | passed | 162 passed, 11 skipped |
| Python 3.13 | passed | 162 passed, 11 skipped |

The 11 skips are environment/data-dependent tests: raw dataset download is not
performed in the standard CI job, and the optional Streamlit dependency is not
installed by that job. They are not counted as passed.

## What is not yet demonstrated

1. **No new full MDCK leave-one-experiment-out run has been completed on this
   branch.** The current Fisher-subspace implementation changes parameter
   selection; Phase 7/previous Phase 8 forecast tables cannot be presented as
   results for this implementation.
2. **No new A549/MV3 or PREDICT-GBM benchmark has been run on this branch.**
   The new checks and tests establish code-level invariants, not a new biological
   discovery or forecast gain.
3. **No claim is made that the adaptive Twin beats the offline
   Fisher–KPP + discrepancy baseline.** The previous controlled evaluations
   found that offline baseline stronger on the primary MDCK forecasting metric.
   That remains the benchmark to beat.
4. The local Fisher information is a Gauss–Newton approximation. Spatial and
   temporal residual correlation can make its nominal information optimistic.
   The selected subspace is a conservative screening mechanism, not a calibrated
   Bayesian posterior.

## Next reproducible experiments

1. Download and checksum the version-pinned MDCK data as specified in the README.
2. Rerun the short- and long-window parameter-fit/identifiability analysis for
   each training fold, writing Fisher matrices to fresh output files.
3. Run the pre-specified sparse-observation Phase 8 experiment and compare
   against the immutable Phase 7 offline-correction artifacts using the existing
   promotion rule. Report every held-out experiment and forecast horizon.
4. Re-run the spheroid and GBM tracks separately, with their own data checks,
   metrics and parameter priors.

The branch should remain a draft until these data-backed experiments finish.
