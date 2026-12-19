# Phase 13 implementation status — data-adaptive Track B twin

## Starting point

- Repository: `sooofi2004/Adaptive-Cell-Digital-Twin`
- Base branch: `research/phase12-csidt-validation`
- Base commit: `779a0f36ae79e6367df6f572a24ae9a59b140a54`
- New branch: `research/final-data-adaptive-digital-twin`

## Scope of this implementation

This branch applies targeted scientific-integrity corrections to Track B. It does not claim that a new model has already beaten the strongest forecast baseline.

### 1. Cross-fitted calibration priors

For each outer leave-one-spheroid-out fold, each inner calibration spheroid now receives a condition prior refitted without that calibration spheroid. The outer held-out spheroid is excluded from the entire inner training set. The calibration routine requires an explicit prior for every calibration spheroid when cross-fitting is enabled.

### 2. Cross-fitted model-discrepancy estimates

The discrepancy scale used to score each calibration spheroid is now estimated from the other calibration spheroids only. The final deployment discrepancy scale is estimated from all cross-fitted training predictions. This avoids using a spheroid's own residuals to set the uncertainty scale used to score that same spheroid.

### 3. Finite-sample conformal handling

The conformal scale now uses the finite-sample order statistic
`ceil((n + 1) * 0.90)`. It returns no conformal multiplier when the registered minimum of ten independent spheroids is not met or when the required order statistic is unavailable. In underpowered folds, the twin is explicitly marked uncalibrated; cross-fitted discrepancy variance may still be reported, but it is not represented as a conformal guarantee.

### 4. Conservative phenotype-transition detection

The post-peak contraction detector now requires at least three post-peak observations, a cumulative drop exceeding endpoint measurement uncertainty, and at least two individually supported downward transitions. A single noisy dip cannot by itself activate the disintegration regime.

### 5. Promotion criteria

Promotion now enforces the synthetic-recovery requirement already declared in the protocol, requires adequate independent calibration units, and compares against the strongest existing baseline. The Phase 13 config keeps the Phase 12 protocol and outputs intact.

## Validation status

This branch adds targeted regression tests for cross-fitted priors, cross-fitted discrepancy status, underpowered conformal calibration, missing calibration-prior detection, persistent versus transient contraction, and finite-sample conformal ranks.

A full raw-image Phase 13 benchmark and GitHub Actions run must be completed before making a performance claim. No new RMSE, parameter-recovery, or calibration performance numbers are asserted in this implementation note.

## Reproduction

```bash
pip install -e ".[dev,app,gbm]"
ruff check .
pytest -q -rs
python scripts/evaluate_cancer_spheroid_twin.py --mode all \
  --config configs/phase13_final_twin.yaml \
  --out-dir reports/experiments/phase13
```

The raw MV3 archive must be present at the configured data root. Preserve the existing raw-data checksum and provenance. Do not write Phase 13 outputs into the historical Phase 12 output directory.
