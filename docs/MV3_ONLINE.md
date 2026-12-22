# MV3 online replay • model card and user guide

## Reproduce from a fresh checkout

Use Python 3.12 from the repository root. Allow space for the 852 MB archive,
extracted images and local experiment logs.

```bash
python -m pip install -e ".[dev,app,gbm]"
python scripts/download_datasets.py a549_mv3
python scripts/evaluate_mv3_online.py
streamlit run app/mv3_replay.py
```

The evaluation command verifies the archive, extracts frame-local features,
runs the historical real-data comparator on raw images and runs both grouped
experiments. Use `python scripts/prepare_mv3.py` instead of evaluation if only
the app is needed. The standalone app needs no MDCK files. For all tracks,
also run `python scripts/download_datasets.py mdck`, then
`streamlit run app/streamlit_app.py`. In Track B, enable **Online replay with
checkpoint and forecast ledger**. With both datasets prepared, run
`ruff check .` and `pytest -q -rs` for the data-backed suite.

Choose a condition and spheroid, then move the slider or reveal one hour at
a time. The visible prefix ends at the vertical line. The selector switches
between measurements and their corresponding forecasts. Missing measurements
stay blank. View flags, estimates and the prediction log below the chart.
The interactive path issues every hour from hour 4. Benchmark tables use only
4, 8, 12 and 16 h. Rewinding rebuilds the shorter prefix. Download a checkpoint
to resume by selecting the same spheroid, uploading the JSON and clicking
**Resume saved replay**. Only load trusted checkpoints. The checksum detects
accidental changes and replay validates internal consistency. It cannot
establish who supplied a file.

## Programmatic interface

```python
import json
from pathlib import Path
from digital_twin.mv3_folds import fit_prior, split
from digital_twin.mv3_online import OnlineTwin, replay

cohort = json.loads(Path("data/processed/mv3_online.json").read_text())["series"]
uid = "tgf_beta/S2"
twin = OnlineTwin(uid, fit_prior(split(cohort, uid), uid))
replay(twin, iter(cohort[uid][:9]), {4: [1, 4], 8: [1, 3, 6]})
path = Path("runs/example-mv3.json")
path.parent.mkdir(exist_ok=True)
twin.save_checkpoint(path)
restored = OnlineTwin.load_checkpoint(path, through=8)
due = restored.observe(cohort[uid][9])
next_issues = restored.forecast([1, 3, 6])
print(due[0]["error"]["radius"], next_issues[0]["prediction"]["radius"])
```

For direct image ingestion, iterate `digital_twin.mv3_frames.reveal(uid, paths)`
with validated hourly image paths in order, or call `measure(uid, time_h,
first, current)` with explicit irregular timestamps and uint8 greyscale frames.
Keep the same reference for each series. On restart supply the original first
image again when computing new features. No raw image is stored in the checkpoint.
The engine accepts irregular times, with exact target matching and no backfill.
The evaluation supports only the complete hourly release. A noninteger horizon
uses the next integer calibration bin and has no separate validation.

## Data, state and assumptions

MV3 in 2.4 mg/mL collagen from van der Net, Rahman et al.,
[4TU, CC BY 4.0](https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c).
The full TGF-β images are JPEG. No micrometre calibration is available.
Use for retrospective software and forecasting research only. No causal,
individual-cell, viability, density, treatment-response or clinical inference.

| Channel | Definition |
|---|---|
| radius, core, integrity | Nominal connected radius √(A/π) in px, corresponding A in px² and A/A₀. Loss requires two consecutive hourly ratios below 0.25. |
| extent | Nominal q90 distance of textured pixels from the frame-zero centre, excluding the 10 px edge. |
| occupied, dispersed | Phase 16 v3 mean interior texture area and absolute textured area outside the two-pixel core dilation, in px². |
| sector_0 to sector_11 | v3 outer-annulus q90 radii in fixed angular sectors. Propagate extent displacement only where measured. |
| speed, growth | Backward differences of extent (px/h) and occupied area (px²/h). Forecasts use the final hour of the forecast trajectory. |
| acceleration | Change of adjacent apparent speeds per midpoint hour (px/h²), shrunk toward zero using a 5 px/h² prior SD. |
| direction | Descriptive v3 permutation diagnostic. Suppress subpixel, censored or insufficient-sector headings and require p ≤ 0.05 as well as a defined heading. |

Texture uses window 7 and threshold multiplier 3, with perturbations ±0.5.
Sensitivity to threshold choice measures segmentation variability. Nominal
radius uncertainties have a 0.5 px floor. Derived sensitivities use first-order
propagation, ignoring unknown correlations between frames. Unmeasurable
sectors stay null. The v3 burden warning uses the smallest area across
thresholds and can differ from the nominal event. Either edge check or a
core-border flag freezes slope updates and suppresses interval derivatives
and sectors. Flagged radius and area measurements remain in the benchmark.

For each of four channels, fit the condition mean trajectory scaled by each
training spheroid's initial radius (squared for area). Anchor the change of
this profile at the last measurement. Fit a local, inverse-variance weighted
line to the last five contiguous uncensored residuals. The filtered level
and SD are diagnostics. Only the residual slope adjusts the anchored prediction.
With fewer than three observations, under two hours of span, or centred slope
information below prior precision, freeze that adjustment at zero. The Gaussian
slope prior SD is 0.05 per hour for scaled radii and 0.25 for scaled areas,
with a measurement floor of one fifth that SD in normalized units. Bound the
slope at three prior SDs. Its contribution after h hours is the fitted slope
times 2(1−exp(−h/2)) hours. These fixed regularizers limit extrapolation.
The fixed ablation omits both slope adjustment and the persistent-loss cap.
The latter caps forecast radius at the current radius during sustained loss.
Extent and dispersed texture evolve independently of that cap. No kinetic
coefficient, physical diffusion parameter or contraction rate is inferred.

The prediction interval uses the 90th percentile of absolute inner held-out
residuals for each channel and horizon, scaled back to the target's units.
Each contributing spheroid has equal total weight per bin. Fewer than three
contributors gives no interval. Nonnegative observables have a lower bound of
zero. These empirical residuals include model discrepancy and observation noise.
They do not separate the two. The slope SD is local parameter uncertainty,
not an interval for future observations. Interval score is width plus 20 times
distance outside the band for nominal 90% coverage. Lower is better.

## Outputs and limits

[Results, plots and failure analysis](../reports/MV3_ONLINE.md) ·
[Protocol](../reports/experiments/mv3_online/protocol.md).
The `loso` and `loco` directories contain aggregate tables and split manifests.
`radius_*` uses R₀ units. `native_*` uses the image units above. Blank interval
columns mean unavailable or outside that comparison. Full local issue logs,
checkpoints, scores, parameter paths, contours and training priors live in
`runs/mv3_online/`. The verified frame cache also retains file and decoded-frame
hashes. The optional `--prepared` and `--reference DIRECTORY` shortcuts reuse
trusted local outputs from the same dataset and protocol.

The independent unit is a spheroid, with five examples per treatment and no
verified batch identifiers. The largest connected component can switch identity.
Edge censoring, compressed images and small denominators limit interpretation.
The adaptive profile is experimental. Keep the existing decelerating default.
