# Adaptive Cell Digital Twin

## Start here · in-vitro growth forecasting

**Can early images of a spheroid predict its future diameter, and how much
does each update help?** The [growth dashboard](docs/GROWTH.md) replays
60 FaDu and SAS wells from a single plate. It predicts equivalent diameter,
relative projected area change and average radial expansion. It runs from
compact measurements without the original image downloads.

Using images through day 7, mean absolute percentage error in diameter was
**3.28%** over days 10, 12, 14 and 17. The simple proportional model achieved
3.31%. The comparison does not establish superiority. Reusing the wrong cell
line increased error to 14.80%. Six incorrect day-zero outlines were corrected
after the initial analysis. Both versions are reported.

The separate regrowth experiment tests whether images through day 5 help
rank later spheroid events in a different batch. Experimental conditions
explain most of the apparent discrimination. Do not use either model for
patient care or therapy selection.

[Study and limitations](reports/GROWTH_STUDY.md) · [Run instructions](docs/GROWTH.md)
· [Measurements](data/external/growth/README.md) · [Tables and figures](reports/experiments/growth)

## Historical tracks

A physics-informed digital twin for spatiotemporal cell-invasion and tumour-growth
data. It forecasts future states, assimilates newly revealed observations without
access to future frames, updates physical parameters with uncertainty, calibrates
its forecast intervals, and evaluates observation schedules retrospectively.

One shared computational core (PDE residuals and solvers, POD, ensemble Kalman
filtering, operator learning, identifiability, uncertainty quantification,
scheduling, evaluation) serves independent biological tracks. Each track has its
own data adapter, observation model, units, PDE and priors; physical parameters
are never shared across tracks.

> MDCK data are in-vitro epithelial barrier assays, not cancer or patient data.
> The glioblastoma track is a retrospective benchmark. Nothing in this repository
> has been clinically validated, and the replay monitor is not connected to a
> microscope.

## Tracks and headline results

| Track | Data | Observation model | Physics | Headline result |
|---|---|---|---|---|
| A | MDCK barrier assays, 8 experiments × 77 frames (cells mm⁻²) | density field reduced to POD coefficients | Fisher–KPP, padded domain, no condition at the image edge | Best forecaster: Fisher–KPP + geometry-conditioned discrepancy correction, selected by nested validation (RMSE 310.1 vs 325.7 uncorrected, 8/8 folds improved, stable over 5 residual samples; persistence 513–768). Assimilation does not beat it: a nested search of twin settings turns parameter updates off in all 8 folds (335.2 ± 8.8). Experiment-level calibration covers 91–95 % of held-out pixels at a supported level of 0.875. |
| B | MV3 spheroids in 2.4 mg/mL collagen, 26 hourly frames | effective / extent radius of the textured region (px) | front models: constant speed, decelerating, diffusive (r → 0 Fisher–KPP) | Constant speed rejected; diffusive spreading explains most of the deceleration; a condition difference in fitted effective motility is descriptive. |
| B | Interstitial-flow lung spheroids, CAGA12-GFP reporter | background-corrected normalized reporter intensity | first-order reporter kinetics (flow is a simulated covariate) | Initial signalling rate 0.042 → 0.191 h⁻¹ from 0 to 30 mbar; several high-flow amplitudes reach the fit bound. |
| C | PREDICT-GBM, 234 scorable patients | MRI labels; recurrence used only for scoring | 3-D heterogeneous Fisher–KPP, infiltration length fitted per patient | Ties the standard margin plan (coverage 0.792 vs 0.786, p = 0.36); U-Net and GliODIL plans are better. |

Track A numbers follow protocol v2 ([reports/PHASE1_PROTOCOL_V2.md](reports/PHASE1_PROTOCOL_V2.md)),
which corrected the grid spacing, fold exclusions, discrepancy model selection and
calibration unit; earlier results are kept and labelled historical.
All nine Track A baselines are compared under one pre-specified protocol by
`scripts/evaluate_track_a.py`
([reports/PHASE2_EVALUATION.md](reports/PHASE2_EVALUATION.md),
tables in `reports/experiments/phase2/tables.md`).

**Phase 7 (limited observations, under review).** With simulated sparse observations
(random 2–30 % of pixels, fixed rows, extra noise, hourly cadence), a reduced-rank Kalman
twin reconstructs the current field 18–31 % more accurately than a memoryless
reconstruction, and forecasts better up to about 12 h ahead. The pre-registered candidate
(adding a dynamic discrepancy state and gated parameters) is not promoted in any setting:
offline Fisher–KPP + nested correction stays the best forecaster on the primary metric.
See [reports/PHASE7_ADAPTIVE_TWIN.md](reports/PHASE7_ADAPTIVE_TWIN.md).

**Phase 8 result.** The full 152-record evaluation is complete. The training-fold
identifiability screen selected rank zero in every fold/setting/seed, so the proposed
parameter-subspace Twin reduced exactly to the state-only Twin and did not update
D/r/K online. With the strongest matched baseline, it did not beat the full-horizon
forecast benchmark in any setting. The state Twin does reconstruct sparse current
fields better and forecasts better at short horizons, suggesting a nested
Twin-plus-horizon-aware-correction model as the next hypothesis. See
[reports/HYBRID_IDENTIFIABILITY_TWIN.md](reports/HYBRID_IDENTIFIABILITY_TWIN.md).

**Scenario simulator.** The Streamlit app now includes a controlled Track A scenario
laboratory: synthetic or recorded initial fields, time-localised D/r/K interventions,
masked/noisy observation streams, a state-assimilation Twin, a memoryless PDE baseline,
forecast uncertainty, invasion indicators and JSON export. The latent simulated future is
used for scoring only; this is not a live microscope connection. See
[docs/SCENARIO_SIMULATOR.md](docs/SCENARIO_SIMULATOR.md).

**Reproducible Phase 8 evaluation.** Updating `reports/PHASE8_RUN_REQUEST.md` on
`research/hybrid-identifiability-twin` triggers the dedicated Phase 8 workflow. It
downloads and checksum-verifies all eight MDCK experiments, smoke-tests the Streamlit
app, runs all leave-one-experiment-out folds and uploads comparison tables as an
artifact. It does not merge or modify `main`. Only the full evaluation can assess
the 6-of-8 promotion criterion.


**Phase 9 hypothesis.** The next benchmark tests a nested state-Twin plus
horizon-aware discrepancy correction. It learns correction residuals from
cross-fitted Twin forecasts on training experiments, selects the correction in
inner validation, and scores the outer held-out experiment once. See
[configs/phase9_twin_corrected.yaml](configs/phase9_twin_corrected.yaml) and
[reports/PHASE9_TWIN_CORRECTION.md](reports/PHASE9_TWIN_CORRECTION.md).

**Phase 9 result.** The full run is complete (artifact preserved in
`reports/experiments/phase9_artifact/`). The nested twin + correction is promoted for
rand10 (372.8 vs 399.4, 8/8 folds) and rand02 (414.5 vs 434.9, 7/8) only; not for full
(318.1 vs 310.1), rows10, noisy or hourly settings. D, r and K are fixed in this method,
so it is not evidence that the twin estimates them.

**Phase 10 (parameter estimation).** A bug in the explicit step rule (the discrete
maximum principle was violated at the edge of the parameter range) is fixed and covered
by 15 numerical tests; forecasts move by ≤ 0.3 %. A windowed estimator with
cluster-robust uncertainty, initial-state uncertainty and prior/data gating recovers
D, r, K from an exact initial field, but from the twin's estimated field D and r are
biased in opposite directions; only the front speed c = 2√(Dr) is robust. On the real
MDCK data the parameters are determined within a window but drift in time in every
experiment, and past-window estimates do not predict future c or ℓ. The pre-registered
parameter-adaptive twin is promoted in none of 7 settings. Phase 8's rank zero came
from that drift and from independent-pixel information that was 9–24× too optimistic. See
[reports/PHASE10_PARAMETER_ESTIMATION.md](reports/PHASE10_PARAMETER_ESTIMATION.md).

**Phases 11–16 (MV3 spheroids).** The default Track B forecast is the decelerating front
law with the mean parameters of the other same-condition spheroids, anchored at the last
observed radius. It has the lowest leave-one-spheroid-out error of ten methods:
0.289 R0 against 0.416 for persistence (15 spheroids; paired reduction 0.128, 95 %
bootstrap interval 0.074–0.181). The gain comes entirely from the control and
MMP-inhibitor spheroids. In all five TGF-β spheroids it equals persistence (0.724 R0), and
in four of them it misses the loss of the core. The sequential state-and-parameter twin (0.412) is not
promoted; it is available for inference and comparison. Phase 16 adds descriptive image
phenotypes with validity flags and a separate published oxygen-zone dataset; neither
enters the forecast. See
[reports/PHASE12_CANCER_SPHEROID_TWIN.md](reports/PHASE12_CANCER_SPHEROID_TWIN.md),
[reports/PHASE13_FINAL_REPORT.md](reports/PHASE13_FINAL_REPORT.md) and
[reports/PHASE16_BIOLOGICAL_PHENOTYPES.md](reports/PHASE16_BIOLOGICAL_PHENOTYPES.md).

**Online MV3 replay.** Track B now also supports chronological scoring of all due
forecasts, empirical intervals and resumable checkpoints. On 15 held-out spheroids
the adaptive profile averaged 0.214 R₀ versus 0.289 for deceleration. The paired
interval includes zero and performance worsened in two arms. The existing default
remains unchanged. [Run the replay](docs/MV3_ONLINE.md) or inspect the
[results and limitations](reports/MV3_ONLINE.md).

**MV3 similarity search and presentation.** Search the revealed image histories,
compare five radius models and inspect the errors behind each decision.
The selector scored 0.213 R₀ versus 0.212 for the anchored group profile.
Its empirical 90% bands covered 80.2% of targets.
[Try the Streamlit view or export the offline Persian demo](docs/MV3_ONLINE.md#similarity-search-and-model-selection)
· [Read the held-out comparison](reports/MV3_SEARCH.md)
· [Check validation and the additional short series](reports/MV3_VALIDATION.md).

**Independent measurement check.** The MV3 texture mask transferred poorly
to a separate FaDu bright-field study. [Compare the masks and radius errors](reports/EXTERNAL_MASKS.md)
or [open the interactive results](docs/MV3_ONLINE.md#inspecting-the-independent-fadu-mask-evaluation).
The FaDu study evaluates image measurement only. Independent MV3 time-series
validation remains open.

Robustness analyses of the twin, the discrepancy correction and the operator are in
[reports/PHASE3_TWIN_ROBUSTNESS.md](reports/PHASE3_TWIN_ROBUSTNESS.md),
[reports/PHASE4_DISCREPANCY_ROBUSTNESS.md](reports/PHASE4_DISCREPANCY_ROBUSTNESS.md) and
[reports/PHASE5_OPERATOR_VALIDATION.md](reports/PHASE5_OPERATOR_VALIDATION.md).

Negative results are reported as such:

- **Operator.** The PI-DeepONet is worse than persistence. Its residual (exact-IC) form
  beats persistence overall, but is about twice the solver's error and learns the wrong
  sign of the proliferation sensitivity.
- **Scheduling.** Information-based schedules give no gain over uniform ones.
- **Parameter updates.** Sequential parameter updates do not improve MDCK forecasts.
  D cannot be learned from 20-min frames, and r and K drift with the model misfit.
  Phase 10 confirms this with a leakage-free leave-one-out test of a hierarchical,
  gated parameter-adaptive twin (no setting promoted). Details, tables and figures are in
[reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md). A section-by-section
account against the original project specification is in
[docs/SPEC_COMPLIANCE.md](docs/SPEC_COMPLIANCE.md).

![Forecast error by horizon, Track A](reports/figures/forecast_rmse_by_horizon.png)

Figures with captions, sample sizes, input checksums and commands for Tracks A and B and
the oxygen dataset are in [reports/figures/research/](reports/figures/research/README.md)
(`python scripts/generate_research_figures.py`).

## Repository layout

```text
src/digital_twin/
  data/            mdck.py, spheroids.py, reporter.py, gbm.py  (one adapter per dataset)
  physics/         fisher_kpp.py (residual, scales, padded solver), glioma.py (3-D heterogeneous model)
  models/          deeponet.py, training.py  (function-to-function PI-DeepONet)
  pod.py           proper orthogonal decomposition
  assimilation.py  stochastic EnKF (ensemble- and observation-space), information gain
  twin.py          replay stream with future-access guard, propagators, DigitalTwin, filter diagnostics
  estimation.py    least-squares parameter fits, Gauss–Newton identifiability, profile likelihood
  experiments.py   replay runs, observation schedules, scoring
  discrepancy.py   ridge model-discrepancy correction
  nested.py        protocol-v2 nested evaluation: cross-fitted residuals, correction selection, twin builder
  limited_obs.py   simulated sparse observations, static reconstruction, reduced-rank Kalman twin (Phases 7–8)
  simulation.py    intervention-aware Fisher–KPP scenario simulator and trajectory metrics
  parameter_subspace.py  training-only identifiable subspace estimation for log(D), log(r), log(K)
  calibration.py   experiment-level conformal calibration
  config.py        configuration loading and shared experiment setup
  spheroid_twin.py front models and sequential spheroid forecasting
  metrics.py       RMSE, relative L2, front distance, interval coverage, noise estimate
scripts/           command-line entry points (download, train, evaluate, summarise)
configs/           mdck.yaml (Track A settings), track_a_protocol.yaml (evaluation protocol v2),
                   phase3–7 *.yaml (pre-specified analyses), hybrid_identifiability.yaml (Phase 8 extension)
app/               Streamlit Track A simulator, Track B MV3/reporter Twin views, Track C GBM benchmark
tests/             unit, integration and reproducibility tests (114+; plus data-backed AppTests)
reports/           audit, experiment results (JSON/CSV), figures, research report
data/manifests/    dataset catalogue, checksums, download log, provenance
docs/              dataset status, specification compliance, reproducibility record
.github/workflows/ continuous integration (ruff, pytest; no datasets)
```

Raw data, processed arrays and checkpoints are not tracked; the manifests record
sources, licences and checksums.

## Setup

Python 3.12 or 3.13 (tested in CI; JAX 0.12 needs ≥ 3.12; developed on 3.13). Everything
runs on a laptop CPU; no GPU is assumed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # add ,app for the Streamlit monitor and ,gbm for NIfTI support
python scripts/download_datasets.py mdck a549_mv3 interstitial_flow
pytest -q
ruff check .
```

Without the datasets, the 11 tests that need them skip, and the rest run (this is what CI
does: `.github/workflows/ci.yml`).

## Reproducing the results

Minimal Track A run (about 6 minutes on two CPU cores):

```bash
python scripts/inspect_mdck.py
python scripts/run_digital_twin.py
python scripts/summarize_results.py
```

The full sequence, with run times, is in section 7 of the research report. Each
protocol-v2 experiment's commit, configuration, seed, command, run time and hardware are
listed in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md). The
PREDICT-GBM benchmark streams the archive one patient at a time and keeps nothing
on disk (`python scripts/run_gbm_benchmark.py --max-patients 400`, about 1.7 h).

Phase 10 parameter estimation (about 6 h on two cores in total; section 9 of the report
gives each step):

```bash
pytest tests/test_numerics_fkpp.py tests/test_param_estimation.py
PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part main --shard 0/2  # and 1/2
PYTHONPATH=src python scripts/phase10_synthetic_recovery.py --part ic --shard 0/1
for p in windows loo_fits bootstrap profiles; do
  PYTHONPATH=src python scripts/phase10_identifiability.py --part $p; done
PYTHONPATH=src python scripts/phase10_loo.py --part main     # all settings, folds, seeds
PYTHONPATH=src python scripts/phase10_summary.py all && PYTHONPATH=src python scripts/phase10_figures.py
```

Research application (separate biological tracks):

    pip install -e ".[app,gbm]"
    python scripts/download_datasets.py mdck
    # Optional: download the ~0.85 GB MV3 image archive for Track B
    python scripts/download_datasets.py a549_mv3
    streamlit run app/streamlit_app.py

Track A runs the Fisher–KPP scenario laboratory and historical MDCK replay.
Track B has two independent observables: MV3 image-derived front radii in pixels
with the anchored front-kinetics forecast described above, and CAGA12-GFP normalized reporter intensity with
first-order signaling kinetics. The MV3 image archive is optional; the reporter
view uses the checked-in fit table. To regenerate reporter fits from raw images
and analysis tables, download the partial flow dataset with
`python scripts/download_datasets.py interstitial_flow` and run
`python scripts/run_reporter_analysis.py`. Track C displays the checked-in
PREDICT-GBM retrospective benchmark summary; this dataset design does not support
sequential assimilation.

## Evaluation principles

- Leave-one-experiment-out for MDCK; every forecast uses only frames up to its
  origin, and POD bases, priors, noise levels, scalers and calibration come from
  training experiments only.
- A `ReplayStream` raises on access to unrevealed frames; a test checks that
  corrupting future frames leaves the assimilated parameters unchanged.
- Observation scheduling is retrospective and simulated, at equal budgets.
- Patient-wise evaluation for PREDICT-GBM; recurrence labels are used only for
  scoring.

## Data and licences

| Dataset | Source | Licence |
|---|---|---|
| MDCK barrier assays | Zenodo 10.5281/zenodo.8377953, 10.5281/zenodo.10594283 | CC BY 4.0 |
| MV3/A549 spheroids | 4TU 10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c | CC BY 4.0 |
| FaDu masks and images | [BioImage Archive S-BIAD1637](https://doi.org/10.6019/S-BIAD1637) | CC0 |
| Interstitial-flow spheroids | 4TU 10.4121/971b58bd-3da6-42fc-bc6f-6b5cc978db31 | CC BY 4.0 |
| Tumour–stroma spheroids | figshare 10.6084/m9.figshare.c.7357135 (metadata only) | not recorded; article CC BY 4.0 |
| PREDICT-GBM | huggingface.co/datasets/LZimmer/PREDICT-GBM | MIT |

The original PI-DeepONet repository (parsa-rahbari-82/PI-DeepONet) has no licence
file. Its owner has since granted permission to reuse its code in this project. Phase 7
reviewed it and reused nothing: every method here was implemented independently, and
no file contains code copied from it. Details, by phase, are in
[CODE_PROVENANCE.md](CODE_PROVENANCE.md); the audit is in
[reports/audit/AUDIT.md](reports/audit/AUDIT.md).

## References

See [REFERENCES.md](REFERENCES.md).
