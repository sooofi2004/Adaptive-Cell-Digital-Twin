# Adaptive Cell Digital Twin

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
| A | MDCK barrier assays, 8 experiments × 77 frames (cells mm⁻²) | density field reduced to POD coefficients | Fisher–KPP, padded domain, no condition at the image edge | Best forecaster: Fisher–KPP + geometry-conditioned discrepancy correction (RMSE 310 vs 326 uncorrected, 513–768 persistence). Assimilation does not beat it. Conformal calibration gives 90 % coverage. |
| B | MV3 spheroids in 2.4 mg/mL collagen, 26 hourly frames | effective / extent radius of the textured region (px) | front models: constant speed, decelerating, diffusive (r → 0 Fisher–KPP) | Constant speed rejected; diffusive spreading explains most of the deceleration; MMP inhibition halves fitted motility. |
| B | Interstitial-flow lung spheroids, CAGA12-GFP reporter | background-corrected reporter intensity | first-order reporter kinetics (flow is a simulated covariate) | Initial signalling rate 0.042 → 0.191 h⁻¹ from 0 to 30 mbar. |
| C | PREDICT-GBM, 234 scorable patients | MRI labels; recurrence used only for scoring | 3-D heterogeneous Fisher–KPP, infiltration length fitted per patient | Ties the standard margin plan (coverage 0.792 vs 0.786, p = 0.36); U-Net and GliODIL plans are better. |

Negative results are reported as such: the PI-DeepONet is worse than persistence,
information-based schedules give no gain over uniform ones, and sequential
parameter updates do not improve MDCK forecasts. Details, tables and figures are in
[reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md). A section-by-section
account against the original project specification is in
[docs/SPEC_COMPLIANCE.md](docs/SPEC_COMPLIANCE.md).

![Forecast error by horizon, Track A](reports/figures/forecast_rmse_by_horizon.png)

## Repository layout

```text
src/digital_twin/
  data/            mdck.py, spheroids.py, reporter.py, gbm.py  (one adapter per dataset)
  physics/         fisher_kpp.py (residual, scales, padded solver), glioma.py (3-D heterogeneous model)
  models/          deeponet.py, training.py  (function-to-function PI-DeepONet)
  pod.py           proper orthogonal decomposition
  assimilation.py  stochastic EnKF (ensemble- and observation-space), information gain
  twin.py          replay stream with future-access guard, propagators, DigitalTwin
  estimation.py    least-squares parameter fits, Gauss–Newton identifiability
  experiments.py   replay runs, observation schedules, scoring
  discrepancy.py   ridge model-discrepancy correction
  spheroid_twin.py front models and sequential spheroid forecasting
  metrics.py       RMSE, relative L2, front distance, interval coverage, noise estimate
scripts/           command-line entry points (download, train, evaluate, summarise)
configs/mdck.yaml  Track A settings shared by training and evaluation
app/               Streamlit replay monitor
tests/             unit and integration tests (57)
reports/           audit, experiment results (JSON/CSV), figures, research report
data/manifests/    dataset catalogue, checksums, download log, provenance
docs/              dataset status and specification compliance
```

Raw data, processed arrays and checkpoints are not tracked; the manifests record
sources, licences and checksums.

## Setup

Python ≥ 3.10 (developed on 3.13). Everything runs on a laptop CPU; no GPU is assumed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # add ,app for the Streamlit monitor and ,gbm for NIfTI support
python scripts/download_datasets.py mdck a549_mv3 interstitial_flow
pytest -q
ruff check .
```

## Local validation without downloading datasets

The repository includes both code-level tests and workflows that depend on external
scientific datasets. For a first check of the Python environment, install the
development extras and run the test suite and linter:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
```

Some integration and research workflows additionally require datasets described
in [Data and licences](#data-and-licences). Downloading the datasets is a separate
step; it is not required merely to inspect the code, configuration, or reports.
For an interactive retrospective replay, install the `app` extra and launch
the Streamlit entry point as shown below. This monitor does not constitute a live
connection to laboratory equipment or a clinically validated system.

The `main` branch documents its own implementation; experimental research
branches and their pull requests can contain additional models, reports, and
validation results that have not been merged into `main`.

## Reproducing the results

Minimal Track A run (about 6 minutes on two CPU cores):

```bash
python scripts/inspect_mdck.py
python scripts/run_digital_twin.py
python scripts/summarize_results.py
```

The full sequence, with run times, is in section 7 of the research report. The
PREDICT-GBM benchmark streams the archive one patient at a time and keeps nothing
on disk (`python scripts/run_gbm_benchmark.py --max-patients 400`, about 1.7 h).

Replay monitor (historical replay only):

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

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
| Interstitial-flow spheroids | 4TU 10.4121/971b58bd-3da6-42fc-bc6f-6b5cc978db31 | CC BY 4.0 |
| Tumour–stroma spheroids | figshare 10.6084/m9.figshare.c.7357135 (metadata only) | not recorded; article CC BY 4.0 |
| PREDICT-GBM | huggingface.co/datasets/LZimmer/PREDICT-GBM | MIT |

The original PI-DeepONet repository (parsa-rahbari-82/PI-DeepONet) has no licence
file. It was used only as a read-only scientific reference; no code was copied, and
all methods here were implemented independently. Its audit is in
[reports/audit/AUDIT.md](reports/audit/AUDIT.md).

## References

See [REFERENCES.md](REFERENCES.md).
