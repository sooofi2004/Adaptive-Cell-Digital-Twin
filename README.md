# Adaptive Cell Digital Twin

A physics-informed digital twin for spatiotemporal cell-invasion data. It
forecasts future density fields, assimilates newly revealed observations,
updates physical parameters with uncertainty, and evaluates observation
schedules retrospectively.

The project is organised as one shared computational core (operator learning,
PDE residuals, POD, ensemble Kalman filtering, uncertainty quantification,
observation scheduling, evaluation) with independent biological tracks:

| Track | Data | Status |
|-------|------|--------|
| A | MDCK barrier-assay density fields (8 experiments) | implemented and evaluated |
| B | MV3 spheroid invasion (A549 has no raw time-lapse in the release); other spheroid datasets catalogued | MV3 implemented and evaluated |
| C | PREDICT-GBM MRI (pre-op + recurrence) | heterogeneous Fisher–KPP recurrence benchmark |

Each track has its own data adapter, observation model, units, PDE and
priors. Physical parameters are never shared across tracks.

MDCK data are in-vitro epithelial observations, not cancer or patient data.
Nothing in this repository has been clinically validated.

## Layout

```text
src/digital_twin/   shared engine and track-specific modules
scripts/            command-line entry points
configs/            experiment configurations
tests/              unit and integration tests
reports/            audit, experiment results and figures
data/               raw data (not tracked) and manifests (tracked)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ,app for the Streamlit monitor, ,gbm for NIfTI support
python scripts/download_datasets.py mdck a549_mv3 interstitial_flow
pytest
```

Replay monitor (historical replay only, no microscope connection):

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

The default experiments are sized to run on a laptop CPU.

## Results

Findings, including negative ones, are in
[reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md); the audit of the
original implementation is in [reports/audit/AUDIT.md](reports/audit/AUDIT.md).

## Scientific references

See [REFERENCES.md](REFERENCES.md).
