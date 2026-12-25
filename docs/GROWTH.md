# Forecast one spheroid from serial measurements

Use this research prototype to follow a **single well** from the laboratory
study in [the data guide](../data/external/growth/README.md). Historical
wells must have the same imaging scale, acquisition times and cell line.
A change of camera or cell line requires a new validation. Do not enter
patient data or use these predictions to guide care.

## Run locally

From the repository root on macOS or Linux with Python 3.12, use a fresh
environment. The lightweight route avoids installing the neural operator.
The first computation works offline once dependencies are installed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-growth.txt
export PYTHONPATH="$PWD/src"
python -m pytest -q tests/test_growth.py tests/test_regrowth.py
python scripts/evaluate_growth.py
python scripts/check_growth_rates.py
python scripts/plot_growth.py
python -m streamlit run app/growth_twin.py
```

In replay mode pick a line, well, last observed day and target. The current
well and five others in its column stay out of training and calibration.
Only the prefix enters the twin. Check **Show subsequent measurements** to
see the forecast error. Add one observation by moving the last-day slider.
The display rebuilds that prefix without using later values. A day 14 origin
is available for illustration only. The study evaluated origins 5, 7, 10 and 12.

**A genuinely new sample.** Choose *Enter a new series* and supply equivalent
diameters in pixels for days 0, 3, 5 and optionally 7, 10, 12, 14 in order.
Do not skip days or mix scales. Compute each diameter as twice the radius from
the same mask definition. The dashboard uses all 30 reference wells of the
matching line. It screens for near-identical archived prefixes but cannot
verify the origin of a new series. Its interval is empirical and transfer
to a new experimental batch is untested.

## Update in Python

This minimal example evaluates a held-out sample. The general growth engine
only needs an ordered grid and a bank of matching, complete radius histories.
Every call to observe checks the expected time, settles any stored forecasts
for that time, then updates the latent state. The API takes radii in pixels.
The new-series dashboard takes diameters.

```python
import pandas as pd
from digital_twin.growth_validation import fit, matrices, outcomes, references

meta, radii = matrices(pd.read_csv("data/external/growth/plate21.csv"))
uid = "FaDu/07B"
archive = fit(radii, references(meta, uid))
twin = archive.start(uid)
for t in (0, 3, 5, 7):
    twin.observe(t, radii.loc[uid, t])
forecast = twin.forecast()
print(twin.state())
print(outcomes(forecast[-1]["prediction"], radii.loc[uid, 7], 17 - 7))
print(twin.observe(10, radii.loc[uid, 10]))
print(twin.forecast()[-1])
```

The diameter is circular-equivalent, not a longest clinical axis. Percentage
change is relative to the last measurement. The speed averages boundary change
over that same interval. A negative value means contraction of the measured
region. No conversion to micrometres is made. Neither area nor speed is an
independent cellular assay. Estimated velocity SD belongs to a Gaussian
working model. The displayed diameter band instead uses held-out residuals
within the training columns.

## Rebuild from source images

The optional data-backed route uses network access and takes longer. With
the full project installed (see root README), run the following in a fresh
checkout. Raw images and local runs are ignored by Git. The original download
script also logs downloads in data/manifests/download_log.json.

```bash
python -m pip install -e ".[dev,app,gbm]"
python scripts/prepare_growth.py plate21 --download
python scripts/download_datasets.py a549_mv3 mdck
python scripts/prepare_mv3.py
python scripts/prepare_growth.py mv3
python scripts/evaluate_mv3_search.py
python scripts/evaluate_growth.py
python scripts/check_growth_masks.py --download
python scripts/check_growth_rates.py
python scripts/plot_growth.py --images
python -m pytest -q -rs
ruff check .
```

The optional H1 comparison uses separate S-BIAD1637 mask pairs for an
outline stress test. It is not a second plate of growth outcomes. Re-run a
download after a transient archive error. Never fill gaps by interpolation.
Use the full legacy requirements for the complete historical test suite.

## Results and audit trail

All files below are in [reports/experiments/growth](../reports/experiments/growth).

- **design.md** records the choices made before scoring.
- **summary.csv**, **horizons.csv** and **paired.csv** give overall, per-line,
  time-specific and paired comparisons. The RMSE column averages one RMSE per
  well. The other absolute errors average issues. Rates are px/day for the plate
  and px/hour for MV3. pp denotes percentage points. For the primary result
  select study plate21, group all and origin 7. Original gives the first analysis before removing edge objects. The final
  plate21 analysis uses the corrected traces. Low and high refit every fold
  after changing the mask threshold. Transfer uses the opposite line.
- **folds.json** lists reference IDs by target. Low and high use the same IDs
  as plate21. Predictions contain actual, initial, last observed and forecast
  radii in pixels. The lo and hi fields are empirical limits for the twin.
- **plate21_states.csv** and **mv3_states.csv** give sequential estimates and
  model SDs. Velocities describe the preceding interval. **simulated_velocity.csv**
  is a software check with known latent rates, separate from the experiments.
- **mask_audit.csv** compares the plate rule to H1 on the existing test images.
  **outlines.png**, **forecasts.png** and **comparison.png** show source
  outlines, examples and the method comparison, respectively.

## Regrowth is a separate endpoint

The optional command below downloads the 21.6 MB public Short_Range.csv
from the same source and verifies its SHA-256. It never uses the size
forecast or plate 21. The stored per-well output allows offline inspection.

```bash
python scripts/evaluate_regrowth.py --download
python -m pytest -q tests/test_regrowth.py
```

[Regrowth design](../reports/experiments/growth/regrowth_design.md) records
the experiment split and fixed models. The script writes regrowth_predictions,
regrowth_summary and regrowth_gain CSVs. The event is the presence of a
recorded DaysofRelapse. It is an in-vitro outcome with the source's follow-up,
not a clinical definition or a patient prediction. The column day5 gives a
laboratory-model score from data through day 5. Earlier columns show how the
score changes when fewer image features are available. The growth dashboard
does not display these as individual risks because of the within-arm results.
