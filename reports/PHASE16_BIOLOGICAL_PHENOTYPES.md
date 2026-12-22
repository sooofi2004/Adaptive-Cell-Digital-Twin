# Phase 16 — Tumour biology phenotypes and independent oxygen-zone reference

## Aim

Extend Track B with interpretable tumour-relevant image phenotypes while
introducing a separately curated biological reference dataset. The existing
MV3 forecasting model and Track A/MDCK and Track C/GBM code paths are not
replaced.

## New MV3 image phenotypes

### Invasion burden

For each bright-field frame, let (M_t) denote texture-positive pixels,
(C_t) the connected-core mask and (D_t=M_t\setminus\mathrm{dilate}(C_t,2))
the dispersed texture outside the two-pixel core neighbourhood. The new
invasion-burden proxy is

[
B_{inv}(t)=\frac{|D_t|}{|C_t|}.
]

It is an image-area ratio. It is not cell count, cell density, or a cell
migration rate. It complements the existing dispersed-texture fraction, whose
denominator is all texture-positive pixels.

### Projected core-area growth

The prefix-only temporal summary now includes

[
\mu_A(t_i)=
\frac{\log A_{core}(t_{i+1})-\log A_{core}(t_i)}
{t_{i+1}-t_i},
\qquad
T_{2D}=\frac{\log 2}{\mu_A}
]

when the estimated rate is positive. (T_{2D}) is a projected image-area
doubling time, not a cell-number doubling time or a direct proliferation assay.

### Directional outer-front dynamics

Sector-specific (q_{0.90}) texture radii are differentiated across consecutive
revealed frames to produce apparent front velocities (px/h). Positive sector
velocities are combined as circular vectors to estimate a directionality index
in [0,1] and a preferred image-plane direction. The cosine similarity between
successive reliable preferred directions is summarized as directional
persistence. These measures describe the image front and do not track
individual cells.

The front-radius bug from the previous implementation is corrected: the
sector-specific q90 radius now uses only valid outer-annulus pixels. Interior
texture can no longer contaminate the outer-front roughness estimate.

## QC-aware descriptive summaries

Primary last-frame descriptive summaries exclude frames flagged as edge-censored.
The report retains the all-usable median/range as a sensitivity summary and
reports the censored/uncensored counts for each feature. Edge flags remain
image-QC observations and are not interpreted as biological outcomes.

## Independent biological reference dataset: oxygen-zone melanoma spheroids

Three processed workbooks for WM164, WM793b and WM983b melanoma spheroids are
vendored under `data/external/oxygen_adaptation/raw/`. They contain outer,
growth-inhibited and necrotic radial measurements in micrometres, together with
cell-line, condition code, day, experiment, replicate and source `Keep` fields.
The importer applies the authors' `Keep == 1` rule before cohort summaries,
while retaining all source rows and flags in the CSV audit.

For validated radial ordering
(0\le R_{nec}\le R_{inh}\le R_{out}), the importer derives the 2-D
cross-sectional area proxies

[
f_{nec}=(R_{nec}/R_{out})^2,
\quad
f_{inh}=(R_{inh}^2-R_{nec}^2)/R_{out}^2,
\quad
f_{rim}=(R_{out}^2-R_{inh}^2)/R_{out}^2.
]

For valid pimonidazole radii
(0\le R_{PIM,in}\le R_{PIM,out}\le R_{out}), it also derives the
pimonidazole-labelled band area ratio and band width. Invalid radial order is flagged; affected derived fields remain missing and are
not clipped or imputed. If the optional PIM inner-radius column is absent from a
workbook, PIM-derived outputs remain missing for that source rather than being
fabricated. The import summary records workbook headers and source availability. Condition
codes are mapped to author-defined oxygen scenarios using each cell line's
MATLAB script. Codes can belong to more than one scenario because baseline
conditions are shared; WM983's source script defines three scenarios, whereas
WM164 and WM793b define five.

These are 2-D geometric proxies, not cellular fractions, oxygen concentrations,
viability scores or 3-D volume fractions. The source workbooks are processed
measurement tables, not raw microscopy images. They are retained as an
independent reference and are not merged with MV3 or used to train the MV3
longitudinal forecaster. Repeated experiment/replicate labels are preserved,
but trajectories are not assumed unless sample identity across days is verified.

Source: Murphy et al., *PLOS Computational Biology* (2023),
DOI: 10.1371/journal.pcbi.1010833; author repository pinned to
`4ccd486c7f7a4071047ee5f82d96b66a1d59f9c4`. See
`data/external/oxygen_adaptation/README.md` for attribution and provenance.

## Validation

- Unit tests cover geometric formulas, radial-order failure, missing PIM
  measurements, prefix-only dynamics, directionality and the outer-annulus
  front-radius regression.
- GitHub CI runs the unit suite and the Excel import pipeline.
- The raw MV3 benchmark remains a separate evaluation; adding these features
  does not imply a forecast-performance improvement or model promotion.
