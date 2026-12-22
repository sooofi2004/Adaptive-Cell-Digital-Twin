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

## Audit revision: `mv3_spatial_phenotype_v3`

Version 3 adds validity fields and changes two definitions. The forecast engine, its
inputs and all registered benchmark outputs are unchanged.

| Point audited | Finding | Change |
|---|---|---|
| Invasion burden | The ratio diverges when the core shrinks, as in TGF-β series | Never clipped or blanked. New flag `invasion_burden_denominator_ok` (core ≥ 0.25 of its frame-0 area; the threshold is a chosen convention) and new absolute companion `dispersed_texture_area_px2` |
| Outer-annulus q90 | Correct: only valid outer-annulus pixels enter | The regression test stays |
| Angular occupancy | A sector without any valid pixel counted as 0 | **Definition change:** it is missing (NaN) and left out of `angular_occupancy_cv` |
| Directionality | Computed from as few as one measurable sector | **Definition change:** index and heading are missing below max(4, half of the sectors). New `directionality_status`, sector counts, sub-pixel flag and permutation p |
| Velocity | Apparent image-front speed in px/h | Labels unchanged; no µm calibration exists |
| Doubling time | Projected core area, not cell number | Labels unchanged |
| Prefix invariance | The earlier test could not fail | Test now alters the future frames and compares the prefix; it fails if the centre is taken from the last frame |
| Edge censoring | `frame_edge_clipped` ignores a core that touches the border | Reported separately as `core_touches_border`; the primary summary still uses `frame_edge_clipped` |
| Texture thresholds | The spread over k = 2.5, 3.0, 3.5 is a sensitivity range, not a confidence interval | New `n_thresholds_finite` gives the number of thresholds behind each median |

**The directionality index is biased upwards.** For 12 sectors with independent
zero-mean Gaussian velocities, so no direction at all, its median is 0.38 and its 95 %
quantile is 0.78 (200,000 draws). The threshold of 0.15 used to accept a heading is
exceeded in 90 % of such draws
(`tests/test_spatial_phenotype.py::test_directionality_index_is_biased_without_any_direction`).
The index must not be read as evidence of directed invasion without
`directionality_permutation_p`. That p-value treats neighbouring sectors as exchangeable,
which makes it too small when they are correlated, and it is not corrected for multiple
intervals.

Remaining limitations:

- The core is the largest connected textured component in each frame. Nothing checks
  that it is the same object as in frame 0; after disintegration it may be a fragment.
- The core mask includes the image border, while dispersed texture is limited to the
  valid interior.
- Which series are eligible is decided from whole series (`classify_series_qc`), so
  cohort selection is retrospective even though each feature uses only its prefix.
- Texture is not a cell label. None of these features was validated against manual
  segmentation, fluorescence or cell counts.

### Result on the real MV3 images

Workflow run [51126003781](https://github.com/sooofi2004/Adaptive-Cell-Digital-Twin/actions/runs/51126003781)
(commit `ae85aef`, `configs/phase13_final_twin.yaml`; numbers printed by
`scripts/report_spatial_phenotypes.py`): 15 of 17 spheroids usable, 390 frames. Of these,
56 are edge-clipped, 50 have a core that touches the border and 45 have a core below the
denominator threshold.

Medians at the last frame, spheroids that are not edge-clipped there:

| Feature | Control (n = 3 of 5) | MMP inhibitor (n = 5 of 5) | TGF-β (n = 4 of 5) |
|---|---|---|---|
| Invasion-burden ratio | 0.059 | 0.132 | 4.08 |
| Dispersed texture area (px²) | 4696 | 7533 | 4338 |
| Angular occupancy CV | 0.461 | 0.272 | 0.604 |
| Front roughness CV | 0.117 | 0.213 | 0.157 |

- **The high TGF-β burden ratio reflects core loss.** The dispersed area itself is not
  larger than in the control. The ratio alone must not be read as more invasion.
- **No clear evidence of directed front motion.** Over 240 hourly intervals (15 spheroids,
  up to frame 16) the index is at least 0.15 in 224 (93 %), about what noise gives (90 %).
  The permutation p is at most 0.05 in 19 (7.9 %; 5 % expected by chance), and intervals
  within a spheroid are not independent.

These are descriptive summaries of three to five spheroids per condition. No test was
planned or made.

## Audit of the oxygen dataset

`python scripts/import_oxygen_adaptation_data.py` reads 511 rows (WM164 168, WM793b 219,
WM983b 124). All 511 have `Keep == 1` and a valid radial order, and every condition code
maps to at least one scenario, so the exclusion rules change nothing in this release.

- **PIM band.** Valid for 168 rows, all WM164. In 31 of them both PIM radii are 0; the
  workbook does not say whether that means no labelling or no measurement.
- **Replication.** Each workbook lists a single experiment ID, so there is no
  replication at the experiment level and no between-condition test is reported.
- **Design.** Different spheroids are measured on different days (cross-sectional).
- **Names.** `proliferative_rim_*` is the zone outside the growth-inhibited boundary.
  Proliferation was not measured here; the figures call it "outer rim". The column name
  is kept for compatibility.
- **Not verified.** The scenario mapping was not compared with the upstream MATLAB
  scripts in this audit. Reuse terms of the workbooks remain unconfirmed.

## Figures

`python scripts/generate_research_figures.py` writes the figures, captions and input
checksums to `reports/figures/research/`. Figures 4 and 5 (these phenotypes) need the raw
MV3 images and are drawn by the Phase 16 workflow, which uploads them as an artifact:

```bash
python scripts/download_datasets.py a549_mv3
python scripts/evaluate_spatial_phenotypes.py
python scripts/generate_research_figures.py --only fig4 fig5
```

## Validation

- Unit tests cover geometric formulas, radial-order failure, missing PIM
  measurements, prefix-only dynamics, directionality and the outer-annulus
  front-radius regression.
- GitHub CI runs the unit suite and the Excel import pipeline.
- The raw MV3 benchmark remains a separate evaluation; adding these features
  does not imply a forecast-performance improvement or model promotion.
