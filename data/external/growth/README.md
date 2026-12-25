# Projected size measurements

The compact files are derived observations, with integer times and pixel units.
Neither contains simulated trajectories or patient records. The size experiment never reads relapse labels. A separate regrowth analysis
uses the recorded event fields only to define and score its binary outcome.

## Plate 21

[Pejman Shojaee, BioImage Archive S-BIAD2312](https://doi.org/10.6019/S-BIAD2312)
(CC0), *Predicting treatment response of tumor spheroids from radiomics analysis
of post-treatment dynamics*. The archive maps plate, well and day to a PNG.
The pinned Long_Range.csv (SHA-256 in scripts/prepare_growth.py) has 5,042 wells.
Identifiers, heating time, dose and CEM43 define the selection. The published
first-order energy is checked against the sum of squared intensities of each
PNG for provenance only. Plate 21 has zero dose,
zero heating duration and zero CEM43. No choice uses the outcome fields. The
source RT field is not interpreted as a radiation dose. The study has multiple
conditions. Only this plate enters the size model.

The original 1,300 × 1,030 grayscale images supply the measurements, not
whole-field radiomics. One row per image in plate21.csv. The prefix before the
slash is the cell line and the suffix is the original well. Block is column.
File and decoded pixel SHA-256 values allow independent checks. The time unit
is days. A px-to-length calibration specific to these files was not established.
For each image, apply a Gaussian filter of 4 px SD. Threshold at the 0.1st
percentile plus 0.40 times the gap to the 90th percentile. Fill holes and take
the largest complete 4-connected dark component that does not
touch the image border. The planned original method also considered border
components. A post-scoring review identified six day-zero corner artifacts.
The original radii at all three thresholds remain in the original_* columns.
The border_replaced flag records changed nominal measurements. The threshold is fixed across all
times and wells. No temporal smoothing of the measurements is performed.
Area is the pixel count and radius is sqrt(area / pi). Low and high radii
repeat the entire operation at 0.35 and 0.45. They describe sensitivity,
not error bounds. Other columns are centroid coordinates, fill fraction in
the bounding box, width-to-height ratio and an edge flag. A replaced border object or a threshold
span over 5% of the nominal radius triggers a descriptive review in the app.
This post-design rule does not exclude wells or alter any predictions.

## MV3

[van der Net, Rahman et al., 4TU.ResearchData](https://doi.org/10.4121/3af75b5a-db30-419c-97ab-a5f632812a6c)
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include
frame-local connected-texture segmentation, conversion to radius and export
of QC flags. See docs/MV3_ONLINE.md. One row per qualifying MV3 frame. Time
is in hours. Blocks are whole spheroids. The archive has 17 full series,
of which two (MMP inhibitor S1 and S3) fail the original hour 0–4 QC screen.
All later observations of qualifying series are retained, including edge
flags. A connected component can fragment or switch, particularly in TGF-β.
This definition differs from the plate 21 dark outline.

## Rebuild

See [the run guide](../../../docs/GROWTH.md). Existing pinned files are
checked on rebuild. No raw image download is needed for routine evaluation.
