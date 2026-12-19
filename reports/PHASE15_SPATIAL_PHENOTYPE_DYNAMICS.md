# Phase 15 — Spatial phenotype and temporal invasion dynamics

## Scope

Phase 15 adds two related layers to the Track B MV3 bright-field spheroid analysis:

1. **Spatial phenotype:** geometry and spatial distribution of image-texture-positive regions.
2. **Temporal dynamics:** interval-average apparent phenotype rates, finite-difference accelerations, and conservative prefix-only slope-change candidates.

These layers complement the existing core-radius and texture-occupancy outputs. They are descriptive image phenotypes, not a new mechanistic cell-density state and not a replacement for the validated repo_decelerating forecast baseline.

## Stage 1 — Spatial phenotype

### Frozen coordinate system

For each spheroid, the connected core mask is measured in frame zero. Its centroid \((c_y,c_x)\) and effective radius

\[
R_0 = \sqrt{A_0/\pi}
\]

are fixed for all frames in that spheroid. Every radial and angular measurement is referenced to this frame-zero coordinate system; later images do not recenter or rescale the observations.

Each frame is processed independently with the existing local-texture classifier at the registered multipliers \(k\in\{2.5,3.0,3.5\}\). The mean across these thresholds is reported, with the between-threshold standard deviation retained as **segmentation-threshold sensitivity only**. It is not a standard error, confidence interval, or calibrated measurement uncertainty.

### Core geometry

The connected core mask yields:

- effective core area and radius in px² and px;
- a grid-edge estimate of perimeter in px;
- circularity \(4\pi A/P^2\), capped at one to avoid pixel-grid values above the continuous geometric bound;
- solidity, defined as core pixel area divided by the area of its convex hull;
- covariance-based aspect ratio and eccentricity of the core pixel coordinates.

These descriptors refer to the connected projected core selected by the repository's existing image mask. They do not measure a 3-D spheroid surface.

### Radial profile

The valid image interior is partitioned into fixed annuli whose edges, relative to \(R_0\), are

\[
0,\ 0.75,\ 1,\ 1.25,\ 1.5,\ 2,\ 2.5,\ 3,\ 4.
\]

For annulus \(j\), the radial profile is the fraction of valid pixels classified as texture-positive:

\[
P_j(t)=
\frac{\sum_{(x,y)\in\Omega_j}M_t(x,y)}
{|\Omega_j|}.
\]

The profile retains spatial information that a single whole-image occupancy fraction discards. Texture beyond \(4R_0\) is separately recorded as an outside-range fraction rather than silently assigned to the last annulus.

### Angular distribution and front heterogeneity

The outer annulus from \(R_0\) to \(4R_0\) is divided into 12 equal angular sectors. Sector occupancy is the fraction of valid pixels classified as textured in each sector. The angular anisotropy coefficient is the standard deviation of these 12 sector fractions divided by their mean, when there is sufficient outer-annulus texture.

A second heterogeneity descriptor is the coefficient of variation across sector-specific 90th-percentile texture radii. A sector is included only when it contains at least five texture-positive pixels. These are image-plane descriptors, not inferred cell trajectories or migration directions.

### Dispersion diagnostics

The module also reports:

- fraction of texture-positive pixels outside a two-pixel dilation of the connected core;
- number of non-core texture components after one closing operation, excluding components smaller than five pixels;
- maximum centre-to-texture distance outside the core neighbourhood;
- per-frame edge-censoring diagnostics.

The component and dispersion outputs are sensitive to image texture, debris, focus, and thresholding. They should be checked against raw-frame overlays during interpretation.

## Stage 2 — Temporal invasion dynamics

For each scalar phenotype \(z(t_i)\), the app computes interval-average velocity

\[
v_i = \frac{z(t_{i+1})-z(t_i)}{t_{i+1}-t_i}
\]

at the interval midpoint. Acceleration is the finite difference of adjacent interval velocities divided by the difference in their midpoint times.

For core and extent radii, velocity is reported in px/h and acceleration in px/h². For bounded fractions and dimensionless descriptors, the units are the corresponding fraction or descriptor per hour and per hour squared. These are rates of image-derived measurements, not single-cell migration speeds.

### Candidate slope changes

Each registered forecast origin is analyzed independently using only its revealed prefix. For each eligible scalar series, a linear null model is compared with a continuous one-breakpoint hinge model:

\[
z(t)=a+bt+c\max(0,t-\tau).
\]

The breakpoint is searched over candidate times with at least four observations on either side. The hinge fit is selected only when its BIC improves over the linear model by at least six. A detected breakpoint reports the two fitted slopes and its time.

The detector allows at most one breakpoint. It is deliberately conservative and does not infer a named biological regime. A candidate may reflect segmentation, focus, illumination, or texture changes, and should be treated as a prompt for visual review rather than proof of a biological transition.

## Leakage and evaluation protocol

- The spatial origin and scale are determined from frame zero only.
- Each frame's image descriptors are computed independently; no temporal smoothing, future-informed normalization, or cohort-trained feature selection is used.
- In the interactive app, image extraction and all temporal summaries are limited to frames \(0,\ldots,k\) at the selected origin \(k\).
- The raw-image evaluator uses the existing Phase 13 image-QC gate and records the complete QC audit.
- It computes prefix-only temporal summaries at the frozen origins [4, 8, 12, 16].
- The evaluator is descriptive and fits no predictive model; it does not use target future frames for any fitting or selection and makes no forecast-performance or model-promotion claim.
- The raw output is written to reports/experiments/phase15/spatial_phenotypes_real_evaluation.json.

## Limitations

The current dataset contains 15 usable MV3 spheroid series after QC, with bright-field images and no verified physical pixel calibration. Thus all lengths remain in pixels. Bright-field texture is not a validated cell segmentation: the outputs must not be interpreted as cell count, cells per area, cell density, cell mass, viability, collagen remodelling, or 3-D volume/shape. No individual cells are tracked. Threshold spread is sensitivity analysis, not probabilistic uncertainty.

The feature set is intentionally interpretable and not used as a high-dimensional predictor with this small cohort. The primary future-radius forecast remains the best validated baseline until a separate leakage-safe held-out comparison establishes improvement.
