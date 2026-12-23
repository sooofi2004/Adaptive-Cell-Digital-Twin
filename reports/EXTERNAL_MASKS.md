# How well does the image measurement transfer?

**The frozen MV3 texture mask overestimated the FaDu radius.** A separate
dark-core measurement reduced the median absolute percentage error from
145.7% to 29.1% on the same 108 follow-up images. In 45 images its
intersection over union (IoU) with the human mask was still below 0.5.
Keep the FaDu measurement experimental and review the outlines.

These are single-image measurements from a different laboratory and cell
line. They provide no estimate of the MV3 selector's forecast error on an
independent cohort. The [MV3 comparison](MV3_VALIDATION.md), reference bank,
measurement settings and replay defaults are unchanged.

## 1. Frozen measurement on 104 test images

[Streller et al. (2025)](https://doi.org/10.1093/gigascience/giaf027)
published bright-field spheroid images and human segmentations in the
[BioImage Archive](https://doi.org/10.6019/S-BIAD1637) under CC0.
We used all 104 original FaDu test images with expert H1 annotations.
We compared the existing core mask at window 7 and k = 3 with both
existing sensitivity settings and a simple dark-object Otsu baseline.

| Method | Mean Dice | Median Dice | Median IoU | Median absolute radius error | IoU < 0.5 |
|---|---:|---:|---:|---:|---:|
| MV3 default | 0.352 | 0.304 | 0.179 | 190.8 px · 129.4% | 94/104 |
| k = 2.5 | 0.330 | 0.285 | 0.166 | 202.2 px · 132.4% | 96/104 |
| k = 3.5 | 0.354 | 0.304 | 0.180 | 182.5 px · 122.8% | 94/104 |
| Otsu | 0.544 | 0.619 | 0.448 | 87.1 px · 49.4% | 62/104 |

Both the default and Otsu had positive mean signed error (+167.3 and
+99.5 px). Changing k within the existing range did little to resolve
the discrepancy. For example, on test image `102_t.png`, the default
mask missed the annotated region entirely despite returning a finite
radius. A plausible radius alone cannot establish a correct outline.

[Per-image scores](experiments/external_masks/scores.csv) ·
[Summary and quartiles](experiments/external_masks/summary.json)

## 2. Follow-up on 108 separate validation images

We designed the FaDu-specific method after seeing the original test
results. We used 32 of 883 training images for calibration, choosing
every 28th in numeric order starting with the first. On each smoothed
image, the method finds the largest filled component below a cutoff
between two intensity percentiles. The best mean training Dice was
0.829 at a fraction of 0.15. We fixed that value and compared all three
methods on the archive's full 108-image H1 validation split. No follow-up
score uses one of the 104 test images.

| Method | Mean Dice | Median Dice | Median IoU | Median absolute radius error | IoU < 0.5 |
|---|---:|---:|---:|---:|---:|
| MV3 default | 0.286 | 0.276 | 0.160 | 198.5 px · 145.7% | 105/108 |
| Otsu | 0.472 | 0.485 | 0.320 | 111.3 px · 76.7% | 90/108 |
| FaDu dark core | 0.699 | 0.728 | 0.573 | 40.6 px · 29.1% | 45/108 |

The dark-core method had higher Dice and smaller absolute radius error
than both comparators on all 108 paired images. Its mean signed radius
error remained +41.9 px. It measured 172.3 px on validation image
`148_t.png` against a human radius of 63.9 px. This follow-up is
exploratory. The training and validation images share a study, and the
human outline and the MV3 connected texture region can represent
different boundaries. Do not rank methods across the two tables.

[Paired follow-up scores](experiments/external_masks/transfer/scores.csv) ·
[Training curve and validation summary](experiments/external_masks/transfer/summary.json)

## Reading and reproducing the results

Dice is twice the overlap divided by the sum of both mask areas. IoU is
overlap divided by union. Both range from 0 to 1. Radius is √(area / π) in pixels.
Absolute percentage error uses each human radius as denominator. The pixel
and percentage errors in each row are separate medians. All images carry equal weight.
No prediction was empty. Counts describe images. Repeated views of a
specimen can be correlated, so image counts cannot serve as independent
replicate counts. The review cutoff is descriptive.

The [archive file index](https://www.ebi.ac.uk/biostudies/api/v1/files/S-BIAD1637)
identified each pair using the image's annotation path, the mask's
source image, H1 and the split. We checked all 488 PNGs against the
listed sizes and recorded local SHA-256 digests in the
[test](../data/manifests/S-BIAD1637-test.csv) and
[follow-up](../data/manifests/S-BIAD1637-transfer.csv) manifests.
All 244 decoded grayscale images were distinct and 1300 × 1030 pixels.
The raw files stay outside Git. Filenames are scoped to each archive
directory and do not encode a usable hourly sequence.

[Protocol](experiments/external_masks/protocol.md) ·
[Interactive plot and reproduction commands](../docs/MV3_ONLINE.md#inspecting-the-independent-fadu-mask-evaluation)
