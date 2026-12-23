# External mask measurement protocol

Use the H1 test split of [S-BIAD1637](https://doi.org/10.6019/S-BIAD1637).
The unit is an image. Report all 104 image–mask pairs with equal weight.
Do not infer specimen counts or order the images into a time series.
Use the archive's original 8-bit grayscale images at native resolution.
No crop, intensity normalization, resampling, registration or parameter fitting.

- Primary measurement from the MV3 code at `994d4ed` is `occupied_mask`
  with window 7 and k = 3. Also report the existing k = 2.5 and 3.5
  sensitivity settings. Leave the default fixed.
- Use dark pixels up to and including the first Otsu maximum as a
  simple comparison. Fill holes and take the largest 4-connected
  component. A constant image yields an empty prediction.
- Compare each binary mask with the paired H1 mask (foreground 1).
  Record Dice, intersection over union (IoU), area-equivalent radius
  in pixels, signed radius error (prediction minus H1), absolute error
  and absolute percentage error. Summarize with mean and quartiles.
  Count empty predictions and flag IoU below 0.5 for review. This cutoff
  is descriptive. Keep empty predictions with radius and overlap zero.
- Stop on incomplete inputs, mismatched sizes or undefined references.
  Never silently remove a pair. This is a measurement transfer check on
  FaDu. Exclude all pairs from the MV3 forecast bank and scoring.

## Follow-up after inspecting the 104 test results

The default and Otsu both overestimated the FaDu radius on average. Treat
the original test split as seen. Do not select or report the new method
on it. Use the archive's separate 108-image H1 **validation** split once
for the following exploratory comparison. It is from the same FaDu study.

1. Select the first and then every 28th H1 training image in numeric
   order (32 out of 883). Verify disjoint image hashes across splits.
2. On native grayscale intensities smooth with a Gaussian of sigma 4 px.
   Locate the 0.1st and 90th percentiles. Use a dark-object cutoff
   between these endpoints, then fill holes and retain the largest
   4-connected component. Return an empty mask for a flat range.
3. Choose the fraction with highest mean training Dice on the grid
   0.05, 0.10, …, 0.60, using the lower fraction for exact ties.
4. Freeze this choice before evaluating the 108 pairs. Compare with
   k = 3 and Otsu on those same images using the metrics above.
   Keep the FaDu adapter separate from the MV3 replay and forecasts.
