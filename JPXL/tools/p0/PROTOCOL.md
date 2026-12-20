# P0 encoder comparison

Run on dedicated high-memory Colab CPU runtimes only. Use 4 physical cores, no concurrent jobs, a warm file cache and one new process per encode. No local timing or cross-host wall ratios. Use the 0.4 checkout with Rust 1.97.1, Cargo.lock, release defaults, native Linux GNU target, debug sections stripped, and no PGO. Pin every executable and the canonical image manifest. Keep raw inputs outside Git.

## Sampling

Freeze the manifest before rating candidates. Source families join derivatives, crops and expanded precision. Keep the December RGB8 A-v2 and B-v2 panels and 19 lossless E-v2 cases at original resolution. Extra development cases cover the 4 and 12+ MP bands, text, line art, synthetic gradients, saturation and paintings. Small botanical images from TF Flowers are a separate narrow stratum, capped at one photograph per credited Flickr account. Indices 07–10 per species form a sealed 20-family holdout excluded from all fitting, rule selection and threshold changes. Report the existing panel and the larger matrix separately. Do not use this holdout to generalize about screens.

For the lossy RGB8 matrix, measure each JPXL Fast and Balanced preset at 0.25, 0.5, 0.75, 1, 1.5, 2 and 3 bpp and separately at Q50, 65, 75, 85, 90 and 95. Leave quality routing at its default. The bitrate path has no such competition. Compare against cjxl e3, 5, 7 and 9 at distances 0.5, 0.75, 1, 1.5, 2, 3, 5 and 8. Primary effort is 7. Compare lossless e1–9 with all four cjxl efforts at distance zero. Preserve alpha including hidden color. Use equal-source sample comparisons at native depth.

## Checks and statistics

The original 121-image lossless panel contains only one flat-edge, two diagram and two difficult-photo families. A separate class coverage check adds the remaining two edge crops, the schematic and noise, all from the frozen manifest. Report those three class statistics using the augmented panel. Keep all primary aggregates, the holdout and the December 19-image comparison unchanged.

Both decoders must accept each stream. Score the same djxl PPM through the frozen jpxl-score compare command, treating rust-av SSIMULACRA2 as the primary external measure. Retain the internal score, predictor verification, Butteraugli maximum and p3. Never replace failed output with a different setting. Record exit codes, target adherence, and all failed or unsupported rows. Report joint coverage and exclusions. Under 90% family coverage or any missing timing anchor leaves that comparison open.

Prune dominated points by increasing actual bytes and retain strictly improving scores. Fit monotone cubic Hermite interpolation to log rate versus independent quality. Integrate on the intersection only with at least four retained points on both sides. Report signed percent byte difference. Negative favors JPXL. Report median, mean, p95, worst and class medians. Summarize within image then family. Use geometric mean bytes for lossless. Paired 95% percentile bootstrap by source family uses 2,000 draws and seed 42. In same-time diagnostics match the nearest measured wall within 5%, then report score and byte deltas. Show gaps if there are no matches.

## Timing

Follow-up rule recorded after the initial panel exposed scores beyond the measured cjxl range. For every unmatched anchor retain the original result and run a separate comparison adding actual distances 0.01, 0.125, 0.25 and 0.375 before bracketing. Keep the same 0.5-point tolerance, pairing, confidence and stopping rules. Do not pool the extended runs with the original timing table or change the compression grid.

Before the first timing run, retain the 14 original anchors and add the first development image in each extra collection (painting and botanical) as lossless e1 controls. These two bring the timing panel to 16 and cover the remaining classes. All 16 are subject to the same repetition and precision checks.

The primary settings are the PANEL map in run.py. For lossy anchors first look for the nearest cjxl e7 score within 0.5 point, tie-breaking by fewer bytes then smaller distance. If necessary bisect the bracketing distances for up to eight additional trials, with no extrapolation. Preserve the nearest unmatched pair as diagnostic only. For lossless use e7 d0. Run untimed calibration first, then alternating ABBA and BAAB blocks for 12 pairs at four threads per setting plus single-thread controls. Include encoder-side verification, exclude decode and scoring by the harness. Check immutable input and binary hashes before timing. Verify every timed stream against its decoded calibration hash or recheck the pixels and scores for controls.

Report median paired wall ratio, minimum, MAD, MP/s, peak RSS, host, load, memory and swap. Reject runs under pressure. Require the paired median timing CI half-width to be at most 5% of the estimate for each primary anchor. Extend noisy anchors to 24 then 48 pairs. Report unresolved noise explicitly. Timing uncertainty is resampled by paired block within an anchor. Between-image variability is reported separately. Run traces and stage profiles outside timing. Unknown work remains unassigned.
