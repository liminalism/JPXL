# JPXL 0.4 encoder baseline against libjxl 0.13.0

Measured on 2026-12-19 in two Colab high-memory CPU sessions. JPXL used the 0.4.0 workspace at `227b1a6` built with Rust 1.97.1 and the locked release profile. Both hosts had an AMD EPYC 7B12, 50 GiB RAM and four physical cores pinned to CPU IDs 0–3. Each comparison kept both encoders on the same host. The dedicated timing panel used one host. See the [protocol](../../../tools/p0/PROTOCOL.md), [replay instructions](../../../tools/p0/REPLAY.md) and [capture hashes](hashes.txt).

## Compression

The primary statistic is the family median percentage change in bytes at equal independent SSIMULACRA 2, compared with cjxl effort 7. Negative values favor JPXL. Each curve uses actual bytes and only the shared quality interval. Every row has at least 90% family coverage. The confidence intervals resample source families.

| JPXL input and effort | Usable families | Median BD-rate | 95% interval | Mean BD-rate | December panel median |
|---|---:|---:|---:|---:|---:|
| Bitrate, Fast | 114/116 | −5.18% | −6.00 to −3.16% | +24.74% | +11.22% |
| Bitrate, Balanced | 111/116 | +5.50% | +2.36 to +7.56% | +19.14% | −0.63% |
| Quality, Fast | 109/116 | −5.64% | −6.88 to −4.27% | +6.13% | +1.96% |
| Quality, Balanced | 109/116 | −1.25% | −2.46 to −0.26% | +3.05% | +1.95% |

**The mix matters.** Small botanical images and paintings account for 87 of 117 lossy inputs. The sealed 20-family holdout contains botanical photographs only. The December columns use the original nine bitrate images and eight quality images where integrable. The independent December replay using the historical numeric integration reproduced +11.229% and −0.622%. The table uses exact Hermite integration. Text and UI have a long tail. At fixed bitrate, Balanced used 51% more bytes at equal score on text over a flat background, 15% more on UI patches and 606% more on the terminal graphic. The quality-mode UI curves have few usable examples. Avoid broad class claims from them.

[Lossy effort grid](p0-lossy.csv) · [Per-image overlap and rates](p0-per-image.csv) · [Excluded curves](p0-exclusions.csv) · [Fixture identities](p0-fixtures.csv)

## Balanced controller

All 1,638 fixed-budget encodes stayed below or at the ceiling. Fast undershot its allowed band in 18/819 and Balanced in 228/819. In the original 63 Balanced cases, 22 triggered a fresh structure search. Those cases consumed 166.24 of 206.98 seconds (80.3%) and contained all 15 remaining band misses. The five high-rate UI and high-contrast cases alone took 125.38 seconds. This association includes all work on those images. It does not measure the incremental cost of a rescue. The single-pass 13.38 s p95 is diagnostic. Repeat paired comparisons for any optimization claim.

All 88 traced streams matched the grid. The [controller rows](p0-balanced.csv) include final bytes, cap, underfill and elapsed seconds. The [stage table](p0-phases.csv) distinguishes traced CLI work, separate bench counters and native Modular diagnostics. A separate native CLI in a disposable checkout enabled existing counters for four non-P6 inputs and produced identical streams. Its times do not enter the speed comparison. Unattributed time includes process overhead.

## Speed and memory

All 16 timing anchors met the 0.5-point independent score tolerance or lossless equality. Three needed a supplementary lower-distance cjxl sweep. The original unmatched rows remain in the [paired results](p0-paired.csv). Use the matched row per image. The 324 matched pairs each time the two encoder commands alone. Ratios below one favor JPXL. All paired median 95% intervals passed the relative half-width limit of 5%.

| Case | Wall ratio | Byte ratio | Peak RSS ratio |
|---|---:|---:|---:|
| Café, Fast Q85 | 1.92 | 0.90 | 2.80 |
| Crowns, Balanced Q85 | 2.26 | 0.98 | 3.87 |
| 15.5 MP, Fast 1 bpp | 0.68 | 0.96 | 2.43 |
| UI patches, Balanced 1 bpp | 5.71 | 1.09 | 2.53 |
| Text on flat, Fast 0.5 bpp | 0.77 | 1.90 | 0.90 |
| RGBA16, Modular e7 | 7.72 | 0.90 | 3.59 |

All 744 timed streams including diagnostics matched the calibrated outputs. All 38 single-thread controls matched the corresponding four-thread streams. The original Python wait4 readings had a memory floor on small images. The table uses 456 independent GNU time peak-RSS samples with hash checks. The [equal-time screen](p0-time-screen.csv) is sparse because most settings have no observed timing within 5%. It cannot establish preset-wide speed parity.

## Fidelity and lossless

All 6,786 lossy encodes and 1,573 primary lossless encodes passed both decoders. Every lossless output matched the original samples. The 52 supplementary lossless rows add three-family coverage to the edge, diagram and difficult-photo classes without changing the primary ratios. All 102 overlapping calibration replays matched the grid hashes and external scores exactly.

All 1,404 verified-quality encodes reported meeting the internal floor. After djxl reconstruction, the JPXL scorer fell below target in 24/702 Fast and 19/702 Balanced cases. Independent rust-av missed 99 and 101 respectively. The largest external deficit occurred on a 256×80 painting at Balanced Q85. JPXL reported 85.853, the internal scorer on djxl pixels measured 85.824 and rust-av on those same pixels measured 65.566. This isolates a scorer disagreement on that case. Its numerical cause remains unverified.

Across 117 lossless source families, geometric mean size relative to cjxl e7 was +44.46% for JPXL e1, +4.32% for e5, −0.29% for e7 and −2.34% for e9. The e7 interval spans −10.27% to +8.91%. Its original 19-image advantage of 7.15% falls to a 1.14% deficit on the botanical holdout. See the [complete lossless effort grid](p0-lossless.csv).
