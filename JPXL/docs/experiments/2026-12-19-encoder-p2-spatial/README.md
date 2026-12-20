# Native post-filter tile prediction on the P2 fitting families

**Retain the production starts.** One point improved median quantizer error for both presets and added 73 Fast and 61 Balanced single-probe finishes. It missed the accuracy and collection budgets and regressed individual outputs. A second point was more expensive and less accurate on this panel. Overall Q85 time intervals included parity for all four comparisons. A [separate guard](#separate-high-quality-guard) reduced independent misses but cost more bytes. Neither pilot nor the guard advanced to the development screen or holdout.

## Prediction

The two pilots share a first observation on the originally predicted plan. Errors below compare that observation with the same request's actual first full-frame score. The leave-one-family-out check subtracts the median signed bias of the other families at the same preset and target. It was diagnostic only.

| Preset | Median absolute error | Mean absolute error | p90 absolute error | Median signed bias | Median absolute error after bias check |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast | 0.986 | 1.629 | 4.369 | +0.643 | 0.834 |
| Balanced | 0.821 | 1.408 | 3.452 | +0.661 | 0.644 |

The target was below 0.35 points. Even after removing the estimated bias, typical errors were too large. The following errors are absolute log₂ scale ratios to the winning fixed-cover quantizer, with a target below 0.05 octaves at the median.

| Preset | Starting rule | Median octaves | p90 octaves | Single probe / 378 | Gains / lost hits | Total probes | Strict single probe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | Production | 0.189 | 0.654 | 87 | — | 745 | 71 |
| Fast | One point | 0.112 | 0.307 | 160 | 99 / 26 | 623 | 34 |
| Fast | Two points | 0.128 | 0.361 | 159 | 109 / 37 | 628 | 30 |
| Fast | Known winner | 0 | 0 | 323 | — | 440 | 268 |
| Balanced | Production | 0.144 | 0.608 | 100 | — | 869 | 77 |
| Balanced | One point | 0.105 | 0.316 | 161 | 99 / 38 | 697 | 31 |
| Balanced | Two points | 0.148 | 0.454 | 122 | 70 / 48 | 784 | 29 |
| Balanced | Known winner | 0 | 0 | 363 | — | 403 | 299 |

Known-winner rows describe the preceding [finalist experiment](../2026-12-19-encoder-p2-finalist/README.md). Its strict counts are comparison points. Other quantizers can give different results. Strict success requires one verified probe, the internal floor, no more bytes than either production or fixed zero, and independent SSIMULACRA 2 at least the target and both controls.

Of the 99 one-point gains in each preset, only 8 Fast and 6 Balanced gains met the strict test. Two points gave 4 strict gains on each preset. For example, 52 of 160 Fast one-point single-probe outputs grew in size relative to production and 69 scored lower independently. These failure sets can overlap.

The safe interval kept 76 Fast and 61 Balanced starts. Of the moved starts, **all 619** two-point samples gave ordered scores with no slope fallback. A positive local slope did not guarantee an accurate crossing. On the seven larger families, Balanced's original median error was only 0.025 octaves. One point moved it to 0.084 and two points to 0.109. The corresponding one-probe counts were 21, 21 and 17 out of 42.

[Prediction summaries](accuracy.csv) · [Per-case errors and flags](diagnostics.csv) · [Full sweep](sweep.csv)

## Compression and quality

All 3,024 full encodes passed the original internal target. Each of the 63 families per comparison provided at least four monotone points and overlapping independent scores. We integrated shape-preserving cubic interpolation of log size over each family's shared score interval using the P0 implementation. Negative BD-rate means fewer bytes at matched score. The same-Q column takes the median of trial/production byte ratios within each family, then the median across families.

| Preset | Pilot | Median BD-rate | p90 BD-rate | Families larger at matched score | Same-Q byte ratio | Independent misses | New / repaired | Q95 misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | One point | −0.095% | +0.702% | 25/63 | 0.99934 | 54 vs 56 | 13 / 15 | 42 vs 37 |
| Fast | Two points | −0.027% | +0.899% | 31/63 | 1.00000 | 54 vs 56 | 17 / 19 | 37 vs 37 |
| Balanced | One point | −0.031% | +1.057% | 29/63 | 0.99944 | 70 vs 57 | 22 / 9 | 44 vs 36 |
| Balanced | Two points | −0.027% | +0.734% | 30/63 | 0.99712 | 68 vs 57 | 18 / 7 | 41 vs 36 |

Fast recovered more misses than it introduced overall, but its worst Q95 deficit grew from 8.518 to 11.072 and 12.294 points. Balanced's Q95 worst deficit was 12.263 originally, 12.444 with one point and 10.602 with two. Favorable median BD-rate alone does not establish per-request preservation. These are fitting results, with no claim of promotion against P1 or the full P2 quality panel.

[Quality and sizes](quality.csv) · [Family curves](curves.csv) · [BD-rate by tier](bd_rate.csv)

## Cost of making the prediction

Median milliseconds per request across all six targets, measured inside the pilot with tracing enabled. Small covers 56 families below 512² pixels, all below 65,536 here. Large covers seven families at or above 512². Retained and moved refer to the actual starting scale compared with production.

| Preset | Pilot | Small overall | Small retained | Small moved | Large overall | Large retained | Large moved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | One point | 3.423 | 3.328 | 3.437 | 12.588 | 10.711 | 13.221 |
| Fast | Two points | 5.700 | 3.430 | 5.928 | 23.919 | 11.666 | 27.011 |
| Balanced | One point | 3.739 | 3.582 | 3.766 | 13.958 | 12.238 | 14.059 |
| Balanced | Two points | 6.746 | 3.594 | 6.978 | 28.750 | 12.282 | 29.923 |

No small request met the 1.5 ms allowance, even when the original plan was retained. Selecting tiles took only about 9–10 µs on small frames. On moved small starts, the one-point pilot spent a median 3.42 ms Fast and 3.74 ms Balanced on the first tile evaluation alone. In the two-point pilot the extra quantization took 0.30 and 0.85 ms, followed by 2.14 and 2.26 ms for the second evaluation. Component medians need not add to the median total.

The second quantization covered a median 31.8% of blocks on moved small Fast starts and 57.9% on Balanced. On large frames it covered 3.5% and 4.8%. Halos and whole transforms are expensive relative to small frames.

Collection includes tile selection, rendering, scoring and optional sparse requantization. It excludes the initial full plan and any full replacement, which both count in the separate wall measurement. [Collection by tier and decision](collection.csv)

## End-to-end Q85 wall time

Each of the 126 preset and image pairs ran untraced in three mirrored blocks, ABCCBA, BCAACB and CABBAC. A is production, B one point and C two points. Each arm ran six times per request, for 2,268 timed encodes. All output hashes had to match the traced sweep. The trials share the production samples. Ratios below one favor the pilot.

We took the median of six paired ratios within each request, then medians by image and family. The 95% intervals use 10,000 family bootstrap draws with seed 42. Differences in milliseconds use paired differences with the same family weighting. The p95 columns pool the observed times within each tier. Seven large families give limited precision.

| Preset | Pilot | Tier | Wall ratio | 95% interval | Δ ms | Production p95 ms | Pilot p95 ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fast | One point | All | 0.993 | 0.939–1.030 | −0.66 | 1,043 | 888 |
| Fast | One point | Small | 0.988 | 0.944–1.017 | −0.85 | 111 | 101 |
| Fast | One point | Large | 1.031 | 0.742–1.077 | +6.99 | 9,645 | 5,182 |
| Fast | Two points | All | 1.003 | 0.974–1.048 | +0.39 | 1,043 | 972 |
| Fast | Two points | Small | 0.997 | 0.976–1.058 | −0.13 | 111 | 122 |
| Fast | Two points | Large | 1.013 | 0.876–1.078 | +10.51 | 9,645 | 5,708 |
| Balanced | One point | All | 0.982 | 0.853–1.012 | −2.36 | 1,791 | 1,186 |
| Balanced | One point | Small | 0.962 | 0.850–1.009 | −5.48 | 214 | 198 |
| Balanced | One point | Large | 1.018 | 0.791–1.158 | +13.68 | 10,987 | 9,545 |
| Balanced | Two points | All | 0.980 | 0.899–1.023 | −2.70 | 1,791 | 1,939 |
| Balanced | Two points | Small | 0.965 | 0.876–1.001 | −4.25 | 214 | 214 |
| Balanced | Two points | Large | 1.029 | 1.006–1.237 | +28.86 | 10,987 | 9,312 |

Q85 full probes fell from 124 to 100 for both Fast pilots and from 142 to 118 and 134 for Balanced. All four overall time intervals included parity. Balanced two-point p95 worsened, and just one of its seven large families improved in at least four of six pairs. These timings compare with the current production start on fitting data. They cannot satisfy P2's separate 20% improvement requirement against P1 on the full panel.

[Paired times and hashes](timings.csv) · [Wall summaries](time_summary.csv)

## Separate high-quality guard

The guard was tested in its own build without the tile changes. We decomposed the gap on fresh production streams that matched the prior hashes. JPXL scored the encoder reconstruction and each decoder's exported pixels at Q95. The independent scorer (rust-av SSIMULACRA 2 v0.5.1) scored the same djxl output as JPXL. The respective differences separate reconstruction and scoring disagreement. The independent score is the reference for every reported miss and BD-rate.

For each preset, the guard estimates the 75th percentile of the difference between internal and independent scores from the other normal-dimension fitting families at Q90 and Q95. We used nonnegative regression coefficients. Each evaluated normal family and both of its targets were excluded from that fit, leaving 61 training families. The experiment used a ramp above Q87, capped by the smaller of 1.25 points and the nonnegative training p90 gap at that target. A short axis of 112 pixels or less disables the guard.

```text
x = flat_fraction × sqrt(megapixels)
guard = clamp(max(0, Q − 87) × (a + b × x), 0, cap)
```

The guard increases the search threshold and leaves the metric, precision and requested external score unchanged. This is a cross-validation experiment. The coefficients and caps vary across folds. No single deployment model was fitted.

### Where the production scores diverge

All 126 Q95 in-loop scores agreed with JPXL's own decode and rescore to within 0.0000005 points, consistent with the exported scorer precision. The roughly 0.106-point median difference to the djxl reconstruction appears when comparing the two decoder outputs with JPXL's scorer. That isolates an output difference. The measurements cannot distinguish rounding, dithering or other pixel-level effects.

| Q95 preset | JPXL decode minus djxl, median / p90 | JPXL minus independent on djxl, median / p90 | Largest scoring gap on normal dimensions | Scoring gap on 256×80 |
| --- | ---: | ---: | ---: | ---: |
| Fast | +0.106 / +0.178 | +0.172 / +0.872 | +3.106 | +9.875 |
| Balanced | +0.106 / +0.164 | +0.199 / +1.002 | +3.084 | +12.436 |

The tails are dominated by disagreement between scorers evaluating identical djxl pixels. On the 62 normal families, 36 Fast and 35 Balanced Q95 requests missed the independent target, by medians of 0.230 and 0.173 points among the misses. The short family was excluded from calibration. The large difference on that family warrants separate scorer compatibility work before any policy change.

### Guard outcome

| Preset | Q | Median guard | Independent misses | Total full probes | Median byte change | Aggregate extra bytes | Worst deficit, normal families |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 90 | 0.146 | 12 → 6 | 127 → 129 | +0.87% | 30,134 | 1.116 → 1.005 |
| Fast | 95 | 0.390 | 37 → 12 | 120 → 150 | +5.26% | 916,027 | 3.058 → 2.781 |
| Balanced | 90 | 0.165 | 11 → 6 | 123 → 127 | +0.85% | 32,466 | 1.641 → 1.510 |
| Balanced | 95 | 0.441 | 36 → 14 | 116 → 146 | +5.44% | 995,195 | 3.041 → 2.619 |

All 252 high-target requests passed both the requested threshold and the extra guard. The independent scorer reported no new misses. Across the six targets the totals fell from 56 to 25 Fast (−55.4%) and 57 to 30 Balanced (−47.4%). The short family stayed byte-identical and still sets the maximum deficits of 18.108 Fast and 19.434 Balanced points. A reduction in floor crossings does not ensure equal scores on every request. Independent scores declined on 15 Fast and 7 Balanced outputs.

The Q95 median byte increases came with 30 extra probes per preset. Including the four unchanged lower targets, the family-median matched-score BD-rate increased **0.026% Fast** and **0.018% Balanced** across 63 usable families per preset. The p90 increases were 0.232% and 0.257%. The expected zero cost at matched score was not observed. The small positive medians fail the specified non-growth test. We did not time the guard or combine it with either tile arm.

Production provided the lower-target curve points. A separate run of the guard binary reproduced all 504 Q50 through Q85 stream hashes without guard parameters. These fitting counts compare with the current production encoder. They do not establish the milestone's independent miss reduction against P0 on the full quality panel.

[Decoder and scorer differences, fold coefficients and caps](gaps.csv) · [Guard streams](guard_sweep.csv) · [Guard summary](guard_summary.csv) · [Guard BD-rate](guard_bd.csv) · [Lower-target byte checks](guard_parity.csv)

## Pilot and checks

One high-memory CPU Colab runtime (AMD EPYC 7B12, 53,467,172 KiB RAM, four threads pinned to physical cores 0–3) ran every build, encode, decode, score and comparison. Locked Rust 1.97.1 release builds used disk targets. The 63 non-routed fitting families at Q50, Q65, Q75, Q85, Q90 and Q95 supplied 378 requests per preset. This left the development screen and holdout sealed. [Finalist replay](../2026-12-19-encoder-p2-finalist/README.md) supplies the fixed-cover winning scales, reference stream pins and oracle counts. Scores, sizes and timing comparisons use fresh runs on this host.

The pilot starts with the normal predicted plan. It ranks 64×64 tiles by the sum over their 8×8 analysis atoms of luma standard deviation plus luma dynamic range. Origins advance by 64 pixels, with the last shifted inward to a multiple of 16 and duplicates removed. Three or fewer candidates bypass sampling. The pilot uses two representatives up to 16 candidates or below 65,536 pixels, four up to 128 candidates and eight above that. Of the 756 requests, 672 used two tiles, 12 used four and 72 used eight. It selects the middle of each activity stratum and the upper tertile of the last. The representatives are deterministic. Population weighting does not guarantee an unbiased estimate.

Each core uses an eight-pixel spatial halo, the full transform footprints intersecting it and one extra LF cell beyond those footprints for smoothing. The pilot runs the existing dequantization, inverse transforms, restoration and depth classifier. It uses the first plan directly. For the second point it reuses the transform cover, CfL, cached forward transforms and HF tables, quantizing only the union of the required supports. The sparse plan never enters the writer.

The first implementation blurred the candidate inside a reference-filled five-pixel halo. An identical tile scored **99.58493** in the identity test. The revised scorer uses the same halo and adds blurred differences to the retained source moments. For source A and candidate B it filters B−A, (B−A)(B+A) and A(B−A) for the three moment changes. This gave exactly 100 for identical inputs at the edges and interior, while a one-pixel change lowered the score. No canonical metric or precision changes were made.

The estimator uses linear-RGB downsampling and positive XYB at scales 0–4. It accumulates weighted first and fourth powers before normalizing and applying the existing metric weights and remap. The untouched full-frame scorer still verifies every final result. Tile scoring runs serially within the pilot. The full-frame encoder uses four threads.

A first estimate between target +0.20 and the normal band ceiling −0.20 keeps the original plan. One point otherwise uses the prior loss exponent of 0.9. Two points sample a second scale 0.25–1.25 octaves away in the direction of the aim, then solve for the crossing on log scale and negative log loss. Nonpositive or unusable slopes fall back to the prior. Moved starts still pay for the initial plan and a full replacement. Both arms retain the normal 2.5-point cap, structural rescue and exact verification.

The renderer test included a tile crossing an LF group boundary. On the Q85 parity panel all 328 initial and 266 second-point cores matched full-frame RGB samples bit for bit. Those diagnostic encodes included extra full reconstructions and are excluded from timing. [Core checks](parity.csv) · [Replay scripts](../../../tools/p2/spatial/README.md)

The unmodified workspace passed formatting, build, Clippy across all targets with warnings denied and release tests (1,823 passed, 12 ignored). On disposable copies the renderer and identity tests and 190 policy tests passed, with two ignored. No benchmark uses the diagnostic parity mode.

All 756 production hashes and all 756 fixed-cover control hashes matched the prior experiment. For a final [repeat check](recheck.csv), every new independent miss and the lowest score at each tested preset, arm and target were re-encoded and rescored. These 98 distinct cases reproduced their streams, decoded hashes and scores. The run used the existing P0 decoder and independent scoring tools. All pilot changes are confined to disposable copies created by the replay scripts.

| Executable | SHA-256 |
| --- | --- |
| Production encoder | `c73d8d3a2663fdef3bc32c4babd7f1c69138f00821a4c1366b001cb85457e9f5` |
| Tile pilot | `bc984a0c7bd07683f3d0afa2cb1ca93e9ed4c71ac6b1318e612f3dc961f4678c` |
| Separate guard | `a4bc7a1f02b4abdff5072e749910cafc9edfe4e76803695bf4f0c8dd10b27b20` |
| JPXL decoder | `b4e9b5a40d5c716c6c43662f291255800d349d6b8b40c6bab3ac737fa57538ee` |
| djxl | `fb071a5262348c47f40da2996d7a786eef606dcdb4bfed05d587813fba4de470` |
| Scoring binary | `9c2034a8b6af22bd8eece60f467df37185f50328bf2c3b0ba889a35b7c01a1e8` |

## Disposition

Keep the existing encoder, 2.5-point cap, metric and zero guard. P2 remains open. For the next fitting experiment, measure where time goes inside the first mandatory render and full-frame score. Test reuse that preserves the exact output hashes. The tile comparison gives little support for adding another pre-verification reconstruction on small frames. Investigate the short-image scoring discrepancy separately. It dominates the worst deficit even with the high-quality guard.
