# P2 distortion from the selected quantized plan

**Keep P1 production behavior.** Both efforts improved first-hit counts. Fast spent 118 extra plans to avoid 66 full probes. Balanced spent 98 to avoid 23. The correction sometimes replaced a good prediction with a worse one, including 13 former Fast wins and 18 former Balanced wins. No new structure rescues were needed. All 60 cases left at their original rung reproduced their P1 streams exactly.

| Development measure | Fast P1 | Fast trial | Balanced P1 | Balanced trial |
| --- | ---: | ---: | ---: | ---: |
| One verified probe / 138 | 32 | 76 | 47 | 54 |
| Full probes | 269 | 203 | 286 | 263 |
| Mean full probes | 1.949 | 1.471 | 2.072 | 1.906 |
| Minimum plans including discarded anchors | 269 | 321 | 286 | 361 |
| Median absolute first score distance from request | 1.611 | 1.153 | 1.267 | 0.962 |
| Independent misses | 22 | 14 | 26 | 21 |
| Independent Q95 misses / 23 | 14 | 7 | 14 | 10 |
| Median same-target size change | — | +0.766% | — | 0.000% |
| Matched-score BD-rate | — | −0.098% | — | +0.115% |

All 276 trials succeeded and passed the internal floor. Independent score loss reached 3.076 points on roses_05 and 1.856 points on dandelion_03, both at Q50. The largest individual size increases were 21.3% and 12.4%. BD-rate uses the common score range per image and the P0 median across family medians. Small changes here are point estimates.

Balanced has 84 repeat cases in this subset alone. Even with perfect performance elsewhere it could reach only 618 of the required 632 one-shot successes across 702 requests. Fast has 62 repeat cases and would need at least 556 of the remaining 564 requests. Neither screen warrants opening the holdout or extending this trial to the full December panel.

[Cases](post.csv) · [Target summaries](stats-post.csv) · [BD-rate curves](curves-post.csv) · [Corrections](audit.csv) · [Quality tails](details.csv) · [Timing pairs](timing.csv)

## Calibration

Leave one fitting family out at a time. Absolute errors below compare the predictions with the first canonical score at the unchanged P1 rung.

| Effort | Inputs | Median log-loss error | Median score error | p90 score error |
| --- | --- | ---: | ---: | ---: |
| Fast | Seed | 0.0799 | 1.449 | 7.091 |
| Fast | Seed and plan | 0.0667 | 1.218 | 5.213 |
| Balanced | Seed | 0.0807 | 1.244 | 6.116 |
| Balanced | Seed and plan | 0.0602 | 0.911 | 4.833 |

The selected plan adds predictive information to the five control inputs. Compared with the earlier DCT8-only pilot's rounded median log errors of 0.068 Fast and 0.074 Balanced, the reduction is concentrated in Balanced. The trials use different features and calibration, so this comparison cannot separate the effect of truncation, transform shape or correlation.

## Cost and quality tails

Untraced Q85 timings use ABBA order against frozen P1. Each timed stream must match its own expected hash. Take the median paired ratio per image, then the median within and across 22 families. The 95% intervals use 10,000 family resamples with seed 42. The p95 values pool 46 raw times per arm and effort. This is a development screen.

| Effort | Trial / P1 (95% interval) | P1 p95 | Trial p95 |
| --- | --- | ---: | ---: |
| Fast | 0.9008 (0.8843–0.9789) | 1059 ms | 832 ms |
| Balanced | 0.9776 (0.9558–0.9996) | 1743 ms | 1819 ms |

Neither effort saves 20%. Balanced p95 increased. The trial measures the complete diagnostic path, including sorting per-block statistics, synchronization, model loading and the existing cursor improvement. It cannot isolate the estimator's incremental cost. The us field in the cases table includes planning and pooling.

The worst independent target deficit changed from 3.7225 to 3.7507 Fast and 3.8760 to 3.8066 Balanced. Eleven Fast requests and five Balanced requests lost more than one point relative to P1. The largest deficits were at Q95. No Q95 request lost a full point relative to P1.

The next useful control is a decision to abstain. Use out-of-family residuals to predict when a correction is likely to destroy an existing one-shot hit. Check the expected reduction in full probes against the replan cost before touching the original rung. The screen does not establish that such a gate would pass.

## Method

The [replay harness](../../../tools/p2/postquant/) installs in a disposable copy of P1 plus the production renderer cursor. Experiments used a dedicated 50 GiB high-memory Colab CPU runtime, Intel Xeon at 2.20 GHz, cores 0–3, Rust 1.97.1 and locked release builds. The [P0 tools](../2026-12-19-encoder-p0/) decode scored streams with JPXL and djxl and use rust-av SSIMULACRA 2 on the djxl reconstruction. All 20 holdout families stayed sealed.

The original P1 prediction supplies the first quantizer. During its actual final block quantization, observe LF samples and the HF codes after trailing truncation. For X and B add the selected tile's chroma-from-luma term back to the dequantized residual using the reconstructed Y lane. Compare against the corresponding forward coefficient, excluding LF slots from the HF pass. The LF path measures residuals in the LF sample domain. The diagnostic includes every selected block and reduces in deterministic order. It estimates prefilter error and cannot account for every spatial restoration or colour conversion effect.

Fit separate ridge models for log loss per effort with penalty 4. The five control inputs are log scale, log target loss, the navigator slope, squared log target loss and the product of both log values. Add 30 plan statistics for the trial. The reference labels are the recorded first canonical P1 scores. Use the [previous development split](../2026-12-19-encoder-p2-distortion/) with 378 fitting requests per effort from 63 non-routed families and 138 separate requests per effort from 23 images in 22 families. The two bicycle views stay together. This screen has informed earlier experiments and serves only for development.

The predicted loss targets the midpoint of the existing capped one-shot band. The controller skips a correction within a log-symmetric interval around that midpoint. Otherwise it divides log loss error by the prior slope clipped to 0.4–1.6 and limits the log step to −0.35 through +0.45. A different rounded rung costs one extra quantized plan using the captured structure. Only the replacement is rendered. Normal canonical acceptance, further probes and exact finalist pricing remain in force.

P1 SHA-256 `812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af`. Trial SHA-256 `79e95bc0b7580b004dcc408c21f819d4583b0ec117454ae9296ceb4531e6a968`.

The patched release policy library passed 188 tests with two ignored under its ordinary configuration. The diagnostic controller itself ran in the screen and timing harnesses. The production workspace was unchanged by this experiment.
