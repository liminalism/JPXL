# P2 candidate-specific quantization distortion

**Decision.** Reject both experimental controllers for promotion. The bounded pilot is cheap enough to measure before every full render. Its predictions still miss the capped acceptance band too frequently. Keep the production renderer cursor, existing prediction policy, published metric and verification rules unchanged.

## Non-routed outcomes

| Effort and arm | One probe / 138 | Mean probes | External misses | Q95 misses / 23 | Same-Q bytes | Matched BD-rate | Worst score change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast P1 | 32 | 1.949 | 22 | 14 | baseline | baseline | 0 |
| Fast isolated | 54 | 1.638 | 21 | 12 | +1.71% | −0.034% | −2.620 |
| Fast combined | 57 | 1.681 | 14 | 10 | +2.29% | +0.017% | −2.402 |
| Balanced P1 | 47 | 2.072 | 26 | 14 | baseline | baseline | 0 |
| Balanced isolated | 34 | 2.268 | 24 | 14 | +0.46% | +0.026% | −2.235 |
| Balanced combined | 33 | 2.203 | 19 | 12 | +1.20% | +0.313% | −1.938 |

All 552 experimental requests succeeded and met the internal floor. The isolated pilot needed four fresh rescues on Balanced and the combined trial needed three. Fast needed none. Matched BD-rate uses P0 interpolation on common independent-score support per image, then medians within and across 22 families. Nominal bytes are the median of individual size ratios. The small negative Fast BD-rate point estimate in isolation does not protect against individual score losses.

The combined arm missed the one-probe condition 81 times on Fast and 105 times on Balanced. Even granting every other request a one-probe success would give at most 621 and 597 wins versus 632 required. Counting routed requests more favourably cannot close this gap. Both independent miss reductions fell short of 50% on the screen.

The screen also shows why another uniform shift is unlikely to help. Of the 81 Fast failures, 49 first probes fell below the guarded threshold and 32 missed on the other side or needed further navigation. Balanced split 57 and 48. At Q85, median absolute first-score error improved from 1.62 to 0.88 Fast and worsened from 1.13 to 1.37 Balanced. A reasonable next test is to measure error after the actual Balanced cover, truncation and colour-correlation choices are available, before rendering. This is a hypothesis about prediction error, not an attribution proven by this run.

[Isolated cases](isolated.csv), [totals](stats-isolated.csv), [curves](curves-isolated.csv). [Combined cases](combined.csv), [totals](stats-combined.csv), [curves](curves-combined.csv). [First-probe outcomes](landings.csv).

## Calibration and cost

| Arm | Fitting median / p95 µs | Screen median / p95 µs | Family-held-out median absolute log-loss error |
| --- | ---: | ---: | ---: |
| Fast isolated | 1788 / 21437 | 1888 / 22953 | 0.068 |
| Balanced isolated | 1785 / 21963 | 1979 / 22153 | 0.074 |
| Fast bounded | 290 / 468 | 288 / 384 | 0.068 |
| Balanced bounded | 289 / 475 | 277 / 366 | 0.067 |

The full pilot exceeded the suggested half-millisecond budget. The bounded version cleared it at p95 on this panel. These receipts cover feature collection, not the entire search. The finite-difference slopes are model estimates, not exact derivatives of SSIMULACRA 2.

### Paired Q85 timing

[Untraced ABBA measurements](timing.csv) use frozen P1 for A and the relevant arm for B. Each encode must match its own expected stream hash. Take the median paired ratio within an image, then within and across families. Intervals resample the 22 families 10,000 times with seed 42. The short screen is sufficient to reject these trials. It is not release timing.

| Trial / P1 | Fast | Balanced |
| --- | ---: | ---: |
| Isolated | 0.989 (0.924–1.011) | 1.018 (1.012–1.380) |
| Combined | 0.912 (0.849–0.985) | 0.973 (0.914–1.160) |
| Strip control | 0.976 (0.949–0.984) | 0.987 (0.983–0.994) |

The combined Fast median improves 8.8%. The Balanced point estimate improves 2.7% with an interval spanning parity. Neither meets 20%. The strip control checks stream hashes against P1 itself with the new seed, routing, cache and finalist rule disabled. It measures the cursor and strip path together.

## What was tested

All measurements used a dedicated high-memory Colab CPU session, four pinned physical cores, locked Rust 1.97.1 release binaries and the [P0 corpus and scorers](../2026-12-19-encoder-p0/). The [replay harness](../../../tools/p2/distortion/) installs only in a disposable copy of P1 with the production renderer cursor. P1 supplies the baseline timings, traces and independent scores. Each new scored stream is decoded by both JPXL and djxl. The independent scores come from the pinned rust-av scorer on the djxl reconstruction. No external encoder source was used.

The same split as the [earlier seed study](../2026-12-19-encoder-p2-seed/) excludes every fourth sorted development family from fitting. Of 72 fitting families, nine are routed, leaving 378 non-routed measurements per effort from 63 families. The screen contains 23 non-routed images from 22 families, with both bicycle views kept together. Each effort has 138 requests. Both arms use the same split. All 20 holdout families remain sealed.

### Isolated pilot

Read warm aligned DCT8 coefficients once per sampled block and test the existing predicted quantizer and a second at +0.25 log scale, rounded to the ladder. Use the existing SIMD-capable lane kernels separately at the two settings. Apply the actual AQ multiplier for the DCT8 footprint, including Fast's AQ-off policy. Reconstruct luma before subtracting its contribution to chroma. The fixed 8×8 proxy uses the default colour correlation, nearest quantization and a smooth high-frequency attenuation when Gaborish is active. These approximate final adaptive cover, learned colour correlation, truncation and filters. The resulting errors are predictors, not exact pixel losses.

Accumulate normalized squared error by channel and four frequency bands. Pool the mean and fourth root of the fourth moment, plus discarded mid/high energy and successive sampled DC-error differences. For images above 0.5 MP the isolated pilot samples a deterministic quarter of the blocks. A regression test ensures that the skipped HF cell cannot erase the DC code. The initial exploratory run exposed that defect and was discarded. Both reported models were retrained after the fix.

Fit ridge regression to log loss of the archived first canonical score. Predict at both quantizers and use their finite difference for a bounded local slope. A second ridge model estimates absolute log-loss error from leave-one-family-out residuals. Divide the predicted log-loss gap plus 0.55 times the estimated uncertainty by the local slope and clamp the single step. The 0.55 factor scales a candidate-dependent prediction. There is no constant additive log-scale reserve. The learned slope also informs the first fallback correction. Keep the capped first-hit rule and canonical verifier intact.

### Combined trial

Subsample further to roughly 96 blocks, refit both models, and cap the uncertainty allowance relative to the existing overshoot band. Apply an internal guard based on flatness, image area and target, plus a short-axis adjustment at 112 pixels or below. This tests a heuristic. The small-image scorer discrepancy can have either sign. Bracketed or one-shot hits price only the coarsest feasible candidate. The trial also incorporates the earlier [token cache and guarded palette route](../2026-12-19-encoder-p2-routing/).

For strip processing, the ordinary borrowed scorer computes the half-size linear planes and scale-zero positive XYB from the same 32-row bands. It reuses the existing downscale and colour functions. This fuses the two consumers of the rendered frame. It still materializes the full linear frame and does not fuse the renderer itself. Strip-only timing includes the previously landed cursor scan. This experiment does not isolate the effect of each change in the combined arm.

All diagnostic model weights reside in files. Feature-generation microseconds include both quantizers and pooling, excluding weight loading, fitting and final verification. Timed CLI invocations include model loading when active. Absolute times and speed ratios describe these binaries only.

### Controls and release binary SHA-256

The [guarded route control](guarded.csv) kept the original seed and reproduced all 72 P1 streams, with 19 early wins per effort. The perceptual library run passed 23 tests with one ignored. The pilot DC regression also passed.

| Build | SHA-256 |
| --- | --- |
| P1 | 812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af |
| Cursor | 7949fa2a167cd00e5887026a4cc99f7335c4fa6cfc7ec4a075b2525a8447472e |
| Isolated | 06bbc385ad27e4ad002910710040d64ba263b3c8df5aeabee19fee94c96264c1 |
| Combined guarded | dfbb7fb74f1847fabcb0958e42015b1011a57f3d044a253e78e3b17621e82207 |
