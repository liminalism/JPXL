# Balanced first-quantizer correction at a 12.8% replanning cost

19 December 2026 · P2 development experiment

**Keep the cached planner and leave selective correction off.** The lower replan cost made small-image corrections viable in the model. The pilot saved 13 full probes, but Q85 took 1.1% longer than production. It added 2,536 bytes and caused a new independent SSIMULACRA 2 miss. No production source, default, target band or score calculation changed.

## Probe counts

| Balanced requests | Requests | Collected | Moved | One probe, production → pilot | Full probes, production → pilot | Minimum plans, production → pilot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-routed screen | 138 | 54 | 17 | 47 → 51 | 286 → 273 | 286 → 290 |
| Small, all targets | 108 | 54 | 17 | 27 → 31 | 244 → 231 | 244 → 248 |
| Small, supported targets | 54 | 54 | 17 | 12 → 16 | 122 → 109 | 122 → 126 |
| Small Q75 | 18 | 18 | 4 | 2 → 2 | 45 → 41 | 45 → 45 |
| Small Q85 | 18 | 18 | 7 | 3 → 4 | 42 → 38 | 42 → 45 |
| Small Q90 | 18 | 18 | 6 | 7 → 10 | 35 → 30 | 35 → 36 |

[Panel totals](panels9.csv) and [direction counts](directions9.csv) include six targets on 23 development images from 22 families. Small means fewer than 262,144 pixels. Each correction discards one unrendered plan, so the minimum is full probes plus corrections. It excludes extra finalist rebuilds. The pilot kept every existing one-probe win. Three of the four gains came at Q90.

Those 87 repeat requests alone cap the full P2 result at 615 one-probe wins out of 702, even if everything else wins. The requirement is 632. Mean probes on the screen fell from 2.072 to 1.978. P2 stays open.

## Compression and SSIMULACRA 2

All 151 unique development requests met the internal floor. Independent replay agreed with each collection and movement decision. Each reference reproduced its pinned stream. Each pilot output matched the corresponding reference or the pinned earlier corrected stream. Both JPXL and djxl decoded each distinct stream. The independent comparison uses fresh SSIMULACRA 2 scores on the djxl reconstructions. Identical streams share one score after a hash check.

| Measure | Production | Pilot |
| --- | ---: | ---: |
| Independent below target | 26/138 | 27/138 |
| Worst independent shortfall | 3.8066 | 3.8066 |
| Q95 screen below target | 13/23 | 13/23 |
| December Q95 Balanced below target | 7/8 | 7/8 |
| December Q95 Fast below target | 6/8 | 6/8 |

The December controls overlap three screen rows. All 16 controls stayed byte-identical. Fast was used only as a Q95 control.

The new miss was sunflowers_00 at Q85. Its independent score fell from **85.1983 to 84.9526**, while its internal score fell from 85.3093 to 85.0194. It saved 198 bytes and one probe. The [17 corrections](moves9.csv) include seven independent score drops and nine larger files. The largest score drop was 0.6496 on art_11_c7888c54 at Q75. The largest individual size increase was 5.14%.

Total bytes increased 0.0214% across the screen, 0.1516% on small images and 0.2971% on the 54 requests that collected statistics. Median file size ratio stayed at 1.0000. Using the existing P0 curve routine on independent scores, median family BD-rate stayed at zero. Mean family BD-rate was +0.0429%. Six families grew and four shrank at matched score. See [family and image curves](curves9.csv) and [quality summaries](quality9.csv).

The [repeat check](repeat9.csv) re-encoded and rescored both sides of all 17 changed requests on the same host. All 34 repeated codestream hashes, decoded djxl hashes and independent scores matched the first measurements, including the new miss.

## Wall time

[Timing summaries](wall9.csv) use fresh untraced release processes. Each [sample block](paired9.csv) runs ABBA or BAAB, with both orders for every request. A is the indicated control and B is the enabled pilot. Check the binary, input and output hashes outside the timed interval. For each request take the median of neighboring B/A ratios, then medians within image and family and across families. Intervals resample families 10,000 times with seed 42. The p95 values pool raw samples separately within each panel.

| Control and panel | Requests | Family median ratio | 95% interval | Control p95 | Pilot p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optimized production, Q85 | 23 | 1.0110 | 1.0033–1.0226 | 1524 ms | 1625 ms |
| Optimized production, all eligible | 54 | 1.0100 | 0.9966–1.0179 | 172 ms | 176 ms |
| Optimized production, moved | 17 | 0.9686 | 0.8658–1.0008 | 215 ms | 214 ms |
| Optimized production, collected and retained | 37 | 1.0166 | 1.0033–1.0199 | 169 ms | 170 ms |
| Same pilot disabled, all eligible | 54 | 1.0024 | 0.9915–1.0138 | 164 ms | 177 ms |
| Same pilot disabled, moved | 17 | 0.9687 | 0.8724–0.9907 | 212 ms | 221 ms |
| Same pilot disabled, collected and retained | 37 | 1.0056 | 0.9933–1.0142 | 160 ms | 159 ms |
| Frozen P1, Q85 | 23 | 0.9669 | 0.9310–0.9857 | 1629 ms | 1579 ms |

The moved subset benefited in the same-executable comparison. The complete eligible panel showed no reliable improvement. The price rule charges the discarded plan on a move. It leaves out feature collection on all 54 requests, including 37 that retained their original quantizer. Differences between production and the diagnostic executable can also include code generation and diagnostic overhead. The Q85 p95 includes unchanged large images, so it cannot isolate the correction cost. The P1 comparison includes earlier planning and renderer improvements. Its 3.3% saving falls short of 20%.

## Can a stricter price rescue the policy?

The [sensitivity replay](sensitivity9.csv) evaluated the requested price and every distinct higher action cutoff. Higher prices can only veto measured corrections, so each replay uses a verified stream from one side of the original pair. The comparisons estimate outcomes and probe counts only. They are exploratory and carry no timing claims.

| Charge | Moves | One probe | Full probes | Independent misses | Total byte change | Mean family BD-rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12.8%, encoded | 17 | 51 | 273 | 27 | +0.0214% | +0.0429% |
| 15.68%, current host | 15 | 51 | 273 | 27 | +0.0142% | +0.0438% |
| First cutoff removing the miss | 13 | 50 | 275 | 26 | +0.0121% | +0.0375% |
| Old small price, large corrections disabled | 0 | 47 | 286 | 26 | 0 | 0 |

All 12 distinct nonempty action sets increased total bytes and mean family BD-rate. The first cutoff removing the miss is exactly 0.25 minus 5/63, or about 17.0635 percentage points. The rule requires a strictly greater predicted gain. The sunflower request and roses_05 at Q85 share this exact estimate. One lost 0.2457 points and the other gained 0.2514 points. Rejecting both also removed a one-probe win.

A higher price cannot separate these cases. Any next correction study should estimate the risk of crossing the independent floor and the byte cost of the proposed move. It should also account for the cost of collecting features before it knows whether to move. Keep the screen separate from fitting and keep the holdout sealed.

## What was fixed before the test

The [previous selective gate](../2026-12-19-encoder-p2-selective/) required an estimated increase in one-probe hit probability greater than the share of a repeat probe spent planning. Its old small Balanced charge was 47.18%, enough to turn off all collection in that tier. This study uses the [cached planner](../2026-12-19-encoder-p2-replan/) in both production and pilot, with a fixed **12.8%** hurdle. The original unrounded share and 12.8% gave identical small-image choices. The encoder never consults a timer.

The predictor, 63 leave-family-out residuals per target, midpoint aim, maximum step, acceptance band and verification policy are unchanged. A direction needs at least 12 fitting moves, net full-probe savings, at most 10% losing more than one internal point and at most 25% growing over 5% in bytes. At least 48 of the 63 residual draws must predict a miss on the proposed side. The gate subtracts the estimated initial hit probability from the smoothed corrected hit probability before applying the price.

The [support audit](support9.csv) uses the archived fitting outcomes. The same four directions pass the pooled and small-only safeguards. Q75 permits coarser moves, Q85 permits either sign and Q90 permits finer moves. The 56 small families provide direct evidence. The seven larger fitting families cannot meet the 12-example minimum. The pilot therefore leaves all larger requests and Fast alone. The old pooled rule would retain four unsupported large moves. The decision-only price substitution in [score9.csv](score9.csv) distinguishes these from the actions actually encoded.

An independent host check on [450 reused steps](price9.csv) from 336 small fitting requests found 454.373 ms of planning and approximately 2,443 ms of rendering and scoring. That is 15.68% of the combined duration. Planning is timed in nanoseconds. Render and score use the midpoint of each integer-millisecond bin. Only the 12.8% gate was compiled for this screen. The new host's price is a sensitivity check.

## Environment and replay

One high-memory CPU Colab runtime throughout. The host reported 50 GiB of memory and an Intel Xeon at 2.20 GHz. CLI processes used four threads pinned to logical CPUs 0–3 on distinct cores. Builds used the pinned Rust 1.97.1 toolchain and locked dependencies. The [replay instructions](../../../tools/p2/reprice/) describe the disposable harness. The 20-family holdout was never used.

| Input or release build | SHA-256 |
| --- | --- |
| Frozen P1 | 812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af |
| Optimized production | 7d05fd479af0c9d2f9dba7334e34e569a9cd49c131c297497fab4bb49badecdf |
| Instrumented cached planner | 789184e2bc2b2e4b8a6418ad6de4b77028fbc49239d28f7f45319d8e462073d1 |
| Diagnostic correction pilot | 1daa13425447f2fd31a7616240cb8ae5ed72f0b3e3b9a14c4c47ef76002244fb |
| Prior gate | 7a69d78ed7060d1ba19caea6112c8f2d75ddd1e60c9d21c6e3445b56002c7e3e |
| Repriced gate | c5bc673048172010bcad8489bc43cb4c38a72b275b55aa8b41ab753a6bb2d44a |
| Compiled parameter source | 72ac8849355bb64a558f3402eac1ee8b545fc6bc28ee5fd5819e3509dd1ab3a9 |

The diagnostic policy library passed 193 tests with two ignored. In a separate unmodified production workspace on the same host, formatting, locked workspace build, all-target Clippy with warnings denied and the locked workspace release suite passed. The suite reported 1,823 passed, 12 ignored and zero failures.
