# P2 verified quality experiments

Keep P1 as the default. A conservative first quantizer makes one verified probe common on the small screen. It also spends many more bytes at the requested setting, and the independent score can still drop on individual images. The Fast alternative with a shorter entropy search loses compression at matched quality. None of these builds qualifies for promotion.

## What counts

A request has one probe when exactly one candidate received a full-resolution score and the result was not an exact shortcut. Count every VarDCT pixel probe, plus every non-exact colour-reduced palette score including losers. An exact palette does not need scoring. Keep all successes in the denominator. A rescue here means more than one structural build. Exact prices, surrogate probes and full probes are distinct. Verify the winner with the unrounded trace, including routed replacements, and cross-check the CLI's rounded report.

The [P0 corpus and scoring protocol](../2026-12-19-encoder-p0/) and [P1 binary](../2026-12-19-encoder-p1/) are fixed. All experiments used high-memory Colab CPU sessions, Intel Xeon 2.20 GHz, four physical cores pinned, fresh CLI processes and Rust 1.97.1 release. Every new run used development images only. The 20 botanical holdout images were excluded from training and selection. No release comparison, Contract B signoff or full-panel claim follows from these screens.

## Calibration

P1 reproduced all 1,164 development quality streams byte for byte. We therefore joined the pinned P0 external measurements by stream hash. The tables cover 97 images in 96 families and all six quality targets per effort.

| Effort | One full probe | Mean full | Routed scores | Exact shortcuts | Rescues | Independent misses | Q95 misses | Worst shortfall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 119/582 | 2.158 | 77 | 11 | 16 | 86 | 55/97 | 18.1084 |
| Balanced | 147/582 | 2.375 | 77 | 8 | 29 | 93 | 56/97 | 19.4343 |

[Fast](base-fast.csv) and [Balanced](base-balanced.csv) contain individual outcomes. [Fast classes](base-fast-class.csv) and [Balanced classes](base-balanced-class.csv) separate the reconstruction delta (JPXL on djxl pixels minus the controller score) from the scorer delta (rust-av minus JPXL on those same pixels).

All [96 December requests](december.csv) met the internal floor. Each preset fell short 13 times externally. At Q95 the counts were 6/8 Fast and 7/8 Balanced. On djxl pixels, JPXL still met 25 of the 26 missed targets. Only Balanced Q95 on the flowchart crossed below at the reconstruction step, with further loss at scoring. This localizes the threshold crossings. It does not identify a single arithmetic cause for scorer drift.

The [controlled pairs](calibration.csv) hold RGB pixels fixed. Changing sRGB conversion precision or rounding linear values to 16 bits shifted synthetic scores by less than 0.01. Changing blur arithmetic to f32 moved one score by 0.725. Forcing another scale on short inputs had negligible effect. Changing just the stride between channel weights from six scales to the available scale count moved the 256×80 artwork from 85.824 to 65.585, close to the independent 65.566. The synthetic flat pair moved in the opposite direction, from 85.895 to 94.507 against 94.028. The stride effect disappears at height 113 on these pairs. Only one development image has a short side of 112 or less. It explains the extreme shortfalls, not the widespread December drift. This diagnostic changes neither the production metric nor the scoring contract.

## Search experiments

Sort the 96 development family names and take every fourth one starting at zero for the screen. This selects 25 images from 24 families. Both bicycle views stay together. The remaining 72 families are for fitting and diagnostics. The screen is reused for development, so it cannot serve as independent proof.

| Effort and variant | One / 150 | Mean full | Median bytes at same Q | Independent misses | Q95 misses / 25 | Median BD-rate | Worst score change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast P1 | 32 | 2.093 | baseline | 24 | 15 | baseline | 0 |
| Fast accept | 37 | 2.060 | 0.0% | — | — | — | — |
| Fast lift | 138 | 1.113 | +20.7% | 6 | 5 | −0.099% | −4.968 |
| Fast window | 138 | 1.113 | +21.2% | — | — | — | — |
| Fast narrow | 137 | 1.133 | +17.0% | 6 | 5 | +0.475% | −6.466 |
| Balanced P1 | 47 | 2.133 | baseline | 27 | 15 | baseline | 0 |
| Balanced accept | 91 | 1.633 | 0.0% | — | — | — | — |
| Balanced lift | 137 | 1.113 | +22.5% | 7 | 6 | −0.041% | −0.441 |
| Balanced window | 137 | 1.113 | +23.4% | — | — | — | — |
| Balanced narrow | 133 | 1.167 | +13.8% | 10 | 7 | −0.194% | −0.920 |

Each step changes one factor. **Accept** lets a feasible first score stop even above the normal overshoot band. **Lift** also multiplies the predicted effective scale by 1.65 Fast or 1.45 Balanced. **Window** additionally reduces the entropy cluster neighbourhood from 16 to 5. **Narrow** keeps that window and replaces the fixed multipliers with target-dependent ramps. The ramps run from 1.47 to 1.65 Fast and 1.17 to 1.47 Balanced over Q75–95. Below Q75 they use the lower endpoint. All arms retain full verification and fallback. No arm failed an encode or missed the internal floor. No screen case needed a structural rescue. The full development baseline above includes rescues.

A dash means external scoring was skipped for an intermediate ablation. For lift and narrow we decoded with both decoders and independently scored the djxl output. BD-rate uses the P0 interpolator over common independent-score support on each usable six-point curve, then the median within each family and across 23 usable families. Nominal size is the median of individual same-request byte ratios. They answer different questions. For example, the Fast lift loss on UI patches at Q75 accompanied a smaller file and still cleared Q75. A median BD improvement does not preclude individual regressions.

[Fast totals](screen-fast.csv) and [Balanced totals](screen-balanced.csv) include wall, price, rescue and wait4 peak RSS measurements. Single-run traced walls are descriptive. [Fast detail](detail-fast.csv), [Balanced detail](detail-balanced.csv), [Fast curves](curves-fast.csv) and [Balanced curves](curves-balanced.csv) give the individual outcomes and support intervals.

## Where the time goes

[Phase shares](phase-share.csv) show a median of 8.65% Fast and 16.36% Balanced in Q85 VarDCT probes and prices after the first of each. These are millisecond-resolution trace estimates, not bounds on wall savings. They exclude the routed competition. The first plan, render, score, entropy training and emission remain.

The [shadow measurement](shadow.csv) pairs a decimated render and metric with the first full probe at Q50, Q85 and Q95 on development images up to 200,000 pixels. On the 54 screen requests per effort the proxy cost a median 7 ms Fast or 8 ms Balanced, versus 5 or 6 ms for the canonical metric alone plus 3 or 4 ms for the canonical render. Median absolute score differences were 7.33 and 5.63 points. Adding this pilot ahead of verification has little budget.

The [residual model](model.json) uses 327 training observations per effort after excluding routed and fallback cases. On the training fit, the 95th percentile of log-scale residuals moved from 0.371 to 0.294 Fast and from 0.230 to 0.278 Balanced. These are in-sample diagnostics. The controller never used the fit.

## Paired Q85 screen

A fresh process ran each encode on the same high-memory host with tracing disabled. Every output hash had to match its own traced arm. Lift used ABBA then BAAB on each of 25 images. Each cache control used one ABBA block per image against frozen P1. Take the median ratio per image, then per family, then across families. Intervals resample 24 families 10,000 times with seed 42. The p95 columns summarize family wall times separately. These short development comparisons can reject an arm. Promotion would require the full P0 pairing and precision rules.

| Effort | Trial | Pairs | Trial / P1 | 95% interval | P1 p95 ms | Trial p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fast | [Lift](lift-fast-paired.csv) | 100 | 0.922 | 0.880–0.942 | 2857 | 2871 |
| Balanced | [Lift](lift-balanced-paired.csv) | 100 | 0.919 | 0.791–0.973 | 3092 | 3140 |
| Fast | [Replan](replan-fast-paired.csv) | 50 | 1.014 | 0.999–1.043 | 2855 | 3021 |
| Balanced | [Replan](replan-balanced-paired.csv) | 50 | 1.097 | 1.038–1.130 | 3078 | 3435 |
| Fast | [Reblur](reblur-fast-paired.csv) | 50 | 1.026 | 0.974–1.051 | 2863 | 3095 |
| Balanced | [Reblur](reblur-balanced-paired.csv) | 50 | 1.002 | 0.986–1.032 | 3088 | 3259 |

Lift saves 7.8% Fast and 8.1% Balanced at the median. Both p95 point estimates rise slightly. Replan discards the retained pixel plan before pricing. Reblur keeps source planes while recomputing source moments. All cache controls matched P1 hashes. Balanced benefits from retaining the verified plan. Neither reblur interval excludes parity. See [Fast timing](timing-fast.csv) and [Balanced timing](timing-balanced.csv) for unrounded values and peak RSS.

## Why the holdout stayed sealed

The uniform lift experiment fails the coverage gate even under an optimistic assumption about the holdout. At least 632 of 702 requests must win. Only successful requests with one full score qualify. A failure would independently disqualify the candidate.

| Development accounting | Fast wins | Balanced wins |
| --- | ---: | ---: |
| 150 screen requests | 138 | 137 |
| 378 other non-routed requests | 363 | 373 |
| 6 first-exact palette shortcuts | 0 | 0 |
| 48 other non-exact routed requests | 0 | 0 |
| **Development wins** | **501** | **510** |
| **Maximum after granting all 120 holdout wins** | **621** | **630** |

We ran the [Fast](expansion-fast.csv) and [Balanced](expansion-balanced.csv) extensions and replayed the first-exact routes ([Fast](exact-fast.csv), [Balanced](exact-balanced.csv)). These extra trials verified the internal score and counted work without external scoring. The remaining 48 are a structural exclusion, not measured lift outcomes. The unchanged classifier always starts VarDCT before the palette competition. On these images the unchanged first palette differs from the source and receives a full score before any byte-cap rejection. That makes at least two scores under either seed. A further 12 non-exact routed requests were already inside the screen.

The [P1 routing traces](routing.csv) show the first non-exact palette matched the eventual winner's bytes and score on 32 Fast and 29 Balanced requests. This is retrospective opportunity, not a deployable oracle. A route-first experiment must predict when it can avoid a render and retain full competition when uncertain. Check its size and quality per image, including losses on UI patches. Reducing repeated scores alone still leaves the cost of planning and emitting the first stream.

## Reproduction

Use the [high-memory Colab instructions](../../../tools/p2/README.md). Each variant is a disposable build from P1. The source replacements are confined to the experiment harness. The P1 verifier, endpoint, public presets and bitstream remain untouched.

| Stripped executable | SHA-256 |
| --- | --- |
| P1 | `812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af` |
| Accept and lift | `636922f39e14f9cdbdf7cd9669074b93891e59acbac93eecf735db1ffb21ec79` |
| Fast window and narrow | `d0b8eb42eae9205e675383bfe2dfac78bdf5a4246ebd43c82a89044dfc5c0eae` |
| Balanced window and narrow | `73b55ec474174230078fb2cf414e771e5f0b696f3b70232f34de9345dbaff82d` |
| Reuse controls for paired runs | `680700b559c97b3677f024903b679a715112df96a24b6ca3ef777ff3a7ffa428` |
