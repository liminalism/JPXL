# Starting from the winning quantizer on a fixed transform cover

**Keep the current encoder defaults.** Giving the controller its eventual fixed-cover winner up front eliminated 499 of 569 repeats. The normal search then finished in one probe on 323/378 Fast and 363/378 Balanced requests. These are results with hindsight. The experiment supplies a quantizer that a production encoder would have to predict before its first reconstruction.

The 2.5-point first-probe cap explained a further 49 repeats. At the **actual predicted starts**, removing the cap produced 25 larger files among 26 affected requests. Starting at the right quantizer matters much more than changing the stop rule. Independent quality also needs separate attention, particularly at Q95.

## What made the fixed control repeat?

| Preset | Requests | Already one | A. Winning start sufficed | B. Wider band needed | C. Still repeated | D. Changed structure outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 378 | 87 | 235 | 42 | 11 | 3 |
| Balanced | 378 | 100 | 252 | 7 | 7 | 12 |
| Both | 756 | 187 | 487 | 49 | 18 | 15 |

The four repeat columns are mutually exclusive. D takes priority when the fixed control's final stream differed from production. A and B require the exact fixed-control stream in one probe. Repeating with an identical final stream still counts as a repeat.

Ignoring drift, 236 Fast and 263 Balanced repeats disappeared on normal replay. Removing the cap added 42 Fast and seven Balanced wins. The remaining 13 Fast and eight Balanced cases all ended the fixed search at `met_work_cap`. Those winners were outside even the ordinary acceptance band. A repeat at such a value establishes what this controller did. It does not demonstrate a mandatory bracket requirement for every possible starting quantizer.

[Counts by size and target](causes.csv) · [Per-request outcomes](cases.csv)

## Quality and compression

| Preset and arm | Single probe | Full probes | One probe with production hash | One probe preserving both controls | Also clears independent target | Bytes vs production | Lower independent score | Independent misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast production | 87 | 745 | 87 | 87 | 71 | 0 | 0 | 56 |
| Fast fixed zero | 87 | 741 | 87 | 87 | 71 | −908 | 2 | 56 |
| Fast normal | 323 | 440 | 322 | 322 | 268 | −25,881 | 44 | 57 |
| Fast wider | 365 | 398 | 364 | 364 | 309 | −14,765 | 11 | 57 |
| Balanced production | 100 | 869 | 100 | 100 | 77 | 0 | 0 | 57 |
| Balanced fixed zero | 100 | 856 | 100 | 100 | 77 | +1,562 | 5 | 58 |
| Balanced normal | 363 | 403 | 352 | 355 | 299 | +794 | 17 | 58 |
| Balanced wider | 370 | 396 | 359 | 362 | 306 | +1,253 | 10 | 58 |

Preservation requires the internal floor, no more bytes than either control and an independent score at least as high as each control. The next column also requires the independent target. Byte totals, lower scores and independent misses cover all requests, including repeated searches. All 3,024 main encodes cleared the internal floor. Each raw replay introduced one new independent miss per preset. Seven Balanced outputs grew relative to production in each replay.

### Rechecking the earlier Balanced subset

For the 189 Q75/Q85/Q90 requests used in the [neighbor sweep](../2026-12-19-encoder-p2-neighbors/README.md), normal replay finished in one probe on **188/189** and reproduced the fixed control on all 189. Of those 188, 182 matched production exactly, 184 preserved both controls and 165 also passed the independent target. The last count applies the same test to all requests, including the 54 that already took one probe. Seven of those 54 had an existing independent miss.

### Q95

| Preset | Production misses | Normal and wider misses | Production worst deficit | Replay worst deficit | Single probe in replay | Single probe preserving both and clearing target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 37/63 | 38/63 | 8.5179 | 11.1803 | 60/63 | 24/63 |
| Balanced | 36/63 | 36/63 | 12.2629 | 12.5043 | 63/63 | 25/63 |

High one-probe coverage at Q95 coexists with frequent independent misses. Even the unchanged production streams account for most of them. This fitting-only result cannot substitute for the full P2 Q95 panel.

[Sizes, probes, misses and deltas for every arm](effects.csv)

### Which changes actually preserved quality?

A retrospective selector that takes a replay **only** when it uses fewer probes than both controls and passes the size and independent target checks gives these totals. All other requests retain their original production result, including pre-existing misses. These combinations were evaluated from the measured streams. No such selector was timed or shipped.

| Preset and replay | New one-probe hits | Total one probe with fallback | Total probes | Bytes vs production | New independent misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast normal | 197 | 284 | 504 | 0 | 0 |
| Fast wider | 238 | 325 | 454 | 0 | 0 |
| Balanced normal | 222 | 322 | 490 | −3 | 0 |
| Balanced wider | 229 | 329 | 482 | −3 | 0 |

Two concrete cases explain the new misses in the unfiltered results.

- For Fast Q95 on `ramp`, production scored 95.6731 independently. Fixed zero scored 95.3532. Its winner was 1.0499 points above target internally, just outside the one-point band. Starting there triggered a second probe. The new stream scored 95.0459 internally and 94.4335 independently.
- For Balanced Q75 on `spectrum`, fixing the structure lowered the independent score from 77.1387 to 74.9679. Both replays reproduced this miss. Changing the first-probe band cannot fix it.

On production Q95, JPXL's scorer applied to djxl output still passed 27 of the 37 Fast independent misses and 27 of the 36 Balanced misses. Both scorers saw the same decoded image for that comparison. A shortfall therefore cannot always be resolved by better prediction of the encoder's current internal score.

## How wide is the acceptance band?

The median absolute log-scale correction was 0.1307 for Fast and 0.1000 for Balanced, equivalent to 0.1886 and 0.1443 octaves. On strictly increasing local triples the median linearized band widths were 0.1884 and 0.1431 octaves respectively. These are approximate local conversions from score to scale. They do not estimate the width where both size and independent score are preserved.

The score across the three sampled scales failed to increase strictly on 111 Fast and 113 Balanced requests. The outer samples gave a nonpositive slope on 20 and 23 requests respectively. For those requests the extrapolated width is undefined. [Local measurements](bands.csv) include an interpolated in-window span for every request. The ordinary band touched at least one sampled endpoint on 332 Fast and 365 Balanced requests, so the narrow sample window rarely determines the full width.

## What removing the cap buys

At the known winner, the wider first-probe band removed 30 Fast Q50 repeats, ten Fast Q65 repeats, two Fast Q75 repeats and seven Balanced Q50 repeats. In all 2,268 fixed runs, whether the first score was inside the active band exactly predicted a one-probe finish.

As a separate check, the pilot accepted the wider band at the original prediction for the 26 requests with first scores in the newly admitted interval. All were Fast, split 16/9/1 across Q50/Q65/Q75. All finished in one probe. Only one preserved both controls. The other 25 grew, with an aggregate increase across the 26 of 11,396 bytes and median growth of 2.17%. Four lost independent score, though none crossed below target. No Balanced initial prediction landed in the added interval. [Original-start sensitivity](cap_at_prediction.csv)

## Encoding time

Every fitting Q85 request ran in three mirrored blocks with positions rotated, giving six paired samples per control. Each fresh process paid for the anchor and any replacement plan, verification and exact pricing. It did not pay for finding the winner, a hypothetical predictor, tracing, external decoding or diagnostic score samples. The reference is current production or the fixed zero control. The P2 promotion gate uses the promoted P1 build on a different panel.

| Q85 normal replay | Requests | Median time ratio | 95% family interval | Pooled control → trial p95 | Faster in ≥4 of 6 pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fast vs production | 63 | 0.897 | 0.887–0.910 | 667 → 471 ms | 51 |
| Fast vs fixed zero | 63 | 0.895 | 0.883–0.907 | 648 → 471 ms | 49 |
| Balanced vs production | 63 | 0.817 | 0.697–0.898 | 1,318 → 910 ms | 52 |
| Balanced vs fixed zero | 63 | 0.804 | 0.702–0.895 | 1,294 → 910 ms | 50 |

On the subset passing the strict preservation checks, median trial/production ratios were 0.897 for Fast (56 requests) and 0.861 for Balanced (57). On the 42 Fast and seven Balanced cases where the wider band removed a repeat at the correct winner, its median time ratios against normal replay were 0.707 and 0.734. That last comparison is conditional on the known winner and an observed cap rejection.

Ratios are candidate over control, summarized by median over pairs, targets within image, images within family and families. Intervals use 10,000 bootstrap resamples of families with seed 42. The two comparisons share the same candidate samples. The timing experiment comprised 126 Q85 requests and 49 cap cases, with 3,150 untraced encodes in total. [Paired measurements](timings.csv) · [Time summaries](time_summary.csv)

## Protocol and limits

One high-memory CPU Colab session with an AMD EPYC 7B12, 53,467,180 KiB of RAM and four threads pinned to logical CPUs 0–3 ran every build, encode, decode, metric and comparison. All four CPUs are separate physical cores. The fitting set contains 63 non-routed families per preset, including 56 smaller than 512² pixels. The same families were encoded at Q50, Q65, Q75, Q85, Q90 and Q95. Neither the 22-family screen nor the 20-family holdout was scored or used for selection.

Each request ran four times with tracing.

1. **Production** used the unchanged release build. The executable hash differed from the preceding experiment. All 756 production streams matched archived hashes. Independent scores were computed on this host.
2. **Fixed zero** started at the existing prediction and allowed one structure build. The pilot read the actual winning quantizer after finalist pricing. Two diagnostic renders ±1/32 octave from this value ran after the decision. They were excluded from the search counts and absent during timing.
3. **Normal replay** took the original plan's cover and chroma-from-luma values, discarded its unscored pixels if the rung changed and started verification at the fixed winner. The existing search, exact score, stop rule and pricing remained active.
4. **Wider replay** started at the same winner and removed only the 2.5-point cap on first-probe overshoot. The ordinary target-dependent band and exact internal floor still applied.

Every fixed run checked group and block geometry, transform selection and chroma correlation fingerprints against its original anchor on every plan. Reuse also checked shared correlation storage. Both replays had to reproduce the fixed winner's effective scale and exact score on their first probe. The experiment did not send an earlier score to the controller or force it to accept a candidate.

Each unique stream within each request was decoded by JPXL and djxl. The pinned independent rust-av SSIMULACRA 2 scorer compared the djxl output against the source. The experiment shared measurements only for identical streams within a request. It repeated distinct outcomes wherever any measured stream differed, including the extra original-start sensitivity.

[Replay instructions and disposable instrumentation](../../../tools/p2/finalist/README.md) · [Traced results](replay.csv) · [Repeated scores](repeat.csv)

## Verification and decision

The run checked 5,880 instrumented plans, including 1,512 local samples, and 830 distinct request-stream pairs in the main matrix. All 181 distinct outcomes on the 82 requests where any measured stream changed reproduced their size, stream hash, JPXL and djxl decode hashes and reported scores. The initial repeat checker compared three auxiliary numeric fields as CSV strings. Parsing them as numbers resolved the discrepancy without a tolerance or score change. The rerun passed all comparisons.

Workspace formatting, build, Clippy with warnings denied and release tests passed on the clean copy (1,823 passed, 12 ignored). The disposable policy tests had 191 passes and two ignored. Final verification checked the full matrix, timing order and hashes, repeated scores and regenerated summaries. The runtime is stopped. No production source or scoring policy changed.

| Executable | SHA-256 |
| --- | --- |
| Production | `c73d8d3a2663fdef3bc32c4babd7f1c69138f00821a4c1366b001cb85457e9f5` |
| Disposable pilot | `d5e5366a75b6fe924032784aee20d514df6e6f8c8e03a895ed6d5d38a16ea6dc` |
| JPXL decoder | `b4e9b5a40d5c716c6c43662f291255800d349d6b8b40c6bab3ac737fa57538ee` |
| djxl | `fb071a5262348c47f40da2996d7a786eef606dcdb4bfed05d587813fba4de470` |
| Independent scorer | `9c2034a8b6af22bd8eece60f467df37185f50328bf2c3b0ba889a35b7c01a1e8` |

The next prediction experiment should estimate the score and slope from a small set of native-resolution, post-filter tiles on the fitting families. Charge tile collection and any replacement plan to the trial. Check how often the first verified result preserves output size and independent quality before opening the screen. Investigate Q95 scorer disagreement separately and retain the existing cap and structure fallback. P2 remains open.
