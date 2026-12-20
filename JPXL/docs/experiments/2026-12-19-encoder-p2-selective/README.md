# P2 selective first-quantizer correction

**Keep production unchanged and P2 open.** Selective correction preserved more existing one-probe hits than the [previous always-try correction](../2026-12-19-encoder-p2-postquant/). Fast saved 24 full probes at the cost of 27 replans. Balanced spent four extra plans and seven additional full probes. These results already exclude the 90% one-probe gate. With 90 and 95 repeats on this subset alone, at most 612 Fast and 607 Balanced requests could win out of 702. The requirement is 632 per effort.

## What each check bought

Each effort has 138 requests. P1 and the earlier correction supply verified controls. The intermediate rows are [decision replays](probe-replay.csv) selecting between those outcomes. Only the final selective row was encoded with the new policy. “Plans” is a lower bound of rendered probes plus discarded initial plans. It excludes any additional finalist rebuilds.

| Policy | Fast moves | One | Full | Plans | Balanced moves | One | Full | Plans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | 0 | 32 | 269 | 269 | 0 | 47 | 286 | 286 |
| Previous correction | 118 | 76 | 203 | 321 | 98 | 54 | 263 | 361 |
| Direction safeguards only | 63 | 60 | 229 | 292 | 39 | 52 | 275 | 314 |
| Safeguards and uncertainty | 31 | 49 | 243 | 274 | 22 | 46 | 282 | 304 |
| Safeguards and cost | 63 | 60 | 229 | 292 | 7 | 40 | 297 | 304 |
| Selective | 27 | 48 | 245 | 272 | 4 | 43 | 293 | 297 |

On Fast the uncertainty test removed five of the seven lost hits in the direction-only rule. Adding price then avoided four replans while losing two probe savings. On Balanced adding price to the uncertainty rule avoided 18 replans but cost 11 full probes. The gate collected plan statistics on 69 Fast and 15 Balanced requests. All 245 retained streams reproduced P1 and all 31 corrections reproduced the previous trial. The independently calculated decision agreed in all 276 cases.

## Compression and SSIMULACRA 2 on one host

All 276 requests succeeded at or above the canonical internal floor. No new independent miss appeared. Balanced fixed one. Median size and median matched-score BD-rate were unchanged, although the total bytes increased and some files lost quality.

| Development measure | Fast P1 | Fast selective | Balanced P1 | Balanced selective |
| --- | ---: | ---: | ---: | ---: |
| Mean full probes | 1.949 | 1.775 | 2.072 | 2.123 |
| Independent below target / 138 | 23 | 23 | 26 | 25 |
| Q95 below target / 23 | 14 | 14 | 13 | 13 |
| Worst deficit | 3.751 | 3.751 | 3.807 | 3.807 |
| Worst individual score change | — | −0.787 | — | −0.396 |
| Total bytes change | — | +0.552% | — | +0.081% |
| Largest individual growth | — | +7.08% | — | +3.15% |
| Median family BD-rate | — | 0.000% | — | 0.000% |
| Mean family BD-rate | — | −0.048% | — | +0.009% |
| Families larger / smaller at matched score | — | 5 / 9 | — | 3 / 0 |

The largest Fast loss was art_20_f24b3720 at Q85. Balanced's was diag_delta_palette at Q75. Neither Q95 direction passed the fitting safeguards. All [16 December Q95 controls](matched-december.csv), including routed inputs, reproduced P1 and met the internal floor. Independent misses remained 6/8 Fast and 7/8 Balanced. This control overlaps the screen and is counted separately.

[Individual pairs](paired-scores.csv) · [By target](stats-paired-scores.csv) · [Matched summaries](matched.csv) · [Image curves](matched-curves.csv)

### Why P1 was rescored

The first check reused archived scores for unchanged streams. Fresh scores of identical streams from the previous experiment showed discrepancies. Re-encoding P1 on the selective host reproduced all 286 reference streams, covering the union of the screen and December controls. The pinned djxl output files matched their archived hashes in only 25 cases. External scores changed in 256 cases, all with changed decoded hashes. Three crossed a target. The largest shift was 0.0849 on edge_bike_1024 at Balanced Q90. All [12 within-host repeats](repeat.csv) on small Fast images reproduced both decoded file and score. These checks locate a difference by the decode output stage. They do not establish its cause.

The [drift audit](drift.csv) retains both score sets. The comparison above uses new same-host P1 scores throughout, including one shared score where both arms emitted identical bytes. This changes the earlier Fast reference miss count from 22 to 23 and the Balanced Q95 count from 14 to 13. Use the same reference reconstruction environment when interpreting sub-point changes.

## Q85 paired wall time

| Selective versus control | Effort | Ratio (95% interval) | Control p95 | Selective p95 |
| --- | --- | ---: | ---: | ---: |
| P1 | Fast | 0.9748 (0.9267–0.9958) | 995 ms | 982 ms |
| P1 | Balanced | 0.9850 (0.9793–0.9972) | 1563 ms | 1584 ms |
| Previous correction | Fast | 1.0125 (0.9948–1.0651) | 799 ms | 975 ms |
| Previous correction | Balanced | 1.0072 (0.9853–1.0432) | 1796 ms | 1579 ms |

Fast saved 2.52% and Balanced 1.50% versus P1. Neither reached 20%, and Balanced p95 increased. Neither effort showed a clear speed difference against the previous correction. These [short paired measurements](timing.csv) cover the complete executables. They cannot attribute the small P1 advantage to the gate alone.

## Where the decision broke down

The price estimates correctly identified expensive small-image replans on Balanced. On that tier even a certain initial miss could not repay the plan using the fitted hit rates, so the gate skipped feature collection. The remaining four Balanced moves all occurred on larger images. The two Q75 changes and both bicycle-view changes displaced four valid one-probe hits and cost seven additional full probes. At Q85 and Q90 the bicycle crop had estimated directional confidence of 95.2% and 96.8%. Its actual P1 first scores were 85.213 and 90.200, both in band.

The [support audit](support.csv) found 56 small and only seven large fitting families. The Q85 finer Balanced direction had 14 training moves overall and **zero** in the larger tier. Q90 had 25 overall and two in that tier. The Q75 coarser direction had 45 overall and seven there. Counting direction support across tiers while charging tier-specific prices let the controller spend only in a tier where the evidence was sparse. This is evidence of poor transfer on these requests. It does not establish that area alone caused the error.

A post-run replay required each selected direction to pass the same safeguards in its own cost tier. It kept 20 Fast corrections, gave 42 one-probe hits and used 252 full probes. It declined every Balanced move, restoring the P1 result. This is a sensitivity check on observed streams with no new timing. Before another Balanced trial, collect more independent large fitting families or find a lower-cost way to replan small inputs. Keep the correction inactive wherever the direction lacks direct support.

## Rule and calibration

The [diagnostic harness](../../../tools/p2/selective/) uses the [selected-plan predictor](../2026-12-19-encoder-p2-postquant/) in a disposable copy of P1 with the production renderer cursor. Retain its predicted log loss, midpoint aim, capped step and anchor reuse. Reuse the original target band and exact canonical verification for every candidate that can win. No new metric or relaxation of the floor.

Each effort has 63 non-routed fitting families and six targets. For each family, refit the original 35-input ridge predictor with that entire family excluded, then encode its six requests with the previous correction rule. This gives 756 actual fitting encodes across both efforts. Each target gets 63 signed prediction errors in log loss per effort. All inference inputs are fixed before the separate development screen. Prior studies informed this design, so this is a development screen, not a fresh generalization claim.

1. Use the fitting outcomes to exclude directions with fewer than 12 moves, no net full-probe savings, more than 10% losing over one internal score point, or more than 25% growing over 5% in bytes. These are experimental risk limits. They do not establish independent quality or compression parity.
2. From P1's archived reused pixel probes, estimate the fraction of a repeated probe spent planning. Add half a millisecond to each truncated plan and render-plus-score duration, then divide pooled plan time by their combined time. Use separate estimates below and above 262,144 pixels, with equality in the larger tier. The rule never branches on live timing.
3. Estimate the corrected one-probe probability by target, effort and direction with one added hit and one added miss. Before collecting block statistics, skip collection when neither supported direction could pay for a replan even assuming the initial candidate is certain to miss.
4. Otherwise add each signed calibration error to the initial prediction. Require at least 48 of 63 samples to miss the capped band on the proposed side. Estimate the chance of an initial in-band hit from the same samples. Correct only if the estimated increase in hit probability exceeds the planning fraction. This prices one avoided full probe against the up-front cost of an extra plan. It ignores later search dynamics.

| Effort | Reused probes below cutoff | Planning share | Reused probes at or above cutoff | Planning share |
| --- | ---: | ---: | ---: | ---: |
| Fast | 320 | 9.63% | 39 | 10.06% |
| Balanced | 450 | 47.18% | 24 | 13.20% |

The correction success probability and error distribution pool the two size tiers. The cost model separates them. [Calibration table](calibration.csv) gives the per-direction sample counts and signed error quartiles.

## Verification and timing

The screen uses the earlier 23 non-routed images from 22 development families with both bicycle views together. Each stream had to match the hash of either P1 or the prior correction, as selected by a separate Python implementation. New corrections went through both JPXL and djxl decodes and independent rust-av SSIMULACRA 2 scoring. Exact P1 matches share the refreshed P1 score in the final tables. The [P0 method](../2026-12-19-encoder-p0/) computes BD-rate over the common score range per image and then takes medians within and across families.

All experimental builds, fitting, measurements and policy tests used a dedicated 50 GiB high-memory Colab CPU runtime, Intel Xeon at 2.20 GHz, Rust 1.97.1 and locked release builds. Measurements pin CPU IDs 0–3 on four distinct physical cores. The first screen encodes overlapped the library test build. Only subsequent untraced, isolated ABBA runs supply timing. Each timed stream must reproduce its expected hash. Ratios take the median of two paired ratios per image, then medians within and across families. Intervals resample the 22 families 10,000 times with seed 42. The p95 values pool 46 raw times per arm and effort. The two control comparisons use separate timing runs. The selective model embeds its weights and the previous trial reads them at runtime. The P1 comparison includes the existing renderer cursor optimization.

The release policy library passed 191 tests with two ignored. The normal production workspace was unchanged by this trial. All 20 holdout families stayed sealed.

| Artifact | SHA-256 |
| --- | --- |
| P1 | 812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af |
| Previous correction | 79e95bc0b7580b004dcc408c21f819d4583b0ec117454ae9296ceb4531e6a968 |
| Selective | 56cd201b7de943cce0e1ae6942c3210b435f4d57ecfc73a970b6e47e91ca9d7e |
| Frozen Rust table | 4490ca62d48e0fc46a79a4854908149e792cd673e5e5ff29c30de02cea8e8143 |
