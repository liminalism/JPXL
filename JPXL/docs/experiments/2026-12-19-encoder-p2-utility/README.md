# Balanced initial quantizer decisions using predicted cost and quality

19 December 2026 · P2 development experiment

**Keep the production planner unchanged.** The frozen pilot collected features on 18 small Q85 requests and changed zero initial quantizers. All 151 primary outputs matched production byte for byte. Q85 time was indistinguishable from production. The policy therefore preserves quality by declining the moves and makes no progress toward the one-probe target.

## Screen result

The 138 non-routed Balanced requests cover 23 development images from 22 families and six targets. All independent scores come from this host. The [screen rows](screen.csv) store the production stream, the diagnostic alternative and the actual emitted hash separately. The [policy totals](counts.csv) select only the corresponding action from each pair.

| Policy | Collected | Moved | One probe | Full probes | Independent misses | Byte change | Mean family BD-rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached production | 0 | 0 | 47 | 286 | 26 | 0 | 0 |
| Prior 12.8% rule | 54 | 17 | 51 | 273 | 27 | +2,536 | +0.0439% |
| Outcome predictions without the target check | 54 | 1 | 47 | 286 | 26 | −154 | −0.0113% |
| Frozen gate with the target check | 18 | 0 | 47 | 286 | 26 | 0 | 0 |

The pilot retained every internal success. The worst independent shortfall remained 3.876 points. Q95 had 14 misses among 23 screen requests. All 16 December Q95 controls stayed byte-identical, with six independent misses among eight Fast requests and seven among eight Balanced requests. Three controls overlap the screen. The [matched scores](quality.csv) and [image curves](curves.csv) use the P0 BD-rate routine. Median family BD-rate was zero for all policies.

With 91 repeats on this subset, at most 611 of 702 Balanced requests could win in one probe even if every other request succeeded in one. P2 requires 632. Fast is a Q95 control only. The 20-family holdout stays sealed.

## What the gate missed

We measured both choices for all **32 supported alternatives**, including proposals skipped by the early target check. Of these, only two matched or improved production bytes and independent score while meeting the external target. Only one also ran faster. This is a hindsight count on these proposals. It does not bound other quantizer choices, other images or a different control policy.

| Alternative | Byte change | Independent score change | Full probes | Direct time saved |
| --- | ---: | ---: | ---: | ---: |
| dandelion_03, Q75 | −135 | +0.0138 | 2 → 1 | +29.34 ms |
| art_07_9dcdcd0f, Q85 | −12 | +0.3593 | 3 → 4 | −49.05 ms |

Q75 was skipped before collection. Even with collection forced, the model predicted a 0.0564-point loss on dandelion_03. Its actual improvement was only 0.0138 points. All four paired samples saved time, from 26.63 to 32.93 ms. Direct savings use the median A minus C time including collection. The [alternative timing samples](alternative_time.csv) use the same diagnostic executable as fitting and verify both output hashes. They are separate from the production timing comparison.

The 12.8% comparator's new Q85 miss on sunflowers_00 reproduced on this host. The alternative fell from 85.2000 to 84.9525. Its predicted miss risk was just 3.07%, below the 5% cutoff. The byte, score and time estimates rejected the move. The risk prediction alone would have failed to protect this case.

Without the early collection check, the outcome policy chose only art_11_c7888c54 at Q75. It predicted +0.0204 points and actually lost 0.6416 points. Its full-probe count stayed at two. This is why the policy with a smaller total output also fails the preservation test.

**Next experiment.** Measure a small set of alternative first rungs on fitting families, holding cover, verification and the fallback controller fixed. Count how often any rung preserves bytes and independent score while saving time. The present single proposed move provides only one new one-probe win under all three conditions on this screen. Establish that a richer set has enough useful choices before fitting a more complex selector.

## Forecast accuracy

| Panel | Supported moves | Byte change MAE | Score change MAE | Net time MAE | Time sign correct | Predicted / observed misses | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Family-excluded fitting | 101 | 2.32 pp | 0.435 | 15.78 ms | 53/101 | 4.25 / 4 | 0.0402 |
| Separate development screen | 32 | 2.30 pp | 0.384 | 17.70 ms | 19/32 | 1.28 / 2 | 0.0611 |

The [forecast rows](forecasts.csv) and [accuracy summary](accuracy.csv) use percentage points of relative byte change. MAE means mean absolute error. For matching the two model terms, net time is the measured gross saving minus the measured collection charge. Separate medians can differ slightly from the direct A minus C median. The sign agrees with the model in 19/32 cases by either method. Collection averaged 0.224 ms across the 54 screen requests in the diagnostic measurement. Per-case estimates are noisy enough to include negative differences.

The constant fitting miss rate scores 0.0591 on the screen, slightly better than the learned risk model. The screen has only two below-target alternatives, one already below target in production. Fourteen proposals passed the predicted byte check. Only one of those also passed the predicted score check. It passed both risk and time but was in the disabled Q75 cohort. Of the 11 supported Q85 proposals, four passed predicted bytes and none of those passed predicted score.

The [64 repeat encodes](repeat.csv) reproduced each pair's stream, djxl output and independent score. The receipt check also verifies disjoint fitting and screen families, the selected hash for each active encode and every timed stream. No new screen result fed back into the model.

## Decision before the first reconstruction

The [replay harness](../../../tools/p2/utility/) patches a disposable copy of the current encoder. It keeps the existing post-quantization predictor, capped step, anchor reuse, internal verification and navigator. The supported directions remain coarser at Q75, either sign at Q85 and finer at Q90 on images smaller than 262,144 pixels. Other targets, larger images and Fast skip the experiment. No decision depends on an image identifier, a timer, emitted bytes or a score from the current request.

1. Before collecting transform statistics, use a fixed target-level budget derived only from fitting outcomes. A target must have positive estimated savings after paying for collection on **every** request at that target.
2. For an enabled target, observe the chosen transform cover, quantization errors and sparsity during the normal first plan. The unchanged first-score predictor proposes a quantizer move. Estimate the effects of that move on the final verified output. Inputs are image area, initial log scale, target log loss, navigator slope, signed step and magnitude, two luma error features, luma and chroma sparsity, and mean log transform area.
3. Three ridge fits estimate percentage byte change relative to the eventual uncorrected stream, independent SSIMULACRA 2 change in points, and time saved by moving relative to collecting and retaining. A regularized logistic fit estimates the probability of a corrected stream falling below the independent target. Features are standardized on the fitting rows. Each fit uses a penalty of 12 on the slopes. The logistic intercept includes a half-weight positive and a half-weight negative at the feature mean.
4. Subtract the predicted collection time from the predicted time saving. Require nonpositive byte growth, nonnegative score change, at most 5% estimated independent miss probability and strictly positive net time savings. The 5% limit is a diagnostic choice. It does not relax verification or authorize any new miss in production.

The [frozen model](final.json) is compiled into the pilot. The original two-cost-tier price gate remains available as a comparator. The audit switch forces all supported alternatives solely to label outcomes. The active gate runs separately without that override. Python reconstructs the forecasts from the Rust feature vector and compares all six estimates and the resulting decisions before checking the selected stream and navigation.

## Fitting and calibration

The fitting panel used 56 small development families, each at Q75, Q85 and Q90. The original score model's estimate for a fitting request excluded its whole family. The [label table](labels.csv) includes 168 production references and 101 supported moves with fresh JPXL and djxl decodes. Independent SSIMULACRA 2 was scored on djxl output. The [timing table](training_time.csv) compares three actions in one executable. A skips collection, B collects without moving, and C collects and moves. Unsupported proposals get only A and B. Two mirrored blocks give four observations per action with rotated ordering. The same proposal estimate is supplied to B and C. Use the median of paired differences per request. Collection cost is B minus A. Gross savings are B minus C.

The [first model](validation.csv) estimated risk from a predicted continuous margin and family-excluded residuals. Two genuine deficits of over 18 points from one family distorted the fit. It predicted 38.24 misses on the 101 supported fitting corrections. Only four occurred. The area fit for collection cost also had an unstable negative slope over a narrow area range. We kept every case, switched to binary risk and charged the pooled mean of **0.553 ms per collection**. Neither change used the screen.

The [family-excluded predictions](crossfit.csv) estimate 4.25 misses. Their Brier score of 0.0402 trails the constant fitting prevalence at 0.0380, where lower is better. Aggregate agreement does not establish useful individual risk estimates. Of 14 fitting moves passing the four per-request checks, seven grew and seven lost independent score. One fell below target. Six had nonpositive measured net savings.

| Target | Requests | Admitted moves | Measured gross saving on moves | Collection charge | Fitting net | Collect on screen |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Q75 | 56 | 11 | 6.96 ms | 30.97 ms | −24.01 ms | No |
| Q85 | 56 | 3 | 40.07 ms | 30.97 ms | +9.10 ms | Yes |
| Q90 | 56 | 0 | 0 ms | 30.97 ms | −30.97 ms | No |

For the [target check](targets.csv), sum realized gross savings from the out-of-family admissions and subtract the predicted collection charge for all 56 requests. This fits the target filter. The separate screen evaluates it. Q85 depended on a single request that saved 34.63 ms but lost 0.21 independent points. Treat the target selection as fragile.

## End-to-end timing

Each [block](paired.csv) uses four fresh CLI processes with both ABBA and BAAB orders per request. Untraced samples exclude hashing, decoding and scoring by the external metric. Every stream hash must match its verified outcome. Take the median neighboring trial/control time ratio within request, then medians within image and family and across families. The [intervals](wall.csv) resample families 10,000 times with seed 42. P95 values pool raw times by arm.

| Trial against control | Requests | Family median ratio | 95% interval | Control p95 | Trial p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Active against production, Q85 | 23 | 0.9973 | 0.9922–1.0118 | 1006.23 ms | 1040.20 ms |
| Active against production, eligible | 54 | 0.9931 | 0.9906–1.0046 | 112.28 ms | 111.81 ms |
| Active against disabled pilot, eligible | 54 | 1.0072 | 0.9977–1.0113 | 110.79 ms | 112.63 ms |
| Without target check against disabled pilot, eligible | 54 | 1.0033 | 0.9978–1.0072 | 108.25 ms | 110.81 ms |
| Old price against disabled pilot, eligible | 54 | 1.0049 | 0.9916–1.0111 | 110.86 ms | 114.24 ms |
| Active against P1, Q85 | 23 | 0.9438 | 0.9264–0.9638 | 986.51 ms | 1019.65 ms |

All comparisons against current production or the same pilot disabled include parity. The Q85 p95 against production rose 3.4% on a screen that includes five larger images with no eligible changes. Against P1 the 5.6% median reduction includes earlier renderer and planner work. It falls short of the 20% P2 requirement and p95 is higher.

## Reproduction and checks

All measurements and builds used one 50 GiB AMD EPYC 7B12 high-memory CPU Colab host with four threads on distinct physical cores 0–3. Builds used Rust 1.97.1 with locked dependencies and disk targets. The frozen policies run in a disposable workspace. No production Rust file changed in this experiment.

| Input | SHA-256 |
| --- | --- |
| P1 | 812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af |
| Cached production | 7d05fd479af0c9d2f9dba7334e34e569a9cd49c131c297497fab4bb49badecdf |
| Label and timing binary | 37b2c4f58658229ae551f2085f2cbe4955abfb48b06729eb412e78db9e5dd272 |
| Frozen model | 9931326f85c6a84bc6cd07391acb52874a13fc678e96d4772ab58722caf9b02f |
| Exported Rust constants | e2ba3cd5234c4c06e9527868825fb9cfaaa0bfe8994696e1f2bc1707bc81a7a1 |
| Pilot | 2da63d6d545de1ef861b49ab858eee916d75d47b094b743b9c46ef2ced94be21 |

The diagnostic policy suite passed 194 tests with two ignored. On a clean production copy, the locked workspace build, formatting, all-target Clippy with warnings denied and locked release tests passed. The release suite reported 1,823 passed, 12 ignored and no failures.
