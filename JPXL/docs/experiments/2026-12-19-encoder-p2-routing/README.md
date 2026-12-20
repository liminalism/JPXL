# P2 route selection and first-price experiments

These are development measurements in a disposable Rust 1.97.1 release build, using a 50 GiB high-memory Colab CPU session and four pinned physical cores. The [P1 binary](../2026-12-19-encoder-p1/) and [P2 traces](../2026-12-19-encoder-p2/) are the references. The [replay instructions](../../../tools/p2/route/) include the source transformations. No production setting changed. The P0 holdout was excluded.

## Routing

On the 11 classifier-positive images, P1 first constructs a VarDCT result. It then tries a reduced 64-colour palette, optionally a 256-colour palette and finally an exact escape. Test the palette competition first at Q75 or higher on inputs with at most 3,072 unique colours. This fixed cutoff selects nine images at each of four targets. Verification uses the published metric and full precision. Every scored palette counts, including a losing attempt. Exact shortcuts contribute zero one-probe wins.

[Per-request results](routes3.csv) include the 36 newly encoded requests per effort and 30 unchanged requests per effort carried forward from P1 by construction. [Per-image curves](route-summary.csv) use the P0 BD-rate routine on the six independent scores. The original every-fourth-family screen includes two routed families, only one eligible. The other nine routed families were development diagnostics. No family crosses the partition. The broad trial matched P1 on 70 of 72 new streams. Both changes occurred outside the screen.

| Balanced request | P1 bytes | Early bytes | P1 independent | Early independent | Per-image BD-rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flowchart Q95 | 44,834 | 48,512 | 89.2856 | 100 | −0.65% |
| Dark code UI Q90 | 281,502 | 347,762 | 89.8039 | 100 | −9.25% |

Both exact escapes improved independent quality but increased bytes at the same requested setting. The guarded trial keeps the completed palette competition when its winner scores 100 and the input has more than 64 colours. It then runs VarDCT and applies P1's size comparison without scoring any palette twice. Smaller native palettes can still exit directly. An ambiguous competition still pays for VarDCT. The guard was chosen using development outcomes and needs independent validation.

## Guarded results and coverage

[Guarded replay](guarded.csv) enabled both experimental changes. All 72 affected streams were byte-identical to P1, preserving compression and both scores on this sample. The guarded arm exited early on 32 of 36 requests per effort and reused the completed competition on the other four. Full counts below combine those measurements with the 30 unchanged routing decisions per effort. This is a routing-only comparison. Cache identity outside the tested cases is unproven.

| Per 66 routed requests | Fast | Balanced |
| --- | ---: | ---: |
| P1 full scores | 242 | 227 |
| Guarded full scores | 158 | 148 |
| Non-exact palette scores including losers | 77 | 77 |
| Exact shortcuts | 11 | 8 |
| New single-score wins | 19 | 19 |
| Independent misses, unchanged | 8 | 10 |

On the original screen the two routed families contributed one new win per preset. Fast scores fell from 45 to 37 and Balanced from 34 to 31. On the other nine families the remaining 18 wins reduced full scores from 197 to 121 and 193 to 117 respectively.

With the P1 non-routed policy this brings development coverage to 138/582 Fast and 166/582 Balanced. For a feasibility calculation only, substitute the earlier conservative seed's non-routed counts of 501 and 510. That yields 520 and 529 wins before the holdout. Even with perfect holdout performance the ceilings would be 640 and 649 out of 702. Reaching 632 would take 112 and 103 wins out of 120 respectively. No combined seed build was measured. The earlier seed increased nominal bytes too much to promote. Keep the holdout sealed and tackle the non-routed predictor and first render next.

## First price

For the Fast and bounded Balanced configuration sets, cache per-cluster token counts, total counts and extra-bit totals. Combine two cached histograms for edge pricing in ascending token order, preserving the original arithmetic. Accepted merges still use the original exact price. This avoids repeatedly merging raw-value lists and tokenizing them just to decide whether an edge should enter the queue.

[Cache-only ABBA samples](cache3.csv) comprise two ordered pairs on each of 25 Q85 images per effort. All 200 encodes matched the archived P1 stream hashes. Paired ratios use the median within image, then within family, then across families. The [summary](cost-summary.csv) resamples 24 families 10,000 times with seed 42. Phase timers are integer milliseconds. A zero denominator excludes that image for that phase only.

| Median trial / P1 | Fast | Balanced |
| --- | ---: | ---: |
| First exact price, training plus emission | 0.9512 | 0.9195 |
| Entropy training across all prices | 0.9239 | 0.8922 |
| Emission across all prices | 0.9873 | 1.0192 |
| Traced wall | 0.9849 | 0.9656 |

First-price 95% intervals were 0.9403–0.9649 and 0.8942–0.9487. Wall intervals were 0.9620–0.9939 and 0.9518–0.9856. The gain is concentrated in pricing. Wall savings of 1.5% Fast and 3.4% Balanced cover only a fraction of the 20% goal.

On images with only one exact price, the median image-level first-price ratios were 0.9470 Fast (25 images) and 0.9170 Balanced (17 images). Wall ratios were 0.9861 and 0.9661 respectively.

## Route latency

[Untraced ABBA pairs](paired3.csv) compare frozen P1 to the broad route-first trial with the token cache enabled on the nine eligible Q85 images per effort. All 72 timed invocations checked stream hashes. These early exits skip VarDCT pricing, so adding the cache savings to the route savings would double count work. Median wall ratios were 0.7445 Fast (95% family interval 0.6889–0.8409) and 0.7211 Balanced (0.5942–0.7414). Even the slowest ratios were 0.8463 or less. These timings describe the broad binary on the affected subset. They do not establish the full-panel median or p95 for the guarded build.

## Build pins

- P1 `812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af`
- Broad trial `3af4b626bdd7e7d876a5c0054c2771860bd9a729e52e1e4a01da5f04247d4cb8`
- Guarded trial `047a4eee07e1001261e5b205d57a1412e0c5e350b7fca6aa37080d64bc61e16a`
