# P2 non-routed quality prediction and first-render setup

Keep the exact renderer speedup. Leave the controller seed and verification rules unchanged. Both model experiments increased typical bytes at the same requested setting. The holdout remains sealed.

## Lookup table

The renderer maps a linear sample to its quantized display level. It prepares a 65,536-bucket guide by counting how many ordered thresholds each endpoint reaches. Previously each bucket used two binary searches. Bucket endpoints increase through finite non-negative values, so a single forward scan can carry the count from one endpoint to the next. The new test compares all 2,097,152 endpoints at depths 1 through 16 with independent searches. Existing tests check scalar round-trip agreement at threshold neighbours and special values.

[Traced Q85 measurements](trial-guide.csv) used ABBA followed by BAAB for each of 23 non-routed images per effort. All 368 invocations matched frozen P1 probe rungs, scores and stream hashes. [Phase results](summary-guide.csv) take the median paired ratio per image, then per family, then across 22 families. Intervals resample families 10,000 times with seed 42. The lab binary had the fitted seed disabled. First-render times include initial guide construction. Timers use whole milliseconds, so the large relative phase gains on small images have limited precision.

| Trial / P1 | Fast | Balanced |
| --- | ---: | ---: |
| First render | 0.500 | 0.625 |
| First metric | 1.000 | 1.000 |
| Total traced wall | 0.9768 | 0.9892 |
| 95% interval on total | 0.9629–0.9839 | 0.9776–0.9978 |

The [production replay](identity.csv) compared the renderer-only binary with the frozen P1 traces for every development quality request. All 1,164 stream hashes matched, including the routing cases. The complete probe sequence, scores, statuses and palette scores and sizes also matched. Identical streams inherit the archived independent quality scores without rescoring.

A separate [untraced production run](wall.csv) used one ABBA block per image and effort, checking all 184 streams against P1. Median family ratios were 0.9751 Fast (95% interval 0.9621–0.9902) and 0.9919 Balanced (0.9793–1.0013). Fast saved about 2.5% on this screen. Balanced's 0.8% point estimate is inconclusive because its interval includes parity. These short development timings do not meet the full P2 promotion protocol. The renderer change leaves policy defaults intact. Workspace build, release tests, formatting and Clippy passed on a separate high-memory session.

## Non-routed controller

Use the [existing development split and fit](../2026-12-19-encoder-p2/). The 72 fitting families exclude the screen. The screen includes two related bicycle views, kept together, and excludes two routed images. Each effort covers six targets on 23 images. The previous residual fit estimates a correction to the predicted log scale on confident inputs, clipped to ±0.25. On uncertain inputs use only the reserve. Each arm adds a fixed reserve and an additional linear ramp from zero at Q85 to 0.10 at Q95. Accept any feasible first probe. Both arms preserve canonical verification and fallback.

| Effort and reserve | One / 138 | Mean full | Independent misses | Q95 misses / 23 | Same-Q median bytes | Median BD-rate | Worst score change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast P1 | 32 | — | 22 | 14 | baseline | baseline | 0 |
| Fast 0.14 | 98 | 1.304 | 13 | 6 | +4.56% | +0.026% | −2.751 |
| Fast 0.28 | 129 | 1.065 | 9 | 5 | +13.10% | +0.078% | −1.495 |
| Balanced P1 | 47 | — | 26 | 14 | baseline | baseline | 0 |
| Balanced 0.14 | 108 | 1.341 | 16 | 8 | +4.39% | −0.031% | −2.010 |
| Balanced 0.28 | 134 | 1.051 | 12 | 6 | +12.17% | −0.410% | −0.801 |

Neither arm missed the internal floor or required a fresh structural rescue. The larger reserve met the one-probe target on this subset and put every Q95 request through one probe. At Q95 it increased median bytes by 20.2% Fast and 14.9% Balanced. Fast also had two independent misses at Q85 versus one on P1. The extra margin buys coverage at the expense of nominal size and can still reduce individual independent scores. The next predictor needs information that narrows crossing uncertainty before the first score.

[Lower reserve totals](summary-0.14.csv), [requests](trial-0.14.csv) and [curves](curves-0.14.csv) use the same method as the [higher reserve totals](summary-0.28.csv), [requests](trial-0.28.csv) and [curves](curves-0.28.csv). Nominal size is the median paired byte ratio. Matched quality uses P0 BD-rate on common independent SSIMULACRA 2 support per image, then medians within and across the 22 families. The custom arms use fresh djxl reconstructions scored with the pinned independent tool. No blind generalization claim follows from this development screen.

## Replay

See the [high-memory Colab recipe](../../../tools/p2/seed/). Rust 1.97.1, locked release, four physical cores, fresh CLI processes. SHA-256 after stripping debug sections follows.

- Frozen P1 `812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af`
- Diagnostic build `377807ee044e44ab211b26f6a21800e9eafbee502b177a46120c45f1f4e616f5`
- Renderer only `7949fa2a167cd00e5887026a4cc99f7335c4fa6cfc7ec4a075b2525a8447472e`
