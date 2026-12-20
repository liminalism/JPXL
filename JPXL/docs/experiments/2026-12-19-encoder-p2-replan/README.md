# Balanced replanning on small images

19 December 2026 · P2 development experiment

**Keep the planner optimization.** A reused plan took 0.830 ms at the median on small screen images, down from 4.548 ms. End-to-end time fell 6.1% on requests that reused a plan and 4.3% across all small screen requests. Every scored stream, probe choice and internal score matched the pre-change release build.

P2 remains open. Against the frozen P1 binary, the Balanced Q85 screen saved 4.6%, short of 20%. This change makes a repeat cheaper and leaves the number of repeats unchanged. No claim about Fast timing, holdout performance or parity with cjxl follows from this screen.

## What changed inside a probe

The [stage summary](phase_summary.csv) covers the same 136 reused plans and 108 fresh plans per arm on small screen images. Values are medians. Table counts are per plan.

| Probe and measure | Previous production | Trial |
| --- | ---: | ---: |
| Reused plan, total | 4.548 ms | 0.830 ms |
| Reused plan, HF setup | 3.740 ms | 0.075 ms |
| Reused plan, quantize coefficients | 0.702 ms | 0.641 ms |
| Reused plan, quantizer count | 21 | 14 |
| Fresh plan, total | 14.973 ms | 15.020 ms |
| Fresh plan, HF setup | 3.665 ms | 3.722 ms |

Median reused planning time fell 81.8%. HF table setup fell 98.0%. Initial plan construction remained about 15 ms. The large Q85 screen produced only two reused plans, too few to generalize a stage estimate.

## End-to-end Balanced timing

The [wall summary](wall.csv) reports family median trial/control time ratios. Lower values are faster. The columns at right give pooled p95 times in milliseconds. Each row compares against previous production unless marked P1.

| Panel | Requests | Ratio | 95% interval | Control p95 | Trial p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small screen, all six targets | 108 | 0.9566 | 0.9364–0.9686 | 135.04 | 124.89 |
| Small, reused at least once | 81 | 0.9395 | 0.9233–0.9632 | 139.28 | 128.75 |
| Small, no reuse | 27 | 1.0054 | 0.9988–1.0159 | 106.91 | 106.26 |
| Small development, Q85 | 74 | 0.9472 | 0.9348–0.9639 | 149.98 | 138.39 |
| All screen, Q85 | 23 | 0.9624 | 0.9320–0.9816 | 865.77 | 888.25 |
| Larger screen, Q85 | 5 | 0.9833 | 0.9757–1.0266 | 2323.99 | 2204.43 |
| All screen, Q85 versus P1 | 23 | 0.9539 | 0.9344–0.9797 | 1079.51 | 1072.00 |
| All screen, Q85 repeat | 23 | 0.9670 | 0.9389–0.9911 | 1090.71 | 1069.64 |
| Larger screen, Q85 repeat | 5 | 0.9972 | 0.9915–1.0024 | 2254.09 | 2231.55 |

The initial Q85 screen pooled twice as many samples per small image as per large image. Its 2.6% higher p95 landed on diff_madonnina, a large image without reuse. The [follow-up](repeat.csv) ran both orderings on all 23 images. Its median improved 3.3% and p95 fell 1.9%. The different sampling weights move the percentile across images. Compare arms within each run. Neither the small no-reuse panel nor the four larger families establishes a reliable change. Peak reported RSS on the small panel was 61,440 KiB for both arms. The equal-sample Q85 peak rose from 1,288,664 to 1,297,208 KiB.

## What a correction costs now

The separate [fitting data](reprice.csv) contain 450 corresponding reused steps from 336 requests across 56 small development families. Every step matched on rung and score. Planning fell from 4.570 to 0.813 ms at the median and from 5.003 to 1.073 ms at p95. The paired family ratio was 0.1773 with a 95% interval of 0.1723–0.1848.

Planning consumed about **12.8%** of combined planning and render/score time after the change, down from **45.0%** on this same host. This is the sum of plan time divided by the sum of both components. Each integer-millisecond render/score observation uses its bin midpoint. This share excludes other CLI costs. Use it to reassess the economics of a correction before reconstruction. No timing threshold was installed and no model was retrained. The first plan still pays for all transforms, and reconstruction and scoring now take most of the cost of an additional probe.

## Compression and quality

[Scored identity checks](identity.csv) covered 138 Balanced screen requests and the 16 December Q95 controls, with three overlaps counted once. All **151/151** had identical stream hashes, byte counts, probe sequence, selected rungs, exact pricing counts and internal scores against previous production. The control streams also matched the pinned hashes from the earlier development captures. Every internal success reached its target. JPXL and djxl decoded the common stream. Each pair shares one fresh independent SSIMULACRA 2 score on the djxl reconstruction. No archived score is used for the comparison. With the same stream at each point, rate and quality deltas are zero without interpolating a BD-rate curve.

| Panel | One full probe | Total full probes | Independent below target | Largest shortfall |
| --- | ---: | ---: | ---: | ---: |
| Balanced, six targets | 47/138 | 286 | 26/138 | 3.8760 |
| Balanced, Q95 screen | 14/23 | 35 | 14/23 | 3.8760 |
| December Q95, Balanced | 4/8 | 15 | 7/8 | 5.7144 |
| December Q95, Fast | 4/8 | 19 | 6/8 | 3.7225 |

The December controls used 34 full probes in total. The existing independent misses remain, including 13/16 on December Q95. The non-routed development screen is a diagnostic subset of the P2 quality panel.

The [18 extra comparisons](extra.csv) all matched stream hashes for two image sizes across Fast and Balanced Q85 and Balanced 1.5 bpp, each at four threads, one thread and four threads with AVX2 disabled. The added multi-group tests compare a fresh cover to both reuse modes, then a warm to a cold workspace at a different rung. They also exercise cache invalidation.

The locked workspace build, format check, all-target Clippy with warnings denied and workspace release tests passed on Colab. The release suite reported 1,823 passed, 12 ignored and zero failed. The initial source archive omitted handmade test fixtures. Restoring the tracked tests directory resolved that setup failure without changing any assertions. All 285 checked Rust, manifest and lock inputs matched the local source after line-ending normalization.

## Implementation and scope

Balanced reuses a chosen block cover and usually its chroma-from-luma factors when moving to another quantizer. It previously rebuilt the unscaled dequantization matrices and frequency weights for every possible transform at each probe. That fixed cost dominated small-image replanning.

The [policy planner](../../../crates/jpxl-encode-policy/src/lib.rs) keeps one immutable table set per quantization workspace. Changing the transform vocabulary, dequantization preset or frequency weighting invalidates it. A fresh cover still considers the complete vocabulary. With a reused cover each selected transform is marked across all LF groups. The mask also keeps DCT8 for lambda calibration and the chroma fallback. Steps, zero thresholds, rate-distortion weights and all quantizer-dependent decisions are recalculated at the new rung. The cache retains one set of unscaled tables for the request, with no shared global state. It also avoids copying the frequency arrays while installing per-rung weights.

The optimization affects the common pixel planner, including callers outside perceptual Balanced. No change was made to the initial guess, search budget, acceptance band, rescue policy, metric, or emitted syntax. The rejected selective-correction policy stays off. The 20-family holdout stays sealed.

## Measurement design

All builds, tests and performance comparisons ran on the same high-memory CPU Colab runtime (50 GiB, AMD EPYC 7B12). CLI samples use CPU IDs 0–3 on distinct physical cores and four threads unless explicitly varied. Rust 1.97.1, locked dependencies, release profile, stripped debug information. [Replay instructions](../../../tools/p2/replan/) include the scripts. The controls are the production renderer cursor before this optimization and the earlier frozen P1 binary. The cursor control isolates this work. P1 also includes the effect of the prior renderer change in its comparison to the trial.

The fixed non-routed screen has 23 development images from 22 families at Q50, Q65, Q75, Q85, Q90 and Q95. “Small” means fewer than 262,144 pixels, following the preceding replan cost study. The 18 small screen images account for 108 requests. Neither the larger images nor no-reuse requests are dropped from the Q85 screen. The additional small Q85 development comparison includes 56 images from the fitting families.

Stage timings use [instrumented control](phase0.csv) and [instrumented trial](phase1.csv) binaries. They include setup, quantizer construction, structure work, coefficient quantization and assembly. Total planning includes validation, drop and diagnostic logging. Separate instrumented builds were used for profiling, with tests and formatting finalized afterward. These measurements explain the cost breakdown. Only uninstrumented, untraced release runs supply end-to-end timing.

The [raw wall samples](paired.csv) use fresh CLI processes with hash checks outside timing. Small incremental comparisons run both ABBA and BAAB. The five larger Q85 requests and the P1 comparison use ABBA. For each image and target take the median of neighboring trial/control ratios, then medians within image and family and across families. Intervals resample families 10,000 times with seed 42. Raw p95 values pool samples per arm. This is development timing, not a release-wide comparison against cjxl.

## Release pins

| Build | SHA-256 |
| --- | --- |
| Frozen P1 | 812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af |
| Pre-change cursor | 7949fa2a167cd00e5887026a4cc99f7335c4fa6cfc7ec4a075b2525a8447472e |
| Optimized | 7d05fd479af0c9d2f9dba7334e34e569a9cd49c131c297497fab4bb49badecdf |
| Instrumented control | 55c71fdb4a43ea70bf5b2f2bca969f57281b9fdaaff857018ba17794e190c584 |
| Instrumented trial | 4e8bd42cc1737d5c7f26410bd4678375212c78a7584487d3354653eedb618404 |
