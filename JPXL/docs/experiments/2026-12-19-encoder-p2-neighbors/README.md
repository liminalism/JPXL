# Balanced initial quantizers with the transform cover fixed

**Keep the production controller.** Among 189 requests, a choice made with full knowledge of final bytes and independent SSIMULACRA 2 could increase single-probe encodes from 54 to 63. Each new hit required a particular offset. Neither adjacent ladder index yielded a qualifying reduction. Every uniform offset increased bytes or reduced independent quality on some requests.

The 126 remaining repeats already exceed the allowance for the [P2 one-probe goal](../2026-12-19-encoder-p2/README.md). Even granting a single probe on all other 513 requests gives at most **576/702 (82.1%)** against a requirement of **632/702 (90%)**. This bound applies to the sampled starts and production fallback under the preservation rule. It also holds if the zero control is available as a choice and only production needs to be matched. Other quantizers, structures and controllers remain open.

## Where the opportunities disappear

| Fitting subset | Requests | Production one probe | Repeats | One probe meeting internal target | Also meets independent target | Preserves both controls in one probe | Any qualifying probe reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q75 | 63 | 16 | 47 | 29 | 29 | 4 | 8 |
| Q85 | 63 | 15 | 48 | 31 | 29 | 3 | 6 |
| Q90 | 63 | 23 | 40 | 28 | 24 | 2 | 2 |
| Small | 168 | 42 | 126 | 79 | 76 | 9 | 16 |
| Larger | 21 | 12 | 9 | 9 | 6 | 0 | 0 |
| All | 189 | 54 | 135 | 88 | 82 | 9 | 16 |

The target rows and size rows describe the same requests. The last four columns count requests that originally repeated, once per request regardless of how many offsets worked. Production and fixed zero agreed on which 54 requests finished in one probe.

Of the 82 repeats with a one-probe candidate above both floors, 45 could match or beat both sizes and 56 could match or beat both independent scores. **Only nine could do both with the same start.** Each of the nine had just one winning offset. Two were finer by 1/16 octave, four finer by 1/8, one finer by 1/4 and two coarser by 1/4.

The [breakdown of misses](limits.csv) separates two problems.

- Across the 47 repeats without an internal one-probe alternative, all nine fixed first scores were below the target on 17, at or above it on 28, and spanned it on two. A score above target need not terminate the search. The controller can still tighten an overshoot.
- Six more failed the independent floor. Of the remaining 73 without joint preservation, 22 protected only size, 33 only score, four neither and 14 protected each on different offsets. Thirteen of those 14 had consecutive sampled starts with a smaller or equal file on the coarser side and equal or better quality on the finer side. No intermediate win is implied.

[Coverage by target and size](funnel.csv) · [Probe counts and opportunities](headroom.csv) · [Per-request choices](opportunities.csv) · [All qualifying moves](qualifying.csv)

## Size and quality

All 1,890 runs met the internal quality floor. Production rebuilt the structure in eight cases. Fixing the cover at zero offset changed six streams, raised total bytes by seven and introduced one independent miss. Using that control alone would hide a regression.

| Start | One probe | Total probes | Larger than production | Lower independent score | New independent misses | Qualifying reductions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Production | 54 | 418 | 0 | 0 | 0 | — |
| Fixed zero | 54 | 412 | 2 | 2 | 1 | — |
| Previous index | 54 | 416 | 84 | 101 | 3 | 0 |
| Next index | 55 | 412 | 94 | 91 | 5 | 0 |
| −1/16 | 51 | 419 | 76 | 113 | 7 | 0 |
| +1/16 | 47 | 433 | 117 | 75 | 3 | 5 |
| −1/8 | 46 | 425 | 83 | 115 | 8 | 1 |
| +1/8 | 38 | 448 | 104 | 88 | 3 | 5 |
| −1/4 | 34 | 447 | 66 | 117 | 20 | 4 |
| +1/4 | 27 | 471 | 107 | 85 | 5 | 5 |

The last column counts 20 qualifying moves on 16 distinct requests. Picking one of those moves on each and falling back to production elsewhere gives the following retrospective totals. These are combinations of measured outputs.

| Choices | One probe | Full probes | Final bytes | Independent misses | Worst deficit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production | 54 | 418 | 23,625,295 | 19 | 19.4343 |
| 16 chosen moves | 63 | 395 | 23,623,490 | 17 | 19.4343 |
| Also require no internal decrease | 62 | 396 | 23,623,615 | 17 | 19.4343 |

All 16 chosen streams were smaller than production and improved independent SSIMULACRA 2 by 0.0278–1.2149 points. The stricter check removes one Q85 gain. Its internal score fell from 85.0857 to 85.0759 while the independent score rose from 85.0516 to 85.0920. Production already had a substantial internal versus independent discrepancy on one fitting image at all three targets. The worst Q85 result was 85.8530 internally and 65.5657 independently. These measurements do not establish the cause.

[All arms](arms.csv) · [Stricter internal comparison](strict.csv) · [Complete sweep with hashes](sweep.csv)

## Measured encoding time on the qualifying requests

Only the 16 cases selected by probe count and output quality were timed. All used small images. The selected starts beat each control in at least three of four paired encodes on **every** case. Eleven won all four against both. The selection relies on knowing the final outcomes. A future selector would have to find the right offset before scoring and pay for its own features. **No whole-panel speedup was measured.**

| Control | Timed subset | Families | Median trial / control | 95% family interval | Pooled p95, control → trial |
| --- | --- | ---: | ---: | ---: | ---: |
| Production | 16 fewer probes | 15 | 0.922 | 0.761–0.958 | 152.7 → 112.4 ms |
| Fixed zero | 16 fewer probes | 15 | 0.927 | 0.756–0.954 | 151.4 → 112.4 ms |
| Production | 9 reaching one probe | 8 | 0.804 | 0.599–0.939 | 153.8 → 100.0 ms |
| Fixed zero | 9 reaching one probe | 8 | 0.801 | 0.607–0.938 | 155.1 → 100.0 ms |

Each case ran in ABCCBA and CBAABC order, with A production, B selected start and C fixed zero. The two comparisons share the four B samples. For each control, take the median of paired time ratios per request, then medians over targets within image, images within family and families. Resample families 10,000 times with seed 42. Intervals quantify variability within these small, selected groups. Peak measured RSS across the samples was 65,460 KiB for each arm.

[Repeated decodes and scores](repeat.csv) · [Timing blocks](timings.csv) · [Per-request wins](time_deltas.csv) · [Family summaries](time_summary.csv)

## What to test next

Measure how often starting directly at the eventual verified fixed-cover quantizer reproduces the chosen stream in one probe on the fitting split. This would distinguish missing the right starting value from needing additional verification even at that value. For a finer spacing experiment, the 13 observed tradeoffs give a narrow diagnostic set. Even winning all 13 would leave 43 more hits needed under the optimistic full-panel bound. Keep the screen and holdout sealed while establishing that headroom.

## Protocol

The fitting split supplied 63 Balanced families at Q75, Q85 and Q90. The 56 small families have fewer than 512² pixels. The other seven supply 21 requests. No routed requests, development screen families or holdout cases entered the experiment. The saved trace pinned the case, predicted rung and production stream. Every score used for comparison came from this run.

For each request, run the production binary separately. In a disposable pilot, capture the production first plan's transform cover and chroma-from-luma (CfL) values. Keep that plan for the zero offset. For each alternative, discard the unscored plan and replan from the same cover and CfL. Allow only one structure build, including during final pricing. The usual verification and further quantizer search still run. The zero offset controls for the effect of suppressing a later structure search.

- `prev` and `next` move one literal ladder index. Values ±1, ±2 and ±4 multiply the effective scale by 2^(offset/16), rounded to a representable value. Positive means finer.
- In traced runs, check the first rendered rung and fingerprint every plan's group positions, ordered block origins, transform choices and CfL values. Check the shared CfL allocation on reuse. Quantizer-dependent multipliers may change.
- Decode each distinct stream within a request with JPXL and with djxl. Score the djxl output against the source with the pinned independent rust-av SSIMULACRA 2 tool. Reuse these results only for identical codestream hashes in that request.
- A qualifying start must reduce the full-resolution probe count against **each** control, meet the internal target, use no more bytes than either control and score at least the target and both controls independently. Compare raw reported values without tolerance. A separate sensitivity check also requires no decrease in the internal score.
- Before timing, select the qualifying offset with the fewest probes, then smallest stream, highest independent score and finally the fixed offset order. Repeat the selected offset and both controls with tracing and independent scoring. Time fresh untraced encodes, including anchor planning, replanning and final pricing. No selector, decoder or external scorer runs inside the timing interval.

The single high-memory CPU Colab runtime reported 54,750,392,320 bytes of RAM and an AMD EPYC 7B12. Four threads ran on separate physical cores pinned to logical CPUs 0–3. Source hashes, tool hashes, host identity, topology and memory checks guard the run. The production and pilot builds used locked dependencies, Rust 1.97.1 and the release profile. [Replay and binary pins](../../../tools/p2/neighbors/README.md)

## Verification

All 189 production codestreams matched the pinned reference. The first rung and initial score matched fixed zero on each. The nine fixed rungs were distinct per request. All 5,395 traced pilot plans matched their corresponding cover and CfL fingerprint. There were 1,702 distinct request and stream combinations. All 48 traced repeats and 192 untraced timing encodes reproduced their expected streams. Repeated decoded hashes and independent scores matched.

The clean workspace passed formatting, build, Clippy with warnings denied and release tests (1,823 passed, 12 ignored). The disposable policy pilot passed its release tests (191 passed, two ignored). The final verification checked the run logs, complete matrix, repeated score records and timing pairs. No production code was changed by this experiment.

| Executable | SHA-256 |
| --- | --- |
| Production encoder | `7d05fd479af0c9d2f9dba7334e34e569a9cd49c131c297497fab4bb49badecdf` |
| Fixed-cover pilot | `7402e62d4e36c9ae1648cc1f2f67f68e0ca97b881a1baac030262132f53d26b1` |
| JPXL decoder | `b4e9b5a40d5c716c6c43662f291255800d349d6b8b40c6bab3ac737fa57538ee` |
| djxl | `fb071a5262348c47f40da2996d7a786eef606dcdb4bfed05d587813fba4de470` |
| Independent scorer | `9c2034a8b6af22bd8eece60f467df37185f50328bf2c3b0ba889a35b7c01a1e8` |
