# P1 Balanced bitrate results

The optimized build preserved every measured codestream. On the five slow cases, time fell 81.87% with a paired 95% interval of 81.76–82.03%. The 63-cell p95 fell 69.19% with an interval of 68.01–70.25%. Both clear the predeclared gates of 50% and 30%. Retain the exact pricing changes. The controller still rebuilds when it misses the band.

## Paired results

| Image | bpp | 0.4 median, s | P1 median, s |
| --- | ---: | ---: | ---: |
| High contrast 1024 | 1.5 | 10.136 | 3.083 |
| High contrast 1024 | 2 | 18.223 | 4.217 |
| High contrast 1024 | 3 | 50.477 | 4.909 |
| UI patches | 2 | 13.731 | 4.391 |
| UI patches | 3 | 34.123 | 6.372 |
| **Sum of five** | | **126.690** | **22.972** |
| **p95 over all 63 cells** | | **13.372** | **4.120** |

The sum of per-cell medians dropped from 168.61 to 49.18 seconds on the 22 rescues and from 210.79 to 81.20 seconds across all 63 cells. The median paired wall ratio on the 41 in-band controls was 0.797. All 804 pairs met the P0 stream-identity requirement and all 63 estimates met the relative precision rule. The highest sampled process RSS rose from 778,320 to 783,316 KiB. The median of cell peaks went from 248,732 to 248,120 KiB. These are wait4 readings with the launch floor described in P0.

The [paired table](timing.csv) uses jp for the released 0.4 binary and memo for P1. Its per-cell ratios are medians of paired ratios. Panel totals use medians of wall times. Each comparison stayed on one of two high-memory Colab CPU hosts with 50 GiB RAM and AMD EPYC 7B12 processors. The two runs used CPU IDs 0–3 and fresh CLI processes. No swap was observed. The confidence intervals resample whole order-balanced blocks within each cell. They describe this fixed panel. [Protocol and commands](../../../tools/p1/REPLAY.md) include the host assignments, precision rule and bootstrap.

## Where the time went

The stock [diagnostics](profile.csv) put 91.5–98.2% of each slow call inside full-phase entropy work. On high-contrast 3 bpp the full-phase cover took 85 ms and entropy took 49,723 ms. Four full prices involved nine training passes. Internal byte counts belong to the entropy measurement and must not be added again. Across all eight profiles the unassigned time was under 4% of wall.

After the profitable histogram merges, a frame can still exceed the distribution limit. The trainer then scans adjacent clusters in fingerprint order for the least costly fold. Each fold used to reprice every adjacent pair, even when neither distribution changed. The first fix remembers one loss per left cluster and checks both generations and the right cluster's identity. Reinsertion can change the neighbour. A surviving cluster can also change in place. The scan still uses the original strict comparison for ties.

The second fix reuses the tokenizer's exact token and raw-bit count for common values. Larger values use direct tokenization. The current candidate set fits a 256-entry stack histogram. Counts still feed Shannon costs in ascending token order. The regression tests pin all 45 forced folds of a synthetic 300-context case against the uncached implementation and check direct versus cached costs, including large values.

## Candidate selection

All selection used the 22 development rescues. The [diagnostic trials](ablation.csv) list individual sizes, fill, RSS, scores, rungs and price counts. Their single runs are screening measurements. Only the paired table supports promotion. The Fast-only alternative ran on host B, so its absolute times are descriptive.

| Variant | All 22, s | Slow five, s | Outside band | Changed outputs | Mean independent score change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen 0.4 replay | 168.60 | 126.71 | 15 | 0 | 0 |
| FinalFast rescue only | 27.99 | 10.96 | 13 | 22 | −0.0772 |
| Reuse unchanged fold losses only | 108.08 | 65.84 | 15 | 0 | 0 |
| Reuse losses and exact token costs | 48.48 | 22.57 | 15 | 0 | 0 |

FinalFast lost as much as 0.4964 independent points on one case. The first exact variant fell short of the speed target. The combined version preserved every measured decision. A [separate probe](rescue.csv) timed the rescue body directly on one host. Its five-case total fell from 122.306 to 19.456 seconds, down 84.1%. The call count stayed at 22 of 63. The controller never invokes a perceptual scorer in this mode, so pyramid reuse, surrogate mismatch and metric gating are inapplicable.

## Rate and quality

All [819 Balanced bitrate cells](grid.csv) matched the corresponding 0.4 bytes, JPXL and djxl pixel hashes and scores. jxl-oxide 0.12.6 also decoded each stream to NPY. The independent score came from rust-av SSIMULACRA 2 on the djxl reconstruction. Neither Butteraugli maximum nor p3 changed. All 114 integrable family curves had exactly zero BD-rate change, including every represented class. The [per-image curves](bd.csv) include the exclusions and the same cjxl e7 comparison as P0. At equal score the existing Balanced bitrate gap to cjxl remains +5.50% across 111 of 116 families.

| Split | Cases | Hard cap failures | Outside band | p95 underfill | Integrable families vs 0.4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 679 | 0 | 193 | 79.86% | 94 |
| Sealed botanical | 140 | 0 | 35 | 85.42% | 20 |

The band allows max(8 bytes, floor(0.02 × cap)) of undershoot. All counts and percentiles equal the baseline. The botanical holdout only tests that population. The large underfill tail remains an open rate-control problem.

The [63 traces](trace.csv) include each probe as phase, rung, scale, HF multiplier and emitted bytes, in that order. Ten traces contained a larger feasible price than the selected stream. For UI patches at 3 bpp a 638,963-byte correction fell short of the 644,448-byte band edge. The controller discarded it and compared only the fresh pair. Of 613,301 and 663,754 bytes, only the former fit 657,600. On café at 1 bpp the correction overshot the 256,000 cap and rescue delivered 249,621 bytes. The [CLI boundaries](edges.csv) also expose a legacy discontinuity. The 64×64 case emits 841 bytes at a 2,048-byte cap but only 69 bytes at an 841-byte cap. Keeping the largest feasible price across models would change the quality tradeoff and was left out of this exact optimization.

## Verification and rollback

Each paired cell verified the P1 stream at one and four threads with both normal AVX2 dispatch and JPXL_DISABLE_AVX2 set. Each also checked the equivalent integer byte cap. Both CLI boundary panels agreed with frozen 0.4 on every success and impossible request. The library tests cover spikes, non-monotone prices, floor, saturation, target spellings, decoder agreement and deterministic reduction.

The [extended controls](control-grid.csv) cover 819 Fast bitrate, 702 Balanced quality, 702 Fast quality and 1,125 Modular lossless outputs. All matched their decoded P0 hashes. No quality or lossless timing claim is implied. Workspace formatting, build and Clippy with warnings denied passed. Release testing reported 1,820 passes, 12 ignored and no failures.

To roll back the performance change, restore the 0.4 implementation of entropy.rs. No public API, preset, bitstream syntax or metric changed. For future changes to candidate configurations, check the alphabet bound and rerun the forced-fold and price-equivalence tests.

## Release pins

Rust 1.97.1, locked GNU Linux release, debug sections stripped. The [P0 pins](../2026-12-19-encoder-p0/hashes.txt) also apply to the scorer, reference tools and corpus.

| Executable | SHA-256 |
| --- | --- |
| JPXL 0.4 | `b4e9b5a40d5c716c6c43662f291255800d349d6b8b40c6bab3ac737fa57538ee` |
| FinalFast rescue experiment | `fdabbd3848b99d214df00916e77ffa3afa87b448cfa076e993ec46fea28c3d6f` |
| Fold cache experiment | `e1348bee21ad074ca364ddb1791abcf4a6f50fc0f35ea6ccb3abc97ca626a3a9` |
| P1 frozen | `812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af` |
| jxl-oxide | `e21aca70554ea9b39381fdf0f881ea8dbdc35cc67a970f901dd30216bd5b2d9c` |
