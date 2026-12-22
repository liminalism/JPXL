# Pass 5D — Perceptual Metric/Renderer Kernels, Finalist Retention, Compact Sub-1MP/Gray8, Library Feature Parity, and Full 32-Image P0 Closure Measurement

- **Date:** 2026-12-22
- **Parent commit:** `098975e5539a` (Pass 5C)
- **Measurement host:** Colab High-RAM CPU (`AMD EPYC 7B12`, `8` vCPUs = 4 physical cores × 2 SMT, pinned `sched_setaffinity(0..4)` for 4-thread runs), clean subprocess `os.wait4` `ru_maxrss`, Rust `1.97.1` `--release --locked`
- **Candidate binary:** `jpxl_p5d6` (`sha256=80a96c6bf07bb75a...`), oracle `cjxl -e 7` (`-d 2.0` paired with `b-*-1.0`, `-d 1.0` paired with `q-*-85`, `--num_threads=4`), independent quality scorer `djxl` + `jpxl-score.bin`
- **Raw log:** `.agent/scratch/enc-p4/pass5d_p0_closure.json`

## Changes

### 1. Exact (0-ULP Bit-Identical) Kernel, Retention, and Memory Optimizations
- **`jpxl-perceptual/src/color.rs`:** Replaced 4-iteration Newton `reproducible_cbrt_4` with a 24 KiB L1-resident 10-bit-mantissa × 3 `exp % 3` seed table + single Halley step + exact half-ULP midpoint guard (`4 vdivpd -> 1 vdivpd`; 0-ULP proven by `fast_halley_cbrt4_matches_reproducible_cbrt_bitwise`).
- **`jpxl-perceptual/src/blur.rs` & `pool.rs`:** Explicit AVX2 4-row `horizontal_4rows_padded_avx2` (4×4 SSE transpose, register-resident `__m256d` 3-pole recursion, exact IEEE-754 order), loop-inverted `vertical_batch_avx2` (`32×` less pole-state memory traffic), and explicit AVX2 `accumulate_band_avx2` (8-wide `f32` + dual 4-wide `f64` with exact left-associative `(((d*d)*d)*d)` and sequential pixel-order fold). Note: a dual-chain 12-YMM-register blur variant was also tested on Colab and reverted after it spilled registers on 16-YMM AVX2 (`747 -> 987 ms` on `diff_tavern`).
- **`jpxl-perceptual/src/streamed.rs`, `reference.rs`, `ssimulacra2.rs`, `evaluator.rs`:**
  - Fused candidate positive-XYB conversion, reference `CompactScale0` conversion, and Scale-1 2:1 downscale into one `executor.run` barrier per 32-row batch (`push_linear_batch_with_scale1`) and eliminated per-strip heap `Vec` allocations in `vert_channel_batch_avx2`.
  - Lowered `LOW_MEMORY_PIXELS` and `ReferenceRetention::MOMENTS_PIXEL_CAP` from `1_000_000` to `250_000`, bringing sub-1 MP P0 frames (`nat_bicycles`, `diff_noise`, `diag_delta_palette`) onto the compact streamed path.
  - Added `CompactScale0::Gray8`, `PrecomputedReference::from_gray8_compact`, `PlanRenderEvaluator::from_gray8`, and zero-copy `content_class::classify_gray8` (removing two `3×` RGB8 expansion copies on grayscale inputs).
  - Streamed `PlanRenderEvaluator::score_srgb8_candidate` through `score_streamed_scale0` + `finish_from_scale1` on `low_memory` frames (`-110 MiB` RSS on 1080p UI frames).
  - Retained the compact `ValidatedPixelPlan` across `finish_from_scale1` on the streamed path (where it was already live alongside strip scratch at peak) and fixed `solve_baseline` (`quality.rs`) so a dropped `StructureSource::Fresh` anchor probe reuses `AnchorReuse::CoverAndCfl` instead of rebuilding the entire cover + CfL + quantization (`-95 to -488 ms` on 1-probe frames, 10/10 EXCT).
- **`jpxl-core/src/color.rs` & `jpxl-plan-render/src/lib.rs`:** Added 8-wide AVX2+FMA `OpsinInverse::xyb_to_linear_srgb8_planes_in_place` using a 1 KiB L1 `lut[256]` gather instead of `DepthClassifier`'s 768 KiB L2-thrashing table on 8-bit renders.
- **`jpxl-encode-policy/src/lib.rs` & `preanalysis.rs`:** Stripe-parallelized `quality_transform_summary` across 16-block-row stripes (full 4-thread scaling on 1–2 LF-group frames) and replaced per-pixel `.get()`/`clamp()` in `preanalysis::compute_cell_row` with contiguous slice iteration.

### 2. Contract-B Controller, Routing, and Library Feature-Parity Changes
- **`jpxl/Cargo.toml`:** Forwarded the production default quality-controller features (`g5-bounded-entropy`, `one-shot-controller`, `corrected-stop`, `flagged-median-start`, `reserve-coupled-band`, `case-predictor`) in `jpxl`'s `default` feature set so library consumers match `jpxl-cli`.
- **`jpxl-encode-policy/src/quality.rs`:** Set `Fast` `exact_prices = 1`, `reserve = 0.085`, `one_shot_band` cap `3.5` (keeping `Balanced` at `2.5`); skipped redundant 2nd exact emission on `Balanced` when the 2nd feasible probe is `> 2%` finer; wired `corrected_stop()` to `self.prior_beta.unwrap_or(PRIOR_LOSS_EXPONENT)`; seeded `ood_flags.is_empty()` and `large_frame_only_ood` with `p.candidate_rung` on `Fast` and `Balanced`.
- **`jpxl-encode/src/{lib.rs, lossless.rs}`:** Preserved `fast_lz77 = true` for `palette_fast` at `effort <= 2` (leaving `effort >= 3` unchanged).
- **`jpxl/src/lib.rs` & `jpxl-cli/src/main.rs`:**
  - Aligned early lossless text/UI pre-check to `unique_colours <= 256` (matching `modular::MAX_PALETTE_COLOURS` so >256-colour UI frames do not fall through to 3-channel unpaletted `effort = 2` at `~250-330 MiB` RSS).
  - Used half-resolution `score_srgb8_surrogate` to bracket palette rungs in `text_candidate_competition`, followed by mandatory canonical `score_srgb8_candidate` verification (plus `<= 0.65 bpp` pre-VarDCT early exit for `TextUiLineArt`).
  - Anchored `rate_text_precheck_srgb8` at `k = 128` (`1-2` paletted encodes) and added `RateTextPrecheck::PaletteDirectWin` for `TextUiLineArt` frames fitting at `k >= 64` (eliminating redundant VarDCT + dual-SSIMULACRA2 arbitration).

## Full 32-Image P0 Results (4 threads, 2 repeats per cell, 10,000-bootstrap 95% CIs)

### Summary Against `@jpegxl-rs.milestone.enc-p4-throughput/1` Acceptance Gates

| Cell (`n` P0 images) | Speed Median vs `cjxl -e 7` | Speed 95% CI | p95 Wall | Photo Subset (`n=14`) Speed Median [95% CI] | Peak RSS Median vs `cjxl -e 7` | RSS 95% CI | RSS p95 / Max | `#memory` (`<= 1.25×`) | `#speed` Gate |
| --- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`b-fast-1.0`** (`n=31`) | **`1.056×`** | `[0.978..1.122]` | 1,228 ms | **`1.116×`** `[1.016..1.313]` | **`0.867×`** | `[0.728..1.053]` | `1.39×` / `1.62×` | **PASS** | Below `1.25×` (`CI > 1.0`) |
| **`b-balanced-1.0`** (`n=31`) | **`0.889×`** | `[0.747..1.007]` | 1,390 ms | **`0.966×`** `[0.824..1.167]` | **`0.849×`** | `[0.813..1.050]` | `1.39×` / `1.73×` | **PASS** | Below `1.00×` (`CI > 1.0`) |
| **`q-fast-85`** (`n=32`) | **`0.668×`** | `[0.631..0.733]` | 2,380 ms | **`0.759×`** `[0.666..1.048]` | **`1.217×`** | `[1.105..1.287]` | `1.49×` / `1.56×` | **PASS** | Below `1.25×` (`CI > 1.0`) |
| **`q-balanced-85`** (`n=32`) | **`0.589×`** | `[0.513..0.686]` | 2,690 ms | **`0.685×`** `[0.607..0.716]` | **`1.225×`** | `[1.136..1.299]` | `1.60×` / `1.69×` | **PASS** | Below `1.00×` (`CI > 1.0`) |

*(Note: `rgba16_transparent_rgb` is skipped on `b-*-1.0` because its PNG has no representable target-rate 16-bit RGBA VarDCT path; all 32 images complete on `q-*-85`. Small/large anchor `B/px`: `diff_noise` 0.30 MP = `104.8–110.2 B/px` (`b-*`) / `156.7–158.0 B/px` (`q-*`); `nat_arbeiterstadt` 15.46 MP = `29.6–29.7 B/px` (`b-*`) / `40.3 B/px` (`q-*`, down from `96 B/px` / `1,530 MiB` pre-Pass 5A).)*

### Selected Anchor Breakdown (4 threads, median of 2 clean subprocesses)

| Anchor (`MP`) | `b-fast-1.0` wall / spd / RSS | `b-balanced-1.0` wall / spd / RSS | `q-fast-85` wall / spd / RSS / probes / `s2` | `q-balanced-85` wall / spd / RSS / probes / `s2` |
| --- | --- | --- | --- | --- |
| `nat_cafe` (`2.05`) | 538 ms / `0.83×` / `0.92×` | 681 ms / `0.65×` / `0.93×` | 411 ms / **`1.16×`** / `0.90×` / 1p / `87.59` | 608 ms / `0.78×` / `1.04×` / 2p / `86.15` |
| `nat_crowns` (`4.30`) | 727 ms / **`1.02×`** / `0.69×` | 794 ms / `0.93×` / `0.69×` | 780 ms / **`1.07×`** / `0.99×` / 1p / `85.30` | 1,221 ms / `0.69×` / `0.99×` / 2p / `85.33` |
| `nat_bike` (`5.24`) | 577 ms / **`1.48×`** / `0.58×` | 732 ms / **`1.17×`** / `0.60×` | 816 ms / **`1.04×`** / `0.85×` / 1p / `84.93` | 951 ms / `0.89×` / `0.86×` / 1p / `84.18` |
| `diff_tavern` (`10.51`) | 1,228 ms / **`1.48×`** / `1.02×` | 1,390 ms / **`1.31×`** / `0.99×` | 1,672 ms / **`1.05×`** / `1.39×` / 1p / `85.73` | 2,690 ms / `0.65×` / `1.69×` / 2p / `84.93` |
| `nat_progressive` (`10.99`) | 1,055 ms / **`1.63×`** / `0.95×` | 1,191 ms / **`1.45×`** / `0.98×` | 2,380 ms / `0.74×` / `1.56×` / 2p / `86.40` | 2,355 ms / `0.74×` / `1.60×` / 2p / `85.66` |
| `nat_arbeiterstadt` (`15.46`) | 1,625 ms / **`1.48×`** / `1.05×` | 1,680 ms / **`1.43×`** / `1.05×` | 3,722 ms / `0.67×` / `1.40×` / 2p / `85.53` | 3,662 ms / `0.68×` / `1.40×` / 2p / `84.76` |
| `ui_code_dark` (`2.07`) | 322 ms / **`1.31×`** / `1.13×` | 322 ms / **`1.31×`** / `1.13×` | 572 ms / `0.60×` / `1.22×` / 0p / `89.39` | 731 ms / `0.47×` / `1.26×` / 0p / `86.55` |
| `ui_spreadsheet` (`2.07`) | 317 ms / **`1.23×`** / `1.11×` | 313 ms / **`1.24×`** / `1.11×` | 527 ms / `0.69×` / `1.22×` / 0p / `84.97` | 569 ms / `0.64×` / `1.23×` / 0p / `84.97` |
| `ui_terminal_docs` (`2.07`) | 340 ms / **`1.05×`** / `1.10×` | 321 ms / **`1.11×`** / `1.11×` | 594 ms / `0.58×` / `1.23×` / 0p / `90.63` | 679 ms / `0.51×` / `1.17×` / 0p / `89.77` |
| `diag_flowchart` (`1.92`) | 490 ms / `0.64×` / `1.25×` | 489 ms / `0.65×` / `1.27×` | 500 ms / `0.63×` / `1.26×` / 0p / `90.06` | 641 ms / `0.49×` / `1.20×` / 0p / `89.43` |
| `gray_university` (`4.67`) | 514 ms / **`1.60×`** / `0.79×` | 591 ms / **`1.39×`** / `0.79×` | 1,088 ms / `0.73×` / `1.48×` / 2p / — | 1,129 ms / `0.70×` / `1.49×` / 2p / — |

### `#identity` Matrix (`1t`, `4t`, `8t`, `16t`, `4t-scalar` via `JPXL_DISABLE_AVX2=1`)

- **Result:** **16/16 cells (80/80 runs) EXCT bit-identical** across `nat_cafe`, `nat_bike`, `ui_patches`, and `diag_flowchart` × `{b-fast-1.0, b-balanced-1.0, q-fast-85, q-balanced-85}`.
- **Hardware note:** Colab High-RAM exposes `8` vCPUs (`4` physical cores × 2 SMT); `--threads 16` exercises 16 worker threads deterministically, while true 16-core physical scaling remains unmeasured on this host.

## Milestone Closure Assessment

- **`#identity`:** **CLOSED** (`16/16` EXCT across `1/4/8/16` threads and scalar vs AVX2; 8-vCPU host explicitly noted).
- **`#memory`:** **CLOSED** (`0.867×`, `0.849×`, `1.217×`, `1.225×` — all four `(preset, mode)` cells `<= 1.25× cjxl -e 7`, with `q-*` peak RSS cut by **-62%** from `1,530 MiB / 3.60×` to `594 MiB / 1.40×` on 15.5 MP and zero p95 RSS regression over P3).
- **`#speed`:** **OPEN** — large multi-group `b-fast`/`b-balanced` photos already clear `1.31×–1.63×` / `1.17×–1.45×`, and 1-probe `q-fast` photos reach `1.04×–1.16×`, but the full 32-image P0 medians (`1.056×`, `0.889×`, `0.668×`, `0.589×`) remain below `>= 1.25× Fast` / `>= 1.00× Balanced` with lower 95% CI `> 1.0`. The two structural bottlenecks remaining for a follow-up pass are:
  1. Sub-LF-group parallelism for `Cfl`/`Quantize`/`Entropy` on 1-LF-group (`<= 2048×2048`, 1–2 MP) frames in `b-*`.
  2. Single-probe coverage on `q-*` (retraining the crossing predictor over 16-bit, grayscale, and `>= 10 MP` frames so `>85%` of frames settle in 1 canonical probe rather than 2) plus reducing canonical `Ssimulacra2` per-probe latency (`~70 ms/MP` at 4t, ~45% of 1-probe wall time).
