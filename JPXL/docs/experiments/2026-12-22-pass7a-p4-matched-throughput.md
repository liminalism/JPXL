# Pass 7A — VarDCT / Perceptual / Routed Throughput & Matched-Score P4 Evaluation

**Date:** 2026-12-22  
**Hardware:** Colab High-RAM VM (`AMD EPYC 7B12`, 4 physical cores pinned via `taskset -c 0,1,2,3`, 4 threads, 50 GiB RAM, `rustc 1.97.1`, `cjxl`/`djxl v0.13.0`)  
**Corpus:** 32 canonical P0 images (`/content/bench/corpus/canonical/`)  
**Raw artifacts (gitignored scratch):** `.agent/scratch/pass7/{p7a4_matched.json,p7a4_ssim2_audit.json,p7_final_b12.json,p7_frontier_and_identity.json,matched_anchors.json}`

## 1. Summary of Changes

1. **Perceptual pyramid & streamed Scale-0 fusion (`jpxl-perceptual` — 100% bit-identical to Pass 6):**
   - `reference.rs`: Added `SCALE1_MOMENTS_PIXEL_CAP = 8_000_000` and `ReferenceScale::effective_retention()`. Precomputes `mu`/`s11` moments on Scales `1..5` up to 8 MP (keeping 15.5 MP `nat_arbeiterstadt` at bounded RSS), cutting Scales `1..5` blur passes from 5 maps/channel to 3 maps/channel. Unrolled 4-pixel branchless LUT lookup in `CompactScale0::Srgb8::fill_positive_xyb_subslice` and added parallel `downscale_mapped_srgb8_to_scale1`.
   - `streamed.rs`: Pipeline-fused `Prep(b)` into `run_fused_step(s = b - 1)` with `RING_SLOTS = 5`, cutting Scale-0 thread-pool barriers nearly in half with zero arithmetic reordering.
   - `evaluator.rs` & `jpxl-plan-render/src/lib.rs`: Replaced serial thread-0 deinterleave in `score_srgb8_candidate` with parallel `score_streamed_srgb8_scale0`, added zero-alloc `score_mapped_srgb8_surrogate`, and gated streamed render fallback strictly on Annex K extensions (`upsampling > 1 || !patches.is_empty() || !splines.is_empty() || noise.is_some()`), enabling rolling-strip streaming for grayscale and RGBA frames.
2. **Palette & routed UI/text elimination of serial allocations (`jpxl-encode-policy`, `jpxl`, `jpxl-encode` — 100% bit-identical):**
   - `colour_reduce.rs`: Added parallel `ColourHistogram::build_with` caching perceptual XYB coordinates once per histogram; split `reduce_with_histogram` into `build_palette_mapping` + parallel `materialize_reduced_rgb_with`.
   - `jpxl/src/lib.rs`: Wired parallel histogram, zero-alloc Scale-1 surrogate search, and single winner materialization in `text_candidate_competition` and `rate_text_precheck_srgb8`.
   - `jpxl-encode/src/modular/palette.rs`: Replaced per-pixel heap-allocated `HashMap<Vec<i32>, u32>` in `try_exact_palette_up_to` and `try_delta_palette` with stack-keyed open-addressed `FastTupleMap` (`[i32; 4]`), cutting 1080p UI/diagram `b-fast-1.0` wall times by 29%–34%.
3. **Rate forward cache & Q85 Navigator upper-band tuning (`jpxl-encode-policy`):**
   - `lib.rs`, `rate.rs`: Added `CandidateForwardCache::with_pixel_cap(6_000_000)` for rate search (`b-*`, which has >40% RSS headroom) while keeping quality search (`q-*`) at `2_000_000`.
   - `quality.rs`: Set `Balanced.reserve = 0.105`, high-Q (`threshold >= 80.0`) `one_shot_band` to `4.5` (Fast) / `4.0` (Balanced), and `CORRECTED_STOP_MOVE_GATE = 1.1`.

## 2. Matched-Score P0 Benchmark Results (5-Pair ABBA, 4t vs `cjxl v0.13.0 -e 7`)

Timing anchors match each RGB8 image's external `rust-av` SSIMULACRA 2 score within `<= 0.5` pts (`p7a4_matched.json`, verified `9/9 EXCT` bit-identical to final `jpxl-7b7`):

| Mode | OK | Median Speedup [95% CI] | Geomean Speedup | Median Peak RSS (`p95` / `max`) | Geomean Byte Ratio |
|---|---:|---:|---:|---:|---:|
| `b-fast-1.0` | 31/32 | **`1.226×`** `[1.032, 1.342]` | `1.141×` | **`0.882×`** (`1.044×` / `1.052×`) | `0.991×` |
| `b-balanced-1.0` | 31/32 | **`1.051×`** `[0.854, 1.285]` | `1.013×` | **`0.842×`** (`1.041×` / `1.299×`) | `0.995×` |
| `q-fast-85` | 32/32 | `0.774×` `[0.670, 0.865]` | `0.729×` | **`1.185×`** (`1.435×` / `1.478×`) | `0.754×` |
| `q-balanced-85` | 32/32 | `0.664×` `[0.615, 0.779]` | `0.651×` | **`1.196×`** (`1.697×` / `1.731×`) | `0.717×` |

### Continuity 12-Pair ABBA Fixed `-d 1.0` Replay (`p7_final_b12.json`, final `jpxl-7b7`)

| Mode | OK | Median Speedup [95% CI] | Geomean Speedup | Median Peak RSS (`p95` / `max`) | Geomean Byte Ratio |
|---|---:|---:|---:|---:|---:|
| `b-fast-1.0` | 31/32 | **`1.142×`** `[1.008, 1.508]` | `1.204×` | **`0.734×`** (`1.02×` / `1.05×`) | `0.911×` |
| `b-balanced-1.0` | 31/32 | **`1.074×`** `[0.842, 1.284]` | `1.096×` | **`0.748×`** (`1.02×` / `1.03×`) | `0.912×` |

### Small / Medium / Large Peak RSS Anchors (`p7a4_matched.json`, MiB & MiB/MP)

| Mode | `diff_noise` (`0.30 MP`) | `nat_cafe` (`2.05 MP`) | `nat_arbeiterstadt` (`15.46 MP`) |
|---|---|---|---|
| `b-fast-1.0` | `30.8 MiB` (`101.6 MiB/MP`, `cjxl 34.6`) | `133.8 MiB` (`65.3 MiB/MP`, `cjxl 169.7`) | `436.5 MiB` (`28.2 MiB/MP`, `cjxl 422.1`) |
| `b-balanced-1.0` | `31.7 MiB` (`104.6 MiB/MP`, `cjxl 34.5`) | `133.4 MiB` (`65.2 MiB/MP`, `cjxl 169.6`) | `435.9 MiB` (`28.2 MiB/MP`, `cjxl 422.3`) |
| `q-fast-85` | `47.8 MiB` (`157.8 MiB/MP`, `cjxl 34.2`) | `146.4 MiB` (`71.5 MiB/MP`, `cjxl 143.6`) | `603.5 MiB` (`39.0 MiB/MP`, `cjxl 425.4`) |
| `q-balanced-85` | `48.2 MiB` (`159.0 MiB/MP`, `cjxl 27.8`) | `148.1 MiB` (`72.3 MiB/MP`, `cjxl 143.4`) | `606.1 MiB` (`39.2 MiB/MP`, `cjxl 425.4`) |

## 3. Quality Floor & Determinism Verification

- **External `rust-av` SSIMULACRA 2 Q85 floor audit (24 RGB8 P0 images, `p7a4_ssim2_audit.json`):**
  - `q-fast-85`: `min_ext = 84.913`, **1/24 misses** (`edge_bike_1024 = 84.913`, zero regression vs Pass 6).
  - `q-balanced-85`: `min_ext = 84.987`, **1/24 misses** (`nat_arbeiterstadt = 84.987`, improved from Pass 6's 2/24).
- **Thread & dispatch bit-identity (`p7_frontier_and_identity.json`):**
  - **`36/36 EXCT`** across `1t / 4t / 8t / 16t` and `JPXL_DISABLE_AVX2=1` covering `nat_cafe` (`b-fast`, `b-balanced`, `q-fast`, `q-balanced`), `ui_code_dark` (`b-fast`, `q-fast`, `q-balanced`), `gray_university` (`b-fast`), and `rgba8_premult` (`q-fast`).
  - **`9/9 EXCT`** parity between `jpxl-7a4` and final `jpxl-7b7` (confirming Pass 7B Modular changes altered zero lossy stream hashes).

## 4. P4 Gate Standing (`jpegxl-rs.milestone.enc-p4-throughput/1`)

- **`#identity`:** **PASS** (`36/36 EXCT` across `1/4/8/16t` and scalar vs AVX2).
- **`#memory`:** **PASS** (median paired peak RSS `0.842×–1.196× <= 1.25×` across all four presets and modes).
- **`#speed`:** **OPEN** — `b-fast-1.0` (`1.226× [1.032, 1.342]`) is 1.9% below `1.25×` on Colab EPYC, `b-balanced-1.0` (`1.051× [0.854, 1.285]`) has lower CI `< 1.0`, and `q-fast-85` (`0.774×`) / `q-balanced-85` (`0.664×`) remain below `1.25×` / `1.00×`.
