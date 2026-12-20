# Pass 4 (P3 Compression) and Pass 5 (Large-Image Exact Speedups)

- **Date:** 2026-12-20
- **Host:** Google Colab CPU High-RAM (`AMD EPYC 7B12`, 4 physical cores CPUs 0–3, 51 GiB RAM, Rust 1.97.1)
- **Holdout discipline:** Strictly excluded (`split != "holdout"`, 0 holdout families read or evaluated). All dev-split results are over the 97 non-holdout lossy images (96 families) in `p0.json`.
- **Binaries (stripped `--release --locked`):**
  - `base` (Pass 3c): `519ac3ac2bdfea34`
  - `p4` (Pass 4 — cover fix + `rate.rs` fixes + effort-2 Bitrate text/UI routing): `f574153bd2d30cd2`
  - `p5` (Pass 4b effort-5 text/UI routing + Pass 5 exact large-image speedups): `cf94384bfc84d642`

## 1. Pass 4 Root Causes & Code Changes

1. **Intra-8×8 Parseval scaling bug & rectangular cover regression (`JPXL/crates/jpxl-encode-policy/src/lib.rs`):**
   - `tile_cfl_region_8x8` passed intra-8×8 winners (`Dct4x4`, `Dct2x2`, `Afv0..3`, `Hornuss`) back into `block_cost_bounded_ex`, which scaled coefficient SSE by `cells = 64` (4×–64× too large for non-`Dct8x8` bases), inflating `cell_1x1` costs and forcing bogus rectangular/large merges across textured photos, paintings, and botanicals (`nat_crowns` Q85: +74.5 KB AC bloat; `art_04` Q85: +19.7%; `dandelion_00` Q85: +17.5%).
   - Rectangular transforms (`8x16`, `16x8`, `8x32`, `32x8`, `16x32`, `32x16`, `64x32`, `32x64`) and `Dct4x4` degraded AC + histogram cost across every tested image class including synthetic sharp edges (`discs` Q85 improved from `4,234 B @ 85.18` to `3,905 B @ 85.68` without them).
   - **Fix:** Restricted extended cover to the square hierarchy (`8x8`, `16x16`, `32x32`, `64x64`) plus flat-bordered intra-8×8 edge specials (`Dct2x2`, `Dct8x4`, `Dct4x8`, `Afv0..3`, `Hornuss`), always evaluating `Dct8x8` in `block_cost_bounded_ex` and scaling by `score_intra8x8_edge_atom`'s dimensionless pixel-domain ratio; gated intra-8×8 edge scoring on a genuinely flat 4×4 quadrant (`min_quad_var * 255^2 <= 0.5`, `dynamic_range_y * 255 >= 24.0`, 15% R-D margin) with a per-LF-group minimum-count guard (`>= 8` blocks); removed unused rectangular pre-allocation from `PREALLOC_EXTENDED_FAMILIES` and `populate_cover_cache` (~40% less forward-bank RAM and forward DCT work).
2. **Target-rate controller bugs (`JPXL/crates/jpxl-encode-policy/src/rate.rs`):**
   - Removed the `< 4 KiB` (`MIN_BOUNDED_ENTROPY_TARGET_BYTES`) skip that caused Balanced to reuse stale anchor-1 entropy histograms at low bitrates (`art_04 @ 0.5 bpp`: `12.19 → 48.00` SSIMULACRA2; `dandelion_00 @ 0.5 bpp`: `29.66 → 60.03`).
   - Retained the closest feasible finalist across correction attempts and passed it into `search_frame_fresh_rescue` so an over-target rescue can never discard a legal stream and collapse to `Rung::FLOOR`.
   - Allowed the bounded rescue correction step when `selected.is_none()` while respecting `max_prices`, and used `EntropySearch::BoundedFinal` inside Balanced rescue instead of `EntropySearch::Full`.
3. **Bitrate-mode Text/UI Modular/Palette routing & CLI fixes (`JPXL/crates/jpxl/src/lib.rs`, `JPXL/crates/jpxl-cli/src/main.rs`):**
   - Wired `classify_srgb8` + lossless Modular / descending palette ladder (`[256, 64, 32, 16, 8]` at effort 5) + `PlanRenderEvaluator` canonical SSIMULACRA2 arbitration into both `jpxl::Encoder` (`Target::Rate`) and `jpxl-cli` (`--bpp` / `--bytes`, honoring `--no-text-routing` and strict hard byte cap `<= target_bytes`).
   - Fixed `jpxl-cli::encode_lossy_to_target` to forward `options.resources` (`--threads`) and use 8-bit direct input (`image_to_interleaved8`).

## 2. Full Dev-Split P3 Bitrate Results (`97` images, `0` failures, `0` overshoots)

Independent SSIMULACRA2 PCHIP Hermite BD-rate vs. P0 `cjxl e7` (`lossy.jsonl`, family medians, negative = smaller than `cjxl e7`):

| Preset | P0 Median BD-rate | Pass 4 (`p4`) Median BD-rate | Wins vs. `cjxl e7` | Median Wall vs. P0 |
|---|---:|---:|---:|---:|
| **Fast** | `−4.82%` (67/94) | **`−5.31%`** | 66 / 86 | **`0.566×`** |
| **Balanced** | `+5.75%` (31/91) | **`−8.69%`** | **77 / 84** | **`0.303×`** |

### Balanced Class Breakdown (Dev Split vs. `cjxl e7`)

| Class | Families | P0 Median | Pass 4 (`p4`) Median | Pass 4 Wins |
|---|---:|---:|---:|---:|
| `botanical` | 35 | `+1.21%` | **`−9.94%`** | **35 / 35** |
| `painting` | 32 | `+8.34%` | **`−9.89%`** | **32 / 32** |
| `natural_photo` | 5 | `−0.16%` | **`−4.61%`** | **5 / 5** |
| `difficult_photo` | 4 | `+5.01%` | **`−5.43%`** | 3 / 4 |
| `edge_flat` | 2 | `−5.25%` | **`−2.32%`** | **2 / 2** |
| `diagram` | 1 | `−8.03%` | **`−5.53%`** | **1 / 1** |
| `ui_text` | 2 | `+106.75%` | **`+12.94%`** | 0 / 2 |
| `text` | 3 | `+214.07%` | **`+192.43%`** | 0 / 3 |

### Text/UI Outlier Progression (Effort-5 + `k=8` Routing in `p5`)

| Image | Fast P0 → `p5` | Balanced P0 → `p5` | Notes |
|---|---:|---:|---|
| `ui_patches` | `+42.26% → +0.78%` (**−98%**) | `+14.61% → −0.06%` (**beats `cjxl e7`**) | Clears P3 `>= 75%` target |
| `edge_text_on_flat_1024` | `+96.98% → +46.28%` (−52%) | `+51.22% → +40.36%` (−21%) | `0.75–1.5 bpp` beats `cjxl e7`; `0.25–0.5 bpp` gap is `colour_reduce` quantization vs. median-cut |
| `console` | `+518.86% → +14.26%` | `+198.90% → +11.43%` | Lossless `100.0` at `>= 1.0 bpp` |
| `ui_terminal_docs` | `+871.33% → +140.44%` | `+605.93% → +140.26%` | `124 KB @ 90.7` at `0.5 bpp`, lossless `100.0` at `>= 1.0 bpp` |
| `ui_code_dark` | `+452.51% → N/A (lossless ≥0.75 bpp)` | `+340.35% → N/A (lossless ≥0.75 bpp)` | `120 KB @ 88.3` at `0.5 bpp`, lossless `100.0` at `>= 0.75 bpp` |

## 3. Pass 5 Exact Large-Image Speedups

1. **In-register AVX2 forward DCT (`JPXL/crates/jpxl-core/src/dct.rs`, `forward.rs`):** Added `avx2::dct_8x8_into`, `column_dct_transpose_into`, `column_dct_into`, and `dct_2d_small_into` (exact IEEE-754 mirror of `idct_2d_into`, pinned by `dct_2d_into_matches_dct_2d_in_place_bit_for_bit`), plus zero-copy contiguous `forward_dct_rc`.
2. **Parallel request-masked `AnalysisAtlas` (`JPXL/crates/jpxl-encode-policy/src/analysis.rs`, `jpxl/src/lib.rs`, `jpxl-encode-policy/src/lib.rs`):** Added `AnalysisMask::for_request` skipping unused `noise_mad_y` (36-element median sort), `orientation_coherence_y`, and low-contrast `flat_side_asymmetry_y`, and fixed single-threaded `AnalysisAtlas::analyze` on the Quality path (`jpxl/src/lib.rs`) to run in parallel.
3. **`vb_comp` dequantization & DC-only fast path (`JPXL/crates/jpxl-plan-render/src/lib.rs`):** Skipped `q == 0` cells in dequantization, skipped `apply_hf_cfl` when Y has no non-zero AC or `k_x == 0.0`, and used `idct_8x8_dc_only_sample` for DC-only `Dct8x8` blocks.
4. **Quantize & lane-scoring micro-cleanups (`JPXL/crates/jpxl-encode-policy/src/lib.rs`):** Direct DC read for `1×1` blocks and zero-`k_hf` bypass in `quantize_varblock`; hoisted `lambda * to_sample_domain` and row `freq` slice in `score_channel_lanes`.

### Bit-Identity Verification

- **13 / 13** VarDCT cases (`art_04`, `dandelion_00`, `discs`, `nat_crowns`, `nat_cafe`, `nat_arbeiterstadt` × Fast/Balanced × Bitrate/Quality) matched `p4` bit-for-bit (SHA-256) and matched `JPXL_DISABLE_AVX2=1` scalar bit-for-bit.

### Mirrored ABBA Large-Image Wall Timing (4 physical cores, ms)

| Image | Mode | `base` (P3c) | `p4` | **`p5`** | `p5 / p4` | `p5 / base` | `cjxl e7` | **`p5 / cjxl`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nat_arbeiterstadt` (15.5 MP) | `fast 1.0 bpp` | `1,405.6` | `1,411.1` | **`1,350.7`** | `0.957×` | `0.961×` | `2,198.7` | **`0.614×`** |
| `nat_arbeiterstadt` (15.5 MP) | `balanced 1.0 bpp` | `3,871.7` | `1,978.8` | **`1,894.6`** | `0.957×` | **`0.489×`** | `2,277.2` | **`0.832×`** |
| `nat_arbeiterstadt` (15.5 MP) | `fast Q85` | `4,472.7` | `4,554.8` | **`4,309.2`** | `0.946×` | `0.963×` | `2,191.1` | `1.967×` |
| `nat_arbeiterstadt` (15.5 MP) | `balanced Q85` | `5,901.1` | `4,088.4` | **`3,854.0`** | `0.943×` | **`0.653×`** | `2,192.8` | `1.758×` |
| `nat_crowns` (4.3 MP) | `fast Q85` | `796.9` | `794.3` | **`721.4`** | `0.908×` | `0.905×` | `718.7` | **`1.004×`** |
| `nat_crowns` (4.3 MP) | `balanced Q85` | `1,540.7` | `1,090.4` | **`983.7`** | `0.902×` | **`0.638×`** | `710.8` | `1.384×` |
| `nat_crowns` (4.3 MP) | `balanced 1.0 bpp` | `1,361.9` | `1,136.7` | **`1,150.4`** | `1.012×` | `0.845×` | `695.4` | `1.654×` |
| `nat_cafe` (2.1 MP) | `fast Q85` | `583.4` | `585.0` | **`548.1`** | `0.937×` | `0.940×` | `346.8` | `1.581×` |
| `nat_cafe` (2.1 MP) | `balanced Q85` | `1,205.0` | `863.7` | **`812.4`** | `0.941×` | **`0.674×`** | `350.0` | `2.321×` |
| `nat_bike` (4.4 MP) | `fast Q85` | `1,208.3` | `1,200.6` | **`1,122.8`** | `0.935×` | `0.929×` | `851.2` | `1.319×` |
| `nat_bike` (4.4 MP) | `balanced Q85` | `1,975.0` | `1,584.2` | **`1,509.2`** | `0.953×` | **`0.764×`** | `792.4` | `1.905×` |

## 4. Remaining Work Before P3 Holdout Promotion

1. Upgrade `jpxl-encode-policy/src/colour_reduce.rs` quantization (e.g., variance-weighted median-cut / k-means refinement) so `edge_text_on_flat_1024` `k=256` fits `0.5 bpp` (`65.5 KB @ 86.3` vs. current `75.5 KB @ 83.1`) and `k=8` fits `0.25 bpp` (`31.7 KB @ 56.3`), cutting its BD-rate deficit from `+40%` below `+12%` (`>= 75%` reduction).
2. Run Quality-mode (`Q50–Q95`) dev-split verification for `p5` and then open the sealed 20-family holdout for a single predeclared P3 promotion check.
