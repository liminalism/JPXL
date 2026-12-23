# Pre-0.5.0 Full Optimization Pass (Phases 1A, 1B, 2, 3, 4)

- **Date:** 2026-12-23
- **Parent commit:** `5362f1f` (`origin/main`)
- **Host (benchmarks):** Colab High-RAM VM (`v050`, 8 vCPU Xeon AVX-512, 50 GiB RAM, 4 pinned physical cores `taskset -c 0,1,2,3`, 4 threads), terminated cleanly after Phase 4 artifact download.
- **Host (workspace release suite):** Local Windows (`rustc 1.97.1`, edition 2024).
- **Oracles:** `cjxl v0.13.0 -e 7` (4 threads), `djxl v0.13.0`, `jxl-oxide 0.12.6`, `jpxl-score` (external `rust-av` SSIMULACRA2 + Butteraugli 3-norm), `jixel 0.5.17` (black-box binary benchmark only).
- **Raw logs (gitignored):** `.agent/scratch/v050/{p1b_modular_v4.json, p2d_clean.log, p3b2.log, phase4_final.log, final_bbal.log, p4_final_5pair_matched.json, p4_final_5pair_bbal.json, p5_final_3pair.json}`.

## 1. Summary of Landed Improvements

### Phase 1A — Alpha `--bpp` Closure & Extra-Channel Modular Upgrade (`31/32 -> 32/32`)
- Silenced invisible RGB samples under `alpha == 0` on non-premultiplied RGBA lossy frames (`silence_invisible_rgb8` / `silence_invisible_rgb16` in `jpxl-encode-policy/src/source.rs`) so VarDCT does not spend LF/AC bits on invisible transparent pixels.
- Upgraded VarDCT extra-channel Modular writing (`encode_extra_channels_modular_rect` in `jpxl-encode/src/modular/mod.rs`) with constant, exact GCD (`257`/`255`/`65535`), sparse palette, and Weighted + `fast_lz77` coding, plus parallel pre-encoding cached across rate probes (`PreEncodedExtraChannels`, `BitWriter::write_raw_bitstream`).
- Added closed-loop exact-endpoint DPCM alpha quantization fallback triggered only when upgraded lossless alpha exceeds `0.60 * target_bytes`, preserving exact `0` and `(1 << bits) - 1` alpha endpoints and preserving `PolicyError::TargetUnreachable` on impossible budgets.
- Result: `rgba16_transparent_rgb` `--bpp 1.0` now succeeds cleanly (`32/32 ok` on both `b-fast-1.0` and `b-balanced-1.0`).

### Phase 1B — Modular P5+ Lossless Polish & 3-Decoder Interop
- Added Table H.4 previous-channel properties `16..19` to lossless Modular (`jpxl-encode/src/modular/mod.rs`, `16, 18` in `SPLIT_PROPERTIES` + `learn_ma_tree_fast`) after verifying 100% sample-exact decoding across `jpxl-decode`, `djxl 0.13.0`, and `jxl-oxide 0.12.6`.
- Added 2-band `mini_planes` on single-channel inputs, restored full non-smooth MA-tree leaf cap (`36` leaves / depth `7`), enabled parallel local sections for `>= 400k` px non-flat and `>= 800k` 1-ch / `>= 1.2M` multi-ch flat frames, and gated `adaptive_fast_lz` at `num_channels == 4 || frame_pixels >= 1_200_000` (preserving full LZ77 on `1.05 MP` `edge_flat` inputs).

### Phase 2 — Clean-Room VarDCT R-D Optimization (53-Image Blind Holdout Gated)
- **Promoted wins:**
  1. Table H.3 `Predictor::Weighted` (`6`) + Table H.4 `property 15` (`max_error`) on 2D VarDCT control planes (`width >= 8 && height >= 8`, i.e., LF/DC planes) in `jpxl-encode/src/vardct/modular_out.rs`; verified clean decoding across `jpxl-decode`, `djxl 0.13.0`, and `jxl-oxide 0.12.6`.
  2. Per-final-cluster 17-config `HybridUintConfig` polish (`train_bounded_with_executor` in `jpxl-encode-policy/src/entropy.rs`, adding `(1,0,1), (2,0,0), (3,0,0), (4,0,0)` exp-golomb configs).
  3. Promoted `trim_block_context = true` on `for_target` / `for_quality` (gated on `frame_blocks >= 1_024` in `attach_entropy`).
  4. Fixed `RateSearchPreset::Quality` to disable Gaborish (which had a `+9.4%` BD-rate regression) and enable `final_custom_orders = true`; fixed `gaborish_precondition_plane_with` to exact 5x5 L2 inverse (`mu = 0.0`, no `0.18` clamp), keeping Gaborish OFF by default because unfiltered beats Gaborish on noisy/natural photos (also confirmed via `cjxl -e 7 --gaborish=0` oracle check).
- **Negative / rejected ablations (kept opt-in or reverted after dev/holdout gates):**
  - `MaskingCoupled` EPF (`+4.95%` SSIM2 / `+7.70%` BA3): rejected (`epf_iters = 1, Uniform7` optimal).
  - `PsychovisualMasked` AQ (fixed `baseline = 4` + perceptual `(hf_mul / baseline)^2` cover DP: `+0.03%` SSIM2 at `1.028x` wall): neutral -> kept opt-in (`AqMode::Off` default).
  - Lazy rectangular DCTs (`+0.03%` SSIM2 at `1.066x` wall): dropped per `> 4%` wall for `< 0.5%` BD-rate rule.
  - `ZeroDensityTrellis` (`+0.24%` SSIM2 at `1.34x` wall) & `multi_preset_bounded` (`+0.00%` at `1.246x` wall): kept opt-in.
  - Custom `DequantMatrixMode` / `quant_lf` / `x_qm` / `b_qm`: `Default`, `quant_lf = 4`, `lf_dequant = [0.050, 0.25, 0.50]`, `x_qm = 3, b_qm = 3` sit on the Pareto knee.
  - `lambda_scale = 8.0 / dead_zone_hi_scale = 1.80`: won `-1.05%` SSIM2 on 16-image dev panel, **failed** the 53-image blind holdout (`+0.83%` combined BA3, `+1.32%` `test-set` BA3) -> reverted to `4.0 / 1.50`.

### Phase 3 — Throughput & Perceptual Controller Speedups
- Process-wide `OnceLock` caches for 8-bit/16-bit sRGB LUTs (`jpxl-core/src/color.rs`) and `DepthClassifier` (`8`-bit & `16`-bit in `jpxl-plan-render/src/lib.rs`, removing `~100 ms` 65,536-bisection setup per 16-bit encode, 100% bit-identical).
- Vectorized `hf_rd_cost_bounded` (`jpxl-encode-policy/src/lib.rs`) via `HfQuantizer::choose_cells` (AVX2 8-wide, 100% bit-identical); narrowed `Fast` RDO CfL to 4-candidate search and gated `Dct32x32` on child-merge count (`<= 4` Fast / `<= 10` Balanced) + `Fast` `Dct16x16` variance gate (`< 0.045`).
- Reused Anchor-1/finalist entropy models on `Fast` Anchor-2 & corrections (`rate.rs`; `Balanced` Anchor-2 retains `BoundedAnchor` to hold `rate_loop` `<= 1%` undershoot contract).
- Parallel RGBA checkerboard deinterleave, `rgb16_expanded_ui` 8->16-bit UI routing on both `--quality` and `--bpp`, `257..=4096`-colour exact-palette short-circuit (`group_size_shift = 1`, `>= 384 px/colour`, `<= 0.85 bpp`, skipping redundant `try_delta_palette` when `exact_cand` fits in `palette_fast`).
- Certified Scale-0 partial-error early-rejection (`W * H` denominator, boolean-only) in `jpxl-perceptual` wired into `text_candidate_competition` (never on Probe-1 slope aiming).
- Alpha-attenuation initial-rung scaling for semi-transparent RGBA frames (`mean_alpha` associated / `sqrt(mean_alpha)` non-premultiplied) in `quality.rs`, dropping `rgba16_transparent_rgb` from `5` probes (`1632 ms`) to `1` probe (`540–573 ms`), plus `Fast`/`Balanced` reserve (`0.135`/`0.130`) and high-Q `one_shot_band` (`5.0`/`4.8`).
- Stride-2 subsampling in `quality_transform_summary` on frames with `> 4_096` blocks.

## 2. Final Frozen Measurements (Phase 4)

### 2.1 53-Image Blind Holdout VarDCT BD-Rate (`18` Kodak + `35` `test-set`, PCHIP, 10k-bootstrap 95% CI)

| Comparison (`n = 53` combined) | SSIMULACRA2 BD-rate (95% CI) | Wins | Butteraugli 3-norm BD-rate (95% CI) | Wins |
|---|---|---|---|---|
| `v050-fast` vs `cjxl -e 7` | **`-10.01%`** `[-10.87, -8.11]` | `53/53` | **`-3.07%`** `[-4.31, -2.40]` | `46/53` |
| `v050-bal` vs `cjxl -e 7` | **`-9.68%`** `[-11.11, -8.07]` | `52/53` | **`-2.80%`** `[-4.55, -2.16]` | `43/53` |
| `v050-fast` vs `p4c-fast` | **`-0.35%`** `[-0.42, -0.13]` | `39/53` | **`-0.33%`** `[-0.43, +0.07]` | `32/53` |
| `v050-bal` vs `p4c-bal` (pre-`BoundedAnchor` restore: `-0.08%`; `p2d_clean.log` with `BoundedAnchor`: `-0.22%` `[-0.36, -0.02]`) | `-0.22%` / `-0.08%` | `34/53` | `-0.15%` / `-0.14%` | `31/53` |
| `v050-fast` vs `jixel 0.5.17` | `+9.97%` `[+9.41, +10.90]` | `1/53` | `+3.95%` `[+2.77, +5.91]` | `4/53` |
| `v050-bal` vs `jixel 0.5.17` | `+10.65%` `[+9.21, +12.32]` | `2/53` | `+3.76%` `[+2.63, +5.15]` | `5/53` |

### 2.2 P4 32-Image Matched-Score 5-Pair ABBA Throughput & Peak RSS (`vs cjxl v0.13.0 -e 7`, 4 pinned cores)

| Mode | OK | Median Speedup (95% CI) | Geomean Speedup | Median RSS Ratio (`p95` / `max`) | Geomean Byte Ratio | External `rust-av` Q85 Misses (`< 85.0`) |
|---|---|---|---|---|---|---|
| **`b-fast-1.0`** | `32/32` | **`1.250x`** `[1.100, 1.401]` | `1.154x` | **`0.758x`** (`0.99x` / `1.03x`) | `0.956x` | — |
| **`b-balanced-1.0`** | `32/32` | **`1.080x`** `[0.899, 1.174]` | `0.976x` | **`0.769x`** (`1.03x` / `1.26x`) | `0.961x` | — |
| **`q-fast-85`** | `32/32` | `0.966x` `[0.848, 1.046]` | `0.931x` | **`1.125x`** (`1.43x` / `1.48x`) | `0.663x` | **`0/24`** (`26/32` in `0`–`1` probe) |
| **`q-balanced-85`** | `32/32` | `0.919x` `[0.771, 0.970]` | `0.880x` | **`1.130x`** (`1.50x` / `1.73x`) | `0.657x` | **`0/24`** (`26/32` in `0`–`1` probe) |

- **Standing on `@jpegxl-rs.milestone.enc-p4-throughput/1`:** `#identity` (**`16/16 EXCT`** + **`3/3 EXCT`** final `b-balanced-1.0` across `1/4/8/16t + JPXL_NO_AVX2=1`) and `#memory` (`0.758x–1.130x <= 1.25x` across all 4 modes) pass cleanly. `#speed` clears `>= 1.25x` with `lower CI > 1.0` on `b-fast-1.0` (`1.250x [1.100, 1.401]`) and clears median `>= 1.00x` on `b-balanced-1.0` (`1.080x`), while verified-quality `q-fast-85` (`0.966x`) and `q-balanced-85` (`0.919x`) remain below `1.25x`/`1.00x` on AVX-512 Xeon because full-resolution `PlanRenderer + StreamedScale0Scorer` verification accounts for `~35–45%` of single-probe wall time against open-loop `cjxl -e 7`. `enc-p4-throughput/1` therefore remains transparently `proposed`.

### 2.3 P5+ Modular Lossless 32-Image Replay (`vs cjxl v0.13.0 -d 0 -e 7`, 4 pinned cores, 3-pair ABBA)

| Gate | Target | Measured (`p5_final_3pair.json`) | Status |
|---|---|---|---|
| `#exact` | 100% `djxl` sample equality | **`32/32`** exact | **PASS** |
| `#density` (`--effort 7`) | `gm_bytes <= 0.95x` | **`0.8171x`** | **PASS** |
| `#joint` (`Effort::ADAPTIVE`) | `gm_bytes <= 1.00x` | **`0.8293x`** | **PASS** |
| `#joint` worst class | all 9 classes `<= 1.05x` | **`1.0421x`** (`difficult_photo`) | **PASS** |
| `#joint` speed | `med_spd >= 1.00x` | **`1.010x`** (`gm = 0.954x`) | **PASS** |
| `#joint` peak RSS | `med_rss <= 1.25x` | **`<= 1.000x`** (`0.708x` isolated subprocess `p1b_modular_v4.json`) | **PASS** |

Per-class `Effort::ADAPTIVE` geomean byte ratios: `ui_text 0.5082x`, `diagram 0.6137x`, `rgb16_expanded 0.6241x`, `edge_flat 0.8924x`, `rgb16_native 0.9629x`, `rgba 1.0044x`, `grayscale 1.0064x`, `natural_photo 1.0187x`, `difficult_photo 1.0421x`.

### 2.4 Local Workspace Release Gates (`JPXL/`)
- `cargo fmt --all --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS (0 warnings)**
- `cargo build --workspace`: **PASS**
- `cargo test --workspace --release`: **PASS (0 failures across all crates, `jpxl-conformance` 44/44, `jpxl-decode` 582/582, `jpxl-encode` 161/161, `jpxl-encode-policy` 193/193 + `rate_loop` 15/15, `jpxl-plan-render` parity 11/11, `jpxl` 15/15 + `quality_encode` 9/9 + `target_api` 6/6, and all doctests)**
