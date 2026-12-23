# Pre-0.5.0 R-D Overhaul, Perceptual AVX2 Optimization, `qpv2` Retrain, and 5-Pair ABBA P0/P5 Closure (2026-12-23)

- **Host (compute & benchmarks):** Colab High-RAM VM `v050rd` (`AMD EPYC 7B12`, x86_64 AVX2-only, 51 GB RAM, pinned to 4 physical cores `taskset -c 0-3`)
- **Oracles:** `cjxl` / `djxl` `v0.13.0` (`libjxl`), `jixel 0.5.17`, `jxl-oxide 0.12.6`, `jpxl-score` (external SSIMULACRA2 + Butteraugli 3-norm)
- **Toolchain:** Rust `1.97.1` (edition `2024`), `--release --locked -p jpxl-cli --bin jpxl --features quality-effort`
- **Raw logs & JSON artifacts:** `.agent/scratch/v050rd/` (`phase_a_53img_summary.json`, `final_q85_audit.json`, `final_5pair_p0.json`, `final_quality_spot.json`, `final_p5_modular.json`, `final_p5_exact8.json`, `final_bit_identity.json`)

## 1. Summary of Code Changes

### Phase A — VarDCT R-D Overhaul (`Fast`, `Balanced`, bounded `Effort::Quality`)
- **Zero-cost `CalibratedV2` dequantization & quantization tuning:** Promoted `DequantMatrixMode::CalibratedV2`, `quant_lf`, and per-preset chroma QM scales (`Balanced`/`Quality`), plus `Fast` `dead_zone_hi_scale` and `Quality` bounded multi-axis search (`rate` + empirical 2-pass trellis + custom AC orders) gated behind `--features quality-effort`.
- **Rejected levers (dev-screened, not promoted):** `AqMode::MultiScaleMasked`, `epf_iters = 2` on `Balanced`/`Fast`, `ParametricDequant`, `b_qm_scale = 4/5`, `quant_lf = 3/6`, `final_custom_orders` on `Balanced`, flat-lambda trellis.

### Phase B — Perceptual SIMD, Memory, `qpv2` Retrain, and Search Hygiene
- **`jpxl-perceptual` bit-identical AVX2 kernels (`JPXL_DISABLE_AVX2=1` scalar parity):**
  - 8-wide AVX2 `planes_to_positive_xyb_avx2` / `planes_to_positive_xyb_in_place_avx2` using 4-wide `f64` Halley cube root (`reproducible_cbrt_4_avx2`, no FMA contraction).
  - 8-wide AVX2 `downscale_by_2_avx2` in exact left-to-right IEEE-754 order.
  - 32-row batched `vertical_strip_avx2` (`vertical_batch_avx2`).
  - **Negative result (reverted):** Dual-chain 8-column `vertical_batch_avx2` and fused dual-chain `horizontal_4rows_plane_and_square_avx2` regressed AMD Zen 2 Scale-0 blur by ~5–8% due to `ymm` register spills (12 live state vectors + pole constants) and were reverted.
- **Compact RGBA & Scale-1 Moments cap:** `CompactScale0::Rgba8`/`Rgba16`, `SCALE1_MOMENTS_PIXEL_CAP = 2_500_000` (eliminated 15% RSS spike on 4–15 MP frames).
- **Zero-Jensen linear-light borrowing surrogate:** `PlanRenderEvaluator::evaluate_surrogate` (`render_linear_at_depth_streamed_with` -> exact 2x2 linear box downscale -> `score_surrogate_prescaled`) enabling gray-zone hybrid surrogate acceptance on `Fast` (`FAST_SURROGATE_LOSS_RATIO = 0.68`, `MISS_RATIO = 0.82`, `OVERSHOOT_RATIO = 0.25`, `Fast.reserve = 0.135`, text-route surrogate threshold `floor + 1.5`). `Balanced` remains 100% canonical Scale-0 verified (`Balanced.reserve = 0.090`, `one_shot_band = 7.0` at `threshold >= 80.0`, early in-band stop in `expand_until_bracketed`).
- **Post-Phase-A `qpv2` case-table retrain:** Swept 64 strictly `cal+dev` images (0% P0, 0% Kodak, 0% `ext-holdout`), fitted `--k 3 --neighbour-ratio 3.0` (`-14.4%` lower blind `ext-holdout` error vs `k=2`, `mean_bias = +0.011`).
- **Encoder micro-optimizations & feature wiring:** Single-dispatch `CoeffSlice::unpack_ordered_hf`, fast 8x8 `walk_pass_group_sliced`, pre-sized entropy `counts`, contiguous 8-float `B8` row copies, division-free `HfQuantizer::cell_lower_bound` guard, branchless `pack_compact_coeffs`, `smart_anchor_start_rung`, `BALANCED_STRUCTURE_REBUILD_RATIO = 3.8`, Anchor-2 `EntropySearch::Reuse` on `Balanced`, and forwarding `s8-cover-prune` in `jpxl/Cargo.toml` default features.

---

## 2. Phase A — 53-Image Blind Holdout BD-Rate (`18` Kodak + `35` `test-set`)

PCHIP cubic interpolation with 10,000-resample paired bootstrap 95% CIs (negative = fewer bytes at equal quality):

| Pair (Combined `n=53`) | SSIMULACRA2 BD-Rate [95% CI] | SSIM2 Wins | Butteraugli 3-norm BD-Rate [95% CI] | BA3 Wins |
|---|---:|---:|---:|---:|
| **`pa-fast` vs `cjxl -e 7`** | **`-10.03%`** `[-11.08, -8.64]` | `53/53` | **`-4.39%`** `[-5.39, -3.00]` | `51/53` |
| **`pa-bal` vs `cjxl -e 7`** | **`-9.82%`** `[-11.08, -9.21]` | `53/53` | **`-4.67%`** `[-5.59, -2.78]` | `49/53` |
| **`pa-qual` vs `cjxl -e 7`** | **`-10.52%`** `[-11.59, -9.68]` | `53/53` | **`-4.73%`** `[-5.71, -4.33]` | `50/53` |
| **`pa-fast` vs prior `p4c-fast`** | **`-0.80%`** `[-1.69, -0.44]` | `39/53` | **`-0.90%`** `[-1.51, -0.54]` | `38/53` |
| **`pa-bal` vs prior `p4c-bal`** | **`-0.77%`** `[-1.32, -0.49]` | `40/53` | **`-1.24%`** `[-1.56, -0.83]` | `41/53` |
| **`pa-qual` vs prior `p4c-bal`** | **`-1.25%`** `[-1.93, -0.77]` | `46/53` | **`-2.20%`** `[-2.65, -1.13]` | `48/53` |
| `pa-fast` vs `jixel 0.5.17` | `+9.01%` `[+7.88, +10.33]` | `2/53` | `+2.38%` `[+1.86, +2.90]` | `10/53` |
| `pa-bal` vs `jixel 0.5.17` | `+8.92%` `[+8.13, +10.23]` | `2/53` | `+2.32%` `[+1.41, +3.14]` | `11/53` |
| `pa-qual` vs `jixel 0.5.17` | `+8.02%` `[+7.29, +8.96]` | `1/53` | `+1.34%` `[+0.58, +2.17]` | `18/53` |

On the 35-image `test-set` subset, `pa-qual` vs `jixel 0.5.17` Butteraugli 3-norm BD-rate is `+0.83% [-0.15, +2.14]` (statistically overlapping zero; `14/35` wins). 3-decoder interop (`jpxl-decode`, `djxl 0.13.0`, `jxl-oxide 0.12.6`) passed `6/6`.

---

## 3. Phase C1 — Final 5-Pair ABBA P0 Matched-Score Closure (`32/32` x 4 modes, 4t)

Interleaved 5-pair ABBA timing pinned to cores `0-3` vs `cjxl v0.13.0 -e 7` (`--num_threads=4`) at matched SSIMULACRA2 anchors:

| Mode | OK | Median Speedup [95% CI] | Geomean Speedup | p95 JPXL Wall | Median Peak RSS (`p95`, `max`) | Geomean Bytes |
|---|---:|---:|---:|---:|---:|---:|
| **`b-fast-1.0`** | `32/32` | **`1.288x`** `[1.121, 1.457]` | `1.218x` | `1029.7 ms` | **`0.756x`** (`0.98x`, `1.39x`) | `0.960x` |
| **`b-balanced-1.0`** | `32/32` | **`1.142x`** `[0.968, 1.323]` | `1.042x` | `1213.7 ms` | **`0.794x`** (`1.28x`, `1.38x`) | `0.964x` |
| **`q-fast-85`** | `32/32` | **`1.227x`** `[1.112, 1.329]` | `1.184x` | `1106.1 ms` | **`1.022x`** (`1.33x`, `1.47x`) | `0.745x` |
| **`q-balanced-85`** | `32/32` | **`0.960x`** `[0.849, 1.029]` | `0.904x` | `1504.9 ms` | **`1.142x`** (`1.55x`, `1.75x`) | `0.704x` |

### External Q85 Floor Audit (`djxl 0.13.0` + external `jpxl-score`)
- `p0_32 / fast`: **`0/24` misses** (`min=86.24`, `p10=86.50`, `med=89.12`), `21/32` surrogate-verified, `1` multi-probe (`rgba16_transparent_rgb`).
- `p0_32 / balanced`: **`0/24` misses** (`min=85.52`, `p10=86.06`, `med=89.24`), `0/32` surrogate (100% canonical), `28/32` images 0–1 probe.
- `kodak24 / fast`: `1/18` miss (`kodim20 = 82.46`; `p10=85.32`, `med=87.37`), `18/18` surrogate-verified, `0` multi-probe.
- `kodak24 / balanced`: **`0/18` misses** (`min=85.06`, `p10=85.69`, `med=86.69`), `0/18` surrogate, `16/18` 1-probe.

### Bounded `Effort::Quality` 4-Thread Spot Check (`--bpp 1.0`, 3-pair ABBA vs `cjxl -d 1.0 -e 7`)
- `nat_cafe`: `0.337x` (`1126.4 ms` vs `379.2 ms`, RSS `0.983x`)
- `nat_bike`: `0.347x` (`2376.4 ms` vs `825.1 ms`, RSS `1.091x`)
- `nat_crowns`: `0.321x` (`2376.5 ms` vs `763.4 ms`, RSS `1.067x`)
- `diff_madonnina`: `0.311x` (`1216.7 ms` vs `378.8 ms`, RSS `0.934x`)
- **Median speedup:** **`0.329x`** (~3x `cjxl -e 7` wall, `<= 1.09x` RSS).

---

## 4. Phase C1 — Final P5+ Modular Lossless 32-Image Replay (`3-pair ABBA` vs `cjxl -d 0 -e 7`, 4t)

| Mode | Sample Exact (`djxl` & `jpxl`) | Median Speedup | Geomean Speedup | Geomean Bytes | Median Peak RSS | Worst Class Geomean Bytes |
|---|---:|---:|---:|---:|---:|---:|
| **`Effort::ADAPTIVE` (default)** | **`32/32` (`0` diff)** | **`1.048x`** | `1.021x` | **`0.8273x`** | **`0.706x`** | `difficult = 1.0421x` (all `<= 1.05x`) |
| **`--effort 7`** | **`32/32` (`0` diff)** | `0.211x` | `0.185x` | **`0.8148x`** | `1.766x` | `difficult = 1.0514x` |

Per-class `Effort::ADAPTIVE` geomean byte ratios vs `cjxl -d 0 -e 7`: `ui = 0.5025x`, `diagram = 0.6107x`, `rgb16 = 0.7763x`, `edge = 0.8892x`, `rgba = 1.0044x`, `gray = 1.0064x`, `natural = 1.0187x`, `difficult = 1.0421x`.

---

## 5. Bit-Identity Matrix & Local Release Gates

- **Bit-identity matrix (`15/15` EXACT, SHA-256 across `1t`, `4t`, `8t`, `16t` AVX2 + `4t JPXL_DISABLE_AVX2=1`):** `b-fast-1.0` (`nat_cafe`, `ui_code_dark`), `b-balanced-1.0` (`nat_cafe`, `diff_madonnina`), `b-quality-1.0` (`nat_cafe`), `q-fast-85` (`nat_cafe`, `ui_code_dark`, `rgba8_premult`), `q-balanced-85` (`nat_cafe`, `diff_madonnina`, `rgb16_native_grad`), `modular-adaptive` (`nat_cafe`, `ui_code_dark`), `modular-e7` (`nat_cafe`, `ui_code_dark`).
- **Local release gates (Rust `1.97.1`):** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo build --workspace`, and `cargo test --workspace --release` all passed with 0 errors and 0 warnings.

---

## 6. Standing Against `enc-p4-throughput/1`

- `#identity`: **Cleared** (`15/15` exact across `1/4/8/16t` + `JPXL_DISABLE_AVX2=1`).
- `#memory`: **Cleared** (`0.756x–1.142x` median peak RSS across all 4 modes, all `<= 1.25x`).
- `#speed`: Substantially improved (`b-fast-1.0` `1.288x [1.121, 1.457]` clears `>= 1.25x` and `lower CI > 1.0`; `q-fast-85` jumped `+43.3%` from `0.856x -> 1.227x [1.112, 1.329]` with `lower CI > 1.0`; `q-balanced-85` jumped `+19.3%` from `0.805x -> 0.960x [0.849, 1.029]`; `b-balanced-1.0` median `1.142x` `[0.968, 1.323]`). Milestone `enc-p4-throughput/1` remains open on the minor `#speed` residuals (`q-fast-85` `-1.8%` below `1.25x`, `q-balanced-85` `-4.0%` below `1.00x`, `b-balanced-1.0` lower CI `0.968`) for full transparency rather than loosening acceptance thresholds.
