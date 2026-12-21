# Pass 5C — CLI Input Fast-Path, Unused Preanalysis/Atlas Removal, Fast Local Secant, and Text/UI Routing Speedup

- **Date:** 2026-12-22
- **Parent commit:** `369049dce5cd` (Pass 5B)
- **Measurement host:** Colab High-RAM CPU (`8` physical/logical vCPUs, pinned `taskset -c 0-3` for 4-thread runs), clean subprocess `os.wait4` `ru_maxrss`, Rust `1.97.1` `--release --locked`
- **Binaries:** baseline `jpxl_p5b` (`sha256=566c2eade9a7ec40`), candidate `jpxl_p5c` (`sha256=6e3a2d6af6326518`), oracle `cjxl -e 7 -d 1.0 --num_threads=4`
- **Raw log:** `.agent/scratch/enc-p4/pass5c_results.json`

## Changes

1. **Zero-copy 8-bit CLI input path (exact — bit-identical):**
   - `JPXL/crates/jpxl-cli/src/image_io.rs`, `JPXL/crates/jpxl-cli/src/main.rs`: added `DecodedInput` and `decode_input_fast` with a direct `P5`/`P6` (`maxval == 255`) parser and direct `DynamicImage::ImageRgb8` / `ImageLuma8` / `ImageRgba8` passthrough, eliminating the `Vec<u8> -> Vec<u16> -> 3×Vec<i32> -> Vec<u8>` roundtrip on 8-bit lossy encodes.
2. **Skip unused `preanalysis` on rate/fixed-quantizer paths & strip-stream `preanalysis_features_with` (exact — bit-identical):**
   - `JPXL/crates/jpxl-encode-policy/src/source.rs`, `lib.rs`, `preanalysis.rs`, `jpxl-cli/src/main.rs`: added `PreparedFrame::from_srgb{8,16}_with_preanalysis(..., compute_preanalysis: bool)` and passed `false` on target-rate paths that never read `frame.preanalysis()`. Rewrote `preanalysis_features_with` to stream 32-row cell strips (`±1` Sobel halo) per worker instead of materialising full-frame `YccPlanes` (`~140 MiB` transient eliminated on 15.5 MP).
3. **Eliminate dead `edge_asymmetry` computation on `RateSearchPreset::Fast` (exact — bit-identical):**
   - `JPXL/crates/jpxl-encode-policy/src/analysis.rs`: aligned `AnalysisMask::for_request`'s `edge_asymmetry` predicate with `extended_cover`, which is always `false` for `Fast`.
4. **Local secant correction on `Fast` target-rate search (Contract B — rate-controller accuracy):**
   - `JPXL/crates/jpxl-encode-policy/src/rate.rs`: on `Fast` (or when `first_size <= 1.8× target`), aims `Final 2` using the local secant slope between `Final 1` and the nearer anchor instead of the stale global two-anchor chord, eliminating `nat_cafe`'s fresh-structure rescue (`6 -> 4` prices) while improving SSIMULACRA2 (`+0.91` on `nat_cafe`, `+0.11` on `nat_crowns`) and leaving all `b-balanced` and `q-*` photo streams bit-identical.
5. **Pre-VarDCT text/UI routing & effort-2 parallel paletted Modular probes (Contract B — text/UI routing):**
   - `JPXL/crates/jpxl/src/lib.rs`:
     - In `perceptual_encode`, runs binary-searched palette competition (`effort = 2`, `group_size_shift = Some(2)`) *before* VarDCT on routable 8-bit text/UI frames; when a floor-holding candidate is `<= 0.30 bpp`, returns it directly without allocating `PreparedFrame`, `AnalysisAtlas`, or running VarDCT.
     - In `rate_text_precheck_srgb8`, skips the unpaletted lossless Modular probe when `unique_colours > 1024` and `target < 2.0 bpp`, and binary-searches `[8, 32, 128, 256]` (plus at most one midpoint refinement) at `effort = 2`, `group_size_shift = Some(2)` (`512×512` parallel groups).

## Results (4 threads, median of 2 clean subprocesses)

### Target-Rate Track (`b-fast-1.0` and `b-balanced-1.0`)

| Image | Mode | `P5B` wall | `P5C` wall | `cjxl -e 7` | Speed vs `cjxl` | `P5C` RSS | RSS vs `cjxl` | Parity / Quality |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nat_cafe` | `b-fast-1.0` | 609 ms | **510 ms** | 362 ms | 0.71× | 140 MiB | 0.97× | DIFF `54.46 -> 55.37` (+0.91) |
| `nat_crowns` | `b-fast-1.0` | 771 ms | **691 ms** | 745 ms | **1.08×** | 176 MiB | 0.71× | DIFF `57.70 -> 57.81` (+0.11) |
| `nat_bike` | `b-fast-1.0` | 678 ms | **545 ms** | 793 ms | **1.46×** | 166 MiB | 0.58× | **EXCT** |
| `diff_tavern` | `b-fast-1.0` | 1,434 ms | **1,204 ms** | 1,712 ms | **1.42×** | 345 MiB | 1.01× | **EXCT** |
| `nat_arbeiterstadt` | `b-fast-1.0` | 1,719 ms | **1,459 ms** | 2,483 ms | **1.70×** | 432 MiB | 1.02× | **EXCT** |
| **5-photo median** | **`b-fast-1.0`** | — | — | — | **1.42×** | — | **0.97×** | clears `>= 1.25×` spd & `<= 1.25×` RSS |
| `nat_cafe` | `b-balanced-1.0` | 600 ms | **556 ms** | 362 ms | 0.65× | 132 MiB | 0.92× | **EXCT** |
| `nat_crowns` | `b-balanced-1.0` | 844 ms | **744 ms** | 745 ms | **1.00×** | 172 MiB | 0.69× | **EXCT** |
| `nat_bike` | `b-balanced-1.0` | 807 ms | **647 ms** | 793 ms | **1.23×** | 170 MiB | 0.60× | **EXCT** |
| `diff_tavern` | `b-balanced-1.0` | 1,673 ms | **1,310 ms** | 1,712 ms | **1.31×** | 346 MiB | 1.01× | **EXCT** |
| `nat_arbeiterstadt` | `b-balanced-1.0` | 1,907 ms | **1,524 ms** | 2,483 ms | **1.63×** | 438 MiB | 1.03× | **EXCT** |
| **5-photo median** | **`b-balanced-1.0`** | — | — | — | **1.23×** | — | **0.92×** | clears `>= 1.00×` spd & `<= 1.25×` RSS |

### Text/UI & Diagram Outliers

| Image | Mode | `P5B` wall / RSS | `P5C` wall / RSS | Bytes | Independent SSIM2 (`djxl` + `jpxl-score`) |
| --- | --- | ---: | ---: | ---: | --- |
| `ui_patches` | `b-fast-1.0` | 4,854 ms / 417 MiB | **1,343 ms / 227 MiB** (3.6× faster, −46% RSS) | 207,792 -> 213,895 | `95.12 -> 95.93` (**+0.81**) |
| `ui_patches` | `b-balanced-1.0` | 4,922 ms / 417 MiB | **1,469 ms / 224 MiB** (3.4× faster, −46% RSS) | 207,792 -> 213,895 | `95.12 -> 95.93` (**+0.81**) |
| `ui_patches` | `q-fast-85` | 1,550 ms / 286 MiB | **964 ms / 216 MiB** (1.6× faster, −24% RSS) | 46,666 -> **45,785** | `86.35 -> 87.19` (**+0.84**) |
| `diag_flowchart` | `q-fast-85` | 2,150 ms / 330 MiB | **863 ms / 230 MiB** (2.5× faster, −30% RSS) | 9,777 -> **8,957** (−8.4%) | `89.43 -> 89.43` (identical) |
| `diag_flowchart` | `q-balanced-85` | 2,016 ms / 333 MiB | **1,042 ms / 231 MiB** (1.9× faster, −31% RSS) | 9,777 -> **8,957** (−8.4%) | `89.43 -> 89.43` (identical) |

### Identity & Determinism

- **Photo `b-balanced` & `q-*`:** 15/15 **EXCT** bit-identical vs `P5B` (`369049dce5cd`).
- **Thread & scalar invariance:** **24/24 EXCT** across `1, 4, 8, 16` threads and `JPXL_DISABLE_AVX2=1` on `nat_cafe`, `nat_bike`, `ui_patches`, and `diag_flowchart`.
