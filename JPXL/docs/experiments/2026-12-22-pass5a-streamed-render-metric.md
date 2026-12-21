# Pass 5A: Strip-Streamed `PlanRenderer`, Streamed `Ssimulacra2` Scale-0, Compact Scale-0 Reference, and AVX2 Band-Parallel Gaborish

**Date:** 2026-12-22  
**Baseline:** `1f4b14ce7a7c` (`jpxl_base` sha256 `a6d88199730c8fc7`)  
**Candidate:** Pass 5A (`jpxl_p5a` sha256 `d97bda0040701a8c`)  
**Host:** Colab High-RAM VM (`p4pass5`, 8 vCPU, pinned to 4 threads for ABBA×2; clean child-subprocess `os.wait4` true `ru_maxrss`; `1/4/8/16` threads + `JPXL_DISABLE_AVX2=1` identity)  
**Oracle:** `cjxl -d 1.0 -e 7 --num_threads=4`  
**Raw results:** `.agent/scratch/enc-p4/pass5a_results.json`

## Changes Tested (100% Bit-Identical)

1. **AVX2+FMA interior Gaborish & windowed `PaddedPlane` (`JPXL/crates/jpxl-core/src/restoration.rs`):**
   - Split border (`mirror1d`) vs interior (`1..w-1` contiguous 9-tap FMA) in `gaborish_rows_into` and added `gaborish_padded_rows_into` for strip windows, bit-identical to scalar reference (`gaborish_fast_and_padded_window_match_scalar_reference_bitwise`).
   - Added `y_origin`/`row_count` and `PaddedPlane::from_row_window_in` so `epf_step_rows` and `gaborish_padded_rows_into` operate directly over bounded strip windows (`windowed_padded_plane_matches_full_epf_bitwise`).
2. **Band-parallel Gaborish & 256-row group-strip streaming (`JPXL/crates/jpxl-plan-render/src/lib.rs`):**
   - Band-parallelized full-frame Gaborish inside `render_inner`.
   - Added `PlanRenderer::render_linear_at_depth_streamed_with` (`STREAM_STRIP_ROWS = 256`, `STREAM_BATCH_ROWS = 32`, rolling `±(3*epf_iters + gaborish)` halo), eliminating full-frame `planes`, `aux`, and `padded` allocations (`~556 MiB → ~52 MiB` on 15.5 MP) with 0-ULP parity (`streamed_render_matches_full_frame_bitwise`).
3. **Compact Scale-0 Reference & push-driven Scale-0 streamed scorer (`jpxl-perceptual/src/{reference,streamed,ssimulacra2,evaluator}.rs`):**
   - Added `CompactScale0::{Srgb8, Srgb16}` backing for `>= 1 MP` frames (`LOW_MEMORY_PIXELS = 1_000_000`), retaining only Scales 1..5 in `f32` (`4 B/px` vs `16 B/px`) and directly downscaling Scale-1 linear RGB from the integer source without allocating full-res `f32` planes at setup time.
   - Added `StreamedScale0Scorer`, `Ssimulacra2::score_streamed_scale0`, and `finish_from_scale1`, streaming 32-row batches from `PlanRenderer` directly into `StreamedScale0Scorer` + Scale-1 box-downscale, then dropping `ValidatedPixelPlan` before scoring Scales 1..5 (`streamed_scale0_and_compact_srgb8_ref_match_full_score_bitwise`).

## 1. 18-Anchor ABBA×2 Wall & Clean Subprocess Peak RSS (4 threads vs `1f4b14c` & `cjxl -e 7`)

| Image | Mode | Base ms | P5A ms | P5A/Base | `cjxl`/P5A | Base RSS (MiB) | P5A RSS (MiB) | ΔRSS | P5A/`cjxl` RSS | Id |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nat_cafe` | `b-fast-1.0` | 583.9 | 588.1 | 1.007× | 0.63× | 133.0 | 129.6 | -2.6% | **0.90×** | EXCT |
| `nat_cafe` | `q-fast-85` | 722.8 | 862.9 | 1.194× | 0.43× | 352.8 | **159.5** | **-54.8%** | **1.11×** | EXCT |
| `nat_cafe` | `q-balanced-85` | 860.3 | 998.4 | 1.160× | 0.37× | 367.3 | **161.0** | **-56.2%** | **1.12×** | EXCT |
| `nat_crowns` | `b-fast-1.0` | 764.1 | 756.5 | 0.990× | 0.98× | 221.7 | 220.7 | -0.5% | **0.89×** | EXCT |
| `nat_crowns` | `q-fast-85` | 1140.0 | 1236.5 | 1.085× | 0.60× | 415.0 | **323.3** | **-22.1%** | 1.30× | EXCT |
| `nat_crowns` | `q-balanced-85` | 1400.1 | 1457.7 | 1.041× | 0.51× | 447.6 | **324.7** | **-27.5%** | 1.31× | EXCT |
| `nat_bike` | `b-fast-1.0` | 637.6 | 642.0 | 1.007× | **1.35×** | 232.1 | 233.6 | +0.6% | **0.82×** | EXCT |
| `nat_bike` | `b-balanced-1.0` | 737.8 | 728.5 | 0.987× | **1.19×** | 232.7 | 234.3 | +0.7% | **0.82×** | EXCT |
| `nat_bike` | `q-fast-85` | 1121.8 | 1094.0 | **0.975×** | 0.79× | 525.1 | **397.1** | **-24.4%** | 1.39× | EXCT |
| `nat_bike` | `q-balanced-85` | 1205.6 | 1297.8 | 1.076× | 0.67× | 531.4 | **404.8** | **-23.8%** | 1.42× | EXCT |
| `diff_tavern` | `b-fast-1.0` | 1433.4 | 1433.3 | 1.000× | **1.21×** | 462.0 | 458.8 | -0.7% | 1.35× | EXCT |
| `diff_tavern` | `q-fast-85` | 2596.8 | 2432.8 | **0.937×** | 0.71× | 977.0 | **640.6** | **-34.4%** | 1.88× | EXCT |
| `diff_tavern` | `q-balanced-85` | 2675.9 | 2492.7 | **0.932×** | 0.70× | 984.4 | **649.1** | **-34.1%** | 1.91× | EXCT |
| `nat_arbeiterstadt` | `b-fast-1.0` | 1698.4 | 1734.6 | 1.021× | **1.40×** | 585.6 | 589.4 | +0.7% | 1.39× | EXCT |
| `nat_arbeiterstadt` | `b-balanced-1.0` | 1927.4 | 1835.3 | **0.952×** | **1.33×** | 577.7 | 584.0 | +1.1% | 1.38× | EXCT |
| `nat_arbeiterstadt` | `q-fast-85` | 5406.5 | 5541.9 | 1.025× | 0.44× | 1527.1 | **988.7** | **-35.3%** | 2.33× | EXCT |
| `nat_arbeiterstadt` | `q-balanced-85` | 5753.6 | 6030.0 | 1.048× | 0.40× | 1530.1 | **990.6** | **-35.3%** | 2.34× | EXCT |
| `diag_flowchart` | `q-balanced-85` | 1676.4 | 2073.1 | 1.237× | 0.14× | 468.2 | **325.6** | **-30.4%** | 2.38× | EXCT |

- **Anchor bit-identity vs `1f4b14c`:** **18/18 EXCT**.
- **Thread & dispatch identity (`1/4/8/16` threads + `JPXL_DISABLE_AVX2=1`):** **16/16 EXCT** (physical host has 8 vCPUs; `--threads 16` verifies 16-worker determinism).

## 2. Diagnostic Takeaway for Pass 5B–5D

- Pass 5A removed `-538 to -540 MiB` from 15.5 MP `q-*` and brought 2 MP `nat_cafe q-*` down to `1.11×–1.12× cjxl`.
- Remaining peak RSS on 15.5 MP `nat_arbeiterstadt` (`989 MiB q-*`, `589 MiB b-*`) is now dominated by `CandidateForwardCache` (`185+ MiB`), duplicate `samples` / `Arc<[u8]>` (`46 MiB`), and live arena overlap — targeted directly in Pass 5B.
- On 2–4 MP `q-*` (`nat_cafe`, `nat_crowns`), switching from `Moments` to `PlanesOnly` + on-the-fly Scale-0 reference added `+4% to +19%` wall on multi-probe solves (recomputing reference blur + `cbrt` per probe), while 10.5 MP `diff_tavern` sped up `-6.3% to -6.8%` from L3 strip residency. Pass 5D will eliminate multi-probe waste via Phase-S3 surrogate navigation + certified Scale-1..5 early rejection.
