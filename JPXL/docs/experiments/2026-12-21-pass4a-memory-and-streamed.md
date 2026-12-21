# Pass 4A: CLI Buffer Release, Compact `i16 + Overflow` HF Arena, and Fused `jpxl-perceptual` Streamed Blur

**Date:** 2026-12-21  
**Baseline:** `44bba6e87658` (`jpxl_base` sha256 `a50591e772e6f5ee`)  
**Candidate:** Pass 4A (`jpxl_p4a` sha256 `3e46876c3f9951d2`)  
**Host:** Colab High-RAM VM (`p4pass4`, 8 vCPU, pinned to 4 threads for ABBA×2; 1/4/8 threads for identity; true peak RSS via `os.wait4` `ru_maxrss`)  
**Oracle:** `cjxl -e 7 --num_threads=4`  
**Raw results:** `.agent/scratch/enc-p4/pass4a_results.json`

## Changes Tested (100% Bit-Identical)

1. **Early CLI input-buffer release (`JPXL/crates/jpxl-cli/src/main.rs`):**
   - `drop(bytes)` immediately after `image_io::decode_input` (frees raw PPM/PNG input buffer before planar frame construction).
   - Move `jpxl_encode::Image` by value into `encode_quality`, `encode_global_scale`, and `encode_lossy_to_target`, dropping its `3 × Vec<i32>` planes (`12 B/px`) immediately after packing `interleaved`.
   - On `encode_lossy_to_target` (when 8-bit `precheck == RateTextPrecheck::Skip` and on all 16-bit paths), drop `interleaved` immediately after `PreparedFrame::from_*_with`, before `AnalysisAtlas` and `search_frame_with_executor_owned`.
   - Eliminate redundant `report.codestream.clone()` via `std::mem::take`.
2. **Compact `i16 + sparse overflow` HF quantized coefficient arena (`jpxl-encode`, `jpxl-encode-policy`, `jpxl-plan-render`):**
   - Added `CoeffSlice<'a>` (`Wide` | `Compact`), `COMPACT_OVERFLOW_SENTINEL = i16::MIN`, `ChannelStorage::Compact`, `VarblockCoefficients::from_compact_arena`, and `VarblockCoefficients::channel_coeffs`.
   - Switched `QuantizationWorkspace` arenas from `Arc<[i32]>` (`12 B/px`) to `Arc<[i16]>` (`6 B/px`) with sorted sparse `(u32, i32)` overflow tables for any coefficient outside `i16::MIN + 1..=i16::MAX`.
   - Added `prepared.fwd_cache.clear()` before fresh-structure rescue builds in `rate.rs` so rescue never holds two covers in `fwd_cache`.
3. **Fused `jpxl-perceptual` streamed blur (`jpxl-perceptual/src/{blur.rs,streamed.rs}`):**
   - Replaced `StripState`'s 8 heap `Vec<f64>` allocations per strip with inline `[f64; STRIP]` arrays (`3 KiB` L1-resident, zero per-strip heap allocations).
   - Added AVX2-dispatched `horizontal_band_plane_and_square` (`Item::HorizPair`) to compute `(x, x*x)` from a single strided input gather + in-place L2 squaring, bit-identical to two `horizontal_band` calls.
   - Fused per-`(channel, map, strip)` vertical jobs into one per-`(channel, strip)` job (`Item::VertChannel`), cutting Handoff dispatches 5× under `ReferenceRetention::PlanesOnly`.

## 1. 18-Anchor ABBA×2 Wall & Peak RSS (4 threads, Default glibc)

| Image | Mode | Base ms | Pass 4A ms | 4A/Base | `cjxl` ms | Base RSS (MiB) | Pass 4A RSS (MiB) | ΔRSS | `cjxl` RSS | 4A/`cjxl` RSS | Identity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nat_cafe` | `b-fast-1.0` | 983.4 | 997.5 | 1.014 | 626.9 | 200.4 | 200.4 | +0.0% | 200.4 | 1.00× | EXCT |
| `nat_cafe` | `q-balanced-85` | 1159.8 | 1147.2 | 0.989 | 643.6 | 399.0 | 356.7 | -10.6% | 200.4 | 1.78× | EXCT |
| `nat_crowns` | `b-fast-1.0` | 1801.1 | 1977.5 | 1.098 | 1310.7 | 404.7 | 259.7 | -35.8% | 248.1 | 1.05× | EXCT |
| `nat_crowns` | `q-fast-85` | 1967.3 | 1880.4 | 0.956 | 1300.9 | 492.4 | 413.6 | -16.0% | 248.3 | 1.67× | EXCT |
| `nat_crowns` | `q-balanced-85` | 1989.6 | 1968.2 | 0.989 | 1219.5 | 491.8 | 413.7 | -15.9% | 248.1 | 1.67× | EXCT |
| `nat_bike` | `b-fast-1.0` | 1086.7 | 1055.7 | 0.971 | 1363.7 | 344.6 | 228.6 | -33.7% | 284.7 | **0.80×** | EXCT |
| `nat_bike` | `b-balanced-1.0` | 1255.3 | 1304.4 | 1.039 | 1329.2 | 354.0 | 233.7 | -34.0% | 284.5 | **0.82×** | EXCT |
| `nat_bike` | `q-fast-85` | 1914.4 | 1958.7 | 1.023 | 1434.1 | 624.1 | 524.4 | -16.0% | 284.6 | 1.84× | EXCT |
| `nat_bike` | `q-balanced-85` | 3182.4 | 3074.6 | 0.966 | 1328.6 | 692.8 | 581.4 | -16.1% | 284.8 | 2.04× | EXCT |
| `diff_tavern` | `b-fast-1.0` | 2387.2 | 2435.6 | 1.020 | 2791.4 | 683.7 | 467.3 | -31.6% | 339.7 | 1.38× | EXCT |
| `diff_tavern` | `q-fast-85` | 4279.5 | 4267.5 | 0.997 | 2979.9 | 1164.3 | 976.6 | -16.1% | 340.5 | 2.87× | EXCT |
| `diff_tavern` | `q-balanced-85` | 4678.2 | 4492.7 | 0.960 | 3104.4 | 1171.8 | 984.1 | -16.0% | 340.7 | 2.89× | EXCT |
| `nat_arbeiterstadt` | `b-fast-1.0` | 3544.1 | 3133.0 | **0.884** | 3931.6 | 954.0 | 612.8 | **-35.8%** | 419.1 | 1.46× | EXCT |
| `nat_arbeiterstadt` | `b-balanced-1.0` | 3836.5 | 3944.2 | 1.028 | 4011.6 | 1142.2 | 726.0 | **-36.4%** | 419.2 | 1.73× | EXCT |
| `nat_arbeiterstadt` | `q-fast-85` | 8036.9 | 8099.3 | 1.008 | 4212.3 | 1769.3 | 1481.4 | -16.3% | 424.6 | 3.49× | EXCT |
| `nat_arbeiterstadt` | `q-balanced-85` | 8237.2 | 8152.0 | 0.990 | 4361.3 | 1775.0 | 1482.3 | -16.5% | 424.5 | 3.49× | EXCT |
| `ui_patches` | `b-balanced-1.0` | 10661.5 | 10776.1 | 1.011 | 482.3 | 559.6 | 500.9 | -10.5% | 200.4 | 2.50× | EXCT |
| `diag_flowchart` | `q-balanced-85` | 2843.2 | 2630.5 | 0.925 | 355.9 | 498.8 | 461.8 | -7.4% | 200.4 | 2.30× | EXCT |

- **Anchor bit-identity:** **18/18 EXCT** (`p4a_sha == base_sha`).
- **Thread & dispatch identity (`1t` vs `4t` vs `8t`):** **12/12 EXCT** (`nat_bike`, `nat_arbeiterstadt`, `ui_patches` × `{b-fast-1.0, b-balanced-1.0, q-fast-85, q-balanced-85}`).

## 2. `MALLOC_MMAP_THRESHOLD_=131072` (glibc Arena Return Verification)

| Image | Mode | Default RSS (MiB) | `mmap=128K` RSS (MiB) | `cjxl` RSS (MiB) | `mmap/cjxl` |
| --- | --- | ---: | ---: | ---: | ---: |
| `nat_bike` | `b-fast-1.0` | 236.6 | 205.3 | 284.8 | **0.72×** |
| `nat_bike` | `q-balanced-85` | 592.4 | 526.8 | 284.6 | 1.85× |
| `nat_arbeiterstadt` | `b-fast-1.0` | 609.4 | 566.3 | 418.9 | 1.35× |
| `nat_arbeiterstadt` | `b-balanced-1.0` | 725.7 | 671.9 | 419.3 | 1.60× |
| `nat_arbeiterstadt` | `q-fast-85` | 1481.1 | 1427.7 | 424.3 | 3.37× |
| `nat_arbeiterstadt` | `q-balanced-85` | 1482.4 | 1449.9 | 424.4 | 3.42× |

## 3. Verification Gates

- Local workspace release gates (`AGENTS.md` §5): `cargo build --workspace`, `cargo test --workspace --release` (all unit, integration, parity, and doctests), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all --check` — all green.
- Compact arena roundtrip unit test (`compact_arena_roundtrips_normal_and_overflow_coefficients`) and fused horizontal blur bit-identity test (`fused_plane_and_square_matches_separate_horizontal_bands`) added and passing.
