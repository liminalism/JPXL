# Pass 6 — Local VarDCT / Modular / Predictor Retrain & P5 Sweep (2026-12-22)

**Status:** Frozen experiment report  
**Host:** Local Windows x86_64 (`20` logical CPUs, AVX2), `rustc 1.97.1`, local oracle `cjxl v0.13.0` (`196a43d9`) / `djxl v0.13.0` (`JPXL/tools/oracle-bin/`)  
**Raw logs:** `.agent/scratch/enc-p4/local_baseline.json`, `.agent/scratch/enc-p4/local_pass6_final.json`, `.agent/scratch/enc-p4/local_pass6_ssim2_audit.json`, `.agent/scratch/enc-p4/local_p5_sweep.json`, `.agent/scratch/retrain_qpv2/qpv2_cases_expanded_k3_report.json`

## 1. Changes Implemented

1. **Entropy & Bitstream Hot Paths (`jpxl-bitstream`, `jpxl-entropy`, `jpxl-encode-policy`, `jpxl-encode`)**
   - Added `BitWriter::advance_counting_bits`, allocation-free `count_symbols_bits`, and sparse `encode_symbols_sparse` in `jpxl-entropy/src/encode/{ans,tape,stream}.rs`, eliminating full-stream `vec![None; count]` allocations on counting prices and compacting `SymbolEncoder` from `24 B/event + 16 B AnsSymbol + 4 B renorm` to `4 B` packed tokens + sparse extras.
   - Added `precondition_xyb_planes_with` (`gaborish.rs`) and wired `prepare_gaborish_frame_with(..., Some(executor))` across `rate.rs`, `quality.rs`, and `jpxl-encode-policy/src/lib.rs` (bit-identical row-band parallelism).
   - Accelerated `jpxl-encode-policy/src/entropy.rs` with a 64 KiB `n * log2(n)` LUT shared by `price_merged` and `price_tokens` (0-ULP agreement), cached `(merged_cost, merged_config)` in `MergeEdge` to avoid recomputing accepted merges on pop, and a dense `[u64; 2048]` histogram in `bounded_candidate_configs`.
   - Made `vardct/modular_out.rs::write_residual_payload` use counting writers when `!w.stores_bytes()` and skip the duplicate `clustered_ans` emission when `cluster_is_identity` is true.
   - Added a bounded reused-anchor polish step in `rate.rs` when `attempt 0` lands within `±15%` of target (strictly respecting `request.budget.rate.max_prices`), eliminating redundant fresh cover/CfL rebuilds on `nat_cafe` and `diff_noise`.
   - Promoted `s8-cover-prune` into `jpxl-encode-policy`'s default features after A/B confirmation (`wired_prune_does_not_change_tile_regions_decisions` passes; exact lower-bound pruning).

2. **Modular Residual Compaction & UI/Diagram Routing (`jpxl-encode`, `jpxl`)**
   - Compacted `SectionResiduals::events` from `Vec<(usize, u32)>` (16 B) to `Vec<(u16, u32)>` (8 B) and `LzEvent` from 24 B to 12 B (`u16` context) in `jpxl-encode/src/modular/mod.rs` (bit-identical).
   - Added `ModularSource::skip_global_store`, enabled only on `palette_fast && effort <= 2` (`jpxl-encode/src/lib.rs`) to skip redundant second/third LZ77+global-store passes on routed UI/diagram candidates while leaving standalone lossless encodes `e1..e9` bit-identical.
   - Updated `rate_text_precheck_srgb8` (`jpxl/src/lib.rs`) to anchor directly at `k = 256` (single encode instead of `128 + 256`) and bail immediately to VarDCT when `b256 > 1.4 × target_bytes`, cutting `ui_patches` `b-*` latency in half and speeding up `diag_schematic`/`diag_flowchart`/`ui_dashboard` by `2.0×–2.5×`.
   - Set `max_bisect = 0` for `Balanced` in `text_candidate_competition` and raised `early_bpp_pct` from `65` to `85` for `TextUiLineArt` (routing `edge_text_on_flat_1024` at 0 VarDCT probes on `q-fast-85`: `841 ms → 398 ms`).

3. **Local 20-Core Crossing Predictor Retraining & Quality Calibration (`jpxl-encode-policy`, `jpxl`)**
   - Swept 29 new strictly non-P0, non-holdout images across 20 local CPU cores (8 high-res `3.8–14.5 MP` artworks, 11 16-bit native/expanded RGB PNGs, 6 grayscale frames up to `5 MP`, and 4 synthetic sharp-edge/text/noisy `1024×1024` scenes), merging `855 + 261 = 1,116` oracle label rows (`124` images; `ext-holdout` held completely blind).
   - Regenerated `quality_predictor_cases.rs` (`104` cases, `k = 3`, `neighbour_ratio = 3.0`, `spread_fallback = 0.9`) and `quality_predictor_v2.rs`.
   - Blind `ext-holdout` (`180` rows): median `|ln error|` improved `0.1179 → 0.1048` (`-11.1%`), p90 improved `0.4760 → 0.4538`, within-10% rose `45.6% → 49.4%`, `edge_flat` improved `3.1×` (`0.1317 → 0.0427`), `ui_text` improved `-22%` (`0.4760 → 0.3717`), and `log2_pixels` domain expanded from `2.07 MP` to `14.5 MP`.
   - Calibrated `QualityBudget` reserves (`Fast: 0.085 → 0.115`, `Balanced: 0.030 → 0.075`, keeping `MET_BAND_RESERVE_MULTIPLE = 2.0`) and raised the Q85 `q_margin` slope (`0.06 → 0.08`, `+0.40` at Q85).

## 2. Canonical 32-Image P0 Results (4 Threads, Paired vs `cjxl v0.13.0 -e 7`)

High-priority (`HIGH_PRIORITY_CLASS`, avoiding Windows P/E-core jitter) 2-repeat paired medians (`local_pass6_final.json`) vs local baseline (`local_baseline.json`, `0b8de129`):

| Mode | OK | Baseline Med Speedup | Pass 6 Med Speedup [95% CI] | Geomean Speedup | Med RSS Ratio (`<= 1.25×`) | Geomean Bytes vs `cjxl -d 1.0` |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `b-fast-1.0` | 31/32* | `1.208×` | **`1.247×`** `[1.193, 1.309]` | `1.217×` | **`0.691×`** | `0.913×` |
| `b-balanced-1.0` | 31/32* | `1.033×` | **`1.144×`** `[0.998, 1.281]` | `1.116×` | **`0.715×`** | `0.914×` |
| `q-fast-85` | 32/32 | `0.760×` | **`0.856×`** `[0.794, 0.979]` | `0.915×` | **`1.032×`** | `0.703×` |
| `q-balanced-85` | 32/32 | `0.632×` | **`0.805×`** `[0.736, 0.853]` | `0.827×` | **`1.033×`** | `0.657×` |

*\*`rgba16_transparent_rgb.png` correctly returns `TargetUnreachable` at `--bpp 1.0` (`131,072 B`) because its lossless 16-bit alpha channel alone exceeds `162 KB` (`cjxl -d 1.0` emits `229,339 B` / `1.75 bpp`).*

## 3. Verification Gates

- **Thread & SIMD Bit-Identity:** `16/16 EXCT` across `1 / 4 / 8 / 16` threads and `JPXL_DISABLE_AVX2=1` (`nat_cafe`, `ui_dashboard`, `edge_arch_1024`, `nat_bike` × all 4 modes).
- **Lossless `djxl` Roundtrip:** `9/9 EXACT` (`nat_cafe`, `diag_flowchart`, `rgb16_native_grad` × `e=1, 5, 7`).
- **Independent `rust-av` SSIMULACRA2 Floor Audit (all 24 RGB8 P0 images, decoded by `djxl`):**
  - `q-fast-85`: `0/24` in-tree misses (`min = 85.47`); `1/24` external `rust-av` miss (`edge_bike_1024 = 84.931`, down from `3/24`).
  - `q-balanced-85`: `0/24` in-tree misses (`min = 85.50`); `2/24` external `rust-av` misses (`nat_bike = 84.612`, `diff_girl_road = 84.889`, down from `7/24`, `-71%`).
- **P5 Modular Lossless Sweep (10 stratified P0 images, 4 threads vs `cjxl -d 0 -e 7`):**
  - `e=1`: `1.783×` speed, `1.429×` bytes, `1.479×` RSS.
  - `e=3`: `0.444×` speed, `1.107×` bytes, `1.694×` RSS.
  - `e=5`: `0.228×` speed, **`0.885×`** bytes (`<= 0.95×` P5 byte bar), `1.706×` RSS.
  - `e=7`: `0.200×` speed, **`0.845×`** bytes, `1.708×` RSS.
