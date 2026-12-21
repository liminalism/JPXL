# Pass 5B: Forward-Cache Eviction, Direct-Streamed Quantization, Zero-Copy `Arc<[u8]>` Sharing, and Band-Parallel Gaborish Preconditioning

**Date:** 2026-12-22  
**Baseline:** `1f4b14ce7a7c` (`jpxl_base` sha256 `a6d88199730c8fc7`; Pass 5A `1ddd4a9f3f3e` sha256 `d97bda0040701a8c`)  
**Candidate:** Pass 5B (`jpxl_p5b` sha256 `638180e8efdf12ae`)  
**Host:** Colab High-RAM VM (`p4pass5`, 8 vCPU, pinned to 4 threads for ABBA×2; clean child-subprocess `os.wait4` true `ru_maxrss`; `1/4/8/16` threads + `JPXL_DISABLE_AVX2=1` identity)  
**Oracle:** `cjxl -d 1.0 -e 7 --num_threads=4`  
**Raw results:** `.agent/scratch/enc-p4/pass5b_results.json`

## Changes Tested (100% Bit-Identical)

1. **Eliminated dead `DCT8x8` cache bloat in `quality_transform_summary` (`JPXL/crates/jpxl-encode-policy/src/lib.rs`):**
   - Computed 8×8 forward DCTs directly into per-worker `ForwardScratch` instead of inserting `12 B/px` of `DCT8x8` blocks into `CandidateForwardCache` before `select_blocks` (which uses its own `tile_bank` and previously appended winning 16×16/32×32 blocks on top, triggering `Vec` doubling up to `~34 B/px`).
2. **Forward-cache eviction & direct-from-`transform_frame` quantization (`lib.rs`, `candidate.rs`, `quality.rs`):**
   - Added `CandidateForwardCache::release_memory()` and `QuantizationWorkspace::release_arenas()`.
   - On frames `>= 2 MP` (`LOW_MEMORY_FWD_CACHE_PIXELS = 2_000_000`), released `CandidateForwardCache` immediately after CfL estimation (before allocating the `6 B/px` `ValidatedPixelPlan` arena) and streamed quantization (`quantize_chunk` / `quantize_group`) directly from `transform_frame` into a stack-resident `ForwardScratch` on both the initial pass and `AnchorReuse::CoverAndCfl` probes.
   - Released `QuantizationWorkspace` arenas before `evaluate_owned_for_navigation` on `>= 1 MP` frames so `drop(candidate)` immediately drops the `Arc<[i16]>` refcount to zero before scoring scales 1..5.
3. **Band-parallel Gaborish preconditioning (`jpxl-encode/src/vardct/gaborish.rs`, `source.rs`, `quality.rs`, `rate.rs`):**
   - Added `gaborish_precondition_plane_with` running 64-row bands across `EncodeExecutor` (bit-identical to serial).
4. **Zero-copy `Arc<[u8]>` source sharing (`jpxl/src/lib.rs`, `jpxl-cli/src/main.rs`):**
   - Added `Encoder::encode_rgb8_owned_reported` sharing a single `Arc<[u8]>` between `PreparedFrame`, `PlanRenderEvaluator::from_srgb8_arc`, and optional text routing.

## 1. 18-Anchor ABBA×2 Wall & Clean Subprocess Peak RSS (4 threads vs `1f4b14c` & `cjxl -e 7`)

| Image | Mode | Base ms | P5B ms | P5B/Base | `cjxl`/P5B | Base RSS (MiB) | P5B RSS (MiB) | ΔRSS | P5B/`cjxl` RSS | Id |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nat_cafe` | `b-fast-1.0` | 638.2 | 634.0 | 0.993× | 0.63× | 130.7 | **129.9** | -0.6% | **0.91×** | EXCT |
| `nat_cafe` | `q-fast-85` | 798.8 | 970.1 | 1.215× | 0.41× | 353.0 | **133.5** | **-62.2%** | **0.93×** | EXCT |
| `nat_cafe` | `q-balanced-85` | 1007.0 | 1181.6 | 1.173× | 0.34× | 372.6 | **134.9** | **-63.8%** | **0.94×** | EXCT |
| `nat_crowns` | `b-fast-1.0` | 857.1 | 889.7 | 1.038× | 0.94× | 220.8 | **168.8** | **-23.6%** | **0.68×** | EXCT |
| `nat_crowns` | `q-fast-85` | 1210.3 | 1336.6 | 1.104× | 0.63× | 415.9 | **244.3** | **-41.2%** | **0.98×** | EXCT |
| `nat_crowns` | `q-balanced-85` | 1551.8 | 1564.0 | 1.008× | 0.54× | 436.5 | **244.6** | **-44.0%** | **0.99×** | EXCT |
| `nat_bike` | `b-fast-1.0` | 751.5 | 774.2 | 1.030× | **1.20×** | 229.1 | **179.4** | **-21.7%** | **0.63×** | EXCT |
| `nat_bike` | `b-balanced-1.0` | 802.2 | 828.6 | 1.033× | **1.12×** | 233.3 | **183.7** | **-21.2%** | **0.65×** | EXCT |
| `nat_bike` | `q-fast-85` | 1202.5 | 1253.1 | 1.042× | 0.74× | 525.1 | **242.3** | **-53.9%** | **0.85×** | EXCT |
| `nat_bike` | `q-balanced-85` | 1338.6 | 1296.0 | **0.968×** | 0.72× | 531.3 | **253.6** | **-52.3%** | **0.89×** | EXCT |
| `diff_tavern` | `b-fast-1.0` | 1459.8 | 1452.7 | 0.995× | **1.23×** | 466.9 | **337.7** | **-27.7%** | **0.99×** | EXCT |
| `diff_tavern` | `q-fast-85` | 2446.7 | 2379.5 | **0.973×** | 0.75× | 976.8 | **474.2** | **-51.5%** | 1.39× | EXCT |
| `diff_tavern` | `q-balanced-85` | 2481.3 | 2487.3 | 1.002× | 0.72× | 984.2 | **484.3** | **-50.8%** | 1.42× | EXCT |
| `nat_arbeiterstadt` | `b-fast-1.0` | 1771.3 | 1731.3 | **0.977×** | **1.38×** | 586.8 | **450.3** | **-23.3%** | **1.06×** | EXCT |
| `nat_arbeiterstadt` | `b-balanced-1.0` | 1849.7 | 1860.0 | 1.006× | **1.29×** | 581.2 | **450.2** | **-22.5%** | **1.06×** | EXCT |
| `nat_arbeiterstadt` | `q-fast-85` | 5246.1 | 5289.0 | 1.008× | 0.45× | 1526.5 | **590.6** | **-61.3%** | 1.39× | EXCT |
| `nat_arbeiterstadt` | `q-balanced-85` | 5402.3 | 5547.4 | 1.027× | 0.43× | 1528.8 | **594.0** | **-61.1%** | 1.40× | EXCT |
| `diag_flowchart` | `q-balanced-85` | 1578.1 | 2045.8 | 1.296× | 0.14× | 469.5 | **332.8** | **-29.1%** | 2.44× | EXCT |

- **Anchor bit-identity vs `1f4b14c`:** **18/18 EXCT**.
- **Thread & dispatch identity (`1/4/8/16` threads + `JPXL_DISABLE_AVX2=1`):** **16/16 EXCT**.
- **Median paired peak RSS vs `cjxl -e 7` across photo anchors:** `b-fast` **`0.91×`**, `b-balanced` **`0.85×`**, `q-fast` **`0.98×`**, `q-balanced` **`0.99×`** (all four below `1.00× cjxl`, clearing the `<= 1.25×` memory bar with margin before Pass 5C even resolves `diag_flowchart`!).
