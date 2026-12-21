# Pass 4B: Modular Multi-Section LZ77 Gating, Cached SectionStore Reuse, and Full `e1..e9` Effort Frontier

**Date:** 2026-12-21  
**Baseline:** Pass 4A `ea4f80865190` (`jpxl_p4a` sha256 `3e46876c3f9951d2`)  
**Candidate:** Pass 4B (`jpxl_p4b` sha256 `0fe587168f3801a4`)  
**Host:** Colab High-RAM VM (`p4pass4`, 8 vCPU, pinned to 4 threads for ABBA & sweep; 1/4/8 threads for identity; true peak RSS via `os.wait4` `ru_maxrss`)  
**Oracle:** `cjxl -d 0 -e 7 --num_threads=4` and `djxl` exact pixel-roundtrip verification  
**Raw results:** `.agent/scratch/enc-p4/pass4b_results.json`

## Changes Tested (100% Exact Lossless)

1. **`any_local_lz77` short-circuit & early `global_store` skip (`JPXL/crates/jpxl-encode/src/modular/mod.rs`):**
   - `write_ans_stream_mode` now returns `Result<bool>` (`used_lz77`).
   - `build_multi_section_stores_cached` and `exact_multi_section_residual_bits` evaluate local sections first and pass `allow_lz77 = source.allow_lz77 && any_local_lz77` into `select_global_residual_tables`, eliminating redundant global 64-step LZ77 passes on continuous-tone photography where zero local sections benefit from LZ77.
   - `build_multi_section_stores_cached` skips Step 3 (`global_store` serialization) when `global_bits / 8 > local_bytes + local_bytes / 16 + 512`.
2. **Deterministic `lz77_worth_trying` pre-screen & `plain_bit_cap` early-abort (`modular/mod.rs`):**
   - On large streams (`events.len() > 8192`), always permits full LZ77 on low-entropy streams (`<= 2.5 bits/symbol`) or whenever `>= 1.5%` of stride-4 sampled positions exhibit an exact 4-symbol match at horizontal/vertical 2D offsets (`1, 2, 3, M, 2M, M-1, M+1`) or a stack-resident 4096-entry 4-tuple table; skips continuous-tone photographic noise in `< 0.3 ms`.
   - Applies `plain_bit_cap` census-based early-abort before full ANS emission on `!fast_lz77` streams too (with a conservative `+6.25% + 512 B` margin).
3. **Cached `SectionStore` reuse & Stage-B cheap pre-screen (`lossless.rs`, `lib.rs`):**
   - Added `plan_for_with_store` returning the winning Stage-C candidate's already serialized `SectionStore` (`build_best_sections`), eliminating the redundant final re-encode in `encode_codestream`.
   - Added a conservative `+4%` Stage-B cheap pre-screen (`estimate_residual_bits_sampled_with`) before paying for `weighted_challenger` or `squeeze` Stage-C exact pricing.

## 1. 20-Row P5 Matrix: Pass 4B vs Pass 4A vs `cjxl -d 0 -e 7` (4 threads, ABBA)

| Image | Effort | Pass 4A ms | Pass 4B ms | Speedup | `cjxl` ms | Pass 4A B | Pass 4B B | 4B/4A B | 4B/`cjxl` B | 4B RSS (MiB) | `djxl` Exact |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `nat_cafe` | `m-1` | 671.7 | 556.8 | 1.21× | 1493.4 | 3,357,160 | 3,357,160 | 1.0000 | 1.223 | 345.0 | OK |
| `nat_cafe` | `m-2` | 2187.9 | 1661.1 | 1.32× | 1493.4 | 3,237,085 | 3,237,085 | 1.0000 | 1.179 | 404.1 | OK |
| `nat_cafe` | `m-3` | 3607.4 | 3099.9 | 1.16× | 1493.4 | 3,155,650 | 3,155,650 | 1.0000 | 1.149 | 429.5 | OK |
| `nat_cafe` | `m-5` | 9780.2 | 4491.1 | **2.18×** | 1493.4 | 3,001,571 | 3,001,571 | 1.0000 | 1.093 | 403.3 | OK |
| `nat_cafe` | `m-7` | 10667.6 | 5083.6 | **2.10×** | 1493.4 | 2,804,951 | 2,804,951 | 1.0000 | 1.021 | 394.7 | OK |
| `nat_crowns` | `m-1` | 1382.8 | 1057.4 | 1.31× | 2928.3 | 6,995,525 | 6,995,525 | 1.0000 | 1.253 | 527.4 | OK |
| `nat_crowns` | `m-3` | 6336.3 | 5188.1 | 1.22× | 2928.3 | 6,230,838 | 6,230,838 | 1.0000 | 1.116 | 697.6 | OK |
| `nat_crowns` | `m-5` | 16258.8 | 7858.2 | **2.07×** | 2928.3 | 6,010,005 | 6,010,005 | 1.0000 | 1.076 | 607.0 | OK |
| `nat_crowns` | `m-7` | 18562.2 | 10653.7 | **1.74×** | 2928.3 | 5,735,316 | 5,735,316 | 1.0000 | 1.027 | 618.3 | OK |
| `nat_bike` | `m-1` | 1585.7 | 1293.1 | 1.23× | 2307.3 | 5,466,036 | 5,466,036 | 1.0000 | 1.347 | 598.3 | OK |
| `nat_bike` | `m-3` | 7637.6 | 7777.6 | 0.98× | 2307.3 | 5,093,328 | 5,093,328 | 1.0000 | 1.255 | 813.6 | OK |
| `nat_bike` | `m-5` | 16864.7 | 8734.9 | **1.93×** | 2307.3 | 4,783,363 | 4,783,363 | 1.0000 | 1.179 | 685.0 | OK |
| `nat_bike` | `m-7` | 18540.4 | 10535.9 | **1.76×** | 2307.3 | 4,308,236 | 4,308,236 | 1.0000 | 1.062 | 697.1 | OK |
| `ui_patches` | `m-1` | 519.1 | 508.9 | 1.02× | 456.9 | 430,284 | 430,284 | 1.0000 | 1.478 | 304.9 | OK |
| `ui_patches` | `m-3` | 2688.9 | 1604.6 | **1.68×** | 456.9 | 403,780 | 403,780 | 1.0000 | 1.387 | 336.5 | OK |
| `ui_patches` | `m-5` | 3400.1 | 2291.6 | **1.48×** | 456.9 | 358,586 | 358,586 | 1.0000 | 1.232 | 340.5 | OK |
| `ui_patches` | `m-7` | 4043.5 | 3015.5 | **1.34×** | 456.9 | 356,528 | 356,528 | 1.0000 | 1.224 | 360.6 | OK |
| `diag_flowchart` | `m-1` | 502.2 | 514.9 | 0.98× | 241.8 | 47,345 | 47,345 | 1.0000 | 1.659 | 297.0 | OK |
| `diag_flowchart` | `m-5` | 1971.9 | 2067.4 | 0.95× | 241.8 | 23,181 | 23,181 | 1.0000 | 0.812 | 335.0 | OK |
| `diag_flowchart` | `m-7` | 1705.0 | 1661.7 | 1.03× | 241.8 | 23,181 | 23,181 | 1.0000 | 0.812 | 354.7 | OK |

- **Exact density preservation:** **20/20 rows `1.0000×` identical byte counts** to Pass 4A.
- **Exact lossless roundtrip (`djxl`):** **92/92 verified** (all 20 matrix rows + 72 sweep spot-checks across 8-bit RGB, 8-bit greyscale, 8-bit RGBA, 16-bit RGB).
- **Thread & dispatch identity (`1t` vs `4t` vs `8t`):** **12/12 EXCT** (`nat_cafe`, `nat_bike`, `ui_patches`, `diag_flowchart` × `{m-1, m-5, m-7}`).

## 2. Full `e1..e9` Effort Frontier Across 24 Canonical P0 Images vs `cjxl -d 0 -e 7` (4 threads)

Geometric mean ratios vs `cjxl -d 0 -e 7` across 24 canonical P0 images (11 photographic/continuous-tone, 13 UI/diagram/edge/synthetic/16-bit/RGBA):

| Effort | All Bytes / `cjxl` | All Time / `cjxl` | Photo Bytes / `cjxl` | Photo Time / `cjxl` | Synthetic Bytes / `cjxl` | Synthetic Time / `cjxl` | Max RSS (MiB) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `e1` | 1.4924× | **0.77×** | 1.3603× | **0.51×** | 1.6143× | 1.08× | 616.8 |
| `e2` | 1.4501× | 2.10× | 1.2828× | 1.30× | 1.6086× | 3.14× | 722.1 |
| `e3` | 1.1008× | 3.07× | 1.1304× | 2.12× | 1.0763× | 4.20× | 882.9 |
| `e4` | 0.9026× | 5.01× | 1.1025× | 4.03× | 0.7621× | 6.04× | 677.6 |
| `e5` | **0.8643×** | 4.84× | 1.0852× | 3.99× | **0.7129×** | 5.70× | 690.7 |
| `e6` | 0.8534× | 4.85× | 1.0717× | 4.03× | 0.7039× | 5.66× | 677.5 |
| `e7` | **0.8212×** | 5.44× | **1.0372×** | 4.79× | **0.6740×** | 6.06× | 704.7 |
| `e8` | 0.8107× | 7.51× | 1.0222× | 7.03× | 0.6663× | 7.95× | 704.9 |
| `e9` | 0.8092× | 7.63× | 1.0207× | 6.96× | 0.6649× | 8.25× | 899.3 |

## 3. Default Effort Decision

**Decision: keep `Effort::DEFAULT = 1`**, and document `e5` (`0.864× cjxl` bytes, `-28.7%` on UI/diagrams) and `e7` (`0.821× cjxl` bytes, `1.037×` on photos, `-32.6%` on UI/diagrams) as the dense lossless options.

Rationale:
- `e1` is `0.77× cjxl -d 0 -e 7` wall time overall (`0.51×` on photos — ~2× faster than `cjxl`) with zero default latency regression.
- `e4..e7` strongly beat `cjxl -d 0 -e 7` on overall geometric-mean bytes (`0.821×–0.903×`), led by `-28.7%` to `-32.6%` wins on UI/diagrams/delta-palette (`ui_terminal_docs 0.260×`, `ui_code_dark 0.369×`, `diag_schematic 0.380×`, `ui_spreadsheet 0.389×`), but remain `4.8×–5.4×` slower than `cjxl` due to multi-context ANS/global-store builds and therefore should not replace the lean `e1` default until a sub-1.5× fast dense mode is built.
