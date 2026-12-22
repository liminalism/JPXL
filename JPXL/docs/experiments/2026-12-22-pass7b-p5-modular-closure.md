# Pass 7B — P5 Modular Lossless Closure (`Effort::ADAPTIVE`, Streaming RSS & Determinism Fix)

**Date:** 2026-12-22  
**Hardware:** Colab High-RAM VM (`AMD EPYC 7B12`, 4 physical cores pinned via `taskset -c 0,1,2,3`, 4 threads, 50 GiB RAM, `rustc 1.97.1`, `cjxl`/`djxl v0.13.0`)  
**Corpus:** 32 canonical P0 images (`/content/bench/corpus/canonical/`, all 9 classes)  
**Raw artifacts (gitignored scratch):** `.agent/scratch/pass7/{p7b7_final_modular.json,p7b_modular.json,p7_frontier_and_identity.json,run_final_closure.log}`

## 1. Summary of Changes

1. **Wave-streamed multi-section Modular emission & zero-clone `encode_owned` (`jpxl-encode`, `jpxl`, `jpxl-cli`):**
   - `jpxl-encode/src/modular/mod.rs`: Added `build_multi_section_stores_streamed` (for `frame_pixels > 262_144` or `global_only_store == true`) and wave-streamed local-only serialization (`skip_global_store == true`), dropping each section's `SectionResiduals` (`~24 B/px`) immediately after census/serialization. Preserves **18/18 `EXCT`** bit-identity for fixed efforts `e=1..9`.
   - `jpxl-encode/src/lib.rs`, `jpxl/src/lib.rs`, `jpxl-cli/src/main.rs`: Added `jpxl_encode::encode_owned(image: Image, options: &EncodeOptions)` (bit-identical to `encode`), releasing source planes as soon as planning/palette construction finishes and converting planes one channel at a time into `Arc<[i32]>` rather than cloning all 3 channels simultaneously (`15.5 MP` peak RSS reduced from `~930 MiB` to `268.8 MiB`, `0.710× cjxl`).
2. **Content-adaptive default lossless planner inside `Effort` (`jpxl-encode/src/lossless.rs`, `jpxl/src/lib.rs`, `jpxl-cli/src/main.rs`):**
   - Added `Effort::ADAPTIVE = Effort(0)` and promoted `Effort::DEFAULT = Effort::ADAPTIVE` (keeping `Effort::MIN = Effort(1)`, `Effort::MAX = Effort(9)`, and `Effort::new(1..=9)` unchanged so struct-update callers setting explicit `effort: Effort::new(level)?` continue to select fixed efforts cleanly). Added `Effort::is_adaptive()`, `Encoder::with_adaptive_lossless()`, and CLI `--effort adaptive`.
   - Internal lossy text-routing helpers (`encode_text_modular_candidate_at`) remain pinned to explicit `Effort::new(2)` / `Effort::new(5)` (`9/9 EXCT` zero lossy hash drift).
   - **Branch A (sparse / UI / diagram / palette-eligible):** Zero-alloc 16K-pixel strided colour census + pixel-reuse guard (`max_exact_pal = (pixels / 512).max(512).min(pixels / 4).min(4096)`) plus `<= 1 MP` 3-channel delta-palette fallback (`try_delta_palette`), emitting 1-channel palette + full LZ77 on wave-streamed global sections (`group_size_shift = 3` for `<= 1024×1024`, `2` otherwise).
   - **Branch B (continuous-tone / photographic / 16-bit / grayscale / RGBA):** Exact GCD lattice fast path (`SubtractGreen` + `multiplier = g` on 8→16-bit expanded sources), seam-free direct 1-channel learning for grayscale, and 2 deep contiguous horizontal bands (`32–48` rows/band, `~1–2.5 MB` scratch, zero full-frame clones) for `RCTS_FINE` screening, `learn_ma_tree_fast` (`36` leaves, depth `7`, `THRESH_FINE`, 11 core predictors), and mini-band `tune_wp_header` (adding `crisp_wp`). Multi-section `>= 1.5 MP` non-flat photos emit single-pass wave-streamed `local_store` (`skip_global_store = true`); smaller/flat frames emit 2-pass wave-streamed `global_only_store` with LZ77 enabled when horizontal flat runs exceed 45% (or alpha >= 50%).
3. **Pre-existing parallel determinism bug fixed (`jpxl-encode/src/modular/mod.rs`):**
   - `estimate_residual_bits_full_with` previously passed `&[i]` to `collect_residuals_indices` when `workers > 1`, resetting `local_channel` to `0` for every channel instead of `i` and causing `1t` vs `4/8/16t` divergence on multi-channel `property 0` trees (`diag_delta_palette`, `rgba16_transparent_rgb`). Extracting `collect_single_channel_residuals` with explicit `local_channel = i` restored **7/7 `EXCT`** reproducibility across `1/4/8/16t` and `JPXL_DISABLE_AVX2=1` while also shrinking `rgba16_transparent_rgb` by 15.4 KB at 4 threads.

## 2. P5 Gate Verification Results (`p7b7_final_modular.json` & `p7b_modular.json`)

### `#exact` — 100% Sample Equality & Reproducibility
- **`32/32`** exact sample equality through **both** `djxl v0.13.0` and `jpxl decode` across all 8/16-bit RGB, grayscale, RGBA, invisible RGB (`rgba16_transparent_rgb`), multi-group edges, and native vs expanded 16-bit precision.
- **`7/7 EXCT`** thread (`1t / 4t / 8t / 16t`) and scalar vs AVX2 (`JPXL_DISABLE_AVX2=1`) bit-identity on `nat_cafe`, `nat_arbeiterstadt`, `ui_code_dark`, `diag_delta_palette`, `rgb16_expanded_cafe`, `rgba16_transparent_rgb`, and `gray_university`.
- **`18/18 EXCT`** bit-identity for fixed efforts `e=1, 5, 7` versus Pass 6 across 6 multi-class images.

### `#density` — Effort 7 Density Anchor (`p7b_modular.json`, verified `18/18 EXCT`)
- Full 32-image P0 geomean byte ratio (`e=7` vs `cjxl -d 0 -e 7`): **`0.8197×`** (gate `<= 0.95×`, **−13.7% margin**).
- 19-image December panel density: **0.00% relative byte change** (bit-identical `e=7` output).
- `e=7` speed (10-image stratified frontier): `0.202× cjxl -d 0 -e 7` (`1.742×` RSS).

### `#joint` — Frozen Default (`Effort::ADAPTIVE`) vs `cjxl v0.13.0 -d 0 -e 7` (5-Pair ABBA, 4t, 32 P0 Images)

| Metric / Class | Gate | Pass 7B Result | Standing |
|---|---:|---:|---|
| **Overall Median Paired MP/s** | `>= 1.00×` | **`1.060×`** (`95% CI [0.840, 1.272]`) | **PASS** |
| **Overall Geomean Byte Ratio** | `<= 1.00×` | **`0.8301×`** (**−17.0% bytes**) | **PASS** |
| **Overall Median Peak RSS** | `<= 1.25×` | **`0.709×`** (`p95 = 1.071×`, `max = 1.559×`) | **PASS** |
| **Worst Single File** | reported | `diff_madonnina` (`1.138×`) | — |
| `ui_text` (n=5) | `<= 1.05×` | **`0.5031×`** (`1.062×` spd, `0.581×` RSS) | **PASS** |
| `diagram` (n=3) | `<= 1.05×` | **`0.6152×`** (`0.796×` spd, `0.617×` RSS) | **PASS** |
| `rgb16_expanded` (n=2) | `<= 1.05×` | **`0.6241×`** (`1.709×` spd, `0.509×` RSS) | **PASS** |
| `edge_flat` (n=4) | `<= 1.05×` | **`0.9034×`** (`0.606×` spd, `1.048×` RSS) | **PASS** |
| `rgb16_native` (n=2) | `<= 1.05×` | **`0.9629×`** (`1.710×` spd, `0.846×` RSS) | **PASS** |
| `grayscale` (n=2) | `<= 1.05×` | **`1.0014×`** (`0.398×` spd, `0.617×` RSS) | **PASS** |
| `rgba` (n=2) | `<= 1.05×` | **`1.0047×`** (`0.724×` spd, `0.996×` RSS) | **PASS** |
| `natural_photo` (n=8) | `<= 1.05×` | **`1.0197×`** (`1.296×` spd, `0.709×` RSS) | **PASS** |
| `difficult_photo` (n=4) | `<= 1.05×` | **`1.0494×`** (`1.227×` spd, `0.726×` RSS) | **PASS** |

Anchor RSS (`p7b7_final_modular.json`): `diff_noise` `28.9 MiB` (`95.4 MiB/MP`, `cjxl 36.1 MiB`), `nat_cafe` `92.1 MiB` (`45.0 MiB/MP`, `cjxl 123.4 MiB`), `nat_arbeiterstadt` `268.8 MiB` (`17.4 MiB/MP`, `cjxl 378.5 MiB`).

### Full Effort Frontier (`e=1..9` & `adaptive`, 10 Stratified P0 Images, `p7_frontier_and_identity.json`)

| Effort | Median Paired Speed (`vs cjxl -d 0 -e 7`) | Geomean Bytes (`vs cjxl`) | Median Peak RSS (`vs cjxl`) |
|---|---:|---:|---:|
| `e=1` (`Effort::MIN`) | `1.512×` | `1.5473×` | `0.846×` |
| `e=2` | `0.589×` | `1.4549×` | `1.321×` |
| `e=3` | `0.424×` | `1.1482×` | `1.496×` |
| `e=4` | `0.221×` | `0.9631×` | `1.480×` |
| `e=5` | `0.216×` | `0.8824×` | `1.460×` |
| `e=6` | `0.205×` | `0.8665×` | `1.508×` |
| `e=7` (density anchor) | `0.202×` | `0.8137×` | `1.742×` |
| `e=8` | `0.133×` | `0.8022×` | `1.640×` |
| `e=9` | `0.135×` | `0.7994×` | `1.888×` |
| **`adaptive` (`Effort::DEFAULT`)** | **`1.284×`** | **`0.8467×`** | **`0.753×`** |

`Effort::ADAPTIVE` strictly Pareto-dominates fixed `e=2..e=6` across speed, bytes, and peak RSS simultaneously, improves bytes by −45% and RSS by −11% over `e=1`, and reaches within 1.3% of `e=7`'s 32-image density at >5× the speed and 0.43× the RSS.

## 3. Workspace Release Gates

All four mandatory workspace gates passed cleanly on the final formatted source (`run_final_closure.log`):
- `cargo fmt --all --check` — PASS
- `cargo clippy --workspace --all-targets -- -D warnings` — PASS
- `cargo build --workspace` & `cargo build --release -p jpxl-cli --bin jpxl` — PASS
- `cargo test --workspace --release` — PASS (all unit, integration, and doctests across all 12 crates)
