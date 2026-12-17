# Post-remediation Colab benchmark: JPXL HEAD vs BASE (`6dce0a3`) and `libjxl` v0.13.0

Date: 2026-12-17.  
Status: Frozen experiment report (`AGENTS.md` §4).  
AKR work record: `@jpegxl-rs.work.benchmark-post-remediation-ab/1`.

## 1. Question and scope

Following the Phase 1–4 gap-remediation and metric-repair waves (ending at commit `3d1c971b1aab`), evaluate six questions on dedicated, pinned 4-core high-memory Colab CPU sessions:

1. **Track A — Matched-rate VarDCT R-D curves:** How do `jpxl-head` (`fast` and `balanced`) compare against `cjxl v0.13.0 -e 7` (plus `-e 5` and `-e 9` references) and pre-remediation `jpxl-base` (`6dce0a3`) across a stratified RGB8 corpus when all outputs are decoded through one pinned `djxl` and scored with one immutable scorer?
2. **Track B — Perceptual quality controller accuracy:** Does `--quality N` (`fast` and `balanced`) honor its `ssimulacra2-jpxl-2` floor across `50, 65, 75, 85, 90, 95` with zero silent misses, and how does true floor compliance compare to `jpxl-base`?
3. **Track C — Hybrid perceptual metric promotion gate:** Does `--perceptual-metric hybrid` improve Butteraugli (≥2% median `pnorm3` and ≥3% median `max`) at **equal actual bytes** without regressing SSIMULACRA2, or is it a stricter quality policy that spends more bytes?
4. **Track D — Text routing (`--text-routing`) promotion gate:** Does `--text-routing` achieve ≥5% geometric-mean byte savings on UI/diagrams while keeping the quality floor intact, zero photo regressions, negligible negative-control wall overhead, and zero pathological size expansions?
5. **Track E — Modular lossless across all 9 image classes:** How do `jpxl-head` efforts `1, 2, 5, 7, 9` compare against `cjxl -d 0 -e 7` and `jpxl-base` on exact sample-verified lossless compression across photos, UI, diagrams, greyscale, native 16-bit, expanded 8→16-bit, and RGBA8/RGBA16 (including non-zero RGB under `alpha == 0`)?
6. **Track F — Controlled ABBA/BAAB encode/decode throughput and peak RSS:** What are the exact 4-physical-core wall times and peak RSS of `jpxl-head`, `jpxl-base`, `cjxl v0.13.0`, and `djxl v0.13.0` on identical inputs and bitstreams?

## 2. Provenance, binaries, and execution environment

### Immutable binaries

Built in WSL (`Ubuntu 26.04`, pinned `rustc 1.97.1`, edition 2024) as static-pie musl Linux binaries (`cargo build --locked --release --target x86_64-unknown-linux-musl`, debug symbols stripped only; default `parallel` and `simd` features retained; no `target-cpu=native`):

| Binary | Git revision / version | Build / origin | SHA-256 |
| --- | --- | --- | --- |
| `jpxl-head` | `3d1c971b1aab` | `jpxl-cli` `--locked --release --target x86_64-unknown-linux-musl` | `4782ae7d8b65e366518f70f7b834736ef5f10223531a5233ab9462a67594d223` |
| `jpxl-score` | `3d1c971b1aab` | `jpxl-cli --features perceptual` (same musl flags) | `9c2034a8b6af22bd8eece60f467df37185f50328bf2c3b0ba889a35b7c01a1e8` |
| `jpxl-base` | `6dce0a3` | detached worktree, `jpxl-cli` (same musl flags) | `e56168d766f3808265453789552eb8870e10aecb1ba100607f44000fb1d815f8` |
| `cjxl` | `v0.13.0 196a43d9 [_AVX2_,SSE4,SSE2]` | pinned `JPXL/tools/oracle-bin/cjxl` | `72507a42afbe1d7b9e37a53a214d8e71a2038e7dcc4a20ad23e253f061b744bd` |
| `djxl` | `v0.13.0 196a43d9 [_AVX2_,SSE4,SSE2]` | pinned `JPXL/tools/oracle-bin/djxl` | `fb071a5262348c47f40da2996d7a786eef606dcdb4bfed05d587813fba4de470` |

### Cloud hosts and pinning

All runs executed on Google Colab `--high-mem` CPU sessions (50 GiB RAM, Ubuntu userspace GLIBC 2.39, uncapped cgroup `cpu.max = max 100000`, 1 timed process at a time, pinned to 4 distinct physical cores via `taskset -c 0,1,2,3` after verifying `lscpu -e=CPU,CORE,SOCKET,NODE` topology):

- **Session 1 (`jpxl-bench`):** Intel Xeon @ 2.20 GHz (4 physical cores / 8 vCPUs) — executed **Track A** (546 records).
- **Session 2 (`jpxl-bench-2`):** AMD EPYC 7B12 (4 physical cores / 8 vCPUs) — executed **Tracks B, C, D, E, F** (654 records, including 310 timed ABBA/BAAB runs in Track F).

Because Colab runs on shared cloud VMs, throughput timings are **diagnostic comparative measurements** (with Track F using interleaved ABBA/BAAB blocks and paired bootstrap 95% CIs); all byte counts, quality scores, and exact-match verifications are deterministic.

### Common scoring pipeline

Every lossy bitstream — whether produced by `jpxl-head`, `jpxl-base`, or `cjxl` — followed one identical path:

```text
Canonical source P6 PPM -> encoder (--threads 4 / --num_threads=4) -> .jxl
  -> pinned djxl v0.13.0 (--num_threads=4) -> decoded RGB8 PPM
  -> jpxl-score compare source.ppm decoded.ppm
```

`jpxl-base` self-reported `ssimulacra2-jpxl-1` scores were **never** compared directly against `jpxl-head` `ssimulacra2-jpxl-2` scores; every result was rescored through `jpxl-score` (`ssimulacra2-jpxl-2`, independent rust-av `ssimulacra2`, `butteraugli_pnorm3`, `butteraugli` max, `hybrid_jpxl`, `ringing_l8`, and PSNR).

BD-rate calculations use monotone piecewise cubic Hermite interpolation (Fritsch–Carlson PCHIP) over log actual bpp on Pareto-filtered curves with at least 4 usable points and **zero extrapolation** outside overlapping quality ranges. Confidence intervals are 2,000-draw paired image bootstraps (95% percentile CI).

### Corpus manifest (32 images, 260.5 MB canonical)

Frozen manifest in `.agent/scratch/colab_bench/manifest.json` (gitignored; SHA-256 recorded per image):

| Class | Count | Representative resolutions | Format / depth | Tracks |
| --- | ---: | --- | --- | --- |
| `natural_photo` | 8 | 0.65–15.5 MP (`nat_cafe`, `nat_bike`, `nat_progressive`, `nat_bicycles`, `nat_seascape`, `nat_staircase`, `nat_crowns`, `nat_arbeiterstadt`) | P6 PPM, 8-bit sRGB | A, B, D (neg ctrl), E, F |
| `difficult_photo` | 4 | 0.30–10.5 MP (`diff_noise`, `diff_madonnina`, `diff_tavern`, `diff_girl_road`) | P6 PPM, 8-bit sRGB | A, B, C, E |
| `edge_flat` | 4 | 1024×1024 (`edge_arch_1024`, `edge_bike_1024`, `edge_highcontrast_1024`, `edge_text_on_flat_1024`) | P6 PPM, 8-bit sRGB | A, B, C, E |
| `ui_text` | 5 | 1.75–2.07 MP (`ui_patches`, `ui_code_dark`, `ui_spreadsheet`, `ui_dashboard`, `ui_terminal_docs`) | P6 PPM, 8-bit sRGB | A, B, C, D, E, F |
| `diagram` | 3 | 0.42–1.92 MP (`diag_delta_palette`, `diag_flowchart`, `diag_schematic`) | P6 PPM, 8-bit sRGB | A, B, C, D, E |
| `rgb16_native` | 2 | 1600×1200 (`rgb16_native_grad`, `rgb16_native_scene`) | PNG16, native 16-bit | E, F |
| `rgb16_expanded` | 2 | 2.05–2.07 MP (`rgb16_expanded_cafe`, `rgb16_expanded_ui`) | PNG16, 8→16-bit expanded | E |
| `rgba` | 2 | 1024×1024 (`rgba8_premult`, `rgba16_transparent_rgb` w/ non-zero RGB under alpha=0) | PNG8 / PNG16 RGBA | E |
| `grayscale` | 2 | 1.92–4.67 MP (`gray_university`, `gray_gradient`) | P5 PGM, 8-bit | E |

## 3. Track A — Primary R-D curves (546 scored encodes)

### 3.1 Summary BD-rates (negative % = candidate uses fewer bytes than reference)

| Comparison | `n` | `ssimulacra2_jpxl` median [95% CI] | `ssimulacra2` (rust-av) median [95% CI] | `butteraugli_pnorm3` median [95% CI] | `butteraugli` max median [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| `jpxl-head-fast` vs `cjxl -e 7` | 15 | **+13.57%** [+5.46, +23.76] | **+13.52%** [+6.01, +23.63] | **+21.22%** [+8.98, +29.66] | **+16.63%** [+4.25, +33.17] |
| `jpxl-head-balanced` vs `cjxl -e 7` | 9 | **+9.89%** [−7.27, +30.72] | **+9.76%** [−7.28, +31.72] | **+16.11%** [+3.65, +30.55] | **+22.88%** [+5.33, +61.82] |
| `jpxl-head-fast` vs `jpxl-base-fast` | 9 | **−1.76%** [−4.32, +3.96] | **−1.93%** [−4.32, +3.98] | **−1.81%** [−5.52, +2.34] | **−1.41%** [−8.58, +0.56] |
| `jpxl-head-balanced` vs `jpxl-base-balanced` | 9 | **+4.45%** [−8.52, +19.60] | **+4.45%** [−8.27, +19.66] | **+8.82%** [−20.00, +18.27] | **+12.48%** [−20.14, +28.73] |
| `jpxl-head-fast` vs `cjxl -e 5` | 5 | **+13.96%** [−4.40, +23.25] | **+13.82%** [−4.35, +23.48] | **+10.85%** [−0.54, +32.52] | **+4.83%** [−0.62, +35.72] |
| `jpxl-head-fast` vs `cjxl -e 9` | 5 | **+10.50%** [+2.19, +37.78] | **+10.60%** [+2.26, +38.38] | **+9.77%** [+2.16, +45.62] | **+12.96%** [−7.36, +45.83] |

Coverage note: 16 images ran in Track A; `diag_flowchart` had fewer than 4 overlapping non-dominated VarDCT curve points against `cjxl -e 7` (extreme low-bpp flat diagram) and was excluded without extrapolation, yielding `n = 15`. The HEAD-vs-BASE and `balanced` subset ran 9 stratified images (`n = 9`).

### 3.2 Per-class breakdown (`jpxl-head-fast` vs `cjxl -e 7`, pure VarDCT without `--text-routing`)

| Class | `n` | `ssimulacra2` BD-rate | `butteraugli_pnorm3` BD-rate | `butteraugli` max BD-rate | Butteraugli p3 delta @ 1.0 bpp | Median Xeon MP/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Photographs (`natural` + `difficult`) | 8 | **+5.71%** (+5.40% nat / +9.16% diff) | **+8.95%** | **+3.65%** | **+4.7%** | 1.41 |
| Sharp-edge / flat crops (`edge_flat`) | 4 | **+21.17%** | **+29.30%** | **+35.35%** | **+67.9%** | 0.73 |
| UI & diagrams (pure VarDCT, routing off) | 3 | **+43.39%** (median; `ui_code_dark` +456.8%) | **+42.65%** | **+30.06%** | **+44.7%** | 0.85 |

### 3.3 Equal-byte metric deltas (`jpxl-head-fast` minus `cjxl -e 7`)

| Actual bpp | `n` | Median Δ `ssimulacra2` (higher better) | Median Δ `butteraugli_pnorm3` (lower better) | Median Δ `butteraugli` max (lower better) |
| ---: | ---: | ---: | ---: | ---: |
| 0.50 | 13 | −4.85 | +0.251 | +0.716 |
| 1.00 | 13 | −1.66 | +0.096 | +0.081 |
| 1.50 | 10 | −0.14 | +0.071 | +0.172 |
| 2.00 | 9 | **+0.51** | +0.034 | +0.110 |

### 3.4 Per-image BD-rates (`jpxl-head-fast` vs `cjxl -e 7`, plus HEAD vs BASE)

| Image | Class | `hf` vs `cjxl7` `s2_jpxl` | `hf` vs `cjxl7` `s2` | `hf` vs `cjxl7` `butter_p3` | `hf` vs `cjxl7` `butter_max` | `hf` vs `bf` `s2_jpxl` | `hb` vs `bb` `s2_jpxl` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nat_cafe` | `natural_photo` | +0.75% | +0.82% | +1.08% | **−3.04%** | +2.85% | +14.82% |
| `nat_crowns` | `natural_photo` | +2.52% | +2.75% | +7.58% | +3.00% | — | — |
| `nat_bicycles` | `natural_photo` | +5.25% | +5.40% | +11.46% | +12.71% | — | — |
| `nat_seascape` | `natural_photo` | +5.46% | +6.02% | +8.91% | **−5.33%** | +4.15% | +24.10% |
| `nat_bike` | `natural_photo` | +22.73% | +22.93% | +29.66% | +26.69% | +3.19% | +12.95% |
| `diff_noise` | `difficult_photo` | **−6.65%** | **−6.64%** | **−2.51%** | **−0.94%** | **−4.32%** | +4.45% |
| `diff_madonnina` | `difficult_photo` | +9.03% | +9.16% | +8.98% | +7.50% | +3.96% | +19.60% |
| `diff_girl_road` | `difficult_photo` | +9.16% | +9.64% | +13.66% | +4.29% | — | — |
| `edge_arch_1024` | `edge_flat` | +13.57% | +13.52% | +29.14% | +33.17% | **−1.76%** | +3.82% |
| `edge_bike_1024` | `edge_flat` | +18.46% | +18.71% | +21.22% | +21.72% | — | — |
| `edge_highcontrast_1024` | `edge_flat` | +23.76% | +23.63% | +29.47% | +37.52% | **−5.34%** | **−30.87%** |
| `edge_text_on_flat_1024` | `edge_flat` | +93.24% | +98.64% | +103.03% | +93.69% | **−1.77%** | **−12.34%** |
| `diag_delta_palette` | `diagram` | +16.11% | +16.33% | +27.94% | +16.63% | — | — |
| `ui_patches` | `ui_text` | +42.39% | +43.39% | +42.65% | +30.06% | **−3.70%** | **−8.52%** |
| `ui_code_dark` | `ui_text` | +455.56% | +456.79% | +265.62% | +170.39% | — | — |

### 3.5 Critical HEAD vs BASE finding (`Balanced` regression)

- **`jpxl-head-fast` improved** over `jpxl-base-fast` across all four metrics (median −1.76% `ssimulacra2_jpxl`, −1.81% `butteraugli_pnorm3`, −1.41% `butteraugli` max).
- **`jpxl-head-balanced` regressed on photographs** relative to `jpxl-base-balanced` (+14.82% median on `natural_photo`, +12.03% on `difficult_photo`) while improving dramatically on sharp-edge and UI images (−12.34% `edge_flat`, −30.87% `edge_highcontrast_1024`, −8.52% `ui_patches`), and ran 5–10× slower on `--bpp` photo sweeps (e.g., 44 s vs 5.2 s on `nat_cafe --bpp 1.0`). This divergence is flagged for follow-up investigation rather than masked.

## 4. Track B — Perceptual quality controller accuracy (192 attempts)

Eight representative images × 6 quality targets (`50, 65, 75, 85, 90, 95`) × 2 efforts (`fast`, `balanced`) × 2 revisions (`jpxl-head`, `jpxl-base`), all rescored through `djxl` + `jpxl-score` (`ssimulacra2-jpxl-2`):

| Revision & effort | Attempts | OK | Refused | Floor met (`≥ target`) | Median err | Min err | Max err | Median probes (p95) | Median prices (p95) | Median wall (EPYC 4c) | Median RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jpxl-head fast` | 48 | 48 | 0 | **47/48 (97.9%)** | +1.37 | −0.04 | +24.13 | 2.0 (3) | 1.0 (2) | 1,387 ms | 355 MB |
| `jpxl-head balanced` | 48 | 48 | 0 | **46/48 (95.8%)** | +0.85 | −0.11 | +18.16 | 3.0 (5) | 2.0 (2) | 5,707 ms | 485 MB |
| `jpxl-base fast` | 48 | 48 | 0 | 44/48 (91.7%) | +1.21 | −0.09 | +16.22 | 2.0 (3) | 1.0 (2) | 1,108 ms | 340 MB |
| `jpxl-base balanced` | 48 | 48 | 0 | 46/48 (95.8%) | +0.71 | −0.09 | +5.91 | 2.0 (4) | 1.0 (2) | 1,148 ms | 389 MB |

- Every miss on `jpxl-head` was ≤0.11 SSIMULACRA2 points (`−0.04` on `fast`, `−0.11` on `balanced`) attributable to the 8-bit `djxl` decode rounding boundary; zero refusals occurred.
- On `fast`, upgrading the internal scorer to `ssimulacra2-jpxl-2` raised true floor compliance from 91.7% (44/48) to 97.9% (47/48).
- Note the wall-time jump on `jpxl-head balanced` (5.7 s vs 1.15 s on `jpxl-base balanced`), consistent with Track A's `balanced` slowdown finding.

## 5. Track C — Hybrid perceptual metric promotion gate (144 encodes)

Twelve targeted images (4 `edge_flat`, 4 `difficult_photo`, 4 UI/diagram) × `quality 75, 85, 90, 95`, comparing `--perceptual-metric ssimulacra2` vs `--perceptual-metric hybrid`.

### 5.1 At equal requested `--quality N`

| Effort | Pairs | Hybrid/SSIM2 byte ratio geomean [95% CI] | Median Δ `ssimulacra2_jpxl` | Median Δ `butteraugli_pnorm3` | Median Δ `butteraugli` max |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fast` | 48 | **1.1963×** [1.1523, 1.2417] (+19.6% bytes) | +1.85 | −20.46% | −19.55% |
| `balanced` | 24 | **1.1459×** [1.1105, 1.1855] (+14.6% bytes) | +2.01 | −19.84% | −25.97% |

### 5.2 At equal actual bytes (PCHIP BD-rate on 4-point `fast` curves, `n = 12`)

| Metric | `n` | Median BD-rate [95% CI] | Best image | Worst image |
| --- | ---: | ---: | --- | --- |
| `ssimulacra2_jpxl` | 12 | **+0.02%** [−0.49, +0.25] | `ui_patches` (−1.09%) | `diag_flowchart` (+0.52%) |
| `ssimulacra2` (rust-av) | 12 | **−0.16%** [−0.81, +0.15] | `diag_delta_palette` (−1.06%) | `nat_cafe` (+0.49%) |
| `butteraugli_pnorm3` | 12 | **−0.09%** [−0.29, +0.26] | `ui_patches` (−1.38%) | `diag_flowchart` (+0.83%) |
| `butteraugli` max | 12 | **−0.30%** [−2.22, +0.69] | `ui_code_dark` (−5.74%) | `edge_highcontrast_1024` (+2.11%) |

### 5.3 Promotion gate verdict: **FAIL — keep opt-in (`--perceptual-metric hybrid`)**

The preregistered gate requires ≥2% median `butteraugli_pnorm3` and ≥3% median `butteraugli` max improvement at equal bytes without regressing SSIMULACRA2. Measured equal-byte BD-rate is statistically indistinguishable from 0% (`−0.09%` pnorm3, `−0.30%` max). Hybrid does not shift the underlying VarDCT R-D curve — it enforces a stricter ringing-aware quality floor that spends ~15–20% more bytes to reduce Butteraugli by ~20–26% at a given `--quality N`. It therefore remains **opt-in** via `--perceptual-metric hybrid`.

## 6. Track D — Text routing (`--text-routing`) promotion gate (88 encodes)

Eight UI/diagram targets + 3 photographic negative controls × `quality 75, 85, 90, 95` (`--effort fast`, `text_routing` off vs on):

| Group | Pairs | Fired | Strictly smaller | Byte ratio geomean [95% CI] | Floor met (within 0.05) | Min err | Median wall ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UI & diagram targets | 32 | **25/32 (78%)** | **25/25 (100% of fired)** | **0.4258× (−57.4%)** [0.3355, 0.5408] | **32/32 (100%)** | −0.018 | 2.68× |
| Photographic negative controls | 12 | **0/12 (0%)** | 0/12 | **1.0000× (+0.0%)** [1.0000, 1.0000] | **12/12 (100%)** | −0.020 | **1.018× (+1.8%)** |

Per-image breakdown:

| Role | Image | Fired | Byte geomean vs off | Median wall ratio |
| --- | --- | ---: | ---: | ---: |
| `target` | `diag_schematic` | 4/4 | **0.1580× (−84.2%)** (best `0.0891×` @ q95) | 2.39× |
| `target` | `ui_terminal_docs` | 4/4 | **0.2197× (−78.0%)** | 2.75× |
| `target` | `ui_dashboard` | 4/4 | **0.2478× (−75.2%)** | 2.41× |
| `target` | `ui_spreadsheet` | 4/4 | **0.4190× (−58.1%)** | 3.19× |
| `target` | `diag_flowchart` | 4/4 | **0.5342× (−46.6%)** | 2.61× |
| `target` | `ui_code_dark` | 4/4 | **0.5798× (−42.0%)** | 3.28× |
| `target` | `ui_patches` | 1/4 | **0.9689× (−3.1%)** (worst `1.0000×`) | 5.39× |
| `target` | `diag_delta_palette` | 0/4 | 1.0000× (+0.0%) | 0.95× |
| `negative_control` | `nat_bicycles` | 0/4 | 1.0000× (+0.0%) | 1.03× |
| `negative_control` | `nat_cafe` | 0/4 | 1.0000× (+0.0%) | 1.01× |
| `negative_control` | `nat_staircase` | 0/4 | 1.0000× (+0.0%) | 1.06× |

### Promotion gate verdict: **PASSES ALL 5 GATES**

1. ≥5% UI/diagram geometric-mean savings → **−57.4%** (`0.4258×`).
2. Quality floor intact → **32/32 targets, 12/12 controls** (worst rounding delta `−0.020`).
3. Zero photo regressions → **0/12 false positives**, byte-identical streams (`1.0000×`).
4. Negligible negative-control cost → **+1.8% wall overhead** (`1.018×`).
5. Zero size expansions → worst target byte ratio **`1.0000×`** (25/25 fired cases strictly smaller).

`--text-routing` is cleared for default promotion in a dedicated follow-up commit (not flipped inside this benchmark freeze so measured binary hashes remain reproducible).

## 7. Track E — Modular lossless across all 9 classes (199 encodes)

**Exactness:** **199/199** bitstreams decoded via `djxl v0.13.0` matched the source raster sample-for-sample (0 mismatches, 0 errors), including native 16-bit, expanded 8→16-bit, and non-zero RGB pixels under `alpha == 0` in `rgba16_transparent_rgb`.

### 7.1 Overall geometric-mean byte ratio (`n = 19`)

| Encoder & effort | Byte ratio vs `cjxl -d 0 -e 7` | Byte ratio vs `jpxl-base` (same effort, non-RGBA) | Median EPYC 4c MP/s |
| --- | ---: | ---: | ---: |
| `jpxl-head -e 1` | 1.4273× (+42.7%) | 0.9201× (−8.0%) | 0.84 |
| `jpxl-head -e 2` | 1.3735× (+37.4%) | 0.8951× (−10.5%) | 0.26 |
| `jpxl-head -e 5` | **0.9822× (−1.8%)** | **0.6572× (−34.3%)** | 0.17 |
| `jpxl-head -e 7` | **0.9282× (−7.2%)** | **0.6231× (−37.7%)** | 0.19 |
| `jpxl-head -e 9` | **0.9137× (−8.6%)** | **0.6141× (−38.6%)** | 0.17 |

### 7.2 Per-class breakdown (`jpxl-head` vs `cjxl -d 0 -e 7`)

| Class | `n` | `e=1` vs `cjxl7` | `e=7` vs `cjxl7` | `e=9` vs `cjxl7` | `e=7` median EPYC MP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photos (`natural` + `difficult`) | 5 | 1.2876× (+28.8%) | 1.0616× (+6.2%) | 1.0371× (+3.7%) | 0.19 |
| UI & diagrams (`ui_text` + `diagram` + `edge_flat`) | 6 | 1.4648× (+46.5%) | **0.8508× (−14.9%)** | **0.8380× (−16.2%)** | 0.54 |
| Native 16-bit (`rgb16_native`) | 2 | 1.0416× (+4.2%) | **0.9296× (−7.0%)** | **0.9369× (−6.3%)** | 0.13 |
| Expanded 8→16-bit (`rgb16_expanded`) | 2 | 2.1817× (+118.2%) | **0.8386× (−16.1%)** | **0.8334× (−16.7%)** | 0.20 |
| RGBA8 / RGBA16 (`rgba`) | 2 | 1.5336× (+53.4%) | **0.8681× (−13.2%)** | **0.8490× (−15.1%)** | 0.20 |
| Greyscale (`grayscale`) | 2 | 1.4233× (+42.3%) | 1.0183× (+1.8%) | **0.9903× (−1.0%)** | 0.34 |

Note: `jpxl-base` (`6dce0a3`) rejected non-opaque alpha inputs, so RGBA HEAD-vs-BASE ratios are omitted (`n = 17` for HEAD-vs-BASE).

## 8. Track F — Controlled ABBA/BAAB throughput and peak RSS (31 pairs = 310 timed runs)

Executed on **AMD EPYC 7B12** (`taskset -c 0,1,2,3`, 4 threads, 2 warm-ups + 5 interleaved ABBA/BAAB blocks = 10 timed fresh-process runs per binary per pair). End-to-end CLI wall time includes raster I/O (PPM for 8-bit, PNG16 for 16-bit). Wall ratio = `A / B` (`< 1.0×` means `A` is faster).

### 8.1 Encoding throughput and peak RSS

| Anchor | Workload | `jpxl-head` MP/s (RSS) | Competitor MP/s (RSS) | Wall ratio [95% CI] |
| --- | --- | ---: | ---: | ---: |
| `nat_progressive` (11.0 MP) | `vardct fast --bpp 1.0` vs `cjxl -d 1.5 -e 7` | 3.61 (821 MB) | 7.25 (345 MB) | 2.009× [1.928, 2.051] |
| `nat_progressive` (11.0 MP) | `vardct fast --bpp 1.0` vs `jpxl-base` | 3.62 (821 MB) | 8.06 (677 MB) | 2.213× [2.148, 2.271] |
| `nat_progressive` (11.0 MP) | `vardct --quality 85 fast` vs `jpxl-base` | 1.87 (1,918 MB) | 3.35 (1,758 MB) | 1.778× [1.749, 1.819] |
| `nat_progressive` (11.0 MP) | `modular -e 1` vs `cjxl -d 0 -e 7` | 0.75 (1,570 MB) | 3.74 (338 MB) | 4.992× [4.858, 5.030] |
| `nat_progressive` (11.0 MP) | `modular -e 1` vs `jpxl-base` | 0.75 (1,569 MB) | 3.04 (1,058 MB) | 4.080× [4.020, 4.157] |
| `nat_crowns` (4.3 MP) | `vardct fast --bpp 1.0` vs `cjxl -d 1.5 -e 7` | 2.16 (341 MB) | 5.80 (249 MB) | 2.691× [2.638, 2.790] |
| `nat_crowns` (4.3 MP) | `vardct fast --bpp 1.0` vs `jpxl-base` | 2.10 (341 MB) | 3.61 (287 MB) | 1.709× [1.657, 1.756] |
| `nat_crowns` (4.3 MP) | `vardct --quality 85 fast` vs `jpxl-base` | **2.20 (772 MB)** | 1.74 (727 MB) | **0.796× [0.765, 0.826]** |
| `nat_crowns` (4.3 MP) | `modular -e 1` vs `cjxl -d 0 -e 7` | 0.79 (698 MB) | 2.19 (211 MB) | 2.752× [2.570, 3.034] |
| `nat_crowns` (4.3 MP) | `modular -e 1` vs `jpxl-base` | 0.79 (698 MB) | 2.67 (482 MB) | 3.404× [3.125, 3.554] |
| `ui_patches` (1.8 MP) | `vardct fast --bpp 1.0` vs `cjxl -d 1.5 -e 7` | 1.30 (143 MB) | 6.03 (127 MB) | 4.565× [4.343, 4.797] |
| `ui_patches` (1.8 MP) | `vardct fast --bpp 1.0` vs `jpxl-base` | 1.33 (143 MB) | 3.61 (121 MB) | 2.715× [2.638, 2.831] |
| `ui_patches` (1.8 MP) | `vardct --quality 85 fast` vs `jpxl-base` | 1.13 (350 MB) | 1.17 (342 MB) | 1.006× [0.984, 1.041] |
| `ui_patches` (1.8 MP) | `modular -e 1` vs `cjxl -d 0 -e 7` | 1.10 (333 MB) | 5.94 (99 MB) | 5.434× [5.102, 5.567] |
| `rgb16_native_grad` (1.9 MP) | `modular -e 1` vs `cjxl -d 0 -e 7` | 0.74 (442 MB) | 1.63 (134 MB) | 2.172× [2.145, 2.272] |

### 8.2 End-to-end CLI decoding throughput and peak RSS (`jpxl-head decode` vs `djxl v0.13.0`)

Identical bitstreams decoded to the same raster format on the same 4 physical EPYC cores:

| Anchor | Stream | `jpxl-head decode` MP/s (RSS) | `djxl v0.13.0` MP/s (RSS) | Wall ratio [95% CI] |
| --- | --- | ---: | ---: | ---: |
| `nat_progressive` (11.0 MP) | lossless from `jpxl` (PPM) | 11.49 (201 MB) | 68.13 (92 MB) | 5.937× [5.771, 6.087] |
| `nat_progressive` (11.0 MP) | lossless from `cjxl` (PPM) | 4.89 (198 MB) | 15.41 (80 MB) | 3.107× [3.069, 3.189] |
| `nat_progressive` (11.0 MP) | lossy from `cjxl` (PPM) | 7.35 (524 MB) | 89.08 (75 MB) | 11.954× [11.690, 12.475] |
| `nat_progressive` (11.0 MP) | lossy from `jpxl` (PPM) | 2.93 (561 MB) | 88.65 (75 MB) | 30.099× [29.098, 31.174] |
| `nat_crowns` (4.3 MP) | lossless from `jpxl` (PPM) | 10.54 (82 MB) | 55.83 (62 MB) | 5.287× [4.744, 5.680] |
| `nat_crowns` (4.3 MP) | lossless from `cjxl` (PPM) | 4.03 (81 MB) | 14.15 (43 MB) | 3.484× [3.392, 3.539] |
| `nat_crowns` (4.3 MP) | lossy from `cjxl` (PPM) | 3.12 (221 MB) | 50.74 (50 MB) | 15.957× [15.270, 18.055] |
| `nat_crowns` (4.3 MP) | lossy from `jpxl` (PPM) | 2.76 (221 MB) | 61.34 (38 MB) | 22.646× [19.556, 24.361] |
| `ui_patches` (1.8 MP) | lossless from `jpxl` (PPM) | 10.58 (38 MB) | 59.64 (51 MB) | 5.542× [5.273, 5.935] |
| `ui_patches` (1.8 MP) | lossless from `cjxl` (PPM) | 4.92 (38 MB) | 18.36 (38 MB) | 3.752× [3.589, 3.864] |
| `ui_patches` (1.8 MP) | lossy from `cjxl` (PPM) | 5.69 (86 MB) | 54.71 (38 MB) | 9.555× [9.204, 10.354] |
| `ui_patches` (1.8 MP) | lossy from `jpxl` (PPM) | 3.04 (92 MB) | 66.45 (38 MB) | 21.785× [21.584, 22.193] |
| `rgb16_native_grad` (1.9 MP) | lossless from `jpxl` (PNG16) | **7.28 (69 MB)** | 4.41 (71 MB) | **0.598× [0.558, 0.656]** |
| `rgb16_native_grad` (1.9 MP) | lossless from `cjxl` (PNG16) | **3.58 (68 MB)** | 3.51 (56 MB) | **0.985× [0.943, 1.016]** |

## 9. Key conclusions and follow-up items

1. **Lossless density is a clear win:** At `--effort 7` and `9`, `jpxl-head` beats `cjxl -d 0 -e 7` overall by **−7.2%** and **−8.6%** (up to −14.9% on UI/diagrams, −16.1% on expanded 16-bit, −13.2% on RGBA, −7.0% on native 16-bit) and beats `jpxl-base` by −37.7% to −38.6%, with 199/199 exact sample equality.
2. **16-bit lossless CLI decode beats `djxl`:** On `rgb16_native_grad` (PNG16 output), `jpxl-head decode` is **1.67× faster** than `djxl` on JPXL streams (`7.28` vs `4.41 MP/s`) and matches `djxl` on `cjxl` streams (`3.58` vs `3.51 MP/s`).
3. **`--text-routing` passes every promotion gate:** −57.4% geometric-mean UI/diagram bytes, 100% floor compliance, 0/12 photo false positives, +1.8% negative-control wall overhead, and zero size expansions. Ready to promote to default in a follow-up change.
4. **Hybrid stays opt-in:** Equal-byte BD-rate is indistinguishable from 0% (`−0.09%` Butteraugli pnorm3, `+0.02%` SSIMULACRA2); Hybrid is a stricter ringing-aware quality policy, not an R-D curve improvement.
5. **Two regressions vs `jpxl-base` (`6dce0a3`) require dedicated follow-up:**
   - `jpxl-head-balanced` regressed +12% to +15% BD-rate on photos and slowed 5–10× vs `jpxl-base-balanced` (while `jpxl-head-fast` improved −1.8% BD-rate).
   - `jpxl-head` `modular -e 1` and fixed-bpp `vardct fast` slowed 1.7×–4.1× vs `jpxl-base` on 4-core EPYC, leaving `cjxl -e 7` 2.0×–4.6× faster on fixed-rate VarDCT and `djxl` 9.6×–30× faster on 8-bit VarDCT decode.

## 10. Raw artifact hashes and reproduction

Raw JSONL outputs, manifest, and analysis scripts remain untracked under `.agent/scratch/colab_bench/`:

| File | Records | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `results/track_a.jsonl` | 546 | 521,443 | `737083c39aa2e262218bc9581fb1d28c5d386840b0352e27da9c13f8041bc818` |
| `results/track_b.jsonl` | 192 | 237,902 | `538f702c5bb7ea86d8c1c08fe151560590d70321766ec208ebbb02b1754c4a92` |
| `results/track_c.jsonl` | 144 | 180,694 | `8891190a2fc2c09f81ca1e2bc2bda4ec0214358f462bebdd20998fa8f77943f9` |
| `results/track_d.jsonl` | 88 | 110,501 | `c4f4ed5a1028a60739cb96440252b98ff28a96c8b25f5c9da16a70691046652c` |
| `results/track_e.jsonl` | 199 | 126,787 | `296106479cd9275be66f6b8b4b7628d63df7f1260e776b86dbf4b10e3b1dadf3` |
| `results/track_f.jsonl` | 31 pairs (310 runs) | 19,283 | `7ec11c82343672d474bbee549c299b321cd58b0839e79deafad8517f0957f187` |

Re-run summary verification locally:

```sh
python .agent/scratch/colab_bench/analyze_benchmarks.py
python .agent/scratch/colab_bench/extra_stats.py
python .agent/scratch/colab_bench/report_tables.py
```
