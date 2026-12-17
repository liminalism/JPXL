# Post-fix Colab verification, quality-predictor retraining, and 180-JPEG bidirectional sweep (`ff065a042d5c`)

Date: 2026-12-17.  
Status: Frozen experiment report (`AGENTS.md` §4).  
Follow-up to: `JPXL/docs/experiments/2026-12-17-colab-head-vs-base-and-libjxl.md` (`3d1c971b1aab`).

## 1. Scope

Verify all improvements landed in `352f45a931bc` and `ff065a042d5c` on identical 4-physical-core Colab hardware (`AMD EPYC 7B12`, `taskset -c 0,1,2,3`, 50 GiB RAM, `cpu.max = max 100000`) and identical scoring (`djxl v0.13.0` + immutable `jpxl-score`):

1. **Encode regression fixes (`352f45a931bc`):** `BTreeSet` `O(N log N)` entropy clustering, restored `Balanced` target-rate defaults (`AqMode::Off`, `epf_iters = 1`, `Uniform7`) + fixed `EdgeMasked` mean-recentering, zero-clone `preprocess_frame_owned`, lazy `alt_gaborish_owned`, parallel `AnalysisAtlas`, and Modular effort-1 zero-clone RSS + single-pass LZ77 + effort-tier gating.
2. **Default `--text-routing` (`352f45a931bc`) & retrained one-shot predictor (`ff065a042d5c`):** `quality_predictor*.rs` retrained on `ssimulacra2-jpxl-2` from `24` synthetic cases to `75` stratified real + synthetic cases (95-image corpus, 20 blind holdout images across all 12 classes).
3. **VarDCT decode speed & peak-RSS overhaul (`352f45a931bc`):** flat `HfCoefficients` arena, zero-alloc varblock render + fused single-pass HF decode/render, atomic work-stealing, early `groups`/`lf_groups` drop, owned ping-pong EPF buffers + tap `(0,0)` skip + AVX2+FMA EPF kernel, factored length-64/128/256 AVX2+scalar DCT/IDCT butterflies, parallel LF groups, O(V) placement bucketing, fast zero-dip monotone AVX2 `linear_to_srgb_slice`, and direct streaming CLI PNM writer.
4. **180-JPEG bidirectional lossless sweep (`352f45a931bc`):** verifying all 3 JPEG-1 interop fixes (3-component RGB `1024 / Q0` DC bias, §F.2 redundant `v_samp=2`/`h_samp=2` MCU-grid sizing, and `0xFF` fill bytes before markers).

## 2. Provenance & Binary Hashes

Built in WSL (`Ubuntu 26.04`, pinned `rustc 1.97.1`, `--locked --release --target x86_64-unknown-linux-musl`, debug symbols stripped only):

| Binary | Revision | SHA-256 |
| --- | --- | --- |
| `jpxl-v2` | `ff065a042d5c` | `ff89ddde8fa86066aa6dc292f03d337d859467799b79cb3623959e6d29270a6c` |
| `jpxl-prev` | `3d1c971b1aab` | `4782ae7d8b65e366518f70f7b834736ef5f10223531a5233ab9462a67594d223` |
| `jpxl-base` | `6dce0a3` | `e56168d766f3808265453789552eb8870e10aecb1ba100607f44000fb1d815f8` |
| `jpxl-score` | `3d1c971b1aab --features perceptual` | `9c2034a8b6af22bd8eece60f467df37185f50328bf2c3b0ba889a35b7c01a1e8` |
| `cjxl` | `v0.13.0 196a43d9 [_AVX2_,SSE4,SSE2]` | `72507a42afbe1d7b9e37a53a214d8e71a2038e7dcc4a20ad23e253f061b744bd` |
| `djxl` | `v0.13.0 196a43d9 [_AVX2_,SSE4,SSE2]` | `fb071a5262348c47f40da2996d7a786eef606dcdb4bfed05d587813fba4de470` |

## 3. Track A-v2 — VarDCT R-D Curves (9 Stratified RGB8 Images × 7 bpps × 2 Efforts = 126 Encodes)

PCHIP BD-rate without extrapolation (negative % = candidate uses fewer bytes; 95% paired bootstrap CI):

| Comparison (`n = 9`) | `ssimulacra2_jpxl` med [CI] | `ssimulacra2` (indep) med [CI] | `butteraugli_pnorm3` med [CI] | `butteraugli` max med [CI] |
| --- | ---: | ---: | ---: | ---: |
| **`jpxl-v2-balanced` vs `cjxl-e7`** | **−0.56%** [−7.30, +14.10] | **−0.62%** [−6.91, +14.62] | **+7.41%** [−3.76, +20.91] | **+15.44%** [−3.62, +48.57] |
| `jpxl-prev-balanced` vs `cjxl-e7` | +9.89% [−7.27, +30.72] | +9.76% [−7.28, +31.72] | +16.11% [+3.65, +30.55] | +22.88% [+5.33, +61.82] |
| **`jpxl-v2-balanced` vs `jpxl-prev-balanced`** | **−12.72%** [−13.18, −7.00] | **−12.95%** [−13.67, −6.71] | **−10.58%** [−13.36, −2.07] | **−8.84%** [−14.50, +0.41] |
| **`jpxl-v2-balanced` vs `jpxl-base-balanced`** | **−3.57%** (mean **−8.65%**) | **−3.70%** (mean **−8.58%**) | **−0.99%** (mean **−7.72%**) | +3.41% (mean −2.05%) |
| **`jpxl-v2-fast` vs `cjxl-e7`** | **+11.02%** [−1.78, +41.29] | **+11.23%** [−1.72, +42.27] | **+25.31%** [−1.51, +41.49] | **+27.11%** [−5.73, +31.74] |
| **`jpxl-v2-fast` vs `jpxl-base-fast`** | **−3.07%** [−5.17, −1.38] | **−3.31%** [−5.58, −1.44] | **−4.34%** [−5.62, −2.82] | **−4.55%** [−9.32, −2.90] |

Total Track A wall across the 63 encodes per effort:
- `fast`: **48.3 s** (`2.19 MP/s`, 124/357 MB med/max RSS) vs `jpxl-prev` 123.2 s (**2.55× faster**).
- `balanced`: **659.4 s** (`0.47 MP/s`, 220/640 MB RSS) vs `jpxl-prev` 2,143.2 s (**3.25× faster total wall**, **5.2× median MP/s**).

## 4. Quality-Predictor Retraining & Track B-v2 (96 Encodes, Default `--text-routing` On)

### 4.1 Blind Holdout Accuracy (20 Unseen Images across 12 Classes, 180 Rows)

| Metric (`ln effective_scale`) | Before (24 synthetic cases) | After (75 real + synthetic cases) | Delta |
| --- | ---: | ---: | ---: |
| MAE | 0.3809 | **0.1776** | **−53.4%** |
| Median abs error | 0.2510 | **0.1179** | **−53.0%** |
| Mean bias | −0.2727 | **+0.0160** | **−94.1%** |
| Within ±0.10 ln-scale | 27.2% | **45.6%** | **+18.4 pp** |

### 4.2 Track B-v2 Quality Controller (8 Images × 6 Qualities × 2 Efforts = 96 Encodes)

| Revision & effort | Self-met | `djxl` floor (`≥ target`) | `rescued_fresh_structure` | Mean probes (1-probe solves) | Wall total / med | Paired bytes vs `prev` / `base` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`jpxl-v2 fast`** | **48/48** | **48/48 (100%)** | **0** (was 6) | **2.00** (8/48) | 84.4 s / 1,721 ms | **−15.99%** / **−15.44%** |
| **`jpxl-v2 balanced`** | **48/48** | **47/48 (97.9%)**\* | **0** (was 7) | **1.56** (**27/48**) | **187.9 s** / **3,451 ms** (1.74× faster) | **−15.89%** / **−16.01%** |

\* Single `djxl` rounding boundary miss: `diag_flowchart q=95` (self-verified `95.18`, `djxl` decoded `94.92`, `−0.08`).

## 5. Track E-v2 — Modular Lossless (19 Images × `{e=1, e=7}` = 38 Encodes)

- **Exactness:** **38/38 (100%)** verified sample-for-sample through `djxl v0.13.0`.
- **`jpxl-v2 -e 1`:** median **4.28 MP/s** (**5.1× faster** than `jpxl-prev` 0.84 MP/s, faster than `cjxl -d 0 -e 7` at 3.82 MP/s), med/max RSS **290 / 579 MB** (down from 357 / 816 MB), byte ratio `1.0016×` vs `jpxl-base`.
- **`jpxl-v2 -e 7`:** **0.9285× (−7.15% smaller than `cjxl -d 0 -e 7`)** [0.8587, 0.9991] (`1.0002×` vs `jpxl-prev` — density fully preserved!), **1.89× faster** (`0.36` vs `0.19 MP/s`), med/max RSS **293 / 682 MB** (down from 320 / 815 MB).

## 6. Track F-v2 — Controlled ABBA/BAAB Throughput & Peak RSS (34 Pairs = 340 Timed Runs, AMD EPYC 7B12 4c)

### 6.1 Encoding

| Anchor | Workload | `jpxl-v2` MP/s (RSS) | Competitor MP/s (RSS) | Wall ratio [95% CI] | Speedup vs `jpxl-prev` |
| --- | --- | ---: | ---: | ---: | ---: |
| `nat_progressive` (11.0 MP) | `modular -e 1` vs `base` | **4.43** (1,068 MB) | 2.86 (1,058 MB) | **0.643×** [0.630, 0.659] | **5.93×** (−501 MB RSS) |
| `nat_progressive` (11.0 MP) | `modular -e 1` vs `cjxl -d0 -e7` | **4.30** (1,066 MB) | 3.36 (338 MB) | **0.762×** [0.736, 0.798] | **5.72×** |
| `nat_progressive` (11.0 MP) | `vardct fast --bpp 1.0` vs `cjxl -d1.5` | **5.97** (692 MB) | 6.80 (345 MB) | 1.139× [1.103, 1.168] | **1.65×** (−129 MB RSS) |
| `nat_progressive` (11.0 MP) | `vardct -q85 fast` vs `base` | **2.62** (1,793 MB) | 2.99 (1,754 MB) | 1.141× [1.121, 1.156] | **1.40×** (−125 MB RSS) |
| `nat_crowns` (4.3 MP) | `modular -e 1` vs `cjxl -d0 -e7` | **4.25** (501 MB) | 2.25 (210 MB) | **0.524×** [0.504, 0.546] | **5.39×** (−197 MB RSS) |
| `nat_crowns` (4.3 MP) | `vardct fast --bpp 1.0` vs `base` | **3.26** (292 MB) | 3.28 (287 MB) | **1.003×** [0.983, 1.064] | **1.55×** (−49 MB RSS) |
| `nat_crowns` (4.3 MP) | `vardct -q85 fast` vs `base` | **3.10** (724 MB) | 1.67 (728 MB) | **0.534×** [0.521, 0.548] | **1.41×** (−48 MB RSS) |
| `ui_patches` (1.8 MP) | `modular -e 1` vs `base` | **4.67** (281 MB) | 2.20 (247 MB) | **0.470×** [0.451, 0.513] | **4.30×** (−55 MB RSS) |
| `rgb16_native_grad` (1.9 MP) | `modular -e 1` vs `cjxl -d0 -e7` | **3.18** (308 MB) | 1.52 (134 MB) | **0.480×** [0.467, 0.494] | **4.27×** (−134 MB RSS) |

### 6.2 End-to-End CLI Decoding (`jpxl-v2 decode` vs `djxl v0.13.0`)

| Anchor | Stream | `jpxl-v2` MP/s (RSS) | `djxl` MP/s | Wall ratio [95% CI] | Speedup vs `jpxl-prev` |
| --- | --- | ---: | ---: | ---: | ---: |
| `nat_progressive` (11.0 MP) | `lossy_from_jpxl` | **26.56** (**287 MB**) | 84.63 | **3.124×** [2.991, 3.267] | **9.08×** (2.93 MP/s, 561 MB) |
| `nat_progressive` (11.0 MP) | `lossy_from_cjxl` | **24.91** (**287 MB**) | 80.82 | **3.128×** [3.017, 3.289] | **3.39×** (7.35 MP/s, 524 MB) |
| `nat_crowns` (4.3 MP) | `lossy_from_jpxl` | **21.72** (≤119 MB) | 65.57 | **3.024×** [2.841, 3.108] | **7.87×** (2.76 MP/s, 221 MB) |
| `nat_crowns` (4.3 MP) | `lossy_from_cjxl` | **17.49** (≤119 MB) | 53.70 | **3.180×** [2.929, 3.306] | **5.61×** (3.12 MP/s, 221 MB) |
| `ui_patches` (1.8 MP) | `lossy_from_jpxl` | **19.33** (≤119 MB) | 59.94 | **3.130×** [3.026, 3.258] | **6.35×** (3.04 MP/s) |
| `ui_patches` (1.8 MP) | `lossy_from_cjxl` | **16.32** (≤119 MB) | 55.99 | **3.421×** [3.273, 3.596] | **2.87×** (5.69 MP/s) |
| `rgb16_native_grad` (1.9 MP) | `lossless_from_jpxl` (PNG16) | **7.57** (≤119 MB) | 4.52 | **0.609×** [0.578, 0.647] | **1.04×** (1.64× faster than `djxl`) |
| `rgb16_native_grad` (1.9 MP) | `lossless_from_cjxl` (PNG16) | **3.40** (≤119 MB) | 3.42 | **0.997×** [0.957, 1.044] | 0.95× |

## 7. 180-JPEG Bidirectional Lossless Interop Sweep (`352f45a931bc`)

Verified locally against pinned `cjxl`/`djxl` v0.13.0 across 37 real-world `test-set/` paintings (up to 87 MP / 37.3 MB progressive), 3 conformance JPEGs, 31 PDF JPEGs, 19 `jpxl-jpeg` fixtures, 78 generated stress cases (including multi-chunk 75 KB ICC, `SOF1` 16-bit DQT, 4:4:0, odd dims, `DRI`, `EXIF`/`XMP`/`COM`, `0xFF` fill bytes, trailing garbage, 3-component Adobe RGB, and stock `ffmpeg` redundant `v_samp=2`), 5 CMYK/YCCK JPEGs, and 7 minimal repros:

- **Direction 1 (`jpxl -> jpxl` and `jpxl -> djxl`):** **172/172 valid JPEGs (100%) byte-exact**.
- **Direction 2 (`cjxl --lossless_jpeg=1 -> jpxl`):** **168/168 `cjxl`-valid JPEGs (100%) byte-exact** (the 4 synthetic bogus-ICC files rejected by `cjxl` passed 4/4 in Direction 1 and their valid-ICC counterparts passed 4/4 bidirectionally).
- **Mutual refusals (100% oracle parity with `cjxl`):** 8/8 (`5/5` 4-component CMYK/YCCK per ISO/IEC 18181-1 VarDCT 3-channel design, `SOF9` arithmetic, and 2 progressive multi-DRI JPEGs).
- **Pixel decode parity (`jpxl decode` vs undithered `djxl` PFM):** 13/13 RGB3 + `ffmpeg` `v_samp=2` streams passed (`max_abs_diff <= 1`, `rmse <= 0.0088`).

## 8. Raw Artifact SHA-256 Hashes (`.agent/scratch/colab_bench_v2/results/`)

| File | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `track_a_v2.jsonl` | 126 | 121,422 | `e9c72a5ed4fcb8490e594e7125c1f386a9f1f9fe5a9e7ae1a25b4590fcabda6c` |
| `track_b_v2.jsonl` | 96 | 125,270 | `9332c1150f71b66409dd15805626eded6b30bc9e754c585b2a3634bb00dfea03` |
| `track_e_v2.jsonl` | 38 | 24,152 | `ea278c4d0597e5fcf875eddaf6a2aa498fee1ec272ec7b13bbf909db9cea97e0` |
| `track_f_v2.jsonl` | 34 pairs | 21,934 | `ce01652bc8ba8adc2dca80e7376cc20b00da68b420695fb0d2affdfc5a4115d5` |
