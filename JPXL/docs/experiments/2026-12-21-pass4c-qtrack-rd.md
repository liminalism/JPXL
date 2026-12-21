# Pass 4C: Zero-Wall-Cost Lossy R-D Lever Promotion (Custom LF Dequant, CSF Cover, High-Freq Dead-Zone)

**Date:** 2026-12-21  
**Baseline:** Pass 4B `553c039270b5` (`jpxl_p4b` sha256 `e4183b44018c473e`)  
**Candidate:** Pass 4C (`jpxl_p4c` sha256 `85de0d2cd6933de7`)  
**Host:** Colab High-RAM VM (`p4pass4`, 8 vCPU; 6-worker 1-thread full-curve sweep; clean child-subprocess `os.wait4` `ru_maxrss` on 4-thread ABBA anchors; `1t/4t/8t` + `JPXL_DISABLE_AVX2=1` bit-identity)  
**Oracles:** `djxl` decode + `jpxl-score.bin compare` (SSIMULACRA2 & Butteraugli 3-norm), compared against Pass 4B, Pass 1 (`jpxl-balanced`/`jpxl-fast`), `cjxl -e 7`, and `jixel 0.5.17` (`jixel_vs_jpxl.jsonl`)  
**Raw results:** `.agent/scratch/enc-p4/pass4c_summary.json`, `.agent/scratch/enc-p4/pass4c_53img.jsonl`, `.agent/scratch/enc-p4/pass4c_anchors_rss.json`

## Promoted Changes (`EncodeRequest::for_target`, inherited by `for_quality`)

Contract A (`EncodeRequest::defaults()`) is unchanged and remains 100% bit-identical. Three zero-wall-cost levers that jointly cleared the dev screening gate were promoted into `EncodeRequest::for_target` (inherited by `EncodeRequest::for_quality`):

1. **Custom F16-snapped LF channel dequantization (`lf_channel_dequant = [0.050, 0.25, 0.50]`):**
   - Wired non-default ISO/IEC 18181-1 §G.1.2 `LfChannelDequantization` F16 emission in `jpxl-encode/src/vardct/write.rs`, `LfDecision::snap_channel_dequant_f16` in `vardct/plan.rs`, and `LfQuantizer::with_weights` in `jpxl-encode-policy/src/quantize.rs`.
   - Tightening `X`-channel LF dequant from the default `0.0625` to `0.050` (F16-snapped) improves red-green chroma fidelity on low-frequency blocks with negligible bitstream overhead.
2. **CSF-weighted transform cover selection (`cover_frequency_weight = CoverFrequencyWeight::Csf`):**
   - Replaces flat frequency weighting during VarDCT block-size cover selection so transform splits align with human contrast sensitivity.
3. **High-frequency dead-zone scaling (`dead_zone_hi_scale = 1.50`, keeping `dead_zone_scale = 1.0`):**
   - Selectively suppresses low-energy high-frequency AC noise without eroding low/mid-frequency detail.

Opt-in CLI/policy levers implemented for exploration and kept non-default:
- `--lf-dequant`, `--dead-zone-hi-scale`, `--final-custom-orders`
- `--aq-mode compact-masked` (`AqMode::CompactMasked`, `COMPACT_BASELINE = 6`)
- `--dequant-matrices perceptual|chroma-steep` (`DequantMatrices::perceptual_preset`, `chroma_steep_preset`)
- `--epf-sharpness uniform3..uniform6` (`EpfSharpnessMode::Uniform(u8)`)

## 1. Dev Panel Screening Summary (6-Image Panel, Rounds 1–2B)

### Promoted Winners (vs Pass 4B `balanced` / `fast`)

| Candidate | Dev SSIM2 med (wins) | Dev BA3 med (wins) | Wall vs P4B | Decision |
| --- | ---: | ---: | ---: | --- |
| `lfd-x050` (`[0.050, 0.25, 0.50]`) | -0.80% (6/6) | -0.56% (5/6) | 1.03× | **Promoted** |
| `cfw-csf` (`CoverFrequencyWeight::Csf`) | -0.89% (4/6) | -1.68% (4/6) | 0.96× | **Promoted** |
| `dzh-150` (`dead_zone_hi_scale = 1.50`) | -0.52% (5/6) | -0.43% (5/6) | ~1.00× | **Promoted** |
| Combined `balanced` (`c-x050-csf-150`) | **-2.06%** (5/6) | **-3.25%** (4/6) | ~1.00× | **Promoted** |
| Combined `fast` (`f-x050-csf-150`) | **-2.45%** (6/6) | **-2.87%** (5/6) | 0.72× | **Promoted** |

### Honest Negatives (Screened & Rejected from Defaults)

- **`--final-custom-orders` (`fco`):** `-0.09%` SSIM2 / `-0.09%` BA3 for `+9%` wall — insufficient gain for the wall cost.
- **EPF sharpness & iteration sweeps:** `EpfSharpnessMode::Adaptive` (`+8.26%` SSIM2), `EdgeAndBorderAdaptive` (`+3.84%` to `+4.47%` SSIM2), `epf_iters = 2` with `uniform7` (`+1.23%` SSIM2 / `-0.28%` BA3), `uniform5` (`-0.01%` SSIM2 / `+0.45%` BA3), `uniform4` (`-0.01%` SSIM2 / `+1.80%` BA3) — no joint win.
- **Dequant matrices:** `SteepLowRate` (`+2.69%` SSIM2 / `+3.05%` BA3), `HighFidelity` (`+3.60%` SSIM2 / `-1.07%` BA3), `Perceptual` (`+1.66%` SSIM2 / `-0.03%` BA3), `ChromaSteep` (`+0.60%` SSIM2 / `+0.49%` BA3) — none cleared both metrics.
- **Adaptive Quantization (AQ) modes:** `Uniform` (`+24.09%`), `FineUniform` (`+12.38%`), `EdgeMasked` (`+6.12%`), `Masking` (`+5.79%`), `FineMasking` (`+2.61%`), and `CompactMasked` (`baseline = 6`, `s = 0.15`: reduced loss to `+0.40%` SSIM2 / `+0.32%` BA3, still net-positive) — all kept opt-in only.
- **Other rejected sweeps:** flat `--dead-zone-scale >= 1.25`, `QuantizerChoiceMode::RateDistortion` (`+3.02%`), elevated `--zero-token-bits`, `quant_lf = 3` (`+2.83%` SSIM2) and `quant_lf = 6` (`+3.72%` BA3).

## 2. Full 53-Image PCHIP BD-Rate Validation (10k-Bootstrap 95% CI, 1,272/1,272 Jobs)

Negative BD-rate means fewer bytes for equal perceptual quality (better).

### Combined 53 Images (`kodak` n=18 + `test-set` n=35)

| Comparison | SSIM2 med | SSIM2 95% CI | SSIM2 wins | BA3 med | BA3 95% CI | BA3 wins |
| --- | ---: | :---: | :---: | ---: | :---: | :---: |
| **`p4c-balanced` vs `p4b-balanced`** | **-2.04%** | **[-2.56%, -1.65%]** | **47/53** | **-2.47%** | **[-2.72%, -1.66%]** | **43/53** |
| **`p4c-fast` vs `p4b-fast`** | **-2.06%** | **[-2.63%, -1.75%]** | **51/53** | **-2.15%** | **[-3.05%, -1.71%]** | **45/53** |
| `p4c-balanced` vs Pass 1 `jpxl-balanced` | -2.39% | [-2.88%, -2.02%] | 48/53 | -2.60% | [-3.05%, -1.71%] | 42/53 |
| `p4c-fast` vs Pass 1 `jpxl-fast` | -2.72% | [-3.45%, -2.13%] | 48/53 | -1.99% | [-3.06%, -1.22%] | 42/53 |
| **`p4c-balanced` vs `cjxl -e 7`** | **-10.07%** | **[-10.76%, -8.76%]** | **52/53** | **-4.02%** | **[-5.09%, -2.30%]** | **47/53** |
| **`p4c-fast` vs `cjxl -e 7`** | **-9.65%** | **[-10.49%, -8.90%]** | **53/53** | **-3.97%** | **[-4.97%, -2.42%]** | **45/53** |
| `p4c-balanced` vs `jixel 0.5.17` | +9.45% | [+8.90%, +11.15%] | 2/53 | +3.53% | [+2.44%, +4.64%] | 5/53 |
| `p4c-fast` vs `jixel 0.5.17` | +10.09% | [+9.50%, +11.39%] | 2/53 | +3.84% | [+2.57%, +4.59%] | 5/53 |

### Per-Corpus Breakdown (`p4c` vs `p4b`)

| Subset | Comparison | SSIM2 med | SSIM2 95% CI | SSIM2 wins | BA3 med | BA3 95% CI | BA3 wins |
| --- | --- | ---: | :---: | :---: | ---: | :---: | :---: |
| `kodak` (n=18) | `p4c-balanced` vs `p4b-balanced` | -1.93% | [-2.45%, -1.07%] | 16/18 | -2.56% | [-3.05%, -1.97%] | 17/18 |
| `kodak` (n=18) | `p4c-fast` vs `p4b-fast` | -2.21% | [-2.85%, -1.56%] | **18/18** | -3.35% | [-4.14%, -2.30%] | **18/18** |
| `test-set` (n=35) | `p4c-balanced` vs `p4b-balanced` | -2.11% | [-3.14%, -1.68%] | 31/35 | -1.86% | [-2.97%, -0.47%] | 26/35 |
| `test-set` (n=35) | `p4c-fast` vs `p4b-fast` | -2.06% | [-2.63%, -1.69%] | 33/35 | -1.71% | [-2.19%, -1.04%] | 27/35 |

All 8 subset × preset × metric 95% confidence intervals vs Pass 4B are strictly negative. Against `jixel 0.5.17`, Pass 4C narrows `balanced` BA3 gap to `+3.53%` combined (`+2.49%` `[+1.16%, +4.24%]` on `test-set`) and SSIM2 gap to `+9.45%` combined (`+8.90%` on `test-set`).

## 3. Wall Time, Peak RSS, and Determinism Verification

- **53-image 1-thread per-point wall ratio (`p4c` / `p4b`, 318 points per preset):**
  - `balanced`: median **`1.013×`** (total `2,786.3 s` vs `2,425.8 s` across 6-worker concurrent runs)
  - `fast`: median **`0.954×`** (total `2,264.2 s` vs `2,319.9 s`)
- **Thread & SIMD dispatch bit-identity (`1t` vs `4t` vs `8t` vs `JPXL_DISABLE_AVX2=1`):** **12/12 EXCT** (`nat_crowns`, `nat_arbeiterstadt` × `{b-fast-1.0, q-balanced-85}`).
- **P4 anchor wall & true child-subprocess peak RSS (`os.wait4`, 4 threads, ABBA, `.agent/scratch/enc-p4/pass4c_anchors_rss.json`):**

| Image | Mode | P4B ms | P4C ms | Wall | P4B RSS (MiB) | P4C RSS (MiB) | ΔRSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nat_bike` | `b-fast-1.0` | 1432.3 | 1510.0 | 1.054× | 228.8 | 227.0 | -0.8% |
| `nat_bike` | `b-balanced-1.0` | 1381.0 | 1433.1 | 1.038× | 234.5 | 233.5 | -0.4% |
| `nat_bike` | `q-balanced-85` | 3389.5 | 2703.9 | **0.798×** | 591.1 | 534.8 | **-9.5%** |
| `nat_arbeiterstadt` | `b-fast-1.0` | 3444.2 | 3200.4 | **0.929×** | 620.4 | 592.0 | **-4.6%** |
| `nat_arbeiterstadt` | `b-balanced-1.0` | 4506.7 | 3368.7 | **0.747×** | 719.7 | 587.2 | **-18.4%** |
| `nat_arbeiterstadt` | `q-balanced-85` | 8450.9 | 10817.4 | 1.280× | 1482.5 | 1530.3 | +3.2% |

(`nat_arbeiterstadt q-balanced-85` took one extra quality-search bisection probe under the tighter curve; `nat_bike q-balanced-85` took one fewer, and `nat_arbeiterstadt b-balanced-1.0` avoided a rescue rebuild, dropping both wall by `-25.3%` and peak RSS by `-18.4%`.)

## 4. Verification Gates

- Local workspace release gates (`AGENTS.md` §5): `cargo build --workspace`, `cargo test --workspace --release` (all unit, integration, `jpxl-plan-render` parity, `quality_encode`, and doctests), `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all --check` — all green.
- Updated `adaptive_lf_smoothing_and_custom_channel_dequant_are_accepted` unit test in `jpxl-encode/src/vardct/write.rs`.
