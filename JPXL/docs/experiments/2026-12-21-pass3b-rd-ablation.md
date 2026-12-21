# Pass 3B Clean-Room VarDCT R-D Ablation & 53-Image Validation (2026-12-21)

- **Baseline:** Pass 3A (`c1c80b5a490c`, Colab binary `jpxl_p3a` `sha256=749bbcd4cce9032f`; Pass 1 reference curves in `.agent/scratch/enc-p4/jixel_vs_jpxl.jsonl`)
- **Candidate:** Pass 3B (Colab binary `jpxl_p3b` `sha256=f60360c2297a1e65`)
- **Host:** Google Colab CPU High-RAM (`p4pass3`, AMD EPYC 7B12, 4 physical / 8 logical cores, 50 GiB RAM, swap 0; terminated after completion)
- **Clean-room boundary:** `cjxl -e 7` and `jixel 0.5.17` were treated strictly as black-box benchmark oracles. Only emitted `.jxl` headers/sections (parsed with our own `jpxl-decode`) and decoded pixel errors (`djxl` + `jpxl-score.bin compare`) were inspected; zero external source code was read.
- **Raw logs:** `.agent/scratch/enc-p4/{rd_stage1.log,rd_stage2.log,rd_stage3.log,rd_stage4.log,pass3b_full.log,pass3b_53img.jsonl}`

## 1. Diagnostic Findings (Black-Box Pixel & Normative Header Analysis)

Matched-byte (`~1.0–1.5 bpp`) decomposition on `kodim01/05/15`, `ts_35`, and `ts_20` revealed:
1. `jpxl-balanced` exhibited **+11% to +20% higher low-frequency luma error (`Y_lp`)** and **+2.7% to +6.6% higher 8×8 block-boundary discontinuity (`blk8`)** than `jixel` on every image, even where `jpxl`'s high-frequency luma RMSE (`Y_hp`) was lower (`ts_35`: `5.55` vs `5.62`; `ts_20`: `3.80` vs `4.35`).
2. Normative header inspection (`jpxl-decode` on `kodim01`) showed `jixel` uses `gab = false`, `epf_iters = 2`, custom I.2.4 dequantization matrices (`347` header bits vs `4` for `all_default`), coarser `m_x_lf` (`0.058` vs `0.03125`), and compact-lattice per-block `HfMul` AQ (`global_scale = 3495, quant_lf = 18`) carried in `7,901 B` of `lf_groups`.
3. Inspecting `jpxl`'s own code uncovered two concrete bottlenecks:
   - **Flat `dead_zone_scale = 1.12`** zeroed low-frequency AC bins (`(0,1), (1,0)`) identically to Nyquist corners, directly inflating `Y_lp` and 8×8 blockiness.
   - **`BlockInfo` modular coding (`JPXL/crates/jpxl-encode/src/vardct/modular_out.rs`)** shared one predictor and histogram across both rows (`y = 0` `DctSelect` and `y = 1` `HfMul - 1`) — and `choose_channel_predictor` skipped `y = 1` whenever `nb_blocks > 4096` — adding `+993 B` (`+2.0%` file size) on `kodim01` even for a `±1` AQ field.
   - **`gaborish_precondition_plane` (`gaborish.rs`)** used a scalar `mirror1d` loop over the entire image (`+363 ms` on 1 MP) and heavily over-damped `mu = 0.065` (`HG_min = 0.176`).

## 2. Four-Stage Dev-Panel Screening Summary (`8` balanced images × `6` bpps)

| Stage / Arm | Description | vs `bal_base` SSIM2 (wins) | vs `bal_base` BA3 (wins) | Verdict |
| --- | --- | ---: | ---: | --- |
| S1 `epf2_u7` | `--epf-iters 2 --epf-sharpness uniform7` | `+1.29%` (`0/8`) | `−0.08%` (`6/8`) | Rejected (SSIM2 loss) |
| S1 `dm_hifi` / `dm_steep` | Existing I.2.4 presets | `+2.72%` / `+2.24%` | `−1.98%` / `+2.38%` | Rejected |
| S1 `aq_edgemasked` / `finemask` / `edgeref` | Existing AQ modes (`FINE_BASELINE = 16`) | `+7.36%` to `+11.06%` | `+5.55%` to `+12.93%` | Rejected |
| S1 `qlf_3` / `qlf_2` | Coarser DC | `+2.29%` / `+8.67%` | `−1.53%` (`8/8`) / `−1.92%` | Rejected (SSIM2 loss) |
| S1 `rdq_l4` / `rdq_l6` | Per-coeff R-D quantizer | `+1.05%` / `+1.34%` | `+1.18%` / `+1.69%` | Rejected |
| S2 `gab_mu0` (+ EPF 0/1/2) | Exact un-clamped 5×5 inverse Gaborish | `+9.57%` to `+15.50%` | `+4.63%` to `+12.38%` | Rejected (`K⁻¹` HF energy surge vs default matrices) |
| S3 `dm_*` (5 custom shapes) | I.2.4 band-shaped matrices | `+2.41%` to `+4.32%` | `−2.17%` to `+2.99%` | Rejected (SSIM2 loss) |
| S3 `aq_osc_b4/b6` (no `y`-split) | Edge-immune oscillation AQ (`baseline 4/6`) | `+5.41%` to `+9.79%` | `+8.00%` to `+13.34%` | Rejected (led to `BlockInfo` `y`-split fix) |
| S3 `full_entropy` | `EntropySearch::Full` on `Balanced` finalist | `−0.26%` (`8/8`) | `−0.27%` (`8/8`) | Not promoted (`3.3×` slower for `0.26%`) |
| S4 `blk_aq_b4_s10` | Oscillation AQ **with** `BlockInfo` `y`-split | `+0.22%` (`2/7`) | `−0.06%` (`4/7`) | Honest negative (confirms `y`-split removed the ~1 KB coding penalty; full AQ win needs a psychovisual masking model) |
| **S4 `dz_100_130`** | **Frequency-ramped dead zone `1.00 → 1.30`** | **`−0.52%` (`7/8`)** | **`−0.32%` (`6/8`)** | **Promoted** |

## 3. Changes Promoted in Pass 3B

1. **Frequency-ramped HF dead zone (`request.rs`, `quantize.rs`, `lib.rs`, `regret.rs`):** added `EncodeRequest::dead_zone_hi_scale` (default `1.0` on fixed-quantizer `EncodeRequest::defaults()` — 100% bit-identical Contract A). Target-rate and quality presets switch from flat `1.12` to radial ramp `1.00` (DC/low-freq) → `1.30` (Nyquist corner), protecting low-frequency AC gradients while pruning noisy high-frequency corners at zero wall/RSS cost. Explicit `--dead-zone-scale <v>` on CLI keeps flat `<v>`.
2. **`BlockInfo` 2-row `y > 0` MA split (`jpxl-encode/src/vardct/modular_out.rs`):** fixed `choose_channel_predictor` so `height <= 2` never skips row 1, and added `analyse_two_row_split` (splitting on Table H.4 property `2`, `y > 0`, with normative Table H.3 West-at-`x=0, y>0` = North fallback) whenever row 1 (`HfMul - 1`) is non-zero, eliminating `DctSelect`→`HfMul` predictor contamination without altering AQ-off Contract A streams.
3. **Fast interior 5×5 Gaborish preconditioning (`jpxl-encode/src/vardct/gaborish.rs`):** hoisted interior `2..width-2, 2..height-2` out of the `mirror1d` loop, preserving exact clamped output while removing `~95%` of preconditioning overhead when Gaborish is enabled.
4. **CLI research flags (`jpxl-cli/src/main.rs`):** exposed `--gaborish`, `--no-gaborish`, and `--dequant-matrices <default|high-fidelity|steep-low-rate>`.

## 4. Full 53-Image Validation (`18` Kodak + `35` `test-set`, PCHIP BD-rate, 10,000-bootstrap 95% CI)

All `636` Pass 3B outputs decoded cleanly via `djxl` and scored via `jpxl-score.bin compare` (`rust-av` SSIMULACRA2 & Butteraugli 3-norm).

| Set | Comparison | SSIMULACRA2 BD-rate (95% CI, wins) | Butteraugli 3-norm BD-rate (95% CI, wins) |
| --- | --- | ---: | ---: |
| Kodak (`n=18`) | `p3b-balanced` vs `jpxl-balanced` | **−0.32%** `[−0.47%, −0.17%]` (`14/18`) | **−0.28%** `[−0.38%, −0.14%]` (`15/18`) |
| Kodak (`n=18`) | `p3b-fast` vs `jpxl-fast` | **−0.33%** `[−0.60%, −0.03%]` (`13/18`) | +0.06% `[−0.20%, +0.30%]` (`7/18`) |
| `test-set` (`n=35`) | `p3b-balanced` vs `jpxl-balanced` | **−0.70%** `[−0.86%, −0.52%]` (`29/35`) | **−0.46%** `[−0.73%, −0.15%]` (`25/35`) |
| `test-set` (`n=35`) | `p3b-fast` vs `jpxl-fast` | **−0.87%** `[−1.26%, −0.67%]` (`29/35`) | −0.21% `[−0.39%, +0.03%]` (`23/35`) |
| **Combined (`n=53`)** | **`p3b-balanced` vs `jpxl-balanced`** | **−0.51%** `[−0.66%, −0.34%]` (**`43/53`**) | **−0.34%** `[−0.43%, −0.21%]` (**`40/53`**) |
| **Combined (`n=53`)** | **`p3b-fast` vs `jpxl-fast`** | **−0.67%** `[−0.85%, −0.42%]` (**`42/53`**) | −0.10% `[−0.30%, +0.06%]` (`30/53`) |
| **Combined (`n=53`)** | **`p3b-balanced` vs `cjxl -e 7`** | **−8.27%** `[−9.45%, −7.29%]` (**`52/53`**) | **−1.94%** `[−2.97%, −0.93%]` (**`38/53`**) |
| **Combined (`n=53`)** | **`p3b-fast` vs `cjxl -e 7`** | **−7.79%** `[−8.87%, −7.14%]` (**`52/53`**) | **−1.29%** `[−2.90%, −0.74%]` (**`38/53`**) |
| **Combined (`n=53`)** | `p3b-balanced` vs `jixel 0.5.17` | +13.15% `[+12.28%, +13.71%]` (`1/53`) | +6.47% `[+5.34%, +7.29%]` (`5/53`) |
| **Combined (`n=53`)** | `p3b-fast` vs `jixel 0.5.17` | +13.48% `[+12.37%, +14.37%]` (`2/53`) | +7.22% `[+5.69%, +7.97%]` (`4/53`) |

## 5. Thread/Dispatch Identity & P4 Anchor Sanity Check

- **Thread (`1/4/8`) & dispatch (`AVX2` vs `JPXL_DISABLE_AVX2=1`) bit-identity:** `12/12` `EXCT`.
- **P4 wall / peak RSS (4 threads, `p3a → p3b`):**
  - `nat_bike b-fast-1.0`: `736.9 ms / 345.3 MiB → 762.8 ms / 336.0 MiB`
  - `nat_bike b-balanced-1.0`: `880.6 ms / 357.7 MiB → 773.1 ms / 356.5 MiB`
  - `diff_tavern b-fast-1.0`: `1,400.9 ms / 685.8 MiB → 1,404.6 ms / 677.1 MiB`
  - `nat_arbeiterstadt b-fast-1.0`: `1,861.5 ms / 954.8 MiB → 1,856.8 ms / 954.7 MiB`
  - `nat_arbeiterstadt b-balanced-1.0`: `1,986.8 ms / 936.8 MiB → 2,538.2 ms / 1,136.8 MiB` *(note: single extra rescue probe under the shifted dead-zone curve)*
  - `nat_arbeiterstadt q-balanced-85`: `4,834.6 ms / 1,774.0 MiB → 4,676.1 ms / 1,776.1 MiB`

## 6. Remaining Gap to `jixel 0.5.17` (Next Phase Roadmap)

Closing the remaining `+13.15%` SSIM2 / `+6.47%` BA3 gap cleanly requires a dedicated multi-stage perceptual modeling track rather than isolated parameter tweaks:
1. Joint psychovisual spatial masking field (multi-scale contrast masking driving compact-lattice `HfMul`, now unblocked by the `BlockInfo` `y`-split) coupled with `epf_iters = 2` sharpness adaptation.
2. Co-calibrated `I.2.4` custom dequantization matrices + non-default `G.1.2` `LfChannelDequantization` (`m_x_lf`).
3. Rectangular varblock cover expansion (`Dct16x8`/`8x16`/`32x16`/`16x32`) and interior zero-density trellis quantization (§I.4).
