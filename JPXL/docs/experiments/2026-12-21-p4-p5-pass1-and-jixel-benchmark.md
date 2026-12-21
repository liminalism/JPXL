# Encoder P4/P5 Pass 1 & Black-Box `jixel 0.5.17` Benchmark (2026-12-21)

- **Baseline:** `v0.4.1` (`2a9be135701706cd40dcde1deb3787fefb67afc4`, Colab binary `jpxl_v041` `sha256=adf4051c122f1a97...`)
- **Pass 1 / 1b Candidate:** working tree (`6` files, `+233 / -22`; `jpxl_p4_1` `sha256=af6a60e92464f6dd...`, `jpxl_p4_1b` `sha256=99673827cf384318...`)
- **Host:** Google Colab CPU High-RAM (`AMD EPYC 7B12`, 4 physical cores / 8 logical, 50 GiB RAM, swap 0, session `p4opt` terminated immediately after completion)
- **Clean-room boundary:** `jixel 0.5.17` (crates.io) is derived from `libjxl-tiny` and was treated strictly as a black-box benchmark dependency (external wrapper calling `jixel::encode_image` only; no `jixel` source was read).
- **Raw artifacts:** `.agent/scratch/enc-p4/` (`profile.log`, `pass1.log`, `jixel_vs_jpxl.jsonl` (`1,292` rows), `jixel_true_rss.json`, `summarize_jixel.py`).

## 1. Pass 1/1b Code Changes

1. **Perceptual reference memory (`JPXL/crates/jpxl-perceptual/src/reference.rs`):** lowered `LOW_MEMORY_PIXELS` and `ReferenceRetention::MOMENTS_PIXEL_CAP` from `24_000_000` to `4_000_000` (bit-identical `streamed.rs` path).
2. **Forward-cache compaction (`JPXL/crates/jpxl-encode-policy/src/lib.rs`):** added `CandidateGroupBank::compact_to_selected` after cover selection + `ensure_forwards_cached`, freeing rejected `Dct8x8`/`16x16`/`32x32` arenas while clearing `cover_complete`/`extended_complete` so later `AnchorReuse::None` passes recompute lazily.
3. **Text/UI routing speedup (`colour_reduce.rs`, `jpxl/src/lib.rs`):** replaced SipHash `HashMap` lookups with deterministic open-addressed `FastU32Map` and changed `rate_text_precheck_srgb8` from linear descending `[512..4]` to binary search over `[4..512]`.
4. **Modular `m-2`/`m-3` LZ77 gating (`jpxl-encode/src/lib.rs`, `lossless.rs`):** enabled `fast_lz77` for `effort <= 3 && !palette_fast` across planning and emission, preserving `m-4..m-9` (`m-7` density anchor) and UI/diagram `palette_fast` compression.

## 2. Pass 1 Paired ABBA×2 Verification vs `v0.4.1` and `cjxl -e 7` (4 threads)

- **Bit-identity:** `16/16` non-routed VarDCT SHA-256 exact matches vs `v0.4.1`; `8/8` thread (`1` vs `4`) and dispatch (AVX2 vs `JPXL_DISABLE_AVX2=1`) exact matches.
- **Peak RSS (selected anchors):**
  - `nat_bike` (5.2 MP): `b-fast-1.0` `545.1 → 369.7 MiB` (**−32.2%**, `1.30×` `cjxl`), `q-fast-85` `1,034.2 → 650.0 MiB` (**−37.2%**)
  - `diff_tavern` (10.5 MP): `b-fast-1.0` `1,090.6 → 848.9 MiB` (**−22.2%**), `q-balanced-85` `2,055.9 → 1,480.5 MiB` (**−28.0%**)
  - `nat_arbeiterstadt` (15.5 MP): `b-fast-1.0` `1,575.2 → 1,133.2 MiB` (**−28.1%**, `1.00×` wall, `0.80×` `cjxl`), `b-balanced-1.0` `1,665.0 → 1,118.4 MiB` (**−32.8%**, `1.01×` wall, `0.89×` `cjxl`), `q-fast-85` `2,966.4 → 1,893.1 MiB` (**−36.2%**, `+10%` wall), `q-balanced-85` `3,027.7 → 1,864.0 MiB` (**−38.4%**, `+9%` wall)
- **Measured trade-off:** `PlanesOnly` (`MOMENTS_PIXEL_CAP = 4_000_000`) cost `+18% to +25%` wall at 4–10 MP and `+9% to +10%` at 15.5 MP even on 1-probe frames, pinpointing `streamed.rs` (`ALL_MAPS = 5`) as the next perceptual-scoring optimization target.
- **Modular `m-2`/`m-3` (`fast_lz77`):** `nat_cafe m-2` `14,346.2 → 1,418.8 ms` (**10.1× faster**, byte-identical `3,237,085 B`; `1,247.9 ms` on Pass 1b), `nat_cafe m-3` `18,007.3 → 1,982.7 ms` (**9.1× faster**, byte-identical `3,155,650 B`), `nat_crowns m-2` `18,451.9 → 2,529.6 ms` (**7.3× faster**, byte-identical `6,364,412 B`). Pass 1b (`!palette_fast`) restored exact `ui_patches b-bal-1.0` (`207,792 B`) and `diag_flowchart q-bal-85` (`9,777 B`).

## 3. Black-Box Benchmark: `jpxl_p4_1b` vs `jixel 0.5.17` vs `cjxl -e 7`

Corpus: **58 images** (`18` Kodak PNGs available from mirrors — `kodim06/07/08/12/13/14` returned 404 — plus all `40` paintings from `D:\projects\jpegXL-rs\test-set`, `0.29–87.23 MP`, median `3.05 MP`). Full 6-point curves for `<= 16 MP` (`53` eligible BD-rate curves: `18` Kodak + `35` paintings); single operating point (`d=1.0` / `bpp=1.0`) for `> 16 MP`. Every output was decoded by `djxl` and scored by `jpxl-score.bin compare` (`rust-av` SSIMULACRA2 & Butteraugli 3-norm).

*BD-rate note:* computed with piecewise-linear/trapezoidal log-size interpolation (local Python lacked `scipy`); negative favours the first encoder.

### BD-Rate Summary (`n=53` full curves)

| Set | Comparison | SSIMULACRA2 BD-rate (95% CI, wins) | Butteraugli 3-norm BD-rate (95% CI, wins) |
| --- | --- | ---: | ---: |
| Kodak (`n=18`) | `jpxl-fast` vs `cjxl-e7` | **−6.82%** `[−7.52%, −5.42%]` (`18/18`) | −0.40% `[−1.08%, +0.90%]` (`10/18`) |
| Kodak (`n=18`) | `jpxl-balanced` vs `cjxl-e7` | **−6.42%** `[−8.12%, −5.05%]` (`18/18`) | −0.15% `[−1.20%, +1.58%]` (`10/18`) |
| Kodak (`n=18`) | `jixel` vs `cjxl-e7` | **−16.15%** `[−17.34%, −14.46%]` (`18/18`) | **−6.33%** `[−8.14%, −4.93%]` (`18/18`) |
| Kodak (`n=18`) | `jpxl-fast` vs `jixel` | +16.45% `[+15.10%, +17.01%]` (`0/18`) | +9.86% `[+7.46%, +10.76%]` (`0/18`) |
| Kodak (`n=18`) | `jpxl-balanced` vs `jixel` | +16.46% `[+14.93%, +17.27%]` (`0/18`) | +9.03% `[+7.51%, +11.02%]` (`0/18`) |
| `test-set` (`n=35`) | `jpxl-fast` vs `cjxl-e7` | **−7.09%** `[−8.02%, −5.58%]` (`34/35`) | −2.00% `[−3.42%, +0.21%]` (`23/35`) |
| `test-set` (`n=35`) | `jpxl-balanced` vs `cjxl-e7` | **−7.85%** `[−9.98%, −6.03%]` (`35/35`) | **−2.54%** `[−3.45%, −1.10%]` (`27/35`) |
| `test-set` (`n=35`) | `jixel` vs `cjxl-e7` | **−16.42%** `[−19.43%, −14.62%]` (`35/35`) | **−7.38%** `[−8.57%, −4.90%]` (`35/35`) |
| `test-set` (`n=35`) | `jpxl-fast` vs `jixel` | +13.82% `[+12.75%, +15.30%]` (`0/35`) | +6.21% `[+4.01%, +9.19%]` (`4/35`) |
| `test-set` (`n=35`) | `jpxl-balanced` vs `jixel` | +12.79% `[+11.95%, +14.69%]` (`0/35`) | +5.78% `[+3.82%, +7.48%]` (`4/35`) |
| **Combined (`n=53`)** | `jpxl-fast` vs `cjxl-e7` | **−7.03%** `[−7.63%, −5.84%]` (`52/53`) | −0.84% `[−2.02%, +0.21%]` (`33/53`) |
| **Combined (`n=53`)** | `jpxl-balanced` vs `cjxl-e7` | **−7.19%** `[−8.18%, −6.20%]` (`53/53`) | **−1.34%** `[−2.54%, −0.27%]` (`37/53`) |
| **Combined (`n=53`)** | `jixel` vs `cjxl-e7` | **−16.19%** `[−17.02%, −15.21%]` (`53/53`) | **−6.65%** `[−8.29%, −5.39%]` (`53/53`) |
| **Combined (`n=53`)** | `jpxl-fast` vs `jixel` | +14.62% `[+13.82%, +16.29%]` (`0/53`) | +8.36% `[+6.11%, +9.63%]` (`4/53`) |
| **Combined (`n=53`)** | `jpxl-balanced` vs `jixel` | +14.09% `[+13.05%, +15.56%]` (`0/53`) | +7.06% `[+5.50%, +8.51%]` (`4/53`) |

### Throughput (`d=1.0` / `bpp=1.0`, 4 threads)

- **Kodak (`n=18`):** `cjxl-e7` `4.38 MP/s`, `jixel` `3.53 MP/s`, `jpxl-fast` `2.74 MP/s`, `jpxl-balanced` `2.54 MP/s`.
- **`test-set` (`n=40`):** `jixel` **`5.71 MP/s`**, `cjxl-e7` `5.35 MP/s`, `jpxl-fast` `4.46 MP/s`, `jpxl-balanced` `4.25 MP/s`.
- **Combined (`n=58`):** `cjxl-e7` `4.79 MP/s`, `jixel` `4.74 MP/s`, `jpxl-fast` `3.39 MP/s`, `jpxl-balanced` `2.87 MP/s`.

### Clean True Peak RSS Spot-Check (lightweight parent, no fork-floor inflation)

| Image | MP | `cjxl-e7` (`-d 1.0`) | `jixel` (`d=1.0`) | `jpxl-fast` (`bpp=1.0`) | `jpxl-bal` (`bpp=1.0`) | `jpxl-q85-fast` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kodim01` | 0.4 | 38.4 MiB | **26.9 MiB** | 41.3 MiB | 41.6 MiB | 85.8 MiB |
| `ts_04` | 6.8 | 298.7 MiB | **140.7 MiB** | 528.1 MiB | 494.1 MiB | 1,011.4 MiB |
| `ts_39` (`Arbeiterstadt`) | 15.5 | 424.0 MiB | **288.6 MiB** | 1,255.5 MiB | 1,114.9 MiB | 1,718.1 MiB |
| `ts_07` | 34.0 | **583.7 MiB** | 598.3 MiB | 2,230.2 MiB | 2,571.8 MiB | 3,628.5 MiB |

*(Note: in the main JSONL run, `180.1 MiB` reflects the parent Python `numpy`/`PIL` fork floor; only the table above and JSONL readings `> 180.1 MiB` represent true child peak RSS.)*

## 4. Next Recommended Steps

1. **P4 `#memory` (biggest remaining gap):** stream/group-scope VarDCT planning and forward transforms rather than holding full-resolution `PreparedFrame` + `precond_frame` + `DenseForwardBank` across all LF groups simultaneously (`jpxl` is ~3–4× `cjxl`/`jixel` RSS at 15–34 MP).
2. **Perceptual `streamed.rs` (`ALL_MAPS = 5`):** eliminate the `+9–25%` wall cost of `PlanesOnly` vs `Moments` so low-RSS quality scoring is also fast.
3. **P5 Modular:** gate `!fast_lz77` retries in `modular/mod.rs` on actual LZ77 match/savings count so `m-5..m-9` photos gain the same `~7–10×` speedup `m-2/m-3` just achieved without losing UI/diagram density.
4. **Compression gap vs `jixel`:** clean-room study of why `jixel` clears `−16.2%` SSIM2 / `−6.7%` BA3 vs `cjxl-e7` (without reading `jixel`/`libjxl` source) — candidate levers are RD-optimal quantization / dead-zone / CfL / adaptive quant / entropy context modeling.
