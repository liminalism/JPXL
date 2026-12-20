# Encoder P2/P3 Sealed Holdout Promotion Verification (v0.4.1)

**Promoted.** Built verbatim from commit `c548949b0f4a74ea66921af5f7403f0fd2349904`, the candidate achieved an **80/80 (100%) win sweep** against `cjxl -e 7` across all four tracks of the predeclared 20-family botanical holdout, **0/240 independent Quality misses (`−100%`)**, **0 failures**, **0 byte-cap overshoots**, and **32/32 SHA-256 bit-identity** across thread counts and scalar/AVX2 dispatch.

## Provenance

- **Commit:** `c548949b0f4a74ea66921af5f7403f0fd2349904`
- **Host:** Single high-memory Colab CPU session (`p3holdout`, 4 threads, terminated immediately after capture)
- **Candidate binary (`jpxl_cand`, `--release --locked`):** `sha256 = 6b7df302e3c5740b69c8737fad0c7d5d215606a0e9c06a72a073204ef677b8fc`
- **P0/P1 control binary (`jp_p0`):** `sha256 = b4e9b5a40d5c716c6c43662f291255800d349d6b8b40c6bab3ac737fa57538ee`
- **Raw holdout log:** `.agent/scratch/enc-p6/p3_holdout.jsonl` (`520` rows across 20 holdout families: `daisy_07..10`, `dandelion_07..10`, `roses_07..10`, `sunflowers_07..10`, `tulips_07..10`)

## Sealed 20-Family Botanical Holdout Results (All 4 Tracks)

| Track | Wins vs `cjxl -e 7` | Median BD-rate (95% CI) | Mean BD-rate | Worst Holdout Family | vs P0 `jpxl` | Contract B BA3 / BAmax vs P0 | Quality Misses (P0 → Cand) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `b-fast` (`--bpp`) | **20/20 (100%)** | **−7.80%** `[−11.64%, −6.83%]` | −9.38% | `daisy_10` (−3.18%) | −4.57% (17/20) | 0.9802× / 0.9983× | — (0 overshoots) |
| `b-balanced` (`--bpp`) | **20/20 (100%)** | **−6.80%** `[−9.68%, −5.48%]` | −7.78% | `roses_10` (−4.20%) | −22.75% (17/20) | 0.9043× / 0.8286× | — (0 overshoots) |
| `q-fast` (`--quality`) | **20/20 (100%)** | **−8.92%** `[−10.32%, −7.98%]` | −9.46% | `daisy_10` (−4.47%) | −3.98% (17/20) | 0.9606× / 0.9824× | **13 → 0 (−100.0%)** |
| `q-balanced` (`--quality`) | **20/20 (100%)** | **−9.31%** `[−10.23%, −7.41%]` | −9.24% | `daisy_10` (−4.96%) | −6.69% (20/20) | 0.9797× / 0.9233× | **8 → 0 (−100.0%)** |

Combined 117-image Quality-floor panel (`97` dev + `20` holdout, `702` requests/preset):
- **Fast:** `99` P0 misses (`66` Q95) → **`38`** (`14` Q95), **−61.6%** reduction (normal-dim max deficit `3.18`; short-image `256×80` `art_13_ac4be6ee` tracked separately).
- **Balanced:** `101` P0 misses (`63` Q95) → **`39`** (`13` Q95), **−61.4%** reduction (max deficit `18.00` vs P0 `19.43`; normal-dim `3.29`).

## Determinism / Bit-Identity Matrix

Tested 4 holdout families × 2 presets (`fast`, `balanced`) × 2 modes (`--bpp 1.0`, `--quality 85`) across 1 vs 4 threads and AVX2 vs `JPXL_DISABLE_AVX2=1`: **32/32 exact SHA-256 matches**.

## Same-Host Paired ABBA×2 Q85 Speedup vs P0/P1 Control (20 Holdout Families, 4 Threads)

| Preset | Median Wall Ratio (`cand / P0_P1`) | Speedup | 95% Bootstrap CI | p95 Wall (P0 → Cand) |
| --- | ---: | ---: | --- | ---: |
| Fast (now incl. `SQUARE_TRANSFORMS` + CfL) | **0.824×** | **+17.6%** | `[0.779×, 0.867×]` | 74.5 ms → **60.5 ms** |
| Balanced | **0.445×** | **+55.5%** | `[0.402×, 0.513×]` | 206.3 ms → **104.5 ms** |

Note: Pure exact-probe Q85 acceleration (Passes 1–3c, `2026-12-20-encoder-p2-exact-speed`) cut Q85 wall by **−29.0% Fast** and **−34.0% Balanced** with 756/756 bit-identical streams; Pass 6's promotion of `SQUARE_TRANSFORMS` + CfL on Fast traded part of that Fast headroom for −4% to −55% BD-rate gains across gradients, saturation, edges, and photos while still beating P0/P1 by 17.6% on holdout Q85 and beating `cjxl -e 7` by 1.29× on 15.5 MP `nat_arbeiterstadt` 1.0 bpp.
