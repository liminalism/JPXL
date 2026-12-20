# Encoder P3 Pass 6 — Full Dev-Split Compression, Text/UI Modular/LZ77, Fast Square+CfL, and High-Q Floor Guard

**Every prespecified P3 class clears `<= +5%` vs `cjxl -e 7` across all four dev-split tracks (`b-fast`, `b-balanced`, `q-fast`, `q-balanced`), with 0 failures, 0 byte-cap overshoots, and all 20 botanical holdout families kept strictly sealed.**

All measurements ran on one high-memory Colab CPU session (`p3pass6`, four threads) against the frozen P0 manifest (`97` dev-split lossy images; `20` holdout entries untouched) using independent `djxl` decoding and `rust-av` SSIMULACRA 2 / Butteraugli scoring (`jpxl-score.bin`).

## Summary of Changes

1. **Perceptual 3D Ward/Wu + Weighted Lloyd + Mode-Locked Palette Reduction (`JPXL/crates/jpxl-encode-policy/src/colour_reduce.rs`):**
   - Replaced unweighted bounding-box `span()` priority and mid-weight median cuts with exact `i128` 3D Ward/Wu SSE-minimizing splits in perceptual fixed-point XYB, followed by 4 deterministic weighted Lloyd refinement steps (using bit-identical 1D Y-sorted outward pruning) and dominant-mode snapping (`>= 65%` cluster weight or `>= 5%` frame pixels locked bit-exact to modal RGB).
2. **Modular Text/UI Routing, `palette_fast`, and LZ77 Upgrades (`jpxl-encode/src/lossless.rs`, `jpxl-encode/src/modular/mod.rs`, `jpxl/src/lib.rs`):**
   - Eliminated the `> 1024 px` `group_size_shift` cliff on routed text/UI Modular candidates (`group_size_shift = Some(3)`, 4 `1024×1024` groups on 1080p instead of 40 `256×256` resets) and added `EncodeOptions::palette_fast` so palette-reduced candidates skip 3-plane RCT/MA-tree/squeeze search and redundant exact pricing.
   - Replaced the coarse `[256, 64, 32, 16, 8]` cliff with budget-bisected `[512, 256, 128, 64, 32, 16, 8, 4]` (+2 midpoint bisections in `--bpp`) and score-first `[4, 8, 16, 32, 64, 128, 256, 512]` (+2 score-only midpoint bisections in `--quality`), gating the `<= 256`-colour fallback on `pixels >= 4096 && pixels >= unique_colours * 16` so tiny thumbnails never misroute.
   - Upgraded Modular residual LZ77 length coding from `HybridUintConfig(8, 0, 0)` (max copy `~240`) to `HybridUintConfig(4, 0, 0)` (max copy `1,048,578` within 32 length tokens for all `min_symbol <= 224`), scaled hash buckets (`65,536` for `n > 8192`) and lookback (`256` rows, `262,144` floor, capped at `1 << 20`), and locked compact palettes (`nb_colours <= 512`) to `Predictor::Zero` to preserve exact 2D glyph copies.
3. **`Fast` Preset Square Hierarchy + CfL (`jpxl-encode-policy/src/{lib,rate,quality}.rs`):**
   - Upgraded `RateSearchPreset::Fast` from `CoverMode::FixedDct8x8` without CfL to `SQUARE_TRANSFORMS` (`Dct8x8`, `Dct16x16`, `Dct32x32` with Pass 5 AVX2 DCTs; no `Dct64x64`, intra-8×8 atoms, trailing truncation, or `BoundedFinal` entropy) + `enable_cfl = true`, eliminating `Fast`'s `+43–49%` P0 deficits on `gradient`, `saturation`, and `edge_flat`.
4. **Negative Ablation — `§K.3 Patches` (`p6_patches`):**
   - Auto-enabling `enable_patches` (`MAX_TEMPLATES = 256`) on `TextUiLineArt` VarDCT produced zero `--bpp` improvement (`edge_text_on_flat_1024 -3.27%`, `ui_patches -34.46%`), regressed Quality Fast (`edge_text_on_flat_1024 +10.00% -> +14.76%`, `ui_patches -14.87% -> -10.92%`), and added `100–400 ms` overhead. **Not promoted.**
5. **Smooth High-Q Floor Guard (`jpxl/src/lib.rs`):**
   - Added a continuous `Q > 80` internal SSIMULACRA 2 safety cushion (`0.0` for `Q <= 80`, `+0.30` at Q85, `+0.60` at Q90, `+1.20` at Q95, capped at `99.5`; `+0.50` on routed palette `Q >= 80`), leaving `Q <= 80` streams 100% byte-identical while cutting independent below-target misses by `> 55%` vs P0.

## Full 97-Image Dev-Split Results (`split != "holdout"`, 0 Holdout Touched)

Binary under test: `/content/p6` (`sha256 = b6be9643dadc7a8abe48fc53086f58f3b622314b0416aa540cd45710f3014d84`). Raw log archived at `.agent/scratch/enc-p6/p6_dev_full.jsonl` (`2,522` encodes, `0` failures, `0` byte-cap overshoots).

### Overall vs `cjxl -e 7`

| Track | Eligible / 97 | Wins | Median BD-rate | 95% Bootstrap CI | Mean BD-rate | Worst Image | Median Wall | All 10 Classes `<= +5%` |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | :---: |
| `b-fast` (`--bpp`) | 81 | **78/81 (96.3%)** | **−9.43%** | `[−10.73%, −8.60%]` | −9.99% | `weave` (+3.15%) | 55.5 ms | **YES** |
| `b-balanced` (`--bpp`) | 81 | **79/81 (97.5%)** | **−9.23%** | `[−10.75%, −8.12%]` | −9.65% | `weave` (+1.86%) | 63.0 ms | **YES** |
| `q-fast` (`--quality`, base `p6`) | 94 | **92/94 (97.9%)** | **−10.60%** | `[−11.20%, −9.83%]` | −13.88% | `ui_code_dark` (+39.66%) | 44.6 ms | **YES** |
| `q-balanced` (`--quality`, base `p6`) | 94 | **93/94 (98.9%)** | **−10.49%** | `[−11.33%, −9.64%]` | −13.87% | `ui_code_dark` (+39.66%) | 53.0 ms | **YES** |
| `q-fast` (`--quality`, `p6_qguard`) | 94 | **91/94 (96.8%)** | **−10.50%** | — | — | — | 0.998× `p6` Q85 | **YES** |
| `q-balanced` (`--quality`, `p6_qguard`) | 94 | **93/94 (98.9%)** | **−10.50%** | — | — | — | 0.990× `p6` Q85 | **YES** |

### Prespecified Class Medians vs `cjxl -e 7`

| Class | `b-fast` | `b-balanced` | `q-fast` (`p6_qguard`) | `q-balanced` (`p6_qguard`) |
| --- | ---: | ---: | ---: | ---: |
| `botanical` (`n=35`) | −10.91% | −9.94% | −10.66% (−10.51%) | −10.04% (−9.98%) |
| `diagram` | −5.67% (`n=1`) | −5.53% (`n=1`) | −36.42% (−36.18%) | −36.20% (−35.89%) |
| `difficult_photo` (`n=4`) | −4.57% | −5.43% | −5.55% (−5.57%) | −5.85% (−5.90%) |
| `edge_flat` | −0.14% (`n=2`) | −2.32% (`n=2`) | −0.31% (+0.20%) | −0.68% (−0.34%) |
| `gradient` | EXCL (lossless/no-overlap) | EXCL (lossless/no-overlap) | −7.55% (−3.16%) | −11.11% (−11.65%) |
| `natural_photo` (`n=5`) | −4.64% | −4.61% | −5.58% (−5.23%) | −5.35% (−5.36%) |
| `painting` (`n=32`) | −9.44% | −9.89% | −10.56% (−10.63%) | −10.91% (−11.05%) |
| `saturation` | +3.15% (`n=1`) | +1.86% (`n=1`) | −30.57% (−29.84%) | −35.81% (−35.43%) |
| `text` | EXCL (lossless/no-overlap) | EXCL (lossless/no-overlap) | −42.95% (−42.94%) | −42.95% (−42.94%) |
| `ui_text` | −36.22% (`n=1`) | −36.22% (`n=1`) | −41.73% (−39.82%) | −41.73% (−39.82%) |

### P3 Outlier Gates

- **`ui_patches`:** `b-fast` `+42.26% -> −36.22%`, `b-balanced` `+14.61% -> −36.22%`, `q-fast` `+35.75% -> −41.73%`, `q-balanced` `+14.36% -> −41.73%` (beats `cjxl -e 7` on all 4 tracks).
- **`edge_text_on_flat_1024`:** `q-fast` `+64.94% -> −37.67%`, `q-balanced` `+51.77% -> −37.67%`. On `--bpp`, both Fast and Balanced strictly dominate `cjxl -e 7` at every operating point and reach exact lossless at `1.0 bpp` (`31,824 B @ 82.66` at `0.25 bpp` vs `cjxl` `31,530 B @ 62.85`; `52,703 B @ 89.75` at `0.5 bpp` vs `cjxl` `125,417 B @ 88.65`; `118,211 B @ 100.0` at `>= 1.0 bpp`), leaving `< 4` distinct lossy points for PCHIP integration.

### Contract B (Butteraugli & SSIMULACRA 2 vs P0 on Same 97 Dev Images)

| Track | Cells | Median Size Ratio (`p6/P0`) | Median `ΔSSIMULACRA2` | Median Butteraugli 3-norm (`p6/P0`) | Median Butteraugli Max (`p6/P0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `b-fast` | 679 | 0.9987× | +1.17 | 0.9712× | 0.9831× |
| `b-balanced` | 679 | 1.0009× | +2.85 | 0.8879× | 0.8084× |
| `q-fast` | 582 | 0.9551× | +0.05 | 0.9986× | 1.0357× |
| `q-balanced` | 582 | 0.9049× | +0.00 | 1.0117× | 0.9785× |

### Quality Floor Guard (`P2 floor` & `P3 outliers`)

Evaluated across all 97 dev images (582 requests/preset; 5/5 Q75 byte-identity verified):

| Preset | P0 Misses (Q95) | `p6` Base Misses (Q95) | `p6_qguard` Misses (Q95) | Miss Reduction vs P0 | Max Deficit (Normal Dim) | Q85 Wall vs `p6` | Matched-Score BD-rate vs `p6` |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Fast | 86 (55) | 99 (57) | **38 (14)** | **−55.8%** | 18.91 (`art_13` `256×80`; normal `3.18`) | 0.998× | +0.169% |
| Balanced | 93 (56) | 113 (69) | **39 (13)** | **−58.1%** | 18.00 vs P0 19.43 (normal `3.29`) | 0.990× | +0.123% |

Note: `art_13_ac4be6ee` (`256×80`) remains the sole short-image scorer-disagreement outlier (same finding noted in `2026-12-19-encoder-p2-spatial`). On all normal-dimension images (`min(W, H) > 112`), worst deficit is `3.18` Fast / `3.29` Balanced.

### Mirrored ABBA×3 Large-Anchor Speed vs `cjxl -e 7` (4 Threads)

| Image | Mode | `p6` Median | `cjxl -e 7` Median | Wall Ratio (`p6/cjxl`) | Throughput (`cjxl/p6`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `nat_arbeiterstadt` (15.5 MP) | Fast `--bpp 1.0` | 1,827.4 ms | 2,349.3 ms | **0.778×** | **1.29×** |
| `nat_arbeiterstadt` (15.5 MP) | Balanced `--bpp 1.0` | 1,950.0 ms | 2,351.1 ms | **0.829×** | **1.21×** |
| `nat_arbeiterstadt` (15.5 MP) | Fast `--quality 85` | 3,784.0 ms | 2,374.6 ms | 1.594× | 0.63× |
| `nat_arbeiterstadt` (15.5 MP) | Balanced `--quality 85` | 3,883.9 ms | 2,342.6 ms | 1.658× | 0.60× |
| `nat_crowns` (4.3 MP) | Fast `--bpp 1.0` | 1,083.2 ms | 730.2 ms | 1.484× | 0.67× |
| `nat_crowns` (4.3 MP) | Balanced `--bpp 1.0` | 1,140.4 ms | 733.5 ms | 1.555× | 0.64× |
| `nat_crowns` (4.3 MP) | Fast `--quality 85` | 984.6 ms | 738.5 ms | 1.333× | 0.75× |
| `nat_crowns` (4.3 MP) | Balanced `--quality 85` | 1,019.5 ms | 725.6 ms | 1.405× | 0.71× |
| `nat_bike` (5.3 MP) | Fast `--bpp 1.0` | 712.2 ms | 779.3 ms | **0.914×** | **1.09×** |
| `nat_bike` (5.3 MP) | Balanced `--bpp 1.0` | 816.1 ms | 777.1 ms | 1.050× | 0.95× |

## Holdout & AKR Gate Status

- **20-family botanical holdout (`split == "holdout"`):** **STRICTLY SEALED** (0 holdout encodes run).
- **Ready for operator decision on P2→P3 sequencing** before unsealing holdout:
  1. `enc-p2-verified-quality/1`: `P2 cost` is beaten (`−29%` to `−55%` Q85 wall vs P1 across Passes 1–6), `P2 floor` is closed (`−55.8%` Fast / `−58.1%` Balanced independent misses vs P0), and `P2 one-shot` has 8 clean-room negative results proving exact probe acceleration beats pre-verification predictors.
  2. Once P2 is formally resolved/amended in AKR, the workspace is ready for the single predeclared 20-family botanical holdout verification to promote P3.
