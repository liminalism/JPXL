# CHANGELOG

Released, user-visible changes only. One line per change, newest release first.

**Not** for: work in progress (AKR and `docs/generated/ACTIVE-WORK.md`),
experiments and hypotheses (`docs/experiments/`), benchmark reports (AKR
observations and `.agent/scratch/`), clause coverage (`CONFORMANCE.md`), or
internal refactors with no observable effect. The previous project's changelog
reached 6,965 lines by ignoring this rule and became unreadable. Git preserves
history; this file preserves signal.

Format: [Keep a Changelog](https://keepachangelog.com/), semantic versioning.

## Unreleased

## [0.5.0] - 2026-12-24

- **VarDCT compression & R-D overhaul (`Fast`, `Balanced`, and bounded `Effort::Quality`):** promoted `CalibratedV2` dequantization, custom LF dequant + CSF cover + frequency-ramped HF dead-zone, VarDCT LF `Predictor::Weighted` + property 15, per-cluster 17-config `HybridUint` polish, and bounded multi-axis `Effort::Quality` (behind `--features quality-effort`). On the 53-image blind holdout (`18` Kodak + `35` `test-set`), `0.5.0` beats `cjxl -e 7` across all three lossy efforts on both SSIMULACRA2 (**−10.03%** Fast, **−9.82%** Balanced, **−10.52%** Quality; **53/53** wins each) and Butteraugli 3-norm (**−4.39%** / **−4.67%** / **−4.73%**; **49–51/53** wins).
- **VarDCT speed, memory & perceptual SIMD (P4):** added bit-identical AVX2 kernels for perceptual XYB conversion, 2× downscaling, batched vertical Gaussian blur, and Gaborish; strip-streamed `PlanRenderer` / Scale-0 scoring; zero-Jensen linear-light surrogate verification on `Fast` (keeping `Balanced` 100% canonical Scale-0 verified); compact RGBA/HF arenas, band-streamed CfL/quantize, and a post-R-D retrained `qpv2` case table. On the 32-image 5-pair ABBA P0 panel (4 threads vs `cjxl v0.13.0 -e 7`), median speedup reaches **1.288×** (`b-fast-1.0`), **1.142×** (`b-balanced-1.0`), **1.227×** (`q-fast-85`), and **0.960×** (`q-balanced-85`) with **0.756×–1.142×** median peak RSS and `15/15` cross-thread/AVX2 bit-identity.
- **Adaptive lossless Modular default (P5 closed):** promoted `Effort::ADAPTIVE` as the default lossless Modular operating point alongside wave-streamed Modular RSS, Table H.4 previous-channel properties `16..19`, and LZ77/section-store gating. On the 32-image P0 lossless replay (`32/32` sample-exact via `djxl` and `jpxl`), `Effort::ADAPTIVE` reaches **1.048×** median speed vs `cjxl -d 0 -e 7` with **0.8273×** geomean bytes (every class `<= 1.0421×`) and **0.706×** median peak RSS; `--effort 7` reaches **0.8148×** geomean bytes.
- **Alpha `--bpp` rate-target closure:** added `alpha == 0` invisible-RGB silencing, upgraded/cached extra-channel Modular writing, and closed-loop exact-endpoint DPCM fallback when lossless alpha exceeds 60% of the byte budget (`32/32` pass on `b-fast-1.0` and `b-balanced-1.0`).

## [0.4.1] - 2026-12-20

- **VarDCT compression now beats `cjxl -e 7` across all four lossy tracks (P3 promoted):** fixed intra-8×8 Parseval cover scaling, pruned redundant rectangular/`Dct4x4` cover families, repaired `< 4 KiB` / rescue rate-search fallbacks, and upgraded `Fast` to square hierarchical transforms (`Dct8x8`/`16x16`/`32x32`) + CfL. On the sealed 20-family botanical holdout, `0.4.1` wins **80/80 (100%)** against `cjxl -e 7` (`b-fast −7.80%`, `b-balanced −6.80%`, `q-fast −8.92%`, `q-balanced −9.31%`); across all 97 development images, every prespecified class clears `<= +5%` with `−9.23%` to `−10.50%` overall median BD-rate (`96%–99%` win rates) and improved Butteraugli vs `0.4.0`.
- **Text, UI, and Modular LZ77 overhaul:** replaced median-cut colour reduction with deterministic 3D Ward/Wu variance-minimizing splits + weighted Lloyd refinement + dominant-mode snapping; added budget/score-bisected `[4..512]` palette routing on both `--bpp` and `--quality` with `1024×1024` groups and `palette_fast` planning; upgraded Modular residual LZ77 to `HybridUintConfig(4, 0, 0)` (max copy `1,048,578`), 64K hash buckets, 256-row lookback, and `Predictor::Zero` on compact palettes (`<= 512`). Turns `ui_patches` from `+42.3%` to `−36.2%` (`--bpp`) / `−41.7%` (`--quality`) and `edge_text_on_flat_1024` from `+97.0%` to `−37.7%` (`--quality`) / lossless at `1.0 bpp`.
- **Verified-quality speed & floor reliability (P2 promoted):** added exact probe/render/metric optimizations, AVX2 forward DCTs, parallel request-masked `AnalysisAtlas`, and a smooth `Q > 80` SSIMULACRA2 safety cushion (leaving `Q <= 80` and `Q >= 99.5` unchanged). Cuts independent below-target Quality misses by **−61.6% Fast / −61.4% Balanced** across the 117-image panel (**−100%** on the 20 holdout families), cuts paired Q85 wall by **−55.5% Balanced / −17.6% Fast** on holdout vs `0.4.0` (with `32/32` bit-identity across threads and AVX2/scalar), and beats `cjxl -e 7` wall time on 15.5 MP `nat_arbeiterstadt` at `1.0 bpp` (**1.29× Fast / 1.21× Balanced**).

## [0.4.0] - 2026-12-17

- **100% official ISO/IEC 18181-3 conformance (40/40):** all 39 pinned official conformance streams (including `cafe`/`cafe_5` via J.2 chroma-subsampled `do_YCbCr`, `lossless_pfm` with 0.0 peak error, `grayscale_public_university`, and all 5 animation cases) plus PR #48 `mul_no_extra_channels` pass their published thresholds.
- **Streaming animations & embedded previews:** added `FrameDecoder`, `decode_frames`, `decode_first_frame`, `decode_preview`, `DecodedSequence`, `DecodedFrame`, `FrameDuration`, and `DecodeError::MultipleFrames` (keeping `decode()` strict for still images), plus CLI `--frame`, `--all-frames`, and `--preview`.
- **Part 2 `brob` decompression & lossless JPEG-1 recompression/reconstruction:** added pure-Rust `brotli-decompressor`/`brotli` support for `brob` boxes and `jbrd` streams (`recompress_jpeg`, `reconstruct_jpeg`, CLI `--lossless-jpeg`, `--reconstruct-jpeg`, and automatic `.jpg` reconstruction), verified 100% byte-exact bidirectionally against `cjxl`/`djxl` v0.13.0 across 172 valid JPEGs (including 3-component RGB, `ffmpeg` redundant 2× sampling, `0xFF` fill bytes, and multi-chunk ICC).
- **Alpha & lossy greyscale encoding:** CLI now preserves alpha channels natively by default on both lossless and lossy paths (`--background` remains optional for explicit flattening), and lossy VarDCT now encodes 8- and 16-bit greyscale directly.
- **Opt-in HDR display tone mapping:** added BT.2100 PQ/HLG transfer functions, BT.2020/P3/sRGB gamut conversion, and `Rec2408`/`Reinhard`/`Hable` display tone mapping (`DecodedImage::tone_map_to_srgb`, `Decoder::with_tone_mapping`, `Decoder::with_display_nits`, CLI `--tone-map` and `--display-nits`), leaving default conformance decoding as-stored.
- **Default text/UI routing & retrained `ssimulacra2-jpxl-2` quality predictor:** promoted text/UI routing to default-on (`--no-text-routing` / `with_text_routing(false)` opts out; −57.4% geometric-mean UI/diagram bytes with 0 photo false positives), added opt-in `--perceptual-metric hybrid`, and retrained the one-shot predictor (`24 → 75` real + synthetic cases; −53.4% blind MAE, zero `rescued_fresh_structure` fallbacks).
- **Major encode & decode speed and memory wins:** 8-bit decode now beats `djxl v0.13.0` on **6/6 tested PPM streams** (**75.8–79.0 MP/s** VarDCT with **58–60 MB** peak RSS vs `djxl` 72.4–75.3 MP/s and 76 MB; **14.8–88.5 MP/s** Modular with **14–49 MB** peak RSS vs `djxl` 13.9–54.3 MP/s and 24–85 MB) via zero-barrier VarDCT row bands, 2D tiled Gaborish/EPF, AVX2 small IDCTs/XYB→sRGB8, and zero-barrier Modular RGB8 streaming; Modular effort-1 encode is **4×–6× faster** (`4.2–4.7 MP/s`, beating `cjxl -d 0 -e 7` on 3/4 anchors) with **−500 MB peak RSS**, Modular effort-7 stays **−7.2% smaller than `cjxl -d 0 -e 7`**, and `Balanced` VarDCT matches `cjxl -e 7` on SSIMULACRA2 BD-rate (−0.6%).
- **Perceptual crate isolation:** added `jpxl-perceptual/tests/boundary.rs` asserting `default = []` stays codec-free for downstream consumers.

## [0.3.0] - 2026-09-03 (earlier history below)

- 2026-08-25 — Large-frame `--quality` probes are faster: the varblock
  reconstruction and the transfer-curve linearization — previously serial
  on every probe — now run banded across the worker pool with byte-identical
  output at any thread count. On the locked 12 MP anchor at 8 threads the
  quality-mode wall drops 21 % (release), with peak memory and every emitted
  stream unchanged.
- 2026-08-25 — The one-shot crossing predictor is now the default `--quality`
  controller seed: a generated transparent model (`qpv2-st-1`, source +
  DCT8-summary features, trained on 130 image families) picks the first
  fresh plan — its risk-adjusted candidate when confident, its median when
  uncertain — and the bounded navigator continues under the same probe/price
  caps with canonical verification before every emission, so the hard score
  floor is unchanged. Promotion A/B on 441 never-tuned holdout cells: zero
  floor violations on either arm, byte geomean 0.997 (locked 13-image
  holdout) and 0.990 (50 painting families), reconstructions −18% and wall
  −16% on the paintings, 12 MP anchor wall −21%. Known bounded regressions:
  sub-kilobyte saturated fixtures (worst +131 bytes) and target-95 cells
  (≤1.12× with higher achieved scores). Build `jpxl-encode-policy` without
  default features for the legacy table-seeded controller.
- 2026-08-24 — Quality trace schema is now `jpxl.quality-trace/2`: adds a
  whole-search `work` block (pixel plans, reconstructions, metric
  evaluations, entropy trainings, emissions — policy trials and the reducer
  included), a shadow `prediction` block (null until a generated crossing
  model is present), and a `transform_features` block (null unless the
  research budget asked for it). `/1` traces stay readable by the harness.
  New calibration tooling: `jpxl quality-ladder` (fresh production-policy
  pixel plans at pinned effective scales, canonically scored, optionally
  exact-priced, as JSONL), `jpxl features --transform-summary` (DCT8-derived
  transform features), and `tools/quality_oracle_labels.py` /
  `tools/quality_predictor_v2.py` (oracle-label sweeps over the full
  effective ladder and the trained crossing predictor). The quality-corpus
  manifest gains `family_id`/`variant_id`/`generator_family`/
  `source_capture_id`, and the fixture generator fails if any image family
  crosses a split.
- 2026-08-24 — The `--quality` score is now a hard floor at the public
  surface: an encode whose bounded search cannot verify the requested score
  fails (`quality target not met` on stderr, exit 1, no output file) instead
  of writing an under-target stream with exit 0. `--quality-fallback
  lossless` emits a mathematically lossless stream instead
  (`status=fallback_lossless`); `--quality-fallback best-effort` emits the
  finest verified under-target stream with its true `saturated_top` /
  `under_target_work_cap` status (the previous behavior, now explicit). The
  `jpxl` facade gained `Error::TargetNotMet(QualityMiss)`, `QualityFallback`,
  and `Encoder::with_quality_fallback`; a refused encode still appends its
  `JPXL_QUALITY_TRACE` record, and every met-path stream is byte-identical.
- 2026-08-22 — Lossy encoding now leads with quality: `jpxl encode --quality
  [N]` (alias `--ssimulacra2`, `--lossy`) sets a minimum SSIMULACRA2 score
  (0..100, 100 = lossless); `--bpp`, `--target-bytes`, and the new
  `--global-scale` are expert modes, and the four are mutually exclusive.
  `--effort` now also takes `fast`/`balanced` for the lossy effort. A score
  below 100 runs the perceptual quality controller (see the next entry); 100
  routes to the lossless path. Rate-mode output is unchanged (byte-identical).
- 2026-08-22 — Perceptual quality controller: `--quality N` emits the smallest
  stream whose reconstructed pixels score at least N on the in-tree
  SSIMULACRA2 (`jpxl-perceptual`, clean-room, deterministic across worker
  counts), scored from the plan without decoding (`jpxl-plan-render`). Fast
  spends at most 3 scored probes and 2 exact prices, Balanced 5 and 3; the
  printed `quality_target=… achieved=… status=…` line and the optional
  `JPXL_QUALITY_TRACE=<path>` JSONL trace report what was verified. Below-
  target output is never silent: `saturated_top` / `under_target_work_cap`
  name it.
- 2026-08-22 — Behind the `quality-effort` build feature, the Quality effort's
  perceptual search runs a bounded policy bank (chroma QM, `quant_lf`, EPF,
  CfL, truncation lambda; coordinate descent sharing one candidate context and
  the baseline cover/CfL) and a terminal coefficient reducer that spends the
  score reserve on bytes (finalist-priced last-nonzero removals, each batch
  re-verified by the canonical score). Both are measured and kept off for
  Fast and Balanced: bytes fall 0.4–1.8 % but wall rises past the +25 %
  budget (AKR evidence `pqc-pr5b-structure-reuse`, `pqc-pr7-dev-split`).
  Quality-mode chroma QM is now a per-preset constant, never a per-bitrate
  branch; Fast and Balanced rate-mode streams are byte-identical.
- 2026-08-22 — The `jpxl` facade gained `with_ssimulacra2_score`,
  `with_global_scale`, `with_effort(Effort)`, `with_lossless_effort`, and
  `encode_rgb8_reported` / `encode_rgb16_reported` returning an `EncodeReport`;
  `Preset`/`with_preset` are replaced by `Effort`/`with_effort`.
- 2026-08-20 — Added the dependency-light `jpxl` facade with safe-default
  decoding and builder-based lossless or target-rate encoding from interleaved
  8/16-bit RGB and greyscale buffers.
- 2026-08-20 — The `jpxl` CLI now reads and writes PNG, JPEG, WebP, TIFF, BMP,
  GIF, ICO, TGA, QOI, PGM, and PPM; supports stdin/stdout, 16-bit-preserving
  outputs, alpha-preserving decode, and explicit transparency flattening.
- 2026-08-02 — Repository scaffolded. Nothing released yet.
