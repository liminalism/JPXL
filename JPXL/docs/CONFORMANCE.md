> **Plan of record: AKR.** Milestones, decisions, policies, constraints and the experiment
> findings now live in the AKR ledger (`.akr/`) and its generated views under
> `docs/generated/`. This file is retained as a working log / legacy reference — not the
> authoritative plan. See `AGENTS.md` and `docs/generated/ROADMAP.md`.
# CONFORMANCE

What JPXL supports and the tests that prove it. One row per feature or clause
group. A row may only claim "supported" when a named, passing test backs it —
"the code exists" is not support, and "it decodes without error" is not
correctness.

Every lossy row must state which contract applies (bit-exact vs. Part 3
peak-error class; see the bit-exactness contract table in `PLAN.md`).

Clause numbers cite the published Parts (1/2/3) — see `STANDARDS_INDEX.md`.

Last reviewed: 2026-12-17.

## Status

| Clause | Feature | Contract | Test | Status |
| --- | --- | --- | --- | --- |
| Annex C | Entropy decoding (prefix, rANS, hybrid-uint, LZ77, clustering) | Bit-exact | `jpxl-entropy` unit + property suites; every downstream decode | Supported |
| D, E | SizeHeader / ImageMetadata / extra-channel headers / AnimationHeader / PreviewHeader | Bit-exact | `smoke`, header unit tests, `e2e_animation`, oracle cross-checks | Supported |
| E.4 | Compressed ICC | Bit-exact | fixtures 30–36 byte-exact vs `djxl --orig_icc_out` | Supported |
| F, G | FrameHeader / TOC / permutation / sections | Bit-exact | multi-section fixtures in `e2e_lossless` | Supported |
| Annex H | Modular (MA trees, all predictors incl. H.5 weighted, RCT, palette, Squeeze, FP16/FP32) | Bit-exact (samples) | `e2e_lossless` 19/19, corpus `lossless_pfm` (peak 0.0), zero ignores | Supported |
| Annex I | VarDCT (all decoded transform types, dequant, CfL, multi-pass) | Part 3 class per test | `e2e_vardct` 13/13, `e2e_progressive` 6/6, corpus `grayscale_public_university`, zero ignores | Supported |
| I.2.4 | `RAW` dequantization matrices (inline modular sub-bitstream) | Part 3 class | corpus `bench_oriented_brg`/`_5`, `grayscale_jpeg`/`_5`, `cafe`/`_5` | Supported |
| G.1.3/G.2.3/G.4.2 | Extra channels in kVarDCT & kModular frames | Part 3 class; alpha itself lossless round-trip | `e2e_alpha` ladder 80–84 + corpus `alpha_*` + `mul_no_extra_channels` | Supported |
| F.2, Table F.8 | Multi-frame compositing (all five blend modes), streaming animations & multi-page (`decode_frames`, `FrameDecoder`), embedded previews (`decode_preview`) | Part 3 class per presented frame | corpus `blendmodes`/`_5`, `mul_no_extra_channels`, all 5 animation streams (`animation_icos4d`/`_5`, `animation_newtons_cradle`, `animation_spline`/`_5`), `e2e_animation.rs` | Supported (`decode()` intentionally returns `MultipleFrames` for animations) |
| G.2.2, F.2 | kLFFrame + `kUseLfFrame`, multi-pass accumulation, `kSkipProgressive` | Part 3 class | `e2e_progressive` ladder 70–74 + corpus | Supported |
| Annex J | Gaborish, EPF, J.2 chroma-subsampled `do_YCbCr` upsampling | Part 3 with-filters class | filters-on fixtures 52/53/56, corpus `cafe`/`cafe_5` | Supported |
| K.2, L.4 | Frame + extra-channel upsampling (2/4/8, default and custom weights) in both `kVarDCT` and `kModular` frames | Part 3 class | `e2e_upsampling` ladder 90–95, corpus `upsampling`/`_5`, `e2e_modular_displayed` | Supported |
| F.2 | Cropped displayed frames (negative origins, any-edge overhang) | Part 3 class | corpus `spot`/`cmyk_layers`/`sunset_logo`, `CropRect` unit tests | Supported |
| D.3.2, Table D.4 | Orientation (all 8), integer + float planes, previews | Bit-exact rearrangement | `e2e_layers` ladder 100–109, `e2e_animation`, all 8 vs `djxl` | Supported |
| D.3.6 | kBlack / kSpotColour extra channels | Graded as stored (18181-3 §4.1.2) | corpus `spot` (6ch) / `cmyk_layers` (5ch) | Supported; spot-colour rendering not performed (references don't) |
| K.3 | Patches incl. per-channel-group alpha blending, `kReferenceOnly` reference frames | Part 3 class | corpus `bike`/`_5`/`progressive`/`patches`/`_5`/`patches_lossless` | Supported for `kVarDCT` and displayed `kModular` frames (non-displayed `kModular` LF/ref frames refused) |
| K.4 | Splines rendering | Part 3 class | corpus `animation_spline`/`animation_spline_5` | Supported |
| K.5 | Noise synthesis (`NoiseParameters` LUT, `XorShift128Plus`/`SplitMix64`, K.5.2 rendering) | Part 3 class | corpus `noise`/`noise_5` (peak 4.9e-5 vs 0.004), fixture 110, `e2e_noise.rs` | Supported in `kVarDCT` frames with `upsampling == 1`; `kModular`/LF/ref/upsampled noise refused |
| L.2.2 | `kModular` pre-step for displayed `xyb_encoded` frame | Tolerance | corpus `bicycles`, `e2e_modular_displayed.rs` | Supported |
| L.2 | XYB inverse, transfer functions (sRGB, Rec.709, Linear, Gamma, BT.2100 PQ & HLG), gamut matrices (BT.2020/P3/sRGB), opt-in HDR display tone mapping (`Rec2408`/`Reinhard`/`Hable`) | Tolerance (as-stored default per Part 3 §4.1.2) | `color.rs`, `tone_map.rs`, `decode.rs` HDR tests, facade & CLI tests, corpus | Supported |
| L.3 | `do_YCbCr` colour reconstruction in `kVarDCT` and `kModular` frames; direct 3-component non-YCbCr RGB VarDCT decode | Tolerance | corpus `bench_oriented_brg`/`_5`, `grayscale_jpeg`/`_5`, `cafe`/`_5`, `e2e_ycbcr.rs` (`adobe_rgb_vardct_pixel_decode_matches_djxl`) | Supported |
| Part 2 §8–9, Annex A | Box parser, `jxlc`/`jxlp`, `brob` Brotli decompression, `jbrd` lossless JPEG-1 reconstruction & recompression | Bit-exact framing & byte-exact JPEG-1 | `container` suite, `jpxl-jpeg` (incl. 4-comp CMYK/YCCK roundtrip), `e2e_jpeg_reconstruct.rs`, `e2e_jpeg_recompress.rs`, `cli_jpeg.rs`, 180-JPEG bidirectional sweep (172/172 valid + 168/168 `cjxl->jpxl` byte-exact) | Supported (1- and 3-component JPEGs: YCbCr 4:4:4/4:2:2/4:4:0/4:2:0, redundant 2× sampling, 3-comp RGB, `0xFF` fill bytes; 4-comp CMYK normatively refused per 18181-1 VarDCT 3-channel limit, matching `cjxl`) |
| — | Encoder, lossless Modular (gray/RGB/RGBA 8 & 16-bit; RCT / exact palette / Squeeze; multi-section; ANS + LZ77 + MA trees) | Exact samples | self + `djxl` + `jxl-oxide` + Track E/E-v2 100% exact | Supported (beats `cjxl -d 0 -e 7` by −7.2% at e7 and beats `cjxl -d 0 -e 7` speed at e1 on 3/4 anchors) |
| — | Encoder, lossy VarDCT (RGB8/16, RGBA8/16, greyscale 8/16; DCT 8/16/32, CfL, AQ, clustering, Gaborish/EPF, perceptual `--quality` controller w/ 75-case `ssimulacra2-jpxl-2` predictor, default-on text routing, opt-in `--perceptual-metric hybrid`) | Decoders agree within quantization; verified `ssimulacra2-jpxl-2` floor | `vardct_oracle.rs`, `vardct_roundtrip.rs`, `rate_loop.rs`, `cli_jpeg.rs`, Colab Tracks A–D & A-v2/B-v2 (`Balanced` −0.6% vs `cjxl -e 7`) | Supported |

Refused (typed `Unsupported`, never guessed): `lf_level > 1`, `kVarDCT` LF
frames, noise combined with K.2 upsampling, noise in `kModular`/LF/ref-only
frames, patches in non-displayed `kModular` frames, and 4-component CMYK/YCCK
`jbrd` JPEG-1 recompression/reconstruction (normatively impossible in 18181-1
3-channel VarDCT; `jpxl-jpeg` itself round-trips 4-component CMYK/YCCK JPEGs
byte-exactly).

## Official conformance corpus

Cloned by `tools/fetch-conformance.sh` (or, natively on Windows,
`tools/fetch-conformance.ps1` — same pinned commit, no WSL) into
`tests/fixtures/conformance/`,
pinned by the checkout's commit. That clone brings `input.jxl`, `test.json`
and a preview `ref.png` for every test case, but the corpus's own big
reference files — `reference_image.npy`, `reference_preview.npy`,
`original.icc`, `reference.icc` — are `.gitignore`d and are fetched
separately by the corpus's own
`tests/fixtures/conformance/scripts/download_and_symlink_using_curl.sh`
(network, content-addressed by sha256, no `gsutil` dependency). Run that
script from `tests/fixtures/conformance/` after cloning; it downloads the
Google-Cloud-Storage object pool once into `.objects/` and symlinks each
test case's files in from there.

On native Windows, if one of those links appears as a small `IntxLNK` file
rather than a usable symlink, run
`tools/materialize-conformance-links.ps1`. It performs no network access: it
repairs each testcase name as an NTFS hard link to an already present
same-SHA reference or `.objects` payload, and falls back to a copy only when a
hard link is unavailable.

| Stream set | Revision | Result |
| --- | --- | --- |
| `tests/fixtures/conformance/` | pinned commit + PR #48 (`mul_no_extra_channels`) | **100% official ISO/IEC 18181-3 conformance: all 39/39 pinned corpus cases plus PR #48 `mul_no_extra_channels` (40/40) pass their own `test.json` thresholds against JPXL's decoder**, zero ignores. Includes all 34 still-image cases (`cafe`/`cafe_5` via J.2 chroma upsampling, `lossless_pfm` with peak 0.0, `grayscale_public_university`, `mul_no_extra_channels`, etc.) and all 5 animation cases (`animation_icos4d`/`_5`, `animation_newtons_cradle`, `animation_spline`/`_5`, verified frame-by-frame against every reference frame and timing header). Additionally, `cafe`, `bench_oriented_brg`, and `grayscale_jpeg` pass byte-exact `jbrd` JPEG-1 reconstruction and bidirectional recompression against `cjxl`/`djxl` v0.13.0 (`e2e_jpeg_reconstruct.rs`, `e2e_jpeg_recompress.rs`, `cli_jpeg.rs`). |

### Part 3 §4.2 grading (18181-3 §4.1.2 / §4.2 / §4.3)

`jpxl-conformance::metrics` implements the comparison Part 3 specifies for
image similarity, used both for the corpus above and for the handmade VarDCT
fixtures (50+):

* Samples are compared as `f32` on the **nominal `[0, 1]` scale, with no
  clipping** — a value outside that range (out-of-gamut, or before display
  mapping) is compared exactly as stored, never clamped first.
* Comparison is **per channel**: [`FloatImage`] holds samples C-order as
  `(frames, height, width, channels)`, matching the corpus's `.npy` layout
  and what `djxl --output_format npy` emits (verified against a real decode
  — magic `\x93NUMPY`, version `1.0`, dtype `<f4`, `fortran_order: False`).
* Three conditions, all required (§4.2):
  1. Dimensions, frame count and channel count are identical
     (`FloatImage::same_shape`).
  2. **Peak error**: the largest `|D − R|` over every sample, at most a
     stated threshold.
  3. **Per-channel RMSE**: `sqrt(mean((D − R)^2))` within each channel, at
     most a stated threshold.
* Thresholds come from each test case's `test.json` (`peak_error`,
  `rms_error` per frame) or, for handmade fixtures, from Annex A Table A.1's
  classes: VarDCT/Modular with filters is peak `0.06` / RMSE `0.02`; without
  filters, peak `0.004` / RMSE `1e-5`.

`FloatImage::from_npy` is a hand-rolled reader for the NPY subset §4.1.2
defines and djxl emits (version 1.0 header, little-endian `f32`, C-order,
rank-4 shape) — not a general NPY reader. `similarity()` returns the peak
and per-channel figures; `Similarity::conforms(peak_t, rmse_t)` applies a
class's thresholds. See `crates/jpxl-conformance/src/metrics.rs` for the
implementation and its unit tests (including a hand-computed RMSE case and
the verified djxl header layout).

## Malformed-input coverage

Decode paths are attacker-facing. Every rejection case gets a row: what is
malformed, and that JPXL rejects it without panic, unbounded allocation, or
unbounded CPU.

| Case | Expected | Status |
| --- | --- | --- |
| — | — | not started |
