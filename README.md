# JPXL

JPXL is a clean-room, native Rust implementation of JPEG XL (ISO/IEC 18181).
It is a correctness-first decoder and encoder workspace: the decoder follows
the standard, and the encoder is tested against independent decoders rather
than accepted merely because it round-trips through itself.

**Status:** 100% conformant on the official ISO/IEC 18181-3 test suite (39/39
pinned streams plus PR #48 `mul_no_extra_channels` = 40/40) and ready for
application integration. The Rust facade accepts ordinary 8- and 16-bit
RGB/RGBA/greyscale pixel buffers, streams animations and previews, supports
opt-in HDR display tone mapping, and recompresses/reconstructs JPEG-1 files
losslessly; the CLI converts common image formats. Pure-Rust lossless Modular
encoding beats `cjxl -d 0 -e 7` on file size at efforts 5–9 across the mixed
benchmark corpus (and beats `cjxl -d 0 -e 7` on speed at effort 1 on 3 of 4
anchors), `Balanced` VarDCT matches `cjxl -e 7` on SSIMULACRA2 BD-rate
(−0.6% median on the 9-image stratified set), and `cjxl`/`djxl` still lead on
Butteraugli, 8-bit decode speed (~3×), and `Balanced` encode speed.

## Install

```sh
cargo add jpxl          # the library
cargo install jpxl-cli  # the `jpxl` command
```

Pure Rust, no C dependencies and no build script. The workspace publishes as
[`jpxl`](https://crates.io/crates/jpxl) (the facade you should depend on),
[`jpxl-cli`](https://crates.io/crates/jpxl-cli), and the lower-level
`jpxl-decode`, `jpxl-encode`, `jpxl-encode-policy`, `jpxl-core`,
`jpxl-bitstream`, `jpxl-entropy`, `jpxl-perceptual`, `jpxl-plan-render`,
`jpxl-conformance` and `jpxl-jpeg` crates for callers that need syntax-level
or research controls. Every crate is MIT.

## What works today

- **Decoding (100% official ISO/IEC 18181-3 conformance, 40/40):** entropy
  coding, Modular (including K.2 upsampling and L.3 `do_YCbCr`), VarDCT
  (including J.2 chroma-subsampled `do_YCbCr` and 3-component non-YCbCr RGB),
  ICC, Part 2 containers (`jxlc`/`jxlp`/`brob` Brotli-compressed boxes/`jbrd`),
  extra channels (associated/unassociated alpha, spot colours, CMYK `kBlack`),
  blending and compositing (all five blend modes), streaming multi-frame
  animations and multi-page sequences (`decode_frames` / `FrameDecoder`),
  embedded previews (`decode_preview`), progressive LF frames, Gaborish + EPF,
  orientation, patches, splines (K.4), noise synthesis (K.5), XYB, BT.2100
  PQ/HLG transfer functions with opt-in display tone mapping
  (`Decoder::with_tone_mapping` / `--tone-map`), and lossless JPEG-1 bitstream
  reconstruction (`reconstruct_jpeg`).
- **Lossless encoding:** greyscale, RGB, and RGBA (8- and 16-bit, preserving
  non-zero RGB under transparent alpha), reversible colour transform, palette
  and Squeeze transforms, MA trees, ANS/LZ77, multi-section streams, `jxlc`
  containers, and byte-exact lossless JPEG-1 bitstream recompression
  (`recompress_jpeg`, 100% bidirectional interop with `cjxl`/`djxl` v0.13.0
  across 172/172 valid JPEGs including 3-component RGB, `ffmpeg` redundant
  sampling, `0xFF` fill bytes, and multi-chunk ICC).
- **Lossy encoding:** RGB8/RGB16, RGBA8/RGBA16, and greyscale 8/16-bit VarDCT
  with square DCT 8/16/32 transforms, CfL, entropy clustering, default-on
  text/UI routing (`--no-text-routing` to opt out), and a perceptual quality
  controller (`--quality N`, a minimum `ssimulacra2-jpxl-2` floor verified on
  the reconstructed pixels, plus opt-in `--perceptual-metric hybrid` for
  stricter ringing protection), alongside byte-targeted (`--bpp`) and
  fixed-quantizer expert modes.
- **Interoperability:** supported encoder streams and recompressed JPEGs are
  validated by JPXL, `djxl` v0.13.0, and `jxl-oxide`; lossless paths require
  exact samples (and exact bytes for JPEG-1 reconstruction).

The detailed, test-backed feature matrix is in
[JPXL/docs/CONFORMANCE.md](JPXL/docs/CONFORMANCE.md). The project ledger and
generated views under [docs/generated](docs/generated) are the plan of record.

## Deliberate limits

The decoder returns a typed `Unsupported` error for rare, unexercised feature
combinations rather than silently guessing — including `lf_level > 1`,
`kVarDCT` LF frames, noise synthesis inside `kModular` or upsampled frames,
and patches inside non-displayed `kModular` frames. `decode()` intentionally
returns `DecodeError::MultipleFrames` on animations so still-image callers do
not silently discard frames; use `decode_frames()`, `FrameDecoder`, or
`decode_first_frame()` instead. Decoded HDR samples are preserved as-stored by
default per ISO/IEC 18181-3 §4.1.2; pass `--tone-map` / `--display-nits` (or
`Decoder::with_tone_mapping`) for SDR display tone mapping.

On the encoder side, JPXL does not yet encode animations. Lossless `jbrd`
recompression of 4-component CMYK/YCCK JPEGs is intentionally refused per
ISO/IEC 18181-1 (matching `cjxl`: VarDCT is 3-channel only, though `jpxl-jpeg`
round-trips 4-component CMYK/YCCK JPEGs byte-exactly). `cjxl`/`djxl` still lead
on Butteraugli, 8-bit decode speed (~3×), and `Balanced` encode throughput.

## Build and test

The Rust workspace is in `JPXL/` and uses Rust 1.97.1 (edition 2024).

```sh
cd JPXL
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

For fast local test cycles, use `cargo test --workspace --profile fast-debug`.
Release builds are required for benchmarks. Optional oracle setup is available
through `tools/setup-oracles.sh`; it provides `cjxl`, `djxl`, and `jxlinfo` as
black-box validation tools.

## CLI

```sh
# Lossless Modular encode (default). The output path is optional: omitted,
# `encode` writes <in>.jxl and `decode` writes <in>.png beside the input, and
# refuses rather than overwrite a file you did not name.
jpxl encode input.png
jpxl encode input.png output.jxl

# Lossy VarDCT to a minimum SSIMULACRA2 quality (the normal contract):
# the smallest stream that scores at least N. Balanced (archival) defaults
# to 85, `--effort fast` (web) to 70; 100 is exact-lossless. Text/UI routing
# is enabled by default (`--no-text-routing` opts out).
jpxl encode --quality input.jpg
jpxl encode --quality 85 input.jpg output.jxl
jpxl encode --quality --effort fast input.jpg output.jxl
jpxl encode --quality 85 --no-text-routing photo.png output.jxl
jpxl encode --quality 85 --perceptual-metric hybrid photo.png output.jxl

# Lossless JPEG-1 bitstream recompression (~10–24% smaller) & exact reconstruction
jpxl encode --lossless-jpeg photo.jpg photo.jxl
jpxl decode photo.jxl restored.jpg              # auto-reconstructs exact JPEG when `jbrd` is present
jpxl decode --reconstruct-jpeg photo.jxl restored.jpg

# Alpha is preserved natively by default (both lossless and lossy);
# `--background` optionally flattens transparency against a solid colour.
jpxl encode transparent.png alpha.jxl
jpxl encode --background '#ffffff' transparent.png flattened.jxl

# Expert modes: an exact byte rate, or a pinned VarDCT quantizer
jpxl encode --bpp 1.0 input.jpg output.jxl
jpxl encode --global-scale 40000 input.jpg output.jxl

# Decode stills, HDR (opt-in tone mapping), animations, previews, and inspect
jpxl decode output.jxl
jpxl decode output.jxl decoded.png
jpxl decode --tone-map rec2408 --display-nits 250 hdr.jxl sdr.png
jpxl decode --frame 0 anim.jxl first.png
jpxl decode --all-frames anim.jxl frames/
jpxl decode --preview with_preview.jxl preview.png
jpxl info output.jxl

# Pipelines are supported; output format is explicit when there is no suffix
cat output.jxl | jpxl decode --format png - - > decoded.png
```

Raster input and output support PNG, JPEG, WebP, TIFF, BMP, GIF, ICO, TGA,
QOI, PGM, and PPM. Input format is detected from its contents. Output format
is inferred from the filename or selected with `--format`; `-` means stdin or
stdout. PNG, TIFF, and PNM retain 16-bit samples.

`jpxl --help` covers ordinary encoding and decoding. The research, calibration
and tuning surface — the `compare`, `features`, `quality-ladder` and
`rate-ladder` commands and the per-block allocation, EPF, cover-objective and
quantizer-rule controls — is on `jpxl --help-advanced`, and the isolated
encoder timing modes are on `jpxl bench --help`.

`--quality` is a minimum SSIMULACRA2 score (0..100, 100 = lossless), not a
distance: cjxl's `-d` targets Butteraugli, a different and inverted scale. The
lossy effort defaults to `balanced`; `--effort fast` (or `--lossy-preset fast`)
trades quality for lower latency and also lowers the `--quality` default score
(fast 70, balanced 85). The exhaustive-reference `quality` effort is gated
behind the `quality-effort` build feature; it also runs the perceptual policy
bank and the terminal coefficient reducer, both measured and kept off for
`fast`/`balanced` because their byte savings (0.4–1.8 %) cost more wall than
those efforts' budgets allow.

## Perceptual quality controller

A `--quality N` encode minimises exact codestream bytes subject to
`SSIMULACRA2(source, decoded) >= N`. Nothing in the loop infers quality from a
byte count: every candidate quantizer is planned, its pixels are reconstructed
from the plan by `jpxl-plan-render` (no codestream is serialised or decoded for
a probe), and the reconstruction is scored by `jpxl-perceptual`, an in-tree,
clean-room SSIMULACRA2 with a precomputed source reference. The score that is
reported is the score the written file has: the reconstruction is bit-exact
with `jpxl-decode`, and the scorer quantizes to the frame's bit depth the way
a viewer would see it.

- **Search.** A trained one-shot model (pooled quantile regression over
  `jpxl features` source statistics plus a DCT8 transform summary; the
  `one-shot-controller` feature, on by default) picks the first probe when the
  input is in its confidence envelope, and falls back to the calibrated
  starting table when it is not (tiny frames, out-of-envelope features). From
  that seed the controller brackets the target by extrapolating the measured
  loss slope, aims at the log-loss crossing, and then attaches entropy coding
  to only the coarsest qualifying candidates and keeps the smallest exact
  stream. Probes reuse the first candidate's cover and chroma-from-luma; a
  finalist far from that anchor is re-planned fresh and re-scored. Every
  emission is verified at full resolution against the canonical scorer before
  it is reported.
- **Budgets.** Fast: at most 3 scored probes and 2 exact prices. Balanced: 5
  and 3. These are hard caps; there is no hidden exhaustive fallback.
- **Reporting.** Every perceptual encode prints one line,
  `quality_target=85.0000 achieved=85.1372 bytes=… metric=ssimulacra2-jpxl-2
  effort=balanced probes=3 prices=2 status=met`. Statuses are explicit:
  `met`, `met_work_cap` (target met, budget stopped the tightening),
  `met_adjacent_rungs`, `rescued_fresh_structure`, `saturated_top` (even the
  finest quantizer misses the target; reported, never silent),
  `under_target_work_cap`, `saturated_floor`, `routed_to_lossless` (score 100)
  and `unsupported_too_small` (below the metric's 8×8 floor). Setting
  `JPXL_QUALITY_TRACE=<path>` appends a machine-readable
  `jpxl.quality-trace/2` record per encode: source features, the predicted
  rung, every probe's quantizer/score/bytes, and wall time by phase.
- **Determinism.** The same input produces the same codestream across worker
  counts: the metric reduces fixed-size row bands in fixed order, the renderer
  bands rows without cross-band reductions, and the cube root and blur use
  host-independent arithmetic.

On the 2026-12-17 Colab verification benchmark (`ff065a042d5c`, Track B-v2,
8 stratified images × 6 quality targets `50..=95`, default text routing on,
retrained 75-case `ssimulacra2-jpxl-2` predictor, independently decoded with
`djxl v0.13.0` and rescored with `ssimulacra2-jpxl-2`), the controller
succeeded in **96/96** encodes with **0 refusals** and **0
`rescued_fresh_structure` fallbacks**, meeting the floor on **100%** (`fast`,
48/48) and **97.9%** (`balanced`, 47/48, single −0.08 rounding delta after
`djxl`), solving 27/48 `balanced` targets in a single probe (mean 1.56 probes)
while cutting bytes by **−16%** vs the pre-retrain baseline. Opt-in
`--perceptual-metric hybrid` remains opt-in (it enforces a stricter
ringing-aware floor spending +15–20% more bytes at equal `--quality N` for
−20% to −26% Butteraugli, ~0% equal-byte BD-rate shift). Text/UI routing is
now default-on after passing all 5 promotion gates (−57.4% geometric-mean
UI/diagram bytes, 0/12 photo false positives).

## Rust API

Applications should depend on the `jpxl` facade crate. It keeps file-format
dependencies out of the library path and presents the encoder as ordinary
interleaved pixel buffers:

```rust
use jpxl::{Effort, Encoder};

fn encode_generated(width: u32, height: u32, rgb: &[u8]) -> jpxl::Result<Vec<u8>> {
    // Exact-lossless by default.
    let lossless = Encoder::new().encode_rgb8(width, height, rgb)?;
    let decoded = jpxl::decode(&lossless)?;
    assert_eq!((decoded.width, decoded.height), (width, height));

    // The normal lossy contract: a minimum SSIMULACRA2 quality, verified on
    // the reconstructed pixels; 100 routes to the lossless path. `with_quality`
    // is the short spelling of `with_ssimulacra2_score`, and bare `.lossy()`
    // takes the effort's default score. Expert modes `with_target_bpp` /
    // `with_global_scale` pin a size or quantizer.
    Encoder::new()
        .with_quality(85.0)?
        .with_effort(Effort::Balanced)
        .encode_rgb8(width, height, rgb)
}
```

The same builder accepts RGB16, RGBA8/RGBA16 (unassociated and associated
alpha), greyscale 8/16-bit (both lossless and lossy), explicit thread limits,
Part 2 containers, Exif, target byte counts, and custom decoder resource
limits. Streaming animations (`jpxl::decode_frames`, `jpxl::Decoder::frames`,
`jpxl::decode_first_frame`), embedded previews (`jpxl::decode_preview`),
opt-in HDR display tone mapping (`jpxl::Decoder::with_tone_mapping`,
`with_display_nits`), and byte-exact lossless JPEG-1
recompression/reconstruction (`jpxl::recompress_jpeg`,
`jpxl::reconstruct_jpeg`) are exposed on the same facade. Low-level
`jpxl-decode`, `jpxl-encode`, `jpxl-encode-policy`, and `jpxl-jpeg` crates
remain available for callers that need syntax-level or research controls.

## Quality, density, and speed versus libjxl

All lossy outputs below were decoded through pinned `djxl v0.13.0` (`196a43d9`)
to canonical RGB8 PPM and rescored through one immutable `jpxl-score` build
(`ssimulacra2-jpxl-2`, independent rust-av `ssimulacra2`, `butteraugli_pnorm3`,
`butteraugli` max). Lossless streams were verified sample-for-sample through
`djxl v0.13.0`. Revision: `ff065a042d5c` (static musl release build, 4 threads
pinned via `taskset -c 0,1,2,3` on 4 physical AMD EPYC 7B12 Colab VM cores).
Cloud timings are diagnostic comparative measurements; byte counts and scores
are deterministic. Full methodology, per-image curves, CIs, and raw artifact
hashes are frozen in
[JPXL/docs/experiments/2026-12-17-post-fix-colab-verification-and-jpeg-sweep.md](JPXL/docs/experiments/2026-12-17-post-fix-colab-verification-and-jpeg-sweep.md)
(follow-up to
[JPXL/docs/experiments/2026-12-17-colab-head-vs-base-and-libjxl.md](JPXL/docs/experiments/2026-12-17-colab-head-vs-base-and-libjxl.md)).

### Lossy compression at matched quality (9-image stratified set vs `cjxl -e 7`)

| Preset | Images | JPXL bytes vs `cjxl -e 7` (SSIM2 BD-rate) | Butteraugli p3 BD-rate | Encode MP/s (4c EPYC) | Decode MP/s (4c EPYC)¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `jpxl --effort balanced` | 9 | **−0.6%** (vs `6dce0a3`: **−3.7%** med / −8.6% mean) | +7.4% | 0.47 | **16.3–26.6** (`djxl` 54–85) |
| `jpxl --effort fast` | 9 | +11.2% (vs `6dce0a3`: **−3.3%**) | +25.3% | **2.2–6.0** (`cjxl` 5.2–6.8) | **16.3–26.6** (`djxl` 54–85) |

¹ *Pure-VarDCT `--bpp` curves without `--text-routing`; under `--quality`,
default-on text/UI routing additionally cuts UI/diagram bytes by **−57.4%**
geometric mean with 0/12 photo false positives. End-to-end CLI lossy decode
(`jpxl decode`) jumped **3×–9×** to `16.3–26.6 MP/s` (~3.0–3.4× of `djxl` AVX2)
with `287 MB` peak RSS on 11 MP (down from `561 MB`).*

### Lossless compression (Modular vs `cjxl -d 0 -e 7`, 19 images, 38/38 exact)

| Corpus | JPXL effort | Bytes vs `cjxl -d 0 -e 7` | Encode MP/s (4c EPYC) | Decode MP/s (4c EPYC)² |
| --- | ---: | ---: | ---: | ---: |
| All 19 images (fast tier) | 1 | +54.3% (`1.543×`) | **4.28** (`cjxl` 3.82) | 10.5–11.3 |
| Photos (`natural` + `difficult`, `n=5`) | 7 | +6.2% (`1.062×`) | 0.36 (med all) | 10.5–11.3 |
| UI & diagrams (`n=6`) | 7 | **−14.9%** (`0.851×`) | — | 11.0 |
| Native 16-bit (`n=2`) | 7 | **−7.0%** (`0.930×`) | — | **7.57** (`djxl` 4.52) |
| Expanded 8→16-bit (`n=2`) | 7 | **−16.1%** (`0.839×`) | — | — |
| RGBA8 / RGBA16 (`n=2`) | 7 | **−13.2%** (`0.868×`) | — | — |
| All 19 images (overall geomean) | 7 | **−7.2%** (`0.9285×`) | 0.36 | — |

² *End-to-end CLI decode throughput on JPXL lossless streams from Track F-v2
ABBA/BAAB pairs (4 physical EPYC cores, including PPM / PNG16 serialization).
At effort 1, JPXL Modular encode (`4.2–4.7 MP/s` on 8-bit, `3.18 MP/s` on
16-bit) beats `cjxl -d 0 -e 7` on 3 of 4 anchors (`0.48×–0.76×` wall). On
16-bit lossless PNG16 decode, `jpxl decode` is **1.64× faster** than `djxl` on
JPXL streams (`7.57` vs `4.52 MP/s`) and matches `djxl` on `cjxl` streams
(`3.40` vs `3.42 MP/s`).*

Two local reproduction entry points remain in-tree: `JPXL/tools/bench_vs_libjxl.sh`
(portable, optional ZenJXL adapter under `.agent/scratch/`) and
`JPXL/tools/codec_compare.py` / `JPXL/tools/compare-libjxl.ps1`. Raw artifacts
stay in `.agent/scratch/` so reports remain reviewable without committing test
images or generated streams.

## Design commitments

- Clean-room and standard-first: ISO/IEC 18181 is authoritative. `libjxl` is
  used only as a black-box oracle; its source is not used as architecture or
  implementation guidance.
- Decoder first: every encoder layer is validated against independent decoding.
- Safe parser boundaries: checked arithmetic, allocation limits, typed errors,
  and `unsafe_code = "deny"` workspace-wide, lifted only at the documented
  runtime CPU-feature dispatch call sites in `jpxl-core`, `jpxl-perceptual`
  and `jpxl-encode-policy`. Every decoder and container path is safe Rust.
- Traceable bitstreams: bit-position tracing exists before field parsing and is
  feature-gated away when disabled.
- Honest coverage: unsupported features are named and rejected, and benchmark
  claims retain the commands, inputs, hashes, and host context that produced
  them.

## Releasing

`JPXL/tools/publish.sh` is the whole release: it refuses a dirty tree, runs
`cargo fmt --check`, `cargo clippy -D warnings` and the release test suite,
packages every crate, then `cargo publish --workspace` (which resolves the
inter-crate order and waits on the index itself) and tags the version. Run
`JPXL/tools/publish.sh --dry-run` first for a full rehearsal that uploads
nothing.

## License

JPXL is licensed under the [MIT License](LICENSE) (mirrored at
[JPXL/LICENSE-MIT](JPXL/LICENSE-MIT)). Every workspace crate declares MIT.

Every third-party dependency is permissive and MIT-compatible, and the
dependency graph contains no copyleft (no GPL/LGPL/AGPL/MPL/CDDL). The
full crate-by-crate audit — including the handful of dependencies that offer
BSD-2/3-Clause rather than MIT, and the measurement-only metrics that stay off
by default — is in
[JPXL/docs/LICENSING-AUDIT.md](JPXL/docs/LICENSING-AUDIT.md). The gitignored
libjxl oracle checkout (BSD-3-Clause), the ISO/IEC standards documents, and the
local test images are working material only: they are not part of the build and
are not distributed.

JPEG XL may be subject to patent claims; this repository’s software license
does not provide patent advice or a patent grant.
