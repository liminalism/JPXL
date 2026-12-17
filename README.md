# JPXL

JPXL is a clean-room, native Rust implementation of JPEG XL (ISO/IEC 18181).
It is a correctness-first decoder and encoder workspace: the decoder follows
the standard, and the encoder is tested against independent decoders rather
than accepted merely because it round-trips through itself.

**Status:** 100% conformant on the official ISO/IEC 18181-3 test suite (39/39
pinned streams plus PR #48 `mul_no_extra_channels` = 40/40) and ready for
application integration. The Rust facade accepts ordinary 8- and 16-bit
RGB/RGBA/greyscale pixel buffers, streams animations and previews, and
recompresses/reconstructs JPEG-1 files losslessly; the CLI converts common
image formats. Pure-Rust lossless Modular encoding beats `cjxl -d 0 -e 7` on
file size at efforts 5–9 across the mixed benchmark corpus, while `cjxl`/`djxl`
still lead on VarDCT encode/decode throughput, low-bpp VarDCT density, and
sharp-edge Butteraugli.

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
  (including J.2 chroma-subsampled `do_YCbCr`), ICC, Part 2 containers
  (`jxlc`/`jxlp`/`brob` Brotli-compressed boxes/`jbrd`), extra channels
  (associated/unassociated alpha, spot colours, CMYK `kBlack`), blending and
  compositing (all five blend modes), streaming multi-frame animations and
  multi-page sequences (`decode_frames` / `FrameDecoder`), embedded previews
  (`decode_preview`), progressive LF frames, Gaborish + EPF, orientation,
  patches, splines (K.4), noise synthesis (K.5), XYB, and lossless JPEG-1
  bitstream reconstruction (`reconstruct_jpeg`).
- **Lossless encoding:** greyscale, RGB, and RGBA (8- and 16-bit, preserving
  non-zero RGB under transparent alpha), reversible colour transform, palette
  and Squeeze transforms, MA trees, ANS/LZ77, multi-section streams, `jxlc`
  containers, and byte-exact lossless JPEG-1 bitstream recompression
  (`recompress_jpeg`, bidirectional interop with `cjxl`/`djxl` v0.13.0).
- **Lossy encoding:** RGB8/RGB16, RGBA8/RGBA16, and greyscale 8/16-bit VarDCT
  with square DCT 8/16/32 transforms, CfL, entropy clustering, opt-in
  `--text-routing` for UI/diagrams, and a perceptual quality controller
  (`--quality N`, a minimum `ssimulacra2-jpxl-2` floor verified on the
  reconstructed pixels, plus opt-in `--perceptual-metric hybrid` for stricter
  ringing protection), alongside byte-targeted (`--bpp`) and fixed-quantizer
  expert modes.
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
`decode_first_frame()` instead. Decoded HDR samples are preserved as-stored
without display tone mapping.

On the encoder side, JPXL does not yet encode animations or 4-component CMYK
JPEG-1 recompression (1-component greyscale and 3-component YCbCr JPEGs —
including 4:4:4, 4:2:2, 4:4:0, and 4:2:0 — are supported). Lossy VarDCT speed,
low-bpp density on sharp edges, and 8-bit VarDCT decode throughput still trail
`libjxl`; see the measured comparison below.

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
# to 85, `--effort fast` (web) to 70; 100 is exact-lossless.
jpxl encode --quality input.jpg
jpxl encode --quality 85 input.jpg output.jxl
jpxl encode --quality --effort fast input.jpg output.jxl
jpxl encode --quality 85 --text-routing screenshot.png output.jxl
jpxl encode --quality 85 --perceptual-metric hybrid photo.png output.jxl

# Lossless JPEG-1 bitstream recompression (~20% smaller) & exact reconstruction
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

# Decode stills, animations, previews, and inspect
jpxl decode output.jxl
jpxl decode output.jxl decoded.png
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

On the 2026-12-17 Colab benchmark (Track B, 8 stratified images × 6 quality
targets `50..=95`, independently decoded with `djxl v0.13.0` and rescored with
`ssimulacra2-jpxl-2`), the controller succeeded in 48/48 `fast` and 48/48
`balanced` encodes with 0 refusals, meeting the floor on 97.9% (`fast`, worst
rounding miss −0.04 pts) and 95.8% (`balanced`, worst −0.11 pts), with median
overshoot +1.37 (`fast`) and +0.85 (`balanced`). Opt-in `--perceptual-metric
hybrid` enforces a stricter ringing-aware quality floor (+15–20% more bytes at
equal requested `--quality N` for −20% to −26% Butteraugli, ~0% equal-byte
BD-rate shift, so kept opt-in). Opt-in `--text-routing` cut UI/diagram bytes by
−57.4% geometric mean with 0/12 photo false positives and +1.8% negative-control
wall overhead.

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
`jpxl::decode_first_frame`), embedded previews (`jpxl::decode_preview`), and
byte-exact lossless JPEG-1 recompression/reconstruction (`jpxl::recompress_jpeg`,
`jpxl::reconstruct_jpeg`) are exposed on the same facade. Low-level
`jpxl-decode`, `jpxl-encode`, `jpxl-encode-policy`, and `jpxl-jpeg` crates
remain available for callers that need syntax-level or research controls.

## Quality, density, and speed versus libjxl

All lossy outputs below were decoded through pinned `djxl v0.13.0` (`196a43d9`)
to canonical RGB8 PPM and rescored through one immutable `jpxl-score` build
(`ssimulacra2-jpxl-2`, independent rust-av `ssimulacra2`, `butteraugli_pnorm3`,
`butteraugli` max). Lossless streams were verified sample-for-sample through
`djxl v0.13.0` (199/199 exact). Revision: `3d1c971b1aab` (static musl release
build, 4 threads pinned via `taskset -c 0,1,2,3` on 4 physical Colab cloud VM
cores: Intel Xeon @ 2.20 GHz for Track A; AMD EPYC 7B12 for Tracks B–F). Cloud
timings are diagnostic comparative measurements; byte counts and scores are
deterministic. Full methodology, per-image curves, CIs, and raw artifact hashes
are frozen in
[JPXL/docs/experiments/2026-12-17-colab-head-vs-base-and-libjxl.md](JPXL/docs/experiments/2026-12-17-colab-head-vs-base-and-libjxl.md).

### Lossy compression at matched quality (`jpxl --effort fast` vs `cjxl -e 7`)

| Corpus | Images | JPXL bytes vs `cjxl -e 7` (SSIM2 BD-rate) | Butteraugli p3 delta @ 1.0 bpp | Encode MP/s (4c Xeon) |
| --- | ---: | ---: | ---: | ---: |
| Photographs (`natural` + `difficult`) | 8 | +5.7% (best −6.6%) | +4.7% | 1.41 |
| Sharp-edge / flat crops | 4 | +21.2% | +67.9% | 0.73 |
| UI and diagrams (pure VarDCT, routing off) | 3¹ | +43.4% | +44.7% | 0.85 |

¹ *`diag_flowchart` lacked 4 overlapping curve points without extrapolation and
is excluded from Track A BD-rate. Enabling `--text-routing` cuts UI/diagram
bytes by **−57.4%** geometric mean across 8 UI/diagram targets (`0.4258×`) with
0/12 photo false positives (Track D).*

### Lossless compression (Modular vs `cjxl -d 0 -e 7`, 19 images, 199/199 exact)

| Corpus | JPXL effort | Bytes vs `cjxl -d 0 -e 7` | Encode MP/s (4c EPYC) | Decode MP/s (4c EPYC)² |
| --- | ---: | ---: | ---: | ---: |
| Photos (`natural` + `difficult`, `n=5`) | 1 | +28.8% (`1.288×`) | 0.82 | 10.5–11.5 |
| Photos (`natural` + `difficult`, `n=5`) | 7 | +6.2% (`1.062×`) | 0.19 | — |
| UI & diagrams (`n=6`) | 7 | **−14.9%** (`0.851×`) | 0.54 | 10.6 |
| Native 16-bit (`n=2`) | 7 | **−7.0%** (`0.930×`) | 0.13 | **7.28** (`djxl` 4.41) |
| Expanded 8→16-bit (`n=2`) | 7 | **−16.1%** (`0.839×`) | 0.20 | — |
| RGBA8 / RGBA16 (`n=2`) | 7 | **−13.2%** (`0.868×`) | 0.20 | — |
| All 19 images (overall geomean) | 7 / 9 | **−7.2%** / **−8.6%** | 0.19 / 0.17 | — |

² *End-to-end CLI decode throughput on JPXL lossless streams from Track F
ABBA/BAAB pairs (4 physical EPYC cores, including PPM / PNG16 serialization).
On 8-bit lossless and VarDCT streams, `djxl` remains substantially faster
(55–89 MP/s vs 2.8–11.5 MP/s for `jpxl decode`); on 16-bit lossless PNG16
output, `jpxl decode` is 1.67× faster than `djxl` on JPXL streams (`7.28` vs
`4.41 MP/s`) and matches `djxl` on `cjxl` streams (`3.58` vs `3.51 MP/s`).*

Honest note on remaining performance gaps (Track A & F): relative to the
pre-remediation baseline `6dce0a3`, `jpxl-head fast` improved R-D density
(−1.8% BD-rate), but `jpxl-head balanced` regressed on photographs (+12–15%
BD-rate, 5–10× slower) and fixed-bpp / effort-1 encode throughput slowed
1.7×–4.1× (leaving `cjxl -e 7` 2.0×–4.6× faster on fixed-rate VarDCT). Those
regressions are tracked as explicit follow-up work rather than hidden behind
older numbers.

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
