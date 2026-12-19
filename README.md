# JPXL

A clean-room, pure-Rust **JPEG XL (ISO/IEC 18181)** decoder, encoder, and lossless JPEG-1 transcoder — MIT-licensed, zero C dependencies, and **100% conformant** on the official ISO/IEC 18181-3 test suite (40/40 streams).

## Highlights (`v0.4.0`)

- **100% official ISO/IEC 18181-3 conformance:** all 39 pinned official conformance streams plus PR #48 `mul_no_extra_channels` pass their published thresholds, covering Modular, VarDCT, J.2 chroma-subsampled `do_YCbCr`, 3-component non-YCbCr RGB, Gaborish/EPF, K.2 upsampling (VarDCT & Modular), K.3 patches, K.4 splines, K.5 noise, extra channels (alpha, spot, `kBlack`), blending, progressive LF frames, orientation, ICC, and Part 2 containers (`jxlc`/`jxlp`/`brob`/`jbrd`).
- **Streaming animations & embedded previews:** `FrameDecoder` and `decode_frames` stream multi-frame animations and multi-page sequences with exact rational timing, loops, names, and timecodes; `decode_preview` extracts embedded previews; `decode` stays strict (`DecodeError::MultipleFrames`) so still-image callers never silently drop frames.
- **Byte-exact lossless JPEG-1 recompression & reconstruction:** `recompress_jpeg` / `reconstruct_jpeg` (and `jpxl encode --lossless-jpeg` / `jpxl decode --reconstruct-jpeg`) shrink existing JPEGs without re-encoding pixels and recover the exact original bytes — verified 100% bidirectionally against `cjxl`/`djxl` v0.13.0 across 172 valid JPEGs (baseline & progressive, 4:4:4/4:2:2/4:4:0/4:2:0, redundant 2× sampling, greyscale, 3-component RGB, `DRI`, multi-chunk ICC/EXIF/XMP/COM, `0xFF` fill bytes, and trailing bytes).
- **Perceptual quality-floor lossy encoder:** `--quality N` (`0..=100`, `100` = lossless) finds the smallest codestream whose reconstructed pixels score at least `N` on the in-tree deterministic SSIMULACRA2 (`ssimulacra2-jpxl-2`), with default-on text/UI routing (`--no-text-routing` opts out), opt-in `--perceptual-metric hybrid` ringing guard, native RGB/RGBA/greyscale 8- and 16-bit support, and `--bpp` / `--global-scale` expert modes.
- **High-density lossless Modular encoder:** beats `cjxl -d 0 -e 7` by **−7.2%** overall at `--effort 7` (up to −16% on UI, diagrams, RGBA, and 16-bit), while `--effort 1` runs at **4.2–4.7 MP/s** (faster than `cjxl -d 0 -e 7` on 3 of 4 anchors), preserving 16-bit precision and non-zero RGB under transparent alpha.
- **Fast, low-memory 8-bit decoder:** fused zero-barrier VarDCT row bands, 2D tiled Gaborish/EPF restoration, AVX2 small IDCTs and XYB→sRGB8 conversion, and zero-barrier Modular RGB8 streaming beat `djxl v0.13.0` on **6/6 tested 8-bit PPM streams** (+4.7% to +63.0% throughput) with **−21% to −68% lower peak RSS** (`58–60 MB` vs `76 MB` on 11 MP VarDCT).
- **Opt-in HDR display tone mapping:** BT.2100 PQ/HLG transfer functions, BT.2020/P3/sRGB gamut matrices, and `Rec2408` / `Reinhard` / `Hable` tone mapping (`Decoder::with_tone_mapping`, `with_display_nits`, CLI `--tone-map` / `--display-nits`), while default decoding stays as-stored per Part 3 §4.1.2.

## Install

```sh
cargo add jpxl          # library facade (pixel-buffer API, no image-format deps)
cargo install jpxl-cli  # `jpxl` command-line tool
```

Pure Rust, no C toolchain, no build script. Rust 1.97+ (edition 2024).

## CLI Quick Start

```sh
# Lossless Modular encode (default; preserves 8/16-bit RGB, RGBA, and greyscale)
jpxl encode photo.png                           # -> photo.jxl
jpxl encode --effort 7 screenshot.png out.jxl   # higher lossless density

# Lossy VarDCT to a verified minimum SSIMULACRA2 score (text/UI routing on by default)
jpxl encode --quality photo.jpg                 # Balanced default (85)
jpxl encode --quality 90 photo.jpg out.jxl
jpxl encode --quality --effort fast photo.jpg   # Fast default (70)
jpxl encode --quality 85 --no-text-routing photo.png out.jxl
jpxl encode --quality 85 --perceptual-metric hybrid photo.png out.jxl

# Expert lossy modes: exact bitrate or pinned quantizer
jpxl encode --bpp 1.0 photo.jpg out.jxl
jpxl encode --global-scale 40000 photo.jpg out.jxl

# Lossless JPEG-1 recompression & byte-exact reconstruction
jpxl encode --lossless-jpeg photo.jpg photo.jxl
jpxl decode photo.jxl restored.jpg              # auto-reconstructs when `jbrd` is present
jpxl decode --reconstruct-jpeg photo.jxl restored.jpg

# Decode stills, HDR (opt-in tone mapping), animations, previews, and inspect
jpxl decode photo.jxl                           # -> photo.png
jpxl decode --tone-map rec2408 --display-nits 250 hdr.jxl sdr.png
jpxl decode --frame 0 anim.jxl first.png
jpxl decode --all-frames anim.jxl frames/       # writes frame-NNNNNN.png + animation.json
jpxl decode --preview with_preview.jxl preview.png
jpxl info photo.jxl

# Transparency is preserved natively; `--background` optionally flattens it
jpxl encode --background '#ffffff' transparent.png flattened.jxl

# Pipelines (`-` = stdin/stdout; pass `--format` when there is no file extension)
cat photo.jxl | jpxl decode --format png - - > decoded.png
```

Supported raster I/O formats in `jpxl-cli`: PNG, JPEG, WebP, TIFF, BMP, GIF, ICO, TGA, QOI, PGM, and PPM (16-bit preserved on PNG, TIFF, and PNM). Run `jpxl --help` for everyday commands and `jpxl --help-advanced` for research, comparison, and calibration controls.

## Rust API

Depend on [`jpxl`](https://crates.io/crates/jpxl). The library is pixel-buffer based and pulls no image-format dependencies.

```rust
use jpxl::{Decoder, Effort, Encoder};

// 1. Lossless & quality-floor lossy encoding (RGB/RGBA/greyscale, 8- and 16-bit)
let lossless = Encoder::new().encode_rgb8(width, height, &rgb)?;
let lossy = Encoder::new()
    .with_quality(85.0)?          // verified minimum SSIMULACRA2; 100 = lossless
    .with_effort(Effort::Balanced)
    .encode_rgb8(width, height, &rgb)?;

// 2. Strict still decode, opt-in HDR display tone mapping, and streaming animations
let still = jpxl::decode(&lossless)?;
let sdr = Decoder::new().with_display_nits(250.0)?.decode(&hdr_jxl)?;

let mut anim = Decoder::new().frames(&anim_jxl)?;
while let Some(frame) = anim.next_frame()? {
    // frame.image, frame.duration, frame.timecode, frame.name
}
let preview = jpxl::decode_preview(&with_preview_jxl)?;

// 3. Byte-exact lossless JPEG-1 recompression & reconstruction
let jxl_bytes = jpxl::recompress_jpeg(&orig_jpg)?;
let restored_jpg = jpxl::reconstruct_jpeg(&jxl_bytes)?;
assert_eq!(restored_jpg, orig_jpg);
```

## Benchmarks vs `libjxl` (`v0.13.0`)

Measured on 4 pinned physical **AMD EPYC 7B12** cores (`taskset -c 0,1,2,3`, 4 threads, release build vs pinned `cjxl`/`djxl` v0.13.0 `196a43d9`). Cloud VM timings are comparative measurements; byte counts and quality scores are deterministic. Full encoding methodology, per-image curves, CIs, and raw artifact hashes live in [JPXL/docs/experiments/2026-12-17-post-fix-colab-verification-and-jpeg-sweep.md](JPXL/docs/experiments/2026-12-17-post-fix-colab-verification-and-jpeg-sweep.md).

### Encoding

Every lossy output was decoded through `djxl v0.13.0` to canonical RGB8 PPM and scored by one immutable `jpxl-score` build (`ssimulacra2-jpxl-2`, independent rust-av `ssimulacra2`, `butteraugli_pnorm3`, `butteraugli` max). Lossless streams were verified sample-for-sample through `djxl`.

**Lossy VarDCT** (9-image stratified set vs `cjxl -e 7`)

| Preset | Images | Bytes vs `cjxl -e 7` (SSIM2 BD-rate) | Butteraugli p3 BD-rate | Encode MP/s (4c) |
| --- | ---: | ---: | ---: | ---: |
| `jpxl --effort balanced` | 9 | **−0.6%** (vs `6dce0a3`: **−3.7%** med / −8.6% mean) | +7.4% | 0.47 |
| `jpxl --effort fast` | 9 | +11.2% (vs `6dce0a3`: **−3.3%**) | +25.3% | **2.2–6.0** (`cjxl` 5.2–6.8) |

¹ *Pure-VarDCT `--bpp` curves without text routing. Under `--quality`, default-on text/UI routing additionally cuts UI/diagram bytes by **−57.4%** geometric mean with 0/12 photo false positives, and the retrained 75-case `ssimulacra2-jpxl-2` controller meets 96/96 self-verified floors (0 `rescued_fresh_structure`, 1.56 mean probes on `balanced`).*

**Lossless Modular** (19 images across 9 classes vs `cjxl -d 0 -e 7`, 38/38 exact)

| Corpus | JPXL effort | Bytes vs `cjxl -d 0 -e 7` | Encode MP/s (4c)² |
| --- | ---: | ---: | ---: |
| All 19 images (fast tier) | 1 | +54.3% (`1.543×`) | **4.28** (`cjxl` 3.82) |
| Photos (`natural` + `difficult`, `n=5`) | 7 | +6.2% (`1.062×`) | 0.36 (all-class med) |
| UI & diagrams (`n=6`) | 7 | **−14.9%** (`0.851×`) | — |
| Native 16-bit (`n=2`) | 7 | **−7.0%** (`0.930×`) | — |
| Expanded 8→16-bit (`n=2`) | 7 | **−16.1%** (`0.839×`) | — |
| RGBA8 / RGBA16 (`n=2`) | 7 | **−13.2%** (`0.868×`) | — |
| **All 19 images (geomean)** | **7** | **−7.2%** (`0.9285×`) | 0.36 |

² *At effort 1, Modular encode (`4.2–4.7 MP/s` 8-bit, `3.18 MP/s` 16-bit) beats `cjxl -d 0 -e 7` on 3 of 4 anchors (`0.48×–0.76×` wall).*

### Decoding

End-to-end 8-bit CLI decode to RGB8 PPM (12 balanced interleaved runs per stream on 4 pinned physical cores, median MP/s and peak RSS, byte-identical output verified on all 6 streams):

| Stream | Pixels | JPXL MP/s | `djxl` MP/s | Speed vs `djxl` | JPXL RSS | `djxl` RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Modular JPXL photo | 10.99 MP | **88.5** | 54.3 | **+63.0%** | **49 MB** | 85 MB |
| Modular JPXL UI | 1.75 MP | **62.6** | 46.2 | **+35.5%** | **23 MB** | 45 MB |
| Modular `cjxl` photo | 10.99 MP | **14.8** | 13.9 | **+6.5%** | **26 MB** | 81 MB |
| Modular `cjxl` UI | 1.75 MP | **19.0** | 16.7 | **+13.8%** | **14 MB** | 24 MB |
| VarDCT JPXL | 10.99 MP | **79.0** | 75.3 | **+4.9%** | **60 MB** | 76 MB |
| VarDCT `cjxl` | 10.99 MP | **75.8** | 72.4 | **+4.7%** | **58 MB** | 76 MB |

On 16-bit lossless PNG16 decode, `jpxl decode` is **1.64× faster** than `djxl` on JPXL streams (**7.57** vs `4.52 MP/s`) and matches `djxl` on `cjxl` streams (`3.40` vs `3.42 MP/s`).

**Where `libjxl` still leads:** Butteraugli distortion (which `cjxl -d` directly optimizes) and `Balanced` / effort-7 Modular encode wall time. Local reproduction scripts live in `JPXL/tools/bench_vs_libjxl.sh` and `JPXL/tools/codec_compare.py`.

## Scope & Limits

Unsupported or unexercised syntax combinations always return a typed error rather than guessing:

- **Decoder:** refuses `lf_level > 1`, `kVarDCT` LF frames, noise in `kModular`/upsampled frames, and patches in non-displayed `kModular` frames (`DecodeError::Unsupported`). `decode()` refuses multi-frame animations (`DecodeError::MultipleFrames`) so callers explicitly choose `decode_frames()` or `decode_first_frame()`.
- **Encoder:** does not yet encode multi-frame animations. Lossless `jbrd` recompression of 4-component CMYK/YCCK JPEGs is refused per ISO/IEC 18181-1 (matching `cjxl`: VarDCT is 3-channel only; `jpxl-jpeg` itself parses and re-emits 4-component CMYK/YCCK JPEGs byte-for-byte).

See [JPXL/docs/CONFORMANCE.md](JPXL/docs/CONFORMANCE.md) for the full clause-by-clause matrix and [docs/generated](docs/generated) for the AKR project ledger views.

## Workspace Architecture

All 12 crates live under `JPXL/` and are published together under MIT:

| Crate | Role |
| --- | --- |
| [`jpxl`](https://crates.io/crates/jpxl) | High-level library facade (recommended entry point for applications) |
| [`jpxl-cli`](https://crates.io/crates/jpxl-cli) | `jpxl` CLI with multi-format raster I/O, animation export, and JPEG transcoding |
| `jpxl-decode` | Normative ISO/IEC 18181-1/2 decoder, `FrameDecoder`, HDR tone mapping, `jbrd` reconstruction |
| `jpxl-encode` | Normative Modular/VarDCT emitter and `jbrd` JPEG-1 recompression (zero heuristics) |
| `jpxl-encode-policy` | Analysis, cover search, AQ, CfL, entropy clustering, text routing, and quality controller |
| `jpxl-core` | Shared neutral math: errors, limits, `AllocGuard`, XYB/HDR colour, tone mapping, SIMD DCT |
| `jpxl-bitstream` | Bit-level reader/writer primitives with feature-gated bit-position tracing |
| `jpxl-entropy` | Annex C prefix, rANS, hybrid-uint, and LZ77 entropy coder/decoder |
| `jpxl-jpeg` | Standalone ISO/IEC 10918-1 coefficient-level JPEG-1 parser/serializer |
| `jpxl-perceptual` | Clean-room SSIMULACRA2 + Hybrid ringing metric (codec-free default feature set) |
| `jpxl-plan-render` | Bit-exact encoder-side reconstruction of VarDCT plans for perceptual probing |
| `jpxl-conformance` | ISO/IEC 18181-3 peak-error / RMSE grading and optional measurement metrics |

### Design Commitments

- **Clean-room & standard-first:** ISO/IEC 18181 is the sole authority; `libjxl` is used strictly as a black-box oracle (never read for architecture, tables, or code).
- **Peer encoder/decoder trees:** `jpxl-encode` never depends on `jpxl-decode`; every encoder path is cross-checked against `djxl` and `jxl-oxide`.
- **Hardened parsing & safe Rust:** checked arithmetic, `Limits` + `AllocGuard` allocation metering on untrusted input, and workspace-wide `unsafe_code = "deny"` lifted only at documented runtime-dispatched AVX2 kernels with bit-identical scalar oracles.

## Build & Test

```sh
cd JPXL
cargo build  --workspace
cargo test   --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt    --all --check
```

Use `cargo test --workspace --profile fast-debug` for fast local iteration. Optional oracle binaries (`cjxl`/`djxl`/`jxlinfo`) and the official conformance corpus are fetched via `JPXL/tools/setup-oracles.sh` and `JPXL/tools/fetch-conformance.sh`.

## License

MIT ([LICENSE](LICENSE), mirrored at [JPXL/LICENSE-MIT](JPXL/LICENSE-MIT)). Every crate in the workspace is MIT, and every third-party dependency is permissive and MIT-compatible with zero copyleft anywhere in the graph — see [JPXL/docs/LICENSING-AUDIT.md](JPXL/docs/LICENSING-AUDIT.md). JPEG XL may be subject to patent claims; this software license does not provide patent advice or a patent grant.
