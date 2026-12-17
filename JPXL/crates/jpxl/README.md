# jpxl

High-level, dependency-light Rust API for [JPXL](https://github.com/liminalism/JPXL) — a clean-room, pure-Rust **JPEG XL (ISO/IEC 18181)** decoder, encoder, and lossless JPEG-1 transcoder with zero C dependencies.

- **100% official ISO/IEC 18181-3 conformance** (40/40 streams including PR #48 `mul_no_extra_channels`).
- **Pixel-buffer API:** accepts ordinary interleaved 8- and 16-bit RGB, RGBA (associated & unassociated alpha), and greyscale buffers with no image-format dependencies.
- **Streaming animations & previews:** `decode_frames`, `Decoder::frames`, `decode_first_frame`, and `decode_preview` (`decode()` stays strict and returns `DecodeError::MultipleFrames` on animations).
- **Perceptual quality-floor lossy encoding:** `--quality N` (`0..=100`, `100` = lossless) minimizes exact codestream bytes subject to verified reconstructed `SSIMULACRA2 >= N`, with default-on text/UI routing (`with_text_routing(false)` opts out) and opt-in Hybrid ringing protection (`with_hybrid_perceptual_score`).
- **Byte-exact lossless JPEG-1 recompression & reconstruction:** `recompress_jpeg` / `reconstruct_jpeg` shrink existing JPEGs losslessly and reconstruct the exact original bytes (verified 100% bidirectionally against `cjxl`/`djxl` v0.13.0).
- **Opt-in HDR display tone mapping:** `Decoder::with_tone_mapping` / `Decoder::with_display_nits` (`Rec2408`, `Reinhard`, `Hable`) for BT.2100 PQ/HLG and wide-gamut streams, keeping default conformance decoding as-stored.

## Usage

```rust
use jpxl::{Decoder, Effort, Encoder};

// Lossless Modular (default) & verified quality-floor VarDCT
let rgb = vec![128u8; 64 * 64 * 3];
let lossless = Encoder::new().encode_rgb8(64, 64, &rgb)?;
let lossy = Encoder::new()
    .with_quality(85.0)?           // minimum verified SSIMULACRA2 (0..=100; 100 = lossless)
    .with_effort(Effort::Balanced)
    .encode_rgb8(64, 64, &rgb)?;

// Decode stills, opt-in HDR display tone mapping, previews, and animations
let decoded = jpxl::decode(&lossless)?;
let sdr = Decoder::new().with_display_nits(250.0)?.decode(&hdr_jxl)?;
let preview = jpxl::decode_preview(&jxl_with_preview)?;
let mut frames = Decoder::new().frames(&animated_jxl)?;
while let Some(frame) = frames.next_frame()? {
    let _ = (frame.image.width, frame.duration);
}

// Byte-exact lossless JPEG-1 recompression & reconstruction
let jxl = jpxl::recompress_jpeg(&orig_jpeg)?;
let restored = jpxl::reconstruct_jpeg(&jxl)?;
assert_eq!(restored, orig_jpeg);
```

The builder also supports `encode_rgb16`, `encode_rgba8`, `encode_rgba16`, `encode_gray8`, `encode_gray16`, explicit thread caps, Part 2 containers with Exif, `--bpp` / `--global-scale` expert modes, and custom decoder resource `Limits`.

The lower-level `jpxl-decode`, `jpxl-encode`, `jpxl-encode-policy`, `jpxl-jpeg`, and `jpxl-perceptual` crates remain public for callers that need syntax-level or research controls. See the [repository README](https://github.com/liminalism/JPXL#readme) for benchmarks and the full feature matrix.

## License

MIT.
