# jpxl

High-level Rust API for [JPXL](https://github.com/LegeApp/JPXL), a clean-room
implementation of JPEG XL (ISO/IEC 18181) with no C dependencies.

The facade takes ordinary interleaved pixel buffers, supplies safe decoder
limits, and hides the policy/writer split inside the encoder.

```rust
use jpxl::{Effort, Encoder};

// Exact-lossless by default.
let rgb = vec![128u8; 64 * 64 * 3];
let lossless = Encoder::new().encode_rgb8(64, 64, &rgb)?;
let decoded = jpxl::decode(&lossless)?;

// Lossy: name a minimum quality and let the encoder find the bytes. The
// score is SSIMULACRA2, verified on the reconstructed pixels, and it is a
// hard floor — a successful encode has actually been scored at or above it.
let lossy = Encoder::new()
    .with_quality(85.0)?
    .with_effort(Effort::Balanced)
    .encode_rgb8(64, 64, &rgb)?;
```

`--quality` is a minimum score in `0..=100` (100 = lossless), not a distance:
`cjxl -d` targets Butteraugli, a different and inverted scale.

The builder also accepts RGB16, RGBA8/RGBA16 (associated and unassociated
alpha), greyscale 8/16-bit (lossless and lossy), explicit thread limits,
Part 2 containers, Exif, target byte counts, default-on text/UI routing
(`with_text_routing(false)` to opt out), opt-in Hybrid perceptual scoring, and
custom decoder limits. Streaming animations (`decode_frames`,
`Decoder::frames`, `decode_first_frame`), embedded previews (`decode_preview`),
opt-in HDR display tone mapping (`Decoder::with_tone_mapping`,
`with_display_nits`), and byte-exact lossless JPEG-1
recompression/reconstruction (`recompress_jpeg`, `reconstruct_jpeg`) are
exposed directly on the facade. The lower-level `jpxl-decode`, `jpxl-encode`,
`jpxl-encode-policy`, and `jpxl-jpeg` crates stay public for callers that need
syntax-level or research controls.

## Status

100% conformant on the official ISO/IEC 18181-3 test suite (40/40 streams
including PR #48 `mul_no_extra_channels`) and ready for application
integration. `decode()` deliberately returns `DecodeError::MultipleFrames` on
animations so still-image callers never silently discard frames; use
`decode_frames()` or `decode_first_frame()` for animated inputs. Rare
unimplemented syntax combinations return a typed `Unsupported` error rather
than guessing. See the
[repository README](https://github.com/LegeApp/JPXL#readme) and
`JPXL/docs/CONFORMANCE.md` for the test-backed feature matrix.

## License

MIT.
