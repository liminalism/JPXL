//! JPEG XL decoder.
//!
//! Decodes an ISO/IEC 18181 codestream into pixel data. This crate is
//! deliberately a peer of the (future) encoder rather than its owner: all
//! primitives shared between the two directions live in [`jpxl_core`], and all
//! bit-level codestream access goes through [`jpxl_bitstream`].
//!
//! # What is implemented
//!
//! Full ISO/IEC 18181-1/2/3 decoding (100% pass on the official conformance
//! test suite, 40/40 including PR #48 `mul_no_extra_channels`): [`decode`]
//! takes a naked codestream or a Part 2 container and returns still pixels;
//! [`decode_frames`] / [`FrameDecoder`] stream multi-frame animations and
//! multi-page images; [`decode_preview`] decodes embedded previews;
//! [`reconstruct_jpeg`] recovers byte-exact JPEG-1 files from `jbrd`
//! containers.
//!
//! * Annex D image headers — signature (D.1), `SizeHeader` (D.2),
//!   `ImageMetadata` (D.3) and everything it nests, including `ColourEncoding`
//!   (Annex E), `AnimationHeader`, preview metadata, and `OpsinInverseMatrix`
//!   (L.2.1).
//! * Annex F frames — `FrameHeader` with its conditional forest, `TOC` with
//!   the entropy-coded permutation, group and section geometry, multi-frame
//!   blending/compositing (all five blend modes), and animation timing.
//! * Annex G sections — `LfGlobal`/`GlobalModular` (G.1.3), `ModularLfGroup`
//!   (G.2.3) and `Modular group data` (G.4.2), sharing one channel list across
//!   the frame as the annex requires.
//! * Annex H modular — MA trees, all fourteen predictors including the
//!   self-correcting one, and the RCT, palette and squeeze inverses.
//! * Annex I VarDCT — all transform types, dequantization (including `RAW`
//!   matrices), CfL, multi-pass accumulation, and LF frames.
//! * Annex E.4 embedded ICC profiles — the compressed representation carried
//!   in the codestream when `want_icc` is set, decoded to the exact profile
//!   bytes ([`extract_icc_profile`]).
//! * Annex C entropy coding, via [`jpxl_entropy`].
//! * Annex J restoration filters (Gaborish, EPF, J.2 chroma-subsampled YCbCr
//!   upsampling), Annex K image features (K.2 non-separable upsampling for
//!   both `kVarDCT` and `kModular` frames and extra channels, K.3 patches,
//!   K.4 splines, K.5 noise synthesis), and Annex L colour transforms (XYB
//!   and `do_YCbCr` in both `kVarDCT` and `kModular` frames).
//! * Part 2 containers — `jxlc`, `jxlp`, `brob` Brotli-compressed boxes,
//!   and `jbrd` lossless JPEG-1 reconstruction.
//! * LF-only previews: [`decode_lf`] decodes a VarDCT frame's LF image at 1/8
//!   resolution without touching any HF section. Anything LF cannot represent
//!   is a typed `Unsupported` so callers fall back to [`decode`] plus a
//!   downsample.
//!
//! Rare unexercised combinations (`lf_level > 1`, `kVarDCT` LF frames, noise
//! in `kModular` or upsampled frames, patches in non-displayed `kModular`
//! frames) return a typed [`DecodeError::Unsupported`] naming the clause —
//! never wrong pixels.
//!
//! ```
//! use jpxl_bitstream::BitReader;
//! use jpxl_core::limits::Limits;
//!
//! // The signature FF 0A, an 8x8 image, and default metadata.
//! let data = [0xFF, 0x0A, 0b0000_0001, 0b1100_0000];
//! let mut reader = BitReader::new(&data);
//! let headers = jpxl_decode::decode_image_headers(&mut reader, &Limits::default())?;
//! assert_eq!((headers.width(), headers.height()), (8, 8));
//! # Ok::<(), jpxl_decode::DecodeError>(())
//! ```
//!
//! # Bit-exactness
//!
//! `docs/PLAN.md` puts modular lossless in the bit-exact regime. The
//! end-to-end proof is `tests/e2e_lossless.rs`, which checks decoded samples
//! against the deterministic formulas the fixtures were generated from and,
//! when an oracle is installed, against `djxl` byte for byte.
//!
//! # Reading the header code against the standard
//!
//! Each bundle gets a module, each module's doc-comment reproduces the spec
//! table it implements, and each field read is wrapped in
//! [`trace_field!`](jpxl_bitstream::trace_field) under its spec name. With the
//! `trace` feature on, a mis-parsed header can be localised to the exact bit at
//! which the field intervals stop matching the reference, which is the only
//! debugging question that matters for a bitstream format.
//!
//! # Untrusted input
//!
//! Every parser takes a [`Limits`](jpxl_core::limits::Limits) and meters
//! stream-controlled allocations through an
//! [`AllocGuard`](jpxl_core::limits::AllocGuard) before allocating. Malformed
//! input is always an error, never a panic.

pub mod container;
pub mod decode;
pub mod error;
pub mod frame;
pub mod headers;
pub mod icc;
pub mod jpeg_reconstruct;
pub mod modular;
pub(crate) mod parallel;
pub mod signature;
#[cfg(feature = "thumb")]
pub mod thumb;
pub mod vardct;

#[cfg(test)]
mod testsupport;

pub use decode::{
    DecodedFrame, DecodedImage, DecodedSequence, FrameDecoder, FrameDuration, Plane,
    StreamRgb8Outcome, decode, decode_first_frame, decode_frames, decode_lf, decode_preview,
    lf_serves, try_decode_rgb8_bands, try_decode_rgb8_bands_reusing,
};
pub use error::{DecodeError, Result};
pub use headers::animation::AnimationHeader;
pub use headers::colour::{ColourEncoding, ToneMapping};
pub use headers::{ImageHeaders, ImageMetadata, Orientation, SizeHeader, decode_image_headers};
pub use icc::{IccError, extract_icc_profile};
pub use jpeg_reconstruct::reconstruct_jpeg;
pub use jpxl_core::tone_map::{DisplayToneMapOptions, ToneMapMethod, ToneMapParams};
pub use signature::{CODESTREAM_SIGNATURE, SIGNATURE_BYTES, starts_with_signature};
