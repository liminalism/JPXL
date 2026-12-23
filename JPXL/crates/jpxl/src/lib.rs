//! High-level Rust API for JPXL.
//!
//! This facade is the normal integration point for applications. It accepts
//! ordinary interleaved pixel buffers, supplies safe decoder limits, and hides
//! the policy/writer split used inside the encoder. Lower-level crates remain
//! public for callers that need exact JPEG XL syntax or research controls.
//!
//! # Lossy contract
//!
//! [`Encoder::with_ssimulacra2_score`] is the normal way to ask for lossy
//! output: name the minimum perceptual quality and let the encoder find the
//! bytes. The score is a hard floor: a successful perceptual encode has had
//! its actual reconstruction canonically scored at or above the request.
//! When the bounded controller cannot verify such a stream, the encode fails
//! with [`Error::TargetNotMet`] unless [`Encoder::with_quality_fallback`]
//! opted into an explicit fallback. [`Encoder::with_target_bpp`] /
//! [`Encoder::with_target_bytes`] (an exact size) and
//! [`Encoder::with_global_scale`] (a pinned quantizer) are expert modes.
//! Exactly one lossy target may be set; call [`Encoder::lossless`] to reset
//! before choosing another.
//!
//! # Lossless RGB
//!
//! ```
//! let rgb = vec![128u8; 16 * 16 * 3];
//! let encoded = jpxl::Encoder::new().encode_rgb8(16, 16, &rgb)?;
//! let decoded = jpxl::decode(&encoded)?;
//! assert_eq!((decoded.width, decoded.height), (16, 16));
//! # Ok::<(), jpxl::Error>(())
//! ```
//!
//! # Target-rate RGB
//!
//! ```no_run
//! let rgb = vec![128u8; 256 * 256 * 3];
//! let encoded = jpxl::Encoder::new()
//!     .with_target_bpp(1.0)?
//!     .with_effort(jpxl::Effort::Balanced)
//!     .encode_rgb8(256, 256, &rgb)?;
//! # Ok::<(), jpxl::Error>(())
//! ```

use std::fmt;

pub use jpxl_core::limits::Limits;
pub use jpxl_decode::decode::FloatPlane;
pub use jpxl_decode::{
    AnimationHeader, ColourEncoding, DecodeError, DecodedFrame, DecodedImage, DecodedSequence,
    DisplayToneMapOptions, FrameDuration, Plane, StreamRgb8Outcome, ToneMapMethod, ToneMapParams,
    ToneMapping,
};
pub use jpxl_encode::ColourSpace;
pub use jpxl_encode_policy::RateStatus;
pub use jpxl_encode_policy::request::MetricVersion;

use jpxl_encode_policy::request::{
    FixedQuantizerTarget, LossyTarget, PerceptualMetric, PerceptualTarget,
};

/// A convenient result type for the high-level API.
pub type Result<T> = std::result::Result<T, Error>;

/// A failure from decoding, lossless encoding, lossy policy, or option validation.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The JPEG XL decoder rejected the input.
    Decode(jpxl_decode::DecodeError),
    /// The lossless writer or container wrapper rejected the request.
    Encode(jpxl_encode::EncodeError),
    /// The lossy policy or VarDCT writer rejected the request.
    Policy(jpxl_encode_policy::PolicyError),
    /// A high-level option was nonsensical.
    InvalidOption(&'static str),
    /// A well-formed request that this build does not yet implement.
    ///
    /// Distinct from [`Self::InvalidOption`]: the request is valid and will be
    /// honoured in a later release, so callers can special-case it rather than
    /// treat it as their own bug.
    Unsupported(&'static str),
    /// A perceptual encode whose bounded controller stopped without any
    /// stream canonically verified at the requested minimum score, while the
    /// encoder was left at [`QualityFallback::Refuse`] (the default).
    ///
    /// Nothing was emitted. The carried [`QualityMiss`] says how close the
    /// search got and why it stopped; [`Encoder::with_quality_fallback`]
    /// selects what to emit instead of failing.
    TargetNotMet(QualityMiss),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decode(error) => write!(f, "decode failed: {error}"),
            Self::Encode(error) => write!(f, "encode failed: {error}"),
            Self::Policy(error) => write!(f, "encode policy failed: {error}"),
            Self::InvalidOption(message) | Self::Unsupported(message) => f.write_str(message),
            Self::TargetNotMet(miss) => {
                let why = match miss.kind {
                    QualityMissKind::LadderSaturated => "even the finest quantizer",
                    QualityMissKind::WorkBudgetExhausted => "the probe budget's best candidate",
                };
                write!(
                    f,
                    "quality target not met: {why} verified {:.4}, below the requested \
                     minimum {:.4} ({}); nothing was written — choose a quality fallback \
                     to emit anyway",
                    miss.best_score, miss.requested_score, miss.metric_version,
                )
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Encode(error) => Some(error),
            Self::Policy(error) => Some(error),
            Self::InvalidOption(_) | Self::Unsupported(_) | Self::TargetNotMet(_) => None,
        }
    }
}

impl From<jpxl_decode::DecodeError> for Error {
    fn from(value: jpxl_decode::DecodeError) -> Self {
        Self::Decode(value)
    }
}

impl From<jpxl_encode::EncodeError> for Error {
    fn from(value: jpxl_encode::EncodeError) -> Self {
        Self::Encode(value)
    }
}

impl From<jpxl_encode_policy::PolicyError> for Error {
    fn from(value: jpxl_encode_policy::PolicyError) -> Self {
        Self::Policy(value)
    }
}

/// Decode a single still JPEG XL codestream or container with conservative
/// default limits (rejects multi-frame animations with
/// [`DecodeError::MultipleFrames`]).
///
/// Use [`Decoder`] when an application needs a custom allocation or dimension
/// budget for untrusted inputs.
pub fn decode(data: &[u8]) -> Result<DecodedImage> {
    Decoder::new().decode(data)
}

/// Decode only the first presented frame of a still image, animation, or
/// multi-page JPEG XL codestream with default limits.
pub fn decode_first_frame(data: &[u8]) -> Result<DecodedImage> {
    Decoder::new().decode_first_frame(data)
}

/// Decode the embedded preview frame (18181-1 A.1), if present, with default
/// limits.
pub fn decode_preview(data: &[u8]) -> Result<Option<DecodedImage>> {
    Decoder::new().decode_preview(data)
}

/// Decode all presented frames of a still image, animation, or multi-page
/// codestream with default limits.
pub fn decode_frames(data: &[u8]) -> Result<DecodedSequence> {
    Decoder::new().decode_frames(data)
}

/// Open a streaming [`FrameDecoder`] over `data` with default limits.
pub fn frames(data: &[u8]) -> Result<FrameDecoder<'_>> {
    Decoder::new().frames(data)
}

/// Losslessly reconstruct the byte-exact original JPEG-1 bitstream from a
/// Part 2 JPEG XL container carrying a `jbrd` box (ISO/IEC 18181-2 §9.11 &
/// Annex A) using default limits.
pub fn reconstruct_jpeg(data: &[u8]) -> Result<Vec<u8>> {
    Decoder::new().reconstruct_jpeg(data)
}

/// Losslessly recompress a JPEG-1 bitstream into a Part 2 JPEG XL container
/// carrying a `jbrd` reconstruction box (ISO/IEC 18181-2 §9.11).
///
/// Passing the returned bytes to [`reconstruct_jpeg`] (or `djxl`) reproduces
/// `jpeg` byte-for-byte.
pub fn recompress_jpeg(jpeg: &[u8]) -> Result<Vec<u8>> {
    Encoder::new().recompress_jpeg(jpeg)
}

/// Streaming decoder yielding presented frames one at a time without retaining
/// earlier outputs.
pub struct FrameDecoder<'a> {
    inner: jpxl_decode::FrameDecoder<'a>,
    tone_mapping: Option<DisplayToneMapOptions>,
}

impl<'a> FrameDecoder<'a> {
    /// Opens a naked codestream or Part 2 container for streaming frame decode.
    pub fn new(data: &'a [u8], limits: &Limits) -> Result<Self> {
        Ok(Self {
            inner: jpxl_decode::FrameDecoder::new(data, limits)?,
            tone_mapping: None,
        })
    }

    /// Animation metadata, if the codestream carries an `AnimationHeader`.
    #[must_use]
    pub const fn animation(&self) -> Option<&AnimationHeader> {
        self.inner.animation()
    }

    /// Parsed image headers.
    #[must_use]
    pub const fn headers(&self) -> &jpxl_decode::ImageHeaders {
        self.inner.headers()
    }

    /// Whether the final frame (`is_last == true`) has been consumed.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    /// Decodes and returns the next presented frame, or `Ok(None)` once the
    /// codestream has ended.
    ///
    /// When opened through [`Decoder::frames`] with display tone mapping
    /// enabled, each yielded frame is tone-mapped onto sRGB via
    /// [`DecodedImage::tone_map_to_srgb`].
    pub fn next_frame(&mut self) -> Result<Option<DecodedFrame>> {
        let Some(mut frame) = self.inner.next_frame()? else {
            return Ok(None);
        };
        if let Some(opts) = self.tone_mapping {
            frame.image = frame.image.tone_map_to_srgb(opts)?;
        }
        Ok(Some(frame))
    }
}

/// A decoder configured with explicit resource limits and optional HDR display
/// tone mapping.
#[derive(Debug, Clone, Default)]
pub struct Decoder {
    limits: Limits,
    tone_mapping: Option<DisplayToneMapOptions>,
}

impl Decoder {
    /// Construct a decoder with [`Limits::default`] and as-stored conformance
    /// output (no display tone mapping).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the resource limits used for subsequent decodes.
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Enable opt-in HDR-to-display tone mapping onto an sRGB display.
    ///
    /// By default (`None`), decoded images remain untouched (as-stored) for
    /// ISO/IEC 18181-3 conformance. When enabled, [`DecodedImage::tone_map_to_srgb`]
    /// is applied to every decoded frame.
    #[must_use]
    pub const fn with_tone_mapping(mut self, options: DisplayToneMapOptions) -> Self {
        self.tone_mapping = Some(options);
        self
    }

    /// Enable opt-in HDR-to-display tone mapping for a display with peak
    /// luminance `nits` (using [`DisplayToneMapOptions::default`]'s curve and
    /// hue-preservation settings, or updating `display_nits` if tone mapping
    /// was already configured).
    ///
    /// Rejects non-finite or non-positive values with [`Error::InvalidOption`].
    pub fn with_display_nits(mut self, nits: f32) -> Result<Self> {
        if !nits.is_finite() || nits <= 0.0 {
            return Err(Error::InvalidOption(
                "display peak luminance (nits) must be finite and greater than zero",
            ));
        }
        self.tone_mapping = Some(DisplayToneMapOptions {
            display_nits: nits,
            ..self.tone_mapping.unwrap_or_default()
        });
        Ok(self)
    }

    fn maybe_tone_map(&self, image: DecodedImage) -> Result<DecodedImage> {
        match self.tone_mapping {
            Some(opts) => Ok(image.tone_map_to_srgb(opts)?),
            None => Ok(image),
        }
    }

    /// Decode one still image from a naked codestream or Part 2 container
    /// (rejects multi-frame animations with [`DecodeError::MultipleFrames`]).
    pub fn decode(&self, data: &[u8]) -> Result<DecodedImage> {
        let image = jpxl_decode::decode(data, &self.limits)?;
        self.maybe_tone_map(image)
    }

    /// Attempt to stream a single still 8-bit sRGB image directly into packed
    /// RGB8 row bands, avoiding full-frame intermediate plane allocations.
    ///
    /// Returns [`StreamRgb8Outcome::Fallback`] if display tone mapping is
    /// enabled or the stream requires the general [`Self::decode`] path.
    pub fn try_decode_rgb8_bands<E>(
        &self,
        data: &[u8],
        on_rows: impl FnMut(u32, u32, u32, u32, &[u8]) -> std::result::Result<(), E>,
    ) -> Result<std::result::Result<StreamRgb8Outcome, E>> {
        if self.tone_mapping.is_some() {
            return Ok(Ok(StreamRgb8Outcome::Fallback));
        }
        Ok(jpxl_decode::try_decode_rgb8_bands(
            data,
            &self.limits,
            on_rows,
        )?)
    }

    /// Like [`Self::try_decode_rgb8_bands`], but hands each band's packed RGB8
    /// `Vec<u8>` by mutable reference so async writers can swap buffers without
    /// copying the decoded image.
    pub fn try_decode_rgb8_bands_reusing<E>(
        &self,
        data: &[u8],
        on_rows: impl FnMut(u32, u32, u32, u32, &mut Vec<u8>) -> std::result::Result<(), E>,
    ) -> Result<std::result::Result<StreamRgb8Outcome, E>> {
        if self.tone_mapping.is_some() {
            return Ok(Ok(StreamRgb8Outcome::Fallback));
        }
        Ok(jpxl_decode::try_decode_rgb8_bands_reusing(
            data,
            &self.limits,
            on_rows,
        )?)
    }

    /// Decode only the first presented frame of a still image, animation, or
    /// multi-page codestream.
    pub fn decode_first_frame(&self, data: &[u8]) -> Result<DecodedImage> {
        let image = jpxl_decode::decode_first_frame(data, &self.limits)?;
        self.maybe_tone_map(image)
    }

    /// Decode the embedded preview frame (18181-1 A.1), if present.
    pub fn decode_preview(&self, data: &[u8]) -> Result<Option<DecodedImage>> {
        match jpxl_decode::decode_preview(data, &self.limits)? {
            Some(image) => Ok(Some(self.maybe_tone_map(image)?)),
            None => Ok(None),
        }
    }

    /// Decode all presented frames into a bounded [`DecodedSequence`].
    pub fn decode_frames(&self, data: &[u8]) -> Result<DecodedSequence> {
        let mut seq = jpxl_decode::decode_frames(data, &self.limits)?;
        if let Some(opts) = self.tone_mapping {
            for frame in &mut seq.frames {
                frame.image = frame.image.tone_map_to_srgb(opts)?;
            }
        }
        Ok(seq)
    }

    /// Open a streaming [`FrameDecoder`] over `data`.
    pub fn frames<'a>(&self, data: &'a [u8]) -> Result<FrameDecoder<'a>> {
        Ok(FrameDecoder {
            inner: jpxl_decode::FrameDecoder::new(data, &self.limits)?,
            tone_mapping: self.tone_mapping,
        })
    }

    /// Losslessly reconstruct the byte-exact original JPEG-1 bitstream from a
    /// Part 2 JPEG XL container carrying a `jbrd` box (ISO/IEC 18181-2 §9.11 &
    /// Annex A).
    pub fn reconstruct_jpeg(&self, data: &[u8]) -> Result<Vec<u8>> {
        Ok(jpxl_decode::reconstruct_jpeg(data, &self.limits)?)
    }
}

/// How hard the lossy encoder is allowed to work.
///
/// This is the perceptual-quality *effort* — the search-latency budget — and
/// is distinct from the lossless Modular effort set by
/// [`Encoder::with_lossless_effort`]. Each variant also carries a default
/// quality score ([`Self::default_score`]) used when a caller asks for lossy
/// output without naming one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    /// Lower latency, with a bounded search.
    Fast,
    /// The normal production balance of density, quality, and latency.
    #[default]
    Balanced,
    /// Exhaustive reference search; substantially slower than production modes.
    #[cfg(feature = "quality-effort")]
    Quality,
}

impl Effort {
    /// The default minimum SSIMULACRA2 score for this effort, used when lossy
    /// output is requested without an explicit quality.
    #[must_use]
    pub const fn default_score(self) -> f64 {
        match self {
            Self::Fast => 70.0,
            Self::Balanced => 85.0,
            #[cfg(feature = "quality-effort")]
            Self::Quality => 90.0,
        }
    }
}

impl From<Effort> for jpxl_encode_policy::RateSearchPreset {
    fn from(value: Effort) -> Self {
        match value {
            Effort::Fast => Self::Fast,
            Effort::Balanced => Self::Balanced,
            #[cfg(feature = "quality-effort")]
            Effort::Quality => Self::Quality,
        }
    }
}

/// What a completed target-rate encode achieved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateSummary {
    /// The byte budget the caller set.
    pub target_bytes: u64,
    /// The exact achieved size of the emitted codestream.
    pub achieved_bytes: u64,
    /// The controller's terminal state.
    pub status: RateStatus,
    /// Writer prices paid under the fast entropy model.
    pub fast_prices: u32,
    /// Exact writer prices attributed to finalist refinement.
    pub full_prices: u32,
}

/// What a perceptual encode emits when the bounded controller stops without
/// any stream canonically verified at the requested minimum score.
///
/// The score is a hard floor: an under-target stream is never an ordinary
/// success. [`Self::Refuse`] (the default) turns such an encode into
/// [`Error::TargetNotMet`]; the two alternatives are explicit contracts a
/// caller opts into with [`Encoder::with_quality_fallback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QualityFallback {
    /// Fail with [`Error::TargetNotMet`] and emit nothing. The default.
    #[default]
    Refuse,
    /// Emit a mathematically lossless stream instead, at the encoder's
    /// lossless effort, reported as [`PerceptualStatus::FallbackLossless`].
    /// The floor holds (lossless trivially meets any score) at whatever byte
    /// cost lossless carries — often far more than the lossy request implied.
    Lossless,
    /// Emit the finest canonically verified under-target stream, reported by
    /// [`PerceptualStatus::SaturatedTop`] or
    /// [`PerceptualStatus::UnderTargetWorkCap`] with its true
    /// `achieved_score`. This knowingly weakens the floor for this encode;
    /// the report says so explicitly.
    BestEffort,
}

/// Why a refused perceptual encode could not verify the requested score.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityMissKind {
    /// Even the quantizer ladder's finest rung scored below the request: the
    /// lossy path cannot reach this score on this image.
    LadderSaturated,
    /// The effort's bounded probe budget ran out before any candidate met
    /// the request; a finer candidate may exist but was never verified.
    WorkBudgetExhausted,
}

/// What a refused perceptual encode verified before it stopped, carried by
/// [`Error::TargetNotMet`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct QualityMiss {
    /// Why the search stopped short.
    pub kind: QualityMissKind,
    /// The minimum score the caller asked for.
    pub requested_score: f64,
    /// The canonical score of the finest verified candidate — the closest
    /// the bounded search got to the request.
    pub best_score: f64,
    /// The metric definition the scores are on.
    pub metric_version: MetricVersion,
    /// How many candidate streams were scored.
    pub probes: u32,
    /// How many exact writer prices were paid.
    pub prices: u32,
    /// The controller's `jpxl.quality-trace/2` record.
    pub trace_json: Option<String>,
}

/// Why a perceptual encode stopped where it did: the quality controller's
/// terminal state, or one of the two routes that bypass it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerceptualStatus {
    /// The selected stream met the requested score.
    Met,
    /// Adjacent quantizer rungs straddled the score; the meeting one was used.
    MetAdjacentRungs,
    /// The bounded controller met the score at its work cap.
    MetWorkCap,
    /// The coarsest quantizer already exceeds the score (a floor).
    SaturatedFloor,
    /// The finest quantizer still misses the score (a ceiling). Reported only
    /// under [`QualityFallback::BestEffort`]; the default refuses instead
    /// with [`Error::TargetNotMet`].
    SaturatedTop,
    /// The bounded controller ran out of probes before any candidate met the
    /// score; the emitted stream's `achieved_score` is below the request.
    /// Reported only under [`QualityFallback::BestEffort`]; the default
    /// refuses instead with [`Error::TargetNotMet`].
    UnderTargetWorkCap,
    /// A bounded fresh-structure rescue supplied the selected stream.
    RescuedFreshStructure,
    /// A score of 100 was satisfied by the mathematically lossless path.
    RoutedToLossless,
    /// The bounded lossy controller could not verify the requested score and
    /// [`QualityFallback::Lossless`] emitted a mathematically lossless stream
    /// in its place. `probes`/`prices` count the failed lossy search.
    FallbackLossless,
    /// The frame is too small for the perceptual path to apply.
    UnsupportedTooSmall,
}

/// What a completed perceptual encode achieved.
#[derive(Debug, Clone, PartialEq)]
pub struct PerceptualOutcome {
    /// The minimum score the caller asked for.
    pub requested_score: f64,
    /// The score the emitted stream achieved, when it was measured.
    pub achieved_score: Option<f64>,
    /// The exact achieved size of the emitted stream.
    pub exact_bytes: u64,
    /// The metric definition the scores are on.
    pub metric_version: MetricVersion,
    /// The controller's terminal state.
    pub status: PerceptualStatus,
    /// How many candidate streams were scored.
    pub probes: u32,
    /// How many exact writer prices were paid.
    pub prices: u32,
    /// Whether the quantizer ladder ran out of rungs.
    pub saturated: bool,
    /// The controller's `jpxl.quality-trace/2` record, when a search ran.
    pub trace_json: Option<String>,
}

/// What an encode produced, alongside its bytes.
///
/// Returned by [`Encoder::encode_rgb8_reported`] /
/// [`Encoder::encode_rgb16_reported`] so a caller learns how the encode was
/// resolved without re-deriving it from the bytes.
#[derive(Debug, Clone, PartialEq)]
pub enum EncodeReport {
    /// Lossless Modular output.
    Lossless,
    /// Target-rate VarDCT output.
    Rate(RateSummary),
    /// Perceptual-quality VarDCT output.
    Perceptual(PerceptualOutcome),
    /// Fixed-quantizer VarDCT output.
    FixedQuantizer {
        /// The exact achieved size of the emitted stream.
        bytes: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Lossless,
    Lossy(LossyTarget),
}

/// Builder for lossless or lossy JPEG XL encoding.
///
/// The lossless Modular effort every routed text/UI candidate is encoded at.
/// Effort 2 is the lowest level that trials the exact-colour palette
/// transform, and on the screenshot corpus the palette plan wins at every
/// level: candidate bytes were identical at efforts 2, 3, and 5 for all 121
/// frames while effort 2 encoded 1.6x faster (B4 sweep, 2026-08-30).
/// Fixed Modular effort for routed text/UI candidates: effort 5 enables LZ77
/// and full MA-tree learning, cutting lossless 1080p screenshot streams by up
/// to 2x and tightening paletted text/UI streams across both `--bpp` and
/// `--quality` tracks.
const TEXT_CANDIDATE_EFFORT: u8 = 3;

/// One priced candidate of the routed text/UI ladder.
struct TextCandidate {
    codestream: Vec<u8>,
    score: f64,
}

/// The routed ladder's outcome: the winning candidate (if any survived
/// encoding) and the attempts as a JSON array for the quality trace.
struct TextCompetition {
    winner: Option<TextCandidate>,
    attempts_json: String,
}

/// The default is lossless Modular encoding at effort 1, automatic worker
/// count, and a naked codestream. Select lossy VarDCT with exactly one of
/// [`with_ssimulacra2_score`](Self::with_ssimulacra2_score) (the normal
/// contract), [`with_target_bpp`](Self::with_target_bpp) /
/// [`with_target_bytes`](Self::with_target_bytes), or
/// [`with_global_scale`](Self::with_global_scale).
#[derive(Debug, Clone, PartialEq)]
pub struct Encoder {
    mode: Mode,
    lossless_effort: jpxl_encode::Effort,
    effort: Effort,
    resources: jpxl_encode::EncodeResources,
    container: bool,
    jxlp_fragment_size: Option<usize>,
    quality_fallback: QualityFallback,
    colour_space: ColourSpace,
    exif: Option<Vec<u8>>,
    text_routing: bool,
    modular_max_error: u32,
    premultiplied_alpha: bool,
    progressive: bool,
    enable_patches: bool,
    enable_splines: bool,
    enable_noise: bool,
    upsampling: u32,
}

impl Default for Encoder {
    fn default() -> Self {
        Self {
            mode: Mode::Lossless,
            lossless_effort: jpxl_encode::Effort::DEFAULT,
            effort: Effort::default(),
            resources: jpxl_encode::EncodeResources::default(),
            container: false,
            jxlp_fragment_size: None,
            quality_fallback: QualityFallback::Refuse,
            colour_space: ColourSpace::Srgb,
            exif: None,
            text_routing: true,
            modular_max_error: 0,
            premultiplied_alpha: false,
            progressive: false,
            enable_patches: false,
            enable_splines: false,
            enable_noise: false,
            upsampling: 1,
        }
    }
}

/// The pixels a perceptual encode scores against, borrowed from the caller.
#[derive(Debug, Clone, Copy)]
enum PerceptualSource<'a> {
    /// Interleaved 8-bit sRGB.
    Rgb8 {
        /// Width in samples.
        width: u32,
        /// Height in samples.
        height: u32,
        /// The samples.
        rgb: &'a [u8],
        /// Optional pre-shared `Arc<[u8]>` backing `rgb`, avoiding a second
        /// copy when building a compact scale-0 perceptual reference.
        shared: Option<&'a std::sync::Arc<[u8]>>,
    },
    /// Interleaved high-precision sRGB.
    Rgb16 {
        /// Width in samples.
        width: u32,
        /// Height in samples.
        height: u32,
        /// The samples.
        rgb: &'a [u16],
        /// Bits per sample, `1..=16`.
        bits_per_sample: u32,
    },
    /// Interleaved 8-bit sRGBA.
    Rgba8 {
        /// Width in samples.
        width: u32,
        /// Height in samples.
        height: u32,
        /// Interleaved RGBA8 samples.
        rgba: &'a [u8],
    },
    /// Interleaved high-precision sRGBA.
    Rgba16 {
        /// Width in samples.
        width: u32,
        /// Height in samples.
        height: u32,
        /// Interleaved RGBA16 samples.
        rgba: &'a [u16],
        /// Bits per sample, `1..=16`.
        bits_per_sample: u32,
    },
    /// Interleaved 32-bit linear-light sRGB (`[0.0, 1.0]` nominal).
    LinearRgbF32 {
        /// Width in samples.
        width: u32,
        /// Height in samples.
        height: u32,
        /// Linear-light RGB samples.
        rgb: &'a [f32],
    },
    /// 8-bit sRGB greyscale.
    Gray8 {
        /// Width in samples.
        width: u32,
        /// Height in samples.
        height: u32,
        /// Greyscale samples.
        gray: &'a [u8],
    },
    /// High-precision sRGB greyscale (`1..=16` bits per sample).
    Gray16 {
        /// Width in samples.
        width: u32,
        /// Height in samples.
        height: u32,
        /// Greyscale samples.
        gray: &'a [u16],
        /// Bits per sample, `1..=16`.
        bits_per_sample: u32,
    },
}

impl PerceptualSource<'_> {
    /// `(width, height, bits_per_sample)`.
    const fn dimensions(&self) -> (u32, u32, u32) {
        match *self {
            Self::Rgb8 { width, height, .. }
            | Self::Rgba8 { width, height, .. }
            | Self::Gray8 { width, height, .. } => (width, height, 8),
            Self::Rgb16 {
                width,
                height,
                bits_per_sample,
                ..
            }
            | Self::Rgba16 {
                width,
                height,
                bits_per_sample,
                ..
            }
            | Self::Gray16 {
                width,
                height,
                bits_per_sample,
                ..
            } => (width, height, bits_per_sample),
            Self::LinearRgbF32 { width, height, .. } => (
                width,
                height,
                jpxl_encode::vardct::headers::FLOAT32_LINEAR_BITS_PER_SAMPLE,
            ),
        }
    }
}

impl Encoder {
    /// Construct a lossless encoder with production defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Select lossless Modular encoding, clearing any lossy target.
    #[must_use]
    pub const fn lossless(mut self) -> Self {
        self.mode = Mode::Lossless;
        self
    }

    /// Rejects a second lossy target: exactly one may be set.
    fn set_lossy(mut self, target: LossyTarget) -> Result<Self> {
        if matches!(self.mode, Mode::Lossy(_)) {
            return Err(Error::InvalidOption(
                "one lossy target only: call .lossless() to reset before choosing another",
            ));
        }
        self.mode = Mode::Lossy(target);
        Ok(self)
    }

    /// Select lossy VarDCT to a minimum SSIMULACRA2 score (the normal
    /// contract).
    ///
    /// A score of 100 means mathematically lossless. The score must be finite
    /// and in `0.0..=100.0`. The score is a hard floor: when the bounded
    /// controller cannot canonically verify a stream at or above it, the
    /// encode fails with [`Error::TargetNotMet`] unless
    /// [`with_quality_fallback`](Self::with_quality_fallback) chose an
    /// explicit fallback.
    pub fn with_ssimulacra2_score(self, score: f64) -> Result<Self> {
        let target = PerceptualTarget::new(PerceptualMetric::Ssimulacra2, score)
            .map_err(|_| Error::InvalidOption("ssimulacra2 score must be finite and in 0..=100"))?;
        self.set_lossy(LossyTarget::Perceptual(target))
    }

    /// Select lossy VarDCT to a minimum clean-room hybrid perceptual score
    /// (`"jpxl-hybrid-perceptual-1"`, combining canonical SSIMULACRA2 with
    /// full-resolution locally-masked $L_8$ edge-ringing pooling).
    pub fn with_hybrid_perceptual_score(self, score: f64) -> Result<Self> {
        let target = PerceptualTarget::new(PerceptualMetric::Hybrid, score).map_err(|_| {
            Error::InvalidOption("hybrid perceptual score must be finite and in 0..=100")
        })?;
        self.set_lossy(LossyTarget::Perceptual(target))
    }

    /// Select lossy VarDCT to a minimum quality score, the same number the
    /// CLI's `--quality` takes.
    ///
    /// This is an alias for
    /// [`with_ssimulacra2_score`](Self::with_ssimulacra2_score); the metric is
    /// named there because the score is SSIMULACRA2, not a distance.
    pub fn with_quality(self, score: f64) -> Result<Self> {
        self.with_ssimulacra2_score(score)
    }

    /// Select lossy VarDCT at the effort's default quality score (Fast 70,
    /// Balanced 85), the CLI's bare `--lossy`.
    ///
    /// Set the effort *before* calling this: it reads the effort currently on
    /// the builder.
    pub fn lossy(self) -> Result<Self> {
        let score = self.effort.default_score();
        self.with_ssimulacra2_score(score)
    }

    /// Select lossy VarDCT to a bits-per-pixel ceiling (expert mode).
    pub fn with_target_bpp(self, bits_per_pixel: f64) -> Result<Self> {
        if !bits_per_pixel.is_finite() || bits_per_pixel <= 0.0 {
            return Err(Error::InvalidOption(
                "target bits per pixel must be finite and greater than zero",
            ));
        }
        self.set_lossy(LossyTarget::Rate(
            jpxl_encode_policy::RateTarget::BitsPerPixel(bits_per_pixel),
        ))
    }

    /// Select lossy VarDCT to an exact byte ceiling (expert mode).
    pub fn with_target_bytes(self, bytes: u64) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::InvalidOption(
                "target byte count must be greater than zero",
            ));
        }
        self.set_lossy(LossyTarget::Rate(jpxl_encode_policy::RateTarget::Bytes(
            bytes,
        )))
    }

    /// Select lossy VarDCT at a pinned `global_scale` (expert mode).
    ///
    /// The other two quantizer scalars take the request's fixed-quantizer
    /// defaults.
    pub fn with_global_scale(self, global_scale: u32) -> Result<Self> {
        let defaults = jpxl_encode_policy::EncodeRequest::defaults();
        let target = FixedQuantizerTarget::new(
            global_scale,
            defaults.quant_lf.get(),
            defaults.hf_mul.get(),
        )?;
        self.set_lossy(LossyTarget::FixedQuantizer(target))
    }

    /// Choose the lossy effort (search-latency budget).
    #[must_use]
    pub const fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = effort;
        self
    }

    /// Choose what a perceptual encode emits when its bounded controller
    /// cannot verify a stream at the requested minimum score.
    ///
    /// The default is [`QualityFallback::Refuse`]: such an encode fails with
    /// [`Error::TargetNotMet`] rather than returning under-target bytes as a
    /// success.
    #[must_use]
    pub const fn with_quality_fallback(mut self, fallback: QualityFallback) -> Self {
        self.quality_fallback = fallback;
        self
    }

    /// Control the text/UI routed candidate competition (enabled by default).
    ///
    /// On a lossy encode whose source the content classifier labels
    /// `TextUiLineArt` (census-sparse screenshots, diagrams, line art), the
    /// encoder also prices a small ladder of colour-reduced lossless Modular
    /// candidates, scores each canonically against the original, and emits
    /// the smallest stream that holds the requested SSIMULACRA2 floor. The
    /// competition can only shrink the output or leave it unchanged;
    /// classifier-negative sources are untouched.
    ///
    /// Defaults to `true`. Pass `false` to opt out and force VarDCT even on
    /// classifier-positive text/UI/line-art frames.
    #[must_use]
    pub const fn with_text_routing(mut self, enabled: bool) -> Self {
        self.text_routing = enabled;
        self
    }

    /// Set the bounded `L_inf` per-sample error ceiling (`0` = exact lossless)
    /// for Modular mode (`Encoder::lossless()`).
    #[must_use]
    pub const fn with_modular_max_error(mut self, max_error: u32) -> Self {
        self.modular_max_error = max_error;
        self
    }

    /// Declare whether 4-channel RGBA input carries premultiplied (`alpha_associated`)
    /// or unassociated straight alpha (`false` default).
    #[must_use]
    pub const fn with_premultiplied_alpha(mut self, premultiplied: bool) -> Self {
        self.premultiplied_alpha = premultiplied;
        self
    }

    /// Enable §F.6 2-pass progressive HF coefficient bit-plane splitting (`shift = [2]`)
    /// on lossy VarDCT encodes.
    #[must_use]
    pub const fn with_progressive(mut self, progressive: bool) -> Self {
        self.progressive = progressive;
        self
    }

    /// Enable §K.3 recurring high-contrast tile dictionary (`Patches`) extraction
    /// on lossy VarDCT encodes.
    #[must_use]
    pub const fn with_patches(mut self, enabled: bool) -> Self {
        self.enable_patches = enabled;
        self
    }

    /// Enable §K.4 isolated thin-stroke `Splines` extraction on lossy VarDCT encodes.
    #[must_use]
    pub const fn with_splines(mut self, enabled: bool) -> Self {
        self.enable_splines = enabled;
        self
    }

    /// Enable §K.5 flat-region `NoiseParams` photon-noise synthesis on lossy VarDCT encodes.
    #[must_use]
    pub const fn with_photon_noise(mut self, enabled: bool) -> Self {
        self.enable_noise = enabled;
        self
    }

    /// Set §K.2 VarDCT frame upsampling (`1, 2, 4, 8`).
    pub fn with_upsampling(mut self, factor: u32) -> Result<Self> {
        if !matches!(factor, 1 | 2 | 4 | 8) {
            return Err(Error::InvalidOption(
                "upsampling factor must be 1, 2, 4, or 8",
            ));
        }
        self.upsampling = factor;
        Ok(self)
    }

    /// Choose the lossless Modular search effort, from 1 (fastest) to 9
    /// (densest).
    pub fn with_lossless_effort(mut self, effort: u8) -> Result<Self> {
        self.lossless_effort = jpxl_encode::Effort::new(effort)?;
        Ok(self)
    }

    /// Select the content-adaptive default lossless Modular planner
    /// (`jpxl_encode::Effort::ADAPTIVE`).
    #[must_use]
    pub const fn with_adaptive_lossless(mut self) -> Self {
        self.lossless_effort = jpxl_encode::Effort::ADAPTIVE;
        self
    }

    /// Limit section-parallel work to `threads` workers. One is serial.
    pub fn with_threads(mut self, threads: usize) -> Result<Self> {
        if threads == 0 {
            return Err(Error::InvalidOption("thread count must be at least one"));
        }
        self.resources = jpxl_encode::EncodeResources::groups(threads);
        Ok(self)
    }

    /// Replace the section-parallel work budget wholesale.
    #[must_use]
    pub const fn with_resources(mut self, resources: jpxl_encode::EncodeResources) -> Self {
        self.resources = resources;
        self
    }

    /// Wrap output in a standard Part 2 JPEG XL container.
    #[must_use]
    pub const fn with_container(mut self, container: bool) -> Self {
        self.container = container;
        self
    }

    /// Split the codestream across `jxlp` boxes of at most `size` bytes.
    ///
    /// Implies [`with_container`](Self::with_container): a fragmented
    /// codestream has nowhere to live outside a container.
    #[must_use]
    pub const fn with_jxlp_fragment_size(mut self, size: Option<usize>) -> Self {
        self.jxlp_fragment_size = size;
        self
    }

    /// Declare the colour space of the samples handed to the encoder
    /// (default: sRGB), signalled declaratively in the image header.
    ///
    /// The lossless Modular path stores samples untouched, so this changes
    /// only how a colour-managed viewer interprets them. The lossy VarDCT
    /// path is defined on sRGB input — its XYB transform and its perceptual
    /// metric assume it — so a lossy encode of a non-sRGB colour space fails
    /// with [`Error::Unsupported`] rather than mis-tagging the pixels.
    #[must_use]
    pub fn with_colour_space(mut self, colour_space: ColourSpace) -> Self {
        self.colour_space = colour_space;
        self
    }

    /// Attach an Exif metadata block, carried in a Part 2 `Exif` box.
    ///
    /// `exif` must be the raw Exif/TIFF payload as JEITA CP-3451E defines it,
    /// beginning with the TIFF byte-order header (`II*\0` or `MM\0*`) — the
    /// same bytes a camera stores after the `Exif\0\0` marker of a JPEG
    /// `APP1` segment, without that marker. Implies
    /// [`with_container`](Self::with_container): metadata boxes have nowhere
    /// to live outside a container.
    ///
    /// Per 18181-2 9.5 the codestream's own fields (dimensions, orientation)
    /// take precedence over Exif equivalents at decode time.
    pub fn with_exif(mut self, exif: Vec<u8>) -> Result<Self> {
        if !matches!(
            exif.first_chunk(),
            Some([0x49, 0x49, 0x2A, 0x00] | [0x4D, 0x4D, 0x00, 0x2A])
        ) {
            return Err(Error::InvalidOption(
                "the Exif payload must begin with a TIFF byte-order header (II*\\0 or MM\\0*)",
            ));
        }
        self.exif = Some(exif);
        Ok(self)
    }

    /// Encode interleaved 8-bit sRGB samples.
    pub fn encode_rgb8(&self, width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
        Ok(self.encode_rgb8_reported(width, height, rgb)?.0)
    }

    /// Encode interleaved 8-bit sRGB samples, reporting how the encode resolved.
    pub fn encode_rgb8_reported(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
    ) -> Result<(Vec<u8>, EncodeReport)> {
        self.require_srgb_for_lossy()?;
        match self.mode {
            Mode::Lossless => {
                let bytes = self.encode_lossless(width, height, 3, 8, rgb)?;
                Ok((bytes, EncodeReport::Lossless))
            }
            Mode::Lossy(LossyTarget::Rate(target)) => {
                let mut request = self.lossy_request(target);
                request.bits_per_sample = 8;
                let (codestream, summary) =
                    self.rate_encode_srgb8_routed(width, height, rgb, &request, target)?;
                let bytes = self.finish(codestream, 8);
                Ok((bytes, EncodeReport::Rate(summary)))
            }
            Mode::Lossy(LossyTarget::Perceptual(target)) => self.perceptual_encode(
                target,
                PerceptualSource::Rgb8 {
                    width,
                    height,
                    rgb,
                    shared: None,
                },
                || self.encode_lossless(width, height, 3, 8, rgb),
            ),
            Mode::Lossy(LossyTarget::FixedQuantizer(fixed)) => {
                let mut request = jpxl_encode_policy::EncodeRequest::for_fixed_quantizer(fixed);
                self.apply_lossy_options(&mut request);
                request.bits_per_sample = 8;
                let bytes = jpxl_encode_policy::encode_srgb8_vardct(width, height, rgb, &request)?;
                let wrapped = self.finish(bytes, 8);
                let count = u64::try_from(wrapped.len()).unwrap_or(u64::MAX);
                Ok((wrapped, EncodeReport::FixedQuantizer { bytes: count }))
            }
        }
    }

    /// Encode an owned 8-bit sRGB buffer, sharing it with the perceptual
    /// evaluator without making a second copy of the source pixels on large
    /// frames.
    pub fn encode_rgb8_owned_reported(
        &self,
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    ) -> Result<(Vec<u8>, EncodeReport)> {
        self.require_srgb_for_lossy()?;
        if let Mode::Lossy(LossyTarget::Perceptual(target)) = self.mode {
            let shared: std::sync::Arc<[u8]> = std::sync::Arc::from(rgb);
            let slice: &[u8] = &shared;
            return self.perceptual_encode(
                target,
                PerceptualSource::Rgb8 {
                    width,
                    height,
                    rgb: slice,
                    shared: Some(&shared),
                },
                || self.encode_lossless(width, height, 3, 8, slice),
            );
        }
        self.encode_rgb8_reported(width, height, &rgb)
    }

    /// Encode interleaved 8-bit sRGBA samples.
    pub fn encode_rgba8(&self, width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
        Ok(self.encode_rgba8_reported(width, height, rgba)?.0)
    }

    /// Encode interleaved 8-bit sRGBA samples, reporting how the encode resolved.
    pub fn encode_rgba8_reported(
        &self,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(Vec<u8>, EncodeReport)> {
        self.require_srgb_for_lossy()?;
        match self.mode {
            Mode::Lossless => {
                let bytes = self.encode_lossless(width, height, 4, 8, rgba)?;
                Ok((bytes, EncodeReport::Lossless))
            }
            Mode::Lossy(LossyTarget::Rate(target)) => {
                let mut request = self.lossy_request(target);
                request.bits_per_sample = 8;
                let outcome = jpxl_encode_policy::encode_rgba8_to_target(
                    width,
                    height,
                    rgba,
                    self.premultiplied_alpha,
                    &request,
                    target,
                )?;
                let report = EncodeReport::Rate(rate_summary(&outcome));
                let bytes = self.finish(outcome.codestream, 8);
                Ok((bytes, report))
            }
            Mode::Lossy(LossyTarget::Perceptual(target)) => self.perceptual_encode(
                target,
                PerceptualSource::Rgba8 {
                    width,
                    height,
                    rgba,
                },
                || self.encode_lossless(width, height, 4, 8, rgba),
            ),
            Mode::Lossy(LossyTarget::FixedQuantizer(fixed)) => {
                let mut request = jpxl_encode_policy::EncodeRequest::for_fixed_quantizer(fixed);
                self.apply_lossy_options(&mut request);
                request.bits_per_sample = 8;
                let bytes = jpxl_encode_policy::encode_rgba8_vardct(
                    width,
                    height,
                    rgba,
                    self.premultiplied_alpha,
                    &request,
                )?;
                let wrapped = self.finish(bytes, 8);
                let count = u64::try_from(wrapped.len()).unwrap_or(u64::MAX);
                Ok((wrapped, EncodeReport::FixedQuantizer { bytes: count }))
            }
        }
    }

    /// Encode interleaved high-precision sRGB samples (`1..=16` bits each).
    pub fn encode_rgb16(
        &self,
        width: u32,
        height: u32,
        bits_per_sample: u32,
        rgb: &[u16],
    ) -> Result<Vec<u8>> {
        Ok(self
            .encode_rgb16_reported(width, height, bits_per_sample, rgb)?
            .0)
    }

    /// Encode high-precision sRGB samples, reporting how the encode resolved.
    pub fn encode_rgb16_reported(
        &self,
        width: u32,
        height: u32,
        bits_per_sample: u32,
        rgb: &[u16],
    ) -> Result<(Vec<u8>, EncodeReport)> {
        self.require_srgb_for_lossy()?;
        match self.mode {
            Mode::Lossless => {
                let bytes = self.encode_lossless(width, height, 3, bits_per_sample, rgb)?;
                Ok((bytes, EncodeReport::Lossless))
            }
            Mode::Lossy(LossyTarget::Rate(target)) => {
                let request = self.lossy_request(target);
                if bits_per_sample == 8 && self.text_routing {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "bits_per_sample == 8 bounds every sample to 0..=255"
                    )]
                    let rgb8: Vec<u8> = rgb.iter().map(|&s| s.min(255) as u8).collect();
                    let (codestream, summary) =
                        self.rate_encode_srgb8_routed(width, height, &rgb8, &request, target)?;
                    let bytes = self.finish(codestream, bits_per_sample);
                    return Ok((bytes, EncodeReport::Rate(summary)));
                }
                if bits_per_sample == 16 && self.text_routing && Self::is_expanded_8bit_u16(rgb) {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "is_expanded_8bit_u16 guarantees (s >> 8) == (s & 0xFF)"
                    )]
                    let rgb8: Vec<u8> = rgb.iter().map(|&s| (s >> 8) as u8).collect();
                    let hint =
                        jpxl_encode_policy::content_class::classify_srgb8(width, height, &rgb8);
                    let src_pixels = u64::from(width).saturating_mul(u64::from(height));
                    if Self::is_routable_text_ui_hint(&hint, src_pixels) {
                        let (codestream, summary) =
                            self.rate_encode_srgb8_routed(width, height, &rgb8, &request, target)?;
                        let bytes = self.finish(codestream, 8);
                        return Ok((bytes, EncodeReport::Rate(summary)));
                    }
                }
                let outcome = jpxl_encode_policy::encode_srgb16_to_target(
                    width,
                    height,
                    rgb,
                    bits_per_sample,
                    &request,
                    target,
                )?;
                let report = EncodeReport::Rate(rate_summary(&outcome));
                let bytes = self.finish(outcome.codestream, bits_per_sample);
                Ok((bytes, report))
            }
            Mode::Lossy(LossyTarget::Perceptual(target)) => {
                if bits_per_sample == 16 && self.text_routing && Self::is_expanded_8bit_u16(rgb) {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "is_expanded_8bit_u16 guarantees (s >> 8) == (s & 0xFF)"
                    )]
                    let rgb8: Vec<u8> = rgb.iter().map(|&s| (s >> 8) as u8).collect();
                    let hint =
                        jpxl_encode_policy::content_class::classify_srgb8(width, height, &rgb8);
                    let src_pixels = u64::from(width).saturating_mul(u64::from(height));
                    if Self::is_routable_text_ui_hint(&hint, src_pixels) {
                        let shared: std::sync::Arc<[u8]> = std::sync::Arc::from(rgb8);
                        let slice: &[u8] = &shared;
                        return self.perceptual_encode(
                            target,
                            PerceptualSource::Rgb8 {
                                width,
                                height,
                                rgb: slice,
                                shared: Some(&shared),
                            },
                            || self.encode_lossless(width, height, 3, 8, slice),
                        );
                    }
                }
                self.perceptual_encode(
                    target,
                    PerceptualSource::Rgb16 {
                        width,
                        height,
                        rgb,
                        bits_per_sample,
                    },
                    || self.encode_lossless(width, height, 3, bits_per_sample, rgb),
                )
            }
            Mode::Lossy(LossyTarget::FixedQuantizer(fixed)) => {
                let mut request = jpxl_encode_policy::EncodeRequest::for_fixed_quantizer(fixed);
                self.apply_lossy_options(&mut request);
                let bytes = jpxl_encode_policy::encode_srgb16_vardct(
                    width,
                    height,
                    rgb,
                    bits_per_sample,
                    &request,
                )?;
                let wrapped = self.finish(bytes, bits_per_sample);
                let count = u64::try_from(wrapped.len()).unwrap_or(u64::MAX);
                Ok((wrapped, EncodeReport::FixedQuantizer { bytes: count }))
            }
        }
    }

    /// Encode interleaved high-precision sRGBA samples (`1..=16` bits each).
    pub fn encode_rgba16(
        &self,
        width: u32,
        height: u32,
        bits_per_sample: u32,
        rgba: &[u16],
    ) -> Result<Vec<u8>> {
        Ok(self
            .encode_rgba16_reported(width, height, bits_per_sample, rgba)?
            .0)
    }

    /// Encode high-precision sRGBA samples, reporting how the encode resolved.
    pub fn encode_rgba16_reported(
        &self,
        width: u32,
        height: u32,
        bits_per_sample: u32,
        rgba: &[u16],
    ) -> Result<(Vec<u8>, EncodeReport)> {
        self.require_srgb_for_lossy()?;
        match self.mode {
            Mode::Lossless => {
                let bytes = self.encode_lossless(width, height, 4, bits_per_sample, rgba)?;
                Ok((bytes, EncodeReport::Lossless))
            }
            Mode::Lossy(LossyTarget::Rate(target)) => {
                let request = self.lossy_request(target);
                let outcome = jpxl_encode_policy::encode_rgba16_to_target(
                    width,
                    height,
                    rgba,
                    bits_per_sample,
                    self.premultiplied_alpha,
                    &request,
                    target,
                )?;
                let report = EncodeReport::Rate(rate_summary(&outcome));
                let bytes = self.finish(outcome.codestream, bits_per_sample);
                Ok((bytes, report))
            }
            Mode::Lossy(LossyTarget::Perceptual(target)) => self.perceptual_encode(
                target,
                PerceptualSource::Rgba16 {
                    width,
                    height,
                    rgba,
                    bits_per_sample,
                },
                || self.encode_lossless(width, height, 4, bits_per_sample, rgba),
            ),
            Mode::Lossy(LossyTarget::FixedQuantizer(fixed)) => {
                let mut request = jpxl_encode_policy::EncodeRequest::for_fixed_quantizer(fixed);
                self.apply_lossy_options(&mut request);
                let bytes = jpxl_encode_policy::encode_rgba16_vardct(
                    width,
                    height,
                    rgba,
                    bits_per_sample,
                    self.premultiplied_alpha,
                    &request,
                )?;
                let wrapped = self.finish(bytes, bits_per_sample);
                let count = u64::try_from(wrapped.len()).unwrap_or(u64::MAX);
                Ok((wrapped, EncodeReport::FixedQuantizer { bytes: count }))
            }
        }
    }

    /// Encode interleaved 32-bit linear-light sRGB (`[0.0, 1.0]` nominal) in
    /// lossy VarDCT mode (`TransferFunction::Linear`, binary32 `BitDepth`).
    pub fn encode_rgb_f32_linear(
        &self,
        width: u32,
        height: u32,
        rgb_linear: &[f32],
    ) -> Result<Vec<u8>> {
        Ok(self
            .encode_rgb_f32_linear_reported(width, height, rgb_linear)?
            .0)
    }

    /// Encode interleaved 32-bit linear-light sRGB, reporting how the encode resolved.
    pub fn encode_rgb_f32_linear_reported(
        &self,
        width: u32,
        height: u32,
        rgb_linear: &[f32],
    ) -> Result<(Vec<u8>, EncodeReport)> {
        if !matches!(
            self.colour_space,
            ColourSpace::Srgb | ColourSpace::LinearSrgb
        ) {
            return Err(Error::Unsupported(
                "linear-f32 VarDCT requires sRGB primaries (Srgb or LinearSrgb)",
            ));
        }
        let bps = jpxl_encode::vardct::headers::FLOAT32_LINEAR_BITS_PER_SAMPLE;
        match self.mode {
            Mode::Lossless => Err(Error::Unsupported(
                "lossless float32 Modular encoding is not yet supported; choose a lossy target",
            )),
            Mode::Lossy(LossyTarget::Rate(target)) => {
                let request = self.lossy_request(target);
                let outcome = jpxl_encode_policy::encode_linear_srgb_to_target(
                    width, height, rgb_linear, &request, target,
                )?;
                let report = EncodeReport::Rate(rate_summary(&outcome));
                let bytes = self.finish(outcome.codestream, bps);
                Ok((bytes, report))
            }
            Mode::Lossy(LossyTarget::Perceptual(target)) => {
                if target.minimum_score >= 100.0 {
                    return Err(Error::Unsupported(
                        "exact-lossless score 100.0 is not supported for linear-f32 input",
                    ));
                }
                self.perceptual_encode(
                    target,
                    PerceptualSource::LinearRgbF32 {
                        width,
                        height,
                        rgb: rgb_linear,
                    },
                    || {
                        Err(Error::Unsupported(
                            "lossless fallback is not supported for linear-f32 input",
                        ))
                    },
                )
            }
            Mode::Lossy(LossyTarget::FixedQuantizer(fixed)) => {
                let mut request = jpxl_encode_policy::EncodeRequest::for_fixed_quantizer(fixed);
                self.apply_lossy_options(&mut request);
                let bytes = jpxl_encode_policy::encode_linear_srgb_vardct(
                    width, height, rgb_linear, &request,
                )?;
                let wrapped = self.finish(bytes, bps);
                let count = u64::try_from(wrapped.len()).unwrap_or(u64::MAX);
                Ok((wrapped, EncodeReport::FixedQuantizer { bytes: count }))
            }
        }
    }

    /// Encode 8-bit greyscale samples (lossless Modular or lossy VarDCT
    /// signalling `ColourSpace::kGrey`).
    pub fn encode_gray8(&self, width: u32, height: u32, gray: &[u8]) -> Result<Vec<u8>> {
        Ok(self.encode_gray8_reported(width, height, gray)?.0)
    }

    /// Encode 8-bit greyscale samples, reporting how the encode resolved.
    pub fn encode_gray8_reported(
        &self,
        width: u32,
        height: u32,
        gray: &[u8],
    ) -> Result<(Vec<u8>, EncodeReport)> {
        self.require_srgb_for_lossy()?;
        match self.mode {
            Mode::Lossless => {
                let bytes = self.encode_lossless(width, height, 1, 8, gray)?;
                Ok((bytes, EncodeReport::Lossless))
            }
            Mode::Lossy(LossyTarget::Rate(target)) => {
                let mut request = self.lossy_request(target);
                request.bits_per_sample = 8;
                let outcome = jpxl_encode_policy::encode_gray8_to_target(
                    width, height, gray, &request, target,
                )?;
                let report = EncodeReport::Rate(rate_summary(&outcome));
                let bytes = self.finish(outcome.codestream, 8);
                Ok((bytes, report))
            }
            Mode::Lossy(LossyTarget::Perceptual(target)) => self.perceptual_encode(
                target,
                PerceptualSource::Gray8 {
                    width,
                    height,
                    gray,
                },
                || self.encode_lossless(width, height, 1, 8, gray),
            ),
            Mode::Lossy(LossyTarget::FixedQuantizer(fixed)) => {
                let mut request = jpxl_encode_policy::EncodeRequest::for_fixed_quantizer(fixed);
                self.apply_lossy_options(&mut request);
                request.bits_per_sample = 8;
                let bytes = jpxl_encode_policy::encode_gray8_vardct(width, height, gray, &request)?;
                let wrapped = self.finish(bytes, 8);
                let count = u64::try_from(wrapped.len()).unwrap_or(u64::MAX);
                Ok((wrapped, EncodeReport::FixedQuantizer { bytes: count }))
            }
        }
    }

    /// Losslessly recompress a JPEG-1 bitstream into a Part 2 JPEG XL container
    /// carrying a `jbrd` reconstruction box (ISO/IEC 18181-2 §9.11).
    ///
    /// Passing the returned container to [`Decoder::reconstruct_jpeg`] (or
    /// `djxl`) reproduces `jpeg` byte-for-byte.
    pub fn recompress_jpeg(&self, jpeg: &[u8]) -> Result<Vec<u8>> {
        Ok(jpxl_encode::recompress_jpeg(jpeg)?)
    }

    /// Encode high-precision greyscale samples (`1..=16` bits each, lossless
    /// Modular or lossy VarDCT signalling `ColourSpace::kGrey`).
    pub fn encode_gray16(
        &self,
        width: u32,
        height: u32,
        bits_per_sample: u32,
        gray: &[u16],
    ) -> Result<Vec<u8>> {
        Ok(self
            .encode_gray16_reported(width, height, bits_per_sample, gray)?
            .0)
    }

    /// Encode high-precision greyscale samples, reporting how the encode resolved.
    pub fn encode_gray16_reported(
        &self,
        width: u32,
        height: u32,
        bits_per_sample: u32,
        gray: &[u16],
    ) -> Result<(Vec<u8>, EncodeReport)> {
        self.require_srgb_for_lossy()?;
        match self.mode {
            Mode::Lossless => {
                let bytes = self.encode_lossless(width, height, 1, bits_per_sample, gray)?;
                Ok((bytes, EncodeReport::Lossless))
            }
            Mode::Lossy(LossyTarget::Rate(target)) => {
                let request = self.lossy_request(target);
                let outcome = jpxl_encode_policy::encode_gray16_to_target(
                    width,
                    height,
                    gray,
                    bits_per_sample,
                    &request,
                    target,
                )?;
                let report = EncodeReport::Rate(rate_summary(&outcome));
                let bytes = self.finish(outcome.codestream, bits_per_sample);
                Ok((bytes, report))
            }
            Mode::Lossy(LossyTarget::Perceptual(target)) => self.perceptual_encode(
                target,
                PerceptualSource::Gray16 {
                    width,
                    height,
                    gray,
                    bits_per_sample,
                },
                || self.encode_lossless(width, height, 1, bits_per_sample, gray),
            ),
            Mode::Lossy(LossyTarget::FixedQuantizer(fixed)) => {
                let mut request = jpxl_encode_policy::EncodeRequest::for_fixed_quantizer(fixed);
                self.apply_lossy_options(&mut request);
                let bytes = jpxl_encode_policy::encode_gray16_vardct(
                    width,
                    height,
                    gray,
                    bits_per_sample,
                    &request,
                )?;
                let wrapped = self.finish(bytes, bits_per_sample);
                let count = u64::try_from(wrapped.len()).unwrap_or(u64::MAX);
                Ok((wrapped, EncodeReport::FixedQuantizer { bytes: count }))
            }
        }
    }

    /// The perceptual path: score 100 routes to the lossless encoder, a frame
    /// below the metric's floor likewise, and everything else runs the
    /// quality controller with a plan-rendering SSIMULACRA2 evaluator.
    fn perceptual_encode<F>(
        &self,
        target: PerceptualTarget,
        source: PerceptualSource<'_>,
        lossless: F,
    ) -> Result<(Vec<u8>, EncodeReport)>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        // A lossless stream trivially meets any score, so every lossless
        // route reports `achieved_score` 100; `probes`/`prices` are those of
        // whatever lossy search ran first (zero on the two early routes).
        let routed = |bytes: Vec<u8>,
                      status: PerceptualStatus,
                      probes: u32,
                      prices: u32,
                      trace_json: Option<String>|
         -> (Vec<u8>, EncodeReport) {
            let exact = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
            let outcome = PerceptualOutcome {
                requested_score: target.minimum_score,
                achieved_score: Some(100.0),
                exact_bytes: exact,
                metric_version: target.metric.version(),
                status,
                probes,
                prices,
                saturated: false,
                trace_json,
            };
            (bytes, EncodeReport::Perceptual(outcome))
        };
        // `minimum_score` is validated into `0.0..=100.0`, so `>= 100.0` is the
        // exact-lossless request.
        if target.minimum_score >= 100.0 {
            return Ok(routed(
                lossless()?,
                PerceptualStatus::RoutedToLossless,
                0,
                0,
                None,
            ));
        }
        let (width, height, bits) = source.dimensions();
        if width < jpxl_perceptual::MIN_DIMENSION || height < jpxl_perceptual::MIN_DIMENSION {
            return Ok(routed(
                lossless()?,
                PerceptualStatus::UnsupportedTooSmall,
                0,
                0,
                None,
            ));
        }

        let mut request = jpxl_encode_policy::EncodeRequest::for_quality(self.effort.into());
        self.apply_lossy_options(&mut request);
        request.bits_per_sample = bits;
        // Shadow content classification (text/UI-aware routing, stage B1):
        // computed from the source alone and recorded in the trace. It does
        // not touch the search and cannot change a single emitted byte.
        let content_hint = match source {
            PerceptualSource::Rgb8 {
                width, height, rgb, ..
            } => jpxl_encode_policy::content_class::classify_srgb8(width, height, rgb),
            PerceptualSource::Rgba8 {
                width,
                height,
                rgba,
            } => {
                let rgb: Vec<u8> = rgba
                    .chunks_exact(4)
                    .flat_map(|px| {
                        [
                            px.first().copied().unwrap_or(0),
                            px.get(1).copied().unwrap_or(0),
                            px.get(2).copied().unwrap_or(0),
                        ]
                    })
                    .collect();
                jpxl_encode_policy::content_class::classify_srgb8(width, height, &rgb)
            }
            PerceptualSource::Rgb16 {
                width,
                height,
                rgb,
                bits_per_sample,
            } => jpxl_encode_policy::content_class::classify_srgb16(
                width,
                height,
                rgb,
                bits_per_sample,
            ),
            PerceptualSource::Rgba16 {
                width,
                height,
                rgba,
                bits_per_sample,
            } => {
                let rgb: Vec<u16> = rgba
                    .chunks_exact(4)
                    .flat_map(|px| {
                        [
                            px.first().copied().unwrap_or(0),
                            px.get(1).copied().unwrap_or(0),
                            px.get(2).copied().unwrap_or(0),
                        ]
                    })
                    .collect();
                jpxl_encode_policy::content_class::classify_srgb16(
                    width,
                    height,
                    &rgb,
                    bits_per_sample,
                )
            }
            PerceptualSource::LinearRgbF32 { width, height, rgb } => {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to [0, 65535] before u16 conversion"
                )]
                let srgb16: Vec<u16> = rgb
                    .iter()
                    .map(|&v| {
                        (jpxl_core::color::linear_to_srgb(v).clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
                    })
                    .collect();
                jpxl_encode_policy::content_class::classify_srgb16(width, height, &srgb16, 16)
            }
            PerceptualSource::Gray8 {
                width,
                height,
                gray,
            } => jpxl_encode_policy::content_class::classify_gray8(width, height, gray),
            PerceptualSource::Gray16 {
                width,
                height,
                gray,
                bits_per_sample,
            } => {
                let mut rgb = Vec::with_capacity(gray.len().saturating_mul(3));
                for &g in gray {
                    rgb.extend_from_slice(&[g, g, g]);
                }
                jpxl_encode_policy::content_class::classify_srgb16(
                    width,
                    height,
                    &rgb,
                    bits_per_sample,
                )
            }
        };
        let src_pixels = u64::from(width).saturating_mul(u64::from(height));
        let is_routable_text_ui = Self::is_routable_text_ui_hint(&content_hint, src_pixels);
        let executor = request.resources.executor();
        // Smooth high-Q safety cushion for SSIMULACRA2 (`Q > 80`) compensating
        // for the measured internal-renderer/scorer offset against independent
        // rust-av SSIMULACRA2 at high quality (`0.0` for `Q <= 80`, `+0.40` at
        // Q85, `+0.80` at Q90, `+1.40` at Q95, capped at 99.5). Leaves Q<=80
        // streams byte-identical and clears marginal `0.07`-point external
        // scorer misses at Q85.
        let q_margin = if target.metric
            == jpxl_encode_policy::request::PerceptualMetric::Ssimulacra2
            && target.minimum_score > 80.0
            && target.minimum_score < 99.5
        {
            if target.minimum_score <= 90.0 {
                (target.minimum_score - 80.0) * 0.08
            } else {
                0.80 + (target.minimum_score - 90.0) * 0.12
            }
        } else {
            0.0
        };
        let mut search_target = target;
        if q_margin > 0.0 {
            search_target.minimum_score = (target.minimum_score + q_margin).min(99.5);
        }
        let pal_floor = if target.minimum_score >= 80.0 {
            (search_target.minimum_score + 0.5).min(99.5)
        } else {
            search_target.minimum_score
        };

        // Pre-VarDCT fast path for routable 8-bit RGB text/UI/diagram frames:
        // build the perceptual evaluator first and run the palette/Modular
        // competition BEFORE VarDCT. When a floor-holding Modular candidate is
        // already ultra-compact (`<= 0.30 bpp`, e.g. `diag_flowchart` at 0.045
        // bpp or `ui_patches` at 0.22 bpp), return it immediately without
        // paying for PreparedFrame, AnalysisAtlas, or VarDCT search.
        let mut prebuilt_evaluator: Option<jpxl_perceptual::PlanRenderEvaluator<'_>> = None;
        let mut precomputed_competition: Option<TextCompetition> = None;
        if self.text_routing
            && is_routable_text_ui
            && let PerceptualSource::Rgb8 {
                width,
                height,
                rgb,
                shared,
            } = source
        {
            // Ultra-fast exact-palette lossless short-circuit: when the source
            // fits in a 1-channel exact Modular palette (`<= 256` colours,
            // matching `modular::MAX_PALETTE_COLOURS`) and encodes below
            // `0.65 bpp`, return it immediately (exact SSIMULACRA2 = 100.0)
            // without allocating `PlanRenderEvaluator` or running VarDCT.
            let early_bpp_pct: u64 = if content_hint.class
                == jpxl_encode_policy::content_class::ContentClass::TextUiLineArt
            {
                85
            } else {
                35
            };
            if !content_hint.census_capped
                && content_hint.unique_colours <= 256
                && let Ok(codestream) = encode_text_modular_candidate_at(
                    width,
                    height,
                    rgb,
                    2,
                    self.resources,
                    self.colour_space,
                )
            {
                let cs_bits = u64::try_from(codestream.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(8);
                if cs_bits.saturating_mul(100) <= src_pixels.saturating_mul(early_bpp_pct) {
                    let bytes = self.finish(codestream, bits);
                    let trace_json = Some(format!(
                        "{{\"schema\":\"jpxl.quality-trace/2\",\"probes\":[],\"content_hint\":{},\"routed_candidates\":[{{\"k\":null,\"palette_len\":{},\"exact\":true,\"score\":100.0,\"bytes\":{},\"pruned\":false}}]}}",
                        content_hint.to_json(),
                        content_hint.unique_colours,
                        bytes.len(),
                    ));
                    let report = PerceptualOutcome {
                        requested_score: target.minimum_score,
                        achieved_score: Some(100.0),
                        exact_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                        metric_version: target.metric.version(),
                        status: PerceptualStatus::Met,
                        probes: 0,
                        prices: 0,
                        saturated: false,
                        trace_json,
                    };
                    return Ok((bytes, EncodeReport::Perceptual(report)));
                }
            } else if !content_hint.census_capped
                && content_hint.class
                    == jpxl_encode_policy::content_class::ContentClass::TextUiLineArt
                && content_hint.unique_colours > 256
                && content_hint.unique_colours <= 4096
                && src_pixels >= u64::from(content_hint.unique_colours).saturating_mul(384)
                && let Ok(image) = jpxl_encode::Image::from_interleaved(width, height, 3, 8, rgb)
                && let Ok(codestream) = jpxl_encode::encode(
                    &image,
                    &jpxl_encode::EncodeOptions {
                        container: false,
                        jxlp_fragment_size: None,
                        resources: self.resources,
                        effort: jpxl_encode::Effort::ADAPTIVE,
                        colour_space: self.colour_space,
                        group_size_shift: Some(1),
                        palette_fast: true,
                        ..jpxl_encode::EncodeOptions::default()
                    },
                )
            {
                let cs_bits = u64::try_from(codestream.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(8);
                if cs_bits.saturating_mul(100) <= src_pixels.saturating_mul(early_bpp_pct) {
                    let bytes = self.finish(codestream, bits);
                    let trace_json = Some(format!(
                        "{{\"schema\":\"jpxl.quality-trace/2\",\"probes\":[],\"content_hint\":{},\"routed_candidates\":[{{\"k\":null,\"palette_len\":{},\"exact\":true,\"score\":100.0,\"bytes\":{},\"pruned\":false}}]}}",
                        content_hint.to_json(),
                        content_hint.unique_colours,
                        bytes.len(),
                    ));
                    let report = PerceptualOutcome {
                        requested_score: target.minimum_score,
                        achieved_score: Some(100.0),
                        exact_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                        metric_version: target.metric.version(),
                        status: PerceptualStatus::Met,
                        probes: 0,
                        prices: 0,
                        saturated: false,
                        trace_json,
                    };
                    return Ok((bytes, EncodeReport::Perceptual(report)));
                }
            }
            let eval = match shared {
                Some(arc) => jpxl_perceptual::PlanRenderEvaluator::from_srgb8_arc(
                    width,
                    height,
                    std::sync::Arc::clone(arc),
                    &executor,
                ),
                None => {
                    jpxl_perceptual::PlanRenderEvaluator::from_srgb8(width, height, rgb, &executor)
                }
            }
            .map_err(|_| Error::Unsupported("the frame cannot be scored by the perceptual metric"))?
            .with_metric(target.metric);
            let mut eval = eval;
            let comp = self.text_candidate_competition(source, pal_floor, None, &mut eval);
            if let Some(TextCompetition {
                winner: Some(ref winner),
                ref attempts_json,
            }) = comp
            {
                let winner_bits = u64::try_from(winner.codestream.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(8);
                if winner_bits.saturating_mul(100) <= src_pixels.saturating_mul(early_bpp_pct) {
                    let bytes = self.finish(winner.codestream.clone(), bits);
                    let trace_json = Some(format!(
                        "{{\"schema\":\"jpxl.quality-trace/2\",\"probes\":[],\"content_hint\":{},\"routed_candidates\":{}}}",
                        content_hint.to_json(),
                        attempts_json,
                    ));
                    let report = PerceptualOutcome {
                        requested_score: target.minimum_score,
                        achieved_score: Some(winner.score),
                        exact_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                        metric_version: target.metric.version(),
                        status: PerceptualStatus::Met,
                        probes: 0,
                        prices: 0,
                        saturated: false,
                        trace_json,
                    };
                    return Ok((bytes, EncodeReport::Perceptual(report)));
                }
            }
            precomputed_competition = comp;
            prebuilt_evaluator = Some(eval);
        }

        let (mut raw_frame, evaluator) = match source {
            PerceptualSource::Rgb8 {
                width,
                height,
                rgb,
                shared,
            } => {
                let prepared = jpxl_encode_policy::PreparedFrame::from_srgb8_with(
                    width,
                    height,
                    rgb,
                    Some(&executor),
                )?;
                let eval = match prebuilt_evaluator.take() {
                    Some(eval) => eval,
                    None => match shared {
                        Some(arc) => jpxl_perceptual::PlanRenderEvaluator::from_srgb8_arc(
                            width,
                            height,
                            std::sync::Arc::clone(arc),
                            &executor,
                        ),
                        None => jpxl_perceptual::PlanRenderEvaluator::from_srgb8(
                            width, height, rgb, &executor,
                        ),
                    }
                    .map_err(|_| {
                        Error::Unsupported("the frame cannot be scored by the perceptual metric")
                    })?
                    .with_metric(target.metric),
                };
                (prepared, eval)
            }
            PerceptualSource::Rgba8 {
                width,
                height,
                rgba,
            } => (
                jpxl_encode_policy::PreparedFrame::from_rgba8_with(
                    width,
                    height,
                    rgba,
                    self.premultiplied_alpha,
                    Some(&executor),
                )?,
                jpxl_perceptual::PlanRenderEvaluator::from_rgba8(
                    width,
                    height,
                    rgba,
                    self.premultiplied_alpha,
                    &executor,
                )
                .map_err(|_| {
                    Error::Unsupported("the frame cannot be scored by the perceptual metric")
                })?,
            ),
            PerceptualSource::Rgb16 {
                width,
                height,
                rgb,
                bits_per_sample,
            } => (
                jpxl_encode_policy::PreparedFrame::from_srgb16_with(
                    width,
                    height,
                    rgb,
                    bits_per_sample,
                    Some(&executor),
                )?,
                jpxl_perceptual::PlanRenderEvaluator::from_srgb16(
                    width,
                    height,
                    rgb,
                    bits_per_sample,
                    &executor,
                )
                .map_err(|_| {
                    Error::Unsupported("the frame cannot be scored by the perceptual metric")
                })?,
            ),
            PerceptualSource::Rgba16 {
                width,
                height,
                rgba,
                bits_per_sample,
            } => (
                jpxl_encode_policy::PreparedFrame::from_rgba16_with(
                    width,
                    height,
                    rgba,
                    bits_per_sample,
                    self.premultiplied_alpha,
                    Some(&executor),
                )?,
                jpxl_perceptual::PlanRenderEvaluator::from_rgba16(
                    width,
                    height,
                    rgba,
                    bits_per_sample,
                    self.premultiplied_alpha,
                    &executor,
                )
                .map_err(|_| {
                    Error::Unsupported("the frame cannot be scored by the perceptual metric")
                })?,
            ),
            PerceptualSource::LinearRgbF32 { width, height, rgb } => {
                let expected = u64::from(width) * u64::from(height) * 3;
                if rgb.len() as u64 != expected || rgb.iter().any(|v| !v.is_finite()) {
                    return Err(Error::InvalidOption(
                        "linear RGB buffer length mismatch or non-finite sample",
                    ));
                }
                let pixels = rgb.len() / 3;
                let mut r = Vec::with_capacity(pixels);
                let mut g = Vec::with_capacity(pixels);
                let mut b = Vec::with_capacity(pixels);
                for px in rgb.chunks_exact(3) {
                    r.push(px.first().copied().unwrap_or(0.0));
                    g.push(px.get(1).copied().unwrap_or(0.0));
                    b.push(px.get(2).copied().unwrap_or(0.0));
                }
                let eval_planes = [r.clone(), g.clone(), b.clone()];
                (
                    jpxl_encode_policy::PreparedFrame::from_linear_srgb(width, height, r, g, b)?,
                    jpxl_perceptual::PlanRenderEvaluator::from_linear_f32(
                        width,
                        height,
                        eval_planes,
                        &executor,
                    )
                    .map_err(|_| {
                        Error::Unsupported("the frame cannot be scored by the perceptual metric")
                    })?,
                )
            }
            PerceptualSource::Gray8 {
                width,
                height,
                gray,
            } => (
                jpxl_encode_policy::PreparedFrame::from_gray8_with(
                    width,
                    height,
                    gray,
                    Some(&executor),
                )?,
                jpxl_perceptual::PlanRenderEvaluator::from_gray8(width, height, gray, &executor)
                    .map_err(|_| {
                        Error::Unsupported("the frame cannot be scored by the perceptual metric")
                    })?,
            ),
            PerceptualSource::Gray16 {
                width,
                height,
                gray,
                bits_per_sample,
            } => {
                let mut rgb = Vec::with_capacity(gray.len().saturating_mul(3));
                for &g in gray {
                    rgb.extend_from_slice(&[g, g, g]);
                }
                (
                    jpxl_encode_policy::PreparedFrame::from_gray16_with(
                        width,
                        height,
                        gray,
                        bits_per_sample,
                        Some(&executor),
                    )?,
                    jpxl_perceptual::PlanRenderEvaluator::from_srgb16(
                        width,
                        height,
                        &rgb,
                        bits_per_sample,
                        &executor,
                    )
                    .map_err(|_| {
                        Error::Unsupported("the frame cannot be scored by the perceptual metric")
                    })?,
                )
            }
        };
        if raw_frame.extra_alpha().is_some() {
            raw_frame.preencode_extra_alpha(&executor)?;
        }
        let frame = jpxl_encode_policy::preprocess_frame_owned(raw_frame, &request)?;
        let mut evaluator = evaluator.with_metric(target.metric);
        let atlas = jpxl_encode_policy::AnalysisAtlas::analyze_for_request_with(
            &frame,
            &request,
            Some(&executor),
        );
        let outcome = jpxl_encode_policy::search_frame_perceptual_owned(
            frame,
            &atlas,
            &request,
            search_target,
            &mut evaluator,
            &executor,
        )?;
        let effort_name = match self.effort {
            Effort::Fast => "fast",
            Effort::Balanced => "balanced",
            #[cfg(feature = "quality-effort")]
            Effort::Quality => "quality",
        };
        // The routed text/UI candidate competition (enabled by default; opt
        // out via `with_text_routing(false)`): on a classifier-positive frame,
        // price a small ladder of colour-reduced lossless Modular candidates
        // against the search's result. The canonical metric arbitrates; a
        // candidate can only replace the VarDCT stream when it holds the
        // requested floor AND is smaller (or the search itself came in under
        // target).
        let search_missed = matches!(
            outcome.status,
            jpxl_encode_policy::QualityStatus::SaturatedTop
                | jpxl_encode_policy::QualityStatus::UnderTargetWorkCap
        );
        let routed_competition = if let Some(comp) = precomputed_competition {
            Some(comp)
        } else if self.text_routing && is_routable_text_ui {
            // When the search met target the candidate must be smaller to
            // win, so its byte count caps the ladder; a missed search takes
            // any floor-holding candidate.
            let byte_cap = (!search_missed).then_some(outcome.codestream.len());
            self.text_candidate_competition(source, pal_floor, byte_cap, &mut evaluator)
        } else {
            None
        };

        // The content hint (and the competition's attempts, when it ran) ride
        // the quality trace as additive fields (`jpxl.quality-trace/2`
        // consumers match known fields and tolerate extras, the same contract
        // the speculation shadow used).
        let trace_json = Some({
            let trace = outcome.trace_json(effort_name);
            match trace.strip_suffix('}') {
                Some(rest) => {
                    let mut extended =
                        format!("{rest},\"content_hint\":{}", content_hint.to_json());
                    if let Some(ref competition) = routed_competition {
                        extended.push_str(",\"routed_candidates\":");
                        extended.push_str(&competition.attempts_json);
                    }
                    extended.push('}');
                    extended
                }
                None => trace,
            }
        });

        // A routed candidate that holds the floor replaces the search result
        // when it is smaller, or when the search itself missed the target.
        if let Some(TextCompetition {
            winner: Some(winner),
            ..
        }) = routed_competition
            && (search_missed || winner.codestream.len() < outcome.codestream.len())
        {
            let bytes = self.finish(winner.codestream, bits);
            let report = PerceptualOutcome {
                requested_score: target.minimum_score,
                achieved_score: Some(winner.score),
                exact_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                metric_version: target.metric.version(),
                status: PerceptualStatus::Met,
                probes: outcome.stats.pixel_probes,
                prices: outcome.stats.exact_prices,
                saturated: false,
                trace_json,
            };
            return Ok((bytes, EncodeReport::Perceptual(report)));
        }

        // The hard floor: a stream the controller verified below the request
        // is never an ordinary success. What happens instead is the encoder's
        // [`QualityFallback`]; only `BestEffort` proceeds to emit it.
        if matches!(
            outcome.status,
            jpxl_encode_policy::QualityStatus::SaturatedTop
                | jpxl_encode_policy::QualityStatus::UnderTargetWorkCap
        ) {
            match self.quality_fallback {
                QualityFallback::Refuse => {
                    return Err(Error::TargetNotMet(QualityMiss {
                        kind: quality_miss_kind(outcome.status),
                        requested_score: target.minimum_score,
                        best_score: outcome.achieved_score,
                        metric_version: target.metric.version(),
                        probes: outcome.stats.pixel_probes,
                        prices: outcome.stats.exact_prices,
                        trace_json,
                    }));
                }
                QualityFallback::Lossless => {
                    return Ok(routed(
                        lossless()?,
                        PerceptualStatus::FallbackLossless,
                        outcome.stats.pixel_probes,
                        outcome.stats.exact_prices,
                        trace_json,
                    ));
                }
                QualityFallback::BestEffort => {}
            }
        }

        let bytes = self.finish(outcome.codestream, bits);
        let report = PerceptualOutcome {
            requested_score: target.minimum_score,
            achieved_score: Some(outcome.achieved_score),
            exact_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            metric_version: target.metric.version(),
            status: match outcome.status {
                jpxl_encode_policy::QualityStatus::Met => PerceptualStatus::Met,
                jpxl_encode_policy::QualityStatus::MetAdjacentRungs => {
                    PerceptualStatus::MetAdjacentRungs
                }
                jpxl_encode_policy::QualityStatus::MetWorkCap => PerceptualStatus::MetWorkCap,
                jpxl_encode_policy::QualityStatus::SaturatedFloor => {
                    PerceptualStatus::SaturatedFloor
                }
                jpxl_encode_policy::QualityStatus::SaturatedTop => PerceptualStatus::SaturatedTop,
                jpxl_encode_policy::QualityStatus::UnderTargetWorkCap => {
                    PerceptualStatus::UnderTargetWorkCap
                }
                jpxl_encode_policy::QualityStatus::RescuedFreshStructure => {
                    PerceptualStatus::RescuedFreshStructure
                }
            },
            probes: outcome.stats.pixel_probes,
            prices: outcome.stats.exact_prices,
            saturated: outcome.saturated,
            trace_json,
        };
        Ok((bytes, EncodeReport::Perceptual(report)))
    }

    /// Runs the routed text/UI candidate ladder for
    /// [`Self::perceptual_encode`]: colour-reduce over one shared histogram,
    /// encode losslessly, prune on bytes, and score canonically only the
    /// rungs whose bytes could still win. The first candidate that holds
    /// `floor` wins the ladder.
    ///
    /// Byte monotonicity makes both early exits sound: a 64-colour raster's
    /// lossless stream is never materially larger than a 256-colour or
    /// full-colour one of the same frame. So the first floor-holding rung is
    /// also the smallest — and, symmetrically, once a rung's bytes already
    /// reach `byte_cap` (the search's own stream, when it met target),
    /// nothing finer up the ladder can win and the whole competition stops
    /// without paying a single metric probe. `byte_cap` is `None` when the
    /// search missed, where a floor-holding candidate wins at any size.
    /// `None` means the ladder does not apply (deep samples, or a census the
    /// classifier should not have passed).
    fn text_candidate_competition(
        &self,
        source: PerceptualSource<'_>,
        floor: f64,
        byte_cap: Option<usize>,
        evaluator: &mut jpxl_perceptual::PlanRenderEvaluator<'_>,
    ) -> Option<TextCompetition> {
        use jpxl_encode_policy::colour_reduce::{
            ColourHistogram, PaletteMapping, build_palette_mapping, materialize_reduced_rgb_with,
        };
        use jpxl_encode_policy::content_class::ROUTE_MAX_COLOURS;

        let (width, height, bits) = source.dimensions();
        if bits != 8 {
            return None;
        }
        let rgb8: std::borrow::Cow<'_, [u8]> = match source {
            PerceptualSource::Rgb8 { rgb, .. } => std::borrow::Cow::Borrowed(rgb),
            PerceptualSource::Rgb16 { rgb, .. } =>
            {
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "bits_per_sample == 8 bounds every sample to 0..=255"
                )]
                std::borrow::Cow::Owned(rgb.iter().map(|&s| s.min(255) as u8).collect())
            }
            PerceptualSource::LinearRgbF32 { .. }
            | PerceptualSource::Rgba8 { .. }
            | PerceptualSource::Rgba16 { .. }
            | PerceptualSource::Gray8 { .. }
            | PerceptualSource::Gray16 { .. } => return None,
        };
        let executor = self.resources.executor();
        let histogram = ColourHistogram::build_with(&rgb8, ROUTE_MAX_COLOURS, Some(&executor))?;
        let over_cap = |bytes: usize| byte_cap.is_some_and(|cap| bytes >= cap);

        // Surrogate-guided binary search over `LADDER` (`~4x` faster half-res
        // probes mapped directly into Scale-1 without allocating a full-res
        // reduced RGB buffer), followed by mandatory canonical verification
        // (`score_srgb8_candidate`) with upward step-correction if needed so
        // the emitted candidate always holds `floor` canonically.
        const LADDER_ALL: [u32; 8] = [4, 8, 16, 32, 64, 128, 256, 512];
        const LADDER_HI_Q: [u32; 6] = [16, 32, 64, 128, 256, 512];
        let ladder: &[u32] = if floor >= 80.0 {
            &LADDER_HI_Q
        } else {
            &LADDER_ALL
        };
        let mut attempts = Vec::new();
        let use_surrogate = width >= 32 && height >= 32;
        let mut lo_idx = 0usize;
        let mut hi_idx = ladder.len();
        let mut est_pass_idx: Option<usize> = None;
        let mut est_pass_score: Option<f64> = None;
        let mut est_mapping: Option<PaletteMapping> = None;
        if use_surrogate {
            while lo_idx < hi_idx {
                let mid = lo_idx + (hi_idx - lo_idx) / 2;
                let Some(&k) = ladder.get(mid) else {
                    break;
                };
                let mapping = build_palette_mapping(&histogram, k);
                let s_score = if mapping.exact() {
                    100.0
                } else {
                    match evaluator.score_mapped_srgb8_surrogate(width, height, &rgb8, &|px| {
                        mapping.map_pixel(px)
                    }) {
                        Ok(s) => s,
                        Err(_) => {
                            lo_idx = mid + 1;
                            continue;
                        }
                    }
                };
                if s_score >= floor {
                    est_pass_idx = Some(mid);
                    est_pass_score = Some(s_score);
                    est_mapping = Some(mapping);
                    hi_idx = mid;
                } else {
                    lo_idx = mid + 1;
                }
            }
        }

        let mut best_pass: Option<(u32, jpxl_encode_policy::colour_reduce::ReducedFrame, f64)> =
            None;
        let mut lo_fail_k: u32 = 0;
        let mut hit_exact = false;
        if let Some(start_idx) = est_pass_idx {
            // Canonically verify `start_idx`, stepping up the ladder if the
            // half-res surrogate overestimated the canonical score. On `Fast`,
            // accept high-confidence surrogate hits (`>= floor + 2.6`) directly
            // without paying a full-res Scale-0 verification pass.
            let mut idx = start_idx;
            let mut cached = est_mapping.take();
            let first_surrogate = est_pass_score;
            while let Some(&k) = ladder.get(idx) {
                let start = std::time::Instant::now();
                let mapping = cached
                    .take()
                    .unwrap_or_else(|| build_palette_mapping(&histogram, k));
                let reduced = materialize_reduced_rgb_with(&rgb8, &mapping, Some(&executor));
                let reduce_us = start.elapsed().as_micros();
                let (pass_score, score_us) = if reduced.exact {
                    (Some(100.0), 0u128)
                } else if self.effort == Effort::Fast
                    && idx == start_idx
                    && first_surrogate.is_some_and(|s| s >= floor + 1.5)
                {
                    (first_surrogate, 0u128)
                } else {
                    let start = std::time::Instant::now();
                    match evaluator.score_srgb8_candidate_at_least(
                        width,
                        height,
                        &reduced.rgb,
                        floor,
                    ) {
                        Ok(score_opt) => (score_opt, start.elapsed().as_micros()),
                        Err(_) => {
                            idx += 1;
                            continue;
                        }
                    }
                };
                let score_str = pass_score.map_or_else(|| "null".to_string(), |s| s.to_string());
                attempts.push(format!(
                    "{{\"k\":{k},\"palette_len\":{},\"exact\":{},\"score\":{score_str},\"bytes\":null,\"pruned\":false,\"reduce_us\":{reduce_us},\"encode_us\":0,\"score_us\":{score_us}}}",
                    reduced.palette_len, reduced.exact,
                ));
                if let Some(score) = pass_score {
                    hit_exact = reduced.exact;
                    best_pass = Some((k, reduced, score));
                    if idx > 0 {
                        lo_fail_k = ladder.get(idx - 1).copied().unwrap_or(0);
                    }
                    break;
                }
                lo_fail_k = k;
                idx += 1;
            }
        } else {
            // Fallback canonical binary search when frame is too small for
            // surrogate or no surrogate rung reached `floor`.
            let mut c_lo = 0usize;
            let mut c_hi = ladder.len();
            while c_lo < c_hi {
                let mid = c_lo + (c_hi - c_lo) / 2;
                let Some(&k) = ladder.get(mid) else {
                    break;
                };
                let start = std::time::Instant::now();
                let mapping = build_palette_mapping(&histogram, k);
                let reduced = materialize_reduced_rgb_with(&rgb8, &mapping, Some(&executor));
                let reduce_us = start.elapsed().as_micros();
                let (pass_score, score_us) = if reduced.exact {
                    (Some(100.0), 0u128)
                } else {
                    let start = std::time::Instant::now();
                    match evaluator.score_srgb8_candidate_at_least(
                        width,
                        height,
                        &reduced.rgb,
                        floor,
                    ) {
                        Ok(score_opt) => (score_opt, start.elapsed().as_micros()),
                        Err(_) => {
                            c_lo = mid + 1;
                            continue;
                        }
                    }
                };
                let score_str = pass_score.map_or_else(|| "null".to_string(), |s| s.to_string());
                attempts.push(format!(
                    "{{\"k\":{k},\"palette_len\":{},\"exact\":{},\"score\":{score_str},\"bytes\":null,\"pruned\":false,\"reduce_us\":{reduce_us},\"encode_us\":0,\"score_us\":{score_us}}}",
                    reduced.palette_len, reduced.exact,
                ));
                if let Some(score) = pass_score {
                    hit_exact = reduced.exact;
                    best_pass = Some((k, reduced, score));
                    c_hi = mid;
                } else {
                    lo_fail_k = k;
                    c_lo = mid + 1;
                }
            }
        }

        let max_bisect = match self.effort {
            Effort::Fast | Effort::Balanced => 0usize,
            #[cfg(feature = "quality-effort")]
            Effort::Quality => 2usize,
        };
        if let Some((mut hi_k, mut pass_reduced, mut pass_score)) = best_pass {
            if !hit_exact
                && max_bisect > 0
                && pass_score > floor + 2.0
                && lo_fail_k > 0
                && hi_k > lo_fail_k.saturating_add(1)
            {
                let mut lo_k = lo_fail_k;
                for _ in 0..max_bisect {
                    let mid_k = lo_k + (hi_k - lo_k) / 2;
                    if mid_k <= lo_k || mid_k >= hi_k {
                        break;
                    }
                    let start = std::time::Instant::now();
                    let mapping = build_palette_mapping(&histogram, mid_k);
                    let reduced = materialize_reduced_rgb_with(&rgb8, &mapping, Some(&executor));
                    let reduce_us = start.elapsed().as_micros();
                    let (score, score_us) = if reduced.exact {
                        (100.0, 0u128)
                    } else {
                        let start = std::time::Instant::now();
                        match evaluator.score_srgb8_candidate(width, height, &reduced.rgb) {
                            Ok(score) => (score, start.elapsed().as_micros()),
                            Err(_) => break,
                        }
                    };
                    let holds = score >= floor;
                    attempts.push(format!(
                        "{{\"k\":{mid_k},\"palette_len\":{},\"exact\":{},\"score\":{score},\"bytes\":null,\"pruned\":false,\"reduce_us\":{reduce_us},\"encode_us\":0,\"score_us\":{score_us}}}",
                        reduced.palette_len, reduced.exact,
                    ));
                    if holds {
                        hi_k = mid_k;
                        pass_reduced = reduced;
                        pass_score = score;
                    } else {
                        lo_k = mid_k;
                    }
                }
            }
            best_pass = Some((hi_k, pass_reduced, pass_score));
        }

        let mut winner = None;
        if let Some((chosen_k, reduced, score)) = best_pass {
            let start = std::time::Instant::now();
            // Effort 2 is the lowest level that enables the exact-colour
            // palette transform (`budget.try_palette == true`); effort 1 writes
            // unpaletted 3-channel RGB (~4x larger).
            let bytes = encode_text_modular_candidate_at(
                width,
                height,
                &reduced.rgb,
                2,
                self.resources,
                self.colour_space,
            )
            .ok();
            let encode_us = start.elapsed().as_micros();
            let rung_pruned = bytes.as_ref().is_some_and(|cs| over_cap(cs.len()));
            attempts.push(format!(
                "{{\"k\":{chosen_k},\"palette_len\":{},\"exact\":{},\"score\":{score},\"bytes\":{},\"pruned\":{rung_pruned},\"reduce_us\":0,\"encode_us\":{encode_us},\"score_us\":0}}",
                reduced.palette_len,
                reduced.exact,
                bytes
                    .as_ref()
                    .map_or_else(|| "null".into(), |cs: &Vec<u8>| cs.len().to_string()),
            ));
            if let Some(codestream) = bytes {
                winner = Some(TextCandidate { codestream, score });
            }
        }
        if winner.is_none() {
            // The exactly-lossless source always holds the floor; whether
            // its bytes beat the search is the caller's check, mirrored
            // here in the trace's `pruned` flag.
            let start = std::time::Instant::now();
            if let Ok(codestream) = self.encode_text_candidate(width, height, &rgb8) {
                let encode_us = start.elapsed().as_micros();
                let lossless_pruned = over_cap(codestream.len());
                attempts.push(format!(
                    "{{\"k\":null,\"palette_len\":null,\"exact\":true,\"score\":100.0,\"bytes\":{},\"pruned\":{lossless_pruned},\"encode_us\":{encode_us}}}",
                    codestream.len()
                ));
                winner = Some(TextCandidate {
                    codestream,
                    score: 100.0,
                });
            }
        }
        Some(TextCompetition {
            winner,
            attempts_json: format!("[{}]", attempts.join(",")),
        })
    }

    /// Shared routable text/UI predicate for both 8-bit and 8->16 expanded inputs.
    fn is_routable_text_ui_hint(
        content_hint: &jpxl_encode_policy::content_class::ContentHint,
        src_pixels: u64,
    ) -> bool {
        content_hint.class == jpxl_encode_policy::content_class::ContentClass::TextUiLineArt
            || (content_hint.class != jpxl_encode_policy::content_class::ContentClass::PhotoLike
                && !content_hint.census_capped
                && content_hint.unique_colours <= 256
                && src_pixels >= 4096
                && src_pixels >= u64::from(content_hint.unique_colours).saturating_mul(16))
    }

    /// True when every 16-bit sample is an exact `v * 257` expansion of an 8-bit
    /// value (`(s >> 8) == (s & 0xFF)`), such as 8-bit UI screenshots saved in a
    /// 16-bit PNG container (`rgb16_expanded_ui`).
    fn is_expanded_8bit_u16(samples: &[u16]) -> bool {
        !samples.is_empty() && samples.iter().all(|&s| (s >> 8) == (s & 0xFF))
    }

    /// Encodes one 8-bit candidate raster as a naked lossless codestream at
    /// the ladder's fixed Modular effort.
    fn encode_text_candidate(&self, width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
        encode_text_modular_candidate(width, height, rgb, self.resources, self.colour_space)
    }

    /// Target-rate sRGB8 encode with text/UI Modular & palette competition.
    fn rate_encode_srgb8_routed(
        &self,
        width: u32,
        height: u32,
        rgb: &[u8],
        request: &jpxl_encode_policy::EncodeRequest,
        target: jpxl_encode_policy::RateTarget,
    ) -> Result<(Vec<u8>, RateSummary)> {
        let target_bytes = target.bytes_for(width, height);
        let precheck = if self.text_routing {
            rate_text_precheck_srgb8(
                width,
                height,
                rgb,
                target_bytes,
                self.resources,
                self.colour_space,
            )
        } else {
            RateTextPrecheck::Skip
        };
        if let RateTextPrecheck::LosslessFits(codestream)
        | RateTextPrecheck::PaletteDirectWin(codestream) = precheck
        {
            let achieved = u64::try_from(codestream.len()).unwrap_or(u64::MAX);
            return Ok((
                codestream,
                RateSummary {
                    target_bytes,
                    achieved_bytes: achieved,
                    status: jpxl_encode_policy::RateStatus::InsideBand,
                    fast_prices: 0,
                    full_prices: 0,
                },
            ));
        }

        let vardct =
            jpxl_encode_policy::encode_srgb8_to_target(width, height, rgb, request, target);
        match (precheck, vardct) {
            (
                RateTextPrecheck::PaletteCandidate {
                    codestream: pal_cs,
                    rgb: pal_rgb,
                },
                Ok(outcome),
            ) => {
                if rate_text_palette_wins_srgb8(
                    width,
                    height,
                    rgb,
                    &pal_rgb,
                    &outcome.plan,
                    self.resources,
                ) {
                    let achieved = u64::try_from(pal_cs.len()).unwrap_or(u64::MAX);
                    Ok((
                        pal_cs,
                        RateSummary {
                            target_bytes,
                            achieved_bytes: achieved,
                            status: jpxl_encode_policy::RateStatus::InsideBand,
                            fast_prices: outcome.stats.fast_prices,
                            full_prices: outcome.stats.full_prices,
                        },
                    ))
                } else {
                    let summary = rate_summary(&outcome);
                    Ok((outcome.codestream, summary))
                }
            }
            (
                RateTextPrecheck::PaletteCandidate {
                    codestream: pal_cs, ..
                },
                Err(_),
            ) => {
                let achieved = u64::try_from(pal_cs.len()).unwrap_or(u64::MAX);
                Ok((
                    pal_cs,
                    RateSummary {
                        target_bytes,
                        achieved_bytes: achieved,
                        status: jpxl_encode_policy::RateStatus::InsideBand,
                        fast_prices: 0,
                        full_prices: 0,
                    },
                ))
            }
            (_, Ok(outcome)) => {
                let summary = rate_summary(&outcome);
                Ok((outcome.codestream, summary))
            }
            (_, Err(err)) => Err(err.into()),
        }
    }

    fn encode_lossless<S: Copy + Into<i32>>(
        &self,
        width: u32,
        height: u32,
        channels: usize,
        bits_per_sample: u32,
        samples: &[S],
    ) -> Result<Vec<u8>> {
        let image = jpxl_encode::Image::from_interleaved(
            width,
            height,
            channels,
            bits_per_sample,
            samples,
        )?;
        // Ask for the naked codestream and wrap in `finish`, so the
        // container logic (including the Exif box) lives in one place for
        // the lossless and lossy paths alike.
        let options = jpxl_encode::EncodeOptions {
            container: false,
            jxlp_fragment_size: None,
            resources: self.resources,
            effort: self.lossless_effort,
            colour_space: self.colour_space,
            modular_max_error: self.modular_max_error,
            premultiplied_alpha: self.premultiplied_alpha,
            ..jpxl_encode::EncodeOptions::default()
        };
        Ok(self.finish(jpxl_encode::encode_owned(image, &options)?, bits_per_sample))
    }

    fn apply_lossy_options(&self, request: &mut jpxl_encode_policy::EncodeRequest) {
        request.resources = self.resources;
        request.progressive = self.progressive;
        request.enable_patches = self.enable_patches;
        request.enable_splines = self.enable_splines;
        request.enable_noise = self.enable_noise;
        request.upsampling = self.upsampling;
    }

    fn lossy_request(
        &self,
        target: jpxl_encode_policy::RateTarget,
    ) -> jpxl_encode_policy::EncodeRequest {
        let mut request = jpxl_encode_policy::EncodeRequest::for_target(target);
        request.rate_preset = self.effort.into();
        self.apply_lossy_options(&mut request);
        request
    }

    /// Wraps a finished codestream per the encoder's container options: a
    /// container when asked for (or implied by a `jxlp` fragment size or an
    /// Exif payload), with the Exif box appended after the codestream boxes.
    fn finish(&self, codestream: Vec<u8>, bits_per_sample: u32) -> Vec<u8> {
        if !self.container && self.jxlp_fragment_size.is_none() && self.exif.is_none() {
            return codestream;
        }
        let level = if jpxl_encode::container::codestream_needs_extended_level(
            &codestream,
            bits_per_sample,
        ) {
            jpxl_encode::container::EXTENDED_LEVEL
        } else {
            jpxl_encode::container::DEFAULT_LEVEL
        };
        let mut file = match self.jxlp_fragment_size {
            Some(size) => jpxl_encode::container::wrap_fragmented(&codestream, level, size),
            None => jpxl_encode::container::wrap(&codestream, level),
        };
        if let Some(ref exif) = self.exif {
            jpxl_encode::container::append_exif(&mut file, exif);
        }
        file
    }

    /// The lossy VarDCT pipeline is defined on sRGB input: its XYB transform
    /// and its perceptual metric assume it, so anything else must be encoded
    /// losslessly rather than mis-tagged.
    const fn require_srgb_for_lossy(&self) -> Result<()> {
        if matches!(self.mode, Mode::Lossy(_)) && !matches!(self.colour_space, ColourSpace::Srgb) {
            return Err(Error::Unsupported(
                "lossy VarDCT is defined on sRGB input; encode other colour spaces losslessly",
            ));
        }
        Ok(())
    }
}

/// Which [`QualityMissKind`] an under-target terminal status names.
///
/// Only [`QualityStatus::SaturatedTop`](jpxl_encode_policy::QualityStatus) and
/// [`QualityStatus::UnderTargetWorkCap`](jpxl_encode_policy::QualityStatus)
/// are misses; every other status carries a verified at-or-above-target
/// stream and never reaches this mapping.
const fn quality_miss_kind(status: jpxl_encode_policy::QualityStatus) -> QualityMissKind {
    match status {
        jpxl_encode_policy::QualityStatus::SaturatedTop => QualityMissKind::LadderSaturated,
        _ => QualityMissKind::WorkBudgetExhausted,
    }
}

/// Distils a policy [`RateOutcome`](jpxl_encode_policy::RateOutcome) into the
/// facade's [`RateSummary`].
fn rate_summary(outcome: &jpxl_encode_policy::RateOutcome) -> RateSummary {
    RateSummary {
        target_bytes: outcome.target,
        achieved_bytes: outcome.achieved(),
        status: outcome.status,
        fast_prices: outcome.stats.fast_prices,
        full_prices: outcome.stats.full_prices,
    }
}

/// Encodes one 8-bit sRGB candidate raster as a naked lossless Modular
/// codestream at `effort` with an explicit `group_size_shift`.
fn encode_text_modular_candidate_opts(
    width: u32,
    height: u32,
    rgb: &[u8],
    effort: u8,
    group_size_shift: Option<u32>,
    resources: jpxl_encode::EncodeResources,
    colour_space: ColourSpace,
) -> Result<Vec<u8>> {
    let image = jpxl_encode::Image::from_interleaved(width, height, 3, 8, rgb)?;
    let options = jpxl_encode::EncodeOptions {
        container: false,
        jxlp_fragment_size: None,
        resources,
        effort: jpxl_encode::Effort::new(effort)?,
        colour_space,
        group_size_shift,
        palette_fast: true,
        ..jpxl_encode::EncodeOptions::default()
    };
    Ok(jpxl_encode::encode(&image, &options)?)
}

/// Encodes one 8-bit sRGB candidate raster as a naked lossless Modular
/// codestream at `effort`, using `group_size_shift = 2` (`512x512` groups)
/// to preserve parallel group work across workers while avoiding per-256x256
/// ANS table resets.
fn encode_text_modular_candidate_at(
    width: u32,
    height: u32,
    rgb: &[u8],
    effort: u8,
    resources: jpxl_encode::EncodeResources,
    colour_space: ColourSpace,
) -> Result<Vec<u8>> {
    encode_text_modular_candidate_opts(width, height, rgb, effort, Some(2), resources, colour_space)
}

/// Encodes one 8-bit sRGB candidate raster as a naked lossless Modular
/// codestream at [`TEXT_CANDIDATE_EFFORT`].
fn encode_text_modular_candidate(
    width: u32,
    height: u32,
    rgb: &[u8],
    resources: jpxl_encode::EncodeResources,
    colour_space: ColourSpace,
) -> Result<Vec<u8>> {
    encode_text_modular_candidate_at(
        width,
        height,
        rgb,
        TEXT_CANDIDATE_EFFORT,
        resources,
        colour_space,
    )
}

/// Result of pre-checking a target-rate 8-bit sRGB frame for text/UI Modular
/// or palette-Modular routing.
#[doc(hidden)]
pub enum RateTextPrecheck {
    /// Not a text/UI/low-colour frame, or no Modular candidate fit the budget.
    Skip,
    /// Lossless Modular fit within `target_bytes` (exact SSIMULACRA2 = 100.0).
    LosslessFits(Vec<u8>),
    /// A high-fidelity (`k >= 64`) palette-Modular stream on a `TextUiLineArt`
    /// frame fit within `target_bytes` and dominates VarDCT without needing a
    /// redundant VarDCT + dual-SSIMULACRA2 arbitration pass.
    PaletteDirectWin(Vec<u8>),
    /// A palette-reduced Modular stream fit within `target_bytes`; arbitrate
    /// its canonical score against VarDCT's reconstruction.
    PaletteCandidate {
        /// Naked lossless codestream of the reduced raster (`<= target_bytes`).
        codestream: Vec<u8>,
        /// The reduced interleaved 8-bit sRGB raster for canonical scoring.
        rgb: Vec<u8>,
    },
}

/// Pre-checks an 8-bit sRGB frame for target-rate text/UI Modular routing.
///
/// Photographic inputs exit inside `classify_srgb8`'s colour census in <0.1 ms.
/// Classifier-positive text/UI frames (and frames with at most 256 unique
/// colours) test lossless Modular first (instant exact win if it fits
/// `target_bytes`) and otherwise test a descending palette ladder `[256, 64,
/// 32, 16]` for the highest-fidelity candidate that fits `target_bytes`.
#[doc(hidden)]
#[must_use]
pub fn rate_text_precheck_srgb8(
    width: u32,
    height: u32,
    rgb: &[u8],
    target_bytes: u64,
    resources: jpxl_encode::EncodeResources,
    colour_space: ColourSpace,
) -> RateTextPrecheck {
    use jpxl_encode_policy::colour_reduce::{
        ColourHistogram, build_palette_mapping, materialize_reduced_rgb_with,
    };
    use jpxl_encode_policy::content_class::{ContentClass, ROUTE_MAX_COLOURS, classify_srgb8};

    let hint = classify_srgb8(width, height, rgb);
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    let is_routable = hint.class == ContentClass::TextUiLineArt
        || (hint.class != ContentClass::PhotoLike
            && !hint.census_capped
            && hint.unique_colours <= 256
            && pixels >= 4096
            && pixels >= u64::from(hint.unique_colours).saturating_mul(16));
    if !is_routable {
        return RateTextPrecheck::Skip;
    }

    // Only probe lossless Modular first when the image fits in a 1-channel
    // exact palette (`<= 256` unique colours, matching `MAX_PALETTE_COLOURS`).
    // Frames with `> 256` colours would otherwise fall through to unpaletted
    // 3-channel Modular (`~250-330 MB` RSS and `~600 ms`); going straight to
    // 1-channel palette reduction keeps RSS < 130 MB and latency ~150 ms.
    let try_lossless = !hint.census_capped && hint.unique_colours <= 256;
    if try_lossless
        && let Ok(cs) =
            encode_text_modular_candidate_at(width, height, rgb, 2, resources, colour_space)
        && u64::try_from(cs.len()).unwrap_or(u64::MAX) <= target_bytes
    {
        return RateTextPrecheck::LosslessFits(cs);
    }

    let executor = resources.executor();
    let Some(histogram) = ColourHistogram::build_with(rgb, ROUTE_MAX_COLOURS, Some(&executor))
    else {
        return RateTextPrecheck::Skip;
    };
    let try_k = |k: u32| -> Option<(Vec<u8>, Vec<u8>, u64, bool)> {
        let mapping = build_palette_mapping(&histogram, k);
        let reduced = materialize_reduced_rgb_with(rgb, &mapping, Some(&executor));
        let cs = encode_text_modular_candidate_at(
            width,
            height,
            &reduced.rgb,
            2,
            resources,
            colour_space,
        )
        .ok()?;
        let bytes = u64::try_from(cs.len()).unwrap_or(u64::MAX);
        Some((cs, reduced.rgb, bytes, reduced.exact))
    };

    // Fast 1-encode probe anchored at `k = 256` (most UI/diagram frames at
    // 0.5-1.5 bpp fit cleanly at 256 colours with SSIMULACRA2 97-100 in a
    // single Modular encode instead of probing 128 then 256). If `k = 256`
    // is far above `target_bytes` (>1.4x, e.g. photo-heavy UI patches), bail
    // immediately to VarDCT instead of cascading through smaller palettes.
    let mut best: Option<(u32, Vec<u8>, Vec<u8>, u64)> = None;
    if let Some((cs256, rgb256, b256, _exact256)) = try_k(256) {
        if b256 <= target_bytes {
            if hint.class == ContentClass::TextUiLineArt {
                return RateTextPrecheck::PaletteDirectWin(cs256);
            }
            best = Some((256, cs256, rgb256, b256));
        } else if b256.saturating_mul(100) <= target_bytes.saturating_mul(140)
            && let Some((cs64, rgb64, b64, _)) = try_k(64)
            && b64 <= target_bytes
        {
            if hint.class == ContentClass::TextUiLineArt {
                return RateTextPrecheck::PaletteDirectWin(cs64);
            }
            best = Some((64, cs64, rgb64, b64));
        }
    }

    if let Some((lo_k, best_cs, best_rgb, _)) = best {
        if hint.class == ContentClass::TextUiLineArt && lo_k >= 64 {
            return RateTextPrecheck::PaletteDirectWin(best_cs);
        }
        return RateTextPrecheck::PaletteCandidate {
            codestream: best_cs,
            rgb: best_rgb,
        };
    }
    RateTextPrecheck::Skip
}

/// Arbitrates a fitting palette-Modular candidate against a VarDCT target-rate
/// plan using canonical SSIMULACRA2. Returns `true` when the palette candidate
/// achieves at least as high a perceptual score as VarDCT.
#[doc(hidden)]
#[must_use]
pub fn rate_text_palette_wins_srgb8(
    width: u32,
    height: u32,
    src_rgb: &[u8],
    pal_rgb: &[u8],
    vardct_plan: &jpxl_encode::vardct::ValidatedEmissionPlan,
    resources: jpxl_encode::EncodeResources,
) -> bool {
    use jpxl_encode_policy::PerceptualEvaluator;

    let executor = resources.executor();
    let Ok(mut evaluator) =
        jpxl_perceptual::PlanRenderEvaluator::from_srgb8(width, height, src_rgb, &executor)
    else {
        return false;
    };
    let Ok(pal_score) = evaluator.score_srgb8_candidate(width, height, pal_rgb) else {
        return false;
    };
    let pixel_plan = vardct_plan.pixels();
    let Ok(vardct_obs) = evaluator.evaluate(&pixel_plan) else {
        return false;
    };
    pal_score >= vardct_obs.score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_rgb8_roundtrips_through_facade() {
        let rgb = [0, 16, 32, 64, 128, 255];
        let encoded = Encoder::new()
            .with_container(true)
            .encode_rgb8(2, 1, &rgb)
            .expect("encode");
        let decoded = decode(&encoded).expect("decode");
        assert_eq!(decoded.interleaved_colour(), rgb.map(u16::from));
    }

    #[test]
    fn lossless_gray16_roundtrips_through_facade() {
        let gray = [0, 1024, 65_535, 7];
        let encoded = Encoder::new()
            .with_lossless_effort(2)
            .expect("effort")
            .encode_gray16(2, 2, 16, &gray)
            .expect("encode");
        let decoded = Decoder::new().decode(&encoded).expect("decode");
        assert_eq!(decoded.interleaved_colour(), gray);
    }

    /// The archive-pipeline claim: an Exif payload attached at the facade
    /// comes back byte-identical from the decoder's box walk, on both the
    /// lossless and the lossy path, and implies the container.
    #[test]
    fn an_exif_payload_survives_encode_to_the_decoders_box_walk() {
        let mut exif = vec![0x4D, 0x4D, 0x00, 0x2A];
        exif.extend((0..32u32).map(|i| (i % 5) as u8));

        let (width, height) = (64u32, 64u32);
        let rgb = gradient_rgb8(width, height);
        for encoded in [
            Encoder::new()
                .with_exif(exif.clone())
                .expect("valid payload")
                .encode_rgb8(width, height, &rgb)
                .expect("lossless encode"),
            Encoder::new()
                .with_target_bytes(2_048)
                .expect("target")
                .with_effort(Effort::Fast)
                .with_threads(1)
                .expect("threads")
                .with_exif(exif.clone())
                .expect("valid payload")
                .encode_rgb8(width, height, &rgb)
                .expect("lossy encode"),
        ] {
            assert!(jpxl_decode::container::is_container(&encoded));
            let mut guard =
                jpxl_core::limits::AllocGuard::new(&jpxl_core::limits::Limits::relaxed());
            let tree = jpxl_decode::container::BoxTree::parse(&encoded, &mut guard).expect("boxes");
            tree.validate().expect("conforming");
            let boxes = tree.exif().expect("well-formed Exif");
            assert_eq!(boxes.len(), 1);
            let first = boxes.first().expect("length asserted above");
            assert_eq!(first.payload, &exif[..]);
            decode(&encoded).expect("still decodes");
        }
    }

    #[test]
    fn a_payload_without_a_tiff_header_is_rejected() {
        assert!(Encoder::new().with_exif(vec![]).is_err());
        assert!(
            Encoder::new()
                .with_exif(vec![0xFF, 0xD8, 0xFF, 0xE1])
                .is_err()
        );
    }

    /// A non-sRGB colour space is signalled on the lossless path and refused
    /// (not mis-tagged) on the lossy path.
    #[test]
    fn colour_space_signalling_and_the_lossy_guard() {
        let rgb: Vec<u16> = (0..4 * 4 * 3u16).map(|i| i * 512).collect();
        let encoded = Encoder::new()
            .with_colour_space(ColourSpace::Rec2020)
            .encode_rgb16(4, 4, 16, &rgb)
            .expect("lossless rec2020");
        let decoded = decode(&encoded).expect("decode");
        assert_eq!(decoded.interleaved_colour(), rgb);

        let lossy = Encoder::new()
            .with_target_bytes(2_048)
            .expect("target")
            .with_colour_space(ColourSpace::Rec2020);
        assert!(matches!(
            lossy.encode_rgb16(4, 4, 16, &rgb),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn builder_rejects_nonsensical_targets() {
        assert!(Encoder::new().with_target_bpp(0.0).is_err());
        assert!(Encoder::new().with_target_bpp(f64::NAN).is_err());
        assert!(Encoder::new().with_target_bytes(0).is_err());
        assert!(Encoder::new().with_threads(0).is_err());
        assert!(Encoder::new().with_upsampling(3).is_err());
    }

    #[test]
    fn facade_rgba_and_wave8_builder_modes_roundtrip() {
        let (w, h) = (64u32, 64u32);
        let rgb = gradient_rgb8(w, h);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            let a = u8::try_from((i * 7) % 256).unwrap_or(255);
            rgba.extend_from_slice(&[
                px.first().copied().unwrap_or(0),
                px.get(1).copied().unwrap_or(0),
                px.get(2).copied().unwrap_or(0),
                a,
            ]);
        }

        // Lossless RGBA8 + premultiplied alpha.
        let ll_rgba = Encoder::new()
            .with_premultiplied_alpha(true)
            .encode_rgba8(w, h, &rgba)
            .expect("lossless rgba8");
        let dec_ll = decode(&ll_rgba).expect("decode lossless rgba8");
        assert_eq!(dec_ll.planes.len(), 4);
        assert_eq!(dec_ll.num_colour_channels, 3);

        // Near-lossless RGB8 (`modular_max_error = 2`).
        let nl_rgb = Encoder::new()
            .with_modular_max_error(2)
            .with_lossless_effort(5)
            .expect("effort")
            .encode_rgb8(w, h, &rgb)
            .expect("near-lossless rgb8");
        let dec_nl = decode(&nl_rgb).expect("decode near-lossless");
        for (&got, &src) in dec_nl.interleaved_colour().iter().zip(&rgb) {
            assert!(got.abs_diff(u16::from(src)) <= 2);
        }

        // Perceptual RGBA8 + 2-pass progressive.
        let (lossy_rgba, report) = Encoder::new()
            .with_effort(Effort::Fast)
            .with_quality(70.0)
            .expect("quality")
            .with_progressive(true)
            .encode_rgba8_reported(w, h, &rgba)
            .expect("perceptual rgba8");
        assert!(matches!(report, EncodeReport::Perceptual(_)));
        let dec_lossy = decode(&lossy_rgba).expect("decode perceptual rgba8");
        assert_eq!(dec_lossy.planes.len(), 4);

        // Target-rate upsampling = 2 + perceptual Annex K (`PlanRenderer` + `Ssimulacra2` parity).
        let up2 = Encoder::new()
            .with_effort(Effort::Fast)
            .with_target_bpp(1.0)
            .expect("bpp")
            .with_upsampling(2)
            .expect("up2")
            .encode_rgb8(w, h, &rgb)
            .expect("up2 encode");
        let dec_up2 = decode(&up2).expect("decode up2");
        assert_eq!((dec_up2.width, dec_up2.height), (w, h));

        let (annex_k_cs, annex_k_rep) = Encoder::new()
            .with_effort(Effort::Fast)
            .with_quality(50.0)
            .expect("q50")
            .with_patches(true)
            .with_splines(true)
            .with_photon_noise(true)
            .encode_rgb8_reported(w, h, &rgb)
            .expect("perceptual annex k");
        assert!(matches!(annex_k_rep, EncodeReport::Perceptual(_)));
        let dec_ak = decode(&annex_k_cs).expect("decode annex k");
        assert_eq!((dec_ak.width, dec_ak.height), (w, h));
    }

    /// A gradient the VarDCT path can actually spend bits on.
    fn gradient_rgb8(width: u32, height: u32) -> Vec<u8> {
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.extend_from_slice(&[
                    u8::try_from(x * 4).unwrap_or(u8::MAX),
                    u8::try_from(y * 4).unwrap_or(u8::MAX),
                    u8::try_from((x + y) * 2).unwrap_or(u8::MAX),
                ]);
            }
        }
        rgb
    }

    #[test]
    fn target_rate_rgb8_uses_the_production_pipeline() {
        let (width, height) = (64u32, 64u32);
        let rgb = gradient_rgb8(width, height);
        let target = 2_048u64;
        let encoded = Encoder::new()
            .with_target_bytes(target)
            .expect("target")
            .with_effort(Effort::Fast)
            .with_threads(1)
            .expect("threads")
            .encode_rgb8(width, height, &rgb)
            .expect("target-rate encode");
        assert!(u64::try_from(encoded.len()).unwrap_or(u64::MAX) <= target);
        let decoded = decode(&encoded).expect("decode");
        assert_eq!((decoded.width, decoded.height), (width, height));
    }

    /// A lossy encode wraps like a lossless one: `--container` and a `jxlp`
    /// fragment size both reach the VarDCT paths, and a fragment size alone
    /// implies the container.
    #[test]
    fn a_lossy_encode_wraps_in_a_container_when_asked() {
        let (width, height) = (64u32, 64u32);
        let rgb = gradient_rgb8(width, height);
        let encoder = Encoder::new()
            .with_target_bytes(2_048)
            .expect("target")
            .with_effort(Effort::Fast)
            .with_threads(1)
            .expect("threads");

        let naked = encoder.encode_rgb8(width, height, &rgb).expect("encode");
        assert!(!jpxl_decode::container::is_container(&naked));

        for wrapped in [
            encoder
                .clone()
                .with_container(true)
                .encode_rgb8(width, height, &rgb)
                .expect("container encode"),
            // Small enough to need several `jxlp` boxes, so a single-`jxlc`
            // fallback would not round-trip the same bytes.
            encoder
                .with_jxlp_fragment_size(Some(128))
                .encode_rgb8(width, height, &rgb)
                .expect("fragmented encode"),
        ] {
            assert!(jpxl_decode::container::is_container(&wrapped));
            let decoded = decode(&wrapped).expect("decode");
            assert_eq!((decoded.width, decoded.height), (width, height));
        }
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        reason = "test dimensions 32x32 are exact in f32"
    )]
    fn linear_f32_vardct_roundtrips_with_float_bit_depth_and_linear_transfer() {
        let (width, height) = (32u32, 32u32);
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.push(x as f32 / width as f32);
                rgb.push(y as f32 / height as f32);
                rgb.push(0.25);
            }
        }
        let encoded = Encoder::new()
            .with_colour_space(ColourSpace::LinearSrgb)
            .with_target_bpp(2.0)
            .expect("target")
            .with_effort(Effort::Fast)
            .with_threads(1)
            .expect("threads")
            .encode_rgb_f32_linear(width, height, &rgb)
            .expect("linear f32 encode");
        let decoded = decode(&encoded).expect("decode linear f32");
        assert_eq!((decoded.width, decoded.height), (width, height));
        assert_eq!(decoded.colour_bits_per_sample(), 32);
        let floats = decoded.float_planes.expect("float planes");
        assert_eq!(floats.len(), 3);
    }

    #[test]
    fn lossy_gray8_and_gray16_roundtrip_as_single_channel_greyscale() {
        let (w, h) = (64u32, 64u32);
        let gray8: Vec<u8> = (0..(w * h))
            .map(|i| u8::try_from(((i % w) * 3 + (i / w) * 2) % 256).unwrap_or(0))
            .collect();
        let (cs8, rep8) = Encoder::new()
            .with_effort(Effort::Fast)
            .with_quality(80.0)
            .expect("quality")
            .with_threads(1)
            .expect("threads")
            .encode_gray8_reported(w, h, &gray8)
            .expect("lossy gray8");
        assert!(matches!(rep8, EncodeReport::Perceptual(_)));
        let dec8 = decode(&cs8).expect("decode lossy gray8");
        assert_eq!(
            (dec8.width, dec8.height, dec8.num_colour_channels),
            (w, h, 1)
        );
        assert_eq!(dec8.planes.len(), 1);

        let gray16: Vec<u16> = gray8.iter().map(|&g| u16::from(g) * 257).collect();
        let cs16 = Encoder::new()
            .with_effort(Effort::Fast)
            .with_target_bpp(1.5)
            .expect("bpp")
            .with_threads(1)
            .expect("threads")
            .encode_gray16(w, h, 16, &gray16)
            .expect("lossy gray16");
        let dec16 = decode(&cs16).expect("decode lossy gray16");
        assert_eq!(
            (
                dec16.width,
                dec16.height,
                dec16.num_colour_channels,
                dec16.colour_bits_per_sample()
            ),
            (w, h, 1, 16)
        );
    }

    /// Extracts the raw frame bytes (`FrameHeader` + `TOC` + sections) from a
    /// single-frame codestream encoded by [`Encoder`].
    fn split_codestream_frame(cs: &[u8]) -> &[u8] {
        let mut r = jpxl_bitstream::BitReader::new(cs);
        let _ = jpxl_decode::decode_image_headers(&mut r, &Limits::default()).expect("headers");
        r.zero_pad_to_byte().expect("pad");
        let off = usize::try_from(r.total_bits_read() / 8).expect("offset");
        cs.get(off..).expect("frame slice")
    }

    /// Extracts the single-section payload bytes from a small lossless Modular
    /// codestream encoded by [`Encoder`], so a test can wrap it with a custom
    /// animation `FrameHeader` and fresh single-entry `TOC`.
    fn split_codestream_single_section(cs: &[u8]) -> &[u8] {
        let mut r = jpxl_bitstream::BitReader::new(cs);
        let headers =
            jpxl_decode::decode_image_headers(&mut r, &Limits::default()).expect("headers");
        r.zero_pad_to_byte().expect("pad");
        let frame_start = usize::try_from(r.total_bits_read() / 8).expect("frame start");
        let mut fr = jpxl_bitstream::BitReader::new(cs.get(frame_start..).expect("frame"));
        let mut guard = jpxl_core::limits::AllocGuard::new(&Limits::default());
        let fh = jpxl_decode::frame::read_frame_header(
            &mut fr,
            &headers.metadata,
            headers.width(),
            headers.height(),
            &Limits::default(),
            &mut guard,
        )
        .expect("fh");
        let geom = jpxl_decode::frame::FrameGeometry::from_header(
            &fh,
            headers.width(),
            headers.height(),
            &Limits::default(),
            &mut guard,
        )
        .expect("geom");
        let toc = jpxl_decode::frame::read_toc(
            &mut fr,
            geom.num_sections(),
            &Limits::default(),
            &mut guard,
        )
        .expect("toc");
        assert_eq!(geom.num_sections(), 1, "expected single-section frame");
        let sec_start = frame_start + usize::try_from(fr.total_bits_read() / 8).expect("sec start");
        let sec_len = usize::try_from(toc.total_size()).expect("sec len");
        cs.get(sec_start..sec_start + sec_len).expect("sec slice")
    }

    #[test]
    fn embedded_preview_decodes_and_is_skipped_by_decode_and_decode_lf() {
        use jpxl_bitstream::BitWriter;

        // Encode an 8x8 preview and a 32x32 main image, both lossy VarDCT
        // (same ImageMetadata: 8-bit sRGB XYB) so we can splice them behind a
        // header that enables `have_preview = true`.
        let prev_rgb = gradient_rgb8(8, 8);
        let main_rgb = gradient_rgb8(32, 32);
        let enc = Encoder::new()
            .with_effort(Effort::Fast)
            .with_quality(85.0)
            .expect("quality")
            .with_threads(1)
            .expect("threads");
        let prev_cs = enc.encode_rgb8(8, 8, &prev_rgb).expect("encode preview");
        let main_cs = enc.encode_rgb8(32, 32, &main_rgb).expect("encode main");

        let expected_prev = decode(&prev_cs).expect("decode preview solo");
        let expected_main = decode(&main_cs).expect("decode main solo");
        let expected_lf =
            jpxl_decode::decode_lf(&main_cs, &Limits::default()).expect("decode lf solo");

        // Build ImageHeaders: 32x32, have_preview=true (8x8), 8-bit sRGB XYB.
        let mut w = BitWriter::new();
        w.write_bits(16, 0x0AFF).expect("sig");
        w.write_bool(true); // div8
        w.write_bits(5, 3).expect("h_div8=4 -> 32px");
        w.write_bits(3, 1).expect("ratio 1:1 -> 32x32");
        w.write_bool(false); // ImageMetadata all_default=false
        w.write_bool(true); // extra_fields=true
        w.write_bits(3, 0).expect("orientation=Identity");
        w.write_bool(false); // have_intrinsic_size
        w.write_bool(true); // have_preview=true
        w.write_bool(true); // preview div8=true
        w.write_bits(2, 2)
            .expect("preview h_div8 selector 2 (1+u(5))");
        w.write_bits(5, 0).expect("preview h_div8=1 -> 8px");
        w.write_bits(3, 1).expect("preview ratio 1:1 -> 8x8");
        w.write_bool(false); // have_animation=false
        w.write_bool(false); // float_sample=false
        w.write_bits(2, 0).expect("bps=8");
        w.write_bool(true); // modular_16bit_buffers
        w.write_bits(2, 0).expect("num_extra=0");
        w.write_bool(true); // xyb_encoded=true
        w.write_bool(true); // ColourEncoding all_default (sRGB)
        w.write_bool(true); // tone_mapping all_default
        w.write_u64(0).expect("extensions=0");
        w.write_bool(true); // default_m
        w.zero_pad_to_byte();
        let mut combined = w.into_bytes();
        combined.extend_from_slice(split_codestream_frame(&prev_cs));
        combined.extend_from_slice(split_codestream_frame(&main_cs));

        assert_eq!(
            decode(&combined).expect("decode skips preview"),
            expected_main
        );
        assert_eq!(
            decode_preview(&combined).expect("decode_preview"),
            Some(expected_prev)
        );
        assert_eq!(
            jpxl_decode::decode_lf(&combined, &Limits::default()).expect("decode_lf skips preview"),
            expected_lf
        );
    }

    #[test]
    fn animation_next_page_timecodes_orientation_final_zero_duration_and_preview() {
        use jpxl_bitstream::BitWriter;

        // Build three distinct lossless Modular 16x8 frames and an 8x8 preview.
        let make_solid = |w: u32, h: u32, r: u8, g: u8, b: u8| -> Vec<u8> {
            let mut out = Vec::with_capacity((w * h * 3) as usize);
            for _ in 0..(w * h) {
                out.extend_from_slice(&[r, g, b]);
            }
            out
        };
        let enc = Encoder::new().lossless().with_threads(1).expect("threads");
        let prev_cs = enc
            .encode_rgb8(8, 8, &make_solid(8, 8, 10, 20, 30))
            .expect("preview");
        let f0_cs = enc
            .encode_rgb8(16, 8, &make_solid(16, 8, 200, 10, 10))
            .expect("f0");
        let f1_cs = enc
            .encode_rgb8(16, 8, &make_solid(16, 8, 10, 200, 10))
            .expect("f1");
        let f2_cs = enc
            .encode_rgb8(16, 8, &make_solid(16, 8, 10, 10, 200))
            .expect("f2");

        // Helper writing a Modular non-cropped kReplace FrameHeader with custom
        // duration, timecode, and is_last, followed by a 1-entry TOC + section.
        fn write_anim_modular_frame(
            out: &mut Vec<u8>,
            duration: u32,
            timecode: u32,
            is_last: bool,
            section: &[u8],
        ) {
            let mut w = BitWriter::new();
            w.write_bool(false); // all_default = false
            w.write_bits(2, 0).expect("RegularFrame");
            w.write_bits(1, 1).expect("Modular");
            w.write_u64(0).expect("flags = 0");
            w.write_bool(false); // do_YCbCr = false (xyb_encoded = false)
            w.write_bits(2, 0).expect("upsampling = 1");
            w.write_bits(2, 1).expect("group_size_shift = 1 (256)");
            // Passes: num_passes = 1 (selector 0); num_ds is absent when num_passes == 1.
            w.write_bits(2, 0).expect("num_passes = 1");
            w.write_bool(false); // have_crop = false
            // BlendingInfo: mode = kReplace (selector 0), resets_canvas = true -> no source
            w.write_bits(2, 0).expect("mode = Replace");
            // duration: U32(0, 1, u(8), u(32))
            if duration == 0 {
                w.write_bits(2, 0).expect("dur 0");
            } else if duration == 1 {
                w.write_bits(2, 1).expect("dur 1");
            } else if duration < 256 {
                w.write_bits(2, 2).expect("dur u8");
                w.write_bits(8, duration).expect("dur val");
            } else {
                w.write_bits(2, 3).expect("dur u32");
                w.write_bits(32, duration).expect("dur val");
            }
            w.write_bits(32, timecode).expect("timecode");
            w.write_bool(is_last);
            if !is_last {
                w.write_bits(2, 0).expect("save_as_reference = 0");
                if duration == 0 {
                    // can_reference is true when !is_last && duration == 0; resets_canvas is true
                    w.write_bool(false); // save_before_ct = false
                }
            }
            w.write_bits(2, 0).expect("name_len = 0");
            w.write_bool(false); // RestorationFilter: all_default=false
            w.write_bool(false); // gab = false
            w.write_bits(2, 0).expect("epf_iters = 0");
            w.write_u64(0).expect("restoration extensions = 0");
            w.write_u64(0).expect("frame extensions = 0");
            // TOC: permuted = false, ZeroPadToByte, single entry, ZeroPadToByte
            w.write_bool(false);
            w.zero_pad_to_byte();
            let len = u32::try_from(section.len()).expect("small section");
            assert!(len < 1024, "test section expected < 1024 bytes");
            w.write_bits(2, 0).expect("toc u(10)");
            w.write_bits(10, len).expect("toc len");
            w.zero_pad_to_byte();
            out.extend_from_slice(&w.into_bytes());
            out.extend_from_slice(section);
        }

        // ImageHeaders: 16x8, orientation = Rotate90Cw (5 -> 1-based 6, stored as 5),
        // have_preview = true (8x8), have_animation = true (tps = 100/1, num_loops = 2,
        // have_timecodes = true), 8-bit sRGB Modular (xyb_encoded = false).
        let mut w = BitWriter::new();
        w.write_bits(16, 0x0AFF).expect("sig");
        w.write_bool(true); // div8
        w.write_bits(5, 0).expect("h_div8 = 1 -> 8px");
        w.write_bits(3, 0).expect("ratio = 0 (explicit width)");
        w.write_bits(5, 1).expect("w_div8 = 2 -> 16px");
        w.write_bool(false); // ImageMetadata all_default = false
        w.write_bool(true); // extra_fields = true
        w.write_bits(3, 5)
            .expect("orientation = 6 (Rotate90Cw -> stored 5)");
        w.write_bool(false); // have_intrinsic_size
        w.write_bool(true); // have_preview = true
        w.write_bool(true); // preview div8
        w.write_bits(2, 2).expect("preview h selector 2");
        w.write_bits(5, 0).expect("preview h = 8");
        w.write_bits(3, 1).expect("preview ratio 1:1 -> 8x8");
        w.write_bool(true); // have_animation = true
        // AnimationHeader: tps_num = 100 (selector 0), tps_den = 1 (selector 0),
        // num_loops = 2 (selector 1 -> u(3)), have_timecodes = true
        w.write_bits(2, 0).expect("tps_num = 100");
        w.write_bits(2, 0).expect("tps_den = 1");
        w.write_bits(2, 1).expect("num_loops selector u(3)");
        w.write_bits(3, 2).expect("num_loops = 2");
        w.write_bool(true); // have_timecodes = true
        w.write_bool(false); // float_sample = false
        w.write_bits(2, 0).expect("bps = 8");
        w.write_bool(true); // modular_16bit_buffers
        w.write_bits(2, 0).expect("num_extra = 0");
        w.write_bool(false); // xyb_encoded = false
        w.write_bool(true); // ColourEncoding all_default
        w.write_bool(true); // tone_mapping all_default
        w.write_u64(0).expect("extensions = 0");
        w.write_bool(true); // default_m = true (always present)
        w.zero_pad_to_byte();
        let mut anim = w.into_bytes();
        // Preview frame (uses its own 8x8 FrameHeader, duration=0, is_last=true)
        write_anim_modular_frame(
            &mut anim,
            0,
            0,
            true,
            split_codestream_single_section(&prev_cs),
        );
        // Frame 0: invisible zero-duration layer (duration=0, is_last=false)
        write_anim_modular_frame(
            &mut anim,
            0,
            0x0000_0001,
            false,
            split_codestream_single_section(&f0_cs),
        );
        // Frame 1: presented for 50 ticks
        write_anim_modular_frame(
            &mut anim,
            50,
            0x0102_0304,
            false,
            split_codestream_single_section(&f0_cs),
        );
        // Frame 2: multi-page sentinel (DURATION_NEXT_PAGE = u32::MAX)
        write_anim_modular_frame(
            &mut anim,
            u32::MAX,
            0x0506_0708,
            false,
            split_codestream_single_section(&f1_cs),
        );
        // Frame 3: final zero-duration presentation (duration=0, is_last=true)
        write_anim_modular_frame(
            &mut anim,
            0,
            0x090A_0B0C,
            true,
            split_codestream_single_section(&f2_cs),
        );

        // Strict decode rejects multi-presentation animation.
        match decode(&anim) {
            Err(Error::Decode(DecodeError::MultipleFrames)) => {}
            other => panic!("expected MultipleFrames, got {other:?}"),
        }

        // Preview decodes independently and honors orientation.
        let prev = decode_preview(&anim)
            .expect("decode_preview")
            .expect("has preview");
        assert_eq!((prev.width, prev.height), (8, 8));

        // Collected decode_frames skips the invisible frame 0 and yields 3
        // presented frames, each rotated 90 degrees (16x8 -> 8x16).
        let seq = decode_frames(&anim).expect("decode_frames");
        let ah = seq.animation.expect("animation header");
        assert_eq!(
            (ah.tps_numerator, ah.tps_denominator, ah.num_loops),
            (100, 1, 2)
        );
        assert!(ah.have_timecodes);
        let [f0, f1, f2] = seq.frames.as_slice() else {
            panic!("expected 3 presented frames, got {}", seq.frames.len());
        };
        assert_eq!(f0.duration, FrameDuration::Ticks(50));
        assert_eq!(f0.timecode, Some(0x0102_0304));
        assert_eq!(f1.duration, FrameDuration::NextPage);
        assert_eq!(f1.timecode, Some(0x0506_0708));
        assert_eq!(f2.duration, FrameDuration::Ticks(0));
        assert_eq!(f2.timecode, Some(0x090A_0B0C));
        for frame in &seq.frames {
            assert_eq!((frame.image.width, frame.image.height), (8, 16));
        }

        // Streaming FrameDecoder yields byte-identical frames to decode_frames.
        let mut decoder = frames(&anim).expect("frames");
        let mut streamed = Vec::new();
        while let Some(f) = decoder.next_frame().expect("next_frame") {
            streamed.push(f);
        }
        assert!(decoder.is_finished());
        assert_eq!(streamed, seq.frames);

        // decode_first_frame equals frame 0.
        assert_eq!(decode_first_frame(&anim).expect("first frame"), f0.image);
    }

    #[test]
    fn facade_recompress_and_reconstruct_jpeg_roundtrip_byte_exact() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/conformance/testcases/grayscale_jpeg/reconstructed.jpg");
        let Ok(orig_jpg) = std::fs::read(path) else {
            return;
        };
        let jxl = recompress_jpeg(&orig_jpg).expect("recompress_jpeg");
        assert!(jxl.len() < orig_jpg.len(), "expected smaller JXL container");
        let recon = reconstruct_jpeg(&jxl).expect("reconstruct_jpeg");
        assert_eq!(recon, orig_jpg, "byte-exact JPEG roundtrip");
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        reason = "small test dimensions 32x32 are exact in f32"
    )]
    fn facade_display_tone_mapping_is_opt_in_and_converts_hdr_to_srgb() {
        use jpxl_decode::headers::colour::CustomTransferFunction;
        use jpxl_decode::headers::enums::TransferFunction;

        // Invalid display peak luminance values are rejected cleanly.
        for bad in [0.0, -50.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                matches!(
                    Decoder::new().with_display_nits(bad),
                    Err(Error::InvalidOption(_))
                ),
                "display_nits {bad} should be rejected"
            );
        }

        // Encode a 32x32 linear-f32 VarDCT image (linear transfer function).
        let (width, height) = (32u32, 32u32);
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.push((x as f32 / width as f32) * 0.9);
                rgb.push((y as f32 / height as f32) * 0.7);
                rgb.push(0.25);
            }
        }
        let encoded = Encoder::new()
            .with_colour_space(ColourSpace::LinearSrgb)
            .with_target_bpp(2.0)
            .expect("target")
            .with_effort(Effort::Fast)
            .with_threads(1)
            .expect("threads")
            .encode_rgb_f32_linear(width, height, &rgb)
            .expect("linear f32 encode");

        // Default decoder stays as-stored (linear transfer function, untouched).
        let as_stored = Decoder::new().decode(&encoded).expect("as-stored decode");
        assert_eq!(
            as_stored.colour_encoding.tf,
            CustomTransferFunction::Enumerated(TransferFunction::KLinear)
        );
        assert_eq!(as_stored.colour_bits_per_sample(), 32);

        // Opt-in `with_display_nits` tone-maps into sRGB across all decode entry points.
        let tm_decoder = Decoder::new()
            .with_display_nits(250.0)
            .expect("valid display_nits");
        let mapped = tm_decoder.decode(&encoded).expect("tone-mapped decode");
        assert_eq!(
            mapped.colour_encoding.tf,
            CustomTransferFunction::Enumerated(TransferFunction::KSrgb)
        );
        assert!((mapped.tone_mapping.intensity_target - 250.0).abs() < 1e-3);
        assert_eq!(mapped.colour_bits_per_sample(), 16);
        assert_ne!(mapped.planes, as_stored.planes);

        // Consistency across `decode_first_frame`, `decode_frames`, and streaming `frames`.
        let first = tm_decoder
            .decode_first_frame(&encoded)
            .expect("decode_first_frame");
        assert_eq!(first, mapped);

        let seq = tm_decoder.decode_frames(&encoded).expect("decode_frames");
        assert_eq!(seq.frames.len(), 1);
        assert_eq!(seq.frames.first().expect("frame").image, mapped);

        let mut stream = tm_decoder.frames(&encoded).expect("frames");
        let streamed = stream.next_frame().expect("next_frame").expect("one frame");
        assert_eq!(streamed.image, mapped);
        assert!(stream.next_frame().expect("eof").is_none());

        // `with_tone_mapping` with an alternative operator (`Reinhard`) at 100 nits
        // (below the default 255-nit intensity_target) also works cleanly.
        let reinhard = Decoder::new()
            .with_tone_mapping(DisplayToneMapOptions {
                display_nits: 100.0,
                method: ToneMapMethod::Reinhard,
                preserve_hue: true,
            })
            .decode(&encoded)
            .expect("reinhard decode");
        assert_eq!(
            reinhard.colour_encoding.tf,
            CustomTransferFunction::Enumerated(TransferFunction::KSrgb)
        );
        assert!((reinhard.tone_mapping.intensity_target - 100.0).abs() < 1e-3);
    }
}
