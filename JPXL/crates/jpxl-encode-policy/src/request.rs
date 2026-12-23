//! What the caller asks for, and how hard the encoder is allowed to work.
//!
//! `Encoder-plan1.md` §12: a quality target and an effort target are different
//! things, and effort is a *budget* rather than an integer examined all over
//! the encoder. Both are declared here at the stage boundary; no field of
//! [`SearchBudget`] is ever read inside a kernel.

use core::fmt;

use jpxl_encode::vardct::ids::{GlobalScale, HfMul, QmScale, QuantLf};
use jpxl_encode::vardct::plan::RestorationDecision;

/// How the cover search explores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoverMode {
    /// One DCT8x8 per atom; no search at all (milestone 1 and 2).
    FixedDct8x8,
    /// The quadtree solver over the square transforms (milestone 6): each
    /// aligned 32x32 region chooses between one transform and four
    /// sub-quadrants by §4.3's rate-distortion objective within the
    /// hierarchy.
    ///
    /// The default since slice 18b: on smooth content it strictly dominates
    /// the fixed cover at matched quality (the slice-16 exit evidence), on
    /// busy content it declines to merge and ties it, and every stream shape
    /// it emits has external-decoder parity evidence.
    #[default]
    Hierarchical,
}

/// How much of the file the caller is willing to spend.
///
/// Two spellings of one thing: [`RateTarget::bytes_for`] turns either into the
/// byte budget the rate loop actually searches against, because the loop's
/// exact prices are byte counts and converting once at the edge is what keeps
/// a rounding rule from appearing in the middle of a search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateTarget {
    /// An exact byte budget for the whole codestream, headers and TOC
    /// included.
    Bytes(u64),
    /// Bits per pixel of the frame's own `width * height`.
    BitsPerPixel(f64),
}

impl RateTarget {
    /// The byte budget for a `width x height` frame.
    ///
    /// Bits per pixel rounds **down**: the target is a ceiling the loop must
    /// not cross, so a fractional byte is not available to spend.
    #[must_use]
    pub fn bytes_for(self, width: u32, height: u32) -> u64 {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::BitsPerPixel(bpp) => {
                let pixels = u64::from(width) * u64::from(height);
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "pixel counts stay far inside f64's exact integer range"
                )]
                let bits = bpp.max(0.0) * pixels as f64;
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "non-negative and floored immediately below; \
                              non-finite is mapped to zero first"
                )]
                let bytes = if bits.is_finite() {
                    (bits / 8.0).floor()
                } else {
                    0.0
                } as u64;
                bytes
            }
        }
    }
}

/// A perceptual metric the quality controller can target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerceptualMetric {
    /// SSIMULACRA 2, in this project's own calibration (primary `--quality` contract).
    Ssimulacra2,
    /// Clean-room hybrid perceptual metric combining SSIMULACRA 2 with
    /// full-resolution locally-masked $L_8$ edge-ringing pooling.
    Hybrid,
}

impl PerceptualMetric {
    /// The frozen version string identifying this metric's exact definition.
    ///
    /// Bumped whenever the score a given encode achieves would change, so a
    /// stored score is never silently compared against a different metric.
    #[must_use]
    pub const fn version(self) -> MetricVersion {
        match self {
            Self::Ssimulacra2 => MetricVersion("ssimulacra2-jpxl-2"),
            Self::Hybrid => MetricVersion("jpxl-hybrid-perceptual-1"),
        }
    }
}

/// A frozen identifier for one metric definition.
///
/// Constructed only by [`PerceptualMetric::version`]; carried in a
/// controller's outcome so a caller can record *which* metric a score was
/// measured against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricVersion(&'static str);

impl MetricVersion {
    /// The version string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for MetricVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// A minimum perceptual score the encoder must meet.
///
/// **This is the normal contract for lossy encoding.** The caller states the
/// visual quality floor and the controller (PR 4) spends the fewest bytes that
/// clear it. [`RateTarget`] and [`FixedQuantizerTarget`] are the expert modes
/// that pin a size or a quantizer instead of a quality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerceptualTarget {
    /// Which metric the score is measured on.
    pub metric: PerceptualMetric,
    /// The minimum acceptable score, in `0.0..=100.0` (100 is mathematically
    /// lossless).
    pub minimum_score: f64,
}

impl PerceptualTarget {
    /// Builds a target, rejecting a score that is not finite and in
    /// `0.0..=100.0`.
    ///
    /// # Errors
    ///
    /// [`crate::PolicyError::Unsupported`] if `minimum_score` is NaN, infinite,
    /// below zero, or above 100.
    pub fn new(metric: PerceptualMetric, minimum_score: f64) -> crate::Result<Self> {
        if !minimum_score.is_finite() || !(0.0..=100.0).contains(&minimum_score) {
            return Err(crate::PolicyError::Unsupported {
                what: "perceptual minimum score must be finite and in 0..=100",
            });
        }
        Ok(Self {
            metric,
            minimum_score,
        })
    }
}

/// A pinned VarDCT quantizer: the expert mode for reproducing an exact stream.
///
/// The three scalars are I.2/G.2.4's quantizer inputs. Unlike [`RateTarget`]
/// and [`PerceptualTarget`], nothing is searched — the encoder emits exactly
/// this quantizer, so it is the reproducible-fixture path, not the normal
/// contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedQuantizerTarget {
    /// I.2's `global_scale` (larger is finer and produces a bigger file).
    pub global_scale: GlobalScale,
    /// I.2's `quant_lf`.
    pub quant_lf: QuantLf,
    /// The constant per-varblock HF multiplier.
    pub hf_mul: HfMul,
}

impl FixedQuantizerTarget {
    /// Builds a target from raw wire values, range-checking each through its
    /// own newtype constructor.
    ///
    /// # Errors
    ///
    /// [`crate::PolicyError::Plan`] if any value is zero or outside its syntax
    /// element's range.
    pub fn new(global_scale: u32, quant_lf: u32, hf_mul: u32) -> crate::Result<Self> {
        Ok(Self {
            global_scale: GlobalScale::new(global_scale)?,
            quant_lf: QuantLf::new(quant_lf)?,
            hf_mul: HfMul::new(hf_mul)?,
        })
    }
}

/// One of the three ways to ask for a lossy encode.
///
/// [`Self::Perceptual`] is the normal contract: name the quality floor and let
/// the encoder find the bytes. [`Self::Rate`] and [`Self::FixedQuantizer`] are
/// expert modes that pin the size or the quantizer directly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LossyTarget {
    /// Meet a minimum perceptual score (the normal contract).
    Perceptual(PerceptualTarget),
    /// Hit a byte or bits-per-pixel size.
    Rate(RateTarget),
    /// Emit an exact pinned quantizer.
    FixedQuantizer(FixedQuantizerTarget),
}

/// How far under the target the loop may stop.
///
/// The loop never exceeds the target — that is not a tolerance, it is the
/// contract. This is the *undershoot* it is allowed to leave unspent, and it
/// is what buys back encodes: bisection stops as soon as the priced bracket
/// proves that no candidate inside it is worth more than this many bytes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateTolerance {
    /// A floor in bytes, for targets small enough that a fraction is nothing.
    pub bytes: u64,
    /// A fraction of the target.
    pub fraction: f64,
}

impl RateTolerance {
    /// The slack for one target: the larger of the two spellings.
    #[must_use]
    pub fn bytes_for(self, target: u64) -> u64 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "byte counts stay far inside f64's exact integer range"
        )]
        let scaled = self.fraction.max(0.0) * target as f64;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative and floored; non-finite is mapped to zero"
        )]
        let scaled = if scaled.is_finite() {
            scaled.floor()
        } else {
            0.0
        } as u64;
        self.bytes.max(scaled)
    }
}

impl Default for RateTolerance {
    /// One percent of the target, never less than eight bytes.
    ///
    /// Eight bytes is roughly one TOC entry: below that the loop would be
    /// paying a whole encode to chase a difference smaller than the framing.
    fn default() -> Self {
        Self {
            bytes: 8,
            fraction: 0.01,
        }
    }
}

/// Target-rate controller preset.
///
/// [`Self::Balanced`] is the production default and [`Self::Fast`] is the
/// lower-latency production tier. Both use the bounded two-anchor predictor
/// (available in normal builds through the `anchor-sketch` compatibility
/// feature), verify the selected stream exactly, and may spend one bounded
/// fresh-structure rescue when the anchored finalist misses. They never enter
/// [`Self::Quality`], which remains an explicit exhaustive reference path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RateSearchPreset {
    /// Exhaustive exact rate search, preserving the highest-rate feasible
    /// candidate found within the request's search budget. This is the
    /// reference preset; production target-rate requests default to
    /// [`Self::Balanced`].
    Quality,
    /// Two exact anchors, one predicted fast-entropy finalist, and at most one
    /// exact correction and one bounded fresh-structure rescue sequence.
    Fast,
    /// Two exact anchors with the configured hierarchical cover and trailing
    /// HF quantizer, followed by one fast-entropy anchored finalist and at
    /// most one exact correction and one bounded fresh-structure rescue
    /// sequence. This is the higher-quality speed preset; [`Self::Quality`]
    /// remains the exhaustive reference path.
    #[default]
    Balanced,
}

/// How target-rate requests allocate high-frequency chroma bits.
///
/// The fixed-quantizer request and explicit research controls use
/// [`Self::Manual`]. Target-rate requests use [`Self::PresetChroma`], whose
/// measured policy is preset-specific: Balanced uses a conservative X/B scale
/// of 3, Quality keeps its rate-graduated X/B refinement, and Fast stays at
/// the neutral scales. Every fixed-quantizer stream remains Manual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaHfPolicy {
    /// Use [`EncodeRequest::x_qm_scale`] and [`EncodeRequest::b_qm_scale`]
    /// exactly as supplied.
    #[default]
    Manual,
    /// Automatic target-rate chroma refinement.
    ///
    /// The historical name is retained as the actual enum variant for source
    /// compatibility. PR 5 removed the last requested-bitrate branch, so every
    /// preset is now a rate-independent per-preset constant:
    ///
    /// * Balanced — X=3 and B=3 (Phase Q9).
    /// * Quality — X=3 and B=5 (the former ≤1 bpp values; PR 5 dropped the
    ///   `at_most_one_bpp` gate that graduated them with rate).
    /// * Fast — neutral X/B scales.
    ///
    /// The setting improves the production path without adding a search, pass,
    /// allocation, or content-dependent branch.
    QualityLowRateB5,
}

impl ChromaHfPolicy {
    /// Descriptive alias for the graduated Quality-only chroma policy.
    ///
    /// [`Self::QualityLowRateB5`] remains the enum variant so existing callers
    /// and exhaustive matches keep compiling. New code may use this name to
    /// describe the Phase Q8 behavior without depending on the historical
    /// low-rate-only wording.
    #[allow(
        non_upper_case_globals,
        reason = "variant-style compatibility alias for a public enum policy"
    )]
    pub const QualityChroma: Self = Self::QualityLowRateB5;

    /// Descriptive alias for the preset-specific automatic chroma policy.
    ///
    /// This is the preferred name for new code. [`Self::QualityChroma`] and
    /// the historical [`Self::QualityLowRateB5`] spelling remain identical for
    /// source compatibility and exhaustive matches.
    #[allow(
        non_upper_case_globals,
        reason = "variant-style compatibility alias for a public enum policy"
    )]
    pub const PresetChroma: Self = Self::QualityLowRateB5;
}

impl RateSearchPreset {
    /// Effective target undershoot tolerance for this preset.
    #[must_use]
    pub fn tolerance(self, requested: RateTolerance) -> RateTolerance {
        match self {
            Self::Quality => requested,
            Self::Fast => RateTolerance {
                bytes: requested.bytes.max(8),
                fraction: requested.fraction.max(0.03),
            },
            Self::Balanced => RateTolerance {
                bytes: requested.bytes.max(8),
                fraction: requested.fraction.max(0.02),
            },
        }
    }
}

/// How many exact prices the rate loop may pay.
///
/// Each price is a full encode, so this is the effort knob that matters most
/// in milestone 4. The defaults are sized from the ladder: bracketing is
/// geometric and bisection is binary, so both are logarithmic in a ladder of
/// about 2^17 rungs, and a real search settles in well under half the cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateSearchBudget {
    /// Hard cap on exact prices — bracket, bisect, fill and LF fill together.
    pub max_prices: u32,
    /// How many one-notch refinements the discrete budget fill may try.
    pub fill_probes: u32,
    /// Secondary `quant_lf` probes after the ladder settles (0 disables).
    ///
    /// Used at LF-dominated coarse targets where adjacent `global_scale`
    /// rungs cliff; leave 0 when the caller needs the request's `quant_lf`
    /// held fixed as a distortion knob.
    pub lf_fill_probes: u32,
}

impl Default for RateSearchBudget {
    fn default() -> Self {
        Self {
            max_prices: 40,
            fill_probes: 4,
            lf_fill_probes: 8,
        }
    }
}

/// The effort budget.
///
/// Milestone 1 exposes only what exists. Every field `Encoder-plan1.md` §12
/// lists — beam width, retained plans, quantization points per candidate,
/// iteration counts — joins this struct with the milestone that first reads
/// it, so that a budget field never means "ignored".
// `Eq` is deliberately absent: `aq_tuning` holds floats, and a budget that
// carries a perceptual tuning is not a thing with exact equality.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SearchBudget {
    /// How the cover search explores.
    pub cover_mode: CoverMode,
    /// How adaptive quantization points its field (default Masking).
    pub aq_mode: crate::field::AqMode,
    /// The perceptual constants that shape that field.
    ///
    /// Defaults to the historical hardcoded values for explicit Masking and
    /// Uniform research requests. Off does not read them.
    pub aq_tuning: crate::field::AqTuning,
    /// What the rate loop may spend (milestone 4).
    pub rate: RateSearchBudget,
}

/// Research policy for G.2.4's per-block EPF sharpness plane.
///
/// This is separate from [`RestorationDecision`] because the latter is the
/// decoder-visible J.1 header decision, while choosing the sharpness samples
/// is encoder analysis. Production stays at [`Self::Zero`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum EpfSharpnessMode {
    /// Emit the neutral all-zero sharpness plane; EPF sigma is zero.
    #[default]
    Zero,
    /// Emit sharpness 7 for every 8x8 block, selecting the default LUT's
    /// nonzero multiplier. Phase 5I promoted this for target-rate requests
    /// after it improved Butteraugli in all twelve corpus/rate cells.
    Uniform7,
    /// Emit a uniform constant sharpness value `0..=7` for every 8x8 block
    /// (0 extra header bits, like [`Self::Uniform7`]).
    Uniform(u8),
    /// Phase Q3: activity-adaptive sharpness. Every block starts at 7 (the
    /// full default-LUT sigma) and ramps down toward `floor` as the block's
    /// luma activity `log2(1 + variance_8bit)` rises from `knee` over `span`
    /// octaves, so busy, high-contrast blocks — thin dark structures were the
    /// Butteraugli hot spots against `cjxl` at matched bytes — are smoothed
    /// less while flat and gently textured blocks keep the Phase 5I filter.
    Adaptive(AdaptiveSharpness),
    /// Wave 5: border- and edge-asymmetry-aware sharpness. Interior 8×8 cells
    /// of merged varblocks (`16x16`..`64x64`) and high-noise organic textures
    /// drop sharpness (`1..3`) so internal 8×8 grid lines and grain are not
    /// blurred, while real varblock seams and flat-bordered step edges raise
    /// sharpness (`5..7`) so J.4 suppresses flat-side Gibbs ringing without
    /// crossing step edges.
    EdgeAndBorderAdaptive,
    /// Phase 2A masking-coupled EPF sharpness with verified §J.4.3 polarity
    /// (`0` = zero blur / sharpest, `7` = maximum smoothing): smooth/flat blocks
    /// get high index (`5..=6`) to suppress 8x8 blockiness (`blk8`), while fine
    /// texture and flat-bordered step edges get low index (`0..=2`) to keep
    /// high-frequency detail crisp under `epf_iters = 2`.
    MaskingCoupled,
}

/// Custom I.2.4 dequantization-matrix policy for `HfGlobal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DequantMatrixMode {
    /// Table I.6 `all_default` (`1`-bit header).
    #[default]
    Default,
    /// Flatter high-frequency `Mult(v)` slopes (`0.75x`), preserving fine
    /// texture at high fidelity.
    HighFidelity,
    /// Steeper high-frequency `Mult(v)` rolloff (`1.22x`), damping mosquito
    /// noise at low bitrates.
    SteepLowRate,
    /// Perceptual asymmetric `Mult(v)` slopes (`[1.25x X, 0.90x Y, 1.25x B]`):
    /// sharper luma mid/HF with coarser chroma HF.
    Perceptual,
    /// Chroma-steep `Mult(v)` slopes (`[1.35x X, 1.00x Y, 1.35x B]`):
    /// Table I.6 luma with coarser chroma HF.
    ChromaSteep,
    /// Clean-room parametric §I.2.4 scaling (base, low-mid slope, HF slope,
    /// and `DCT8X8` Y base), quantized to exact wire F16.
    Parametric(jpxl_core::dequant::ParametricDequant),
}

/// The three constants of [`EpfSharpnessMode::Adaptive`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveSharpness {
    /// The lowest sharpness a block may reach (0 = EPF identity there).
    pub floor: u8,
    /// Activity (`log2(1 + variance_8bit)`) at which the ramp starts.
    pub knee: f32,
    /// Octaves of activity over which sharpness falls from 7 to `floor`.
    pub span: f32,
}

impl Default for AdaptiveSharpness {
    fn default() -> Self {
        Self {
            floor: 0,
            knee: 6.0,
            span: 6.0,
        }
    }
}

impl AdaptiveSharpness {
    /// The sharpness sample for one block's activity.
    #[must_use]
    pub fn sharpness_for(self, activity: f32) -> u8 {
        let floor = f32::from(self.floor.min(7));
        let span = if self.span.is_finite() && self.span > 0.0 {
            self.span
        } else {
            1.0
        };
        let t = ((activity - self.knee) / span).clamp(0.0, 1.0);
        let s = (7.0 - (7.0 - floor) * t).round();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped into 0..=7 before the cast"
        )]
        let s = s.clamp(0.0, 7.0) as u8;
        s
    }
}

/// Research policy for the cover objective's per-transform distortion scale.
///
/// `block_cost_bounded` brings each candidate's coefficient error into the
/// sample domain by multiplying it by `side^2`, and then compares candidates of
/// different sizes as though a unit of sample-domain squared error were equally
/// visible whichever transform carried it.
///
/// Phase 6.2 measured that it is not
/// (`jpegxl-rs.observation.one-frequency-curve-fits-all-squares-2026-08-12`).
/// At *equal total injected sample-domain error*, a DCT32x32 basis costs 4% to
/// 21% more butteraugli than DCT8x8 bases — monotonically in size, in every one
/// of nine radial-frequency bins, on both corpus photographs. Error on a 32x32
/// support is spatially coherent over a large region, where the same energy
/// spread across sixteen independently-signed 8x8 patches is closer to noise,
/// and noise is easier to mask. The objective therefore under-penalises large
/// transforms, which biases the hierarchical cover toward merging.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum CoverSizePenalty {
    /// Price every transform's sample-domain error identically: the shipped
    /// objective, and byte-identical to the pre-Phase-6 encoder.
    #[default]
    Neutral,
    /// Phase Q3 research arm: explicit multipliers for the 16 and 32 edges,
    /// so the size axis can be swept beyond the Phase 6.2 measurement.
    Custom {
        /// The DCT16x16 distortion multiplier.
        dct16: f64,
        /// The DCT32x32 distortion multiplier.
        dct32: f64,
    },
    /// Scale each candidate's distortion by [`CoverSizePenalty::measured`].
    Measured,
}

impl CoverSizePenalty {
    /// The per-transform distortion multiplier, keyed by the transform's
    /// coefficient edge (8, 16 or 32).
    ///
    /// [`Self::Neutral`] returns exactly `1.0`, so the shipped objective is
    /// bit-identical rather than merely close: IEEE multiplication by one is
    /// exact.
    ///
    /// [`Self::Measured`]'s constants come from Phase 6.2's equalised-energy
    /// sweep, converted from a butteraugli ratio into an energy-equivalent
    /// distortion ratio. Butteraugli is not linear in injected energy: over the
    /// measured 4x energy step it follows `ba ~ E^p` with `p = 0.4477`,
    /// `0.4477` and `0.4433` for the three sizes (mean `0.4462`), so a measured
    /// butteraugli ratio `r` corresponds to `r^(1/p)` of distortion. That maps
    /// the 3.8%/5.7% mean butteraugli excess onto the multipliers below, which
    /// were stable across both probe amplitudes (DCT16x16 identical to four
    /// decimals; DCT32x32 within 1.4%).
    #[must_use]
    pub fn multiplier(self, coeff_edge: usize) -> f64 {
        match self {
            Self::Neutral => 1.0,
            Self::Measured => match coeff_edge {
                16 => 1.0881,
                32 => 1.1331,
                _ => 1.0,
            },
            Self::Custom { dct16, dct32 } => match coeff_edge {
                16 => dct16,
                32 => dct32,
                _ => 1.0,
            },
        }
    }
}

/// Research policy for how the cover objective prices *rate* per candidate.
///
/// [`Self::Legacy`] is the shipped proxy: `bitlen(|q|) + 1` per nonzero
/// coefficient, nothing per zero, 2 bits per varblock and 32 bits per
/// non-DCT8x8 transform. Phase Q4's audit
/// (`tests/rate_proxy_audit.rs`) priced the chosen plan's I.4 events under
/// its own trained histograms and found the writer spends about 1.56x /
/// 1.63x / 1.88x that residual proxy on DCT8x8 / DCT16x16 / DCT32x32
/// varblocks (interior zeros and hybrid-uint tokens are not free), about
/// 5.5 / 8.4 / 6.5 bits of `non_zeros` symbols per varblock, and only a few
/// bits of `DctSelect` signalling per merged block -- so the legacy proxy
/// over-charges merging by its 32-bit constant and under-charges large
/// transforms per coefficient.
///
/// [`Self::Calibrated`] applies those measured per-size scales and
/// constants; [`Self::Custom`] lets a sweep move them.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum CoverRateModel {
    /// The shipped proxy, bit-identical.
    #[default]
    Legacy,
    /// Phase Q4's measured constants (mid photo, 1 bpp Balanced).
    Calibrated,
    /// Explicit `(scale, fixed_bits)` per coefficient edge 8 / 16 / 32.
    Custom {
        /// Multiplier on the residual-bit sum for DCT8x8.
        scale8: f64,
        /// Multiplier on the residual-bit sum for DCT16x16.
        scale16: f64,
        /// Multiplier on the residual-bit sum for DCT32x32.
        scale32: f64,
        /// Per-varblock fixed bits for DCT8x8.
        fixed8: f64,
        /// Per-varblock fixed bits for DCT16x16 (signalling included).
        fixed16: f64,
        /// Per-varblock fixed bits for DCT32x32 (signalling included).
        fixed32: f64,
    },
}

impl CoverRateModel {
    /// The multiplier on a candidate's residual-bit sum, by coefficient edge.
    /// Exactly `1.0` under [`Self::Legacy`].
    #[must_use]
    pub fn scale(self, coeff_edge: usize) -> f64 {
        match self {
            Self::Legacy => 1.0,
            Self::Calibrated => match coeff_edge {
                16 => 1.63,
                32 => 1.88,
                _ => 1.56,
            },
            Self::Custom {
                scale8,
                scale16,
                scale32,
                ..
            } => match coeff_edge {
                16 => scale16,
                32 => scale32,
                _ => scale8,
            },
        }
    }

    /// The fixed bits a candidate varblock pays (per-varblock overhead plus,
    /// for merged transforms, the `DctSelect` signalling), by coefficient
    /// edge. `2` / `34` / `34` under [`Self::Legacy`].
    #[must_use]
    pub fn fixed_bits(self, coeff_edge: usize) -> f64 {
        match self {
            Self::Legacy => {
                if coeff_edge == 8 {
                    2.0
                } else {
                    34.0
                }
            }
            Self::Calibrated => match coeff_edge {
                16 => 8.4 + 4.0,
                32 => 6.5 + 4.0,
                _ => 5.5,
            },
            Self::Custom {
                fixed8,
                fixed16,
                fixed32,
                ..
            } => match coeff_edge {
                16 => fixed16,
                32 => fixed32,
                _ => fixed8,
            },
        }
    }

    /// Transform-aware residual-bit multiplier covering square, rectangular,
    /// intra-8x8, and 64x64 transforms.
    #[must_use]
    pub fn scale_for_transform(self, transform: jpxl_core::varblock::TransformType) -> f64 {
        use jpxl_core::varblock::TransformType;
        match self {
            Self::Legacy => 1.0,
            Self::Calibrated => match transform {
                TransformType::Dct16x8 | TransformType::Dct8x16 => 1.59,
                TransformType::Dct16x16 => 1.63,
                TransformType::Dct32x8 | TransformType::Dct8x32 => 1.66,
                TransformType::Dct32x16 | TransformType::Dct16x32 => 1.75,
                TransformType::Dct32x32 => 1.88,
                TransformType::Dct64x32 | TransformType::Dct32x64 => 1.98,
                TransformType::Dct64x64
                | TransformType::Dct128x64
                | TransformType::Dct64x128
                | TransformType::Dct128x128
                | TransformType::Dct256x128
                | TransformType::Dct128x256
                | TransformType::Dct256x256 => 2.08,
                _ => 1.56,
            },
            Self::Custom { .. } => self.scale(transform.coeff_cols()),
        }
    }

    /// Transform-aware fixed bits covering square, rectangular, intra-8x8, and
    /// 64x64 transforms (including `DctSelect != 0` cost on intra-8x8 specials).
    #[must_use]
    pub fn fixed_bits_for_transform(self, transform: jpxl_core::varblock::TransformType) -> f64 {
        use jpxl_core::varblock::TransformType;
        match self {
            Self::Legacy => {
                if transform == TransformType::Dct8x8 {
                    2.0
                } else {
                    34.0
                }
            }
            Self::Calibrated => match transform {
                TransformType::Dct8x8 => 5.5,
                TransformType::Dct4x4
                | TransformType::Dct2x2
                | TransformType::Dct8x4
                | TransformType::Dct4x8
                | TransformType::Afv0
                | TransformType::Afv1
                | TransformType::Afv2
                | TransformType::Afv3
                | TransformType::Hornuss => 5.5 + 3.5,
                TransformType::Dct16x8 | TransformType::Dct8x16 => 7.0 + 3.5,
                TransformType::Dct16x16 => 8.4 + 4.0,
                TransformType::Dct32x8 | TransformType::Dct8x32 => 8.4 + 4.0,
                TransformType::Dct32x16 | TransformType::Dct16x32 => 7.5 + 4.0,
                TransformType::Dct32x32 => 6.5 + 4.0,
                TransformType::Dct64x32 | TransformType::Dct32x64 => 8.0 + 4.5,
                _ => 9.0 + 4.5,
            },
            Self::Custom { .. } => self.fixed_bits(transform.coeff_cols()),
        }
    }
}

/// Research policy for the cover objective's per-cell frequency weight.
///
/// [`Self::Flat`] is the shipped objective: every coefficient cell of every
/// transform is charged identically for the same error. Phase 6.0 measured that
/// costs butteraugli by up to 2.65x across the DCT8x8 frequency plane, and
/// Phase 6.2 showed the same curve applies to DCT16x16 and DCT32x32 once
/// expressed against normalised spatial frequency.
///
/// [`Self::Csf`] weights each cell by [`crate::csf`]'s Mannos-Sakrison
/// contrast-sensitivity model, normalised to mean 1 so `lambda` stays
/// calibrated. **It is a research arm, not a candidate default:** Phase 6.3's
/// pre-registered check found the model does not agree with the measured
/// response (worst bin ratio 3.14x against a 1.35x limit, Pearson r 0.41
/// against a 0.80 limit), so it is retained to test whether frequency
/// reweighting moves the objective at all, not because its curve is right.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoverFrequencyWeight {
    /// Charge every cell identically: the shipped objective, bit-identical.
    #[default]
    Flat,
    /// Weight by the Mannos-Sakrison CSF at 60 pixels per degree.
    Csf,
    /// Weight by the standard's own DCT8x8 dequantization matrix, read as a
    /// curve in normalised radial frequency and resampled onto each transform's
    /// grid ([`crate::csf::quant_donor_weights`]).
    ///
    /// Phase 6.5's candidate. Scored against the Phase 6.2 measurement it sits
    /// at median 1.41x, against the CSF's 2.06x and a 1.18x ceiling for a curve
    /// fitted directly to butteraugli -- so it captures most of the available
    /// improvement while being derived from the standard rather than from the
    /// metric, which is what keeps this project's perceptual model its own.
    QuantDonor,
}

/// Research policy for how the HF quantizer picks an integer.
///
/// [`Self::Nearest`] is the shipped rule: among `[0, est-1, est, est+1]`, take
/// the smallest `|recon - target|`. It has no rate term at all, so it can spend
/// bits on coefficients whose distortion saving does not pay for them --
/// exactly what AKR source `outside-advice-2026-08-06` names.
///
/// [`Self::RateDistortion`] minimises `residual_bits(q) + rd * (recon-target)^2`
/// instead, with `rd` the same Lagrange weight `block_cost_bounded` applies to
/// that cell, so the quantizer and the cover search minimise one currency.
///
/// **Bounded by its rate proxy.** `residual_bits` charges magnitude bit length
/// plus sign and knows nothing about zero runs, entropy context or coefficient
/// order, so this captures the first-order "is this coefficient worth any bits"
/// decision -- a widened dead zone -- and not the run-extension win that makes
/// rate-distortion quantization pay in a mature encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantizerChoiceMode {
    /// Nearest reconstruction: the shipped rule, bit-identical.
    #[default]
    Nearest,
    /// Rate-aware choice against the cover objective's own Lagrange weight.
    ///
    /// Phase 7.0. Rejected: it improved butteraugli in 20 of 28 cells but
    /// regressed SSIMULACRA2 in 24 of 28 by over-zeroing, because a
    /// per-coefficient rule cannot see runs.
    RateDistortion,
    /// Nearest per-coefficient choice, followed by Phase 7.1's block-level
    /// pass that drops trailing nonzeros whose removal shortens the I.4 walk.
    ///
    /// This is the selectivity Phase 7.0 lacked: zeroing a block's *last*
    /// nonzero frees its own token plus every interior zero back to the
    /// previous nonzero, while zeroing mid-run frees nothing. The pass only
    /// ever removes from the end, so it cannot strip texture uniformly the way
    /// a magnitude rule does.
    ///
    /// Promoted on the target-rate path by Phase 7.2 at [`EncodeRequest::lambda_scale`]
    /// `4.0` (SSIMULACRA2 better in 24 of 28 cells, butteraugli in 23 of 28).
    /// Unit-scale trailing truncation remains a research-only regression.
    TrailingTruncation,
    /// Phase 2B exact reverse-scan Markovian `(k, rem_nz)` §I.4 cascade trellis
    /// DP: jointly optimizes EOB truncation, interior `±1 -> 0` zeroing,
    /// `|q| -> |q|-1` HybridUint bucket drops, and the exact `ZeroDensityContext`
    /// cascade across earlier positions in one L1-resident stack pass.
    ZeroDensityTrellis,
}

/// One encode request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncodeRequest {
    /// I.2's `global_scale`.
    ///
    /// With a [`target`](Self::target) set this is only the rate loop's
    /// *starting point*; the loop chooses the value that is emitted.
    pub global_scale: GlobalScale,
    /// I.2's `quant_lf`.
    ///
    /// The LF/HF ratio, held fixed by the rate loop — see
    /// [`crate::rate`] for the coupling policy.
    pub quant_lf: QuantLf,
    /// The constant per-varblock multiplier, until adaptive quantization
    /// (milestone 7) computes one per varblock.
    ///
    /// With a [`target`](Self::target) set the rate loop owns this too: it is
    /// how the ladder continues past `global_scale`'s ceiling.
    pub hf_mul: HfMul,
    /// F.2/I.5.3's X-channel quantization-matrix exponent.
    pub x_qm_scale: QmScale,
    /// F.2/I.5.3's B-channel quantization-matrix exponent.
    pub b_qm_scale: QmScale,
    /// Whether the B-channel scale is explicit or selected by the promoted
    /// target-rate chroma-HF policy.
    pub chroma_hf_policy: ChromaHfPolicy,
    /// F.2's `group_size_shift`.
    pub group_size_shift: u32,
    /// The effort budget.
    pub budget: SearchBudget,
    /// A size target, if the caller wants one chosen for them.
    ///
    /// `None` is the milestone-2 path, unchanged: the three scalars above are
    /// emitted exactly as given.
    pub target: Option<RateTarget>,
    /// How much of the target the loop may leave unspent.
    pub tolerance: RateTolerance,
    /// Whether target-rate encoding prioritizes exhaustive rate accuracy or
    /// bounded search latency.
    pub rate_preset: RateSearchPreset,
    /// J.1 restoration-filter decisions written into the frame header.
    ///
    /// Default is all off (the unfiltered R-D baseline). When
    /// [`RestorationDecision::gaborish`] is set, the planner inverse-Gaborish
    /// preconditions the XYB planes before DCT so decoder J.3 restores the
    /// intended samples. `epf_iters > 0` is signalled on the wire but has no
    /// encoder-side inverse yet (deeper EPF is a later filter-planning item).
    pub restoration: RestorationDecision,
    /// Encoder policy for G.2.4's EPF sharpness plane.
    ///
    /// The fixed-quantizer default is all zero. Target-rate requests use
    /// [`EpfSharpnessMode::Uniform7`] after the Phase 5I corpus gate. The plane
    /// has an effect only when [`RestorationDecision::epf_iters`] is nonzero.
    pub epf_sharpness: EpfSharpnessMode,
    /// Research policy for the cover objective's per-transform distortion
    /// scale. Production stays at [`CoverSizePenalty::Neutral`], which is
    /// bit-identical to the pre-Phase-6 objective.
    pub cover_size_penalty: CoverSizePenalty,
    /// Research policy for the cover objective's per-cell frequency weight.
    /// Production stays at [`CoverFrequencyWeight::Flat`], which is
    /// bit-identical to the pre-Phase-6 objective.
    pub cover_frequency_weight: CoverFrequencyWeight,
    /// Research policy for how the cover objective prices rate. Production
    /// stays at [`CoverRateModel::Legacy`], which is bit-identical.
    pub cover_rate_model: CoverRateModel,
    /// Research policy for how the HF quantizer picks an integer. Production
    /// stays at [`QuantizerChoiceMode::Nearest`], which is bit-identical.
    pub quantizer_choice: QuantizerChoiceMode,
    /// Multiplier on the cover/quantizer Lagrange weight `lambda`.
    ///
    /// `lambda` itself is derived from a uniform-quantizer argument
    /// (`16 / mean(s²)` over non-LLF DCT8x8 cells) and has never been
    /// calibrated against a perceptual metric. Phase 7.2 sweeps this control
    /// under [`QuantizerChoiceMode::TrailingTruncation`] to ask whether any
    /// exchange rate keeps SSIMULACRA2 non-regressing while butteraugli
    /// retains its gain.
    ///
    /// Production fixed-quantizer path stays at `1.0` (bit-identical). The
    /// target-rate policy uses `4.0` after Phase 7.2's screen. Values must be
    /// finite and positive; non-positive values are treated as `1.0` so a
    /// malformed research flag cannot zero the objective.
    pub lambda_scale: f32,
    /// Quality-track (Q0/Q1) research control: multiplies every HF cell's
    /// zero threshold (the dead zone below which a coefficient quantizes to
    /// zero; `0.5 * quant_bias * step` under the nearest rule). `1.0` is the
    /// exact nearest rule and leaves every output byte unchanged; larger
    /// values widen the dead zone. Applied identically in cover scoring, CfL
    /// and the final quantization pass, so a swept value moves the whole
    /// encoder consistently. When [`Self::dead_zone_hi_scale`] differs from
    /// this value, the multiplier ramps linearly with normalized radial
    /// frequency from `dead_zone_scale` at DC `(0, 0)` to
    /// `dead_zone_hi_scale` at the Nyquist corner.
    pub dead_zone_scale: f32,
    /// High-frequency (Nyquist corner) endpoint of the radial dead-zone scale
    /// ramp. Equal to [`Self::dead_zone_scale`] for a flat dead zone (`1.0` on
    /// fixed-quantizer [`Self::defaults`], bit-identical); `1.30` with
    /// `dead_zone_scale = 1.0` on target-rate and quality presets to protect
    /// low-frequency AC gradients while pruning noisy high-frequency corners.
    pub dead_zone_hi_scale: f32,
    /// What Phase 7.1's trailing-truncation pass charges, in bits, for each
    /// interior zero token that dropping a block's last nonzero would free
    /// (Quality-track research control). The default is the crate's stated
    /// estimate [`crate::ZERO_TOKEN_BITS`] (1.0) and leaves every output byte
    /// unchanged; larger values truncate more.
    pub zero_token_bits: f32,
    /// Coarse section-parallelism policy for emission (Opt-P).
    ///
    /// Default is [`jpxl_encode::EncodeResources::auto`]. The target-rate path
    /// builds one request-scoped executor and reuses this budget for exact
    /// Count pricing and the final Full Store emission.
    pub resources: jpxl_encode::EncodeResources,
    /// D.3's `bit_depth`: the integer precision a decoder quantizes this
    /// frame's reconstructed floats to.
    ///
    /// A kVarDCT frame is float XYB throughout, so this changes nothing the
    /// encoder searches, prices or emits in the frame body — it decides only
    /// what precision the *output* is declared at. Leave it at 8 for an 8-bit
    /// source; raise it to the source's own depth (up to
    /// [`jpxl_encode::MAX_BITS_PER_SAMPLE`]) when the caller fed high-precision
    /// samples in, so the decoder does not quantize a 16-bit original down to
    /// 8-bit on the way out.
    pub bits_per_sample: u32,
    /// Whether I.5.2 adaptive LF smoothing is signalled (`flags` clearing
    /// `kSkipAdaptiveLFSmoothing`). `false` on [`Self::defaults`] to keep
    /// Contract A fixed-quantizer bitstreams identical; `true` on target-rate
    /// and quality presets.
    pub adaptive_lf_smoothing: bool,
    /// Custom I.2.4 dequantization-matrix selection (`Default` emits the 1-bit
    /// `all_default` table).
    pub dequant_matrices: DequantMatrixMode,
    /// G.1.2 `LfChannelDequantization` weights `[m_x_lf, m_y_lf, m_b_lf]`
    /// (Table G.2 default `[1/32, 1/4, 1/2]` emits the 1-bit `all_default` flag).
    pub lf_channel_dequant: [f32; 3],
    /// When `true` on `BoundedFinal`, runs I.3.1 custom coefficient-order
    /// search once at the finalist (keeping 2-config bounded histogram training).
    pub final_custom_orders: bool,
    /// Phase 2C: lazy anisotropy-gated rectangular DCTs (`Dct16x8`, `Dct8x16`,
    /// `Dct32x16`, `Dct16x32`) evaluated strictly on-demand inside tile scratch
    /// (never added to `PREALLOC_EXTENDED_FAMILIES`) with LF-group min-count
    /// pruning.
    pub rect_dct: bool,
    /// Phase 2C: trim unused transform shape classes from `HfBlockContextPlan`
    /// before the first census walk on `BoundedFinal` (zero extra walk).
    pub trim_block_context: bool,
    /// Phase 2C: enable multi-preset HF histogram splitting on `BoundedFinal`
    /// (up to 4 presets on multi-group frames with high group-mass variance).
    pub multi_preset_bounded: bool,
    /// §F.6 2-pass progressive HF coefficient bit-plane splitting (`shift = [2]`).
    pub progressive: bool,
    /// §K.2 `frame_header.upsampling` (`1, 2, 4, 8`).
    pub upsampling: u32,
    /// §K.3 automatic recurring high-contrast tile dictionary extraction.
    pub enable_patches: bool,
    /// §K.4 automatic isolated thin-stroke spline extraction.
    pub enable_splines: bool,
    /// §K.5 automatic flat-region photon-noise LUT estimation (`upsampling == 1`).
    pub enable_noise: bool,
    /// When `true`, forces the exhaustive rate controller
    /// ([`crate::RateStatus::ExhaustiveReference`]) instead of the bounded
    /// controller. Default `false` so `RateSearchPreset::Quality` uses the
    /// bounded high-accuracy rate controller (`~0.4-0.7x cjxl -e 7`).
    pub exhaustive_rate: bool,
    /// Two-pass empirical-histogram §I.4 trellis AC quantizer override.
    /// `None` enables it automatically on [`RateSearchPreset::Quality`] and
    /// leaves `Fast` / `Balanced` off; `Some(true|false)` overrides explicitly.
    pub empirical_trellis: Option<bool>,
    /// Low-frequency (DC/low-AC) multiplier applied to CSF distortion weights
    /// during 2-pass empirical-histogram §I.4 trellis (`1.0` uses baseline
    /// `lambda`; `> 1.0` protects low-frequency luma `Y_lp` / SSIMULACRA2).
    pub empirical_trellis_lambda_scale: f32,
    /// High-frequency (Nyquist corner) multiplier applied to CSF distortion
    /// weights during 2-pass empirical-histogram §I.4 trellis. When equal to
    /// `empirical_trellis_lambda_scale`, weighting is flat across frequencies;
    /// setting `< empirical_trellis_lambda_scale` lets exact ANS trellis prune
    /// noisy HF tokens more aggressively while protecting low-frequency AC.
    pub empirical_trellis_lambda_hi_scale: f32,
}

impl EncodeRequest {
    /// A request at a mid-quality quantizer.
    ///
    /// **`global_scale` runs the opposite way from intuition.** I.2.1 divides
    /// by it — `mDC = (1 << 16) * w / (global_scale * quant_lf)` and
    /// `Mul = (1 << 16) / (global_scale * HfMul)` — so a *larger*
    /// `global_scale` is a *finer* quantizer and a bigger file. The value below
    /// is roughly the middle of the `U32(1 + u(11), ...)` range's useful part.
    ///
    /// There is no distance or bits-per-pixel target here, because there is no
    /// rate loop yet: choosing `global_scale` from a byte budget is milestone 4
    /// (`docs/PLAN.md` slice 14). Until then the caller sets the scalar.
    ///
    /// `group_size_shift` is carried for the modular track's benefit and is
    /// **ignored** by the VarDCT planner: F.2 does not signal the field outside
    /// kModular, so a kVarDCT frame's `group_dim` is always 256.
    ///
    /// # Panics
    ///
    /// Never: the three constants are inside their fields' ranges, which the
    /// `default_request_is_representable` test pins.
    #[must_use]
    pub fn defaults() -> Self {
        Self {
            global_scale: GlobalScale::new(32_768).unwrap_or(GlobalScale::MIN),
            quant_lf: QuantLf::new(16).unwrap_or(QuantLf::MIN),
            hf_mul: HfMul::new(1).unwrap_or(HfMul::MIN),
            x_qm_scale: QmScale::NEUTRAL,
            b_qm_scale: QmScale::NEUTRAL,
            chroma_hf_policy: ChromaHfPolicy::Manual,
            group_size_shift: 1,
            budget: SearchBudget::default(),
            target: None,
            tolerance: RateTolerance::default(),
            rate_preset: RateSearchPreset::default(),
            restoration: RestorationDecision::default(),
            epf_sharpness: EpfSharpnessMode::default(),
            cover_size_penalty: CoverSizePenalty::default(),
            cover_frequency_weight: CoverFrequencyWeight::default(),
            cover_rate_model: CoverRateModel::default(),
            quantizer_choice: QuantizerChoiceMode::default(),
            lambda_scale: 1.0,
            dead_zone_scale: 1.0,
            dead_zone_hi_scale: 1.0,
            zero_token_bits: crate::ZERO_TOKEN_BITS,
            resources: jpxl_encode::EncodeResources::auto(),
            bits_per_sample: jpxl_encode::vardct::headers::DEFAULT_BITS_PER_SAMPLE,
            adaptive_lf_smoothing: false,
            dequant_matrices: DequantMatrixMode::Default,
            lf_channel_dequant: [1.0 / 32.0, 1.0 / 4.0, 1.0 / 2.0],
            final_custom_orders: false,
            rect_dct: false,
            trim_block_context: false,
            multi_preset_bounded: false,
            progressive: false,
            upsampling: 1,
            enable_patches: false,
            enable_splines: false,
            enable_noise: false,
            exhaustive_rate: false,
            empirical_trellis: None,
            empirical_trellis_lambda_scale: 1.6,
            empirical_trellis_lambda_hi_scale: 0.35,
        }
    }

    /// Whether this request runs the 2-pass empirical-histogram §I.4 trellis
    /// refinement pass on its final entropy plan.
    #[must_use]
    pub const fn use_empirical_trellis(self) -> bool {
        match self.empirical_trellis {
            Some(v) => v,
            None => matches!(self.rate_preset, RateSearchPreset::Quality),
        }
    }

    /// The production target-rate policy, so the rate loop chooses the
    /// quantizer.
    ///
    /// Phase 5G's six-scene, two-rate gate found AQ Off with `quant_lf = 8`
    /// improved Butteraugli distance in all twelve cells at matched achieved
    /// rate. LF fill stays disabled because it changes that distortion knob
    /// after the primary rate ladder settles. Phase 5I then found one active
    /// EPF step with uniform Sharpness 7 improved Butteraugli in all twelve
    /// cells as well. Phase Q1 (2026-08-17) re-screened `quant_lf` on the
    /// quality harness once the LF sections were entropy-coded (Q0b) and
    /// found 4 the optimum of {2, 3, 4, 5, 6, 8, 12, 16, 24}: SSIMULACRA2
    /// +0.41 on the ladder and +0.67 on the seven scenes at equal bytes,
    /// Butteraugli 3-norm -3.0% / -3.3%, with 2 already turning SSIMULACRA2
    /// negative at 0.5 bpp. `--quant-lf 8` reaches the Phase 5G value.
    /// [`Self::defaults`] remains the stable fixed-quantizer, restoration-off
    /// request.
    #[must_use]
    pub fn for_target(target: RateTarget) -> Self {
        let mut request = Self::defaults();
        request.target = Some(target);
        request.quant_lf = QuantLf::new(4).unwrap_or(QuantLf::MIN);
        request.budget.aq_mode = crate::field::AqMode::Off;
        request.budget.rate.lf_fill_probes = 0;
        request.adaptive_lf_smoothing = true;
        request.lf_channel_dequant = [0.050, 0.25, 0.50];
        request.restoration.epf_iters = 1;
        request.epf_sharpness = EpfSharpnessMode::Uniform7;
        request.cover_frequency_weight = CoverFrequencyWeight::Csf;
        // Phase 7.2 + Wave 3 + Pass 3B + Pass 4C + v0.5 Phase 2: trailing
        // truncation at lambda×4 paired with a frequency-ramped zero-threshold
        // scale (`1.00` at low-frequency AC to preserve gradients/low-pass
        // fidelity, ramping linearly to `1.50` at the Nyquist corner to prune
        // noisy high-frequency coefficients), CSF cover frequency weighting,
        // coarser X-channel LF dequantization (`m_x_lf = 0.050` per G.1.2), and
        // zero-extra-walk trimmed HF block-context map (`trim_block_context`).
        request.quantizer_choice = QuantizerChoiceMode::TrailingTruncation;
        request.lambda_scale = 4.0;
        request.dead_zone_scale = 1.0;
        request.dead_zone_hi_scale = 1.50;
        request.trim_block_context = true;
        request.chroma_hf_policy = ChromaHfPolicy::PresetChroma;
        request.cover_rate_model = CoverRateModel::Calibrated;
        request
    }

    /// A fixed-quantizer request that emits `target`'s exact scalars.
    ///
    /// This is [`Self::defaults`] with the three quantizer scalars replaced and
    /// no rate [`target`](Self::target) — i.e. the milestone-2 path that emits
    /// the quantizer verbatim, with every stable fixed-quantizer default
    /// (legacy rate proxy, nearest quantizer, filters off) retained.
    #[must_use]
    pub fn for_fixed_quantizer(target: FixedQuantizerTarget) -> Self {
        let mut request = Self::defaults();
        request.global_scale = target.global_scale;
        request.quant_lf = target.quant_lf;
        request.hf_mul = target.hf_mul;
        request.target = None;
        request
    }

    /// The starting policy of a perceptual-quality request.
    ///
    /// Inherits the promoted target-rate knobs (`quant_lf` 4, AQ off, one
    /// EPF step at uniform sharpness 7, the quantizer-donor cover weight,
    /// trailing truncation at lambda x4, the calibrated cover rate model) as
    /// a labelled **starting** policy — they were screened at matched bytes,
    /// not at matched score — carries no rate target, and pins the chroma
    /// matrices per effort so no requested-bitrate branch is reachable:
    /// Balanced X=3/B=3, Fast neutral, Quality X=3/B=4.
    #[must_use]
    pub fn for_quality(preset: RateSearchPreset) -> Self {
        let mut request = Self::for_target(RateTarget::BitsPerPixel(1.0));
        request.target = None;
        request.rate_preset = preset;
        request.chroma_hf_policy = ChromaHfPolicy::Manual;
        let (x, b) = match preset {
            RateSearchPreset::Fast => (QmScale::NEUTRAL, QmScale::NEUTRAL),
            RateSearchPreset::Balanced => (
                QmScale::new(3).unwrap_or(QmScale::NEUTRAL),
                QmScale::new(3).unwrap_or(QmScale::NEUTRAL),
            ),
            RateSearchPreset::Quality => (
                QmScale::new(3).unwrap_or(QmScale::NEUTRAL),
                QmScale::new(4).unwrap_or(QmScale::NEUTRAL),
            ),
        };
        request.x_qm_scale = x;
        request.b_qm_scale = b;
        match preset {
            RateSearchPreset::Fast => {
                request.restoration.epf_iters = 1;
                request.epf_sharpness = EpfSharpnessMode::Uniform7;
            }
            RateSearchPreset::Balanced => {}
            RateSearchPreset::Quality => {
                // Stage 3 proved J.1 Gaborish regresses natural/noisy photos by
                // +9.4% SSIM2 / +5.4% BA3 even with exact 5x5 inversion; keep
                // Quality on clean unfiltered VarDCT + full entropy search.
                request.restoration.gaborish = false;
                request.final_custom_orders = true;
            }
        }
        request
    }

    /// Resolves the B-channel QM scale for the automatic (rate-path) policy.
    ///
    /// The scale is a **per-preset constant** with no requested-bitrate branch:
    /// Fast neutral, Balanced 3, Quality 5 (the former ≤1 bpp value, now the
    /// only Quality value). Manual requests are returned verbatim.
    ///
    /// PR 5 removed the `target_bytes * 8 <= pixels` gate that once graduated
    /// the exhaustive Quality preset's chroma with rate. Fast and Balanced are
    /// unchanged and byte-identical; only the feature-gated Quality *rate*
    /// preset's streams may move.
    #[must_use]
    pub fn effective_b_qm_scale(self) -> QmScale {
        if self.chroma_hf_policy == ChromaHfPolicy::Manual {
            return self.b_qm_scale;
        }
        match self.rate_preset {
            RateSearchPreset::Fast => QmScale::NEUTRAL,
            // Phase Q9: the conservative Balanced refinement improved every
            // screened photo cell's SSIMULACRA2 and passed the pooled photo and
            // scene Contract B gates without adding encoder work.
            RateSearchPreset::Balanced => QmScale::new(3).unwrap_or(QmScale::NEUTRAL),
            // PR 5: the per-preset constant is Phase Q2's low-rate B=5, applied
            // at every rate now that the bpp branch is gone.
            RateSearchPreset::Quality => QmScale::new(5).unwrap_or(QmScale::NEUTRAL),
        }
    }

    /// Resolves the X-channel QM scale for the automatic (rate-path) policy.
    ///
    /// Mirrors [`Self::effective_b_qm_scale`]: a per-preset constant with no
    /// requested-bitrate branch — Fast neutral, Balanced and Quality scale 3
    /// (the former ≤1 bpp value). A [`ChromaHfPolicy::Manual`] request takes the
    /// supplied scale verbatim.
    #[must_use]
    pub fn effective_x_qm_scale(self) -> QmScale {
        if self.chroma_hf_policy == ChromaHfPolicy::Manual {
            return self.x_qm_scale;
        }
        match self.rate_preset {
            RateSearchPreset::Fast => QmScale::NEUTRAL,
            RateSearchPreset::Balanced | RateSearchPreset::Quality => {
                QmScale::new(3).unwrap_or(QmScale::NEUTRAL)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_donor_weight_is_promoted_for_target_rate_only() {
        // Phase 6.5b promoted under an SSIMULACRA2-primary rule. The scope
        // matters as much as the choice: the screen measured target-rate
        // encodes, so `defaults` must stay flat or the Contract A
        // fixed-quantizer fingerprints move on evidence that never covered
        // them.
        assert_eq!(
            EncodeRequest::defaults().cover_frequency_weight,
            CoverFrequencyWeight::Flat,
            "the fixed-quantizer request must stay flat"
        );
        assert_eq!(
            EncodeRequest::for_target(RateTarget::BitsPerPixel(1.0)).cover_frequency_weight,
            CoverFrequencyWeight::Csf,
            "the target-rate policy carries the Pass 4C promoted CSF cover weight"
        );
        // 6.2b's size penalty stays neutral (honest negative). Phase 7.2
        // promoted trailing truncation at lambda×4 after the unit-scale arms
        // of 7.0/7.1 regressed SSIMULACRA2.
        assert_eq!(
            EncodeRequest::for_target(RateTarget::BitsPerPixel(1.0)).cover_size_penalty,
            CoverSizePenalty::Neutral
        );
        assert_eq!(
            EncodeRequest::for_target(RateTarget::BitsPerPixel(1.0)).quantizer_choice,
            QuantizerChoiceMode::TrailingTruncation,
            "target-rate policy carries the Phase 7.2 promoted quantizer rule"
        );
        assert!(
            (EncodeRequest::for_target(RateTarget::BitsPerPixel(1.0)).lambda_scale - 4.0).abs()
                < f32::EPSILON,
            "target-rate policy carries the Phase 7.2 calibrated lambda scale"
        );
        assert_eq!(
            EncodeRequest::defaults().quantizer_choice,
            QuantizerChoiceMode::Nearest,
            "fixed-quantizer defaults must stay nearest"
        );
        // Phase Q4: the calibrated cover rate model is a target-rate policy;
        // the fixed-quantizer defaults keep the bit-identical legacy proxy.
        assert_eq!(
            EncodeRequest::defaults().cover_rate_model,
            CoverRateModel::Legacy,
            "fixed-quantizer defaults must keep the legacy rate proxy"
        );
        assert_eq!(
            EncodeRequest::for_target(RateTarget::BitsPerPixel(1.0)).cover_rate_model,
            CoverRateModel::Calibrated,
            "target-rate policy carries the Phase Q4 calibrated rate model"
        );
        assert!((CoverRateModel::Legacy.scale(8) - 1.0).abs() < f64::EPSILON);
        assert!((CoverRateModel::Legacy.scale(32) - 1.0).abs() < f64::EPSILON);
        assert!((CoverRateModel::Legacy.fixed_bits(8) - 2.0).abs() < f64::EPSILON);
        assert!((CoverRateModel::Legacy.fixed_bits(16) - 34.0).abs() < f64::EPSILON);
        assert!(
            (EncodeRequest::defaults().lambda_scale - 1.0).abs() < f32::EPSILON,
            "fixed-quantizer defaults must stay at unit lambda"
        );
    }

    #[test]
    fn default_request_is_representable() {
        let request = EncodeRequest::defaults();
        assert_eq!(request.global_scale.get(), 32_768);
        assert_eq!(request.quant_lf.get(), 16);
        assert_eq!(request.hf_mul.get(), 1);
        assert_eq!(request.group_size_shift, 1);
        assert_eq!(request.budget.cover_mode, CoverMode::Hierarchical);
        assert_eq!(
            request.budget.aq_mode,
            crate::field::AqMode::Masking,
            "production AQ default remains the historical Masking policy"
        );
        assert_eq!(request.target, None, "the default path has no rate loop");
        assert_eq!(
            request.rate_preset,
            RateSearchPreset::Balanced,
            "Balanced is the production target-rate default even though the \
             fixed-quantizer path does not consult the rate controller"
        );
        assert_eq!(request.x_qm_scale, QmScale::NEUTRAL);
        assert_eq!(request.b_qm_scale, QmScale::NEUTRAL);
        assert_eq!(request.chroma_hf_policy, ChromaHfPolicy::Manual);
        assert!(
            !request.restoration.gaborish && request.restoration.epf_iters == 0,
            "default path keeps filters off"
        );
        assert_eq!(request.epf_sharpness, EpfSharpnessMode::Zero);
    }

    #[test]
    fn target_request_uses_the_production_balanced_policy() {
        let target = RateTarget::Bytes(12_345);
        let request = EncodeRequest::for_target(target);
        assert_eq!(request.target, Some(target));
        assert_eq!(request.quant_lf.get(), 4);
        assert_eq!(request.budget.aq_mode, crate::field::AqMode::Off);
        assert!((request.dead_zone_scale - 1.0).abs() < 1e-6);
        assert!((request.dead_zone_hi_scale - 1.50).abs() < 1e-6);
        assert!(request.trim_block_context);
        assert!((request.lf_channel_dequant[0] - 0.050).abs() < 1e-6);
        assert_eq!(request.budget.rate.lf_fill_probes, 0);
        assert!(request.adaptive_lf_smoothing);
        assert_eq!(request.restoration.epf_iters, 1);
        assert_eq!(request.epf_sharpness, EpfSharpnessMode::Uniform7);
        assert_eq!(request.rate_preset, RateSearchPreset::Balanced);
        assert_eq!(request.chroma_hf_policy, ChromaHfPolicy::PresetChroma);
    }

    #[test]
    fn automatic_chroma_policy_is_a_per_preset_constant() {
        // PR 5 removed the `at_most_one_bpp` gate: every preset is now a
        // rate-independent per-preset constant, so the effective scales no
        // longer take a target or frame size.
        let automatic = EncodeRequest::for_target(RateTarget::BitsPerPixel(1.0));
        let b5 = QmScale::new(5).expect("Q2 scale is inside the wire range");
        let scale3 = QmScale::new(3).expect("Q8/Q9 scale is inside the wire range");

        // Quality: the former ≤1 bpp values (X=3/B=5), now the only values.
        let mut quality = automatic;
        quality.rate_preset = RateSearchPreset::Quality;
        assert_eq!(quality.effective_b_qm_scale(), b5);
        assert_eq!(quality.effective_x_qm_scale(), scale3);

        // Balanced: conservative X=3/B=3, byte-identical to before PR 5.
        let mut balanced = automatic;
        balanced.rate_preset = RateSearchPreset::Balanced;
        assert_eq!(balanced.effective_b_qm_scale(), scale3);
        assert_eq!(balanced.effective_x_qm_scale(), scale3);

        // Fast: neutral, byte-identical to before PR 5.
        let mut fast = automatic;
        fast.rate_preset = RateSearchPreset::Fast;
        assert_eq!(fast.effective_b_qm_scale(), QmScale::NEUTRAL);
        assert_eq!(fast.effective_x_qm_scale(), QmScale::NEUTRAL);

        // An explicit research scale bypasses the automatic policy for both
        // channels.
        let mut manual = automatic;
        manual.chroma_hf_policy = ChromaHfPolicy::Manual;
        manual.b_qm_scale = QmScale::new(3).expect("research scale is legal");
        manual.x_qm_scale = QmScale::new(6).expect("research scale is legal");
        assert_eq!(manual.effective_b_qm_scale(), manual.b_qm_scale);
        assert_eq!(manual.effective_x_qm_scale(), manual.x_qm_scale);
    }

    #[test]
    fn quality_path_has_no_bpp_branch() {
        // `for_quality` pins Manual chroma and the per-preset matrices, so the
        // effective scales are the request's own fields regardless of frame
        // size. With `at_most_one_bpp` deleted this is mostly a compile-level
        // fact: there is no target or size parameter left to branch on.
        for preset in [
            RateSearchPreset::Fast,
            RateSearchPreset::Balanced,
            RateSearchPreset::Quality,
        ] {
            let req = EncodeRequest::for_quality(preset);
            assert_eq!(req.chroma_hf_policy, ChromaHfPolicy::Manual);
            assert_eq!(req.effective_b_qm_scale(), req.b_qm_scale);
            assert_eq!(req.effective_x_qm_scale(), req.x_qm_scale);
        }
    }

    #[test]
    fn the_legacy_chroma_policy_variant_remains_source_compatible() {
        let legacy = ChromaHfPolicy::QualityLowRateB5;
        assert_eq!(legacy, ChromaHfPolicy::QualityChroma);
        assert_eq!(legacy, ChromaHfPolicy::PresetChroma);
        match legacy {
            ChromaHfPolicy::Manual => panic!("the Quality policy became Manual"),
            ChromaHfPolicy::QualityLowRateB5 => {}
        }
        assert!(matches!(
            ChromaHfPolicy::QualityLowRateB5,
            ChromaHfPolicy::QualityChroma
        ));
    }

    #[test]
    fn bits_per_pixel_is_the_byte_budget_of_the_whole_stream() {
        // 1 bpp over 64x64 pixels is 4096 bits, i.e. 512 bytes.
        assert_eq!(RateTarget::BitsPerPixel(1.0).bytes_for(64, 64), 512);
        // Fractional bytes are not spendable: the target is a ceiling.
        assert_eq!(RateTarget::BitsPerPixel(0.5).bytes_for(3, 3), 0);
        assert_eq!(RateTarget::Bytes(1234).bytes_for(64, 64), 1234);
        assert_eq!(RateTarget::BitsPerPixel(f64::NAN).bytes_for(64, 64), 0);
        assert_eq!(RateTarget::BitsPerPixel(-2.0).bytes_for(64, 64), 0);
    }

    #[test]
    fn the_tolerance_is_the_larger_of_its_two_spellings() {
        let tolerance = RateTolerance::default();
        // Small targets take the byte floor, large ones the fraction.
        assert_eq!(tolerance.bytes_for(100), 8);
        assert_eq!(tolerance.bytes_for(10_000), 100);
        assert_eq!(
            RateTolerance {
                bytes: 0,
                fraction: 0.0
            }
            .bytes_for(10_000),
            0
        );
    }

    #[test]
    fn fast_widens_only_the_undershoot_tolerance() {
        let requested = RateTolerance::default();
        assert_eq!(RateSearchPreset::Quality.tolerance(requested), requested);
        assert_eq!(
            RateSearchPreset::Fast
                .tolerance(requested)
                .bytes_for(10_000),
            300
        );
        assert_eq!(
            RateSearchPreset::Balanced
                .tolerance(requested)
                .bytes_for(10_000),
            200
        );
    }

    #[test]
    fn perceptual_target_validates_the_score_band() {
        let metric = PerceptualMetric::Ssimulacra2;
        assert!(PerceptualTarget::new(metric, 0.0).is_ok());
        assert!(PerceptualTarget::new(metric, 85.5).is_ok());
        assert!(PerceptualTarget::new(metric, 100.0).is_ok());
        assert!(PerceptualTarget::new(metric, -0.1).is_err());
        assert!(PerceptualTarget::new(metric, 100.1).is_err());
        assert!(PerceptualTarget::new(metric, f64::NAN).is_err());
        assert!(PerceptualTarget::new(metric, f64::INFINITY).is_err());
    }

    #[test]
    fn the_metric_version_is_the_frozen_string() {
        let version = PerceptualMetric::Ssimulacra2.version();
        assert_eq!(version.as_str(), "ssimulacra2-jpxl-2");
        assert_eq!(version.to_string(), "ssimulacra2-jpxl-2");
        assert_eq!(
            PerceptualMetric::Hybrid.version().as_str(),
            "jpxl-hybrid-perceptual-1"
        );
    }

    #[test]
    fn fixed_quantizer_target_range_checks_each_scalar() {
        let ok = FixedQuantizerTarget::new(32_768, 16, 1).expect("in range");
        assert_eq!(ok.global_scale.get(), 32_768);
        assert_eq!(ok.quant_lf.get(), 16);
        assert_eq!(ok.hf_mul.get(), 1);
        assert!(FixedQuantizerTarget::new(0, 16, 1).is_err());
        assert!(FixedQuantizerTarget::new(32_768, 0, 1).is_err());
        assert!(FixedQuantizerTarget::new(32_768, 16, 0).is_err());
    }

    #[test]
    fn for_fixed_quantizer_sets_scalars_and_clears_the_target() {
        let target = FixedQuantizerTarget::new(1000, 8, 3).expect("in range");
        let request = EncodeRequest::for_fixed_quantizer(target);
        assert_eq!(request.global_scale.get(), 1000);
        assert_eq!(request.quant_lf.get(), 8);
        assert_eq!(request.hf_mul.get(), 3);
        assert_eq!(
            request.target, None,
            "the fixed-quantizer path has no rate loop"
        );
        // The stable fixed-quantizer defaults are otherwise retained.
        assert_eq!(request.cover_rate_model, CoverRateModel::Legacy);
        assert_eq!(request.quantizer_choice, QuantizerChoiceMode::Nearest);
        assert!((request.lambda_scale - 1.0).abs() < f32::EPSILON);
    }
}
