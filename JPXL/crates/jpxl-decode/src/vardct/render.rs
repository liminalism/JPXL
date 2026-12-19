//! From quantized VarDCT coefficients to frame samples (18181-1 I.5.3, I.6,
//! I.8, I.9, Annex J, L.2.2).
//!
//! This is the last stage of the `kVarDCT` pipeline and the only one that sees
//! every earlier piece at once. Its shape follows the clause order exactly:
//!
//! ```text
//! I.5.3  bias-adjust the quantized HF coefficient, scale by Mul, by the
//!        channel's pow(0.8, qm_scale - 2), and by the I.2.4 matrix entry
//! I.6    chroma from luma, on the dequantized coefficients, with (kX, kB)
//!        from the 64x64 tile containing the varblock
//! I.8    overwrite the LLF sub-rectangle from the dequantized LF image
//! I.9    coefficients -> samples for the varblock's transform type
//! J.3/4  gaborish, then EPF, over the assembled XYB planes
//! L.2.2  inverse XYB -> linear sRGB
//! ```
//!
//! # Why the filters run before the colour transform
//!
//! Clause 4's pipeline summary is explicit and is the authority here: the
//! decoder reads frame data (Annex G), applies restoration filters (Annex J),
//! draws image features (Annex K), and "finally ... performs colour transforms
//! as specified in Annex L". J.4.2's distance metric weights the three
//! channels by `epf_channel_scale`, whose defaults `{40, 5, 3.5}` are only
//! meaningful for X, Y, B — another confirmation that EPF sees XYB, not RGB.
//!
//! # What lives here and what does not
//!
//! Everything in this module is a pure function of already-parsed structures.
//! Section walking, bit positions and the TOC belong to
//! [`crate::decode`]; the parameter bundles belong to the sibling modules.

use std::sync::OnceLock;

use jpxl_core::color::OpsinInverse;
use jpxl_core::limits::AllocGuard;
use jpxl_core::varblock::{
    CoeffMatrix, NUM_DEQUANT_MATRICES, SampleBlock, TransformType, llf_from_lf_into,
};

use crate::decode::{ReferenceFrame, unsupported};
use crate::error::{DecodeError, Result};
use crate::frame::gaborish::{GaborKernel, PlaneDims};
use crate::frame::patches::{PatchBlendMode, PatchDictionary, blend as patch_blend};
use crate::frame::restoration::RestorationFilter;
use crate::frame::{SigmaField, epf_in_place, gaborish_into, vardct_sigma};
use crate::vardct::cfl;
use crate::vardct::dequant_matrix::{DequantMatrices, DequantMatrix};
use crate::vardct::hf_coeff::{QuantCoeffBlock, QuantCoeffSlice};
use crate::vardct::lf::DequantPlane;

/// Number of colour channels a `kVarDCT` frame always has (X, Y, B).
pub const NUM_CHANNELS: usize = 3;

/// I.5.3's `(1 << 16)` numerator, matching I.2.1's LF numerator.
const HF_NUMERATOR: f32 = 65536.0;

/// I.5.3's per-channel quantization-matrix scale base.
const QM_SCALE_BASE: f32 = 0.8;

// ---------------------------------------------------------------------------
// Frame-sized f32 planes
// ---------------------------------------------------------------------------

/// Three frame-sized `f32` planes in raster order.
///
/// Carries `[X, Y, B]` between I.9 and L.2.2 and `[R, G, B]` after it; which
/// one it is at a given moment is the caller's business, and the type name
/// deliberately does not claim either — the transition happens exactly once,
/// in [`to_linear_srgb`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColourPlanes {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// The three planes, each `width * height` long.
    pub planes: [Vec<f32>; NUM_CHANNELS],
}

impl ColourPlanes {
    /// Allocates three zeroed planes, metering the allocation.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Core`] if the frame exceeds the allocation budget, or
    /// [`DecodeError::FieldOutOfRange`] if `width * height` overflows.
    pub fn zeros(width: u32, height: u32, guard: &mut AllocGuard) -> Result<Self> {
        let cells = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| DecodeError::out_of_range("frame area", "I.9", u64::from(width)))?;
        guard.charge(cells * 4 * NUM_CHANNELS as u64)?;
        let len = usize::try_from(cells)
            .map_err(|_| DecodeError::out_of_range("frame area", "I.9", cells))?;
        Ok(Self {
            width,
            height,
            planes: [vec![0.0; len], vec![0.0; len], vec![0.0; len]],
        })
    }

    /// The plane dimensions in the form the J.3/J.4 filters want.
    #[must_use]
    pub fn dims(&self) -> PlaneDims {
        PlaneDims::new(self.width as usize, self.height as usize)
    }

    /// Writes one sample, ignoring coordinates outside the frame.
    ///
    /// Out-of-frame writes are normal: a varblock at the right or bottom edge
    /// of the last group covers samples the frame does not have, and I.9
    /// reconstructs the whole varblock regardless.
    pub fn set(&mut self, channel: usize, x: u32, y: u32, value: f32) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = y as usize * self.width as usize + x as usize;
        if let Some(slot) = self.planes.get_mut(channel).and_then(|p| p.get_mut(idx)) {
            *slot = value;
        }
    }

    /// Reads one sample, or `0.0` outside the frame.
    #[must_use]
    pub fn get(&self, channel: usize, x: u32, y: u32) -> f32 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        let idx = y as usize * self.width as usize + x as usize;
        self.planes
            .get(channel)
            .and_then(|p| p.get(idx))
            .copied()
            .unwrap_or(0.0)
    }

    /// Borrows the three planes as slices, in `[X, Y, B]` order.
    #[must_use]
    pub fn as_slices(&self) -> [&[f32]; NUM_CHANNELS] {
        self.planes.each_ref().map(Vec::as_slice)
    }
}

/// A frame's extra channels as `f32` planes on the nominal `[0, 1]` scale.
///
/// One plane per `metadata.ec_info` entry, in index order, each the size of
/// the frame. Unlike [`ColourPlanes`] these never pass through Annex L: an
/// extra channel is not colour, so G.4.2's interpretation "according to
/// `metadata.ec_info[i].bit_depth`" is the whole of it. Samples are left
/// unclipped for the same reason the colour planes are.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExtraPlanes {
    /// Width in samples.
    pub width: u32,
    /// Height in samples.
    pub height: u32,
    /// One plane per extra channel, each `width * height` long.
    pub planes: Vec<Vec<f32>>,
}

impl ExtraPlanes {
    /// An image with no extra channels.
    #[must_use]
    pub const fn empty(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            planes: Vec::new(),
        }
    }

    /// Allocates `count` zeroed frame-sized planes, metering the allocation.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Core`] if the planes exceed the allocation budget, or
    /// [`DecodeError::FieldOutOfRange`] if `width * height` overflows.
    pub fn zeros(width: u32, height: u32, count: usize, guard: &mut AllocGuard) -> Result<Self> {
        let cells = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| DecodeError::out_of_range("frame area", "G.4.2", u64::from(width)))?;
        guard.charge(cells * 4 * count as u64)?;
        let len = usize::try_from(cells)
            .map_err(|_| DecodeError::out_of_range("frame area", "G.4.2", cells))?;
        Ok(Self {
            width,
            height,
            planes: vec![vec![0.0; len]; count],
        })
    }

    /// How many extra channels this holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.planes.len()
    }

    /// Whether the frame has no extra channels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    /// Writes one sample, ignoring coordinates outside the frame.
    pub fn set(&mut self, channel: usize, x: u32, y: u32, value: f32) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = y as usize * self.width as usize + x as usize;
        if let Some(slot) = self.planes.get_mut(channel).and_then(|p| p.get_mut(idx)) {
            *slot = value;
        }
    }

    /// Reads one sample, or `0.0` outside the frame or past the last channel.
    #[must_use]
    pub fn get(&self, channel: usize, x: u32, y: u32) -> f32 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        let idx = y as usize * self.width as usize + x as usize;
        self.planes
            .get(channel)
            .and_then(|p| p.get(idx))
            .copied()
            .unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------------
// I.5.3 — HF dequantization
// ---------------------------------------------------------------------------

/// The I.2.4 dequantization matrices of one frame, each built at most once.
///
/// [`DequantMatrices::for_transform`] evaluates the I.2.4 weights rules from
/// the parameter set on every call — for the DCT mode that is one `pow` per
/// matrix cell, plus two allocations — and I.5.3 needs a matrix for every
/// varblock and channel. Profiling a 6 MP decode put that rebuild at about a
/// fifth of the VarDCT CPU time. The matrices are a pure function of the
/// frame's `HfGlobal`, so this cache evaluates each `(index, channel)` slot
/// the first time a varblock asks for it and hands every later caller the
/// same matrix: the values are exactly those the uncached call would
/// produce, so the decoded samples are bit-identical.
///
/// Slots are [`OnceLock`]s so the render workers can share one cache by
/// reference. Two workers racing on an empty slot may both build it; the
/// builds are identical and one is kept. A failed build is not cached — the
/// error aborts the decode at the first varblock that hits it, as before.
///
/// Memory is bounded by the standard, not by the stream: 17 indices x 3
/// channels of at most the Table I.1 sizes, about 1.6 MB in the worst case
/// (see [`DequantMatrices::build_all`]), and typically a few KiB because
/// only the transform types the frame uses are ever built.
#[derive(Debug)]
pub struct DequantMatrixCache<'a> {
    matrices: &'a DequantMatrices,
    slots: [[OnceLock<DequantMatrix>; NUM_CHANNELS]; NUM_DEQUANT_MATRICES],
}

impl<'a> DequantMatrixCache<'a> {
    /// An empty cache over one frame's matrices.
    #[must_use]
    pub fn new(matrices: &'a DequantMatrices) -> Self {
        Self {
            matrices,
            slots: std::array::from_fn(|_| std::array::from_fn(|_| OnceLock::new())),
        }
    }

    /// The dequantization matrix `transform` uses in `channel` (Table I.4),
    /// built on first use.
    ///
    /// # Errors
    ///
    /// As [`DequantMatrices::for_transform`].
    pub fn for_transform(
        &self,
        transform: TransformType,
        channel: usize,
    ) -> Result<&DequantMatrix> {
        let index = transform.dequant_matrix_index();
        let Some(slot) = self.slots.get(index).and_then(|row| row.get(channel)) else {
            // Unreachable for a valid transform (index < 17) and channel
            // (< 3); let the matrices report it with their own citation.
            self.matrices.for_transform(transform, channel)?;
            return Err(DecodeError::out_of_range(
                "channel",
                "I.2.4",
                channel as u64,
            ));
        };
        if let Some(matrix) = slot.get() {
            return Ok(matrix);
        }
        let built = self.matrices.for_transform(transform, channel)?;
        Ok(slot.get_or_init(|| built))
    }
}

/// Everything I.5.3 needs that does not vary per varblock.
#[derive(Debug, Clone, Copy)]
pub struct HfDequantParams<'a> {
    /// I.2.4 dequantization matrices, from `HfGlobal`, cached per frame.
    pub matrices: &'a DequantMatrixCache<'a>,
    /// `oim.quant_bias[0..3]` (Table L.1), indexed by the I.1 channel
    /// numbering `0 = X, 1 = Y, 2 = B`.
    pub quant_bias: [f32; NUM_CHANNELS],
    /// `oim.quant_bias_numerator` (Table L.1).
    pub quant_bias_numerator: f32,
    /// `quantizer.global_scale` (I.2.1).
    pub global_scale: u32,
    /// `frame_header.x_qm_scale` (F.2).
    pub x_qm_scale: u32,
    /// `frame_header.b_qm_scale` (F.2).
    pub b_qm_scale: u32,
}

impl HfDequantParams<'_> {
    /// I.5.3's per-channel `pow(0.8, qm_scale - 2)` factor.
    ///
    /// The Y channel has no such factor, i.e. the multiplier is exactly 1.
    /// `qm_scale` is a `u(3)`, so the exponent is in `-2..=5` and the `powi`
    /// is exact enough to be reproducible; it is written as `powi` on an
    /// `i32` rather than `powf` so no platform `pow` is involved.
    #[must_use]
    pub fn qm_multiplier(&self, channel: usize) -> f32 {
        let scale = match channel {
            0 => self.x_qm_scale,
            2 => self.b_qm_scale,
            _ => return 1.0,
        };
        let exponent = i32::try_from(scale).unwrap_or(2) - 2;
        QM_SCALE_BASE.powi(exponent)
    }

    /// I.5.3's `Mul = (1 << 16) / (global_scale * HfMul)`.
    ///
    /// Both factors are at least 1 (`global_scale` is `1 + u(11)` or a Table
    /// I.2 literal, `HfMul` is `1 + mul` with `mul >= 0` enforced by G.2.4),
    /// so this never divides by zero. The product reaches `2^11 * 2^31` in the
    /// worst case, so it is formed in `f64` and narrowed once.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the single deliberate f64 -> f32 narrowing at the end of the \
                  multiplier computation, mirroring Quantizer::lf_multipliers"
    )]
    #[must_use]
    pub fn hf_multiplier(&self, hf_mul: u32) -> f32 {
        let denom = f64::from(self.global_scale) * f64::from(hf_mul);
        if denom <= 0.0 {
            return 0.0;
        }
        (f64::from(HF_NUMERATOR) / denom) as f32
    }

    /// I.5.3's bias adjustment of one quantized coefficient.
    ///
    /// ```text
    /// if (abs(quant) <= 1) quant *= oim.quant_bias[channel];
    /// else                 quant -= oim.quant_bias_numerator / quant;
    /// ```
    ///
    /// The test is on the quantized **integer**, and the arithmetic is `f32`
    /// like the rest of the sample pipeline. Note that the `<= 1` branch
    /// covers `quant == 0` and maps it to `0` under any bias, so an all-zero
    /// varblock dequantizes to zero whatever the bundle says.
    #[must_use]
    pub fn bias_adjust(&self, quant: i32, channel: usize) -> f32 {
        let q = quant as f32;
        if quant.abs() <= 1 {
            q * self.quant_bias.get(channel).copied().unwrap_or(1.0)
        } else {
            q - self.quant_bias_numerator / q
        }
    }
}

/// Half-width of the per-worker precomputed [`HfDequantParams::bias_adjust`]
/// lookup table (`quant` in `-BIAS_LUT_RADIUS..=BIAS_LUT_RADIUS`).
const BIAS_LUT_RADIUS: i32 = 32;
const BIAS_LUT_LEN: usize = (BIAS_LUT_RADIUS as usize) * 2 + 1;

/// Cache key identifying the frame-constant fields of [`HfDequantParams`] that
/// govern `qm_multiplier` and `bias_adjust`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DequantCacheKey {
    x_qm_scale: u32,
    b_qm_scale: u32,
    quant_bias_bits: [u32; NUM_CHANNELS],
    quant_bias_num_bits: u32,
}

impl DequantCacheKey {
    fn from_params(params: &HfDequantParams<'_>) -> Self {
        Self {
            x_qm_scale: params.x_qm_scale,
            b_qm_scale: params.b_qm_scale,
            quant_bias_bits: [
                params.quant_bias[0].to_bits(),
                params.quant_bias[1].to_bits(),
                params.quant_bias[2].to_bits(),
            ],
            quant_bias_num_bits: params.quant_bias_numerator.to_bits(),
        }
    }
}

/// Reusable per-worker scratch for zero-allocation varblock rendering
/// (I.5.3, I.6, I.8, I.9).
#[derive(Debug)]
pub struct VarblockRenderScratch {
    coeffs: [CoeffMatrix; NUM_CHANNELS],
    samples: [SampleBlock; NUM_CHANNELS],
    idct_scratch: Vec<f32>,
    lf_rect: Vec<f32>,
    llf_out: Vec<f32>,
    llf_scratch: Vec<f32>,
    dequant_key: Option<DequantCacheKey>,
    qm_mul: [f32; NUM_CHANNELS],
    bias_lut: [[f32; BIAS_LUT_LEN]; NUM_CHANNELS],
}

impl Default for VarblockRenderScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl VarblockRenderScratch {
    /// Creates an empty scratch set whose backing buffers grow once on first
    /// use and are reused across every varblock the worker renders.
    #[must_use]
    pub fn new() -> Self {
        Self {
            coeffs: [
                CoeffMatrix::zeros(0, 0),
                CoeffMatrix::zeros(0, 0),
                CoeffMatrix::zeros(0, 0),
            ],
            samples: [
                SampleBlock::zeros(0, 0),
                SampleBlock::zeros(0, 0),
                SampleBlock::zeros(0, 0),
            ],
            idct_scratch: Vec::new(),
            lf_rect: Vec::new(),
            llf_out: Vec::new(),
            llf_scratch: Vec::new(),
            dequant_key: None,
            qm_mul: [1.0; NUM_CHANNELS],
            bias_lut: [[0.0; BIAS_LUT_LEN]; NUM_CHANNELS],
        }
    }

    #[inline(always)]
    fn refresh_dequant_cache(&mut self, params: &HfDequantParams<'_>) {
        let key = DequantCacheKey::from_params(params);
        if self.dequant_key == Some(key) {
            return;
        }
        for (c, (qm, lut)) in self
            .qm_mul
            .iter_mut()
            .zip(self.bias_lut.iter_mut())
            .enumerate()
        {
            *qm = params.qm_multiplier(c);
            for (idx, slot) in lut.iter_mut().enumerate() {
                let q = i32::try_from(idx).unwrap_or(0) - BIAS_LUT_RADIUS;
                *slot = params.bias_adjust(q, c);
            }
        }
        self.dequant_key = Some(key);
    }

    /// The rendered sample blocks from the last [`render_varblock_into`] call.
    #[must_use]
    pub const fn samples(&self) -> &[SampleBlock; NUM_CHANNELS] {
        &self.samples
    }

    /// One channel's rendered sample block from the last
    /// [`render_varblock_channel_into`] or [`render_varblock_into`] call.
    #[must_use]
    pub fn sample(&self, channel: usize) -> Option<&SampleBlock> {
        self.samples.get(channel)
    }

    /// Refreshes the cached frame-constant dequantization tables (`qm_mul` and
    /// `bias_lut`) and returns `(qm_mul, bias_lut)` for fused single-pass HF
    /// decoding.
    #[inline(always)]
    pub(crate) fn refresh_and_get_dequant(
        &mut self,
        params: &HfDequantParams<'_>,
    ) -> ([f32; NUM_CHANNELS], &[[f32; BIAS_LUT_LEN]; NUM_CHANNELS]) {
        self.refresh_dequant_cache(params);
        (self.qm_mul, &self.bias_lut)
    }

    /// Evaluates [`HfDequantParams::bias_adjust`] via the precomputed table for
    /// small quantized integers (`|q| <= 32`), falling back to `bias_adjust`.
    #[inline(always)]
    pub(crate) fn bias_adjust_with_lut(
        lut: &[f32; BIAS_LUT_LEN],
        params: &HfDequantParams<'_>,
        q: i32,
        channel: usize,
    ) -> f32 {
        if (-BIAS_LUT_RADIUS..=BIAS_LUT_RADIUS).contains(&q) {
            let idx = (q + BIAS_LUT_RADIUS).cast_unsigned() as usize;
            lut.get(idx).copied().unwrap_or(0.0)
        } else {
            params.bias_adjust(q, channel)
        }
    }

    /// Mutable access to channel `channel`'s coefficient matrix for fused
    /// single-pass HF decoding directly into `scratch.coeffs[channel]`.
    #[inline(always)]
    pub(crate) fn coeff_matrix_mut(&mut self, channel: usize) -> Option<&mut CoeffMatrix> {
        self.coeffs.get_mut(channel)
    }

    /// Completes I.6 (HF CfL), I.8 (LLF write), and I.9 (IDCT) on coefficients
    /// already dequantized directly into `self.coeffs`.
    ///
    /// For any channel with `has_hf[c] == false`, the caller skipped resetting
    /// `self.coeffs[c]`; this method either fills `self.samples[c]` directly via
    /// the bit-identical DC-only 8x8 shortcut, overwrites `self.coeffs[c]`
    /// directly from CfL (`0.0 + k * d_y`), or resets it on demand before I.8/I.9.
    #[inline(always)]
    pub(crate) fn finish_dequantized_varblock(
        &mut self,
        transform: TransformType,
        has_hf: [bool; NUM_CHANNELS],
        cfl_factors: (f32, f32),
        lf: [&DequantPlane; NUM_CHANNELS],
        bx: u32,
        by: u32,
    ) {
        let (k_x, k_b) = cfl_factors;
        let (coeff_rows, coeff_cols) = (transform.coeff_rows(), transform.coeff_cols());
        let x_cfl = (has_hf[1] && k_x != 0.0) || !k_x.is_finite();
        let b_cfl = (has_hf[1] && k_b != 0.0) || !k_b.is_finite();

        if x_cfl || b_cfl {
            let [c0, c1, c2] = &mut self.coeffs;
            if !has_hf[1] {
                c1.reset(coeff_rows, coeff_cols);
            }
            let y_slice = c1.as_slice();
            if x_cfl {
                if has_hf[0] {
                    for (x_slot, &d_y) in c0.as_mut_slice().iter_mut().zip(y_slice.iter()) {
                        *x_slot += k_x * d_y;
                    }
                } else {
                    c0.set_shape_dirty(coeff_rows, coeff_cols);
                    for (x_slot, &d_y) in c0.as_mut_slice().iter_mut().zip(y_slice.iter()) {
                        *x_slot = 0.0f32 + k_x * d_y;
                    }
                }
            }
            if b_cfl {
                if has_hf[2] {
                    for (b_slot, &d_y) in c2.as_mut_slice().iter_mut().zip(y_slice.iter()) {
                        *b_slot += k_b * d_y;
                    }
                } else {
                    c2.set_shape_dirty(coeff_rows, coeff_cols);
                    for (b_slot, &d_y) in c2.as_mut_slice().iter_mut().zip(y_slice.iter()) {
                        *b_slot = 0.0f32 + k_b * d_y;
                    }
                }
            }
        }

        let is_dct8x8 = transform == TransformType::Dct8x8;
        let ch_has_ac = [has_hf[0] || x_cfl, has_hf[1], has_hf[2] || b_cfl];
        for c in 0..NUM_CHANNELS {
            let Some(plane) = lf.get(c).copied() else {
                continue;
            };
            let Some(out) = self.samples.get_mut(c) else {
                continue;
            };
            if !ch_has_ac.get(c).copied().unwrap_or(true) {
                if is_dct8x8 {
                    let dc = plane.get(bx, by);
                    if dc.is_finite() && (dc != 0.0 || !dc.is_sign_negative()) {
                        out.fill_rect(8, 8, jpxl_core::dct::idct_8x8_dc_only_sample(dc));
                        continue;
                    }
                }
                if let Some(coeff) = self.coeffs.get_mut(c) {
                    coeff.reset(coeff_rows, coeff_cols);
                }
            }
            if let Some(coeff) = self.coeffs.get_mut(c) {
                write_llf_into(
                    coeff,
                    transform,
                    plane,
                    bx,
                    by,
                    &mut self.lf_rect,
                    &mut self.llf_out,
                    &mut self.llf_scratch,
                );
                transform.samples_from_coefficients_into(coeff, out, &mut self.idct_scratch);
            }
        }
    }
}

/// Allocation-free I.5.3 dequantization into a reusable [`CoeffMatrix`].
///
/// # Errors
///
/// As [`dequantize_hf_block`].
pub fn dequantize_hf_block_into(
    transform: TransformType,
    channel: usize,
    quant: QuantCoeffSlice<'_>,
    hf_mul: u32,
    params: &HfDequantParams<'_>,
    out: &mut CoeffMatrix,
) -> Result<()> {
    let (rows, cols) = (transform.coeff_rows(), transform.coeff_cols());
    if quant.rows() != rows || quant.cols() != cols {
        return Err(DecodeError::out_of_range(
            "quantized block shape",
            "I.5.3",
            quant.rows() as u64,
        ));
    }
    let matrix = params.matrices.for_transform(transform, channel)?;
    if matrix.rows() != rows || matrix.cols() != cols {
        return Err(DecodeError::out_of_range(
            "dequantization matrix shape",
            "I.2.4",
            matrix.rows() as u64,
        ));
    }

    // Mul and the qm factor are constant over the varblock; only the matrix
    // entry varies per coefficient.
    let scale = params.hf_multiplier(hf_mul) * params.qm_multiplier(channel);

    out.reset(rows, cols);
    if !quant.has_nonzero() {
        return Ok(());
    }
    let q_slice = quant.as_slice();
    let m_slice = matrix.as_slice();
    let o_slice = out.as_mut_slice();
    for ((&q, &m), dst) in q_slice.iter().zip(m_slice.iter()).zip(o_slice.iter_mut()) {
        if q == 0 {
            // `out.reset` already wrote `+0.0`, which matches
            // `bias_adjust(0) * scale * m == 0.0` for every non-negative
            // finite scale and dequantization weight.
            continue;
        }
        let adjusted = params.bias_adjust(q, channel);
        *dst = adjusted * scale * m;
    }
    Ok(())
}

/// Cached sibling of [`dequantize_hf_block_into`] using precomputed per-channel
/// `qm_mul` and small-integer `bias_lut` (bit-identical to `bias_adjust`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors dequantize_hf_block_into plus cached qm_mul and bias_lut"
)]
fn dequantize_hf_block_cached(
    transform: TransformType,
    channel: usize,
    quant: QuantCoeffSlice<'_>,
    hf_mul_f32: f32,
    qm_mul: f32,
    bias_lut: &[f32; BIAS_LUT_LEN],
    params: &HfDequantParams<'_>,
    out: &mut CoeffMatrix,
) -> Result<()> {
    let (rows, cols) = (transform.coeff_rows(), transform.coeff_cols());
    if quant.rows() != rows || quant.cols() != cols {
        return Err(DecodeError::out_of_range(
            "quantized block shape",
            "I.5.3",
            quant.rows() as u64,
        ));
    }
    let matrix = params.matrices.for_transform(transform, channel)?;
    if matrix.rows() != rows || matrix.cols() != cols {
        return Err(DecodeError::out_of_range(
            "dequantization matrix shape",
            "I.2.4",
            matrix.rows() as u64,
        ));
    }

    out.reset(rows, cols);
    if !quant.has_nonzero() {
        return Ok(());
    }

    let scale = hf_mul_f32 * qm_mul;
    let q_slice = quant.as_slice();
    let m_slice = matrix.as_slice();
    let o_slice = out.as_mut_slice();
    for ((&q, &m), dst) in q_slice.iter().zip(m_slice.iter()).zip(o_slice.iter_mut()) {
        if q == 0 {
            continue;
        }
        let adjusted = if (-BIAS_LUT_RADIUS..=BIAS_LUT_RADIUS).contains(&q) {
            let idx = (q + BIAS_LUT_RADIUS).cast_unsigned() as usize;
            bias_lut.get(idx).copied().unwrap_or(0.0)
        } else {
            params.bias_adjust(q, channel)
        };
        *dst = adjusted * scale * m;
    }
    Ok(())
}

/// I.5.3: dequantizes one varblock's coefficients in one channel.
///
/// The LLF cells (`k < num_blocks` in natural order, i.e. the top-left
/// `bheight/8 x bwidth/8` sub-rectangle) are dequantized along with the rest
/// and then overwritten by I.8; 8C never writes them, so what they hold here
/// is `bias_adjust(0) == 0` scaled by the matrix, which is exactly zero.
///
/// # Errors
///
/// [`DecodeError::Unsupported`] if the transform's dequantization matrix is a
/// RAW one that was never supplied; [`DecodeError::FieldOutOfRange`] if the
/// quantized block's shape does not match its transform.
pub fn dequantize_hf_block(
    transform: TransformType,
    channel: usize,
    quant: &QuantCoeffBlock,
    hf_mul: u32,
    params: &HfDequantParams<'_>,
) -> Result<CoeffMatrix> {
    let mut out = CoeffMatrix::zeros(0, 0);
    dequantize_hf_block_into(
        transform,
        channel,
        quant.as_slice_view(),
        hf_mul,
        params,
        &mut out,
    )?;
    Ok(out)
}

/// I.6 for HF coefficients: `X = dX + kX*Y`, `B = dB + kB*Y`, in place over
/// three same-shaped coefficient matrices.
///
/// Applied to every cell including the LLF sub-rectangle. That is harmless and
/// deliberate: I.8 overwrites those cells immediately afterwards from the LF
/// image, which has already had its own (frame-wide) CfL applied by I.5.2.
pub fn apply_hf_cfl(coeffs: &mut [CoeffMatrix; NUM_CHANNELS], k_x: f32, k_b: f32) {
    let [c0, c1, c2] = coeffs;
    for ((x_slot, &d_y), b_slot) in c0
        .as_mut_slice()
        .iter_mut()
        .zip(c1.as_slice().iter())
        .zip(c2.as_mut_slice().iter_mut())
    {
        let (v_x, _, v_b) = cfl::apply(*x_slot, d_y, *b_slot, k_x, k_b);
        *x_slot = v_x;
        *b_slot = v_b;
    }
}

/// Allocation-free I.8 LLF write into `coeff`, using caller-supplied scratch
/// buffers and a direct 1x1 fast path for 8x8-footprint transforms.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors write_llf plus three reusable scratch vectors"
)]
pub fn write_llf_into(
    coeff: &mut CoeffMatrix,
    transform: TransformType,
    lf: &DequantPlane,
    bx: u32,
    by: u32,
    lf_rect: &mut Vec<f32>,
    llf_out: &mut Vec<f32>,
    llf_scratch: &mut Vec<f32>,
) {
    let (block_rows, block_cols) = transform.block_dims();
    if !transform.llf_is_transformed() || (block_rows == 1 && block_cols == 1) {
        coeff.set(0, 0, lf.get(bx, by));
        return;
    }
    let n = block_rows * block_cols;
    if lf_rect.len() != n {
        lf_rect.resize(n, 0.0);
    }
    let bx_u = bx as usize;
    let by_u = by as usize;
    let lf_w = lf.width as usize;
    let lf_h = lf.height as usize;
    if bx_u + block_cols <= lf_w && by_u + block_rows <= lf_h {
        for dy in 0..block_rows {
            let src_off = (by_u + dy) * lf_w + bx_u;
            let dst_off = dy * block_cols;
            if let (Some(src), Some(dst)) = (
                lf.samples.get(src_off..src_off + block_cols),
                lf_rect.get_mut(dst_off..dst_off + block_cols),
            ) {
                dst.copy_from_slice(src);
            }
        }
    } else {
        for dy in 0..block_rows {
            let row_y = by.saturating_add(narrow(dy));
            for dx in 0..block_cols {
                if let Some(slot) = lf_rect.get_mut(dy * block_cols + dx) {
                    *slot = lf.get(bx.saturating_add(narrow(dx)), row_y);
                }
            }
        }
    }
    if llf_out.len() < n {
        llf_out.resize(n, 0.0);
    }
    if llf_scratch.len() < n {
        llf_scratch.resize(n, 0.0);
    }
    if let (Some(lo), Some(ls)) = (llf_out.get_mut(..n), llf_scratch.get_mut(..n)) {
        llf_from_lf_into(lf_rect.as_slice(), block_cols, block_rows, lo, ls);
        let cy = block_rows.min(block_cols);
        let cx = block_rows.max(block_cols);
        coeff.write_llf_slice(lo, cy, cx);
    }
}

/// I.8: overwrites the LLF sub-rectangle of `coeff` from the dequantized LF
/// plane of the varblock's LF group.
///
/// `(bx, by)` is the varblock's top-left 8x8 block, LF-group-relative — the
/// same coordinate `LfQuant` and `Sharpness` are indexed by.
pub fn write_llf(
    coeff: &mut CoeffMatrix,
    transform: TransformType,
    lf: &DequantPlane,
    bx: u32,
    by: u32,
) {
    let mut lf_rect = Vec::new();
    let mut llf_out = Vec::new();
    let mut llf_scratch = Vec::new();
    write_llf_into(
        coeff,
        transform,
        lf,
        bx,
        by,
        &mut lf_rect,
        &mut llf_out,
        &mut llf_scratch,
    );
}

/// A small block-grid count as `u32`, saturating rather than wrapping.
///
/// Every caller passes a Table I.1 varblock extent (at most 32), so the
/// saturation is unreachable; it exists so no `as` cast appears on a
/// coordinate path.
fn narrow(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Allocation-free sibling of [`render_varblock`]: runs I.5.3, I.6 (HF), I.8
/// and I.9 into `scratch.samples` reusing all intermediate buffers.
///
/// # Errors
///
/// As [`dequantize_hf_block`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors render_varblock plus the reusable per-worker scratch"
)]
pub fn render_varblock_into(
    transform: TransformType,
    quant: [QuantCoeffSlice<'_>; NUM_CHANNELS],
    hf_mul: u32,
    params: &HfDequantParams<'_>,
    cfl_factors: (f32, f32),
    lf: [&DequantPlane; NUM_CHANNELS],
    bx: u32,
    by: u32,
    scratch: &mut VarblockRenderScratch,
) -> Result<()> {
    scratch.refresh_dequant_cache(params);
    let hf_mul_f32 = params.hf_multiplier(hf_mul);
    dequantize_hf_block_cached(
        transform,
        0,
        quant[0],
        hf_mul_f32,
        scratch.qm_mul[0],
        &scratch.bias_lut[0],
        params,
        &mut scratch.coeffs[0],
    )?;
    dequantize_hf_block_cached(
        transform,
        1,
        quant[1],
        hf_mul_f32,
        scratch.qm_mul[1],
        &scratch.bias_lut[1],
        params,
        &mut scratch.coeffs[1],
    )?;
    dequantize_hf_block_cached(
        transform,
        2,
        quant[2],
        hf_mul_f32,
        scratch.qm_mul[2],
        &scratch.bias_lut[2],
        params,
        &mut scratch.coeffs[2],
    )?;

    let (k_x, k_b) = cfl_factors;
    if quant[1].has_nonzero() || !k_x.is_finite() || !k_b.is_finite() {
        apply_hf_cfl(&mut scratch.coeffs, k_x, k_b);
    }

    for (coeff, plane) in scratch.coeffs.iter_mut().zip(lf) {
        write_llf_into(
            coeff,
            transform,
            plane,
            bx,
            by,
            &mut scratch.lf_rect,
            &mut scratch.llf_out,
            &mut scratch.llf_scratch,
        );
    }

    for (coeff, out) in scratch.coeffs.iter().zip(scratch.samples.iter_mut()) {
        transform.samples_from_coefficients_into(coeff, out, &mut scratch.idct_scratch);
    }
    Ok(())
}

/// One varblock, from quantized coefficients to samples in all three channels.
///
/// Runs I.5.3, I.6 (HF), I.8 and I.9 in that order. `lf` are the three
/// dequantized LF planes of the varblock's LF group (I.5.2's output, already
/// CfL-corrected and smoothed), `(bx, by)` the varblock's LF-group-relative
/// block position, and `(k_x, k_b)` the HF chroma-from-luma factors of the
/// 64x64 tile containing it.
///
/// # Errors
///
/// As [`dequantize_hf_block`].
#[expect(
    clippy::too_many_arguments,
    reason = "I.5.3, I.6, I.8 and I.9 each contribute their own inputs and all \
              four run over one varblock; a bundle struct would only move the \
              list out of the clause order it deliberately follows"
)]
pub fn render_varblock(
    transform: TransformType,
    quant: [&QuantCoeffBlock; NUM_CHANNELS],
    hf_mul: u32,
    params: &HfDequantParams<'_>,
    cfl_factors: (f32, f32),
    lf: [&DequantPlane; NUM_CHANNELS],
    bx: u32,
    by: u32,
) -> Result<[SampleBlock; NUM_CHANNELS]> {
    let mut scratch = VarblockRenderScratch::new();
    render_varblock_into(
        transform,
        [
            quant[0].as_slice_view(),
            quant[1].as_slice_view(),
            quant[2].as_slice_view(),
        ],
        hf_mul,
        params,
        cfl_factors,
        lf,
        bx,
        by,
        &mut scratch,
    )?;
    Ok(scratch.samples)
}

/// Allocation-free sibling of [`render_varblock_channel`], writing into
/// `scratch.samples[channel]`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors render_varblock_channel plus reusable per-worker scratch"
)]
pub fn render_varblock_channel_into(
    transform: TransformType,
    channel: usize,
    quant: QuantCoeffSlice<'_>,
    hf_mul: u32,
    params: &HfDequantParams<'_>,
    lf: &DequantPlane,
    lf_bx: u32,
    lf_by: u32,
    scratch: &mut VarblockRenderScratch,
) -> Result<()> {
    let Some(coeff) = scratch.coeffs.get_mut(channel) else {
        return Err(DecodeError::out_of_range(
            "channel",
            "I.5.3",
            channel as u64,
        ));
    };
    dequantize_hf_block_into(transform, channel, quant, hf_mul, params, coeff)?;
    write_llf_into(
        coeff,
        transform,
        lf,
        lf_bx,
        lf_by,
        &mut scratch.lf_rect,
        &mut scratch.llf_out,
        &mut scratch.llf_scratch,
    );
    if let (Some(coeff), Some(out)) = (
        scratch.coeffs.get(channel),
        scratch.samples.get_mut(channel),
    ) {
        transform.samples_from_coefficients_into(coeff, out, &mut scratch.idct_scratch);
    }
    Ok(())
}

/// Renders one channel of a varblock without chroma-from-luma (for subsampled
/// `do_YCbCr` frames, where I.6 is skipped and each channel reads its own
/// subsampled LF grid coordinates `(lf_bx, lf_by)`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors render_varblock for a single subsampled channel"
)]
pub fn render_varblock_channel(
    transform: TransformType,
    channel: usize,
    quant: &QuantCoeffBlock,
    hf_mul: u32,
    params: &HfDequantParams<'_>,
    lf: &DequantPlane,
    lf_bx: u32,
    lf_by: u32,
) -> Result<SampleBlock> {
    let mut scratch = VarblockRenderScratch::new();
    render_varblock_channel_into(
        transform,
        channel,
        quant.as_slice_view(),
        hf_mul,
        params,
        lf,
        lf_bx,
        lf_by,
        &mut scratch,
    )?;
    Ok(scratch
        .samples
        .into_iter()
        .nth(channel)
        .unwrap_or_else(|| SampleBlock::zeros(0, 0)))
}

// ---------------------------------------------------------------------------
// J — restoration filters
// ---------------------------------------------------------------------------

/// The per-8x8-block sigma planes J.4.3 needs, over the whole frame.
///
/// `sigma` is indexed by the frame's 8x8-block grid and holds the value J.4.3
/// computes from `mul` and `Sharpness` at that block; `varblock_sigma` holds,
/// for the same block, the sigma of the varblock covering it — that is what
/// the `< 0.3` skip test reads under
/// [`EPF_SKIP_IS_PER_VARBLOCK`](crate::frame::epf::EPF_SKIP_IS_PER_VARBLOCK).
#[derive(Debug, Clone, PartialEq)]
pub struct SigmaPlanes {
    /// Blocks per row of the frame's 8x8 grid.
    pub blocks_x: usize,
    /// Rows of blocks.
    pub blocks_y: usize,
    /// Per-block sigma.
    pub sigma: Vec<f32>,
    /// Per-block sigma of the covering varblock.
    pub varblock_sigma: Vec<f32>,
}

impl SigmaPlanes {
    /// Allocates a zeroed field for a frame's 8x8-block grid.
    ///
    /// The grid is the one [`crate::frame::epf::block_grid`] derives, so that
    /// [`SigmaField`] accepts it without a reshape.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Core`] if the field exceeds the allocation budget.
    pub fn zeros(width: u32, height: u32, guard: &mut AllocGuard) -> Result<Self> {
        let dims = PlaneDims::new(width as usize, height as usize);
        let (blocks_x, blocks_y) = crate::frame::epf::block_grid(dims);
        let cells = blocks_x
            .checked_mul(blocks_y)
            .ok_or_else(|| DecodeError::out_of_range("block grid", "J.4.3", u64::from(width)))?;
        guard.charge(cells as u64 * 8)?;
        Ok(Self {
            blocks_x,
            blocks_y,
            sigma: vec![0.0; cells],
            varblock_sigma: vec![0.0; cells],
        })
    }

    /// Sets both sigma values at one frame-relative 8x8 block.
    pub fn set(&mut self, bx: usize, by: usize, sigma: f32, varblock_sigma: f32) {
        if bx >= self.blocks_x || by >= self.blocks_y {
            return;
        }
        let idx = by * self.blocks_x + bx;
        if let Some(slot) = self.sigma.get_mut(idx) {
            *slot = sigma;
        }
        if let Some(slot) = self.varblock_sigma.get_mut(idx) {
            *slot = varblock_sigma;
        }
    }

    /// Borrows the two planes as the [`SigmaField`] the filter takes.
    ///
    /// # Errors
    ///
    /// [`DecodeError::Frame`] if the two planes disagree with the grid, which
    /// only a bug in this module could cause.
    pub fn field(&self) -> Result<SigmaField<'_>> {
        Ok(SigmaField::new(&self.sigma, self.blocks_x, self.blocks_y)?
            .with_varblock_sigma(&self.varblock_sigma)?)
    }
}

/// J.4.3's sigma for one varblock: `mul * epf_quant_mul * epf_sharp_lut[s]`.
///
/// `mul` is I.5.3's `Mul` for the varblock, which is why this takes the
/// dequantization parameters rather than a bare number — the two clauses have
/// to agree on the same value, and computing it twice from different inputs is
/// how they would silently drift apart.
///
/// # Errors
///
/// [`DecodeError::Frame`] if `sharpness` is outside `epf_sharp_lut`.
pub fn varblock_epf_sigma(
    params: &HfDequantParams<'_>,
    hf_mul: u32,
    sharpness: u32,
    filter: &RestorationFilter,
) -> Result<f32> {
    Ok(vardct_sigma(
        params.hf_multiplier(hf_mul),
        sharpness,
        &filter.epf,
    )?)
}

/// Applies J.3 gaborish and J.4 EPF to the XYB planes, honouring the frame's
/// enable flags.
///
/// Both filters are no-ops when their flag is off (`!gab`, `epf_iters == 0`),
/// which is what makes the filters-off fixtures a clean test of I.5–I.9.
///
/// # Errors
///
/// [`DecodeError::Frame`] if a gaborish kernel is degenerate or a plane length
/// disagrees with the frame dimensions.
pub fn apply_restoration(
    planes: &mut ColourPlanes,
    filter: &RestorationFilter,
    sigma: &SigmaPlanes,
) -> Result<()> {
    if !filter.gab && filter.epf.iters == 0 {
        return Ok(());
    }
    let dims = planes.dims();
    // Reuse a single ping-pong scratch buffer across Gaborish and all EPF
    // steps instead of cloning the full frame on EPF entry and re-allocating
    // per step.
    let mut scratch = [
        vec![0.0f32; dims.len()],
        vec![0.0f32; dims.len()],
        vec![0.0f32; dims.len()],
    ];

    if filter.gab {
        for (c, (dst, src)) in scratch.iter_mut().zip(&planes.planes).enumerate() {
            let w1 = filter.gab_weights.weight1.get(c).copied().unwrap_or(0.0);
            let w2 = filter.gab_weights.weight2.get(c).copied().unwrap_or(0.0);
            let kernel = GaborKernel::new(w1, w2)?;
            gaborish_into(src, dst, dims, &kernel)?;
        }
        std::mem::swap(&mut planes.planes, &mut scratch);
    }

    if filter.epf.iters > 0 {
        let field = sigma.field()?;
        epf_in_place(&mut planes.planes, &mut scratch, dims, &filter.epf, &field)?;
    }

    Ok(())
}

/// K.3.2: blends the patch dictionary onto the frame's planes.
///
/// Runs after Annex J and before Annex L, on the same XYB planes — see the
/// [`patches`](crate::frame::patches) module documentation for the two places
/// the standard pins that position.
///
/// `extra` carries the frame's extra channels on the `[0, 1]` scale of G.4.2's
/// last paragraph; they are blended too, and they are also where the alpha of
/// an alpha-using mode is read from.
///
/// # The per-channel-group loop
///
/// K.3.2 iterates `c` over `[0, num_extra]`, where `c == 0` means all three
/// colour channels together and `c > 0` means extra channel `c - 1`. Each `c`
/// has its own mode, alpha channel and clamp flag, so a patch can (and
/// `patches`/`patches_lossless` do) replace the colour and alpha-blend the
/// alpha, or vice versa.
///
/// # Which alpha
///
/// See [`PATCH_ALPHA_IS_THE_PATCHS_OWN`](crate::vardct::render::PATCH_ALPHA_IS_THE_PATCHS_OWN).
///
/// # Errors
///
/// [`DecodeError::Unsupported`] for an alpha-using blend mode on an image with
/// no extra channel to read alpha from; [`DecodeError::FieldOutOfRange`] for a
/// patch naming an unwritten reference slot.
pub fn apply_patches(
    planes: &mut ColourPlanes,
    extra: &mut ExtraPlanes,
    dictionary: &PatchDictionary,
    references: &[Option<ReferenceFrame>],
) -> Result<()> {
    if dictionary.patches.is_empty() {
        return Ok(());
    }

    for patch in &dictionary.patches {
        let slot = usize::try_from(patch.reference).unwrap_or(usize::MAX);
        let reference = references
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                DecodeError::out_of_range(
                    "patch reference slot",
                    "K.3.1",
                    u64::from(patch.reference),
                )
            })?;

        for position in &patch.positions {
            for (group, rule) in position.blending.iter().enumerate() {
                if rule.mode == PatchBlendMode::None {
                    continue;
                }
                let alpha_index = usize::try_from(rule.alpha_channel).unwrap_or(usize::MAX);
                if rule.mode.uses_alpha() && alpha_index >= extra.len() {
                    return Err(DecodeError::Unsupported {
                        feature: "an alpha-blending patch mode without an alpha channel",
                        clause: "18181-1 K.3.2",
                    });
                }

                for iy in 0..patch.height {
                    for ix in 0..patch.width {
                        // K.3.1 already proved (x, y) + (width, height) is
                        // inside the frame, so no clipping is needed here; the
                        // plane types still ignore an out-of-frame write,
                        // which keeps a future caller honest rather than
                        // silently corrupting.
                        let (dx, dy) = (position.x + ix, position.y + iy);
                        let (sx, sy) = (patch.x0 + ix, patch.y0 + iy);
                        let alpha = if rule.mode.uses_alpha() {
                            let a = if PATCH_ALPHA_IS_THE_PATCHS_OWN {
                                reference.get_extra(alpha_index, sx, sy)
                            } else {
                                extra.get(alpha_index, dx, dy)
                            };
                            // K.3.2: "If clamp is true, alpha values are
                            // clamped to the interval [0, 1] before blending."
                            if rule.clamp { a.clamp(0.0, 1.0) } else { a }
                        } else {
                            0.0
                        };

                        if group == 0 {
                            for c in 0..NUM_CHANNELS {
                                let new_sample = reference.get(c, sx, sy);
                                let old_sample = planes.get(c, dx, dy);
                                planes.set(
                                    c,
                                    dx,
                                    dy,
                                    patch_blend(rule.mode, old_sample, new_sample, alpha),
                                );
                            }
                        } else {
                            let c = group - 1;
                            let new_sample = reference.get_extra(c, sx, sy);
                            let old_sample = extra.get(c, dx, dy);
                            extra.set(
                                c,
                                dx,
                                dy,
                                patch_blend(rule.mode, old_sample, new_sample, alpha),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// K.4.2: renders centripetal Catmull-Rom splines onto the frame's XYB planes
/// via pixel-by-pixel addition, after [`apply_patches`] and before [`apply_noise`].
pub fn apply_splines(
    planes: &mut ColourPlanes,
    splines: &jpxl_core::splines::SplinesBundle,
    lf_chan_corr: &crate::vardct::quantizer::LfChannelCorrelation,
) -> Result<()> {
    if splines.is_empty() {
        return Ok(());
    }
    jpxl_core::splines::apply_splines_xyb(
        &mut planes.planes,
        planes.width,
        planes.height,
        splines,
        lf_chan_corr.base_correlation_x,
        lf_chan_corr.base_correlation_b,
    )?;
    Ok(())
}

/// K.5.2: synthesizes and modulates in film-grain-style noise onto the
/// frame's XYB planes.
///
/// Runs after [`apply_patches`] and before [`to_linear_srgb`] — K.1 lists
/// noise last of the three image features, still ahead of Annex L. See
/// [`crate::frame::noise`] for the generator itself and the pipeline-position
/// / group-grid notes.
///
/// # Errors
///
/// [`DecodeError::Unsupported`] if `frame_header.upsampling != 1` — nothing
/// available exercises noise combined with K.2 upsampling, and this decoder
/// refuses rather than guesses which grid K.5.2's "group" means in that case.
/// [`DecodeError::Core`] if the noise channels exceed the allocation budget.
pub fn apply_noise(
    planes: &mut ColourPlanes,
    params: &crate::frame::noise::NoiseParams,
    geometry: &crate::frame::FrameGeometry,
    lf_chan_corr: &crate::vardct::quantizer::LfChannelCorrelation,
    seed0: u64,
    guard: &mut AllocGuard,
) -> Result<()> {
    if geometry.upsampling() != 1 {
        return Err(unsupported(
            "noise synthesis combined with frame upsampling",
            "18181-1 K.5",
        ));
    }
    let dims = planes.dims();
    guard.charge(dims.len() as u64 * 4 * 3)?;
    let channels =
        crate::frame::noise::synthesize_noise_channels(dims, seed0, geometry.num_groups(), |i| {
            geometry.group_rect(i)
        })
        .ok_or_else(|| unsupported("a noise group index past the grid", "18181-1 G.2"))?;

    let base_correlation_x = lf_chan_corr.base_correlation_x;
    let base_correlation_b = lf_chan_corr.base_correlation_b;

    let [r_channel, g_channel, b_channel] = &channels;
    let channel_at = |channel: &[f32], idx: usize| channel.get(idx).copied().unwrap_or(0.0);

    for y in 0..planes.height {
        for x in 0..planes.width {
            let idx = y as usize * planes.width as usize + x as usize;
            let x_sample = planes.get(0, x, y);
            let y_sample = planes.get(1, x, y);
            let b_sample = planes.get(2, x, y);

            // "AR, AG, AB denote the corresponding sample from each of the
            // preceding pseudorandom channels ... further scaled by
            // multiplication with 0.22."
            let a_r = channel_at(r_channel, idx) * 0.22;
            let a_g = channel_at(g_channel, idx) * 0.22;
            let a_b = channel_at(b_channel, idx) * 0.22;

            let (s_r, s_g) = crate::frame::noise::noise_strength(&params.lut, x_sample, y_sample);

            let n_r = (1.0 / 128.0) * a_r * s_r + (127.0 / 128.0) * a_b * s_r;
            let n_g = (1.0 / 128.0) * a_g * s_g + (127.0 / 128.0) * a_b * s_g;

            planes.set(
                0,
                x,
                y,
                x_sample + base_correlation_x * (n_r + n_g) + n_r - n_g,
            );
            planes.set(1, x, y, y_sample + n_r + n_g);
            planes.set(2, x, y, b_sample + base_correlation_b * (n_r + n_g));
        }
    }
    Ok(())
}

/// **Flip point — whose alpha K.3.2 blends with.**
///
/// Table K.1's alpha modes say "the alpha channel is the extra channel with
/// index `k = patch[i].blending[j].alpha_channel[c]`" and stop there: the
/// clause never says whether that channel is read from the *patch* (the
/// reference frame) or from the *canvas* (the frame being drawn on). Table
/// F.7's `kBlend`, which K.1 defers to, is a frame-blending rule where alpha
/// unambiguously belongs to the frame being composited — i.e. to the new
/// sample.
///
/// * `true` (shipped): alpha comes from the reference frame, at the patch's
///   own `(x0 + ix, y0 + iy)`. A patch then carries its own opacity, which is
///   the only reading under which a patch dictionary can express an
///   antialiased glyph over arbitrary background — the use K.3 exists for.
///   It also makes `kBlendAbove` on the colour group agree with what the
///   *same position's* alpha-channel rule writes into the alpha plane.
/// * `false`: alpha comes from the canvas at the blit position.
///
/// **Unexercised.** `patches`'s 654 positions blend the colour group with
/// `kAdd` and the alpha group with `kNone`, and no other available stream uses
/// a Table K.1 row above 3 at all, so nothing discriminates the two readings.
/// See `docs/experiments/2026-08-04-vardct-extra-channels-and-frame-blending.md`
/// §4.
pub const PATCH_ALPHA_IS_THE_PATCHS_OWN: bool = true;

/// Applies `f` to every sample of the three planes, in place.
///
/// Elementwise maps commute with banding: each band is an independent slice
/// range, so the threaded run is bit-identical to the serial one. Ragged
/// planes (lengths disagreeing) take the serial path — [`OpsinInverse`]'s
/// converter tolerates them, `chunks_mut` alignment does not assume them.
pub(crate) fn map_planes<F>(planes: &mut ColourPlanes, f: F)
where
    F: Fn(f32) -> f32 + Send + Sync + Copy,
{
    map_planes_with_workers(
        planes,
        f,
        crate::parallel::worker_count(
            planes.planes.iter().map(Vec::len).sum(),
            crate::parallel::MIN_MAP_SAMPLES_PER_WORKER,
        ),
    );
}

/// [`map_planes`] with an explicit worker count.
///
/// `1` runs the serial loop inline; anything larger bands the samples. The
/// parameter exists so tests can prove worker-count independence; callers
/// want [`map_planes`].
pub(crate) fn map_planes_with_workers<F>(planes: &mut ColourPlanes, f: F, workers: usize)
where
    F: Fn(f32) -> f32 + Send + Sync + Copy,
{
    let serial = |planes: &mut ColourPlanes| {
        for plane in &mut planes.planes {
            for v in plane.iter_mut() {
                *v = f(*v);
            }
        }
    };
    let first_len = planes.planes.first().map_or(0, Vec::len);
    if !planes.planes.iter().all(|p| p.len() == first_len) {
        serial(planes);
        return;
    }
    let sample_bands = crate::parallel::bands(first_len, workers);
    let band_len = sample_bands.first().map_or(0, |band| band.len());
    if sample_bands.len() <= 1 || band_len == 0 {
        serial(planes);
        return;
    }
    std::thread::scope(|scope| {
        let [chunks0, chunks1, chunks2] = planes.planes.each_mut().map(|p| p.chunks_mut(band_len));
        debug_assert_eq!(
            chunks0.len(),
            sample_bands.len(),
            "bands tile the planes exactly (see parallel::bands_match_chunks_mut)"
        );
        for ((band0, band1), band2) in chunks0.zip(chunks1).zip(chunks2) {
            scope.spawn(move || {
                for v in band0
                    .iter_mut()
                    .chain(band1.iter_mut())
                    .chain(band2.iter_mut())
                {
                    *v = f(*v);
                }
            });
        }
    });
}

/// Applies a slice-level in-place transform `f` to every band of all three
/// planes (used for AVX2-accelerated `linear_to_srgb_slice` /
/// `linear_to_rec709_slice`).
pub(crate) fn map_plane_slices<F>(planes: &mut ColourPlanes, f: F)
where
    F: Fn(&mut [f32]) + Send + Sync + Copy,
{
    let workers = crate::parallel::worker_count(
        planes.planes.iter().map(Vec::len).sum(),
        crate::parallel::MIN_MAP_SAMPLES_PER_WORKER,
    );
    let first_len = planes.planes.first().map_or(0, Vec::len);
    if !planes.planes.iter().all(|p| p.len() == first_len) {
        for plane in &mut planes.planes {
            f(plane);
        }
        return;
    }
    let sample_bands = crate::parallel::bands(first_len, workers);
    let band_len = sample_bands.first().map_or(0, |band| band.len());
    if sample_bands.len() <= 1 || band_len == 0 {
        for plane in &mut planes.planes {
            f(plane);
        }
        return;
    }
    std::thread::scope(|scope| {
        let [chunks0, chunks1, chunks2] = planes.planes.each_mut().map(|p| p.chunks_mut(band_len));
        debug_assert_eq!(
            chunks0.len(),
            sample_bands.len(),
            "bands tile the planes exactly (see parallel::bands_match_chunks_mut)"
        );
        for ((band0, band1), band2) in chunks0.zip(chunks1).zip(chunks2) {
            scope.spawn(move || {
                f(band0);
                f(band1);
                f(band2);
            });
        }
    });
}

/// Applies a 3x3 chromaticity conversion matrix to the three colour planes in
/// place, banded across worker threads.
pub(crate) fn apply_3x3_matrix_colour_planes(planes: &mut ColourPlanes, matrix: &[[f32; 3]; 3]) {
    let workers = crate::parallel::worker_count(
        planes.planes.iter().map(Vec::len).sum(),
        crate::parallel::MIN_MAP_SAMPLES_PER_WORKER,
    );
    let first_len = planes.planes.first().map_or(0, Vec::len);
    if !planes.planes.iter().all(|p| p.len() == first_len) {
        let [r, g, b] = &mut planes.planes;
        jpxl_core::color::apply_3x3_matrix_planes(matrix, r, g, b);
        return;
    }
    let sample_bands = crate::parallel::bands(first_len, workers);
    let band_len = sample_bands.first().map_or(0, |band| band.len());
    if sample_bands.len() <= 1 || band_len == 0 {
        let [r, g, b] = &mut planes.planes;
        jpxl_core::color::apply_3x3_matrix_planes(matrix, r, g, b);
        return;
    }
    std::thread::scope(|scope| {
        let [chunks0, chunks1, chunks2] = planes.planes.each_mut().map(|p| p.chunks_mut(band_len));
        debug_assert_eq!(
            chunks0.len(),
            sample_bands.len(),
            "bands tile the planes exactly (see parallel::bands_match_chunks_mut)"
        );
        for ((band0, band1), band2) in chunks0.zip(chunks1).zip(chunks2) {
            scope.spawn(move || {
                jpxl_core::color::apply_3x3_matrix_planes(matrix, band0, band1, band2);
            });
        }
    });
}

/// L.2.2: converts the frame's XYB planes to linear sRGB in place.
///
/// Banded over worker threads like [`map_planes`]: the conversion is strictly
/// per-sample, so bands are independent and the threaded run is bit-identical
/// to the serial one.
pub fn to_linear_srgb(planes: &mut ColourPlanes, opsin: &OpsinInverse) {
    to_linear_srgb_with_workers(
        planes,
        opsin,
        crate::parallel::worker_count(
            planes.planes.iter().map(Vec::len).sum(),
            crate::parallel::MIN_MAP_SAMPLES_PER_WORKER,
        ),
    );
}

/// [`to_linear_srgb`] with an explicit worker count.
///
/// `1` runs the serial conversion inline; anything larger bands the samples.
/// The parameter exists so tests can prove worker-count independence; callers
/// want [`to_linear_srgb`].
pub(crate) fn to_linear_srgb_with_workers(
    planes: &mut ColourPlanes,
    opsin: &OpsinInverse,
    workers: usize,
) {
    let first_len = planes.planes.first().map_or(0, Vec::len);
    if !planes.planes.iter().all(|p| p.len() == first_len) {
        let [x, y, b] = &mut planes.planes;
        opsin.convert_planes(x, y, b);
        return;
    }
    let sample_bands = crate::parallel::bands(first_len, workers);
    let band_len = sample_bands.first().map_or(0, |band| band.len());
    if sample_bands.len() <= 1 || band_len == 0 {
        let [x, y, b] = &mut planes.planes;
        opsin.convert_planes(x, y, b);
        return;
    }
    std::thread::scope(|scope| {
        let [chunks0, chunks1, chunks2] = planes.planes.each_mut().map(|p| p.chunks_mut(band_len));
        debug_assert_eq!(
            chunks0.len(),
            sample_bands.len(),
            "bands tile the planes exactly (see parallel::bands_match_chunks_mut)"
        );
        for ((band0, band1), band2) in chunks0.zip(chunks1).zip(chunks2) {
            scope.spawn(move || {
                opsin.convert_planes(band0, band1, band2);
            });
        }
    });
}

/// L.3: converts the frame's Y'CbCr planes to R'G'B' in place.
///
/// "For every pixel position, the values `(Cb, Y, Cr)` are replaced by
/// `(R, G, B)`" — channel 0 is Cb, channel 1 is Y, channel 2 is Cr, the same
/// luma-in-the-middle convention `LfQuant`/L.2.2 use for X/Y/B (see
/// `xyb_from_modular`'s doc). Unlike [`to_linear_srgb`] this produces the
/// *final* display samples directly: Y'CbCr is already gamma-encoded video
/// convention, so there is no linear-light intermediate and no transfer
/// function to apply afterwards — the caller must skip
/// `apply_transfer_function` for a `do_YCbCr` frame.
pub fn ycbcr_to_rgb(planes: &mut ColourPlanes) {
    /// L.3's `128.0 / 255` additive term, common to all three channels.
    const HALF: f32 = 128.0 / 255.0;
    let [cb_r, y_g, cr_b] = &mut planes.planes;
    for ((cb_slot, y_slot), cr_slot) in cb_r.iter_mut().zip(y_g.iter_mut()).zip(cr_b.iter_mut()) {
        let (cb, y, cr) = (*cb_slot, *y_slot, *cr_slot);
        *cb_slot = y + HALF + 1.402 * cr;
        *y_slot = y + HALF - 0.344_136 * cb - 0.714_136 * cr;
        *cr_slot = y + HALF + 1.772 * cb;
    }
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::unwrap_used,
    reason = "tests index fixed-size structures they just built; a panic here \
              is a failing test"
)]
mod tests {
    use super::*;
    use jpxl_core::limits::Limits;

    fn params<'a>(matrices: &'a DequantMatrixCache<'a>) -> HfDequantParams<'a> {
        HfDequantParams {
            matrices,
            quant_bias: [0.5, 0.25, 0.125],
            quant_bias_numerator: 0.145,
            global_scale: 4096,
            x_qm_scale: 3,
            b_qm_scale: 2,
        }
    }

    #[test]
    fn qm_multiplier_is_one_for_y_and_a_power_of_zero_point_eight_otherwise() {
        // Proves I.5.3's per-channel factor is applied to X and B only, with
        // the exponent offset by 2 (so the default b_qm_scale == 2 is a no-op
        // and the default x_qm_scale == 3 multiplies by exactly 0.8).
        let m = DequantMatrices::all_default().unwrap();
        let c = DequantMatrixCache::new(&m);
        let p = params(&c);
        assert_eq!(p.qm_multiplier(1), 1.0);
        assert!((p.qm_multiplier(0) - 0.8).abs() < 1e-7);
        assert_eq!(p.qm_multiplier(2), 1.0);

        let p = HfDequantParams {
            x_qm_scale: 0,
            b_qm_scale: 5,
            ..p
        };
        assert!((p.qm_multiplier(0) - 1.0 / 0.64).abs() < 1e-6);
        assert!((p.qm_multiplier(2) - 0.8f32.powi(3)).abs() < 1e-7);
    }

    #[test]
    fn hf_multiplier_matches_the_hand_computed_formula() {
        // Mul = 65536 / (global_scale * HfMul), hand-computed.
        let m = DequantMatrices::all_default().unwrap();
        let c = DequantMatrixCache::new(&m);
        let p = params(&c);
        assert!((p.hf_multiplier(1) - 65536.0 / 4096.0).abs() < 1e-6);
        assert!((p.hf_multiplier(16) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bias_adjust_follows_the_two_printed_branches() {
        // The branch boundary is on the quantized integer: |q| <= 1 scales,
        // |q| > 1 subtracts the reciprocal term. Both are checked at the
        // boundary itself, which is where a `<` / `<=` slip would show.
        let m = DequantMatrices::all_default().unwrap();
        let c = DequantMatrixCache::new(&m);
        let p = params(&c);

        assert_eq!(p.bias_adjust(0, 0), 0.0);
        assert!((p.bias_adjust(1, 0) - 0.5).abs() < 1e-7);
        assert!((p.bias_adjust(-1, 1) + 0.25).abs() < 1e-7);
        // |q| == 2 takes the other branch: 2 - 0.145/2.
        assert!((p.bias_adjust(2, 0) - (2.0 - 0.145 / 2.0)).abs() < 1e-6);
        assert!((p.bias_adjust(-2, 2) - (-2.0 + 0.145 / 2.0)).abs() < 1e-6);
    }

    #[test]
    fn an_all_zero_block_dequantizes_to_all_zeros() {
        // Proves the LLF cells 8C never writes contribute nothing before I.8
        // overwrites them, whatever the bias bundle says.
        let m = DequantMatrices::all_default().unwrap();
        let c = DequantMatrixCache::new(&m);
        let p = params(&c);
        for t in [
            TransformType::Dct8x8,
            TransformType::Dct16x8,
            TransformType::Afv0,
        ] {
            let q = QuantCoeffBlock::zeros(t);
            for c in 0..NUM_CHANNELS {
                let out = dequantize_hf_block(t, c, &q, 3, &p).unwrap();
                assert!(
                    out.as_slice().iter().all(|v| *v == 0.0),
                    "{t:?} channel {c}"
                );
            }
        }
    }

    #[test]
    fn dequantized_shape_is_the_transforms_landscape_coefficient_shape() {
        // The orientation trap: a DCT16x8's coefficients are 8 rows x 16
        // columns even though its samples are 16 rows x 8 columns.
        let m = DequantMatrices::all_default().unwrap();
        let c = DequantMatrixCache::new(&m);
        let p = params(&c);
        let t = TransformType::Dct16x8;
        let out = dequantize_hf_block(t, 1, &QuantCoeffBlock::zeros(t), 1, &p).unwrap();
        assert_eq!((out.rows(), out.cols()), (8, 16));
        assert_eq!((t.sample_rows(), t.sample_cols()), (16, 8));
    }

    #[test]
    fn hf_cfl_leaves_y_alone_and_shifts_x_and_b_by_multiples_of_y() {
        let t = TransformType::Dct8x8;
        let mut coeffs = [
            t.empty_coefficients(),
            t.empty_coefficients(),
            t.empty_coefficients(),
        ];
        coeffs[0].set(1, 0, 1.0);
        coeffs[1].set(1, 0, 4.0);
        coeffs[2].set(1, 0, -2.0);

        apply_hf_cfl(&mut coeffs, 0.5, -0.25);
        assert_eq!(coeffs[1].at(1, 0), 4.0, "Y is never modified");
        assert_eq!(coeffs[0].at(1, 0), 1.0 + 0.5 * 4.0);
        assert_eq!(coeffs[2].at(1, 0), -2.0 + -0.25 * 4.0);
    }

    #[test]
    fn a_flat_lf_and_no_hf_reconstructs_a_flat_varblock() {
        // The end-to-end identity for the whole render path: a varblock whose
        // HF coefficients are all zero and whose LF rectangle is a constant
        // must reconstruct as that same constant, for every transform type.
        // It proves the I.8 -> I.9 handoff (the LLF DC scaling, the DC-only
        // IDCT normalization, and the landscape/portrait flip) all at once.
        let m = DequantMatrices::all_default().unwrap();
        let c = DequantMatrixCache::new(&m);
        let p = params(&c);

        for t in TransformType::ALL {
            let (rows, cols) = t.block_dims();
            let lf = DequantPlane {
                width: cols as u32,
                height: rows as u32,
                samples: vec![0.375; rows * cols],
            };
            let q = QuantCoeffBlock::zeros(t);
            let blocks =
                render_varblock(t, [&q, &q, &q], 1, &p, (0.0, 0.0), [&lf, &lf, &lf], 0, 0).unwrap();
            for (c, block) in blocks.iter().enumerate() {
                assert_eq!(
                    (block.rows(), block.cols()),
                    (t.sample_rows(), t.sample_cols()),
                    "{t:?} channel {c}"
                );
                for (i, v) in block.as_slice().iter().enumerate() {
                    assert!(
                        (v - 0.375).abs() < 1e-4,
                        "{t:?} channel {c} sample {i} = {v}"
                    );
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // K.3.2 — patch rendering
    // ------------------------------------------------------------------

    fn one_slot(reference: ReferenceFrame) -> [Option<ReferenceFrame>; 4] {
        [Some(reference), None, None, None]
    }

    /// A 2x2 reference at the canvas origin whose three planes are constants.
    fn flat_reference(x: f32, y: f32, b: f32) -> ReferenceFrame {
        ReferenceFrame {
            origin_x: 0,
            origin_y: 0,
            width: 2,
            height: 2,
            planes: [vec![x; 4], vec![y; 4], vec![b; 4]],
            extra: Vec::new(),
        }
    }

    /// The same 2x2 reference with one constant extra channel.
    fn flat_reference_with_alpha(x: f32, y: f32, b: f32, alpha: f32) -> ReferenceFrame {
        ReferenceFrame {
            extra: vec![vec![alpha; 4]],
            ..flat_reference(x, y, b)
        }
    }

    /// A dictionary whose position carries one rule per channel group.
    fn dictionary_groups(rules: &[(PatchBlendMode, u32, bool)], at: (u32, u32)) -> PatchDictionary {
        PatchDictionary {
            patches: vec![crate::frame::patches::Patch {
                reference: 0,
                x0: 0,
                y0: 0,
                width: 2,
                height: 2,
                positions: vec![crate::frame::patches::PatchPosition {
                    x: at.0,
                    y: at.1,
                    blending: rules
                        .iter()
                        .map(
                            |&(mode, alpha_channel, clamp)| crate::frame::patches::PatchBlending {
                                mode,
                                alpha_channel,
                                clamp,
                            },
                        )
                        .collect(),
                }],
            }],
        }
    }

    /// No extra channels, for the tests that only exercise the colour group.
    fn no_extra() -> ExtraPlanes {
        ExtraPlanes::empty(0, 0)
    }

    fn dictionary(mode: PatchBlendMode, at: (u32, u32)) -> PatchDictionary {
        PatchDictionary {
            patches: vec![crate::frame::patches::Patch {
                reference: 0,
                x0: 0,
                y0: 0,
                width: 2,
                height: 2,
                positions: vec![crate::frame::patches::PatchPosition {
                    x: at.0,
                    y: at.1,
                    blending: vec![crate::frame::patches::PatchBlending {
                        mode,
                        alpha_channel: 0,
                        clamp: false,
                    }],
                }],
            }],
        }
    }

    #[test]
    fn map_planes_worker_count_never_changes_a_sample() {
        // Threading partitions samples; it must not move a single bit. A
        // ragged 130x70 fill exercises band edges against the serial run.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut input = ColourPlanes::zeros(130, 70, &mut guard).unwrap();
        for (c, plane) in input.planes.iter_mut().enumerate() {
            let channel = f32::from(u16::try_from(c).unwrap_or(0));
            for (i, v) in plane.iter_mut().enumerate() {
                let sample = f32::from(u16::try_from(i % 1000).unwrap_or(0));
                *v = sample / 1000.0 - 0.25 + channel * 0.1;
            }
        }
        let mut serial = input.clone();
        map_planes_with_workers(&mut serial, |v| v * 1.5 + 0.25, 1);
        for workers in [2, 3, 8, 64] {
            let mut threaded = input.clone();
            map_planes_with_workers(&mut threaded, |v| v * 1.5 + 0.25, workers);
            assert_eq!(threaded.planes, serial.planes, "workers {workers}");
        }
    }

    #[test]
    fn srgb_worker_count_never_changes_a_sample() {
        // Same proof for the L.2.2 conversion, through the real opsin path
        // (identity matrix, zero bias) with negative and out-of-range
        // inputs mixed in.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let opsin = OpsinInverse::new(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            255.0,
        );
        let mut input = ColourPlanes::zeros(130, 70, &mut guard).unwrap();
        for plane in input.planes.iter_mut() {
            for (i, v) in plane.iter_mut().enumerate() {
                let sample = f32::from(u16::try_from(i % 1000).unwrap_or(0));
                *v = sample / 1000.0 * 1.4 - 0.2;
            }
        }
        let mut serial = input.clone();
        to_linear_srgb_with_workers(&mut serial, &opsin, 1);
        for workers in [2, 3, 8, 64] {
            let mut threaded = input.clone();
            to_linear_srgb_with_workers(&mut threaded, &opsin, workers);
            for (c, (a, b)) in serial.planes.iter().zip(threaded.planes.iter()).enumerate() {
                assert_eq!(a.len(), b.len(), "workers {workers} channel {c}");
                for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "workers {workers} channel {c} sample {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_patch_lands_only_on_its_own_rectangle() {
        // The blit's bounds are the whole geometry of K.3.2: a patch that
        // leaked one row or column would still look plausible on a flat
        // canvas, so the assertion is per-sample over the entire plane.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(5, 4, &mut guard).unwrap();
        let refs = one_slot(flat_reference(0.5, 0.25, -0.125));

        apply_patches(
            &mut planes,
            &mut no_extra(),
            &dictionary(PatchBlendMode::Replace, (1, 2)),
            &refs,
        )
        .unwrap();

        for y in 0..4 {
            for x in 0..5 {
                let inside = (1..3).contains(&x) && (2..4).contains(&y);
                let want = if inside {
                    [0.5, 0.25, -0.125]
                } else {
                    [0.0; 3]
                };
                for (c, w) in want.into_iter().enumerate() {
                    assert_eq!(planes.get(c, x, y), w, "channel {c} at ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn the_patch_reads_its_own_origin_in_the_reference() {
        // patch.x0/y0 index the reference; position.x/y index the canvas.
        // Swapping the two pairs is invisible when both are zero, so the test
        // makes them different.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(4, 4, &mut guard).unwrap();

        // A 4x4 reference whose Y plane is its raster index.
        let reference = ReferenceFrame {
            origin_x: 0,
            origin_y: 0,
            width: 4,
            height: 4,
            planes: [
                vec![0.0; 16],
                (0..16).map(|i| i as f32).collect(),
                vec![0.0; 16],
            ],
            extra: Vec::new(),
        };
        let dict = PatchDictionary {
            patches: vec![crate::frame::patches::Patch {
                reference: 0,
                x0: 2,
                y0: 1,
                width: 2,
                height: 2,
                positions: vec![crate::frame::patches::PatchPosition {
                    x: 0,
                    y: 0,
                    blending: vec![crate::frame::patches::PatchBlending {
                        mode: PatchBlendMode::Replace,
                        alpha_channel: 0,
                        clamp: false,
                    }],
                }],
            }],
        };
        apply_patches(&mut planes, &mut no_extra(), &dict, &one_slot(reference)).unwrap();

        // Reference rows 1 and 2, columns 2 and 3: indices 6, 7, 10, 11.
        assert_eq!(planes.get(1, 0, 0), 6.0);
        assert_eq!(planes.get(1, 1, 0), 7.0);
        assert_eq!(planes.get(1, 0, 1), 10.0);
        assert_eq!(planes.get(1, 1, 1), 11.0);
    }

    #[test]
    fn every_alpha_free_blend_mode_reaches_the_canvas() {
        // kAdd is the mode real encoders emit (all 94 of bike_5's patches use
        // it), but the other three cost nothing to pin.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let refs = one_slot(flat_reference(0.5, 0.5, 0.5));

        for (mode, want) in [
            (PatchBlendMode::None, 0.25),
            (PatchBlendMode::Replace, 0.5),
            (PatchBlendMode::Add, 0.75),
            (PatchBlendMode::Mul, 0.125),
        ] {
            let mut planes = ColourPlanes::zeros(2, 2, &mut guard).unwrap();
            for plane in &mut planes.planes {
                plane.fill(0.25);
            }
            apply_patches(
                &mut planes,
                &mut no_extra(),
                &dictionary(mode, (0, 0)),
                &refs,
            )
            .unwrap();
            assert_eq!(planes.get(1, 0, 0), want, "{mode:?}");
        }
    }

    #[test]
    fn an_unwritten_reference_slot_is_rejected_not_ignored() {
        // A patch naming a slot no frame filled is a malformed stream; a
        // decoder that silently blitted zeros would produce plausible-looking
        // holes instead of an error.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(2, 2, &mut guard).unwrap();
        let empty: [Option<ReferenceFrame>; 4] = [None, None, None, None];
        assert!(
            apply_patches(
                &mut planes,
                &mut no_extra(),
                &dictionary(PatchBlendMode::Add, (0, 0)),
                &empty,
            )
            .is_err()
        );
    }

    #[test]
    fn alpha_modes_and_extra_channels_are_refused_not_guessed() {
        // These planes carry no alpha, so an alpha-blending mode has nothing
        // to read. Refusing is the difference between "not implemented" and
        // "wrong pixels".
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(2, 2, &mut guard).unwrap();
        let refs = one_slot(flat_reference(0.5, 0.5, 0.5));
        for mode in [
            PatchBlendMode::BlendAbove,
            PatchBlendMode::BlendBelow,
            PatchBlendMode::MulAddAbove,
            PatchBlendMode::MulAddBelow,
        ] {
            assert!(
                apply_patches(
                    &mut planes,
                    &mut no_extra(),
                    &dictionary(mode, (0, 0)),
                    &refs
                )
                .is_err(),
                "{mode:?}"
            );
        }
    }

    #[test]
    fn each_channel_group_follows_its_own_rule() {
        // K.3.2 iterates c over [0, num_extra]: c == 0 is all three colour
        // channels together, c > 0 is extra channel c - 1. This is the shape
        // the `patches` corpus case has -- kAdd on colour, kNone on alpha --
        // and a decoder that applied the colour rule to the extra channel
        // would overwrite the alpha plane with the patch's.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(2, 2, &mut guard).unwrap();
        for plane in &mut planes.planes {
            plane.fill(0.25);
        }
        let mut extra = ExtraPlanes::zeros(2, 2, 1, &mut guard).unwrap();
        extra.planes[0].fill(0.5);
        let refs = one_slot(flat_reference_with_alpha(0.5, 0.5, 0.5, 0.125));

        apply_patches(
            &mut planes,
            &mut extra,
            &dictionary_groups(
                &[
                    (PatchBlendMode::Add, 0, false),
                    (PatchBlendMode::None, 0, false),
                ],
                (0, 0),
            ),
            &refs,
        )
        .unwrap();

        assert_eq!(planes.get(1, 0, 0), 0.75, "colour took kAdd");
        assert_eq!(extra.get(0, 0, 0), 0.5, "kNone left the alpha plane alone");
    }

    #[test]
    fn an_extra_channel_group_blends_into_the_extra_plane() {
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(2, 2, &mut guard).unwrap();
        let mut extra = ExtraPlanes::zeros(2, 2, 1, &mut guard).unwrap();
        extra.planes[0].fill(0.25);
        let refs = one_slot(flat_reference_with_alpha(0.0, 0.0, 0.0, 0.5));

        apply_patches(
            &mut planes,
            &mut extra,
            &dictionary_groups(
                &[
                    (PatchBlendMode::None, 0, false),
                    (PatchBlendMode::Replace, 0, false),
                ],
                (0, 0),
            ),
            &refs,
        )
        .unwrap();

        assert_eq!(extra.get(0, 0, 0), 0.5, "the patch's own extra channel");
        assert_eq!(planes.get(1, 0, 0), 0.0, "kNone left the colour alone");
    }

    #[test]
    fn an_alpha_mode_reads_the_alpha_the_flip_point_names() {
        // With PATCH_ALPHA_IS_THE_PATCHS_OWN the alpha comes from the
        // reference frame, so kBlendAbove at alpha 0.5 lands halfway between
        // the canvas and the patch regardless of the canvas's own alpha.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(2, 2, &mut guard).unwrap();
        for plane in &mut planes.planes {
            plane.fill(0.25);
        }
        let mut extra = ExtraPlanes::zeros(2, 2, 1, &mut guard).unwrap();
        extra.planes[0].fill(1.0);
        let refs = one_slot(flat_reference_with_alpha(0.75, 0.75, 0.75, 0.5));

        apply_patches(
            &mut planes,
            &mut extra,
            &dictionary_groups(
                &[
                    (PatchBlendMode::BlendAbove, 0, false),
                    (PatchBlendMode::None, 0, false),
                ],
                (0, 0),
            ),
            &refs,
        )
        .unwrap();

        let want = if PATCH_ALPHA_IS_THE_PATCHS_OWN {
            // alpha 0.5 from the reference: 0.25 + 0.5 * (0.75 - 0.25).
            0.5
        } else {
            // alpha 1.0 from the canvas: the patch wins outright.
            0.75
        };
        assert_eq!(planes.get(1, 0, 0), want);
    }

    #[test]
    fn a_clamped_alpha_is_clamped_before_blending() {
        // K.3.2: "If clamp is true, alpha values are clamped to the interval
        // [0, 1] before blending." An alpha of 2.0 would otherwise overshoot
        // past the patch sample.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut extra = ExtraPlanes::zeros(2, 2, 1, &mut guard).unwrap();
        let refs = one_slot(flat_reference_with_alpha(1.0, 1.0, 1.0, 2.0));

        for (clamp, want) in [(true, 1.0f32), (false, 1.75)] {
            let mut planes = ColourPlanes::zeros(2, 2, &mut guard).unwrap();
            for plane in &mut planes.planes {
                plane.fill(0.25);
            }
            apply_patches(
                &mut planes,
                &mut extra,
                &dictionary_groups(
                    &[
                        (PatchBlendMode::BlendAbove, 0, clamp),
                        (PatchBlendMode::None, 0, false),
                    ],
                    (0, 0),
                ),
                &refs,
            )
            .unwrap();
            assert_eq!(planes.get(1, 0, 0), want, "clamp = {clamp}");
        }
    }

    #[test]
    fn an_empty_dictionary_is_a_no_op() {
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(3, 3, &mut guard).unwrap();
        for plane in &mut planes.planes {
            plane.fill(0.5);
        }
        let before = planes.clone();
        let empty: [Option<ReferenceFrame>; 4] = [None, None, None, None];
        apply_patches(
            &mut planes,
            &mut no_extra(),
            &PatchDictionary::default(),
            &empty,
        )
        .unwrap();
        assert_eq!(planes, before);
    }

    #[test]
    fn restoration_is_the_identity_when_both_filters_are_off() {
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let mut planes = ColourPlanes::zeros(17, 9, &mut guard).unwrap();
        for (i, v) in planes.planes[1].iter_mut().enumerate() {
            *v = i as f32 / 100.0;
        }
        let before = planes.clone();

        let filter = RestorationFilter {
            gab: false,
            epf: crate::frame::EpfParams {
                iters: 0,
                ..crate::frame::EpfParams::default()
            },
            ..RestorationFilter::default()
        };
        let sigma = SigmaPlanes::zeros(17, 9, &mut guard).unwrap();
        apply_restoration(&mut planes, &filter, &sigma).unwrap();
        assert_eq!(planes, before);
    }

    #[test]
    fn sigma_planes_cover_the_frames_block_grid() {
        // A frame whose dimensions are not multiples of 8 still has a block
        // for the partial edge; the filter would reject a mismatched grid.
        let limits = Limits::default();
        let mut guard = AllocGuard::new(&limits);
        let planes = ColourPlanes::zeros(17, 9, &mut guard).unwrap();
        let sigma = SigmaPlanes::zeros(17, 9, &mut guard).unwrap();
        assert_eq!((sigma.blocks_x, sigma.blocks_y), (3, 2));
        assert_eq!(
            crate::frame::epf::block_grid(planes.dims()),
            (sigma.blocks_x, sigma.blocks_y)
        );
        sigma.field().unwrap();
    }
}
