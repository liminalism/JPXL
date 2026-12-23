//! Quantization against the exact decoder function (`Encoder-plan1.md` §7.3).
//!
//! An encoder that quantizes by dividing and rounding is guessing. The
//! decoder's reconstruction is a specific, non-linear, per-channel function of
//! the stored integer — I.5.2 for LF, I.5.3 for HF, with L.2.1's `quant_bias`
//! bending the small values — and the only way to know which integer is best is
//! to evaluate that function. So [`HfQuantizer::choose`] builds the candidate
//! integers arithmetically and then **scores them through the reconstruction**,
//! keeping the one whose reconstructed value is closest to the target.
//!
//! # The reconstruction, restated
//!
//! For a coefficient at cell `(x, y)` of channel `c` in a varblock with
//! `HfMul`:
//!
//! ```text
//! adj   = |q| <= 1 ? q * quant_bias[c] : q - quant_bias_numerator / q   (I.5.3)
//! Mul   = (1 << 16) / (global_scale * HfMul)                            (I.5.3)
//! qm    = pow(0.8, x_qm_scale - 2)   for X, ...b_qm_scale... for B      (I.5.3)
//! d     = adj * Mul * qm * dequant_matrix[c](x, y)                      (I.2.4)
//! ```
//!
//! and for an LF sample:
//!
//! ```text
//! mDC   = (1 << 16) * m_lf_unscaled[c] / (global_scale * quant_lf)      (I.2.1)
//! d     = mDC * q / (1 << extra_precision)                              (I.5.2)
//! ```
//!
//! The LF branch is linear and its inverse is exact; the HF branch is not, and
//! that is the whole reason this module exists rather than a division.
//!
//! # Chroma from luma is not optional
//!
//! I.6 runs on **every** dequantized coefficient, and its default parameters
//! are not neutral: `base_correlation_b` is `1.0`, so a decoder reconstructs
//! `B = dB + 1.0 * dY` whatever this encoder intends. The signalled factors
//! `XFromY`, `BFromY`, `x_factor_lf` and `b_factor_lf` are the *searchable*
//! part. Slice 15 estimates them, but the rule is unchanged: the resulting
//! whole `kB` still has to be subtracted on the way in, from the
//! **reconstructed** `dY`, not from source Y. Getting this wrong does not
//! produce a subtle error: it doubles the blue-yellow axis.
//!
//! `base_correlation_x` is `0.0`, so `kX` really is neutral and X passes
//! through.

use jpxl_core::dequant::{DequantMatrices, DequantMatrix};
use jpxl_core::varblock::TransformType;

use crate::error::{PolicyError, Result};

/// Number of coefficient channels.
pub const NUM_CHANNELS: usize = 3;

/// Cells in a DCT8x8 coefficient array.
pub const DCT8X8_CELLS: usize = 64;

/// I.5.3's `(1 << 16)` numerator, shared by the LF and HF multipliers.
const QUANT_NUMERATOR: f64 = 65536.0;

/// G.1.2's `/ 128`, applied to `m_x_lf`, `m_y_lf` and `m_b_lf`.
const LF_WEIGHT_SCALE: f64 = 128.0;

/// The G.1.2 default LF dequantization weights, before the `/ 128`.
const DEFAULT_LF_WEIGHTS: [f32; NUM_CHANNELS] = [1.0 / 32.0, 1.0 / 4.0, 1.0 / 2.0];

/// I.2.3's `base_correlation_x` default: chroma-from-luma leaves X alone.
const BASE_CORRELATION_X: f32 = 0.0;

/// I.2.3's `base_correlation_b` default: the decoder adds a whole `dY` to `dB`.
const BASE_CORRELATION_B: f32 = 1.0;

/// The largest magnitude a quantized coefficient may reach.
///
/// Not a clause limit — G.2.4 stores the coefficient as a modular sample, so
/// any `i32` is representable — but a working bound. A target that needs more
/// than this means the quantizer was handed a scale it cannot serve, and a
/// silent clamp there would show up as a saturated block nobody can explain.
const MAX_QUANT: i32 = 1 << 20;

/// Widest vector [`HfQuantizer::choose_run`] pads a short final chunk to.
#[cfg(feature = "simd")]
const MAX_RUN_LANES: usize = 8;

/// Per-channel constants of the vector nearest-rule kernel, splatted once per
/// run (see [`HfQuantizer::choose_run`]).
#[cfg(feature = "simd")]
struct LaneConstants<V> {
    bias: V,
    numerator: V,
    one: V,
    zero: V,
    inf: V,
    all_set: V,
    legal_bound: V,
    half_magnitude: V,
    sign_bit: V,
}

/// The run kernel compiled for AVX2, selected at run time by
/// [`HfQuantizer::choose_run`] through [`jpxl_core::cpu::has_avx2`].
///
/// Same generic kernel over [`jpxl_core::simd::avx2::F32x8`] — same
/// operations, same order — so bit-identical to the `wide` and scalar paths;
/// only the register width differs. The lane type's contract lives with the
/// type in `jpxl-core`; this module only adds the target-feature entry point.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2 {
    use super::HfQuantizer;
    use crate::error::Result;

    /// [`HfQuantizer::choose_run`]'s kernel over AVX2 lanes.
    ///
    /// Safe to call only when the host supports AVX2 (see
    /// [`jpxl_core::cpu::has_avx2`]); that is the whole contract, and it is
    /// why a call site must be `unsafe`.
    #[target_feature(enable = "avx2")]
    pub(super) fn choose_run_avx2(
        quantizer: &HfQuantizer,
        channel: usize,
        first_cell: usize,
        targets: &[f32],
        q_out: &mut [i32],
        recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        quantizer.choose_run_lanes::<jpxl_core::simd::avx2::F32x8>(
            channel, first_cell, targets, q_out, recon_out,
        )
    }

    /// [`HfQuantizer::choose_cells`]'s kernel over AVX2 lanes; same contract
    /// as [`choose_run_avx2`].
    #[target_feature(enable = "avx2")]
    pub(super) fn choose_cells_avx2(
        quantizer: &HfQuantizer,
        channel: usize,
        targets: &[f32],
        cells: &[usize],
        q_out: &mut [i32],
        recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        quantizer.choose_cells_lanes::<jpxl_core::simd::avx2::F32x8>(
            channel, targets, cells, q_out, recon_out,
        )
    }
}

/// I.5.2's LF quantizer: linear, and exactly invertible.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LfQuantizer {
    m_dc: [f32; NUM_CHANNELS],
    extra_precision: u8,
}

impl LfQuantizer {
    /// Builds the quantizer for a frame's `global_scale` and `quant_lf`, with
    /// the G.1.2 default channel weights.
    #[must_use]
    pub fn new(global_scale: u32, quant_lf: u32, extra_precision: u8) -> Self {
        Self::with_weights(global_scale, quant_lf, extra_precision, DEFAULT_LF_WEIGHTS)
    }

    /// Builds the quantizer for a frame's `global_scale`, `quant_lf`, and
    /// explicit G.1.2 `channel_dequant` weights `[m_x_lf, m_y_lf, m_b_lf]`
    /// (before the G.1.2 `/ 128` scale).
    #[must_use]
    pub fn with_weights(
        global_scale: u32,
        quant_lf: u32,
        extra_precision: u8,
        weights: [f32; NUM_CHANNELS],
    ) -> Self {
        let denom = f64::from(global_scale) * f64::from(quant_lf);
        let m_dc = core::array::from_fn(|c| {
            let w = f64::from(weights.get(c).copied().unwrap_or(0.0)) / LF_WEIGHT_SCALE;
            #[allow(
                clippy::cast_possible_truncation,
                reason = "the single deliberate f64 -> f32 narrowing, mirroring \
                          the decoder's own lf_multipliers"
            )]
            if denom > 0.0 {
                (QUANT_NUMERATOR * w / denom) as f32
            } else {
                0.0
            }
        });
        Self {
            m_dc,
            extra_precision,
        }
    }

    /// I.5.2's `d = mDC * q / (1 << extra_precision)`.
    #[must_use]
    pub fn reconstruct(&self, q: i32, channel: usize) -> f32 {
        let m = self.m_dc.get(channel).copied().unwrap_or(0.0);
        #[allow(
            clippy::cast_precision_loss,
            reason = "|q| stays far inside f32's exact integer range; MAX_QUANT \
                      is 2^20"
        )]
        let q = q as f32;
        m * q / (1u32 << self.extra_precision) as f32
    }

    /// The integer whose reconstruction is nearest `target`.
    ///
    /// # Errors
    ///
    /// [`PolicyError::Unsupported`] if the quantizer is degenerate or the
    /// target needs an integer outside [`MAX_QUANT`].
    pub fn quantize(&self, target: f32, channel: usize) -> Result<i32> {
        let m = self.m_dc.get(channel).copied().unwrap_or(0.0);
        if !(m.is_finite() && m > 0.0) {
            return Err(PolicyError::Unsupported {
                what: "a degenerate LF dequantization multiplier",
            });
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "extra_precision is at most 3, so the shift is exact"
        )]
        let scaled = target * (1u32 << self.extra_precision) as f32 / m;
        clamp_round(scaled)
    }
}

/// I.5.3's HF quantizer for one transform type, over all three channels.
#[derive(Debug, Clone)]
pub struct HfQuantizer {
    quant_bias: [f32; NUM_CHANNELS],
    quant_bias_numerator: f32,
    /// Flattened `Mul * qm * matrix[c](x,y)` in coefficient order, per channel.
    /// Phase-1: avoid matrix lookups and multiplies on every [`Self::choose`].
    steps: [Box<[f32]>; NUM_CHANNELS],
    /// `0.5 * quant_bias[c] * steps[c][cell]` — zero wins under the nearest-
    /// reconstruction + lower-magnitude tie rule when `|target| <=` this.
    zero_threshold: [Box<[f32]>; NUM_CHANNELS],
    /// Phase 7.0: per-`(channel, cell)` Lagrange weight for the rate-aware
    /// choice — exactly the coefficient `block_cost_bounded` multiplies squared
    /// coefficient error by, i.e. `lambda[channel] * side^2 * size_penalty *
    /// frequency_weight[cell]`.
    ///
    /// `None` is the shipped nearest-reconstruction rule, and the branch on it
    /// is what keeps that path bit-identical.
    ///
    /// Phase 7.1 also needs this weight for its trailing-truncation decision
    /// *without* changing how `choose` picks, so the table's presence and its
    /// use by `choose` are separate: see [`Self::rd_choose`].
    rd: Option<[Box<[f32]>; NUM_CHANNELS]>,
    /// Whether [`Self::choose`] itself minimises the rate-distortion cost.
    /// Phase 7.0's mode; off by default and off under Phase 7.1, which wants
    /// the weight but keeps the nearest per-coefficient rule.
    rd_choose: bool,
    /// What Phase 7.1's trailing-truncation pass charges for one interior
    /// zero token it would free (see [`crate::EncodeRequest::zero_token_bits`]).
    zero_token_bits: f32,
}

impl HfQuantizer {
    /// Builds the quantizer for one transform, `global_scale` and `HfMul`.
    ///
    /// `qm_scale` is `[x_qm_scale, y_qm_scale (unused), b_qm_scale]` as the
    /// frame header signals them; the Y channel has no such factor.
    ///
    /// # Errors
    ///
    /// [`PolicyError::Unsupported`] if the I.2.5 default matrices cannot be
    /// built, which would mean the shared table is broken.
    pub fn new(
        transform: TransformType,
        global_scale: u32,
        hf_mul: u32,
        x_qm_scale: u32,
        b_qm_scale: u32,
    ) -> Result<Self> {
        let defaults = DequantMatrices::all_default().map_err(|_| PolicyError::Unsupported {
            what: "the I.2.5 default dequantization matrices",
        })?;
        let matrices: [DequantMatrix; NUM_CHANNELS] = [
            defaults
                .for_transform(transform, 0)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a dequantization matrix for this transform",
                })?,
            defaults
                .for_transform(transform, 1)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a dequantization matrix for this transform",
                })?,
            defaults
                .for_transform(transform, 2)
                .map_err(|_| PolicyError::Unsupported {
                    what: "a dequantization matrix for this transform",
                })?,
        ];
        Self::new_with_matrices(
            transform,
            global_scale,
            hf_mul,
            x_qm_scale,
            b_qm_scale,
            &matrices,
        )
    }

    /// Builds one quantizer from matrices already derived for this transform.
    ///
    /// `HfQuantizers` crosses each transform with several `HfMul` lanes during
    /// adaptive quantization. The default matrix depends on the transform and
    /// channel, not on `HfMul`, so sharing this immutable array avoids
    /// rebuilding the same derived matrix for every lane without changing any
    /// floating-point operation in the step table.
    pub(crate) fn new_with_matrices(
        transform: TransformType,
        global_scale: u32,
        hf_mul: u32,
        x_qm_scale: u32,
        b_qm_scale: u32,
        matrices: &[DequantMatrix; NUM_CHANNELS],
    ) -> Result<Self> {
        let denom = f64::from(global_scale) * f64::from(hf_mul);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the deliberate f64 -> f32 narrowing of I.5.3's Mul"
        )]
        let mul = if denom > 0.0 {
            (QUANT_NUMERATOR / denom) as f32
        } else {
            0.0
        };
        let scale = [
            mul * qm_multiplier(x_qm_scale),
            mul,
            mul * qm_multiplier(b_qm_scale),
        ];
        let cols = transform.coeff_cols();
        let rows = transform.coeff_rows();
        let cells = cols.saturating_mul(rows);
        let quant_bias = jpxl_core::color::DEFAULT_QUANT_BIAS;
        let mut steps: [Box<[f32]>; NUM_CHANNELS] =
            core::array::from_fn(|_| vec![0.0f32; cells].into_boxed_slice());
        let mut zero_threshold: [Box<[f32]>; NUM_CHANNELS] =
            core::array::from_fn(|_| vec![0.0f32; cells].into_boxed_slice());
        for channel in 0..NUM_CHANNELS {
            let sc = scale.get(channel).copied().unwrap_or(0.0);
            let bias = quant_bias.get(channel).copied().unwrap_or(1.0);
            let Some(matrix) = matrices.get(channel) else {
                continue;
            };
            let (Some(step_row), Some(thr_row)) =
                (steps.get_mut(channel), zero_threshold.get_mut(channel))
            else {
                continue;
            };
            for cell in 0..cells {
                let (x, y) = (cell % cols.max(1), cell / cols.max(1));
                let step = sc * matrix.at(x, y);
                if let Some(slot) = step_row.get_mut(cell) {
                    *slot = step;
                }
                if let Some(slot) = thr_row.get_mut(cell) {
                    // |recon(±1)| = bias * step; ties prefer smaller |q|, so
                    // zero wins when |target| <= 0.5 * |recon(±1)|.
                    *slot = 0.5 * bias * step;
                }
            }
        }

        Ok(Self {
            quant_bias,
            quant_bias_numerator: jpxl_core::color::DEFAULT_QUANT_BIAS_NUMERATOR,
            steps,
            zero_threshold,
            rd: None,
            rd_choose: false,
            zero_token_bits: 1.0,
        })
    }

    /// Installs Phase 7.0's per-cell Lagrange weights, switching this
    /// quantizer from nearest-reconstruction to rate-distortion choice.
    ///
    /// `weight_at(channel, cell)` must return exactly the coefficient
    /// [`crate::block_cost_bounded`] multiplies that cell's squared error by,
    /// or the quantizer and the cover search will be minimising different
    /// objectives — which is the whole defect this fixes.
    pub(crate) fn install_rd_weights(
        &mut self,
        rd_choose: bool,
        mut weight_at: impl FnMut(usize, usize) -> f64,
    ) {
        self.rd_choose = rd_choose;
        let cells = self.steps.first().map_or(0, |s| s.len());
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a Lagrange weight in bits per squared sample unit is well inside f32"
        )]
        let table: [Box<[f32]>; NUM_CHANNELS] = core::array::from_fn(|channel| {
            (0..cells)
                .map(|cell| weight_at(channel, cell) as f32)
                .collect::<Vec<f32>>()
                .into_boxed_slice()
        });
        self.rd = Some(table);
    }

    /// The rate-distortion weight for one cell, or `None` under the shipped
    /// nearest rule.
    #[inline]
    fn rd_weight(&self, channel: usize, cell: usize) -> Option<f32> {
        if !self.rd_choose {
            return None;
        }
        self.weight_at(channel, cell)
    }

    /// The Lagrange weight for one cell regardless of which rule `choose` uses.
    /// Phase 7.1's truncation pass reads this while `choose` stays nearest.
    pub(crate) fn weight_at(&self, channel: usize, cell: usize) -> Option<f32> {
        self.rd
            .as_ref()
            .and_then(|t| t.get(channel))
            .and_then(|c| c.get(cell).copied())
    }

    /// The rate-distortion cost of one candidate: `residual_bits(q) + rd * e^2`.
    ///
    /// The rate term mirrors `crate::residual_bits` exactly — zero costs
    /// nothing, and a nonzero costs its magnitude's bit length plus a sign bit.
    /// It is deliberately the *same* crude proxy the cover objective sums, so
    /// the two agree; AKR source `outside-advice-2026-08-06` is right that it knows
    /// nothing about zero runs or entropy context, which bounds what this mode
    /// can capture to the first-order "is this coefficient worth any bits at
    /// all" decision.
    #[inline]
    fn rd_cost(q: i32, error: f32, rd: f32) -> f32 {
        let bits = if q == 0 {
            0.0f32
        } else {
            #[allow(
                clippy::cast_precision_loss,
                reason = "a bit length is at most 33; exact in f32"
            )]
            let b = (33 - q.unsigned_abs().leading_zeros()) as f32;
            b
        };
        bits + rd * error * error
    }

    /// Phase 7.1: drop trailing nonzeros whose removal shortens the walk more
    /// than it costs in distortion.
    ///
    /// # Why this is a block pass and not a per-coefficient rule
    ///
    /// 18181-1 I.4 emits a coefficient token for every order position up to
    /// and including the **last** nonzero, then stops. So zeroing the last
    /// nonzero frees its own token *plus every interior zero back to the
    /// previous nonzero*, while zeroing mid-run frees nothing at all. Phase
    /// 7.1a measured that bonus at 0.91 / 1.56 / 1.43 tokens per
    /// varblock-channel at 0.5 / 1 / 2 bpp.
    ///
    /// `residual_bits` is indifferent between those two decisions, which is why
    /// Phase 7.0's per-coefficient rate term zeroed by magnitude alone and
    /// stripped texture uniformly. The last-nonzero position is a property of
    /// the whole block, so no per-coefficient rule can express this — hence a
    /// backward pass over the block.
    ///
    /// `order` is the coefficient order; `num_blocks` is where the HF positions
    /// start (LLF cells below it are written from the LF image and never coded
    /// here). `target_at` returns the pre-quantization coefficient for a cell,
    /// which is what the distortion of zeroing is measured against.
    ///
    /// Returns how many coefficients were dropped.
    #[expect(
        clippy::too_many_arguments,
        reason = "channel/quant/order/num_blocks locate the trailing run, the token \
                  bits price it, target_at prices the distortion, and on_drop is \
                  the incremental Y-reconstruction refresh — all genuinely independent"
    )]
    pub(crate) fn truncate_trailing(
        &self,
        channel: usize,
        quant: &mut [i32],
        order: &[u32],
        num_blocks: usize,
        zero_token_bits: f32,
        mut target_at: impl FnMut(usize) -> f32,
        mut on_drop: impl FnMut(usize),
    ) -> usize {
        let size = order.len().min(quant.len());
        if num_blocks >= size {
            return 0;
        }
        // Exact O(N) suffix cumulative-net-gain argmax: a modest trailing
        // nonzero with 0 exposed zeros can hide a second-to-last nonzero that
        // exposes a long zero run (or collapses the whole block to `non_zeros = 0`).
        // Scanning all nonzeros from the end and taking the maximum positive
        // cumulative `(bits_saved - distortion_cost)` suffix captures multi-token
        // run savings without ever creating interior zeros.
        const ALL_ZERO_BONUS_BITS: f32 = 3.5;

        let mut last = previous_nonzero_position(quant, order, num_blocks, size);
        let mut stack_cells = [0usize; DCT8X8_CELLS];
        let mut heap_cells: Vec<usize> = Vec::new();
        let mut seen = 0usize;
        let mut cum_net = 0.0f32;
        let mut best_net = 0.0f32;
        let mut best_drop = 0usize;

        while let Some(last_position) = last {
            let Some(&cell_u32) = order.get(last_position) else {
                break;
            };
            let cell = cell_u32 as usize;
            let Some(&q) = quant.get(cell) else { break };
            if q == 0 {
                last = previous_nonzero_position(quant, order, num_blocks, last_position);
                continue;
            }
            let Some(weight) = self.weight_at(channel, cell) else {
                break;
            };

            let previous = previous_nonzero_position(quant, order, num_blocks, last_position);
            let exposed_zeros = match previous {
                Some(p) => last_position.saturating_sub(p).saturating_sub(1),
                None => last_position.saturating_sub(num_blocks),
            };
            #[allow(
                clippy::cast_precision_loss,
                reason = "a block has at most 4096 positions; exact in f32"
            )]
            let zeros = exposed_zeros as f32;
            let own_bits = {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "a bit length is at most 33; exact in f32"
                )]
                let b = (33 - q.unsigned_abs().leading_zeros()) as f32;
                b
            };
            let collapse_bonus = if previous.is_none() {
                ALL_ZERO_BONUS_BITS * zero_token_bits
            } else {
                0.0
            };
            let bits_saved = own_bits + zeros * zero_token_bits + collapse_bonus;

            let target = target_at(cell);
            let recon = self.reconstruct(q, channel, cell);
            let kept = recon - target;
            let added = target.mul_add(target, -(kept * kept));
            let cost = weight * added;

            if let Some(slot) = stack_cells.get_mut(seen) {
                *slot = cell;
            } else {
                heap_cells.push(cell);
            }
            seen += 1;
            cum_net += bits_saved - cost;
            if cum_net > best_net {
                best_net = cum_net;
                best_drop = seen;
            }
            last = previous;
        }

        for idx in 0..best_drop {
            let cell = if let Some(&c) = stack_cells.get(idx) {
                c
            } else if let Some(&c) = heap_cells.get(idx - DCT8X8_CELLS) {
                c
            } else {
                continue;
            };
            if let Some(slot) = quant.get_mut(cell) {
                *slot = 0;
            }
            on_drop(cell);
        }
        best_drop
    }

    /// Phase 2B exact reverse-scan Markovian `(k, rem_nz)` §I.4 cascade trellis
    /// DP: jointly optimizes EOB truncation, interior `±1 -> 0` zeroing,
    /// `|q| -> |q|-1` HybridUint bucket decrements, and the exact
    /// `ZeroDensityContext(rem_nz, k)` cascade across earlier coefficients in
    /// one L1-resident stack pass.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::indexing_slicing,
        reason = "fixed-width 8-state DP over bounded scan slice with explicit length guards; slot indices fit in u8"
    )]
    pub(crate) fn trellis_zero_density_cascade(
        &self,
        channel: usize,
        quant: &mut [i32],
        order: &[u32],
        num_blocks: usize,
        mut target_at: impl FnMut(usize) -> f32,
        mut on_change: impl FnMut(usize, i32),
    ) -> usize {
        let Some(rd) = &self.rd else {
            return 0;
        };
        let Some(weights) = rd.get(channel) else {
            return 0;
        };
        let size = order.len().min(quant.len());
        if num_blocks >= size {
            return 0;
        }
        // Locate last non-zero scan position.
        let mut last_pos = None;
        for pos in (num_blocks..size).rev() {
            let cell = order[pos] as usize;
            if cell < quant.len() && quant[cell] != 0 {
                last_pos = Some(pos);
                break;
            }
        }
        let Some(last_pos) = last_pos else {
            return 0;
        };
        let active_len = last_pos + 1 - num_blocks;
        let nb = num_blocks.max(1);
        let ac_slots = size - num_blocks;

        // Compact L1-resident bit-cost LUT (128 bytes = 2 cache lines) in
        // 1/16-bit units for `(b_zero, b_nz) = (-log2(1 - p), -log2(p))` at
        // quantized density bin `idx in 0..64` (`p = (idx + 0.5) / 64`,
        // clamped to `[0.015, 0.94]`), calibrated to ISO §I.4
        // `ZeroDensityContext(rem_nz, k)` with zero transcendental calls inside
        // the inner DP loop.
        const ZERO_NZ_LUT_16: [(u8, u8); 64] = [
            (0, 97),
            (1, 86),
            (1, 75),
            (2, 68),
            (2, 62),
            (2, 57),
            (3, 53),
            (3, 50),
            (3, 47),
            (4, 44),
            (4, 42),
            (5, 40),
            (5, 38),
            (5, 36),
            (6, 34),
            (6, 33),
            (7, 31),
            (7, 30),
            (8, 29),
            (8, 27),
            (9, 26),
            (9, 25),
            (10, 24),
            (10, 23),
            (11, 22),
            (12, 21),
            (12, 20),
            (13, 19),
            (14, 19),
            (14, 18),
            (15, 17),
            (16, 16),
            (16, 16),
            (17, 15),
            (18, 14),
            (19, 14),
            (19, 13),
            (20, 12),
            (21, 12),
            (22, 11),
            (23, 10),
            (24, 10),
            (25, 9),
            (26, 9),
            (27, 8),
            (29, 8),
            (30, 7),
            (31, 7),
            (33, 6),
            (34, 6),
            (36, 5),
            (38, 5),
            (40, 5),
            (42, 4),
            (44, 4),
            (47, 3),
            (50, 3),
            (53, 3),
            (57, 2),
            (62, 2),
            (65, 2),
            (65, 2),
            (65, 2),
            (65, 2),
        ];
        #[inline]
        fn zero_and_nz_base_bits(
            rem_nz: usize,
            pos: usize,
            ac_slots: usize,
            nb: usize,
        ) -> (f32, f32) {
            let rem_slots = ac_slots.saturating_sub(pos).max(1);
            let nz_per_blk = rem_nz.div_ceil(nb).min(63);
            let slots_per_blk = rem_slots.div_ceil(nb).max(1);
            let idx = ((nz_per_blk * 64) / slots_per_blk).min(63);
            let (z16, n16) = ZERO_NZ_LUT_16[idx];
            (f32::from(z16) * (1.0 / 16.0), f32::from(n16) * (1.0 / 16.0))
        }
        #[inline]
        fn mag_bits(abs_q: u32) -> f32 {
            match abs_q {
                0 => 0.0,
                1 => 1.75,
                2 => 3.20,
                3 => 4.20,
                4 => 5.05,
                5..=7 => 5.95,
                _ => {
                    let bits = 31 - abs_q.leading_zeros();
                    2.0 + 2.0 * (bits as f32)
                }
            }
        }
        #[inline]
        fn nnz_header_bits(total_nz: usize, nb: usize) -> f32 {
            if total_nz == 0 {
                1.25
            } else {
                let per_blk = total_nz.div_ceil(nb).max(1) as u32;
                let log_approx = (31 - per_blk.leading_zeros()) as f32;
                2.25 + 1.45 * (log_approx + 0.5)
            }
        }

        // State window: slots `0..7` encode `d = 0..6` interior drops from
        // original `suffix_nz`, and slot `7` encodes exact EOB (`rem_nz == 0`).
        const NUM_SLOTS: usize = 8;
        const EOB_SLOT: usize = 7;
        const MAX_DROPS: usize = 7; // d in 0..=6
        const INF: f32 = 1.0e30;

        // Backtrack tape: packed `(action << 3) | next_slot`
        // action: 0 = set 0, 1 = keep q0, 2 = decrement |q0|-1.
        let mut stack_bt = [0u8; DCT8X8_CELLS * NUM_SLOTS];
        let mut heap_bt: Vec<u8> = Vec::new();
        let bt: &mut [u8] = if active_len <= DCT8X8_CELLS {
            &mut stack_bt[..active_len * NUM_SLOTS]
        } else {
            heap_bt.resize(active_len * NUM_SLOTS, 0);
            &mut heap_bt
        };

        let mut dp_next = [INF; NUM_SLOTS];
        dp_next[0] = 0.0;
        dp_next[EOB_SLOT] = 0.0;
        let mut orig_nz_after = 0usize;

        for t in (0..active_len).rev() {
            let pos = num_blocks + t;
            let k_ac = t;
            let cell = order[pos] as usize;
            let q0 = quant[cell];
            let mut dp_cur = [INF; NUM_SLOTS];
            let bt_row = &mut bt[t * NUM_SLOTS..(t + 1) * NUM_SLOTS];

            if q0 == 0 {
                // Originally zero: stays 0; EOB pays 0 bits, active states pay
                // `zero_bits(r, pos)` (capturing the exact ZeroDensityContext cascade!).
                dp_cur[EOB_SLOT] = dp_next[EOB_SLOT];
                bt_row[EOB_SLOT] = EOB_SLOT as u8;
                for d in 0..MAX_DROPS {
                    if d > orig_nz_after || dp_next[d] >= INF * 0.5 {
                        continue;
                    }
                    let r = orig_nz_after - d;
                    let z_bits = if r == 0 {
                        0.0
                    } else {
                        zero_and_nz_base_bits(r, k_ac, ac_slots, nb).0
                    };
                    dp_cur[d] = dp_next[d] + z_bits;
                    bt_row[d] = d as u8; // action = 0, next_slot = d
                }
            } else {
                let target = target_at(cell);
                let w = weights.get(cell).copied().unwrap_or(0.0);
                let dist_zero = w * target * target;
                let recon_keep = self.reconstruct(q0, channel, cell);
                let err_keep = recon_keep - target;
                let dist_keep = w * err_keep * err_keep;
                let abs_q0 = q0.unsigned_abs();
                let (has_down, dist_down) = if abs_q0 >= 2 {
                    let qd = q0 - q0.signum();
                    let rd_val = self.reconstruct(qd, channel, cell);
                    let ed = rd_val - target;
                    (true, w * ed * ed)
                } else {
                    (false, INF)
                };
                let m_keep = mag_bits(abs_q0);
                let m_down = if has_down { mag_bits(abs_q0 - 1) } else { INF };

                // 1) EOB state (`r_cur = 0`): drop q0 -> 0 from EOB (`r_after = 0`).
                if dp_next[EOB_SLOT] < INF * 0.5 {
                    dp_cur[EOB_SLOT] = dp_next[EOB_SLOT] + dist_zero;
                    bt_row[EOB_SLOT] = EOB_SLOT as u8; // action = 0, next = EOB_SLOT
                }

                // 2) Transitions from `dp_next[d_next]` (`d_next in 0..MAX_DROPS`).
                let orig_nz_cur = orig_nz_after + 1;
                for d_next in 0..MAX_DROPS {
                    let prev_cost = dp_next[d_next];
                    if d_next > orig_nz_after || prev_cost >= INF * 0.5 {
                        continue;
                    }
                    let r_after = orig_nz_after - d_next;

                    // Option A: keep non-zero (`d_cur = d_next`, `r_cur = r_after + 1`).
                    let r_keep = r_after + 1;
                    let b_nz_base = zero_and_nz_base_bits(r_keep, k_ac, ac_slots, nb).1;
                    let c_keep = prev_cost + dist_keep + b_nz_base + m_keep;
                    let c_down = if has_down {
                        prev_cost + dist_down + b_nz_base + m_down
                    } else {
                        INF
                    };
                    let (best_nz_cost, best_act) = if c_down < c_keep {
                        (c_down, 2u8)
                    } else {
                        (c_keep, 1u8)
                    };
                    if best_nz_cost < dp_cur[d_next] {
                        dp_cur[d_next] = best_nz_cost;
                        bt_row[d_next] = (best_act << 3) | (d_next as u8);
                    }

                    // Option B: drop q0 -> 0 (`d_cur = d_next + 1`, `r_cur = r_after`).
                    let d_drop = d_next + 1;
                    let z_bits = if r_after == 0 {
                        0.0
                    } else {
                        zero_and_nz_base_bits(r_after, k_ac, ac_slots, nb).0
                    };
                    let c_drop = prev_cost + dist_zero + z_bits;
                    if d_drop < MAX_DROPS {
                        if c_drop < dp_cur[d_drop] {
                            dp_cur[d_drop] = c_drop;
                            bt_row[d_drop] = d_next as u8; // action = 0, next = d_next
                        }
                    } else if r_after == 0 && c_drop < dp_cur[EOB_SLOT] {
                        dp_cur[EOB_SLOT] = c_drop;
                        bt_row[EOB_SLOT] = d_next as u8;
                    }
                }

                // 3) Starting a new non-zero right before EOB (`r_after = 0 -> r_cur = 1`).
                //    This lands at `d_cur = orig_nz_cur - 1 = orig_nz_after`.
                if dp_next[EOB_SLOT] < INF * 0.5 && orig_nz_after < MAX_DROPS {
                    let d_cur = orig_nz_after;
                    let b_nz_base = zero_and_nz_base_bits(1, k_ac, ac_slots, nb).1;
                    let c_keep = dp_next[EOB_SLOT] + dist_keep + b_nz_base + m_keep;
                    let c_down = if has_down {
                        dp_next[EOB_SLOT] + dist_down + b_nz_base + m_down
                    } else {
                        INF
                    };
                    let (best_nz_cost, best_act) = if c_down < c_keep {
                        (c_down, 2u8)
                    } else {
                        (c_keep, 1u8)
                    };
                    if best_nz_cost < dp_cur[d_cur] {
                        dp_cur[d_cur] = best_nz_cost;
                        bt_row[d_cur] = (best_act << 3) | (EOB_SLOT as u8);
                    }
                }
                orig_nz_after = orig_nz_cur;
            }
            dp_next = dp_cur;
        }

        // Select globally optimal initial `rem_nz` including `num_nonzeros` header bits.
        let mut best_slot = 0usize;
        let mut best_total = INF;
        for (d, &cost) in dp_next.iter().enumerate().take(MAX_DROPS) {
            if d <= orig_nz_after && cost < INF * 0.5 {
                let r = orig_nz_after - d;
                let total = cost + nnz_header_bits(r, nb);
                if total < best_total {
                    best_total = total;
                    best_slot = d;
                }
            }
        }
        if dp_next[EOB_SLOT] < INF * 0.5 {
            let total_eob = dp_next[EOB_SLOT] + nnz_header_bits(0, nb);
            if total_eob < best_total {
                best_slot = EOB_SLOT;
            }
        }

        // Backtrack and apply optimal decisions.
        let mut cur_slot = best_slot;
        let mut changed = 0usize;
        for t in 0..active_len {
            let packed = bt[t * NUM_SLOTS + cur_slot];
            let action = packed >> 3;
            let next_slot = (packed & 0x7) as usize;
            let cell = order[num_blocks + t] as usize;
            let q0 = quant[cell];
            if q0 != 0 {
                let new_q = match action {
                    0 => 0,
                    2 => q0 - q0.signum(),
                    _ => q0,
                };
                if new_q != q0 {
                    quant[cell] = new_q;
                    on_change(cell, new_q);
                    changed += 1;
                }
            }
            cur_slot = next_slot;
        }
        changed
    }

    /// Plain nearest-reconstruction quantization ignoring any heuristic
    /// `dead_zone_hi_scale` ramp, used as the clean starting point for 2-pass
    /// empirical-histogram §I.4 trellis DP so the exact ANS model decides every
    /// zeroing and magnitude-decrement choice itself.
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors quantize_rect_lane dimensions for block-level Pass-2 initialization"
    )]
    pub(crate) fn quantize_rect_unit_dead_zone(
        &self,
        channel: usize,
        coeffs: &[f32],
        out: &mut [i32],
        rows: usize,
        cols: usize,
        llf_rows: usize,
        llf_cols: usize,
    ) -> Result<()> {
        let bias = self.quant_bias.get(channel).copied().unwrap_or(1.0);
        for row in 0..rows {
            let first_hf = if row < llf_rows {
                llf_cols.min(cols)
            } else {
                0
            };
            let row_base = row.saturating_mul(cols);
            if let Some(llf) = out.get_mut(row_base..row_base + first_hf) {
                llf.fill(0);
            }
            for col in first_hf..cols {
                let cell = row_base.saturating_add(col);
                let target = coeffs.get(cell).copied().unwrap_or(0.0);
                let step = self.step_at(channel, cell);
                let q = if step == 0.0 || target.abs() <= 0.5 * bias * step {
                    0
                } else {
                    self.choose_exact_nearest(target, channel, cell, step)?
                };
                if let Some(slot) = out.get_mut(cell) {
                    *slot = q;
                }
            }
        }
        Ok(())
    }

    /// Exact nearest-reconstruction integer for a non-zero candidate (same
    /// arithmetic as `choose` without `rd_choose` or scaled `zero_threshold`).
    fn choose_exact_nearest(
        &self,
        target: f32,
        channel: usize,
        cell: usize,
        step: f32,
    ) -> Result<i32> {
        let scaled = target / step;
        if !scaled.is_finite() {
            return Err(PolicyError::Unsupported {
                what: "a non-finite HF coefficient during quantization",
            });
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "clamped into [-MAX_QUANT, MAX_QUANT] before narrowing"
        )]
        let est = scaled.round().clamp(-(MAX_QUANT as f32), MAX_QUANT as f32) as i32;
        let candidates = [
            0,
            est.saturating_sub(1).clamp(-MAX_QUANT, MAX_QUANT),
            est,
            est.saturating_add(1).clamp(-MAX_QUANT, MAX_QUANT),
        ];
        let mut best_q = 0i32;
        let mut best_err = f32::INFINITY;
        for q in candidates {
            let recon = self.reconstruct(q, channel, cell);
            let err = (recon - target).abs();
            if err < best_err || (err == best_err && q.unsigned_abs() < best_q.unsigned_abs()) {
                best_err = err;
                best_q = q;
            }
        }
        Ok(best_q)
    }

    /// Two-pass empirical-histogram §I.4 exact Markovian `(k, rem_nz, prev)`
    /// trellis DP.
    ///
    /// Prices every `non_zeros` header symbol, interior zero token, and
    /// non-zero `pack_signed(q)` token using Pass 1's actual trained ANS
    /// [`crate::entropy_cost::EntropyCostView`], exact ISO §I.4 context IDs
    /// (`non_zeros_context`, `coefficient_context(k, rem_nz, nb, prev)`), and
    /// Pass 1's exact coefficient scan `order` (including custom §I.3.1 orders).
    /// Jointly optimizes unlimited trailing EOB truncation, interior `±1 -> 0`
    /// drops (with `ZeroDensityContext` + `prev` cascade), and `|q| -> |q|-1` /
    /// `|q|-2` HybridUint bucket transitions.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::indexing_slicing,
        reason = "fixed-width 32-state DP over bounded scan slice with explicit length guards"
    )]
    pub(crate) fn trellis_empirical_i4(
        &self,
        channel: usize,
        quant: &mut [i32],
        order: &[u32],
        num_blocks: usize,
        cost_view: &crate::entropy_cost::EntropyCostView,
        ctx_offset: u64,
        block_ctx: u64,
        nb_block_ctx: u64,
        predicted_nnz: u32,
        rows: usize,
        cols: usize,
        lambda_lo: f32,
        lambda_hi: f32,
        mut target_at: impl FnMut(usize) -> f32,
        mut on_change: impl FnMut(usize, i32),
    ) -> usize {
        use jpxl_encode::vardct::walk::{coefficient_context, non_zeros_context};

        #[inline]
        const fn pack_signed(v: i32) -> u32 {
            if v >= 0 {
                (v as u32).wrapping_mul(2)
            } else {
                v.unsigned_abs().wrapping_mul(2).wrapping_sub(1)
            }
        }

        let Some(rd) = &self.rd else {
            return 0;
        };
        let Some(weights) = rd.get(channel) else {
            return 0;
        };
        let size = order.len().min(quant.len());
        if num_blocks >= size {
            return 0;
        }
        let mut last_pos = None;
        for pos in (num_blocks..size).rev() {
            let cell = order[pos] as usize;
            if cell < quant.len() && quant[cell] != 0 {
                last_pos = Some(pos);
                break;
            }
        }
        let Some(last_pos) = last_pos else {
            return 0;
        };
        let active_len = last_pos + 1 - num_blocks;
        let nb = num_blocks.max(1);
        let size_u32 = u32::try_from(size).unwrap_or(u32::MAX);
        let lam_lo = if lambda_lo.is_finite() && lambda_lo > 0.0 {
            lambda_lo
        } else {
            1.0
        };
        let lam_hi = if lambda_hi.is_finite() && lambda_hi > 0.0 {
            lambda_hi
        } else {
            lam_lo
        };
        let cols_nz = cols.max(1);
        let ry = rows.saturating_sub(1);
        let rx = cols.saturating_sub(1);
        let inv_ry = if ry > 0 { 1.0 / (ry as f32) } else { 0.0 };
        let inv_rx = if rx > 0 { 1.0 / (rx as f32) } else { 0.0 };
        // Smooth monotone ramp from `lam_lo` at low-freq AC (`r = 0`) to
        // `lam_hi` at the Nyquist corner (`r = 1`) using branchless fast
        // quadratic interpolation (zero `powf`/`sqrt` calls in the inner DP).
        let radial_lambda = |cell: usize| -> f32 {
            if (lam_hi - lam_lo).abs() < 1e-6 {
                return lam_lo;
            }
            let y = cell / cols_nz;
            let x = cell % cols_nz;
            let ny = (y as f32) * inv_ry;
            let nx = (x as f32) * inv_rx;
            let r2 = (0.5 * (nx * nx + ny * ny)).clamp(0.0, 1.0);
            // `r = sqrt(r2)` approximated cleanly by `t = r2.sqrt()`, then
            // convex blend weighted toward `lam_hi` at mid-to-high frequencies.
            let t = r2.sqrt();
            let u = t * (2.0 - t); // concave in r -> steeper drop into HF
            lam_lo + (lam_hi - lam_lo) * u
        };

        // 8 slots: `0..7` = exact/saturated interior drop count `d`,
        // `7` (`EOB_SLOT`) = exact EOB (`rem_nz == 0`). Each slot carries
        // `prev in {0, 1}` = 16 total states (~2.5x faster than 32 states while
        // keeping exact `sat_r` tracking on `d = 6` for unlimited interior drops).
        const NUM_SLOTS: usize = 8;
        const MAX_DROPS: usize = 7; // d in 0..=6
        const EOB_SLOT: usize = 7;
        const NUM_STATES: usize = NUM_SLOTS * 2;
        const INF: f32 = 1.0e30;

        // Backtrack entry per `(t, state = slot * 2 + prev)`:
        // packed `(action << 4) | next_slot`, where `action` is:
        // 0 = set 0 (next_prev = 0), 1 = keep q0 (next_prev = 1),
        // 2 = q0 - sign(q0) (next_prev = 1), 3 = q0 - 2*sign(q0) (next_prev = 1).
        let mut stack_bt = [0u8; DCT8X8_CELLS * NUM_STATES];
        let mut heap_bt: Vec<u8> = Vec::new();
        let bt: &mut [u8] = if active_len <= DCT8X8_CELLS {
            &mut stack_bt[..active_len * NUM_STATES]
        } else {
            heap_bt.resize(active_len * NUM_STATES, 0);
            &mut heap_bt
        };

        let mut dp_next = [[INF; 2]; NUM_SLOTS];
        let mut sat_r_next = [0usize; 2];
        dp_next[0] = [0.0, 0.0];
        dp_next[EOB_SLOT] = [0.0, 0.0];
        let mut orig_nz_after = 0usize;

        for t in (0..active_len).rev() {
            let pos = num_blocks + t;
            let cell = order[pos] as usize;
            let q0 = quant[cell];
            let mut dp_cur = [[INF; 2]; NUM_SLOTS];
            let mut sat_r_cur = [0usize; 2];
            let bt_row = &mut bt[t * NUM_STATES..(t + 1) * NUM_STATES];

            if q0 == 0 {
                // Originally zero: stays 0, so `next_prev = 0`.
                let eob_cost = dp_next[EOB_SLOT][0];
                dp_cur[EOB_SLOT] = [eob_cost, eob_cost];
                bt_row[EOB_SLOT * 2] = EOB_SLOT as u8;
                bt_row[EOB_SLOT * 2 + 1] = EOB_SLOT as u8;

                for d in 0..MAX_DROPS {
                    if d > orig_nz_after || dp_next[d][0] >= INF * 0.5 {
                        continue;
                    }
                    let r = if d == MAX_DROPS - 1 {
                        sat_r_next[0]
                    } else {
                        orig_nz_after - d
                    };
                    if r == 0 {
                        let c = dp_next[d][0];
                        dp_cur[d] = [c, c];
                        bt_row[d * 2] = d as u8;
                        bt_row[d * 2 + 1] = d as u8;
                        if d == MAX_DROPS - 1 {
                            sat_r_cur = [0, 0];
                        }
                    } else {
                        let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
                        let ctx0 = coefficient_context(block_ctx, nb_block_ctx, pos, r_u32, nb, 0)
                            .map_or(u64::MAX, |c| c + ctx_offset);
                        let ctx1 = coefficient_context(block_ctx, nb_block_ctx, pos, r_u32, nb, 1)
                            .map_or(u64::MAX, |c| c + ctx_offset);
                        let z0 = cost_view.cost_bits_f32(ctx0, 0);
                        let z1 = cost_view.cost_bits_f32(ctx1, 0);
                        dp_cur[d][0] = dp_next[d][0] + z0;
                        dp_cur[d][1] = dp_next[d][0] + z1;
                        bt_row[d * 2] = d as u8;
                        bt_row[d * 2 + 1] = d as u8;
                        if d == MAX_DROPS - 1 {
                            sat_r_cur = [r, r];
                        }
                    }
                }
            } else {
                let target = target_at(cell);
                let w = weights.get(cell).copied().unwrap_or(0.0) * radial_lambda(cell);
                let dist_zero = w * target * target;
                let recon_keep = self.reconstruct(q0, channel, cell);
                let err_keep = recon_keep - target;
                let dist_keep = w * err_keep * err_keep;
                let abs_q0 = q0.unsigned_abs();
                let sgn = q0.signum();
                let packed_keep = pack_signed(q0);
                let (has_d1, packed_d1, dist_d1) = if abs_q0 >= 2 {
                    let q1 = q0 - sgn;
                    let e1 = self.reconstruct(q1, channel, cell) - target;
                    (true, pack_signed(q1), w * e1 * e1)
                } else {
                    (false, 0, INF)
                };
                let (has_d2, packed_d2, dist_d2) = if abs_q0 >= 3 {
                    let q2 = q0 - 2 * sgn;
                    let e2 = self.reconstruct(q2, channel, cell) - target;
                    (true, pack_signed(q2), w * e2 * e2)
                } else {
                    (false, 0, INF)
                };

                // 1) Stay in EOB (`r_cur = 0`): drop q0 -> 0 from EOB.
                if dp_next[EOB_SLOT][0] < INF * 0.5 {
                    let c = dp_next[EOB_SLOT][0] + dist_zero;
                    dp_cur[EOB_SLOT] = [c, c];
                    bt_row[EOB_SLOT * 2] = EOB_SLOT as u8;
                    bt_row[EOB_SLOT * 2 + 1] = EOB_SLOT as u8;
                }

                // Helper: evaluate keeping non-zero (`q0`, `q0-sgn`, `q0-2*sgn`)
                // at `(pos, r_keep, prev)` transitioning to `next_cost = dp_next[next_slot][1]`.
                let eval_nz = |r_keep: usize, prev: u64, next_cost: f32| -> (f32, u8) {
                    let r_u32 = u32::try_from(r_keep).unwrap_or(u32::MAX);
                    let ctx = coefficient_context(block_ctx, nb_block_ctx, pos, r_u32, nb, prev)
                        .map_or(u64::MAX, |c| c + ctx_offset);
                    let mut best_c =
                        next_cost + dist_keep + cost_view.cost_bits_f32(ctx, packed_keep);
                    let mut best_act = 1u8;
                    if has_d1 {
                        let c1 = next_cost + dist_d1 + cost_view.cost_bits_f32(ctx, packed_d1);
                        if c1 < best_c {
                            best_c = c1;
                            best_act = 2u8;
                        }
                    }
                    if has_d2 {
                        let c2 = next_cost + dist_d2 + cost_view.cost_bits_f32(ctx, packed_d2);
                        if c2 < best_c {
                            best_c = c2;
                            best_act = 3u8;
                        }
                    }
                    (best_c, best_act)
                };

                // 2) Transitions from active `dp_next[d_next]`.
                let orig_nz_cur = orig_nz_after + 1;
                for d_next in 0..MAX_DROPS {
                    if d_next > orig_nz_after {
                        continue;
                    }

                    // Option A: emit non-zero -> `next_prev = 1`, `d_cur = d_next`, `r_cur = r_after + 1`.
                    let next_nz = dp_next[d_next][1];
                    if next_nz < INF * 0.5 {
                        let r_after_nz = if d_next == MAX_DROPS - 1 {
                            sat_r_next[1]
                        } else {
                            orig_nz_after - d_next
                        };
                        let r_keep = r_after_nz + 1;
                        for prev in 0..2usize {
                            let (c_nz, act) = eval_nz(r_keep, prev as u64, next_nz);
                            if c_nz < dp_cur[d_next][prev] {
                                dp_cur[d_next][prev] = c_nz;
                                bt_row[d_next * 2 + prev] = (act << 4) | (d_next as u8);
                                if d_next == MAX_DROPS - 1 {
                                    sat_r_cur[prev] = r_keep;
                                }
                            }
                        }
                    }

                    // Option B: drop q0 -> 0 -> `next_prev = 0`, `r_cur = r_after`.
                    let next_z = dp_next[d_next][0];
                    if next_z < INF * 0.5 {
                        let r_after_z = if d_next == MAX_DROPS - 1 {
                            sat_r_next[0]
                        } else {
                            orig_nz_after - d_next
                        };
                        let d_drop = if r_after_z == 0 {
                            EOB_SLOT
                        } else {
                            (d_next + 1).min(MAX_DROPS - 1)
                        };
                        if r_after_z == 0 {
                            let c_drop = next_z + dist_zero;
                            for prev in 0..2usize {
                                if c_drop < dp_cur[EOB_SLOT][prev] {
                                    dp_cur[EOB_SLOT][prev] = c_drop;
                                    bt_row[EOB_SLOT * 2 + prev] = d_next as u8;
                                }
                            }
                        } else {
                            let r_u32 = u32::try_from(r_after_z).unwrap_or(u32::MAX);
                            for prev in 0..2usize {
                                let ctx = coefficient_context(
                                    block_ctx,
                                    nb_block_ctx,
                                    pos,
                                    r_u32,
                                    nb,
                                    prev as u64,
                                )
                                .map_or(u64::MAX, |c| c + ctx_offset);
                                let c_drop = next_z + dist_zero + cost_view.cost_bits_f32(ctx, 0);
                                if c_drop < dp_cur[d_drop][prev] {
                                    dp_cur[d_drop][prev] = c_drop;
                                    bt_row[d_drop * 2 + prev] = d_next as u8;
                                    if d_drop == MAX_DROPS - 1 {
                                        sat_r_cur[prev] = r_after_z;
                                    }
                                }
                            }
                        }
                    }
                }

                // 3) First surviving non-zero right before EOB (`r_after = 0 -> r_cur = 1`).
                //    Lands at `d_cur = (orig_nz_after).min(MAX_DROPS - 1)`.
                let eob_after = dp_next[EOB_SLOT][1];
                if eob_after < INF * 0.5 {
                    let d_cur = orig_nz_after.min(MAX_DROPS - 1);
                    for prev in 0..2usize {
                        let (c_nz, act) = eval_nz(1, prev as u64, eob_after);
                        if c_nz < dp_cur[d_cur][prev] {
                            dp_cur[d_cur][prev] = c_nz;
                            bt_row[d_cur * 2 + prev] = (act << 4) | (EOB_SLOT as u8);
                            if d_cur == MAX_DROPS - 1 {
                                sat_r_cur[prev] = 1;
                            }
                        }
                    }
                }

                orig_nz_after = orig_nz_cur;
            }
            dp_next = dp_cur;
            sat_r_next = sat_r_cur;
        }

        // Select globally optimal initial state using exact `non_zeros` header
        // cost AND exact §I.4 initial `previous_was_nonzero = (r <= size / 16)`.
        let nnz_ctx = non_zeros_context(block_ctx, nb_block_ctx, predicted_nnz) + ctx_offset;
        let mut best_slot = 0usize;
        let mut best_prev =
            usize::from(u32::try_from(orig_nz_after).unwrap_or(u32::MAX) <= size_u32 / 16);
        let mut best_total = INF;
        for (d, &costs) in dp_next.iter().enumerate().take(MAX_DROPS) {
            if d <= orig_nz_after {
                if d == MAX_DROPS - 1 {
                    for init_prev in 0..2usize {
                        let r = sat_r_next[init_prev];
                        let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
                        if usize::from(r_u32 <= size_u32 / 16) != init_prev {
                            continue;
                        }
                        let c = costs[init_prev];
                        if c < INF * 0.5 {
                            let total = c + cost_view.cost_bits_f32(nnz_ctx, r_u32);
                            if total < best_total {
                                best_total = total;
                                best_slot = d;
                                best_prev = init_prev;
                            }
                        }
                    }
                } else {
                    let r = orig_nz_after - d;
                    let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
                    let init_prev = usize::from(r_u32 <= size_u32 / 16);
                    let c = costs[init_prev];
                    if c < INF * 0.5 {
                        let total = c + cost_view.cost_bits_f32(nnz_ctx, r_u32);
                        if total < best_total {
                            best_total = total;
                            best_slot = d;
                            best_prev = init_prev;
                        }
                    }
                }
            }
        }
        if dp_next[EOB_SLOT][1] < INF * 0.5 {
            let total_eob = dp_next[EOB_SLOT][1] + cost_view.cost_bits_f32(nnz_ctx, 0);
            if total_eob < best_total {
                best_slot = EOB_SLOT;
                best_prev = 1;
            }
        }

        // Backtrack and apply optimal quantized coefficients.
        let mut cur_slot = best_slot;
        let mut cur_prev = best_prev;
        let mut changed = 0usize;
        for t in 0..active_len {
            let packed = bt[t * NUM_STATES + cur_slot * 2 + cur_prev];
            let action = packed >> 4;
            let next_slot = (packed & 0xF) as usize;
            let cell = order[num_blocks + t] as usize;
            let q0 = quant[cell];
            if q0 != 0 {
                let new_q = match action {
                    0 => 0,
                    2 => q0 - q0.signum(),
                    3 => q0 - 2 * q0.signum(),
                    _ => q0,
                };
                if new_q != q0 {
                    quant[cell] = new_q;
                    on_change(cell, new_q);
                    changed += 1;
                }
            }
            cur_prev = usize::from(action != 0);
            cur_slot = next_slot;
        }
        changed
    }

    /// I.5.3's bias adjustment.
    fn bias_adjust(&self, q: i32, channel: usize) -> f32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "|q| <= MAX_QUANT == 2^20, exact in f32"
        )]
        let f = q as f32;
        if q.abs() <= 1 {
            f * self.quant_bias.get(channel).copied().unwrap_or(1.0)
        } else {
            f - self.quant_bias_numerator / f
        }
    }

    /// Precomputed step for `(channel, cell)`, or 0 if out of range.
    #[inline]
    fn step_at(&self, channel: usize, cell: usize) -> f32 {
        self.steps
            .get(channel)
            .and_then(|s| s.get(cell).copied())
            .unwrap_or(0.0)
    }

    /// Sets the interior-zero token price for the truncation pass (see
    /// [`crate::EncodeRequest::zero_token_bits`]).
    pub(crate) fn set_zero_token_bits(&mut self, bits: f32) {
        self.zero_token_bits = bits;
    }

    /// The interior-zero token price the truncation pass uses.
    #[must_use]
    pub(crate) fn zero_token_bits(&self) -> f32 {
        self.zero_token_bits
    }

    /// Multiplies every cell's zero threshold by `scale` (see
    /// [`crate::EncodeRequest::dead_zone_scale`]). The nearest rule's own
    /// threshold is `0.5 * quant_bias * step`; a larger scale zeroes
    /// coefficients that would otherwise round to +-1. A smaller scale only
    /// makes the zero shortcut fire less often: the candidate search that
    /// follows still contains zero, so the decisions stay the nearest rule's.
    pub(crate) fn scale_zero_threshold(&mut self, scale: f32) {
        for row in &mut self.zero_threshold {
            for slot in row.iter_mut() {
                *slot *= scale;
            }
        }
    }

    /// Multiplies each HF cell's zero threshold by a factor ramping linearly
    /// with normalized radial frequency from `lo` at `(0, 0)` to `hi` at the
    /// Nyquist corner `(rows - 1, cols - 1)`.
    pub(crate) fn scale_zero_threshold_ramped(
        &mut self,
        rows: usize,
        cols: usize,
        lo: f32,
        hi: f32,
    ) {
        let cols_nz = cols.max(1);
        let ry = rows.saturating_sub(1);
        let rx = cols.saturating_sub(1);
        #[allow(
            clippy::cast_precision_loss,
            reason = "transform dimensions are at most 256, exact in f32"
        )]
        let max_r = ((ry * ry + rx * rx) as f32).sqrt().max(1.0);
        let delta = hi - lo;
        for row in &mut self.zero_threshold {
            for (idx, slot) in row.iter_mut().enumerate() {
                let y = idx / cols_nz;
                let x = idx % cols_nz;
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "cell coordinates are at most 256, exact in f32"
                )]
                let r = ((x * x + y * y) as f32).sqrt() / max_r;
                *slot *= delta.mul_add(r, lo);
            }
        }
    }

    /// I.5.3's full reconstruction of one coefficient, before I.6.
    #[must_use]
    pub fn reconstruct(&self, q: i32, channel: usize, cell: usize) -> f32 {
        self.bias_adjust(q, channel) * self.step_at(channel, cell)
    }

    /// I.5.3's quantization step for one cell: `Mul * qm * dequant_matrix`.
    ///
    /// Zero for a cell outside the matrix; the block solver reads it to price
    /// distortion in the same units [`Self::choose`] quantizes in.
    #[must_use]
    pub fn step(&self, channel: usize, cell: usize) -> f32 {
        self.step_at(channel, cell)
    }

    /// Phase-2: quantize a contiguous coefficient lane (one channel of one
    /// varblock) into `out`, skipping LLF cells when `skip_llf` is set.
    ///
    /// The top-left `n_blocks × n_blocks` LLF is still handled per row so a
    /// run never crosses that boundary. Every remaining row is one contiguous
    /// HF rectangle in coefficient order, so it is one [`Self::choose_run`]
    /// (Phase 36's AVX2 8-wide kernel, padded tail) instead of one call per
    /// row. Same integer rules as [`Self::choose`], applied cell-by-cell.
    ///
    /// # Errors
    ///
    /// As [`Self::choose`].
    pub fn quantize_lane(
        &self,
        channel: usize,
        coeffs: &[f32],
        out: &mut [i32],
        side: usize,
        n_blocks: usize,
        skip_llf: bool,
    ) -> Result<()> {
        self.quantize_lane_with_recon(channel, coeffs, out, None, side, n_blocks, skip_llf)
    }

    /// Generalised lane quantizer for any Table I.1 transform whose landscape
    /// coefficient matrix is `coeff_rows x coeff_cols` with top-left LLF
    /// rectangle `llf_rows x llf_cols`.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_rect_lane(
        &self,
        channel: usize,
        coeffs: &[f32],
        out: &mut [i32],
        coeff_rows: usize,
        coeff_cols: usize,
        llf_rows: usize,
        llf_cols: usize,
        skip_llf: bool,
    ) -> Result<()> {
        self.quantize_rect_lane_with_recon(
            channel, coeffs, out, None, coeff_rows, coeff_cols, llf_rows, llf_cols, skip_llf,
        )
    }

    /// [`Self::quantize_rect_lane`] that also writes each cell's I.5.3
    /// reconstruction into `recon_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_rect_lane_with_recon(
        &self,
        channel: usize,
        coeffs: &[f32],
        out: &mut [i32],
        mut recon_out: Option<&mut [f32]>,
        coeff_rows: usize,
        coeff_cols: usize,
        llf_rows: usize,
        llf_cols: usize,
        skip_llf: bool,
    ) -> Result<()> {
        let cells = coeff_rows
            .saturating_mul(coeff_cols)
            .min(coeffs.len())
            .min(out.len());
        if coeff_cols == 0 || coeff_rows == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero-sized HF coefficient lane",
            });
        }
        let active_llf_rows = if skip_llf {
            llf_rows.min(coeff_rows)
        } else {
            0
        };
        let active_llf_cols = llf_cols.min(coeff_cols);
        for row in 0..active_llf_rows {
            let row_start = row.saturating_mul(coeff_cols);
            if row_start >= cells {
                break;
            }
            let row_end = row_start.saturating_add(coeff_cols).min(cells);
            let first_hf = row_start.saturating_add(active_llf_cols).min(row_end);
            if let Some(llf) = out.get_mut(row_start..first_hf) {
                llf.fill(0);
            }
            if let Some(recon) = recon_out.as_deref_mut()
                && let Some(llf) = recon.get_mut(row_start..first_hf)
            {
                for (offset, slot) in llf.iter_mut().enumerate() {
                    *slot = self.reconstruct(0, channel, row_start + offset);
                }
            }
            let (Some(targets), Some(slots)) = (
                coeffs.get(first_hf..row_end),
                out.get_mut(first_hf..row_end),
            ) else {
                continue;
            };
            let recon_row = recon_out
                .as_deref_mut()
                .and_then(|r| r.get_mut(first_hf..row_end));
            self.choose_run(channel, first_hf, targets, slots, recon_row)?;
        }
        let bulk_start = active_llf_rows.saturating_mul(coeff_cols);
        if bulk_start < cells {
            let (Some(targets), Some(slots)) = (
                coeffs.get(bulk_start..cells),
                out.get_mut(bulk_start..cells),
            ) else {
                return Ok(());
            };
            let recon_bulk = recon_out.and_then(|r| r.get_mut(bulk_start..cells));
            self.choose_run(channel, bulk_start, targets, slots, recon_bulk)?;
        }
        Ok(())
    }

    /// [`Self::quantize_lane`] that also writes each cell's I.5.3
    /// reconstruction to `recon_out` (Phase 39): the run kernel produces it
    /// alongside the integer, so a caller that needs `reconstruct(q)` for
    /// every cell (the chroma-from-luma targets) no longer re-derives it in a
    /// second pass. Skipped LLF cells receive `reconstruct(0)`, exactly what
    /// the second pass computed for the zeros written there.
    ///
    /// # Errors
    ///
    /// As [`Self::choose`].
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_lane_with_recon(
        &self,
        channel: usize,
        coeffs: &[f32],
        out: &mut [i32],
        mut recon_out: Option<&mut [f32]>,
        side: usize,
        n_blocks: usize,
        skip_llf: bool,
    ) -> Result<()> {
        let cells = coeffs.len().min(out.len());
        if side == 0 {
            return Err(PolicyError::Unsupported {
                what: "a zero-width HF coefficient lane",
            });
        }
        // Rows that contain the LLF prefix. Remaining rows are a contiguous
        // HF rectangle (`first_cell = n_blocks * side`) and share one run.
        let llf_rows = if skip_llf { n_blocks } else { 0 };
        for row in 0..llf_rows {
            let row_start = row.saturating_mul(side);
            if row_start >= cells {
                break;
            }
            let row_end = row_start.saturating_add(side).min(cells);
            let first_hf = row_start.saturating_add(n_blocks).min(row_end);
            if let Some(llf) = out.get_mut(row_start..first_hf) {
                llf.fill(0);
            }
            if let Some(recon) = recon_out.as_deref_mut()
                && let Some(llf) = recon.get_mut(row_start..first_hf)
            {
                for (offset, slot) in llf.iter_mut().enumerate() {
                    *slot = self.reconstruct(0, channel, row_start + offset);
                }
            }
            let (Some(targets), Some(slots)) = (
                coeffs.get(first_hf..row_end),
                out.get_mut(first_hf..row_end),
            ) else {
                continue;
            };
            let recon_row = recon_out
                .as_deref_mut()
                .and_then(|r| r.get_mut(first_hf..row_end));
            self.choose_run(channel, first_hf, targets, slots, recon_row)?;
        }
        let bulk_start = llf_rows.saturating_mul(side);
        if bulk_start < cells {
            let (Some(targets), Some(slots)) = (
                coeffs.get(bulk_start..cells),
                out.get_mut(bulk_start..cells),
            ) else {
                return Ok(());
            };
            let recon_bulk = recon_out.and_then(|r| r.get_mut(bulk_start..cells));
            self.choose_run(channel, bulk_start, targets, slots, recon_bulk)?;
        }
        Ok(())
    }

    /// [`Self::choose`], batched over four *contiguous, already non-LLF*
    /// cells (`cell_base..cell_base + 4`), plus each winner's reconstruction
    /// — for candidate *scoring* callers (`block_cost_bounded`) that need
    /// both without a second `reconstruct` pass.
    ///
    /// Phase-3 / outside-advice.md §3: vectorizes the *coefficient* axis
    /// (four adjacent cells at once) instead of `choose`'s existing
    /// `#[cfg(feature = "simd")]` path, which vectorizes the *four candidates
    /// of one cell* — outside-advice's own critique of that axis choice.
    /// Every result is bit-identical to four independent `choose` calls on
    /// the same `(channel, cell)` tuples: same zero-threshold shortcut, same
    /// `[0, estimate-1, estimate, estimate+1]` candidate order (so the same
    /// nearest-then-smaller-magnitude tie rule), same error semantics (a
    /// degenerate step or an out-of-range non-zero-threshold estimate is
    /// `Err`, matching `clamp_round`). This is deliberately *not* a
    /// distortion/rate estimate of any kind — see the module's `choose` doc
    /// and AKR source `outside-advice-2026-08-06` §8's contrast between this
    /// (safe, output-preserving) and a closed-form summary score
    /// (unbounded-tail risk without a calibration harness, not attempted).
    ///
    /// # Errors
    ///
    /// As [`Self::choose`], evaluated per lane.
    #[cfg(feature = "simd")]
    #[allow(
        dead_code,
        reason = "Phase 36 moved production callers to `choose_run`; kept as the \
                  four-cell contiguous reference the lane tests compare against"
    )]
    pub(crate) fn choose_lane4(
        &self,
        channel: usize,
        targets: [f32; 4],
        cell_base: usize,
    ) -> Result<([i32; 4], [f32; 4])> {
        self.choose_cells4(
            channel,
            targets,
            [cell_base, cell_base + 1, cell_base + 2, cell_base + 3],
        )
    }

    /// [`Self::choose`] over four explicit cells, returning each winner and
    /// reconstruction. Unlike [`Self::choose_lane4`], the cells need not be
    /// contiguous; their order is preserved exactly.
    ///
    /// Phase 34 uses this for CfL walks whose selected varblocks skip LLF
    /// cells or fold larger-transform frequencies onto an 8x8 grid. The
    /// arithmetic and tie rules are identical to four scalar calls. The
    /// explicit indices affect only which precomputed step/threshold/weight
    /// entries are loaded.
    ///
    /// # Errors
    ///
    /// As [`Self::choose`], evaluated in `cells` order.
    #[cfg(feature = "simd")]
    pub(crate) fn choose_cells4(
        &self,
        channel: usize,
        targets: [f32; 4],
        cells: [usize; 4],
    ) -> Result<([i32; 4], [f32; 4])> {
        use wide::{CmpEq, CmpLe, CmpLt, f32x4};

        // Phase 7.0: the vectorised body below implements the *nearest* rule.
        // Under rate-distortion choice, fall back to four scalar `choose`
        // calls — the same thing the non-simd build does — so the two paths
        // stay bit-identical by construction rather than by a second
        // hand-vectorised implementation of the RD comparison that would have
        // to be kept in sync.
        if self.rd_choose {
            let mut q = [0i32; 4];
            let mut recon = [0.0f32; 4];
            for (i, &cell) in cells.iter().enumerate() {
                let target = targets.get(i).copied().unwrap_or(0.0);
                let qi = self.choose(target, channel, cell)?;
                if let (Some(qs), Some(rs)) = (q.get_mut(i), recon.get_mut(i)) {
                    *qs = qi;
                    *rs = self.reconstruct(qi, channel, cell);
                }
            }
            return Ok((q, recon));
        }

        let mut step_arr = [0.0f32; 4];
        let mut thr_arr = [0.0f32; 4];
        // Phase-31: hoist the per-channel row lookups out of the lane loop.
        // All four lanes share one channel, and the chained
        // `.get(channel).and_then(|s| s.get(cell))` per lane was a measurable
        // share of this function's self time in the fresh Quality-mid profile.
        // Values (and the per-lane error order) are unchanged.
        let steps_row = self.steps.get(channel);
        let thr_row = self.zero_threshold.get(channel);
        for ((&cell, slot), thr) in cells
            .iter()
            .zip(step_arr.iter_mut())
            .zip(thr_arr.iter_mut())
        {
            let step = steps_row.and_then(|s| s.get(cell).copied()).unwrap_or(0.0);
            if !(step.is_finite() && step > 0.0) {
                return Err(PolicyError::Unsupported {
                    what: "a degenerate HF quantization step",
                });
            }
            *slot = step;
            *thr = thr_row.and_then(|t| t.get(cell).copied()).unwrap_or(0.0);
        }

        let target = f32x4::new(targets);
        let step = f32x4::new(step_arr);
        let thr = f32x4::new(thr_arr);
        // All-ones-bits per lane where zero wins outright (the scalar
        // shortcut), else all-zero-bits — `wide`'s comparison-mask idiom.
        let zero_mask = target.abs().cmp_le(thr);
        let zero_mask_arr = zero_mask.to_array();

        // The scalar zero-threshold shortcut is a ~2-instruction early
        // return for what is, on typical photo content, most HF
        // coefficients — a SIMD lane can't skip work per-element the way a
        // scalar early return can, so without this whole-lane fast path the
        // vectorized candidate search below (unconditionally run on every
        // lane) is *more* total arithmetic than four scalar `choose` calls
        // that mostly take the shortcut, not less. Measured: omitting this
        // cost ~35% more wall time on `cover_ms` despite fewer `choose_cover`
        // calls in the diagnostics counter (the counter tracks scalar
        // `choose` invocations, which this fast path also bypasses; see
        // its updated doc comment in `diagnostics.rs`).
        if zero_mask.all() {
            return Ok(([0i32; 4], [0.0f32; 4]));
        }

        // `wide::f32x4::round` lowers to scalar `roundf` calls on this target.
        // Convert the four quotients with the same checked round-away-from-zero
        // rule as scalar `choose`, then keep the exact integers in vector lanes.
        // This is both cheaper and makes the later candidate conversion a plain
        // cast: estimate +/- 1 is exactly representable below MAX_QUANT.
        let quotients = (target / step).to_array();
        let mut est_arr = [0.0f32; 4];
        for ((&quotient, &zero_lane), slot) in quotients
            .iter()
            .zip(zero_mask_arr.iter())
            .zip(est_arr.iter_mut())
        {
            // A zero-threshold lane never reaches `clamp_round` in the
            // scalar path (it returns before computing `estimate` at all),
            // so an out-of-range speculative estimate there is not an error.
            if zero_lane == 0.0 {
                let estimate = clamp_round(quotient)?;
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "MAX_QUANT == 2^20, exact in f32"
                )]
                {
                    *slot = estimate as f32;
                }
            }
        }
        let estimate = f32x4::new(est_arr);

        let bias = self.quant_bias.get(channel).copied().unwrap_or(1.0);
        let numerator = self.quant_bias_numerator;
        let bias_adjust_vec = |q: f32x4| -> f32x4 {
            let small = q.abs().cmp_le(f32x4::splat(1.0));
            let via_bias = q * f32x4::splat(bias);
            // Unused (discarded by `blend`) on lanes where `small` holds,
            // including any lane with q == 0; the resulting Inf/NaN there is
            // inert (never read) and not a panic in Rust's float semantics.
            let via_numerator = q - f32x4::splat(numerator) / q;
            small.blend(via_bias, via_numerator)
        };

        // Phase-31: keep the candidate scoring itself in registers as f32x4
        // lanes. The previous form de-vectorized into a scalar per-lane update
        // with bounds-checked `.get()` access for every one of the sixteen
        // (candidate, lane) pairs, which the fresh Quality-mid DWARF profile
        // put at the top of the encoder's self time. The lane-parallel blend
        // applies exactly the scalar update rule — "first legal candidate with
        // strictly smaller error, or equal error and strictly smaller
        // magnitude" — in the same candidate order, so results stay
        // bit-identical to four scalar `choose` calls.
        let mut best_q = f32x4::splat(0.0);
        let mut best_err = f32x4::splat(f32::INFINITY);
        let mut best_recon = f32x4::splat(0.0);
        // Same order as `choose`'s `[0, estimate-1, estimate, estimate+1]`,
        // so the same tie rule applies.
        let candidate_slots: [f32x4; 4] = [
            f32x4::splat(0.0),
            estimate - f32x4::splat(1.0),
            estimate,
            estimate + f32x4::splat(1.0),
        ];
        // MAX_QUANT == 2^20 is exact in f32, and every candidate slot is an
        // integer of magnitude at most MAX_QUANT + 1 (clamp_round already
        // bounds a non-zero-threshold lane's `estimate` to MAX_QUANT, and a
        // zero-threshold lane's slots are 0/-1/0/1), so this float comparison
        // reproduces the scalar `|qi| > MAX_QUANT` legality skip exactly.
        #[allow(
            clippy::cast_precision_loss,
            reason = "MAX_QUANT == 2^20, exact in f32"
        )]
        let legal_bound = f32x4::splat(MAX_QUANT as f32);
        for q_vec in candidate_slots {
            let recon_vec = bias_adjust_vec(q_vec) * step;
            let err_vec = (recon_vec - target).abs();
            let take = err_vec.cmp_lt(best_err);
            let tie = err_vec.cmp_eq(best_err) & q_vec.abs().cmp_lt(best_q.abs());
            let mask = (take | tie) & q_vec.abs().cmp_le(legal_bound);
            best_err = mask.blend(err_vec, best_err);
            best_recon = mask.blend(recon_vec, best_recon);
            best_q = mask.blend(q_vec, best_q);
        }
        // A zero-threshold lane returns 0 before the candidate search in the
        // scalar path; force it after the fact.
        best_q = zero_mask.blend(f32x4::splat(0.0), best_q);
        best_recon = zero_mask.blend(f32x4::splat(0.0), best_recon);

        let mut best_q_i32 = [0i32; 4];
        let mut best_recon_f32 = [0.0f32; 4];
        for ((&q, &r), (qs, rs)) in best_q
            .to_array()
            .iter()
            .zip(best_recon.to_array().iter())
            .zip(best_q_i32.iter_mut().zip(best_recon_f32.iter_mut()))
        {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "best_q only ever holds a legal integer f32 value below 2^24"
            )]
            {
                *qs = q as i32;
            }
            *rs = r;
        }

        Ok((best_q_i32, best_recon_f32))
    }

    /// [`Self::choose`] plus [`Self::reconstruct`] for a contiguous run of
    /// HF cells `first_cell..first_cell + targets.len()` of one channel, in
    /// cell order, writing each winner to `q_out` and (when given) each
    /// reconstruction to `recon_out`.
    ///
    /// Phase 36: this is the row-oriented replacement for the per-batch
    /// [`Self::choose_lane4`] loop. One call sets up the channel's rows,
    /// bias and bounds once, then quantizes the run in vector-width chunks
    /// (eight cells on an AVX2 host, four/eight `wide` lanes otherwise) with a
    /// zero-padded final chunk instead of a scalar tail. Every lane performs
    /// the scalar rule's operations in the scalar order, so each cell's
    /// `(q, recon)` is bit-identical to a `choose`/`reconstruct` pair; the
    /// property tests below pin that against the scalar functions for every
    /// lane width available on the host.
    ///
    /// Semantics on failure are also the scalar loop's: if any cell of the
    /// run would make [`Self::choose`] fail, the run is replayed cell by cell
    /// through `choose` itself, so the returned error is exactly the first
    /// scalar error and no vector-only diagnosis leaks out. Callers that
    /// interleave a per-cell early exit with quantization (cover scoring's
    /// cutoff) therefore treat `Err` as "fall back to the scalar loop", which
    /// reproduces the exact exit/error order.
    ///
    /// # Errors
    ///
    /// As [`Self::choose`], for the first failing cell in run order.
    pub(crate) fn choose_run(
        &self,
        channel: usize,
        first_cell: usize,
        targets: &[f32],
        q_out: &mut [i32],
        recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        #[cfg(feature = "simd")]
        {
            if !self.rd_choose {
                #[cfg(target_arch = "x86_64")]
                if jpxl_core::cpu::has_avx2() {
                    // SAFETY: `choose_run_avx2` only requires that the host
                    // support AVX2, which `has_avx2` has just confirmed; its
                    // body is this type's safe generic kernel compiled for
                    // AVX2.
                    #[allow(unsafe_code)]
                    return unsafe {
                        avx2::choose_run_avx2(self, channel, first_cell, targets, q_out, recon_out)
                    };
                }
                return self.choose_run_lanes::<wide::f32x8>(
                    channel, first_cell, targets, q_out, recon_out,
                );
            }
        }
        self.choose_run_scalar(channel, first_cell, targets, q_out, recon_out)
    }

    /// The scalar reference for [`Self::choose_run`]: `choose` and
    /// `reconstruct` per cell, in order. Also the replay path the vector
    /// kernel uses to reproduce the exact scalar error.
    fn choose_run_scalar(
        &self,
        channel: usize,
        first_cell: usize,
        targets: &[f32],
        q_out: &mut [i32],
        mut recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        for (i, &target) in targets.iter().enumerate() {
            let cell = first_cell + i;
            let q = self.choose(target, channel, cell)?;
            if let Some(slot) = q_out.get_mut(i) {
                *slot = q;
            }
            if let Some(slot) = recon_out.as_deref_mut().and_then(|r| r.get_mut(i)) {
                *slot = self.reconstruct(q, channel, cell);
            }
        }
        Ok(())
    }

    /// [`Self::choose`] plus [`Self::reconstruct`] over explicit cells
    /// (`cells[i]` for `targets[i]`), the indexed sibling of
    /// [`Self::choose_run`] for walks whose cells are not contiguous (the HF
    /// CfL factor pricing folds larger transforms onto an 8x8 grid). Same
    /// results, same failure semantics: on any failing cell the list is
    /// replayed cell by cell through `choose`, so the error is the first
    /// scalar one.
    ///
    /// # Errors
    ///
    /// As [`Self::choose`], for the first failing cell in list order.
    pub(crate) fn choose_cells(
        &self,
        channel: usize,
        targets: &[f32],
        cells: &[usize],
        q_out: &mut [i32],
        recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        #[cfg(feature = "simd")]
        {
            if !self.rd_choose {
                #[cfg(target_arch = "x86_64")]
                if jpxl_core::cpu::has_avx2() {
                    // SAFETY: `choose_cells_avx2` only requires that the host
                    // support AVX2, which `has_avx2` has just confirmed; its
                    // body is this type's safe generic kernel compiled for
                    // AVX2.
                    #[allow(unsafe_code)]
                    return unsafe {
                        avx2::choose_cells_avx2(self, channel, targets, cells, q_out, recon_out)
                    };
                }
                return self
                    .choose_cells_lanes::<wide::f32x8>(channel, targets, cells, q_out, recon_out);
            }
        }
        self.choose_cells_scalar(channel, targets, cells, q_out, recon_out)
    }

    /// The scalar reference for [`Self::choose_cells`].
    fn choose_cells_scalar(
        &self,
        channel: usize,
        targets: &[f32],
        cells: &[usize],
        q_out: &mut [i32],
        mut recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        for (i, (&target, &cell)) in targets.iter().zip(cells.iter()).enumerate() {
            let q = self.choose(target, channel, cell)?;
            if let Some(slot) = q_out.get_mut(i) {
                *slot = q;
            }
            if let Some(slot) = recon_out.as_deref_mut().and_then(|r| r.get_mut(i)) {
                *slot = self.reconstruct(q, channel, cell);
            }
        }
        Ok(())
    }

    /// The per-channel constants the vector kernel hoists out of its chunk
    /// loop. Built once per [`Self::choose_run`] / [`Self::choose_cells`].
    #[cfg(feature = "simd")]
    #[inline(always)]
    fn lane_constants<V: jpxl_core::simd::F32Vec>(&self, channel: usize) -> LaneConstants<V> {
        LaneConstants {
            bias: V::splat(self.quant_bias.get(channel).copied().unwrap_or(1.0)),
            numerator: V::splat(self.quant_bias_numerator),
            one: V::splat(1.0),
            zero: V::splat(0.0),
            inf: V::splat(f32::INFINITY),
            all_set: V::splat(f32::from_bits(u32::MAX)),
            // MAX_QUANT == 2^20 is exact in f32; see `choose_cells4`.
            #[allow(
                clippy::cast_precision_loss,
                reason = "MAX_QUANT == 2^20, exact in f32"
            )]
            legal_bound: V::splat(MAX_QUANT as f32),
            half_magnitude: V::splat(0.5),
            sign_bit: V::splat(-0.0),
        }
    }

    /// One vector chunk of the nearest rule: `(q, recon)` per lane for the
    /// given targets, steps and zero thresholds, or `None` when any lane
    /// would make the scalar [`Self::choose`] fail (a degenerate step, a
    /// non-finite quotient, or an estimate beyond `MAX_QUANT` on a lane the
    /// zero shortcut did not settle). Callers then replay the scalar path.
    ///
    /// Mirrors [`Self::choose_cells4`]'s per-lane logic exactly: the
    /// zero-threshold shortcut, `clamp_round`'s ties-away rounding through
    /// truncation, the `[0, estimate-1, estimate, estimate+1]` candidate order
    /// with the "strictly smaller error, else equal error and strictly smaller
    /// magnitude" update rule, and the `|q| <= MAX_QUANT` legality skip.
    #[cfg(feature = "simd")]
    #[inline(always)]
    fn choose_chunk_lanes<V: jpxl_core::simd::F32Vec>(
        k: &LaneConstants<V>,
        target: V,
        step: V,
        thr: V,
    ) -> Option<(V, V)> {
        // A degenerate step is a scalar error at that cell.
        let step_ok = step.cmp_gt(k.zero).and(step.abs().cmp_lt(k.inf));
        if !step_ok.all() {
            return None;
        }
        let zero_lane = target.abs().cmp_le(thr);
        if zero_lane.all() {
            return Some((k.zero, k.zero));
        }
        let quotient = target / step;
        let half = k.half_magnitude.or(quotient.and(k.sign_bit));
        let estimate = (quotient + half).trunc();
        // `clamp_round` errors on a non-finite quotient or an estimate beyond
        // MAX_QUANT -- only for lanes the zero shortcut did not already settle.
        let not_finite = quotient.abs().cmp_lt(k.inf).andnot(k.all_set);
        let too_big = estimate.abs().cmp_gt(k.legal_bound);
        if zero_lane.andnot(not_finite.or(too_big)).any() {
            return None;
        }

        let mut best_q = k.zero;
        let mut best_err = k.inf;
        let mut best_recon = k.zero;
        let candidates = [k.zero, estimate - k.one, estimate, estimate + k.one];
        for q_vec in candidates {
            let small = q_vec.abs().cmp_le(k.one);
            let via_bias = q_vec * k.bias;
            let via_numerator = q_vec - k.numerator / q_vec;
            let recon_vec = small.blend(via_bias, via_numerator) * step;
            let err_vec = (recon_vec - target).abs();
            let take_it = err_vec.cmp_lt(best_err);
            let tie = err_vec
                .cmp_eq(best_err)
                .and(q_vec.abs().cmp_lt(best_q.abs()));
            let mask = take_it.or(tie).and(q_vec.abs().cmp_le(k.legal_bound));
            best_err = mask.blend(err_vec, best_err);
            best_recon = mask.blend(recon_vec, best_recon);
            best_q = mask.blend(q_vec, best_q);
        }
        Some((
            zero_lane.blend(k.zero, best_q),
            zero_lane.blend(k.zero, best_recon),
        ))
    }

    /// Writes one chunk's results: the whole vector when the chunk is full,
    /// or the first `take` lanes of a padded final chunk.
    #[cfg(feature = "simd")]
    #[inline(always)]
    #[allow(
        clippy::indexing_slicing,
        reason = "callers pass `i + take <= len` for both outputs; see choose_run_lanes"
    )]
    fn store_chunk_lanes<V: jpxl_core::simd::F32Vec>(
        best_q: V,
        best_recon: V,
        i: usize,
        take: usize,
        q_out: &mut [i32],
        recon_out: Option<&mut [f32]>,
    ) {
        if take == V::LANES {
            best_q.store_trunc_i32(&mut q_out[i..]);
            if let Some(recon) = recon_out {
                best_recon.store(&mut recon[i..]);
            }
        } else {
            let mut q_chunk = [0i32; MAX_RUN_LANES];
            best_q.store_trunc_i32(&mut q_chunk);
            q_out[i..i + take].copy_from_slice(&q_chunk[..take]);
            if let Some(recon) = recon_out {
                let mut recon_chunk = [0.0f32; MAX_RUN_LANES];
                best_recon.store(&mut recon_chunk);
                recon[i..i + take].copy_from_slice(&recon_chunk[..take]);
            }
        }
    }

    /// The vector kernel behind [`Self::choose_run`], generic over the lane
    /// type. Only the nearest rule is vectorised (`rd_choose` takes the
    /// scalar path before reaching here). A short final chunk is padded with
    /// cells that trivially take the zero shortcut (target 0, step 1,
    /// threshold 1) and whose results are dropped.
    #[cfg(feature = "simd")]
    #[inline(always)]
    #[allow(
        clippy::indexing_slicing,
        reason = "every index below is inside `first_cell..first_cell + n`, which the \
                  range check at the top proves lies within both rows and `q_out`; \
                  bounds checks here would only be noise"
    )]
    fn choose_run_lanes<V: jpxl_core::simd::F32Vec>(
        &self,
        channel: usize,
        first_cell: usize,
        targets: &[f32],
        q_out: &mut [i32],
        mut recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        debug_assert!(
            V::LANES <= MAX_RUN_LANES,
            "run kernel pads to at most 8 lanes"
        );
        let n = targets.len();
        let (Some(steps_row), Some(thr_row)) =
            (self.steps.get(channel), self.zero_threshold.get(channel))
        else {
            return self.choose_run_scalar(channel, first_cell, targets, q_out, recon_out);
        };
        if first_cell.saturating_add(n) > steps_row.len().min(thr_row.len())
            || q_out.len() < n
            || recon_out.as_deref().is_some_and(|r| r.len() < n)
        {
            // Out-of-range cells are a scalar error (`step_at` reads 0 there);
            // let the scalar path report it exactly.
            return self.choose_run_scalar(channel, first_cell, targets, q_out, recon_out);
        }
        let k = self.lane_constants::<V>(channel);
        let mut pad_targets = [0.0f32; MAX_RUN_LANES];
        let mut pad_steps = [1.0f32; MAX_RUN_LANES];
        let mut pad_thr = [1.0f32; MAX_RUN_LANES];

        let mut i = 0usize;
        while i < n {
            let cell = first_cell + i;
            let take = V::LANES.min(n - i);
            let (target, step, thr) = if take == V::LANES {
                (
                    V::load(&targets[i..]),
                    V::load(&steps_row[cell..]),
                    V::load(&thr_row[cell..]),
                )
            } else {
                pad_targets[..take].copy_from_slice(&targets[i..i + take]);
                pad_steps[..take].copy_from_slice(&steps_row[cell..cell + take]);
                pad_thr[..take].copy_from_slice(&thr_row[cell..cell + take]);
                pad_targets[take..].fill(0.0);
                pad_steps[take..].fill(1.0);
                pad_thr[take..].fill(1.0);
                (
                    V::load(&pad_targets),
                    V::load(&pad_steps),
                    V::load(&pad_thr),
                )
            };
            let Some((best_q, best_recon)) = Self::choose_chunk_lanes(&k, target, step, thr) else {
                return self.choose_run_scalar(channel, first_cell, targets, q_out, recon_out);
            };
            Self::store_chunk_lanes(best_q, best_recon, i, take, q_out, recon_out.as_deref_mut());
            i += take;
        }
        Ok(())
    }

    /// The vector kernel behind [`Self::choose_cells`]: as
    /// [`Self::choose_run_lanes`], with the steps and thresholds gathered per
    /// explicit cell index.
    #[cfg(feature = "simd")]
    #[inline(always)]
    #[allow(
        clippy::indexing_slicing,
        reason = "every index below is inside `..n`, and `n` is bounded by every slice's \
                  length at the top; bounds checks here would only be noise"
    )]
    fn choose_cells_lanes<V: jpxl_core::simd::F32Vec>(
        &self,
        channel: usize,
        targets: &[f32],
        cells: &[usize],
        q_out: &mut [i32],
        mut recon_out: Option<&mut [f32]>,
    ) -> Result<()> {
        debug_assert!(
            V::LANES <= MAX_RUN_LANES,
            "run kernel pads to at most 8 lanes"
        );
        let n = targets.len().min(cells.len());
        let (Some(steps_row), Some(thr_row)) =
            (self.steps.get(channel), self.zero_threshold.get(channel))
        else {
            return self.choose_cells_scalar(channel, targets, cells, q_out, recon_out);
        };
        let in_range = steps_row.len().min(thr_row.len());
        if q_out.len() < n
            || recon_out.as_deref().is_some_and(|r| r.len() < n)
            || cells[..n].iter().any(|&c| c >= in_range)
        {
            return self.choose_cells_scalar(channel, targets, cells, q_out, recon_out);
        }
        let k = self.lane_constants::<V>(channel);
        let mut g_targets = [0.0f32; MAX_RUN_LANES];
        let mut g_steps = [1.0f32; MAX_RUN_LANES];
        let mut g_thr = [1.0f32; MAX_RUN_LANES];

        let mut i = 0usize;
        while i < n {
            let take = V::LANES.min(n - i);
            for lane in 0..take {
                let cell = cells[i + lane];
                g_targets[lane] = targets[i + lane];
                g_steps[lane] = steps_row[cell];
                g_thr[lane] = thr_row[cell];
            }
            g_targets[take..].fill(0.0);
            g_steps[take..].fill(1.0);
            g_thr[take..].fill(1.0);
            let (target, step, thr) = (V::load(&g_targets), V::load(&g_steps), V::load(&g_thr));
            let Some((best_q, best_recon)) = Self::choose_chunk_lanes(&k, target, step, thr) else {
                return self.choose_cells_scalar(channel, targets, cells, q_out, recon_out);
            };
            Self::store_chunk_lanes(best_q, best_recon, i, take, q_out, recon_out.as_deref_mut());
            i += take;
        }
        Ok(())
    }

    /// [`Self::choose_lane4`] without the `simd` feature: four independent
    /// scalar [`Self::choose`] calls. Callers do not need to feature-gate.
    #[cfg(not(feature = "simd"))]
    #[allow(
        dead_code,
        reason = "Phase 36 moved production callers to `choose_run`; kept as the \
                  four-cell contiguous reference the lane tests compare against"
    )]
    pub(crate) fn choose_lane4(
        &self,
        channel: usize,
        targets: [f32; 4],
        cell_base: usize,
    ) -> Result<([i32; 4], [f32; 4])> {
        self.choose_cells4(
            channel,
            targets,
            [cell_base, cell_base + 1, cell_base + 2, cell_base + 3],
        )
    }

    /// Scalar fallback for [`Self::choose_cells4`].
    #[cfg(not(feature = "simd"))]
    pub(crate) fn choose_cells4(
        &self,
        channel: usize,
        targets: [f32; 4],
        cells: [usize; 4],
    ) -> Result<([i32; 4], [f32; 4])> {
        let mut q = [0i32; 4];
        let mut recon = [0.0f32; 4];
        for (i, &cell) in cells.iter().enumerate() {
            let target = targets.get(i).copied().unwrap_or(0.0);
            let qi = self.choose(target, channel, cell)?;
            if let (Some(qs), Some(rs)) = (q.get_mut(i), recon.get_mut(i)) {
                *qs = qi;
                *rs = self.reconstruct(qi, channel, cell);
            }
        }
        Ok((q, recon))
    }

    /// The integer whose reconstruction is nearest `target`.
    ///
    /// Candidates come from the linear estimate — the bias adjustment is a
    /// small perturbation, never a sign change — plus zero, which the linear
    /// estimate can miss when `quant_bias` shrinks `±1` below half a step.
    /// Ties go to the smaller magnitude, so a coefficient that reconstructs
    /// equally well as `0` or `±1` costs the fewest bits.
    ///
    /// Phase-1: precomputed steps, exact zero early-out (output-identical),
    /// and optional `wide` comparison of the four candidates.
    ///
    /// # Errors
    ///
    /// [`PolicyError::Unsupported`] if the step is degenerate or the target
    /// needs an integer outside [`MAX_QUANT`].
    pub fn choose(&self, target: f32, channel: usize, cell: usize) -> Result<i32> {
        crate::diagnostics::note_choose();
        let step = self.step_at(channel, cell);
        if !(step.is_finite() && step > 0.0) {
            return Err(PolicyError::Unsupported {
                what: "a degenerate HF quantization step",
            });
        }
        // Exact zero shortcut: |target| <= 0.5 * quant_bias * step ⇒ zero
        // reconstructs at least as close as ±1 and wins ties by magnitude.
        //
        // Only sound under the nearest rule. Rate-distortion choice widens the
        // dead zone strictly (zero is the only candidate that costs no bits),
        // so the shortcut would still return the right answer *inside* the
        // threshold — but taking it would skip the wider zeroing the mode
        // exists for, so the RD path runs the full comparison.
        let rd = self.rd_weight(channel, cell);
        let thr = self
            .zero_threshold
            .get(channel)
            .and_then(|t| t.get(cell).copied())
            .unwrap_or(0.0);
        if rd.is_none() && target.abs() <= thr {
            return Ok(0);
        }

        let estimate = clamp_round(target / step)?;
        let candidates = [0, estimate - 1, estimate, estimate + 1];

        if let Some(rd) = rd {
            let mut best = 0i32;
            let mut best_cost = f32::INFINITY;
            for q in candidates {
                if q.abs() > MAX_QUANT {
                    continue;
                }
                let error = self.bias_adjust(q, channel) * step - target;
                let cost = Self::rd_cost(q, error, rd);
                // Same tie rule as the nearest path: equal cost prefers the
                // smaller magnitude, so the choice stays deterministic and
                // biased toward cheaper symbols.
                if cost < best_cost || (cost == best_cost && q.abs() < best.abs()) {
                    best = q;
                    best_cost = cost;
                }
            }
            return Ok(best);
        }

        #[cfg(feature = "simd")]
        {
            use wide::f32x4;
            let mut recon = [0.0f32; 4];
            let mut legal = [false; 4];
            for (&q, (rec, leg)) in candidates
                .iter()
                .zip(recon.iter_mut().zip(legal.iter_mut()))
            {
                if q.abs() > MAX_QUANT {
                    *rec = f32::INFINITY;
                    *leg = false;
                } else {
                    *rec = self.bias_adjust(q, channel) * step;
                    *leg = true;
                }
            }
            let r = f32x4::new(recon);
            let t = f32x4::splat(target);
            let err = (r - t).abs().to_array();
            let mut best = 0i32;
            let mut best_error = f32::INFINITY;
            for ((&q, &error), &legal_flag) in candidates.iter().zip(err.iter()).zip(legal.iter()) {
                if !legal_flag {
                    continue;
                }
                if error < best_error || (error == best_error && q.abs() < best.abs()) {
                    best = q;
                    best_error = error;
                }
            }
            Ok(best)
        }

        #[cfg(not(feature = "simd"))]
        {
            let mut best = 0i32;
            let mut best_error = f32::INFINITY;
            for q in candidates {
                if q.abs() > MAX_QUANT {
                    continue;
                }
                let error = (self.bias_adjust(q, channel) * step - target).abs();
                if error < best_error || (error == best_error && q.abs() < best.abs()) {
                    best = q;
                    best_error = error;
                }
            }
            Ok(best)
        }
    }

    /// S8 Phase C (AKR source `outside-advice-2026-08-06` §8's "lower bound to prune"
    /// primitive; `jpegxl-rs.work.arch-s8-full-redesign-scoped`): a cheap,
    /// *provable* lower bound on one coefficient's contribution to the
    /// `residual_bits(choose(target))` (rate) and
    /// `(reconstruct(choose(target)) - target)^2` (distortion) terms
    /// `block_cost_bounded` sums — computed **without** [`Self::choose`]'s
    /// 4-candidate search.
    ///
    /// Two cases, both provable from the same zero-threshold [`Self::choose`]
    /// already uses as its own exact fast path:
    /// - `|target| <= threshold`: the cell is *guaranteed* to quantize to
    ///   zero (this is the exact condition `choose` tests), so both returned
    ///   numbers are **exact**, not approximate — `0` bits and the true
    ///   distortion `target^2` (`reconstruct(0, ..) == 0.0`).
    /// - `|target| > threshold`: the cell is guaranteed *nonzero*. The
    ///   cheapest any nonzero symbol can cost is `2` bits (see
    ///   `residual_bits`, `q = ±1`); the true count could be higher, so `2`
    ///   is a genuine lower bound, not an estimate of the real value.
    ///   Distortion floor is `0.0` — true but uninformative; nothing cheaper
    ///   than the exact 4-candidate search bounds a nonzero cell's error
    ///   usefully (AKR source `outside-advice-2026-08-06` §8 finds the same limit: rate
    ///   is a discrete, non-smooth function of the quantized integer, so a
    ///   *tight* bound needs the per-cell magnitude data `choose` itself
    ///   uses — this returns a *safe*, not a *tight*, bound).
    ///
    /// Error semantics mirror [`Self::choose`] exactly (same degenerate-step
    /// and out-of-range checks, on the same inputs) so that whether or not a
    /// caller uses this bound to skip calling `choose` at all, the two paths
    /// agree on when a target is legal.
    ///
    /// # Errors
    ///
    /// As [`Self::choose`].
    pub fn cell_lower_bound(&self, target: f32, channel: usize, cell: usize) -> Result<(u64, f64)> {
        if !target.is_finite() {
            return Err(PolicyError::Unsupported {
                what: "a non-finite quantization target",
            });
        }
        let step = self.step_at(channel, cell);
        if !(step.is_finite() && step > 0.0) {
            return Err(PolicyError::Unsupported {
                what: "a degenerate HF quantization step",
            });
        }
        let thr = self
            .zero_threshold
            .get(channel)
            .and_then(|t| t.get(cell).copied())
            .unwrap_or(0.0);
        let abs_target = target.abs();
        if abs_target <= thr {
            let t = f64::from(target);
            return Ok((0, t * t));
        }
        // Guaranteed nonzero: fast range guard avoids the scalar `target / step`
        // division on 99.999%+ of coefficients where `|target| << MAX_QUANT * step`,
        // falling back to exact `round` near the boundary to preserve identical
        // error semantics.
        #[allow(
            clippy::cast_precision_loss,
            reason = "MAX_QUANT == 2^20, exact in f32"
        )]
        let max_quant_f = MAX_QUANT as f32;
        if abs_target > (max_quant_f - 1.0) * step {
            let estimate = (target / step).round();
            if estimate.abs() > max_quant_f {
                return Err(PolicyError::Unsupported {
                    what: "a coefficient outside the quantizer's working range",
                });
            }
        }
        Ok((2, 0.0))
    }
}

/// I.5.3's `pow(0.8, qm_scale - 2)`, exactly as the decoder computes it.
fn qm_multiplier(qm_scale: u32) -> f32 {
    let exponent = i32::try_from(qm_scale).unwrap_or(2) - 2;
    0.8f32.powi(exponent)
}

/// I.6's `kX` and `kB` with the I.2.3 defaults and neutral signalled factors.
///
/// Returned as a pair so a caller cannot apply one and forget the other.
#[must_use]
pub const fn neutral_cfl_factors() -> (f32, f32) {
    (BASE_CORRELATION_X, BASE_CORRELATION_B)
}

/// I.2.3's default `colour_factor`: the divisor I.6 turns a stored factor into
/// a correlation coefficient with. Slice 15 keeps it at the default so the
/// searched quantity is the biased factor alone, in a space every decoder
/// reads the same way.
pub const DEFAULT_COLOUR_FACTOR: u32 = 84;

/// I.6's `k = base_correlation + factor / colour_factor`, computed the way the
/// decoder computes it: the division is done in `f32`, from the same integer
/// the wire carries, so the encoder's `k` is bit-identical to the one the
/// decoder will apply.
#[must_use]
pub fn cfl_multiplier(base: f32, factor: i32, colour_factor: u32) -> f32 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "colour_factor and the searched factor stay far inside f32's \
                  exact-integer range, mirroring the decoder's own widening"
    )]
    let ratio = factor as f32 / colour_factor as f32;
    base + ratio
}

/// The least-squares seed of one channel against luma, as sufficient
/// statistics of the unquantized residual `C - k*Y`
/// (`Encoder-plan1.md` §8).
///
/// The residual energy of a candidate correlation coefficient `k` is
/// `Σ(C - k·Y)² = ΣC² - 2k·ΣYC + k²·ΣY²`, so the three running sums are all a
/// seed calculation needs: every candidate is then an `O(1)` parabola
/// evaluation, not a re-scan of the coefficients. The policy layer follows
/// this regression with a separate integer refinement through reconstructed
/// `dY` and the exact quantizer arithmetic.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CflAccumulator {
    s_yy: f64,
    s_yc: f64,
    s_cc: f64,
}

impl CflAccumulator {
    /// Adds one `(unquantized Y, unquantized channel coefficient)` pair.
    pub fn add(&mut self, y: f32, coeff: f32) {
        let y = f64::from(y);
        let c = f64::from(coeff);
        self.s_yy += y * y;
        self.s_yc += y * c;
        self.s_cc += c * c;
    }

    /// Adds a weighted `(d_y, source)` pair for sample-domain / CSF weighted
    /// least-squares regression (`Σ w * (C - k * dY)^2`).
    pub fn add_weighted(&mut self, y: f32, coeff: f32, weight: f64) {
        if !(weight.is_finite() && weight > 0.0) {
            return;
        }
        let y = f64::from(y);
        let c = f64::from(coeff);
        self.s_yy += weight * y * y;
        self.s_yc += weight * y * c;
        self.s_cc += weight * c * c;
    }

    /// Residual energy `Σ(C - k·Y)²` at a given `k`.
    fn residual_energy(&self, k: f64) -> f64 {
        self.s_cc - 2.0 * k * self.s_yc + k * k * self.s_yy
    }

    /// The integer factor in `[lo, hi]` whose correlation coefficient
    /// minimizes the residual energy, refining in the wire's representable
    /// space rather than rounding a float.
    ///
    /// The energy is convex in `k`, and `k` is affine in the factor, so the
    /// least-squares optimum's integer neighbours bracket the best factor;
    /// the neutral factor `0` is always among the candidates and wins every
    /// tie. That tie rule is what makes an already-decorrelated channel —
    /// grayscale's `X ≡ 0` and `B ≡ Y` — degenerate to exactly the neutral
    /// factor, byte for byte.
    #[must_use]
    pub fn best_factor(&self, base: f32, colour_factor: u32, lo: i32, hi: i32) -> i32 {
        if self.s_yy <= 0.0 {
            // No luma energy to correlate against: nothing to subtract.
            return 0;
        }
        let k_ls = self.s_yc / self.s_yy;
        let star = (k_ls - f64::from(base)) * f64::from(colour_factor);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "star is finite here (s_yy > 0), and the result is clamped \
                      into [lo, hi] before use"
        )]
        let centre = star.round() as i64;
        let mut best: Option<(i32, f64)> = None;
        // The floor/ceil of the continuous optimum bracket the best integer;
        // widen by one on each side against float slack, and always weigh the
        // neutral factor so the degenerate case cannot drift off zero.
        for delta in [-2i64, -1, 0, 1, 2] {
            let cand = centre.saturating_add(delta);
            let cand = i32::try_from(cand.clamp(i64::from(lo), i64::from(hi))).unwrap_or(0);
            consider(&mut best, cand, self, base, colour_factor);
        }
        consider(&mut best, 0, self, base, colour_factor);
        best.map_or(0, |(factor, _)| factor)
    }
}

#[inline]
fn previous_nonzero_position(
    quant: &[i32],
    order: &[u32],
    first: usize,
    before: usize,
) -> Option<usize> {
    let end = before.min(order.len());
    (first..end).rev().find(|&position| {
        order
            .get(position)
            .and_then(|&cell| quant.get(cell as usize))
            .copied()
            .unwrap_or(0)
            != 0
    })
}

/// Keeps the lower-energy candidate, breaking ties toward the smaller
/// magnitude and then toward zero (the neutral factor).
fn consider(
    best: &mut Option<(i32, f64)>,
    cand: i32,
    acc: &CflAccumulator,
    base: f32,
    colour_factor: u32,
) {
    let k = f64::from(cfl_multiplier(base, cand, colour_factor));
    let energy = acc.residual_energy(k);
    let better = match *best {
        None => true,
        Some((factor, best_energy)) => {
            energy < best_energy || (energy == best_energy && cand.abs() < factor.abs())
        }
    };
    if better {
        *best = Some((cand, energy));
    }
}

/// Rounds to the nearest integer and rejects anything past [`MAX_QUANT`].
fn clamp_round(v: f32) -> Result<i32> {
    if !v.is_finite() {
        return Err(PolicyError::Unsupported {
            what: "a non-finite quantization target",
        });
    }
    // Rust's float-to-int cast truncates toward zero. Moving a finite value by
    // half a unit first therefore implements `f32::round`'s ties-away rule
    // without a libm `roundf` call. Around MAX_QUANT (2^20), 0.5 is exactly
    // representable, so the adjustment and the resulting integer are exact.
    let adjusted = if v.is_sign_negative() {
        v - 0.5
    } else {
        v + 0.5
    };
    #[allow(
        clippy::cast_possible_truncation,
        reason = "finite float casts are defined and the result is range-checked immediately below"
    )]
    let value = adjusted as i32;
    if value.unsigned_abs() > MAX_QUANT.unsigned_abs() {
        return Err(PolicyError::Unsupported {
            what: "a coefficient outside the quantizer's working range",
        });
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lf_quantizer_inverts_its_own_reconstruction() {
        let q = LfQuantizer::new(4096, 16, 0);
        for channel in 0..NUM_CHANNELS {
            for step in -40i32..=40 {
                let target = q.reconstruct(step, channel);
                assert_eq!(
                    q.quantize(target, channel).expect("in range"),
                    step,
                    "channel {channel} step {step}"
                );
            }
        }
    }

    #[test]
    fn the_lf_multipliers_order_the_channels_x_y_b() {
        // G.1.2's defaults are 1/32, 1/4, 1/2, so Y's step is eight times X's
        // and B's is sixteen times X's: chroma is quantized far more coarsely.
        let q = LfQuantizer::new(4096, 16, 0);
        let x = q.reconstruct(1, 0);
        let y = q.reconstruct(1, 1);
        let b = q.reconstruct(1, 2);
        assert!((y / x - 8.0).abs() < 1e-3, "{x} {y}");
        assert!((b / x - 16.0).abs() < 1e-3, "{x} {b}");
    }

    #[test]
    fn extra_precision_divides_the_lf_step() {
        let coarse = LfQuantizer::new(4096, 16, 0);
        let fine = LfQuantizer::new(4096, 16, 2);
        assert!((coarse.reconstruct(1, 1) / fine.reconstruct(1, 1) - 4.0).abs() < 1e-4);
    }

    #[test]
    fn checked_round_matches_f32_round_across_ties_and_working_range() {
        let offsets = [-0.75f32, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75];
        for integer in (-MAX_QUANT..=MAX_QUANT).step_by(257) {
            #[allow(
                clippy::cast_precision_loss,
                reason = "MAX_QUANT == 2^20, so every sampled integer is exact in f32"
            )]
            let base = integer as f32;
            for offset in offsets {
                let value = base + offset;
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "the expected value is range-checked before conversion"
                )]
                let expected = value.round() as i32;
                let actual = clamp_round(value);
                if expected.unsigned_abs() > MAX_QUANT.unsigned_abs() {
                    assert!(actual.is_err(), "{value}");
                } else {
                    assert_eq!(actual.expect("in range"), expected, "{value}");
                }
            }
        }
    }

    #[test]
    fn the_hf_quantizer_never_reconstructs_further_than_a_naive_rounding_would() {
        let q = HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults");
        for channel in 0..NUM_CHANNELS {
            for cell in 1..DCT8X8_CELLS {
                let step = q.reconstruct(1, channel, cell) / 0.945;
                for numerator in -12i32..=12 {
                    let target = step * (numerator as f32) / 4.0;
                    let chosen = q.choose(target, channel, cell).expect("in range");
                    let chosen_error = (q.reconstruct(chosen, channel, cell) - target).abs();
                    for other in [chosen - 1, chosen + 1, 0] {
                        let other_error = (q.reconstruct(other, channel, cell) - target).abs();
                        assert!(
                            chosen_error <= other_error + 1e-6,
                            "c{channel} cell{cell} target {target}: chose {chosen} \
                             (err {chosen_error}) over {other} (err {other_error})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_zero_target_quantizes_to_zero_in_every_channel_and_cell() {
        let q = HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults");
        for channel in 0..NUM_CHANNELS {
            for cell in 0..DCT8X8_CELLS {
                assert_eq!(q.choose(0.0, channel, cell).expect("in range"), 0);
                assert_eq!(q.reconstruct(0, channel, cell), 0.0);
            }
        }
    }

    #[test]
    #[expect(
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        reason = "the fixture writes three known positions of a fixed 64-cell array and \
                  DCT8X8_CELLS is the constant 64"
    )]
    fn trailing_truncation_reports_dropped_cells_in_reverse_order_without_storage() {
        let mut q = HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults");
        q.install_rd_weights(false, |_, _| 1.0);
        let order: Vec<u32> = (0..DCT8X8_CELLS as u32).collect();
        let mut quant = vec![0; DCT8X8_CELLS];
        quant[5] = 1;
        quant[9] = -2;
        quant[63] = 3;
        let mut dropped_cells = Vec::new();

        let dropped = q.truncate_trailing(
            1,
            &mut quant,
            &order,
            1,
            1.0,
            |_| 0.0,
            |cell| dropped_cells.push(cell),
        );

        assert_eq!(dropped, 3);
        assert_eq!(dropped_cells, [63, 9, 5]);
        assert!(quant.iter().all(|&coefficient| coefficient == 0));
    }

    #[test]
    fn quantize_lane_matches_scalar_choose_across_llf_edges_and_row_tails() {
        for transform in [
            TransformType::Dct8x8,
            TransformType::Dct16x16,
            TransformType::Dct32x32,
        ] {
            let q = HfQuantizer::new(transform, 4096, 1, 2, 2).expect("defaults");
            let side = transform.sample_cols();
            let n = transform.block_dims().0;
            let cells = side * side;
            for channel in 0..NUM_CHANNELS {
                let coeffs: Vec<f32> = (0..cells)
                    .map(|cell| {
                        let signed = i32::try_from(cell % 13).unwrap_or(0) - 6;
                        #[allow(
                            clippy::cast_precision_loss,
                            reason = "the test pattern is bounded to -6..=6"
                        )]
                        let signed = signed as f32;
                        q.step(channel, cell) * signed * 0.37
                    })
                    .collect();
                let expected: Vec<i32> = coeffs
                    .iter()
                    .enumerate()
                    .map(|(cell, &target)| {
                        if cell % side < n && cell / side < n {
                            Ok(0)
                        } else {
                            q.choose(target, channel, cell)
                        }
                    })
                    .collect::<Result<_>>()
                    .expect("scalar reference");
                let expected_recon: Vec<u32> = expected
                    .iter()
                    .enumerate()
                    .map(|(cell, &qi)| q.reconstruct(qi, channel, cell).to_bits())
                    .collect();
                let mut actual = vec![i32::MIN; cells];
                let mut recon = vec![f32::NAN; cells];
                q.quantize_lane_with_recon(
                    channel,
                    &coeffs,
                    &mut actual,
                    Some(&mut recon),
                    side,
                    n,
                    true,
                )
                .expect("lane quantization");
                assert_eq!(actual, expected, "{transform:?} channel {channel}");
                let actual_recon: Vec<u32> = recon.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    actual_recon, expected_recon,
                    "{transform:?} channel {channel} recon"
                );

                // skip_llf = false: the whole lane is one HF run, including
                // the top-left cells that skip_llf would have forced to zero.
                let expected_full: Vec<i32> = coeffs
                    .iter()
                    .enumerate()
                    .map(|(cell, &target)| q.choose(target, channel, cell))
                    .collect::<Result<_>>()
                    .expect("full-lane scalar reference");
                let mut actual_full = vec![i32::MIN; cells];
                q.quantize_lane(channel, &coeffs, &mut actual_full, side, n, false)
                    .expect("full-lane quantization");
                assert_eq!(
                    actual_full, expected_full,
                    "{transform:?} channel {channel} skip_llf=false"
                );
            }
        }
    }

    #[test]
    fn the_dc_weight_of_dct8x8_is_the_coarsest_and_high_frequencies_are_finer() {
        // The I.2.5 DCT8x8 weights fall with distance from (0, 0), so the
        // dequantization matrix — their reciprocal — rises: one quantization
        // step reconstructs to a *larger* value at high frequency.
        let q = HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults");
        for channel in 0..NUM_CHANNELS {
            let low = q.reconstruct(1, channel, 1);
            let high = q.reconstruct(1, channel, 63);
            assert!(high > low, "channel {channel}: {low} then {high}");
        }
    }

    #[test]
    fn hf_mul_scales_every_step_together() {
        let one = HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults");
        let four = HfQuantizer::new(TransformType::Dct8x8, 4096, 4, 2, 2).expect("defaults");
        for cell in [1usize, 9, 63] {
            let ratio = one.reconstruct(2, 1, cell) / four.reconstruct(2, 1, cell);
            assert!((ratio - 4.0).abs() < 1e-3, "cell {cell}: {ratio}");
        }
    }

    #[test]
    fn the_qm_scale_is_neutral_at_two_and_shrinks_above_it() {
        assert!((qm_multiplier(2) - 1.0).abs() < 1e-7);
        assert!((qm_multiplier(3) - 0.8).abs() < 1e-6);
        assert!((qm_multiplier(1) - 1.25).abs() < 1e-6);
    }

    #[test]
    fn an_unreachable_target_is_refused_rather_than_clamped() {
        let q = HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults");
        assert!(q.choose(f32::INFINITY, 1, 1).is_err());
        assert!(q.choose(1e30, 1, 1).is_err());
        let lf = LfQuantizer::new(4096, 16, 0);
        assert!(lf.quantize(f32::NAN, 1).is_err());
    }

    /// Phase-3 safety net (outside-advice.md §8's contrast with a closed-form
    /// summary score): `choose_lane4` must be bit-identical to four
    /// independent `choose` calls, exhaustively, before `block_cost_bounded`
    /// is allowed to use it. Every target pattern below is deliberately
    /// chosen to stress a specific boundary: exactly at / just inside / just
    /// outside the zero threshold, exact half-integer ties, the `|q|<=1`
    /// bias-adjust branch edge, and both sides of `MAX_QUANT`.
    #[cfg(feature = "simd")]
    #[test]
    fn choose_lane4_is_bit_identical_to_four_scalar_choose_calls() {
        let quantizers = [
            HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults"),
            HfQuantizer::new(TransformType::Dct8x8, 4096, 4, 2, 2).expect("hf_mul 4"),
            HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 1, 3).expect("asymmetric qm"),
            HfQuantizer::new(TransformType::Dct16x16, 4096, 1, 2, 2).expect("dct16"),
            HfQuantizer::new(TransformType::Dct32x32, 8192, 1, 2, 2).expect("dct32, coarse scale"),
            HfQuantizer::new(TransformType::Dct8x8, u32::from(u16::MAX), 1, 2, 2)
                .expect("very fine global_scale (small steps)"),
        ];

        for q in &quantizers {
            let cells = q.steps[0].len();
            for channel in 0..NUM_CHANNELS {
                for cell_base in 0..cells.saturating_sub(3) {
                    // One representative step, to build target patterns that
                    // land relative to *this* lane's own scale.
                    let step = q.step(channel, cell_base);
                    if !(step.is_finite() && step > 0.0) {
                        continue;
                    }
                    let thr = q
                        .zero_threshold
                        .get(channel)
                        .and_then(|t| t.get(cell_base).copied())
                        .unwrap_or(0.0);
                    let patterns: [[f32; 4]; 10] = [
                        [0.0, 0.0, 0.0, 0.0],
                        [thr * 0.99, -thr * 0.99, thr, -thr],
                        [thr * 1.01, -thr * 1.01, step * 0.5, -step * 0.5],
                        [step * 1.5, -step * 1.5, step * 2.5, -step * 2.5],
                        [step * 0.5, step * 1.5, step * 2.5, step * 3.5],
                        [step * 10.5, -step * 10.5, step * 100.25, -step * 100.75],
                        [
                            step * f32::from(i16::try_from(MAX_QUANT).unwrap_or(i16::MAX)),
                            -step * f32::from(i16::try_from(MAX_QUANT).unwrap_or(i16::MAX)),
                            step * 1_048_575.0,
                            -step * 1_048_575.0,
                        ],
                        [step, -step, step * 2.0, -step * 2.0],
                        [f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 0.0, thr],
                        [step * 3.333_333, -step * 7.777_777, step * 0.1, -step * 0.1],
                    ];
                    for targets in patterns {
                        let scalar: Vec<Result<(i32, f32)>> = (0..4)
                            .map(|i| {
                                let cell = cell_base + i;
                                let t = targets.get(i).copied().unwrap_or(0.0);
                                q.choose(t, channel, cell)
                                    .map(|qi| (qi, q.reconstruct(qi, channel, cell)))
                            })
                            .collect();
                        let lane = q.choose_lane4(channel, targets, cell_base);
                        match (scalar.iter().all(Result::is_ok), &lane) {
                            (true, Ok((qs, recons))) => {
                                for i in 0..4 {
                                    let (sq, sr) = scalar
                                        .get(i)
                                        .and_then(|r| r.as_ref().ok())
                                        .copied()
                                        .expect("scalar results checked all-ok above");
                                    let lq = qs.get(i).copied().unwrap_or(i32::MIN);
                                    let lr = recons.get(i).copied().unwrap_or(f32::NAN);
                                    let t = targets.get(i).copied().unwrap_or(0.0);
                                    assert_eq!(
                                        sq,
                                        lq,
                                        "channel {channel} cell {} target {t}: scalar q={sq} \
                                         lane q={lq}",
                                        cell_base + i
                                    );
                                    assert_eq!(
                                        sr.to_bits(),
                                        lr.to_bits(),
                                        "channel {channel} cell {} target {t}: scalar recon={sr} \
                                         lane recon={lr}",
                                        cell_base + i
                                    );
                                }
                            }
                            (false, Err(_)) => {
                                // Both sides agree the lane is unreachable —
                                // exact wording need not match.
                            }
                            (scalar_ok, lane_result) => panic!(
                                "channel {channel} cell_base {cell_base} targets {targets:?}: \
                                 scalar all-ok={scalar_ok} lane={lane_result:?}"
                            ),
                        }
                    }
                }
            }
        }
    }

    /// Phase 36: the run kernel (and the indexed `choose_cells` sibling)
    /// equals `choose`/`reconstruct` cell by cell for every lane width the host offers (`wide` f32x4/f32x8, AVX2 when
    /// detected, and the scalar reference), over runs of every length from 1
    /// to 33 at varied offsets, including runs that hit the zero shortcut in
    /// every lane, ties, the MAX_QUANT edge and out-of-range targets (which
    /// must fail on the same cell with the scalar loop's verdict).
    #[cfg(feature = "simd")]
    #[test]
    #[allow(
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "test fixture: sizes its own buffers and derives small indices from them"
    )]
    fn choose_run_is_bit_identical_to_scalar_for_every_lane_width() {
        use jpxl_core::simd::F32Vec;

        struct Lcg(u32);
        impl Lcg {
            fn next(&mut self) -> f32 {
                self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                #[allow(clippy::cast_precision_loss)]
                let r = (self.0 >> 8) as f32 / 16_777_216.0;
                r
            }
        }

        fn run_and_compare<V: F32Vec>(
            q: &HfQuantizer,
            channel: usize,
            first_cell: usize,
            targets: &[f32],
            label: &str,
        ) {
            let n = targets.len();
            let scalar: Vec<Result<(i32, f32)>> = targets
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    let cell = first_cell + i;
                    q.choose(t, channel, cell)
                        .map(|qi| (qi, q.reconstruct(qi, channel, cell)))
                })
                .collect();
            let first_err = scalar.iter().position(Result::is_err);
            let mut got_q = vec![i32::MIN; n];
            let mut got_r = vec![f32::NAN; n];
            let got =
                q.choose_run_lanes::<V>(channel, first_cell, targets, &mut got_q, Some(&mut got_r));
            match (first_err, got) {
                (None, Ok(())) => {
                    for (i, r) in scalar.iter().enumerate() {
                        let (sq, sr) = r.as_ref().copied().expect("checked ok");
                        assert_eq!(
                            sq,
                            got_q[i],
                            "{label}: channel {channel} cell {} target {}: q",
                            first_cell + i,
                            targets[i]
                        );
                        assert_eq!(
                            sr.to_bits(),
                            got_r[i].to_bits(),
                            "{label}: channel {channel} cell {} target {}: recon {sr} vs {}",
                            first_cell + i,
                            targets[i],
                            got_r[i]
                        );
                    }
                }
                (Some(k), Err(e)) => {
                    let want = scalar[k].as_ref().err().map(ToString::to_string);
                    assert_eq!(
                        want.as_deref(),
                        Some(e.to_string().as_str()),
                        "{label}: channel {channel} first_cell {first_cell}: error identity"
                    );
                }
                (first_err, got) => panic!(
                    "{label}: channel {channel} first_cell {first_cell} n {n}: scalar first \
                     error {first_err:?} vs run {got:?}"
                ),
            }
        }

        let quantizers = [
            HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults"),
            HfQuantizer::new(TransformType::Dct8x8, 4096, 4, 2, 2).expect("hf_mul 4"),
            HfQuantizer::new(TransformType::Dct16x16, 4096, 1, 1, 3).expect("dct16 asymmetric"),
            HfQuantizer::new(TransformType::Dct32x32, 8192, 1, 2, 2).expect("dct32"),
            HfQuantizer::new(TransformType::Dct8x8, u32::from(u16::MAX), 1, 2, 2)
                .expect("very fine global_scale"),
        ];
        let mut rng = Lcg(0x5eed_1234);
        for q in &quantizers {
            let cells = q.steps[0].len();
            for channel in 0..NUM_CHANNELS {
                for n in 1..=33usize {
                    for round in 0..6 {
                        let first_cell = (rng.next() * (cells - n.min(cells)) as f32) as usize;
                        let n = n.min(cells - first_cell);
                        let mut targets = vec![0.0f32; n];
                        for (i, t) in targets.iter_mut().enumerate() {
                            let cell = first_cell + i;
                            let step = q.step(channel, cell).max(f32::MIN_POSITIVE);
                            let thr = q.zero_threshold[channel][cell];
                            let r = rng.next();
                            *t = match round {
                                0 => 0.0,
                                1 => (r - 0.5) * 2.0 * thr,
                                2 => (r - 0.5) * 8.0 * step,
                                3 => {
                                    step * (2.0 * (r * 8.0).round() + 1.0)
                                        * 0.5
                                        * (if i % 2 == 0 { 1.0 } else { -1.0 })
                                }
                                4 => (r - 0.5) * 300.0 * step,
                                _ => {
                                    if i == n / 2 && r > 0.5 {
                                        step * 2_000_000.0
                                    } else if i == n / 3 && r < 0.2 {
                                        f32::NAN
                                    } else {
                                        step * (r * 1_048_600.0)
                                    }
                                }
                            };
                        }
                        run_and_compare::<f32>(q, channel, first_cell, &targets, "f32");
                        run_and_compare::<wide::f32x4>(q, channel, first_cell, &targets, "f32x4");
                        run_and_compare::<wide::f32x8>(q, channel, first_cell, &targets, "f32x8");
                        #[cfg(target_arch = "x86_64")]
                        if jpxl_core::cpu::has_avx2() {
                            #[target_feature(enable = "avx2")]
                            fn avx2_case(
                                q: &HfQuantizer,
                                channel: usize,
                                first_cell: usize,
                                targets: &[f32],
                            ) {
                                run_and_compare::<jpxl_core::simd::avx2::F32x8>(
                                    q, channel, first_cell, targets, "avx2",
                                );
                            }
                            // SAFETY: AVX2 support was checked just above.
                            #[allow(unsafe_code)]
                            unsafe {
                                avx2_case(q, channel, first_cell, &targets);
                            }
                        }
                        // The dispatching entry point agrees too.
                        let mut got_q = vec![0i32; n];
                        let mut ref_q = vec![0i32; n];
                        let a = q.choose_run(channel, first_cell, &targets, &mut got_q, None);
                        let b =
                            q.choose_run_scalar(channel, first_cell, &targets, &mut ref_q, None);
                        assert_eq!(a.is_ok(), b.is_ok());
                        if a.is_ok() {
                            assert_eq!(got_q, ref_q);
                        }
                        // The indexed kernel over a scrambled cell list (every
                        // cell of the run, visited in a shuffled order, plus a
                        // repeat) agrees with the scalar indexed loop.
                        let mut cells: Vec<usize> = (first_cell..first_cell + n).collect();
                        for i in (1..cells.len()).rev() {
                            let j = (rng.next() * (i + 1) as f32) as usize;
                            cells.swap(i, j.min(i));
                        }
                        let mut cells_targets: Vec<f32> =
                            cells.iter().map(|&c| targets[c - first_cell]).collect();
                        if n > 2 {
                            cells.push(cells[0]);
                            cells_targets.push(cells_targets[1]);
                        }
                        let m = cells.len();
                        let mut got_q = vec![0i32; m];
                        let mut got_r = vec![0.0f32; m];
                        let mut ref_q = vec![0i32; m];
                        let mut ref_r = vec![0.0f32; m];
                        let a = q.choose_cells(
                            channel,
                            &cells_targets,
                            &cells,
                            &mut got_q,
                            Some(&mut got_r),
                        );
                        let b = q.choose_cells_scalar(
                            channel,
                            &cells_targets,
                            &cells,
                            &mut ref_q,
                            Some(&mut ref_r),
                        );
                        match (a, b) {
                            (Ok(()), Ok(())) => {
                                assert_eq!(got_q, ref_q, "choose_cells q, channel {channel}");
                                for (g, r) in got_r.iter().zip(ref_r.iter()) {
                                    assert_eq!(g.to_bits(), r.to_bits(), "choose_cells recon");
                                }
                            }
                            (Err(e), Err(f)) => assert_eq!(e.to_string(), f.to_string()),
                            (a, b) => panic!("choose_cells verdicts differ: {a:?} vs {b:?}"),
                        }
                    }
                }
            }
        }
    }

    /// Phase 34: the indexed form used by CfL must preserve the same scalar
    /// results even when the four cells are non-contiguous or arrive in a
    /// different order.
    #[cfg(feature = "simd")]
    #[test]
    fn choose_cells4_is_bit_identical_for_arbitrary_cell_indices() {
        let quantizers = [
            HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults"),
            HfQuantizer::new(TransformType::Dct16x16, 4096, 4, 1, 3).expect("dct16"),
            HfQuantizer::new(TransformType::Dct32x32, 8192, 1, 2, 2).expect("dct32"),
        ];
        for q in &quantizers {
            let len = q.steps[0].len();
            let cells = [
                1usize.min(len.saturating_sub(1)),
                (len / 3).min(len.saturating_sub(1)),
                (len / 2 + 1).min(len.saturating_sub(1)),
                len.saturating_sub(1),
            ];
            for channel in 0..NUM_CHANNELS {
                let targets = core::array::from_fn(|i| {
                    let cell = cells.get(i).copied().unwrap_or(0);
                    let step = q.step(channel, cell);
                    let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                    sign * step * (i as f32 + 0.5)
                });
                let scalar: [Result<(i32, f32)>; 4] = core::array::from_fn(|i| {
                    let cell = cells.get(i).copied().unwrap_or(0);
                    q.choose(targets.get(i).copied().unwrap_or(0.0), channel, cell)
                        .map(|quantized| (quantized, q.reconstruct(quantized, channel, cell)))
                });
                let indexed = q.choose_cells4(channel, targets, cells);
                match indexed {
                    Ok((quantized, recons)) => {
                        for i in 0..4 {
                            let (expected_q, expected_recon) =
                                scalar.get(i).expect("lane").as_ref().expect("scalar");
                            assert_eq!(quantized.get(i), Some(expected_q));
                            assert_eq!(recons.get(i), Some(expected_recon));
                        }
                    }
                    Err(_) => assert!(
                        scalar.iter().any(Result::is_err),
                        "indexed batch failed while every scalar lane succeeded"
                    ),
                }
            }
        }
    }

    /// S8 Phase C safety net (`jpegxl-rs.work.arch-s8-full-redesign-scoped`):
    /// `cell_lower_bound` must never exceed what `choose`/`reconstruct`
    /// actually produce, exhaustively — a single counterexample means the
    /// bound is unsound and cannot safely prune anything. Reuses the
    /// `choose_lane4` test's quantizer configs and boundary-stressing target
    /// patterns (same rigor template, same targets that stress the zero
    /// threshold from both sides, `MAX_QUANT`, and extreme magnitudes) but
    /// asserts `<=`, not `==` — this bound is deliberately not tight, only
    /// safe (see the type's doc for why rate cannot be tightly bounded this
    /// cheaply). Also asserts the two ERROR cases agree exactly (degenerate
    /// step / non-finite / out-of-range), since a caller using this bound to
    /// skip `choose` entirely must not silently swallow an error `choose`
    /// would have raised.
    #[test]
    fn cell_lower_bound_never_exceeds_the_exact_cost() {
        let quantizers = [
            HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 2, 2).expect("defaults"),
            HfQuantizer::new(TransformType::Dct8x8, 4096, 4, 2, 2).expect("hf_mul 4"),
            HfQuantizer::new(TransformType::Dct8x8, 4096, 1, 1, 3).expect("asymmetric qm"),
            HfQuantizer::new(TransformType::Dct16x16, 4096, 1, 2, 2).expect("dct16"),
            HfQuantizer::new(TransformType::Dct32x32, 8192, 1, 2, 2).expect("dct32, coarse scale"),
            HfQuantizer::new(TransformType::Dct8x8, u32::from(u16::MAX), 1, 2, 2)
                .expect("very fine global_scale (small steps)"),
        ];

        let mut cells_pruned = 0u64;
        let mut cells_total = 0u64;

        for q in &quantizers {
            let cells = q.steps[0].len();
            for channel in 0..NUM_CHANNELS {
                for cell in 0..cells {
                    let step = q.step(channel, cell);
                    if !(step.is_finite() && step > 0.0) {
                        continue;
                    }
                    let thr = q
                        .zero_threshold
                        .get(channel)
                        .and_then(|t| t.get(cell).copied())
                        .unwrap_or(0.0);
                    let targets: [f32; 12] = [
                        0.0,
                        thr * 0.99,
                        -thr * 0.99,
                        thr,
                        thr * 1.01,
                        -thr * 1.01,
                        step * 0.5,
                        step * 1.5,
                        -step * 2.5,
                        step * 10.5,
                        step * f32::from(i16::try_from(MAX_QUANT).unwrap_or(i16::MAX)),
                        f32::MIN_POSITIVE,
                    ];
                    for &target in &targets {
                        let exact = q.choose(target, channel, cell).map(|qi| {
                            (residual_bits_for_test(qi), q.reconstruct(qi, channel, cell))
                        });
                        let bound = q.cell_lower_bound(target, channel, cell);
                        match (exact, bound) {
                            (Ok((bits_exact, recon)), Ok((bits_lb, sse_lb))) => {
                                let sse_exact = f64::from(recon - target).powi(2);
                                assert!(
                                    bits_lb <= bits_exact,
                                    "channel {channel} cell {cell} target {target}: \
                                     bound bits {bits_lb} > exact bits {bits_exact}"
                                );
                                assert!(
                                    sse_lb <= sse_exact + 1e-9,
                                    "channel {channel} cell {cell} target {target}: \
                                     bound sse {sse_lb} > exact sse {sse_exact}"
                                );
                                cells_total += 1;
                                if bits_lb > 0 {
                                    cells_pruned += 1;
                                }
                            }
                            (Err(_), Err(_)) => {
                                // Both refuse the same unreachable target —
                                // exact wording need not match.
                            }
                            (exact, bound) => panic!(
                                "channel {channel} cell {cell} target {target}: \
                                 choose/reconstruct={exact:?} cell_lower_bound={bound:?} \
                                 disagree on whether this target is legal"
                            ),
                        }
                    }
                }
            }
        }

        assert!(cells_total > 0, "the sweep must exercise real cells");
        eprintln!(
            "S8_PHASE_C_BOUND_NONZERO_RATE cells_total={cells_total} \
             cells_with_nonzero_rate_floor={cells_pruned}"
        );
    }

    /// Mirrors `residual_bits` (defined in `lib.rs`, not importable here)
    /// exactly, so the test above can compute the same "exact bits" ground
    /// truth `block_cost_bounded` does, without creating a `quantize.rs` ->
    /// `lib.rs` dependency for one four-line function.
    fn residual_bits_for_test(q: i32) -> u64 {
        if q == 0 {
            0
        } else {
            u64::from(32 - q.unsigned_abs().leading_zeros()) + 1
        }
    }

    #[test]
    fn the_neutral_cfl_factors_are_the_i23_defaults() {
        // kX is genuinely zero; kB is *one*, which is why B has to be
        // decorrelated on the way in.
        assert_eq!(neutral_cfl_factors(), (0.0, 1.0));
    }

    #[test]
    fn cfl_regression_refines_in_the_integer_wire_space() {
        let mut acc = CflAccumulator::default();
        // C = 0.5 * Y, and colour_factor = 84, so factor 42 is exact.
        for y in [-2.0f32, -1.0, 0.5, 3.0] {
            acc.add(y, 0.5 * y);
        }
        assert_eq!(acc.best_factor(0.0, DEFAULT_COLOUR_FACTOR, -128, 127), 42);
        assert_eq!(cfl_multiplier(0.0, 42, DEFAULT_COLOUR_FACTOR), 0.5);
    }

    #[test]
    fn a_degenerate_cfl_regression_stays_neutral() {
        let mut acc = CflAccumulator::default();
        for value in [-3.0f32, 0.0, 8.0] {
            acc.add(0.0, value);
        }
        assert_eq!(acc.best_factor(1.0, DEFAULT_COLOUR_FACTOR, -128, 127), 0);
    }

    #[test]
    fn suffix_argmax_truncation_drops_past_a_local_barrier_to_expose_a_zero_run() {
        let mut q = HfQuantizer::new(TransformType::Dct8x8, 32_768, 1, 2, 2).expect("quantizer");
        // Set a uniform moderate Lagrange weight across cells.
        let step46 = q.step(1, 46);
        let step45 = q.step(1, 45);
        let recon46 = q.reconstruct(1, 1, 46);
        let recon45 = q.reconstruct(1, 1, 45);
        // Choose weight so dropping cell 46 alone (`own_bits = 2.0`, 0 zeros)
        // loses (`cost ~ 2.6 > 2.0`), while dropping [46, 45] exposes 34 zeros
        // (`bits_saved = 2 + 2 + 34 = 38 >> 5.2`) and wins overwhelmingly!
        let target46 = recon46;
        let target45 = recon45;
        let w46 = 2.6 / (target46 * target46).max(1e-20);
        let w45 = 2.6 / (target45 * target45).max(1e-20);
        q.install_rd_weights(false, |ch, cell| {
            if ch != 1 {
                return 1.0;
            }
            match cell {
                46 => f64::from(w46),
                45 => f64::from(w45),
                10 => 1e6,
                _ => 1.0,
            }
        });
        assert!(step46 > 0.0 && step45 > 0.0);
        let order: Vec<u32> = (0..64u32).collect();
        let mut quant = vec![0i32; 64];
        if let Some(s) = quant.get_mut(10) {
            *s = 3;
        }
        if let Some(s) = quant.get_mut(45) {
            *s = 1;
        }
        if let Some(s) = quant.get_mut(46) {
            *s = 1;
        }
        let dropped = q.truncate_trailing(
            1,
            &mut quant,
            &order,
            1,
            1.0,
            |cell| match cell {
                46 => target46,
                45 => target45,
                10 => q.reconstruct(3, 1, 10),
                _ => 0.0,
            },
            |_| {},
        );
        assert_eq!(dropped, 2, "must drop both [46, 45] past the local barrier");
        assert_eq!(quant.get(46).copied(), Some(0));
        assert_eq!(quant.get(45).copied(), Some(0));
        assert_eq!(quant.get(10).copied(), Some(3));
    }
}
