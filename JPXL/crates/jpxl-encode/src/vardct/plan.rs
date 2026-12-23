//! The staged VarDCT plan IR (`docs/Encoder-plan1.md` §2, milestone 1).
//!
//! `Encoder-plan1.md` stages the encoder as
//!
//! ```text
//! PreparedFrame -> AnalysisAtlas -> SpatialPlan -> QuantizedFrameIr
//!               -> EntropyPlan   -> EmissionPlan
//! ```
//!
//! The first two are *search inputs*: they hold source pixels and derived
//! statistics, they exist only to be looked at by heuristics, and they
//! therefore live in `jpxl-encode-policy`. The last four are *decisions* —
//! every one of their fields is something a decoder will read back — so they
//! live here, where the writer can be handed nothing else.
//!
//! ```text
//! jpxl-encode-policy  ──builds──▶  EmissionPlan
//!                                       │ validate()
//!                                       ▼
//! jpxl-encode                    ValidatedEmissionPlan ──▶ writer
//! ```
//!
//! Nothing in this module searches, scores or prefers. A plan says what the
//! bitstream will contain; deciding *which* plan is `jpxl-encode-policy`'s
//! entire job.
//!
//! # Sharing (Opt-V1)
//!
//! [`EmissionPlan`]'s spatial and quantized stages are held behind
//! [`std::sync::Arc`]. Entropy-order / block-context / preset alternatives
//! clone the plan for free with respect to coefficient payload; only
//! [`EntropyPlan`] is expected to diverge.
//!
//! # Milestone-1 scope
//!
//! [`SpatialPlan`], [`QuantizedFrameIr`], [`EntropyPlan`] and [`EmissionPlan`]
//! are here in the shape the fixed-DCT8x8 vertical slice (milestone 2) will
//! consume. Deliberately deferred, with the milestone that adds them:
//!
//! * spill-backed `PlaneStore`/`CoeffStore` (M10) — the stores below are
//!   resident, behind constructors that can grow a spill variant without
//!   touching their callers;
//! * `Modular` extra-channel and `GlobalModular` sub-streams in the VarDCT
//!   sections (M2+);
//! * candidate R-D curves, transform banks and search budgets — those are
//!   policy types and never appear in this crate.

use jpxl_core::geometry::LfBlockPos;
use jpxl_core::varblock::{TransformType, natural_coeff_order, order_id_dims};

use crate::vardct::error::{PlanError, PlanResult};
use crate::vardct::geometry::{BlockGrid, SectionKind, VardctGeometry};
use crate::vardct::ids::{
    CflFactor, ClusterId, GlobalScale, HfMul, LfGroupId, OrderId, PresetId, QuantLf,
};

/// Number of coefficient channels: X, Y, B.
pub const NUM_CHANNELS: usize = 3;

/// I.3.3's per-block-context distribution count: `37 + 458`.
pub const CONTEXTS_PER_BLOCK_CTX: u64 = 495;

/// I.2.2's default `block_ctx_map`, selected by its leading `u(1)`.
///
/// Three rows of 13 (channel x shape class). Transcribed from the clause, not
/// from the decoder: the write side of every table is derived independently so
/// that a shared transcription slip cannot cancel out in a round trip.
pub const DEFAULT_BLOCK_CTX_MAP: [u8; 39] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, //
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, //
    7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
];

/// `nb_block_ctx` of [`DEFAULT_BLOCK_CTX_MAP`]: the map's maximum plus one.
pub const DEFAULT_NB_BLOCK_CTX: u64 = 15;

/// I.2.2's ceiling on `nb_block_ctx`.
pub const MAX_NB_BLOCK_CTX: u64 = 16;

/// I.2.2's ceiling on `bsize`, the pre-clustering size of `block_ctx_map`.
pub const MAX_BLOCK_CTX_MAP_LEN: usize = 39 * 64;

/// C.2.2's ceiling on the number of entropy clusters.
pub const MAX_CLUSTERS: usize = 256;

// ---------------------------------------------------------------------------
// SpatialPlan
// ---------------------------------------------------------------------------

/// Frame-level decisions: everything that fixes the grids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameDecision {
    /// Frame width in samples.
    pub width: u32,
    /// Frame height in samples.
    pub height: u32,
    /// F.2's `group_size_shift`; `group_dim = 128 << shift`.
    pub group_size_shift: u32,
    /// F.6's `num_passes`.
    pub num_passes: u32,
    /// D.3's `bit_depth`: the integer precision a decoder quantizes this
    /// frame's reconstructed floats to.
    ///
    /// A kVarDCT frame is float XYB internally whatever this says, so it
    /// changes no coefficient here — it decides only whether a >8-bit source
    /// survives the round trip at its own precision or is crushed to 8-bit on
    /// output. [`DEFAULT_BITS_PER_SAMPLE`] keeps the `all_default` header.
    ///
    /// [`DEFAULT_BITS_PER_SAMPLE`]: crate::vardct::headers::DEFAULT_BITS_PER_SAMPLE
    pub bits_per_sample: u32,
}

impl FrameDecision {
    /// The grids this decision implies.
    ///
    /// # Errors
    ///
    /// [`PlanError::OutOfRange`] if the dimensions, shift or pass count are
    /// outside what the frame header can carry.
    pub fn geometry(&self) -> PlanResult<VardctGeometry> {
        VardctGeometry::new(
            self.width,
            self.height,
            self.group_size_shift,
            self.num_passes,
        )
    }
}

/// I.2's `Quantizer` bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizerDecision {
    /// The frame-wide scale.
    pub global_scale: GlobalScale,
    /// The LF-plane step.
    pub quant_lf: QuantLf,
    /// I.5.3's X-channel quantization-matrix exponent.
    pub x_qm_scale: crate::vardct::ids::QmScale,
    /// I.5.3's B-channel quantization-matrix exponent.
    pub b_qm_scale: crate::vardct::ids::QmScale,
}

/// I.2.3's `LfChannelCorrelation` bundle: the LF arm of chroma-from-luma.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LfCorrelationDecision {
    /// `colour_factor`, the divisor of both factors.
    pub colour_factor: u32,
    /// `base_correlation_x`.
    pub base_correlation_x: f32,
    /// `base_correlation_b`.
    pub base_correlation_b: f32,
    /// `x_factor_lf`, a `u(8)` biased by 128.
    pub x_factor_lf: u8,
    /// `b_factor_lf`, a `u(8)` biased by 128.
    pub b_factor_lf: u8,
}

impl Default for LfCorrelationDecision {
    /// I.2.3's `all_default` row.
    fn default() -> Self {
        Self {
            colour_factor: 84,
            base_correlation_x: 0.0,
            base_correlation_b: 1.0,
            x_factor_lf: 128,
            b_factor_lf: 128,
        }
    }
}

/// The LF-plane decisions (G.1.2, G.2.2, I.5.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LfDecision {
    /// G.2.2's `extra_precision`, a `u(2)`.
    pub extra_precision: u8,
    /// G.1.2's `m_x_lf`, `m_y_lf`, `m_b_lf` dequantization multipliers.
    pub channel_dequant: [f32; NUM_CHANNELS],
    /// I.2.3's correlation bundle.
    pub correlation: LfCorrelationDecision,
    /// Whether I.5.2's adaptive LF smoothing runs.
    pub adaptive_smoothing: bool,
}

impl Default for LfDecision {
    /// The `all_default` rows of G.1.2 and I.2.3, smoothing on.
    fn default() -> Self {
        Self {
            extra_precision: 0,
            channel_dequant: [1.0 / 32.0, 1.0 / 4.0, 1.0 / 2.0],
            correlation: LfCorrelationDecision::default(),
            adaptive_smoothing: false,
        }
    }
}

impl LfDecision {
    /// Rounds G.1.2 `channel_dequant` weights `[m_x_lf, m_y_lf, m_b_lf]`
    /// through the wire `F16()` representation so encoder quantization,
    /// `jpxl-plan-render`, and decoders see identical `f32` bit patterns.
    ///
    /// # Errors
    ///
    /// [`PlanError::OutOfRange`] if any weight is non-positive, non-finite, or
    /// unrepresentable in `F16()`.
    pub fn snap_channel_dequant_f16(
        weights: [f32; NUM_CHANNELS],
    ) -> PlanResult<[f32; NUM_CHANNELS]> {
        let mut out = [0.0f32; NUM_CHANNELS];
        for (dst, &w) in out.iter_mut().zip(weights.iter()) {
            let bits = jpxl_bitstream::f32_to_f16_bits(w).map_err(|_| {
                PlanError::out_of_range("LF channel dequantization weight", "G.1.2", 0)
            })?;
            let back = jpxl_bitstream::f16_bits_to_f32(bits).map_err(|_| {
                PlanError::out_of_range("LF channel dequantization weight", "G.1.2", 0)
            })?;
            if !(back.is_finite() && back > 0.0) {
                return Err(PlanError::out_of_range(
                    "LF channel dequantization weight",
                    "G.1.2",
                    0,
                ));
            }
            *dst = back;
        }
        Ok(out)
    }

    /// The G.1.2 / I.2.3 defaults with I.5.2's adaptive smoothing **declined**.
    ///
    /// This is what the milestone-2 writer emits, and the only `LfDecision` it
    /// accepts. Two of the three parts are the one-bit `all_default` encodings
    /// of Table G.2 and Table I.3; the third is the frame header's
    /// `kSkipAdaptiveLFSmoothing` flag.
    ///
    /// Declining the smoothing pass is the load-bearing choice. I.5.2's pass is
    /// a data-gated 3x3 weighted average over the whole frame's LF image; an
    /// encoder that left it on would have to invert a global non-linear filter
    /// to know what its LF integers reconstruct to. With it off, LF
    /// quantization is `round(target * (1 << extra_precision) / mDC)` and the
    /// inverse is exact.
    ///
    /// It is also why [`LfDecision::default`] has `adaptive_smoothing: false`:
    /// the field is the encoder's intent, not the decoder's default, and an
    /// encoder that has not decided otherwise has not decided to invert a
    /// filter.
    #[must_use]
    pub fn vardct_neutral() -> Self {
        Self::default()
    }
}

/// J.1's `RestorationFilter` decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RestorationDecision {
    /// Whether the Gabor-like filter runs.
    pub gaborish: bool,
    /// Number of EPF iterations, `0..=3`.
    pub epf_iters: u8,
}

/// One varblock: a transform placed at an 8x8-block position, with its
/// quantization multiplier.
///
/// The `origin` is redundant with the sequence — G.2.4 derives it by replaying
/// the greedy walk — and that is exactly why it is stored: `validate` checks
/// the stored origin *against* the replay, so a planner that thinks it placed
/// a varblock somewhere the decoder will not put it is rejected rather than
/// silently re-placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarblockDecision {
    /// Top-left 8x8 block, relative to the LF group origin.
    pub origin: LfBlockPos,
    /// The `DctSelect` transform.
    pub transform: TransformType,
    /// `HfMul = 1 + mul`.
    pub hf_mul: HfMul,
}

/// The `XFromY`/`BFromY` planes of one LF group (G.2.4), one sample per
/// 64x64-sample tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CflGrid {
    tiles: BlockGrid,
    x_from_y: Box<[CflFactor]>,
    b_from_y: Box<[CflFactor]>,
}

impl CflGrid {
    /// A grid of `tiles` shape with both factors zero.
    #[must_use]
    pub fn zeros(tiles: BlockGrid) -> Self {
        let n = usize::try_from(tiles.area()).unwrap_or(0);
        Self {
            tiles,
            x_from_y: vec![CflFactor::default(); n].into_boxed_slice(),
            b_from_y: vec![CflFactor::default(); n].into_boxed_slice(),
        }
    }

    /// Wraps two raster-order factor planes.
    ///
    /// # Errors
    ///
    /// [`PlanError::ShapeMismatch`] if either plane is not `tiles.area()`
    /// long.
    pub fn new(
        tiles: BlockGrid,
        x_from_y: Vec<CflFactor>,
        b_from_y: Vec<CflFactor>,
    ) -> PlanResult<Self> {
        for plane in [&x_from_y, &b_from_y] {
            if plane.len() as u64 != tiles.area() {
                return Err(PlanError::shape(
                    "CfL factor plane length",
                    "G.2.4",
                    tiles.area(),
                    plane.len() as u64,
                ));
            }
        }
        Ok(Self {
            tiles,
            x_from_y: x_from_y.into_boxed_slice(),
            b_from_y: b_from_y.into_boxed_slice(),
        })
    }

    /// The 64x64-tile grid this covers.
    #[must_use]
    pub const fn tiles(&self) -> BlockGrid {
        self.tiles
    }

    /// The `XFromY` plane in raster order.
    #[must_use]
    pub fn x_from_y(&self) -> &[CflFactor] {
        &self.x_from_y
    }

    /// The `BFromY` plane in raster order.
    #[must_use]
    pub fn b_from_y(&self) -> &[CflFactor] {
        &self.b_from_y
    }
}

/// The `Sharpness` plane of one LF group (G.2.4), one sample per 8x8 block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharpnessGrid {
    blocks: BlockGrid,
    values: Box<[u8]>,
}

impl SharpnessGrid {
    /// A grid of `blocks` shape, all zero.
    #[must_use]
    pub fn zeros(blocks: BlockGrid) -> Self {
        let n = usize::try_from(blocks.area()).unwrap_or(0);
        Self {
            blocks,
            values: vec![0u8; n].into_boxed_slice(),
        }
    }

    /// Wraps a raster-order sharpness plane.
    ///
    /// # Errors
    ///
    /// [`PlanError::ShapeMismatch`] if `values` is not `blocks.area()` long.
    pub fn new(blocks: BlockGrid, values: Vec<u8>) -> PlanResult<Self> {
        if values.len() as u64 != blocks.area() {
            return Err(PlanError::shape(
                "Sharpness plane length",
                "G.2.4",
                blocks.area(),
                values.len() as u64,
            ));
        }
        Ok(Self {
            blocks,
            values: values.into_boxed_slice(),
        })
    }

    /// The 8x8-block grid this covers.
    #[must_use]
    pub const fn blocks(&self) -> BlockGrid {
        self.blocks
    }

    /// The samples in raster order.
    #[must_use]
    pub fn values(&self) -> &[u8] {
        &self.values
    }
}

/// One LF group's spatial decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LfGroupPlan {
    /// Which LF group.
    pub id: LfGroupId,
    /// The varblocks, **in G.2.4 `BlockInfo` column order**, which is the
    /// order the greedy placement walk consumes them in.
    pub blocks: Box<[VarblockDecision]>,
    /// The HF chroma-from-luma factors.
    pub cfl: CflGrid,
    /// The `Sharpness` plane.
    pub sharpness: SharpnessGrid,
}

impl LfGroupPlan {
    /// Lowers the varblock list to G.2.4's two-row `BlockInfo` channel:
    /// row 0 is `DctSelect`, row 1 is `mul`.
    ///
    /// This is a pure relabelling — the sequence is already the wire
    /// sequence — which is the point of `Encoder-plan1.md` §4: the search's
    /// output *is* `BlockInfo`, with no partition-tree-to-raster conversion in
    /// between where an ordering bug could hide.
    #[must_use]
    pub fn block_info_rows(&self) -> [Vec<i32>; 2] {
        let dct_select = self
            .blocks
            .iter()
            .map(|b| i32::from(b.transform.dct_select()))
            .collect();
        let mul = self.blocks.iter().map(|b| b.hf_mul.stored_mul()).collect();
        [dct_select, mul]
    }

    /// G.2.4's `nb_blocks`: the number of `BlockInfo` columns.
    #[must_use]
    pub fn nb_blocks(&self) -> u64 {
        self.blocks.len() as u64
    }
}

/// The spatial stage: decisions, no symbols.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialPlan {
    /// Frame-level decisions.
    pub frame: FrameDecision,
    /// I.2's quantizer.
    pub quantizer: QuantizerDecision,
    /// The LF-plane decisions.
    pub lf: LfDecision,
    /// The restoration-filter decisions.
    pub restoration: RestorationDecision,
    /// Optional custom I.2.4 dequantization matrices (`None` selects the
    /// one-bit Table I.6 `all_default` table).
    pub dequant_matrices: Option<std::sync::Arc<jpxl_core::dequant::DequantMatrices>>,
    /// One entry per LF group, in raster order.
    pub lf_groups: Box<[LfGroupPlan]>,
}

// ---------------------------------------------------------------------------
// QuantizedFrameIr
// ---------------------------------------------------------------------------

/// One LF group's quantized LF planes: one sample per 8x8 block, per channel.
///
/// `Encoder-plan1.md` §2.4 keeps the quantized and the reconstructed LF apart
/// because they feed different consumers (block context versus LLF
/// reconstruction). Milestone 1 carries only the quantized side — the integers
/// that reach the wire; the reconstruction cache is a policy-side artefact and
/// arrives with the rate loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LfQuantPlanes {
    blocks: BlockGrid,
    planes: [Box<[i32]>; NUM_CHANNELS],
}

impl LfQuantPlanes {
    /// All-zero planes of `blocks` shape.
    #[must_use]
    pub fn zeros(blocks: BlockGrid) -> Self {
        let n = usize::try_from(blocks.area()).unwrap_or(0);
        Self {
            blocks,
            planes: core::array::from_fn(|_| vec![0i32; n].into_boxed_slice()),
        }
    }

    /// Wraps three raster-order planes.
    ///
    /// # Errors
    ///
    /// [`PlanError::ShapeMismatch`] if a plane is not `blocks.area()` long.
    pub fn new(blocks: BlockGrid, planes: [Vec<i32>; NUM_CHANNELS]) -> PlanResult<Self> {
        for plane in &planes {
            if plane.len() as u64 != blocks.area() {
                return Err(PlanError::shape(
                    "LfQuant plane length",
                    "G.2.2",
                    blocks.area(),
                    plane.len() as u64,
                ));
            }
        }
        Ok(Self {
            blocks,
            planes: planes.map(Vec::into_boxed_slice),
        })
    }

    /// The 8x8-block grid the planes cover.
    #[must_use]
    pub const fn blocks(&self) -> BlockGrid {
        self.blocks
    }

    /// One channel's plane in raster order, `c` in `0..3` (X, Y, B).
    #[must_use]
    pub fn plane(&self, c: usize) -> Option<&[i32]> {
        self.planes.get(c).map(|p| &**p)
    }
}

/// Sentinel inside a compact `i16` HF coefficient arena indicating the true
/// `i32` value sits in the sparse `overflow` table (empty on 99.9%+ of blocks).
pub const COMPACT_OVERFLOW_SENTINEL: i16 = i16::MIN;

/// Read-only view of one channel's quantized HF coefficients, supporting both
/// wide `i32` storage and compact `i16 + sparse overflow` arenas (half RAM).
#[derive(Debug, Clone, Copy)]
pub enum CoeffSlice<'a> {
    /// Wide `i32` slice (`Owned` or `Shared`).
    Wide(&'a [i32]),
    /// Compact `i16` slice (`6 B/px` across 3 channels instead of `12 B/px`)
    /// with a sorted `(arena_index, value)` overflow table for values outside
    /// `i16::MIN + 1..=i16::MAX`.
    Compact {
        /// This channel's `i16` coefficients.
        values: &'a [i16],
        /// Sorted by arena index for entries where `values[i] == i16::MIN`.
        overflow: &'a [(u32, i32)],
        /// Starting offset of `values` inside the backing arena.
        start: usize,
    },
}

impl CoeffSlice<'_> {
    /// Number of coefficients in this channel.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        match self {
            Self::Wide(s) => s.len(),
            Self::Compact { values, .. } => values.len(),
        }
    }

    /// Whether this channel is empty.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the coefficient at `index`, resolving any sparse overflow.
    #[must_use]
    #[inline]
    pub fn get(&self, index: usize) -> Option<i32> {
        match self {
            Self::Wide(s) => s.get(index).copied(),
            Self::Compact {
                values,
                overflow,
                start,
            } => {
                let raw = *values.get(index)?;
                if raw != COMPACT_OVERFLOW_SENTINEL {
                    Some(i32::from(raw))
                } else {
                    let key = u32::try_from(start.saturating_add(index)).unwrap_or(u32::MAX);
                    overflow
                        .binary_search_by_key(&key, |&(idx, _)| idx)
                        .ok()
                        .and_then(|pos| overflow.get(pos).map(|&(_, v)| v))
                        .or(Some(i32::from(COMPACT_OVERFLOW_SENTINEL)))
                }
            }
        }
    }

    /// Copies the channel into a wide `Vec<i32>`.
    #[must_use]
    pub fn to_vec(self) -> Vec<i32> {
        match self {
            Self::Wide(s) => s.to_vec(),
            Self::Compact { values, .. } => {
                let mut out = Vec::with_capacity(values.len());
                for i in 0..values.len() {
                    out.push(self.get(i).unwrap_or(0));
                }
                out
            }
        }
    }

    /// Unpacks HF coefficients at natural-order positions `num_blocks..order.len()`
    /// into `out[..order.len() - num_blocks]`, returning `(non_zeros, last_nonzero_k)`
    /// while dispatching `Wide` vs `Compact` once per channel rather than per cell.
    #[allow(
        clippy::indexing_slicing,
        reason = "order indices are bounded by `len()` before indexing"
    )]
    pub(crate) fn unpack_ordered_hf(
        self,
        order: &[u32],
        num_blocks: usize,
        out: &mut [i32],
    ) -> (u32, Option<usize>) {
        let size = order.len();
        let hf_len = size.saturating_sub(num_blocks);
        if hf_len == 0 || out.len() < hf_len {
            return (0, None);
        }
        let mut non_zeros = 0u32;
        let mut last_nonzero: Option<usize> = None;
        match self {
            Self::Wide(s) => {
                let slen = s.len();
                for (dst_idx, &raw_cell) in order[num_blocks..size].iter().enumerate() {
                    let cell = raw_cell as usize;
                    let v = if cell < slen { s[cell] } else { 0 };
                    out[dst_idx] = v;
                    if v != 0 {
                        non_zeros += 1;
                        last_nonzero = Some(num_blocks + dst_idx);
                    }
                }
            }
            Self::Compact {
                values,
                overflow,
                start,
            } => {
                let vlen = values.len();
                if overflow.is_empty() {
                    for (dst_idx, &raw_cell) in order[num_blocks..size].iter().enumerate() {
                        let cell = raw_cell as usize;
                        let v = if cell < vlen {
                            i32::from(values[cell])
                        } else {
                            0
                        };
                        out[dst_idx] = v;
                        if v != 0 {
                            non_zeros += 1;
                            last_nonzero = Some(num_blocks + dst_idx);
                        }
                    }
                } else {
                    for (dst_idx, &raw_cell) in order[num_blocks..size].iter().enumerate() {
                        let cell = raw_cell as usize;
                        let v = if cell < vlen {
                            let raw = values[cell];
                            if raw != COMPACT_OVERFLOW_SENTINEL {
                                i32::from(raw)
                            } else {
                                let key =
                                    u32::try_from(start.saturating_add(cell)).unwrap_or(u32::MAX);
                                overflow
                                    .binary_search_by_key(&key, |&(idx, _)| idx)
                                    .ok()
                                    .and_then(|pos| overflow.get(pos).map(|&(_, val)| val))
                                    .unwrap_or(i32::from(COMPACT_OVERFLOW_SENTINEL))
                            }
                        } else {
                            0
                        };
                        out[dst_idx] = v;
                        if v != 0 {
                            non_zeros += 1;
                            last_nonzero = Some(num_blocks + dst_idx);
                        }
                    }
                }
            }
        }
        (non_zeros, last_nonzero)
    }
}

/// Storage for one channel of a varblock's coefficients.
///
/// Opt-V arenas: many varblocks share one [`Arc`] group buffer via
/// [`Shared`](ChannelStorage::Shared) or [`Compact`](ChannelStorage::Compact);
/// simple constructors still own a box.
#[derive(Debug, Clone)]
enum ChannelStorage {
    Owned(Box<[i32]>),
    Shared {
        arena: std::sync::Arc<[i32]>,
        start: usize,
        len: usize,
    },
    Compact {
        arena: std::sync::Arc<[i16]>,
        overflow: std::sync::Arc<[(u32, i32)]>,
        start: usize,
        len: usize,
    },
}

impl ChannelStorage {
    fn as_wide_slice(&self) -> Option<&[i32]> {
        match self {
            Self::Owned(b) => Some(b),
            Self::Shared { arena, start, len } => {
                Some(arena.get(*start..*start + *len).unwrap_or(&[]))
            }
            Self::Compact { .. } => None,
        }
    }

    fn as_coeffs(&self) -> CoeffSlice<'_> {
        match self {
            Self::Owned(b) => CoeffSlice::Wide(b),
            Self::Shared { arena, start, len } => {
                CoeffSlice::Wide(arena.get(*start..*start + *len).unwrap_or(&[]))
            }
            Self::Compact {
                arena,
                overflow,
                start,
                len,
            } => CoeffSlice::Compact {
                values: arena.get(*start..*start + *len).unwrap_or(&[]),
                overflow,
                start: *start,
            },
        }
    }
}

impl PartialEq for ChannelStorage {
    fn eq(&self, other: &Self) -> bool {
        let a = self.as_coeffs();
        let b = other.as_coeffs();
        if a.len() != b.len() {
            return false;
        }
        (0..a.len()).all(|i| a.get(i) == b.get(i))
    }
}

impl Eq for ChannelStorage {}

/// One varblock's quantized HF coefficients, per channel, in the coefficient
/// array's own raster order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarblockCoefficients {
    channels: [ChannelStorage; NUM_CHANNELS],
}

impl VarblockCoefficients {
    /// All-zero coefficients for `transform`.
    #[must_use]
    pub fn zeros(transform: TransformType) -> Self {
        let n = transform.num_blocks() * 64;
        Self {
            channels: core::array::from_fn(|_| {
                ChannelStorage::Owned(vec![0i32; n].into_boxed_slice())
            }),
        }
    }

    /// Wraps three coefficient arrays.
    ///
    /// # Errors
    ///
    /// [`PlanError::ShapeMismatch`] if a channel is not
    /// `64 * transform.num_blocks()` long — I.3.2's coefficient count.
    pub fn new(transform: TransformType, channels: [Vec<i32>; NUM_CHANNELS]) -> PlanResult<Self> {
        let expected = (transform.num_blocks() * 64) as u64;
        for channel in &channels {
            if channel.len() as u64 != expected {
                return Err(PlanError::shape(
                    "varblock coefficient count",
                    "I.3.2",
                    expected,
                    channel.len() as u64,
                ));
            }
        }
        Ok(Self {
            channels: channels.map(|c| ChannelStorage::Owned(c.into_boxed_slice())),
        })
    }

    /// Three channels sliced from a group-scoped coefficient arena.
    ///
    /// Channel order is X, Y, B. Each range is `start..start+len` into `arena`.
    ///
    /// # Errors
    ///
    /// [`PlanError::ShapeMismatch`] if a range is out of bounds or the wrong
    /// length for `transform`.
    pub fn from_arena(
        transform: TransformType,
        arena: std::sync::Arc<[i32]>,
        starts: [usize; NUM_CHANNELS],
    ) -> PlanResult<Self> {
        let expected = transform.num_blocks() * 64;
        let mut channels = [
            ChannelStorage::Owned(Box::new([])),
            ChannelStorage::Owned(Box::new([])),
            ChannelStorage::Owned(Box::new([])),
        ];
        for (i, start) in starts.into_iter().enumerate() {
            let end = start.checked_add(expected).ok_or_else(|| {
                PlanError::shape(
                    "varblock coefficient arena range",
                    "I.3.2",
                    expected as u64,
                    0,
                )
            })?;
            if end > arena.len() {
                return Err(PlanError::shape(
                    "varblock coefficient arena range",
                    "I.3.2",
                    expected as u64,
                    arena.len() as u64,
                ));
            }
            if let Some(slot) = channels.get_mut(i) {
                *slot = ChannelStorage::Shared {
                    arena: std::sync::Arc::clone(&arena),
                    start,
                    len: expected,
                };
            }
        }
        Ok(Self { channels })
    }

    /// Three channels sliced from a compact `i16` group-scoped coefficient
    /// arena with a sorted `(arena_index, value)` overflow table for any
    /// coefficient outside `i16::MIN + 1..=i16::MAX`.
    ///
    /// # Errors
    ///
    /// [`PlanError::ShapeMismatch`] if any range is out of bounds for `arena`.
    pub fn from_compact_arena(
        transform: TransformType,
        arena: std::sync::Arc<[i16]>,
        overflow: std::sync::Arc<[(u32, i32)]>,
        starts: [usize; NUM_CHANNELS],
    ) -> PlanResult<Self> {
        let expected = transform.num_blocks() * 64;
        let mut channels = [
            ChannelStorage::Owned(Box::new([])),
            ChannelStorage::Owned(Box::new([])),
            ChannelStorage::Owned(Box::new([])),
        ];
        for (i, start) in starts.into_iter().enumerate() {
            let end = start.checked_add(expected).ok_or_else(|| {
                PlanError::shape(
                    "varblock coefficient arena range",
                    "I.3.2",
                    expected as u64,
                    0,
                )
            })?;
            if end > arena.len() {
                return Err(PlanError::shape(
                    "varblock coefficient arena range",
                    "I.3.2",
                    expected as u64,
                    arena.len() as u64,
                ));
            }
            if let Some(slot) = channels.get_mut(i) {
                *slot = ChannelStorage::Compact {
                    arena: std::sync::Arc::clone(&arena),
                    overflow: std::sync::Arc::clone(&overflow),
                    start,
                    len: expected,
                };
            }
        }
        Ok(Self { channels })
    }

    /// One channel's wide `i32` slice, `c` in `0..3` (`None` for compact `i16`
    /// arena storage; prefer [`Self::channel_coeffs`]).
    #[must_use]
    pub fn channel(&self, c: usize) -> Option<&[i32]> {
        self.channels.get(c).and_then(ChannelStorage::as_wide_slice)
    }

    /// One channel's coefficients (wide or compact `i16 + overflow`), `c` in `0..3`.
    #[must_use]
    #[inline]
    pub fn channel_coeffs(&self, c: usize) -> Option<CoeffSlice<'_>> {
        self.channels.get(c).map(ChannelStorage::as_coeffs)
    }
}

/// One LF group's exact integers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedLfGroup {
    /// Which LF group.
    pub id: LfGroupId,
    /// The quantized LF planes.
    pub lf: LfQuantPlanes,
    /// One entry per varblock, in the same order as
    /// [`LfGroupPlan::blocks`].
    pub coefficients: Box<[VarblockCoefficients]>,
}

/// The first IR that holds exactly what the decoder will read back.
///
/// Resident today; `Encoder-plan1.md` §2.4's spill-backed `CoeffStore` is the
/// milestone-10 substitution behind this type's accessors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedFrameIr {
    /// One entry per LF group, in raster order.
    pub lf_groups: Box<[QuantizedLfGroup]>,
}

// ---------------------------------------------------------------------------
// EntropyPlan
// ---------------------------------------------------------------------------

/// I.2.2's HF block-context model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HfBlockContextPlan {
    /// The default map, signalled by I.2.2's leading `u(1)`.
    Default,
    /// A custom map with its thresholds.
    Custom {
        /// `lf_thresholds[0..3]`.
        lf_thresholds: [Vec<i32>; NUM_CHANNELS],
        /// `qf_thresholds`.
        qf_thresholds: Vec<u32>,
        /// `block_ctx_map`, of length
        /// `39 * (nb_qf_thr+1) * prod(nb_lf_thr[i]+1)`.
        map: Vec<u8>,
    },
}

impl HfBlockContextPlan {
    /// `nb_block_ctx`: one past the map's largest entry.
    #[must_use]
    pub fn nb_block_ctx(&self) -> u64 {
        match self {
            Self::Default => DEFAULT_NB_BLOCK_CTX,
            Self::Custom { map, .. } => map.iter().copied().max().map_or(0, |m| u64::from(m) + 1),
        }
    }

    /// The map as it reaches the wire.
    #[must_use]
    pub fn map(&self) -> &[u8] {
        match self {
            Self::Default => &DEFAULT_BLOCK_CTX_MAP,
            Self::Custom { map, .. } => map,
        }
    }
}

/// C.2.3's `HybridUintConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HybridUintPlan {
    /// `split_exponent`.
    pub split_exponent: u8,
    /// `msb_in_token`.
    pub msb_in_token: u8,
    /// `lsb_in_token`.
    pub lsb_in_token: u8,
}

/// One entropy distribution, as symbol counts over its alphabet.
///
/// Milestone 1 stores the census result; turning counts into a normalized ANS
/// table and serializing it is the writer's job via `jpxl_entropy::EntropyTables`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistogramPlan {
    counts: Box<[u32]>,
}

impl HistogramPlan {
    /// Wraps symbol counts.
    ///
    /// # Errors
    ///
    /// [`PlanError::OutOfRange`] if the alphabet is empty or every count is
    /// zero — neither can be encoded, and both mean the census was not run.
    pub fn new(counts: Vec<u32>) -> PlanResult<Self> {
        if counts.is_empty() {
            return Err(PlanError::out_of_range("histogram alphabet size", "C.2", 0));
        }
        if counts.iter().all(|&c| c == 0) {
            return Err(PlanError::out_of_range("histogram total count", "C.2", 0));
        }
        Ok(Self {
            counts: counts.into_boxed_slice(),
        })
    }

    /// The counts.
    #[must_use]
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }
}

/// A context map plus the per-cluster models it selects (C.2, C.2.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntropyModelPlan {
    /// One cluster per pre-context, in pre-context order.
    pub context_map: Box<[ClusterId]>,
    /// One distribution per cluster.
    pub histograms: Box<[HistogramPlan]>,
    /// One `HybridUintConfig` per cluster.
    pub hybrid_uint: Box<[HybridUintPlan]>,
}

/// One explicit coefficient order: `table[k]` is the coefficient cell that
/// receives order position `k` (I.3.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoefficientOrder {
    /// Which Table I.7 Order ID.
    pub order_id: OrderId,
    /// Which channel, `0..3`.
    pub channel: u8,
    /// The order table.
    pub table: Box<[u32]>,
}

/// I.3.1's coefficient orders for one pass.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OrderSet {
    permutations: Vec<CoefficientOrder>,
}

impl OrderSet {
    /// The natural order for every Order ID and channel — I.3.1's
    /// `used_orders == 0`.
    #[must_use]
    pub fn natural() -> Self {
        Self::default()
    }

    /// Overrides one `(order_id, channel)` with an explicit order table.
    ///
    /// `order[k]` is the coefficient cell that receives order position `k`
    /// (I.3.1), so `table` must be a permutation of the Order ID's natural
    /// order — the *same multiset of cells*, differently sequenced.
    ///
    /// # Errors
    ///
    /// [`PlanError::OutOfRange`] for an Order ID outside `0..13` or a channel
    /// outside `0..3`, and [`PlanError::ShapeMismatch`] if `table` is not a
    /// permutation of that Order ID's natural order.
    pub fn with_order(
        mut self,
        order_id: OrderId,
        channel: u8,
        table: Vec<u32>,
    ) -> PlanResult<Self> {
        let dims = order_id_dims(usize::from(order_id.get()))
            .ok_or_else(|| PlanError::out_of_range("Order ID", "I.7", i64::from(order_id.get())))?;
        if usize::from(channel) >= NUM_CHANNELS {
            return Err(PlanError::out_of_range(
                "coefficient order channel",
                "I.3.1",
                i64::from(channel),
            ));
        }
        let natural = natural_coeff_order(dims.0, dims.1);
        if table.len() != natural.len() {
            return Err(PlanError::shape(
                "coefficient order length",
                "I.3.1",
                natural.len() as u64,
                table.len() as u64,
            ));
        }
        let mut sorted = table.clone();
        let mut expected = natural;
        sorted.sort_unstable();
        expected.sort_unstable();
        if sorted != expected {
            return Err(PlanError::shape(
                "coefficient order is not a permutation of the natural order",
                "I.3.1",
                sorted.len() as u64,
                sorted.len() as u64,
            ));
        }
        self.permutations.push(CoefficientOrder {
            order_id,
            channel,
            table: table.into_boxed_slice(),
        });
        Ok(self)
    }

    /// I.3.1's `used_orders` bitmask over the 13 Order IDs.
    #[must_use]
    pub fn used_orders(&self) -> u32 {
        self.permutations.iter().fold(0u32, |mask, order| {
            mask | (1u32 << u32::from(order.order_id.get()))
        })
    }

    /// The explicit orders, in insertion order.
    #[must_use]
    pub fn overrides(&self) -> &[CoefficientOrder] {
        &self.permutations
    }
}

/// One pass's entropy decisions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfPassEntropyPlan {
    /// I.3.1's coefficient orders.
    pub orders: OrderSet,
    /// I.3.3's histogram bundle: one context map over
    /// `495 * num_hf_presets * nb_block_ctx` pre-contexts.
    pub distributions: EntropyModelPlan,
    /// I.4's `hfp` for each pass group, in raster order.
    pub group_presets: Box<[PresetId]>,
}

/// The entropy stage.
///
/// **Deviation from `Encoder-plan1.md` §2.5,** which puts a `context_map` on
/// each `HfPresetPlan`. I.3.3 sizes *one* pre-clustered distribution list per
/// pass at `495 * num_hf_presets * nb_block_ctx`, and I.4 selects within it by
/// adding `495 * nb_block_ctx * hfp` to every context — so the preset is an
/// offset into a single per-pass model, not a model of its own. Modelling it
/// the advisor's way would make an unrepresentable plan expressible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntropyPlan {
    /// I.2.2's block-context model.
    pub block_context: HfBlockContextPlan,
    /// I.2.6's `num_hf_presets`.
    pub num_hf_presets: u32,
    /// One entry per pass, in pass order.
    pub passes: Box<[HfPassEntropyPlan]>,
}

impl EntropyPlan {
    /// The number of pre-clustering contexts one pass's context map must
    /// cover: `495 * num_hf_presets * nb_block_ctx` (I.3.3).
    #[must_use]
    pub fn pre_contexts(&self) -> u64 {
        CONTEXTS_PER_BLOCK_CTX
            .saturating_mul(u64::from(self.num_hf_presets))
            .saturating_mul(self.block_context.nb_block_ctx())
    }
}

// ---------------------------------------------------------------------------
// EmissionPlan
// ---------------------------------------------------------------------------

/// The TOC's section list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionLayout {
    /// The sections, in the order F.3.1 puts them on the wire.
    pub kinds: Box<[SectionKind]>,
}

impl SectionLayout {
    /// The layout `geometry` requires.
    #[must_use]
    pub fn for_geometry(geometry: &VardctGeometry) -> Self {
        Self {
            kinds: geometry.section_layout().into_boxed_slice(),
        }
    }
}

/// §D.3.6 `kAlpha` extra-channel parameters on a VarDCT frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraChannelDecision {
    /// Precision of the stored Modular extra channel (`1..=16`).
    pub bits_per_sample: u32,
    /// Whether RGB colour is premultiplied by this alpha (`alpha_associated`).
    pub alpha_associated: bool,
}

/// One pre-encoded LSB-first Modular sub-bitstream slice (unaligned bit length).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedBitSlice {
    /// Bit-packed bytes (length `>= ceil(bit_len / 8)`).
    pub bytes: Vec<u8>,
    /// Exact number of valid bits in `bytes`.
    pub bit_len: u64,
}

/// Pre-encoded extra-channel Modular sub-bitstreams invariant across VarDCT
/// quantizer probes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreEncodedExtraChannels {
    /// Encoded `GlobalModular` extra-channel sub-bitstream (for frames with
    /// `width <= group_dim && height <= group_dim`).
    pub global: Option<EncodedBitSlice>,
    /// Encoded `PassGroup` extra-channel sub-bitstreams, one per group (for
    /// multi-group frames).
    pub groups: Vec<EncodedBitSlice>,
    /// Total encoded bits across all sections.
    pub total_bits: u64,
}

impl PreEncodedExtraChannels {
    /// Approximate byte footprint (`ceil(total_bits / 8)`).
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bits.div_ceil(8)
    }
}

/// Optional Annex F/G/K/D.3.6 normative frame features attached to a VarDCT plan.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrameExtensions {
    /// Full-resolution image dimensions `(image_width, image_height)` when
    /// `upsampling > 1`; `None` means `upsampling == 1` (`stored == output`).
    pub upsampled_size: Option<(u32, u32)>,
    /// §K.2 `frame_header.upsampling` (`1, 2, 4, 8`; `0` or `1` means `1`).
    pub upsampling: u32,
    /// §F.6 per-pass right-shifts (`len == num_passes - 1`; empty when `num_passes == 1`).
    pub pass_shifts: Vec<u8>,
    /// §D.3.6 extra-channel descriptors (`kAlpha`).
    pub extra_channels: Vec<ExtraChannelDecision>,
    /// Stored extra-channel integer planes (`geometry.width() * geometry.height()` each).
    pub extra_planes: Vec<Vec<i32>>,
    /// Pre-encoded Modular sub-bitstreams for `extra_planes` (reused across
    /// rate/quality probes so extra channels are encoded once per frame).
    pub extra_cache: Option<std::sync::Arc<PreEncodedExtraChannels>>,
    /// §K.3 `PatchReference` atlases emitted as preceding `kReferenceOnly` Modular frames.
    pub patch_references: Vec<jpxl_core::patches::PatchReference>,
    /// §K.3.1 `PatchEntry` placements on the upsampled frame.
    pub patches: Vec<jpxl_core::patches::PatchEntry>,
    /// §K.4 `SplinesBundle` rendered after patches.
    pub splines: jpxl_core::splines::SplinesBundle,
    /// §K.5 `NoiseParams` LUT synthesized after splines (`upsampling == 1` only).
    pub noise: Option<jpxl_core::noise::NoiseParams>,
    /// Signal `ColourSpace::kGrey` in `ImageMetadata.colour_encoding` (18181-1 E.2)
    /// so single-channel greyscale inputs decode back as 1-channel greyscale.
    pub greyscale: bool,
}

impl FrameExtensions {
    /// Effective §K.2 upsampling factor (`1` when unset or `<= 1`).
    #[must_use]
    pub const fn effective_upsampling(&self) -> u32 {
        if self.upsampling <= 1 {
            1
        } else {
            self.upsampling
        }
    }

    /// Declared `SizeHeader` `(width, height)` for a stored `(stored_w, stored_h)` grid.
    #[must_use]
    pub const fn image_dimensions(&self, stored_w: u32, stored_h: u32) -> (u32, u32) {
        match self.upsampled_size {
            Some(dims) => dims,
            None => (stored_w, stored_h),
        }
    }
}

/// The last IR before bits: everything the writer needs, nothing it does not.
///
/// `spatial` and `quantized` are shared via [`Arc`] so entropy alternatives
/// (natural vs custom order, default vs custom block context, multi-preset)
/// do not deep-clone coefficient arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct EmissionPlan {
    /// The spatial decisions (shared across entropy overlays).
    pub spatial: std::sync::Arc<SpatialPlan>,
    /// The exact integers (shared across entropy overlays).
    pub quantized: std::sync::Arc<QuantizedFrameIr>,
    /// The entropy models.
    pub entropy: EntropyPlan,
    /// The TOC layout.
    pub sections: SectionLayout,
    /// Optional Annex F/G/K/D.3.6 frame extensions (`None` on ordinary frames).
    pub extensions: Option<std::sync::Arc<FrameExtensions>>,
}

/// The plan before entropy: the spatial decisions and the exact integers.
#[derive(Debug, Clone, PartialEq)]
pub struct PixelPlan {
    /// The spatial decisions.
    pub spatial: std::sync::Arc<SpatialPlan>,
    /// The exact integers.
    pub quantized: std::sync::Arc<QuantizedFrameIr>,
    /// Optional Annex F/G/K/D.3.6 frame extensions (`None` on ordinary frames).
    pub extensions: Option<std::sync::Arc<FrameExtensions>>,
}

impl PixelPlan {
    /// Wraps freshly built stages in new shared payloads.
    #[must_use]
    pub fn new(spatial: SpatialPlan, quantized: QuantizedFrameIr) -> Self {
        Self {
            spatial: std::sync::Arc::new(spatial),
            quantized: std::sync::Arc::new(quantized),
            extensions: None,
        }
    }

    /// Wraps already shared stages.
    #[must_use]
    pub const fn from_shared(
        spatial: std::sync::Arc<SpatialPlan>,
        quantized: std::sync::Arc<QuantizedFrameIr>,
    ) -> Self {
        Self {
            spatial,
            quantized,
            extensions: None,
        }
    }

    /// Attaches [`FrameExtensions`] to this pixel plan.
    #[must_use]
    pub fn with_extensions(mut self, ext: FrameExtensions) -> Self {
        self.extensions = Some(std::sync::Arc::new(ext));
        self
    }

    /// Exclusive access to [`FrameExtensions`] (initializing default if `None`).
    pub fn extensions_mut(&mut self) -> &mut FrameExtensions {
        let arc = self
            .extensions
            .get_or_insert_with(|| std::sync::Arc::new(FrameExtensions::default()));
        std::sync::Arc::make_mut(arc)
    }
}

impl EmissionPlan {
    /// Builds a plan that owns a new shared payload for `spatial` and
    /// `quantized`.
    #[must_use]
    pub fn new(
        spatial: SpatialPlan,
        quantized: QuantizedFrameIr,
        entropy: EntropyPlan,
        sections: SectionLayout,
    ) -> Self {
        Self {
            spatial: std::sync::Arc::new(spatial),
            quantized: std::sync::Arc::new(quantized),
            entropy,
            sections,
            extensions: None,
        }
    }

    /// Attaches entropy and sections to a pixel plan, sharing its payloads.
    #[must_use]
    pub fn from_pixels(pixels: &PixelPlan, entropy: EntropyPlan, sections: SectionLayout) -> Self {
        Self {
            spatial: std::sync::Arc::clone(&pixels.spatial),
            quantized: std::sync::Arc::clone(&pixels.quantized),
            entropy,
            sections,
            extensions: pixels.extensions.clone(),
        }
    }

    /// The pre-entropy part of this plan, sharing its payloads.
    #[must_use]
    pub fn pixels(&self) -> PixelPlan {
        PixelPlan {
            spatial: std::sync::Arc::clone(&self.spatial),
            quantized: std::sync::Arc::clone(&self.quantized),
            extensions: self.extensions.clone(),
        }
    }

    /// Attaches [`FrameExtensions`] to this emission plan.
    #[must_use]
    pub fn with_extensions(mut self, ext: FrameExtensions) -> Self {
        self.extensions = Some(std::sync::Arc::new(ext));
        self
    }

    /// Exclusive access to [`FrameExtensions`] (initializing default if `None`).
    pub fn extensions_mut(&mut self) -> &mut FrameExtensions {
        let arc = self
            .extensions
            .get_or_insert_with(|| std::sync::Arc::new(FrameExtensions::default()));
        std::sync::Arc::make_mut(arc)
    }

    /// Exclusive access to the spatial stage (COW via [`Arc::make_mut`]).
    pub fn spatial_mut(&mut self) -> &mut SpatialPlan {
        std::sync::Arc::make_mut(&mut self.spatial)
    }

    /// Exclusive access to the quantized stage (COW via [`Arc::make_mut`]).
    pub fn quantized_mut(&mut self) -> &mut QuantizedFrameIr {
        std::sync::Arc::make_mut(&mut self.quantized)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_block_context_map_has_the_shape_i22_states() {
        assert_eq!(DEFAULT_BLOCK_CTX_MAP.len(), 39);
        let max = DEFAULT_BLOCK_CTX_MAP
            .iter()
            .copied()
            .max()
            .expect("nonempty");
        assert_eq!(u64::from(max) + 1, DEFAULT_NB_BLOCK_CTX);
        const { assert!(DEFAULT_NB_BLOCK_CTX <= MAX_NB_BLOCK_CTX) };
        // Rows 2 and 3 (X and B) share their values; row 1 (Y) does not.
        assert_eq!(
            DEFAULT_BLOCK_CTX_MAP.get(13..26),
            DEFAULT_BLOCK_CTX_MAP.get(26..39)
        );
        assert_eq!(HfBlockContextPlan::Default.nb_block_ctx(), 15);
    }

    #[test]
    fn block_info_rows_are_the_varblock_sequence_relabelled() {
        let plan = LfGroupPlan {
            id: LfGroupId::new(0),
            blocks: vec![
                VarblockDecision {
                    origin: LfBlockPos::new(0, 0),
                    transform: TransformType::Dct16x16,
                    hf_mul: HfMul::new(3).expect("legal"),
                },
                VarblockDecision {
                    origin: LfBlockPos::new(2, 0),
                    transform: TransformType::Dct8x8,
                    hf_mul: HfMul::new(1).expect("legal"),
                },
            ]
            .into_boxed_slice(),
            cfl: CflGrid::zeros(BlockGrid {
                width: 1,
                height: 1,
            }),
            sharpness: SharpnessGrid::zeros(BlockGrid {
                width: 4,
                height: 2,
            }),
        };
        let [dct_select, mul] = plan.block_info_rows();
        assert_eq!(dct_select, vec![4, 0]);
        assert_eq!(mul, vec![2, 0]);
        assert_eq!(plan.nb_blocks(), 2);
    }

    #[test]
    fn an_order_override_must_be_a_permutation_of_the_natural_order() {
        // Order ID 0 is the 8x8 shape class: 64 cells.
        let natural = natural_coeff_order(8, 8);
        let mut swapped = natural.clone();
        swapped.swap(3, 40);
        let set = OrderSet::natural()
            .with_order(OrderId::new(0), 1, swapped)
            .expect("a permutation of the natural order");
        assert_eq!(set.used_orders(), 1);
        assert_eq!(set.overrides().len(), 1);

        let mut broken = natural;
        if let Some(first) = broken.first_mut() {
            *first = 4096;
        }
        assert!(matches!(
            OrderSet::natural().with_order(OrderId::new(0), 1, broken),
            Err(PlanError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            OrderSet::natural().with_order(OrderId::new(13), 1, Vec::new()),
            Err(PlanError::OutOfRange {
                what: "Order ID",
                ..
            })
        ));
    }

    #[test]
    fn a_histogram_needs_a_nonempty_alphabet_and_a_positive_total() {
        assert!(HistogramPlan::new(vec![1, 0, 3]).is_ok());
        assert!(HistogramPlan::new(Vec::new()).is_err());
        assert!(HistogramPlan::new(vec![0, 0]).is_err());
    }

    #[test]
    fn the_pre_context_count_is_i33s_product() {
        let plan = EntropyPlan {
            block_context: HfBlockContextPlan::Default,
            num_hf_presets: 2,
            passes: Box::new([]),
        };
        assert_eq!(plan.pre_contexts(), 495 * 2 * 15);
    }

    #[test]
    fn coefficient_arrays_are_sized_by_the_transforms_block_count() {
        assert!(
            VarblockCoefficients::new(
                TransformType::Dct16x16,
                core::array::from_fn(|_| vec![0i32; 4 * 64])
            )
            .is_ok()
        );
        assert!(matches!(
            VarblockCoefficients::new(
                TransformType::Dct16x16,
                core::array::from_fn(|_| vec![0i32; 64])
            ),
            Err(PlanError::ShapeMismatch { .. })
        ));
        // The bound `OrderSet::with_order` checks an Order ID against.
        assert_eq!(jpxl_core::varblock::NUM_ORDER_IDS, 13);
    }

    #[test]
    fn compact_arena_roundtrips_normal_and_overflow_coefficients() {
        let mut expected = [vec![0i32; 64], vec![0i32; 64], vec![0i32; 64]];
        if let Some(ch0) = expected.get_mut(0) {
            if let Some(slot) = ch0.get_mut(1) {
                *slot = i32::from(i16::MAX);
            }
            if let Some(slot) = ch0.get_mut(2) {
                *slot = i32::from(i16::MIN) + 1;
            }
            if let Some(slot) = ch0.get_mut(3) {
                *slot = i32::from(i16::MIN);
            }
        }
        if let Some(ch1) = expected.get_mut(1) {
            if let Some(slot) = ch1.get_mut(0) {
                *slot = 100_000;
            }
            if let Some(slot) = ch1.get_mut(17) {
                *slot = -250_000;
            }
            if let Some(slot) = ch1.get_mut(63) {
                *slot = i32::MAX;
            }
        }
        if let Some(ch2) = expected.get_mut(2) {
            if let Some(slot) = ch2.get_mut(5) {
                *slot = i32::MIN;
            }
            if let Some(slot) = ch2.get_mut(10) {
                *slot = -42;
            }
        }

        let mut arena_vec = vec![0i16; 192];
        let mut overflow_vec = Vec::new();
        for (c, ch) in expected.iter().enumerate() {
            let base = c * 64;
            for (i, &val) in ch.iter().enumerate() {
                let idx = base + i;
                if let Some(dst) = arena_vec.get_mut(idx) {
                    if val > i32::from(COMPACT_OVERFLOW_SENTINEL) && val <= i32::from(i16::MAX) {
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            *dst = val as i16;
                        }
                    } else {
                        *dst = COMPACT_OVERFLOW_SENTINEL;
                        overflow_vec.push((u32::try_from(idx).unwrap_or(u32::MAX), val));
                    }
                }
            }
        }

        let compact = VarblockCoefficients::from_compact_arena(
            TransformType::Dct8x8,
            arena_vec.into(),
            overflow_vec.into(),
            [0, 64, 128],
        )
        .expect("compact arena construction");
        let wide = VarblockCoefficients::new(TransformType::Dct8x8, expected.clone())
            .expect("wide construction");
        assert_eq!(compact, wide);
        for (c, ch) in expected.iter().enumerate() {
            let slice = compact.channel_coeffs(c).expect("channel slice");
            assert_eq!(slice.to_vec(), *ch);
        }
    }
}
