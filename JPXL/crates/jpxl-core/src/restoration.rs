//! Annex J restoration-filter kernels (18181-1 J.3 Gabor-like transform and
//! J.4 edge-preserving filter), direction-neutral.
//!
//! These are the leaf kernels both trees need: the decoder to reconstruct a
//! frame, and the encoder's plan renderer to predict what the decoder will
//! reconstruct from a candidate plan. Each tree keeps its own orchestration —
//! which planes, which sigma field, in what order — and both are checked
//! against the external decoders, so a kernel bug here cannot be accepted by
//! one side alone.
//!
//! The four J.4 readings that the printed clause leaves open are pinned as
//! named constants, with the values the end-to-end flip-point probe of
//! 2026-08-03 confirmed (see `docs/experiments/2026-08-03-vardct-flip-point-probe.md`):
//! steps are selected by J.4.1's explicit conditions; the border multiplier is
//! evaluated at the reference pixel; the skip test reads the 8x8 block's own
//! sigma; and a step measures distances on its own input.

/// Dimensions of an `f32` sample plane stored in raster order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneDims {
    /// Samples per row.
    pub width: usize,
    /// Number of rows.
    pub height: usize,
}

impl PlaneDims {
    /// A plane of `width` by `height` samples.
    #[must_use]
    pub const fn new(width: usize, height: usize) -> Self {
        Self { width, height }
    }

    /// Number of samples a plane of this shape holds.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.width.saturating_mul(self.height)
    }

    /// Whether the plane holds no samples.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// `usize` to `i64` without a lint-triggering `as` cast.
fn as_i64(v: usize) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

/// 18181-1 5.2 `Mirror1D`: folds an out-of-range coordinate back into
/// `[0, size)` by reflecting about the half-sample outside each edge, as
/// many times as a narrow plane needs.
#[must_use]
pub fn mirror1d(coord: i64, size: usize) -> usize {
    if size == 0 {
        return 0;
    }
    let size_i = as_i64(size);
    let mut c = coord;
    loop {
        if c < 0 {
            c = -c - 1;
        } else if c >= size_i {
            c = 2 * size_i - 1 - c;
        } else {
            return usize::try_from(c).unwrap_or(0);
        }
    }
}

/// Reads `plane` at `(x, y)`, mirroring per 5.2 outside the plane.
#[must_use]
pub fn sample_mirrored(plane: &[f32], dims: PlaneDims, x: i64, y: i64) -> f32 {
    let px = mirror1d(x, dims.width);
    let py = mirror1d(y, dims.height);
    plane
        .get(py.saturating_mul(dims.width).saturating_add(px))
        .copied()
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// J.3 — Gabor-like transform
// ---------------------------------------------------------------------------

/// Table J.1 default first-ring Gabor weight (`gab_*_weight1`).
pub const DEFAULT_GAB_WEIGHT1: f32 = 0.115_169_525;
/// Table J.1 default second-ring Gabor weight (`gab_*_weight2`).
pub const DEFAULT_GAB_WEIGHT2: f32 = 0.061_248_592;

/// The normalized J.3 kernel for one channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaborKernel {
    /// Weight of the reference sample.
    pub centre: f32,
    /// Weight of each of the four edge neighbours.
    pub edge: f32,
    /// Weight of each of the four corner neighbours.
    pub corner: f32,
}

impl GaborKernel {
    /// Builds the normalized kernel from one channel's `weight1`/`weight2`.
    ///
    /// `None` when `1 + 4 w1 + 4 w2` is zero or not finite, which would
    /// divide by zero in the clause's rescale.
    #[must_use]
    pub fn new(weight1: f32, weight2: f32) -> Option<Self> {
        let unnormalized_sum = 4.0f32.mul_add(weight2, 4.0f32.mul_add(weight1, 1.0));
        if !unnormalized_sum.is_finite() || unnormalized_sum == 0.0 {
            return None;
        }
        let scale = 1.0 / unnormalized_sum;
        Some(Self {
            centre: scale,
            edge: weight1 * scale,
            corner: weight2 * scale,
        })
    }

    /// The Table J.1 default kernel.
    #[must_use]
    pub fn defaults() -> Self {
        // The defaults sum to a finite positive value, so `new` cannot fail.
        Self::new(DEFAULT_GAB_WEIGHT1, DEFAULT_GAB_WEIGHT2).unwrap_or(Self {
            centre: 1.0,
            edge: 0.0,
            corner: 0.0,
        })
    }

    /// Weight of the tap at offset `(dx, dy)`, each in `-1..=1`.
    #[must_use]
    pub const fn weight_at(&self, dx: i64, dy: i64) -> f32 {
        match (dx, dy) {
            (0, 0) => self.centre,
            (0, _) | (_, 0) => self.edge,
            _ => self.corner,
        }
    }
}

/// Applies J.3 to one plane, writing into `output`. Every output sample reads
/// the unfiltered neighbourhood; both slices must hold `dims.len()` samples
/// (anything else leaves `output` untouched).
pub fn gaborish_into(input: &[f32], output: &mut [f32], dims: PlaneDims, kernel: &GaborKernel) {
    if input.len() != dims.len() || output.len() != dims.len() {
        return;
    }
    gaborish_rows_into(input, output, dims, 0..dims.height, kernel);
}

/// Applies J.3 to rows `rows` of `input` (`dims`), writing `rows.len() * dims.width`
/// samples into `output`. Bit-identical to [`gaborish_into`] on those rows for
/// every row partition.
pub fn gaborish_rows_into(
    input: &[f32],
    output: &mut [f32],
    dims: PlaneDims,
    rows: core::ops::Range<usize>,
    kernel: &GaborKernel,
) {
    if input.len() != dims.len()
        || rows.end > dims.height
        || output.len() != rows.len().saturating_mul(dims.width)
    {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_fma() {
        // SAFETY: `gaborish_rows_into_fma` only requires that the host support
        // AVX2 and FMA, which `has_fma` has just confirmed.
        #[allow(unsafe_code)]
        unsafe {
            gaborish_rows_into_fma(input, output, dims, rows, kernel);
        }
        return;
    }
    gaborish_rows_into_impl(input, output, dims, rows, kernel);
}

/// Applies J.3 to rows `rows` of a padded plane (`pad >= 1`), writing
/// `rows.len() * dims.width` samples into `output`. Bit-identical to
/// [`gaborish_rows_into`] because `PaddedPlane` mirrors borders per §5.2.
pub fn gaborish_padded_rows_into(
    input: &PaddedPlane,
    output: &mut [f32],
    rows: core::ops::Range<usize>,
    kernel: &GaborKernel,
) {
    let dims = input.dims();
    if input.pad() < 1
        || rows.end > dims.height
        || output.len() != rows.len().saturating_mul(dims.width)
    {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_fma() {
        // SAFETY: `gaborish_padded_rows_into_fma` only requires that the host
        // support AVX2 and FMA, which `has_fma` has just confirmed.
        #[allow(unsafe_code)]
        unsafe {
            gaborish_padded_rows_into_fma(input, output, rows, kernel);
        }
        return;
    }
    gaborish_padded_rows_into_impl(input, output, rows, kernel);
}

/// [`gaborish_rows_into`] compiled with hardware fused multiply-add.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn gaborish_rows_into_fma(
    input: &[f32],
    output: &mut [f32],
    dims: PlaneDims,
    rows: core::ops::Range<usize>,
    kernel: &GaborKernel,
) {
    gaborish_rows_into_impl(input, output, dims, rows, kernel);
}

/// [`gaborish_padded_rows_into`] compiled with hardware fused multiply-add.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn gaborish_padded_rows_into_fma(
    input: &PaddedPlane,
    output: &mut [f32],
    rows: core::ops::Range<usize>,
    kernel: &GaborKernel,
) {
    gaborish_padded_rows_into_impl(input, output, rows, kernel);
}

/// Interior row kernel: computes the 9-tap J.3 sum in exact `dy=-1..=1`,
/// `dx=-1..=1` FMA order over contiguous unmirrored slices.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "contiguous tap-row slices for auto-vectorized 9-tap FMA kernel"
)]
fn gaborish_contiguous_row(
    p_l: &[f32],
    p_c: &[f32],
    p_r: &[f32],
    c_l: &[f32],
    c_c: &[f32],
    c_r: &[f32],
    n_l: &[f32],
    n_c: &[f32],
    n_r: &[f32],
    dst: &mut [f32],
    kernel: &GaborKernel,
) {
    let w_corner = kernel.corner;
    let w_edge = kernel.edge;
    let w_centre = kernel.centre;
    for (((((((((&pl, &pc), &pr), &cl), &cc), &cr), &nl), &nc), &nr), out) in p_l
        .iter()
        .zip(p_c)
        .zip(p_r)
        .zip(c_l)
        .zip(c_c)
        .zip(c_r)
        .zip(n_l)
        .zip(n_c)
        .zip(n_r)
        .zip(dst)
    {
        let mut acc = 0.0f32;
        acc = w_corner.mul_add(pl, acc);
        acc = w_edge.mul_add(pc, acc);
        acc = w_corner.mul_add(pr, acc);
        acc = w_edge.mul_add(cl, acc);
        acc = w_centre.mul_add(cc, acc);
        acc = w_edge.mul_add(cr, acc);
        acc = w_corner.mul_add(nl, acc);
        acc = w_edge.mul_add(nc, acc);
        acc = w_corner.mul_add(nr, acc);
        *out = acc;
    }
}

#[inline(always)]
fn gaborish_rows_into_impl(
    input: &[f32],
    output: &mut [f32],
    dims: PlaneDims,
    rows: core::ops::Range<usize>,
    kernel: &GaborKernel,
) {
    let w = dims.width;
    let h = dims.height;
    if w == 0 || h == 0 {
        return;
    }
    for (row_idx, y) in rows.enumerate() {
        let yi = as_i64(y);
        let y_prev = mirror1d(yi - 1, h);
        let y_next = mirror1d(yi + 1, h);
        let Some(out_row) = output.get_mut(row_idx * w..(row_idx + 1) * w) else {
            continue;
        };
        if w < 3 {
            for (x, slot) in out_row.iter_mut().enumerate() {
                let xi = as_i64(x);
                let mut acc = 0.0f32;
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let wt = kernel.weight_at(dx, dy);
                        acc = wt.mul_add(sample_mirrored(input, dims, xi + dx, yi + dy), acc);
                    }
                }
                *slot = acc;
            }
            continue;
        }
        let (Some(r_prev), Some(r_cur), Some(r_next)) = (
            input.get(y_prev * w..(y_prev + 1) * w),
            input.get(y * w..(y + 1) * w),
            input.get(y_next * w..(y_next + 1) * w),
        ) else {
            continue;
        };
        // Left border column (x = 0): mirror(-1, w) == 0.
        if let (Some(slot), Some(&p0), Some(&p1), Some(&c0), Some(&c1), Some(&n0), Some(&n1)) = (
            out_row.first_mut(),
            r_prev.first(),
            r_prev.get(1),
            r_cur.first(),
            r_cur.get(1),
            r_next.first(),
            r_next.get(1),
        ) {
            let mut acc = 0.0f32;
            acc = kernel.corner.mul_add(p0, acc);
            acc = kernel.edge.mul_add(p0, acc);
            acc = kernel.corner.mul_add(p1, acc);
            acc = kernel.edge.mul_add(c0, acc);
            acc = kernel.centre.mul_add(c0, acc);
            acc = kernel.edge.mul_add(c1, acc);
            acc = kernel.corner.mul_add(n0, acc);
            acc = kernel.edge.mul_add(n0, acc);
            acc = kernel.corner.mul_add(n1, acc);
            *slot = acc;
        }
        // Interior columns (1..w-1).
        let n = w - 2;
        if let (
            Some(p_l),
            Some(p_c),
            Some(p_r),
            Some(c_l),
            Some(c_c),
            Some(c_r),
            Some(n_l),
            Some(n_c),
            Some(n_r),
            Some(dst),
        ) = (
            r_prev.get(0..n),
            r_prev.get(1..n + 1),
            r_prev.get(2..n + 2),
            r_cur.get(0..n),
            r_cur.get(1..n + 1),
            r_cur.get(2..n + 2),
            r_next.get(0..n),
            r_next.get(1..n + 1),
            r_next.get(2..n + 2),
            out_row.get_mut(1..n + 1),
        ) {
            gaborish_contiguous_row(p_l, p_c, p_r, c_l, c_c, c_r, n_l, n_c, n_r, dst, kernel);
        }
        // Right border column (x = w - 1): mirror(w, w) == w - 1.
        if let (Some(slot), Some(&pl), Some(&pr), Some(&cl), Some(&cr), Some(&nl), Some(&nr)) = (
            out_row.last_mut(),
            r_prev.get(w - 2),
            r_prev.get(w - 1),
            r_cur.get(w - 2),
            r_cur.get(w - 1),
            r_next.get(w - 2),
            r_next.get(w - 1),
        ) {
            let mut acc = 0.0f32;
            acc = kernel.corner.mul_add(pl, acc);
            acc = kernel.edge.mul_add(pr, acc);
            acc = kernel.corner.mul_add(pr, acc);
            acc = kernel.edge.mul_add(cl, acc);
            acc = kernel.centre.mul_add(cr, acc);
            acc = kernel.edge.mul_add(cr, acc);
            acc = kernel.corner.mul_add(nl, acc);
            acc = kernel.edge.mul_add(nr, acc);
            acc = kernel.corner.mul_add(nr, acc);
            *slot = acc;
        }
    }
}

#[inline(always)]
fn gaborish_padded_rows_into_impl(
    input: &PaddedPlane,
    output: &mut [f32],
    rows: core::ops::Range<usize>,
    kernel: &GaborKernel,
) {
    let w = input.dims().width;
    if w == 0 {
        return;
    }
    for (row_idx, y) in rows.enumerate() {
        let yi = as_i64(y);
        let Some(out_row) = output.get_mut(row_idx * w..(row_idx + 1) * w) else {
            continue;
        };
        let p_l = input.row_from(yi - 1, -1);
        let p_c = input.row_from(yi - 1, 0);
        let p_r = input.row_from(yi - 1, 1);
        let c_l = input.row_from(yi, -1);
        let c_c = input.row_from(yi, 0);
        let c_r = input.row_from(yi, 1);
        let n_l = input.row_from(yi + 1, -1);
        let n_c = input.row_from(yi + 1, 0);
        let n_r = input.row_from(yi + 1, 1);
        if let (
            Some(p_l),
            Some(p_c),
            Some(p_r),
            Some(c_l),
            Some(c_c),
            Some(c_r),
            Some(n_l),
            Some(n_c),
            Some(n_r),
        ) = (
            p_l.get(..w),
            p_c.get(..w),
            p_r.get(..w),
            c_l.get(..w),
            c_c.get(..w),
            c_r.get(..w),
            n_l.get(..w),
            n_c.get(..w),
            n_r.get(..w),
        ) {
            gaborish_contiguous_row(p_l, p_c, p_r, c_l, c_c, c_r, n_l, n_c, n_r, out_row, kernel);
        }
    }
}

// ---------------------------------------------------------------------------
// J.4 — edge-preserving filter
// ---------------------------------------------------------------------------

/// Side of the block grid that sigma, `Sharpness` and the border predicate
/// are defined on.
pub const EPF_BLOCK_DIM: usize = 8;

const BLOCK_DIM_I: i64 = 8;

/// J.4.3: a block whose sigma is below this is left untouched by every step.
pub const EPF_SIGMA_SKIP_THRESHOLD: f32 = 0.3;

/// J.4.3: the constant that scales the per-step sigma scales.
pub const EPF_STEP_MULTIPLIER_BASE: f32 = 1.65;

/// Table J.1 default `epf_channel_scale`.
pub const DEFAULT_EPF_CHANNEL_SCALE: [f32; 3] = [40.0, 5.0, 3.5];

/// Table J.1 default `epf_sharp_lut`: `{0, 1/7, 2/7, ..., 6/7, 1}`.
pub const DEFAULT_EPF_SHARP_LUT: [f32; 8] = [
    0.0,
    1.0 / 7.0,
    2.0 / 7.0,
    3.0 / 7.0,
    4.0 / 7.0,
    5.0 / 7.0,
    6.0 / 7.0,
    1.0,
];

/// Edge-preserving-filter parameters (18181-1 J.1, J.4), iteration count
/// excluded: the caller says how many steps to run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpfParams {
    /// Sharpness lookup table.
    pub sharp_lut: [f32; 8],
    /// Per-channel weight scaling.
    pub channel_scale: [f32; 3],
    /// Multiplier tying sigma to the quantizer.
    pub quant_mul: f32,
    /// Sigma scale for step 0.
    pub pass0_sigma_scale: f32,
    /// Sigma scale for step 2.
    pub pass2_sigma_scale: f32,
    /// Distance multiplier on block borders.
    pub border_sad_mul: f32,
}

impl Default for EpfParams {
    /// The Table J.1 defaults.
    fn default() -> Self {
        Self {
            sharp_lut: DEFAULT_EPF_SHARP_LUT,
            channel_scale: DEFAULT_EPF_CHANNEL_SCALE,
            quant_mul: 0.46,
            pass0_sigma_scale: 0.9,
            pass2_sigma_scale: 6.5,
            border_sad_mul: 2.0 / 3.0,
        }
    }
}

/// J.4.2 `coords`: the five-pixel cross a distance is summed over.
const CROSS_COORDS: [(i64, i64); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];

/// J.4.4 step-0 kernel: the reference pixel plus the twelve pixels at L1
/// distance at most 2.
const STEP0_KERNEL_COORDS: [(i64, i64); 13] = [
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 1),
    (-1, 1),
    (-1, -1),
    (-2, 0),
    (2, 0),
    (0, 2),
    (0, -2),
];

/// One of the up-to-three J.4 filter steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpfStep {
    /// 13-tap step, cross distances. Runs only when `epf_iters == 3`.
    Step0,
    /// 5-tap step, cross distances. Runs whenever the filter runs.
    Step1,
    /// 5-tap step, single-pixel distances. Runs when `epf_iters >= 2`.
    Step2,
}

impl EpfStep {
    /// The step's J.4.4 kernel.
    #[must_use]
    pub const fn kernel(self) -> &'static [(i64, i64)] {
        match self {
            Self::Step0 => &STEP0_KERNEL_COORDS,
            Self::Step1 | Self::Step2 => &CROSS_COORDS,
        }
    }

    /// J.4.3 `step_multiplier[step]`.
    #[must_use]
    pub fn step_multiplier(self, params: &EpfParams) -> f32 {
        let scale = match self {
            Self::Step0 => params.pass0_sigma_scale,
            Self::Step1 => 1.0,
            Self::Step2 => params.pass2_sigma_scale,
        };
        EPF_STEP_MULTIPLIER_BASE * scale
    }
}

/// The steps J.4.1's explicit conditions select for `epf_iters`, in
/// execution order. Values above 3 fold onto 3.
#[must_use]
pub const fn epf_steps(iters: u8) -> &'static [EpfStep] {
    use EpfStep::{Step0, Step1, Step2};
    match iters {
        0 => &[],
        1 => &[Step1],
        2 => &[Step1, Step2],
        _ => &[Step0, Step1, Step2],
    }
}

/// The 8x8 block grid covering a plane: `(ceil(w/8), ceil(h/8))`.
#[must_use]
pub const fn block_grid(dims: PlaneDims) -> (usize, usize) {
    (
        dims.width.div_ceil(EPF_BLOCK_DIM),
        dims.height.div_ceil(EPF_BLOCK_DIM),
    )
}

/// J.4.3's sigma for a VarDCT block: `mul * epf_quant_mul * epf_sharp_lut[s]`.
///
/// `sharpness` above 7 reads the last table entry.
#[must_use]
pub fn vardct_sigma(quantization_width: f32, sharpness: u8, params: &EpfParams) -> f32 {
    let lut = params
        .sharp_lut
        .get(usize::from(sharpness))
        .or(params.sharp_lut.last())
        .copied()
        .unwrap_or(0.0);
    quantization_width * params.quant_mul * lut
}

/// J.4.3: whether a coordinate pair sits on a block edge (either coordinate
/// is `0` or `7` modulo 8, Euclidean remainder for negative taps).
#[must_use]
pub const fn at_block_border(x: i64, y: i64) -> bool {
    let rx = x.rem_euclid(BLOCK_DIM_I);
    let ry = y.rem_euclid(BLOCK_DIM_I);
    rx == 0 || rx == BLOCK_DIM_I - 1 || ry == 0 || ry == BLOCK_DIM_I - 1
}

/// J.4.3 `Weight()`. A zero distance returns exactly 1 whatever the sigma.
#[must_use]
pub fn epf_weight(
    distance: f32,
    sigma: f32,
    step: EpfStep,
    at_border: bool,
    params: &EpfParams,
) -> f32 {
    epf_weight_with_inv_sigma(
        distance,
        epf_inv_sigma(sigma, step, params),
        at_border,
        params,
    )
}

/// The reciprocal-sigma factor [`epf_weight`] applies, which depends only on
/// the step, the parameters, and the block's sigma — never on the pixel.
///
/// Split out so the row filter can compute it once per 8×8 block instead of
/// once per tap per pixel. The filter evaluates a dozen taps at every pixel,
/// so the inlined form issued that many identical `divss`es per pixel; the
/// divide was visible in the kernel's profile.
#[must_use]
#[inline]
pub fn epf_inv_sigma(sigma: f32, step: EpfStep, params: &EpfParams) -> f32 {
    step.step_multiplier(params) * 4.0 * (1.0 - 0.5f32.sqrt()) / sigma
}

/// [`epf_weight`] with the reciprocal-sigma factor already computed.
///
/// Same arithmetic in the same order on the same values, so hoisting the
/// factor out of a loop cannot change a weight.
#[must_use]
#[inline]
pub fn epf_weight_with_inv_sigma(
    distance: f32,
    inv_sigma: f32,
    at_border: bool,
    params: &EpfParams,
) -> f32 {
    let position_multiplier = if at_border {
        params.border_sad_mul
    } else {
        1.0
    };
    let scaled_distance = position_multiplier * distance;
    if scaled_distance == 0.0 {
        return 1.0;
    }
    let v = scaled_distance.mul_add(-inv_sigma, 1.0);
    if v > 0.0 { v } else { 0.0 }
}

/// J.4.3's per-8x8-block sigma over the [`block_grid`] of the planes being
/// filtered, indexed `by * blocks_x + bx`.
#[derive(Debug, Clone, Copy)]
pub struct SigmaField<'a> {
    sigma: &'a [f32],
    blocks_x: usize,
    blocks_y: usize,
}

impl<'a> SigmaField<'a> {
    /// Wraps a per-block sigma plane; `None` unless it holds exactly
    /// `blocks_x * blocks_y` values.
    #[must_use]
    pub fn new(sigma: &'a [f32], blocks_x: usize, blocks_y: usize) -> Option<Self> {
        (sigma.len() == blocks_x.saturating_mul(blocks_y)).then_some(Self {
            sigma,
            blocks_x,
            blocks_y,
        })
    }

    /// Blocks per row.
    #[must_use]
    pub const fn blocks_x(&self) -> usize {
        self.blocks_x
    }

    /// Rows of blocks.
    #[must_use]
    pub const fn blocks_y(&self) -> usize {
        self.blocks_y
    }

    /// Sigma of block `(bx, by)`.
    #[must_use]
    pub fn sigma_at(&self, bx: usize, by: usize) -> f32 {
        self.sigma
            .get(by.saturating_mul(self.blocks_x).saturating_add(bx))
            .copied()
            .unwrap_or(0.0)
    }
}

/// A plane with a mirrored border of `pad` samples on every side, so a filter
/// tap reads a contiguous row slice instead of mirroring per access.
#[derive(Debug, Clone, PartialEq)]
pub struct PaddedPlane {
    width: usize,
    height: usize,
    y_origin: usize,
    row_count: usize,
    pad: usize,
    stride: usize,
    data: Vec<f32>,
}

impl PaddedPlane {
    /// Pads `plane` (`dims`) by `pad` mirrored samples; `None` if the plane's
    /// length disagrees with `dims`.
    #[must_use]
    pub fn new(plane: &[f32], dims: PlaneDims, pad: usize) -> Option<Self> {
        Self::new_in(plane, dims, pad, Vec::new())
    }

    /// [`Self::new`] building into `storage`, so a caller that pads the same
    /// shape repeatedly reuses one allocation. Every padded sample — mirror
    /// margins included — is written below, so stale contents cannot leak
    /// into the result and the output is identical to [`Self::new`]'s.
    #[must_use]
    pub fn new_in(plane: &[f32], dims: PlaneDims, pad: usize, storage: Vec<f32>) -> Option<Self> {
        if plane.len() != dims.len() || dims.is_empty() {
            return None;
        }
        Self::from_row_window_in(dims, 0, dims.height, pad, storage, |sy| {
            plane.get(sy * dims.width..sy * dims.width + dims.width)
        })
    }

    /// Builds a padded window covering image rows `y_origin..y_origin + row_count`
    /// plus `pad` rows above and below (total `row_count + 2 * pad` rows),
    /// mirroring vertical and horizontal coordinates against the full frame
    /// `dims` per 18181-1 §5.2.
    ///
    /// `fetch_row(sy)` is called with mirrored image row indices `sy < dims.height`
    /// and must return a slice of length `dims.width`.
    #[must_use]
    pub fn from_row_window_in<'a>(
        dims: PlaneDims,
        y_origin: usize,
        row_count: usize,
        pad: usize,
        mut storage: Vec<f32>,
        mut fetch_row: impl FnMut(usize) -> Option<&'a [f32]>,
    ) -> Option<Self> {
        if dims.is_empty() || row_count == 0 || y_origin.checked_add(row_count)? > dims.height {
            return None;
        }
        let stride = dims.width + 2 * pad;
        let rows = row_count + 2 * pad;
        let needed = stride.checked_mul(rows)?;
        if storage.is_empty() {
            storage = vec![0.0f32; needed];
        } else {
            storage.truncate(needed);
            storage.resize(needed, 0.0f32);
        }
        let mut data = storage;
        for py in 0..rows {
            let image_y = as_i64(y_origin) + as_i64(py) - as_i64(pad);
            let sy = mirror1d(image_y, dims.height);
            let src = fetch_row(sy)?;
            if src.len() != dims.width {
                return None;
            }
            let dst = data.get_mut(py * stride..py * stride + stride)?;
            dst.get_mut(pad..pad + dims.width)?.copy_from_slice(src);
            for px in 0..pad {
                let left = src
                    .get(mirror1d(as_i64(px) - as_i64(pad), dims.width))
                    .copied()?;
                let right = src
                    .get(mirror1d(
                        as_i64(dims.width + pad + px) - as_i64(pad),
                        dims.width,
                    ))
                    .copied()?;
                *dst.get_mut(px)? = left;
                *dst.get_mut(pad + dims.width + px)? = right;
            }
        }
        Some(Self {
            width: dims.width,
            height: dims.height,
            y_origin,
            row_count,
            pad,
            stride,
            data,
        })
    }

    /// The padding on each side.
    #[must_use]
    pub const fn pad(&self) -> usize {
        self.pad
    }

    /// The unpadded dimensions of the full frame.
    #[must_use]
    pub const fn dims(&self) -> PlaneDims {
        PlaneDims::new(self.width, self.height)
    }

    /// Image row `y` (which may be in the padding,
    /// `y_origin - pad .. y_origin + row_count + pad`) with `dx` extra leading
    /// offset: the slice starts at image column `dx - pad` and runs to the end
    /// of the padded row. Empty outside the padded window.
    #[must_use]
    pub fn row_from(&self, y: i64, dx: i64) -> &[f32] {
        let py = y - as_i64(self.y_origin) + as_i64(self.pad);
        let px = dx + as_i64(self.pad);
        if py < 0 || px < 0 {
            return &[];
        }
        let (Ok(py), Ok(px)) = (usize::try_from(py), usize::try_from(px)) else {
            return &[];
        };
        if py >= self.row_count + 2 * self.pad || px > self.stride {
            return &[];
        }
        self.data
            .get(py * self.stride + px..py * self.stride + self.stride)
            .unwrap_or(&[])
    }

    /// Consumes the plane, handing its backing storage back for reuse with
    /// [`Self::new_in`].
    #[must_use]
    pub fn into_storage(self) -> Vec<f32> {
        self.data
    }
}

/// Padding the J.4 kernels need: the widest tap reach (2) plus the cross (1).
pub const EPF_PAD: usize = 3;

thread_local! {
    /// Per-thread scratch for [`epf_step_rows_impl`]'s flat tap-distance table.
    /// Every active row overwrites every used tap slot before reading it, so
    /// reuse across bands cannot affect any output sample.
    static EPF_DIST_SCRATCH: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs one J.4 step over rows `rows` of the three padded colour planes,
/// writing those rows (each `dims.width` long, contiguous) into `out`.
///
/// Distances and weights are accumulated in exactly the per-pixel order of
/// the clause (component outer, cross inner; taps in kernel order), so
/// banding the rows across workers cannot change a sample.
///
/// `None` if the planes are not padded by at least [`EPF_PAD`], a row is out
/// of range, or `out` does not hold the rows.
#[must_use]
pub fn epf_step_rows(
    step: EpfStep,
    input: &[PaddedPlane; 3],
    params: &EpfParams,
    sigma: &SigmaField<'_>,
    rows: core::ops::Range<usize>,
    out: &mut [&mut [f32]; 3],
) -> Option<()> {
    // Borrow scratch *outside* `#[target_feature(enable = "avx2,fma")]` so
    // the FMA kernel does not execute inside a `LocalKey::with` closure
    // (which would drop the target feature and fall back to libm `fmaf`).
    EPF_DIST_SCRATCH.with(|cell| {
        let mut dist = cell.borrow_mut();
        #[cfg(target_arch = "x86_64")]
        if crate::cpu::has_fma() {
            // SAFETY: `epf_step_rows_fma` only requires that the host support
            // AVX2 and FMA, which `has_fma` has just confirmed.
            #[allow(unsafe_code)]
            return unsafe { epf_step_rows_fma(step, input, params, sigma, rows, out, &mut dist) };
        }
        epf_step_rows_impl::<false>(step, input, params, sigma, rows, out, &mut dist)
    })
}

/// [`epf_step_rows`] compiled with hardware fused multiply-add.
///
/// Calling it is `unsafe` unless the host supports AVX2 and FMA (see
/// [`crate::cpu::has_fma`]); that is the whole contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn epf_step_rows_fma(
    step: EpfStep,
    input: &[PaddedPlane; 3],
    params: &EpfParams,
    sigma: &SigmaField<'_>,
    rows: core::ops::Range<usize>,
    out: &mut [&mut [f32]; 3],
    dist: &mut Vec<f32>,
) -> Option<()> {
    epf_step_rows_impl::<true>(step, input, params, sigma, rows, out, dist)
}

#[inline(always)]
fn compute_tap_dist_row(
    dst: &mut [f32],
    input: &[PaddedPlane; 3],
    params: &EpfParams,
    cross: &[(i64, i64)],
    yi: i64,
    kx: i64,
    ky: i64,
) {
    dst.fill(0.0);
    for (c, plane) in input.iter().enumerate() {
        let scale = params.channel_scale.get(c).copied().unwrap_or(0.0);
        for &(ix, iy) in cross {
            let a = plane.row_from(yi + iy, ix);
            let b = plane.row_from(yi + ky + iy, kx + ix);
            for ((acc, &a), &b) in dst.iter_mut().zip(a).zip(b) {
                *acc = (a - b).abs().mul_add(scale, *acc);
            }
        }
    }
}

#[inline(always)]
fn compute_tap_dist_pixel(
    input: &[PaddedPlane; 3],
    params: &EpfParams,
    cross: &[(i64, i64)],
    yi: i64,
    x: usize,
    kx: i64,
    ky: i64,
) -> f32 {
    let mut acc = 0.0f32;
    for (c, plane) in input.iter().enumerate() {
        let scale = params.channel_scale.get(c).copied().unwrap_or(0.0);
        for &(ix, iy) in cross {
            let a = plane.row_from(yi + iy, ix).get(x).copied().unwrap_or(0.0);
            let b = plane
                .row_from(yi + ky + iy, kx + ix)
                .get(x)
                .copied()
                .unwrap_or(0.0);
            acc = (a - b).abs().mul_add(scale, acc);
        }
    }
    acc
}

/// The J.4 row filter. With `LANES = false` every pixel runs the per-pixel
/// weight loop: the readable reference, which non-FMA hosts dispatch to and
/// which `lane_path_matches_the_per_pixel_reference_bitwise` holds the lane
/// path to. With `LANES = true` full 8-wide blocks go through
/// [`weigh_block_lanes`] instead (bit-identical by construction).
#[inline(always)]
fn epf_step_rows_impl<const LANES: bool>(
    step: EpfStep,
    input: &[PaddedPlane; 3],
    params: &EpfParams,
    sigma: &SigmaField<'_>,
    rows: core::ops::Range<usize>,
    out: &mut [&mut [f32]; 3],
    dist: &mut Vec<f32>,
) -> Option<()> {
    let dims = input[0].dims();
    let width = dims.width;
    if input.iter().any(|p| p.pad() < EPF_PAD || p.dims() != dims) {
        return None;
    }
    if rows.end > dims.height || out.iter().any(|o| o.len() != width * rows.len()) {
        return None;
    }
    if (sigma.blocks_x(), sigma.blocks_y()) != block_grid(dims) {
        return None;
    }
    let taps = step.kernel();
    let num_taps = taps.len();
    let cross: &[(i64, i64)] = if step == EpfStep::Step2 {
        &[(0, 0)]
    } else {
        &CROSS_COORDS
    };
    let slots_needed = if step == EpfStep::Step0 {
        num_taps + 2
    } else {
        num_taps
    };
    let total_dist = slots_needed.saturating_mul(width);

    if dist.len() < total_dist {
        dist.resize(total_dist, 0.0);
    }
    // Tap 0 is always `(0, 0)`, whose self-distance is identically 0.0.
    if let Some(slot0) = dist.get_mut(..width) {
        slot0.fill(0.0);
    }

    let mut tap_rows_buf: [[&[f32]; 3]; 13] = [[&[]; 3]; 13];

    for (row_index, y) in rows.enumerate() {
        let yi = as_i64(y);
        // J.4.2: tap distances, exploiting exact IEEE-754 symmetry
        // `|a - b| == |b - a|` across opposite taps (horizontal mirrors
        // within the same row, vertical mirrors from rows `y - 1` and
        // `y - 2`). Each reused term sums the same cross pairs in the
        // same order, so results are bit-identical to computing all taps.
        match step {
            EpfStep::Step1 | EpfStep::Step2 => {
                // Taps: 0=(0,0), 1=(-1,0), 2=(1,0), 3=(0,-1), 4=(0,1).
                if row_index >= 1 {
                    dist.copy_within(4 * width..5 * width, 3 * width);
                } else if let Some(d3) = dist.get_mut(3 * width..4 * width) {
                    compute_tap_dist_row(d3, input, params, cross, yi, 0, -1);
                }
                if let Some(d2) = dist.get_mut(2 * width..3 * width) {
                    compute_tap_dist_row(d2, input, params, cross, yi, 1, 0);
                }
                if width > 1 {
                    dist.copy_within(2 * width..2 * width + (width - 1), width + 1);
                }
                if let Some(slot) = dist.get_mut(width) {
                    *slot = compute_tap_dist_pixel(input, params, cross, yi, 0, -1, 0);
                }
                if let Some(d4) = dist.get_mut(4 * width..5 * width) {
                    compute_tap_dist_row(d4, input, params, cross, yi, 0, 1);
                }
            }
            EpfStep::Step0 => {
                // Taps: 0=(0,0), 1=(-1,0), 2=(1,0), 3=(0,-1), 4=(0,1),
                // 5=(1,-1), 6=(1,1), 7=(-1,1), 8=(-1,-1), 9=(-2,0),
                // 10=(2,0), 11=(0,2), 12=(0,-2). Slots 13, 14 cache
                // tap 11 from rows `y - 2` and `y - 1`.
                if row_index >= 1 {
                    // 3=(0,-1) <- prev 4=(0,1)
                    dist.copy_within(4 * width..5 * width, 3 * width);
                    // 5=(1,-1) <- prev 7=(-1,1) shifted left by 1
                    if width > 1 {
                        dist.copy_within(7 * width + 1..8 * width, 5 * width);
                    }
                    if let Some(last) = width.checked_sub(1)
                        && let Some(slot) = dist.get_mut(5 * width + last)
                    {
                        *slot = compute_tap_dist_pixel(input, params, cross, yi, last, 1, -1);
                    }
                    // 8=(-1,-1) <- prev 6=(1,1) shifted right by 1
                    if width > 1 {
                        dist.copy_within(6 * width..6 * width + (width - 1), 8 * width + 1);
                    }
                    if let Some(slot) = dist.get_mut(8 * width) {
                        *slot = compute_tap_dist_pixel(input, params, cross, yi, 0, -1, -1);
                    }
                } else {
                    for &(idx, kx, ky) in &[(3usize, 0i64, -1i64), (5, 1, -1), (8, -1, -1)] {
                        if let Some(d) = dist.get_mut(idx * width..(idx + 1) * width) {
                            compute_tap_dist_row(d, input, params, cross, yi, kx, ky);
                        }
                    }
                }
                let dy2_slot = 13 + (row_index & 1);
                if row_index >= 2 {
                    dist.copy_within(dy2_slot * width..(dy2_slot + 1) * width, 12 * width);
                } else if let Some(d12) = dist.get_mut(12 * width..13 * width) {
                    compute_tap_dist_row(d12, input, params, cross, yi, 0, -2);
                }
                // Fresh taps for row `y`: 2, 4, 6, 7, 10, 11.
                if let Some(d2) = dist.get_mut(2 * width..3 * width) {
                    compute_tap_dist_row(d2, input, params, cross, yi, 1, 0);
                }
                if width > 1 {
                    dist.copy_within(2 * width..2 * width + (width - 1), width + 1);
                }
                if let Some(slot) = dist.get_mut(width) {
                    *slot = compute_tap_dist_pixel(input, params, cross, yi, 0, -1, 0);
                }
                for &(idx, kx, ky) in &[(4usize, 0i64, 1i64), (6, 1, 1), (7, -1, 1)] {
                    if let Some(d) = dist.get_mut(idx * width..(idx + 1) * width) {
                        compute_tap_dist_row(d, input, params, cross, yi, kx, ky);
                    }
                }
                if let Some(d10) = dist.get_mut(10 * width..11 * width) {
                    compute_tap_dist_row(d10, input, params, cross, yi, 2, 0);
                }
                if width > 2 {
                    dist.copy_within(10 * width..10 * width + (width - 2), 9 * width + 2);
                }
                for x in 0..width.min(2) {
                    if let Some(slot) = dist.get_mut(9 * width + x) {
                        *slot = compute_tap_dist_pixel(input, params, cross, yi, x, -2, 0);
                    }
                }
                if let Some(d11) = dist.get_mut(11 * width..12 * width) {
                    compute_tap_dist_row(d11, input, params, cross, yi, 0, 2);
                }
                dist.copy_within(11 * width..12 * width, dy2_slot * width);
            }
        }

        // J.4.3/J.4.4: weights and the normalised average.
        let by = y / EPF_BLOCK_DIM;
        for (slot, &(kx, ky)) in tap_rows_buf.iter_mut().zip(taps) {
            *slot = [
                input[0].row_from(yi + ky, kx),
                input[1].row_from(yi + ky, kx),
                input[2].row_from(yi + ky, kx),
            ];
        }
        let tap_rows = tap_rows_buf.get(..num_taps).unwrap_or(&[]);
        let centre: [&[f32]; 3] = [
            input[0].row_from(yi, 0),
            input[1].row_from(yi, 0),
            input[2].row_from(yi, 0),
        ];
        let ry = yi.rem_euclid(BLOCK_DIM_I);
        let border_row = ry == 0 || ry == BLOCK_DIM_I - 1;
        let dist_slice = dist.as_slice();
        for x0 in (0..width).step_by(EPF_BLOCK_DIM) {
            let x_end = (x0 + EPF_BLOCK_DIM).min(width);
            let block_sigma = sigma.sigma_at(x0 / EPF_BLOCK_DIM, by);
            if block_sigma < EPF_SIGMA_SKIP_THRESHOLD {
                for x in x0..x_end {
                    let idx = row_index * width + x;
                    for (c, plane) in out.iter_mut().enumerate() {
                        if let (Some(v), Some(slot)) =
                            (centre.get(c).and_then(|r| r.get(x)), plane.get_mut(idx))
                        {
                            *slot = *v;
                        }
                    }
                }
                continue;
            }
            let inv_sigma = epf_inv_sigma(block_sigma, step, params);
            if LANES
                && x_end - x0 == EPF_BLOCK_DIM
                && weigh_block_lanes(
                    dist_slice,
                    width,
                    tap_rows,
                    x0,
                    row_index * width + x0,
                    inv_sigma,
                    border_row,
                    params,
                    out,
                )
            {
                continue;
            }
            for x in x0..x_end {
                let idx = row_index * width + x;
                let rx = as_i64(x).rem_euclid(BLOCK_DIM_I);
                let at_border = border_row || rx == 0 || rx == BLOCK_DIM_I - 1;
                let mut sum_weights = 0.0f32;
                let mut acc = [0.0f32; 3];
                for (t, rows3) in tap_rows.iter().enumerate() {
                    let distance = dist_slice.get(t * width + x).copied().unwrap_or(0.0);
                    let weight = epf_weight_with_inv_sigma(distance, inv_sigma, at_border, params);
                    sum_weights += weight;
                    for (c, slot) in acc.iter_mut().enumerate() {
                        let v = rows3.get(c).and_then(|r| r.get(x)).copied().unwrap_or(0.0);
                        *slot = v.mul_add(weight, *slot);
                    }
                }
                for (c, plane) in out.iter_mut().enumerate() {
                    if let (Some(v), Some(slot)) = (acc.get(c), plane.get_mut(idx)) {
                        *slot = v / sum_weights;
                    }
                }
            }
        }
    }
    Some(())
}

/// The J.4.3/J.4.4 weight-and-average loop of [`epf_step_rows_impl`] for one
/// full 8-wide block row, eight pixels at a time.
///
/// **Bit-identical to the per-pixel loop by construction.** Each lane is one
/// pixel and performs that loop's IEEE operations in its order: taps in
/// kernel order, the same [`epf_weight_with_inv_sigma`] call, the same
/// `sum_weights` addition, the same channel `mul_add`s and the same final
/// division. Only the interleaving across pixels changes, and no value flows
/// between pixels. The border flag is the per-pixel one with `x % 8 == lane`
/// (`x0` is a multiple of 8). The fixed-width loops vectorize in the
/// AVX2+FMA build.
///
/// Returns `false` without writing if a row slice is short, in which case
/// the caller runs the per-pixel loop instead.
#[allow(
    clippy::indexing_slicing,
    reason = "every index is a `0..EPF_BLOCK_DIM` loop counter into a \
              `[f32; EPF_BLOCK_DIM]` array, a compile-time bound; slices are \
              taken with checked `get`"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the per-row state of epf_step_rows_impl, passed through unchanged"
)]
#[inline(always)]
fn weigh_block_lanes(
    dist: &[f32],
    width: usize,
    tap_rows: &[[&[f32]; 3]],
    x0: usize,
    out_at: usize,
    inv_sigma: f32,
    border_row: bool,
    params: &EpfParams,
    out: &mut [&mut [f32]; 3],
) -> bool {
    const L: usize = EPF_BLOCK_DIM;
    let lanes = |row: &[f32]| -> Option<[f32; L]> { row.get(x0..x0 + L)?.try_into().ok() };
    let mut sum_weights = [0.0f32; L];
    let mut acc = [[0.0f32; L]; 3];
    for (t, rows3) in tap_rows.iter().enumerate() {
        let Some(d) = dist.get(t * width..(t + 1) * width) else {
            return false;
        };
        let Some(distance) = lanes(d) else {
            return false;
        };
        let mut weight = [0.0f32; L];
        for l in 0..L {
            let at_border = border_row || l == 0 || l == L - 1;
            weight[l] = epf_weight_with_inv_sigma(distance[l], inv_sigma, at_border, params);
            sum_weights[l] += weight[l];
        }
        for (c, slot) in acc.iter_mut().enumerate() {
            let Some(v) = rows3.get(c).and_then(|r| lanes(r)) else {
                return false;
            };
            for l in 0..L {
                slot[l] = v[l].mul_add(weight[l], slot[l]);
            }
        }
    }
    for (c, plane) in out.iter_mut().enumerate() {
        let Some(dst) = plane.get_mut(out_at..out_at + L) else {
            return false;
        };
        for (l, slot) in dst.iter_mut().enumerate() {
            *slot = acc[c][l] / sum_weights[l];
        }
    }
    true
}

/// Runs one J.4 step over the three colour planes, returning fresh planes.
///
/// `None` if a plane's length disagrees with `dims` or the sigma field's
/// grid is not [`block_grid`] of `dims`.
#[must_use]
pub fn epf_step(
    step: EpfStep,
    input: [&[f32]; 3],
    dims: PlaneDims,
    params: &EpfParams,
    sigma: &SigmaField<'_>,
) -> Option<[Vec<f32>; 3]> {
    let padded = [
        PaddedPlane::new(input[0], dims, EPF_PAD)?,
        PaddedPlane::new(input[1], dims, EPF_PAD)?,
        PaddedPlane::new(input[2], dims, EPF_PAD)?,
    ];
    let mut out = [
        vec![0.0f32; dims.len()],
        vec![0.0f32; dims.len()],
        vec![0.0f32; dims.len()],
    ];
    {
        let [o0, o1, o2] = &mut out;
        let mut slices = [o0.as_mut_slice(), o1.as_mut_slice(), o2.as_mut_slice()];
        epf_step_rows(step, &padded, params, sigma, 0..dims.height, &mut slices)?;
    }
    Some(out)
}

/// Applies the whole J.4 filter for `iters` iterations to `[X, Y, B]`,
/// returning fresh planes (copies of the input when `iters == 0`).
///
/// `None` as [`epf_step`].
#[must_use]
pub fn epf(
    input: [&[f32]; 3],
    dims: PlaneDims,
    iters: u8,
    params: &EpfParams,
    sigma: &SigmaField<'_>,
) -> Option<[Vec<f32>; 3]> {
    if input.iter().any(|plane| plane.len() != dims.len()) {
        return None;
    }
    let mut current: [Vec<f32>; 3] = input.map(<[f32]>::to_vec);
    for step in epf_steps(iters).iter().copied() {
        let refs: [&[f32]; 3] = current.each_ref().map(Vec::as_slice);
        current = epf_step(step, refs, dims, params, sigma)?;
    }
    Some(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirroring_folds_back_inside_even_narrow_planes() {
        assert_eq!(mirror1d(-1, 5), 0);
        assert_eq!(mirror1d(5, 5), 4);
        assert_eq!(mirror1d(-3, 2), 1);
        assert_eq!(mirror1d(7, 3), 1);
        assert_eq!(mirror1d(0, 0), 0);
    }

    #[test]
    fn the_default_gabor_kernel_sums_to_one() {
        let k = GaborKernel::defaults();
        let sum = 4.0f32.mul_add(k.corner, 4.0f32.mul_add(k.edge, k.centre));
        assert!((sum - 1.0).abs() < 1e-6, "{sum}");
        assert!(GaborKernel::new(-0.25, 0.0).is_none());
    }

    #[test]
    fn a_constant_plane_is_a_fixed_point_of_both_filters() {
        let dims = PlaneDims::new(24, 16);
        let plane = vec![0.25f32; dims.len()];
        let mut out = vec![0.0f32; dims.len()];
        gaborish_into(&plane, &mut out, dims, &GaborKernel::defaults());
        assert!(out.iter().all(|&v| (v - 0.25).abs() < 1e-6));

        let (bx, by) = block_grid(dims);
        let sigma = vec![1.0f32; bx * by];
        let field = SigmaField::new(&sigma, bx, by).expect("grid matches");
        let filtered = epf(
            [&plane, &plane, &plane],
            dims,
            3,
            &EpfParams::default(),
            &field,
        )
        .expect("shapes agree");
        assert!(filtered.iter().flatten().all(|&v| (v - 0.25).abs() < 1e-6));
    }

    #[test]
    fn a_low_sigma_block_is_passed_through_untouched() {
        let dims = PlaneDims::new(8, 8);
        let plane: Vec<f32> = (0..64).map(|i| (i % 7) as f32 / 7.0).collect();
        let sigma = [0.1f32];
        let field = SigmaField::new(&sigma, 1, 1).expect("grid matches");
        let filtered = epf(
            [&plane, &plane, &plane],
            dims,
            2,
            &EpfParams::default(),
            &field,
        )
        .expect("shapes agree");
        assert_eq!(filtered[1], plane);
    }

    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "the test indexes buffers it just sized; a panic is a failing test"
    )]
    fn lane_path_matches_the_per_pixel_reference_bitwise() {
        // Proves the 8-wide block path (baseline build and, on an AVX2+FMA
        // host, the dispatched build) writes the per-pixel reference's bits
        // on every step, over a ragged frame (partial last block), a sigma
        // field mixing skipped, clamping and wide blocks, full-range and
        // low-contrast planes, a non-default border multiplier, and a band
        // that starts mid-frame.
        let dims = PlaneDims::new(83, 45);
        let plane = |seed: u32, span: u32| -> Vec<f32> {
            (0..dims.len())
                .map(|i| {
                    let v = u32::try_from(i).unwrap_or(0).wrapping_mul(2_654_435_761) ^ seed;
                    f32::from(u16::try_from(v % span).unwrap_or(0)) / 1000.0
                })
                .collect()
        };
        let planes = [plane(5, 1000), plane(17, 8), plane(29, 1000)];
        let (bx, by) = block_grid(dims);
        let s: Vec<f32> = (0..bx * by)
            .map(|i| match i % 5 {
                0 => 0.1,
                1 => 0.35,
                2 => 0.02 * f32::from(u16::try_from(i % 97).unwrap_or(0)),
                3 => 4.0,
                _ => 40.0,
            })
            .collect();
        let field = SigmaField::new(&s, bx, by).expect("valid");
        let params = EpfParams {
            border_sad_mul: 2.0 / 3.0,
            ..EpfParams::default()
        };
        let padded = planes
            .each_ref()
            .map(|p| PaddedPlane::new(p, dims, EPF_PAD).expect("valid"));
        for step in [EpfStep::Step0, EpfStep::Step1, EpfStep::Step2] {
            for rows in [0..dims.height, 13..dims.height] {
                let len = dims.width * rows.len();
                let run = |f: &dyn Fn(&mut [&mut [f32]; 3]) -> Option<()>| {
                    let mut out = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
                    {
                        let [a, b, c] = &mut out;
                        f(&mut [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice()])
                            .expect("filtered");
                    }
                    out
                };
                let reference = run(&|o| {
                    let mut scratch = Vec::new();
                    epf_step_rows_impl::<false>(
                        step,
                        &padded,
                        &params,
                        &field,
                        rows.clone(),
                        o,
                        &mut scratch,
                    )
                });
                let lanes = run(&|o| {
                    let mut scratch = Vec::new();
                    epf_step_rows_impl::<true>(
                        step,
                        &padded,
                        &params,
                        &field,
                        rows.clone(),
                        o,
                        &mut scratch,
                    )
                });
                let dispatched =
                    run(&|o| epf_step_rows(step, &padded, &params, &field, rows.clone(), o));
                for c in 0..3 {
                    for (i, want) in reference[c].iter().enumerate() {
                        assert_eq!(lanes[c][i].to_bits(), want.to_bits(), "{step:?} c{c} i{i}");
                        assert_eq!(
                            dispatched[c][i].to_bits(),
                            want.to_bits(),
                            "dispatched {step:?} c{c} i{i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_padded_plane_mirrors_its_border() {
        let dims = PlaneDims::new(4, 3);
        let plane: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let padded = PaddedPlane::new(&plane, dims, 2).expect("pads");
        // Row -1 mirrors row 0; column -1 mirrors column 0.
        assert_eq!(padded.row_from(-1, 0).first().copied(), Some(0.0));
        assert_eq!(padded.row_from(1, -1).first().copied(), Some(4.0));
        assert_eq!(padded.row_from(1, 0).first().copied(), Some(4.0));
        assert_eq!(padded.row_from(3, 3).first().copied(), Some(11.0));
        assert!(padded.row_from(-3, 0).is_empty());
    }

    #[test]
    fn the_explicit_step_conditions_run_exactly_iters_steps() {
        assert_eq!(epf_steps(0).len(), 0);
        assert_eq!(epf_steps(1), &[EpfStep::Step1]);
        assert_eq!(epf_steps(2), &[EpfStep::Step1, EpfStep::Step2]);
        assert_eq!(
            epf_steps(3),
            &[EpfStep::Step0, EpfStep::Step1, EpfStep::Step2]
        );
    }

    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "test indexes buffers it just sized"
    )]
    fn gaborish_fast_and_padded_window_match_scalar_reference_bitwise() {
        let kernel = GaborKernel::defaults();
        for dims in [
            PlaneDims::new(1, 1),
            PlaneDims::new(2, 3),
            PlaneDims::new(3, 2),
            PlaneDims::new(83, 45),
        ] {
            let input: Vec<f32> = (0..dims.len())
                .map(|i| {
                    let v = u32::try_from(i).unwrap_or(0).wrapping_mul(2_654_435_761) ^ 0x51a7;
                    f32::from(u16::try_from(v % 4096).unwrap_or(0)) / 1000.0 - 2.0
                })
                .collect();
            let mut expected = vec![0.0f32; dims.len()];
            for y in 0..dims.height {
                let yi = as_i64(y);
                for x in 0..dims.width {
                    let xi = as_i64(x);
                    let mut acc = 0.0f32;
                    for dy in -1i64..=1 {
                        for dx in -1i64..=1 {
                            let w = kernel.weight_at(dx, dy);
                            acc = w.mul_add(sample_mirrored(&input, dims, xi + dx, yi + dy), acc);
                        }
                    }
                    expected[y * dims.width + x] = acc;
                }
            }
            let mut fast = vec![0.0f32; dims.len()];
            gaborish_into(&input, &mut fast, dims, &kernel);
            for (i, (&got, &want)) in fast.iter().zip(&expected).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "fast {dims:?} i={i}");
            }
            let mid = dims.height / 2;
            let row_count = dims.height - mid;
            let padded =
                PaddedPlane::from_row_window_in(dims, mid, row_count, 1, Vec::new(), |sy| {
                    input.get(sy * dims.width..(sy + 1) * dims.width)
                })
                .expect("window pads");
            let mut win_out = vec![0.0f32; row_count * dims.width];
            gaborish_padded_rows_into(&padded, &mut win_out, mid..dims.height, &kernel);
            for (i, (&got, &want)) in win_out
                .iter()
                .zip(&expected[mid * dims.width..])
                .enumerate()
            {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "padded window {dims:?} i={i}"
                );
            }
        }
    }

    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "test indexes buffers it just sized"
    )]
    fn windowed_padded_plane_matches_full_epf_bitwise() {
        let dims = PlaneDims::new(67, 51);
        let plane = |seed: u32| -> Vec<f32> {
            (0..dims.len())
                .map(|i| {
                    let v = u32::try_from(i).unwrap_or(0).wrapping_mul(1_597_334_677) ^ seed;
                    f32::from(u16::try_from(v % 2000).unwrap_or(0)) / 1000.0
                })
                .collect()
        };
        let planes = [plane(3), plane(11), plane(23)];
        let (bx, by) = block_grid(dims);
        let sigma: Vec<f32> = (0..bx * by).map(|i| 0.2 + 0.15 * (i % 13) as f32).collect();
        let field = SigmaField::new(&sigma, bx, by).expect("valid");
        let params = EpfParams::default();
        let full_padded = planes
            .each_ref()
            .map(|p| PaddedPlane::new(p, dims, EPF_PAD).expect("full pad"));
        for step in [EpfStep::Step0, EpfStep::Step1, EpfStep::Step2] {
            for rows in [0..17, 17..35, 35..51] {
                let win_padded = planes.each_ref().map(|p| {
                    PaddedPlane::from_row_window_in(
                        dims,
                        rows.start,
                        rows.len(),
                        EPF_PAD,
                        Vec::new(),
                        |sy| p.get(sy * dims.width..(sy + 1) * dims.width),
                    )
                    .expect("window pad")
                });
                let len = rows.len() * dims.width;
                let mut full_out = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
                let mut win_out = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
                {
                    let [a, b, c] = &mut full_out;
                    epf_step_rows(
                        step,
                        &full_padded,
                        &params,
                        &field,
                        rows.clone(),
                        &mut [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice()],
                    )
                    .expect("full epf");
                }
                {
                    let [a, b, c] = &mut win_out;
                    epf_step_rows(
                        step,
                        &win_padded,
                        &params,
                        &field,
                        rows.clone(),
                        &mut [a.as_mut_slice(), b.as_mut_slice(), c.as_mut_slice()],
                    )
                    .expect("win epf");
                }
                for c in 0..3 {
                    for (i, (&g, &w)) in win_out[c].iter().zip(&full_out[c]).enumerate() {
                        assert_eq!(g.to_bits(), w.to_bits(), "{step:?} {rows:?} c={c} i={i}");
                    }
                }
            }
        }
    }
}
