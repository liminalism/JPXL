//! Clean-room localized high-frequency edge-ringing and mosquito-noise
//! detector in positive XYB.
//!
//! Global mean-pooled structural similarity metrics dilute localized Gibbs
//! ringing and block-boundary seams on the flat side of sharp step edges,
//! especially when scale-0 luma artifact maps carry zero weight. This module
//! measures spurious scale-0 high-frequency energy normalized by a
//! $3\times 3$-eroded $4\times 4$ divisive contrast mask (Foley 1994) and
//! pools $8\times 8$ tile RMS values with a Minkowskian $L_8$ norm so a small
//! population of ringing edge tiles remains prominent without elevating
//! masked stochastic texture.

use crate::bands::Handoff;
use crate::blur::Blur;
use crate::executor::BandExecutor;
use crate::reference::{PrecomputedReference, ReferenceScale};

/// Sub-block side (in pixels) for the eroded local masking floor.
const MASK_CELL: usize = 4;

/// Tile side (in pixels) for spatial RMS aggregation prior to $L_8$ pooling.
const RING_TILE: usize = 8;

/// Near-threshold contrast floor in positive-XYB units (~1.5–2 sRGB code
/// levels around mid-grey).
const MASK_FLOOR: f64 = 0.006;

/// Divisive contrast-masking gain applied to eroded local texture activity.
const MASK_GAIN: f64 = 1.75;

/// Per-component weights in positive XYB `(X', Y', B')`, where `X'` is already
/// scaled by `14` and `B'` is already `B - Y + 0.55`.
const CHANNEL_WEIGHTS: [f64; 3] = [0.35, 1.0, 0.25];

/// Source-only eroded local contrast-masking map at full resolution.
#[derive(Debug, Clone)]
pub struct ReferenceMask {
    width: usize,
    height: usize,
    sub_w: usize,
    sub_h: usize,
    /// Minimum-eroded high-pass RMS on the `4x4` sub-block grid.
    eroded: Vec<f32>,
}

/// Summary of localized scale-0 ringing distortion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RingingResult {
    /// Minkowskian $L_8$ norm across `8x8` tiles of masked spurious HF RMS.
    pub l8_norm: f64,
    /// Worst `8x8` tile masked spurious HF RMS (`L_inf`).
    pub max_tile: f64,
    /// Mean `8x8` tile masked spurious HF RMS (`L_1`).
    pub mean_tile: f64,
}

impl ReferenceMask {
    /// Precomputes the eroded scale-0 masking floor from `reference`.
    #[must_use]
    pub fn new(reference: &PrecomputedReference, executor: &dyn BandExecutor) -> Self {
        let Some(scale0) = reference.scales().first() else {
            return Self {
                width: 0,
                height: 0,
                sub_w: 0,
                sub_h: 0,
                eroded: Vec::new(),
            };
        };
        let (width, height) = (scale0.width, scale0.height);
        let sub_w = width.div_ceil(MASK_CELL);
        let sub_h = height.div_ceil(MASK_CELL);
        if width == 0 || height == 0 {
            return Self {
                width,
                height,
                sub_w,
                sub_h,
                eroded: Vec::new(),
            };
        }

        let owned_mu = if scale0.mu.is_none() {
            Some(blur_three(&scale0.xyb, width, height, executor))
        } else {
            None
        };
        let ref_mu = scale0.mu.as_ref().or(owned_mu.as_ref());

        let mut raw_sub = vec![0.0f32; sub_w * sub_h];
        if let Some(mu_planes) = ref_mu {
            let jobs: Vec<(usize, &mut [f32])> =
                raw_sub.chunks_mut(sub_w.max(1)).enumerate().collect();
            let handoff = Handoff::new(jobs);
            executor.run(handoff.len(), &|idx| {
                let Some((sy, row_out)) = handoff.take(idx) else {
                    return;
                };
                compute_subblock_row(scale0, mu_planes, sy, row_out);
            });
        }

        let mut eroded = vec![0.0f32; sub_w * sub_h];
        for sy in 0..sub_h {
            for sx in 0..sub_w {
                let mut lo = f32::INFINITY;
                for ny in sy.saturating_sub(1)..(sy + 2).min(sub_h) {
                    for nx in sx.saturating_sub(1)..(sx + 2).min(sub_w) {
                        if let Some(&v) = raw_sub.get(ny * sub_w + nx) {
                            lo = lo.min(v);
                        }
                    }
                }
                if let Some(slot) = eroded.get_mut(sy * sub_w + sx) {
                    *slot = if lo.is_finite() { lo } else { 0.0 };
                }
            }
        }

        Self {
            width,
            height,
            sub_w,
            sub_h,
            eroded,
        }
    }

    /// Bytes retained by the mask buffer.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.eroded.len() * core::mem::size_of::<f32>()
    }

    #[inline]
    fn mask_at(&self, x: usize, y: usize) -> f64 {
        let sx = (x / MASK_CELL).min(self.sub_w.saturating_sub(1));
        let sy = (y / MASK_CELL).min(self.sub_h.saturating_sub(1));
        f64::from(
            self.eroded
                .get(sy * self.sub_w + sx)
                .copied()
                .unwrap_or(0.0),
        )
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "sub-block RMS is accumulated in f64 and stored once as compact f32 masking state"
)]
fn compute_subblock_row(
    scale0: &ReferenceScale,
    mu_planes: &[Vec<f32>; 3],
    sy: usize,
    row_out: &mut [f32],
) {
    let (width, height) = (scale0.width, scale0.height);
    let y0 = sy * MASK_CELL;
    let y1 = (y0 + MASK_CELL).min(height);
    for (sx, slot) in row_out.iter_mut().enumerate() {
        let x0 = sx * MASK_CELL;
        let x1 = (x0 + MASK_CELL).min(width);
        let count = (x1.saturating_sub(x0)) * (y1.saturating_sub(y0));
        if count == 0 {
            *slot = 0.0;
            continue;
        }
        let mut energy = 0.0f64;
        for (c, &w_c) in CHANNEL_WEIGHTS.iter().enumerate() {
            let Some(plane) = scale0.xyb.get(c) else {
                continue;
            };
            let Some(mu) = mu_planes.get(c) else {
                continue;
            };
            for y in y0..y1 {
                let row_off = y * width;
                for x in x0..x1 {
                    let i = row_off + x;
                    let hp = f64::from(plane.get(i).copied().unwrap_or(0.0))
                        - f64::from(mu.get(i).copied().unwrap_or(0.0));
                    energy += w_c * hp * hp;
                }
            }
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "sub-block sample count is at most 16"
        )]
        let rms = (energy / count as f64).sqrt();
        *slot = rms as f32;
    }
}

fn blur_three(
    planes: &[Vec<f32>; 3],
    width: usize,
    height: usize,
    executor: &dyn BandExecutor,
) -> [Vec<f32>; 3] {
    let len = width * height;
    let mut out = [vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]];
    let mut blur = Blur::new();
    for (src, dst) in planes.iter().zip(out.iter_mut()) {
        blur.blur_plane(src, dst, width, height, executor);
    }
    out
}

/// Evaluates localized contrast-masked high-frequency ringing on positive-XYB
/// scale-0 candidate planes.
#[must_use]
pub fn score_ringing_xyb(
    mask: &ReferenceMask,
    reference: &PrecomputedReference,
    cand_xyb: &[Vec<f32>; 3],
    cand_mu_scratch: &mut [Vec<f32>; 3],
    blur: &mut Blur,
    executor: &dyn BandExecutor,
) -> RingingResult {
    let Some(scale0) = reference.scales().first() else {
        return RingingResult {
            l8_norm: 0.0,
            max_tile: 0.0,
            mean_tile: 0.0,
        };
    };
    let (width, height) = (scale0.width, scale0.height);
    debug_assert_eq!((width, height), (mask.width, mask.height));
    let len = width * height;
    if len == 0 {
        return RingingResult {
            l8_norm: 0.0,
            max_tile: 0.0,
            mean_tile: 0.0,
        };
    }

    for (src, dst) in cand_xyb.iter().zip(cand_mu_scratch.iter_mut()) {
        crate::bands::zeroed_in_place(dst, len);
        blur.blur_plane(src, dst, width, height, executor);
    }

    let owned_ref_mu = if scale0.mu.is_none() {
        Some(blur_three(&scale0.xyb, width, height, executor))
    } else {
        None
    };
    let Some(ref_mu) = scale0.mu.as_ref().or(owned_ref_mu.as_ref()) else {
        return RingingResult {
            l8_norm: 0.0,
            max_tile: 0.0,
            mean_tile: 0.0,
        };
    };

    let tiles_x = width.div_ceil(RING_TILE);
    let tiles_y = height.div_ceil(RING_TILE);
    let total_tiles = tiles_x * tiles_y;
    let mut tile_rms = vec![0.0f64; total_tiles];
    {
        let jobs: Vec<(usize, &mut [f64])> =
            tile_rms.chunks_mut(tiles_x.max(1)).enumerate().collect();
        let handoff = Handoff::new(jobs);
        executor.run(handoff.len(), &|idx| {
            let Some((ty, row_out)) = handoff.take(idx) else {
                return;
            };
            let y0 = ty * RING_TILE;
            let y1 = (y0 + RING_TILE).min(height);
            for (tx, out_slot) in row_out.iter_mut().enumerate() {
                let x0 = tx * RING_TILE;
                let x1 = (x0 + RING_TILE).min(width);
                let count = (x1.saturating_sub(x0)) * (y1.saturating_sub(y0));
                if count == 0 {
                    *out_slot = 0.0;
                    continue;
                }
                let mut sum_sq = 0.0f64;
                for y in y0..y1 {
                    let row_off = y * width;
                    for x in x0..x1 {
                        let i = row_off + x;
                        let mut num = 0.0f64;
                        for (c, &w_c) in CHANNEL_WEIGHTS.iter().enumerate() {
                            let r_val = f64::from(
                                scale0
                                    .xyb
                                    .get(c)
                                    .and_then(|p| p.get(i))
                                    .copied()
                                    .unwrap_or(0.0),
                            );
                            let r_m = f64::from(
                                ref_mu.get(c).and_then(|p| p.get(i)).copied().unwrap_or(0.0),
                            );
                            let c_val = f64::from(
                                cand_xyb
                                    .get(c)
                                    .and_then(|p| p.get(i))
                                    .copied()
                                    .unwrap_or(0.0),
                            );
                            let c_m = f64::from(
                                cand_mu_scratch
                                    .get(c)
                                    .and_then(|p| p.get(i))
                                    .copied()
                                    .unwrap_or(0.0),
                            );
                            let hp_r = r_val - r_m;
                            let hp_c = c_val - c_m;
                            let amp_excess = (hp_c.abs() - hp_r.abs()).max(0.0);
                            let phase_excess = ((hp_c - hp_r).abs() - 0.5 * hp_r.abs()).max(0.0);
                            let dh = amp_excess.max(0.5 * phase_excess);
                            num += w_c * dh * dh;
                        }
                        let m_local = MASK_GAIN * mask.mask_at(x, y);
                        let denom_sq = m_local * m_local + MASK_FLOOR * MASK_FLOOR;
                        sum_sq += num / denom_sq;
                    }
                }
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "tile sample count is at most 64"
                )]
                {
                    *out_slot = (sum_sq / count as f64).sqrt();
                }
            }
        });
    }

    let mut sum_l1 = 0.0f64;
    let mut sum_l8 = 0.0f64;
    let mut max_tile = 0.0f64;
    for &r in &tile_rms {
        sum_l1 += r;
        max_tile = max_tile.max(r);
        let r2 = r * r;
        let r4 = r2 * r2;
        sum_l8 += r4 * r4;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "tile counts stay well inside f64's exact 53-bit integer range"
    )]
    let inv_t = 1.0 / (total_tiles.max(1) as f64);
    RingingResult {
        l8_norm: (sum_l8 * inv_t).powf(0.125),
        max_tile,
        mean_tile: sum_l1 * inv_t,
    }
}
