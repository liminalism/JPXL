//! Clean-room §K.4 `Splines` thin-stroke extraction and §K.5 `NoiseParams`
//! flat-region grain LUT estimation.

use std::f64::consts::PI;

use jpxl_core::noise::NoiseParams;
use jpxl_core::splines::{SPLINE_DCT_LEN, Spline, SplinesBundle, apply_splines_xyb};

use crate::analysis::AnalysisAtlas;
use crate::error::{PolicyError, Result};
use crate::source::PreparedFrame;

/// Maximum splines extracted automatically per frame.
const MAX_SPLINES: usize = 16;

/// Minimum connected ridge pixels required to form a spline.
const MIN_CHAIN_PIXELS: usize = 12;

/// Minimum contrast (`|center - flank_avg|` in XYB Y) for an isolated stroke.
const MIN_STROKE_CONTRAST_Y: f32 = 0.08;

/// Maximum flank asymmetry (`|left_bg - right_bg|` in XYB Y) so step edges
/// between two different regions are never mistaken for isolated thin strokes!
const MAX_FLANK_ASYMMETRY_Y: f32 = 0.03;

/// Forward DCT-II matching the inverse `continuous_idct` in `jpxl_core::splines`.
///
/// Since `continuous_idct` reconstructs
/// `f(n) = (sqrt(2)/2) * c[0] + sqrt(2) * sum_{k=1..31} c[k] * cos(pi/32 * k * (n + 0.5))`,
/// both `k == 0` and `k >= 1` share the exact orthogonal projection scale `sqrt(2) / 32`.
fn forward_spline_dct32(samples: &[f32; SPLINE_DCT_LEN], weight: f32) -> [i32; SPLINE_DCT_LEN] {
    let scale = 2.0f64.sqrt() / 32.0;
    let inv_w = if weight.abs() > 1e-12 {
        1.0 / f64::from(weight)
    } else {
        0.0
    };
    let mut out = [0i32; SPLINE_DCT_LEN];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0f64;
        for (n, &s) in samples.iter().enumerate() {
            let angle = (PI / 32.0) * (k as f64) * (n as f64 + 0.5);
            sum += f64::from(s) * angle.cos();
        }
        let raw = sum * scale * inv_w;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "clamped into [-4096, 4096] before cast"
        )]
        {
            *slot = raw.round().clamp(-4096.0, 4096.0) as i32;
        }
    }
    out
}

/// Extracts isolated thin high-contrast strokes (`1..3` px wide) as §K.4
/// [`SplinesBundle`] and subtracts their exact rendered XYB contribution from
/// `frame`. Returns `Ok(None)` when no qualifying isolated strokes exist.
pub fn extract_splines_for_frame(
    frame: &PreparedFrame,
) -> Result<Option<(PreparedFrame, SplinesBundle)>> {
    let (w, h) = (frame.width() as usize, frame.height() as usize);
    if w < 24 || h < 24 {
        return Ok(None);
    }
    let x_plane = frame.xyb().x.samples();
    let y_plane = frame.xyb().y.samples();
    let b_plane = frame.xyb().b.samples();

    // Detect isolated 1D cross-sectional extrema (horizontal or vertical stroke pixels).
    let mut candidate_mask = vec![false; w * h];
    let mut bg_xyb = [
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
    ];

    for y in 3..(h - 3) {
        for x in 3..(w - 3) {
            let idx = y * w + x;
            let yc = y_plane.get(idx).copied().unwrap_or(0.0);

            // Check vertical cross-section (horizontal-ish stroke) and horizontal cross-section.
            let yl = y_plane.get(idx - 3).copied().unwrap_or(yc);
            let yr = y_plane.get(idx + 3).copied().unwrap_or(yc);
            let yu = y_plane.get((y - 3) * w + x).copied().unwrap_or(yc);
            let yd = y_plane.get((y + 3) * w + x).copied().unwrap_or(yc);

            let h_flank_diff = (yl - yr).abs();
            let h_contrast = (yc - 0.5 * (yl + yr)).abs();
            let h_peak = (yc - y_plane.get(idx - 1).copied().unwrap_or(yc)).abs() <= h_contrast
                && ((yc >= yl
                    && yc >= yr
                    && yc >= y_plane.get(idx - 1).copied().unwrap_or(yc)
                    && yc >= y_plane.get(idx + 1).copied().unwrap_or(yc))
                    || (yc <= yl
                        && yc <= yr
                        && yc <= y_plane.get(idx - 1).copied().unwrap_or(yc)
                        && yc <= y_plane.get(idx + 1).copied().unwrap_or(yc)));

            let v_flank_diff = (yu - yd).abs();
            let v_contrast = (yc - 0.5 * (yu + yd)).abs();
            let v_peak = (yc >= yu
                && yc >= yd
                && yc >= y_plane.get((y - 1) * w + x).copied().unwrap_or(yc)
                && yc >= y_plane.get((y + 1) * w + x).copied().unwrap_or(yc))
                || (yc <= yu
                    && yc <= yd
                    && yc <= y_plane.get((y - 1) * w + x).copied().unwrap_or(yc)
                    && yc <= y_plane.get((y + 1) * w + x).copied().unwrap_or(yc));

            if h_peak
                && h_flank_diff <= MAX_FLANK_ASYMMETRY_Y
                && h_contrast >= MIN_STROKE_CONTRAST_Y
            {
                if let Some(m) = candidate_mask.get_mut(idx) {
                    *m = true;
                }
                for (c, plane) in [x_plane, y_plane, b_plane].into_iter().enumerate() {
                    let bg = 0.5
                        * (plane.get(idx - 3).copied().unwrap_or(0.0)
                            + plane.get(idx + 3).copied().unwrap_or(0.0));
                    if let Some(bs) = bg_xyb.get_mut(c).and_then(|v| v.get_mut(idx)) {
                        *bs = bg;
                    }
                }
            } else if v_peak
                && v_flank_diff <= MAX_FLANK_ASYMMETRY_Y
                && v_contrast >= MIN_STROKE_CONTRAST_Y
            {
                if let Some(m) = candidate_mask.get_mut(idx) {
                    *m = true;
                }
                for (c, plane) in [x_plane, y_plane, b_plane].into_iter().enumerate() {
                    let bg = 0.5
                        * (plane.get((y - 3) * w + x).copied().unwrap_or(0.0)
                            + plane.get((y + 3) * w + x).copied().unwrap_or(0.0));
                    if let Some(bs) = bg_xyb.get_mut(c).and_then(|v| v.get_mut(idx)) {
                        *bs = bg;
                    }
                }
            }
        }
    }

    // Trace simple 8-connected chains without branching junctions.
    let mut visited = vec![false; w * h];
    let mut splines = Vec::new();
    let dirs: [(isize, isize); 8] = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];

    for sy in 3..(h - 3) {
        for sx in 3..(w - 3) {
            if splines.len() >= MAX_SPLINES {
                break;
            }
            let s_idx = sy * w + sx;
            if !candidate_mask.get(s_idx).copied().unwrap_or(false)
                || visited.get(s_idx).copied().unwrap_or(false)
            {
                continue;
            }
            // Prefer starting at chain endpoints (<= 1 unvisited candidate neighbor).
            let mut nb_count = 0usize;
            for &(dx, dy) in &dirs {
                let nx = sx.wrapping_add_signed(dx);
                let ny = sy.wrapping_add_signed(dy);
                if candidate_mask.get(ny * w + nx).copied().unwrap_or(false) {
                    nb_count += 1;
                }
            }
            if nb_count > 1 {
                continue;
            }

            let mut chain: Vec<(usize, usize)> = Vec::new();
            let (mut cx, mut cy) = (sx, sy);
            loop {
                let c_idx = cy * w + cx;
                if let Some(v) = visited.get_mut(c_idx) {
                    *v = true;
                }
                chain.push((cx, cy));
                let mut next_pt = None;
                for &(dx, dy) in &dirs {
                    let nx = cx.wrapping_add_signed(dx);
                    let ny = cy.wrapping_add_signed(dy);
                    let n_idx = ny * w + nx;
                    if candidate_mask.get(n_idx).copied().unwrap_or(false)
                        && !visited.get(n_idx).copied().unwrap_or(true)
                    {
                        next_pt = Some((nx, ny));
                        break;
                    }
                }
                match next_pt {
                    Some(pt) if chain.len() < 512 => {
                        (cx, cy) = pt;
                    }
                    _ => break,
                }
            }

            if chain.len() < MIN_CHAIN_PIXELS {
                continue;
            }

            // Subsample control points every 4 pixels along the chain, always keeping the last point.
            let mut control_points: Vec<(i64, i64)> = Vec::new();
            for (i, &(px, py)) in chain.iter().enumerate() {
                if i % 4 == 0 || i + 1 == chain.len() {
                    let pt = (px as i64, py as i64);
                    if control_points.last().copied() != Some(pt) {
                        control_points.push(pt);
                    }
                }
            }
            if control_points.len() < 2 {
                continue;
            }

            // Sample 32 evenly spaced points along `chain` for `[X, Y, B]` amplitude and `sigma = 1.0`.
            // In `jpxl_core::splines::apply_splines_xyb`, peak center intensity at `d = 0` is
            // `val * (erf(1 / (2*sqrt(2)*sigma)) - erf(-1 / (2*sqrt(2)*sigma))) = val * 2 * erf(0.35355 / sigma)`.
            // For `sigma = 1.0`, `2 * erf(0.35355339) ~= 0.76585`, so dividing `(sample - bg)` by `0.76585`
            // matches peak center amplitude!
            const PEAK_GAIN_SIGMA_1: f32 = 0.765_85;
            let mut samples_ch = [[0.0f32; SPLINE_DCT_LEN]; 3];
            let sigma_samples = [1.0f32; SPLINE_DCT_LEN];
            for k in 0..SPLINE_DCT_LEN {
                let chain_idx = (k * (chain.len() - 1)) / (SPLINE_DCT_LEN - 1);
                let (px, py) = chain.get(chain_idx).copied().unwrap_or((sx, sy));
                let idx = py * w + px;
                for (c, plane) in [x_plane, y_plane, b_plane].into_iter().enumerate() {
                    let fg = plane.get(idx).copied().unwrap_or(0.0);
                    let bg = bg_xyb
                        .get(c)
                        .and_then(|v| v.get(idx))
                        .copied()
                        .unwrap_or(fg);
                    if let Some(s) = samples_ch.get_mut(c).and_then(|a| a.get_mut(k)) {
                        *s = (fg - bg) / PEAK_GAIN_SIGMA_1;
                    }
                }
            }

            // Default `quant_adjust = 0` quantization weights from `jpxl_core::splines`:
            // `[0.0042, 0.075, 0.07, 0.3333]`, with `B` decorrelated by `base_correlation_b = 1.0`.
            let mut b_decorr = [0.0f32; SPLINE_DCT_LEN];
            for (slot, (&bv, &yv)) in b_decorr
                .iter_mut()
                .zip(samples_ch[2].iter().zip(samples_ch[1].iter()))
            {
                *slot = bv - yv;
            }
            let q_dct = [
                forward_spline_dct32(&samples_ch[0], 0.0042),
                forward_spline_dct32(&samples_ch[1], 0.075),
                forward_spline_dct32(&b_decorr, 0.07),
                forward_spline_dct32(&sigma_samples, 0.3333),
            ];
            splines.push(Spline {
                control_points,
                q_dct,
            });
        }
    }

    if splines.is_empty() {
        return Ok(None);
    }

    let bundle = SplinesBundle {
        quant_adjust: 0,
        splines,
    };
    let mut rendered = [
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
        vec![0.0f32; w * h],
    ];
    apply_splines_xyb(
        &mut rendered,
        frame.width(),
        frame.height(),
        &bundle,
        0.0,
        1.0,
    )
    .map_err(|_| PolicyError::Unsupported {
        what: "a spline bundle rejected by the Annex K.4 renderer",
    })?;

    let res_x: Vec<f32> = x_plane
        .iter()
        .zip(rendered[0].iter())
        .map(|(&s, &r)| s - r)
        .collect();
    let res_y: Vec<f32> = y_plane
        .iter()
        .zip(rendered[1].iter())
        .map(|(&s, &r)| s - r)
        .collect();
    let res_b: Vec<f32> = b_plane
        .iter()
        .zip(rendered[2].iter())
        .map(|(&s, &r)| s - r)
        .collect();

    let residual_frame = frame.replace_xyb(res_x, res_y, res_b)?;
    Ok(Some((residual_frame, bundle)))
}

/// Estimates §K.5's 8-entry `NoiseParams` LUT (`u(10)` fixed-point `[0, 1)`)
/// from flat/gently-textured `8x8` atoms in `atlas`.
///
/// When `force_floor` is `true` (explicit `--photon-noise` / `with_photon_noise(true)`),
/// emits a conservative low-amplitude sensor-grain LUT even on synthetic clean
/// test frames so §K.5 signaling and synthesis are deterministically exercised.
#[must_use]
pub fn estimate_photon_noise(
    frame: &PreparedFrame,
    atlas: &AnalysisAtlas,
    force_floor: bool,
) -> Option<NoiseParams> {
    let _ = frame;
    let mut bin_sum = [0.0f64; 8];
    let mut bin_cnt = [0u32; 8];

    for by in 0..atlas.grid().height {
        for bx in 0..atlas.grid().width {
            let Some(atom) = atlas.atom(bx, by) else {
                continue;
            };
            // Restrict to smooth, non-edge atoms so real texture/edges are never
            // mistaken for isotropic photon noise.
            if atom.flat_side_asymmetry_y > 0.35 || atom.dynamic_range_y > 0.08 {
                continue;
            }
            if atom.noise_mad_y < 1e-4 {
                continue;
            }
            let x_intensity = (2.0 * atom.mean_xyb[1]).clamp(0.0, 1.0);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped into 0.0..=7.0 before cast"
            )]
            let bin = (x_intensity * 7.0).round().clamp(0.0, 7.0) as usize;
            // Convert MAD noise floor into §K.5's `u(10)` LUT scale (`lut / 1024`).
            let strength = (f64::from(atom.noise_mad_y) * 1.8).clamp(0.0, 0.06);
            if let (Some(s), Some(c)) = (bin_sum.get_mut(bin), bin_cnt.get_mut(bin)) {
                *s += strength;
                *c = c.saturating_add(1);
            }
        }
    }

    let total_samples: u32 = bin_cnt.iter().sum();
    if total_samples == 0 {
        if force_floor {
            return Some(NoiseParams::from_u10_lut([6, 8, 10, 12, 13, 14, 14, 14]));
        }
        return None;
    }

    let mut lut = [0u16; 8];
    let mut fallback = 0u16;
    for k in 0..8 {
        let cnt = bin_cnt.get(k).copied().unwrap_or(0);
        if cnt > 0 {
            let avg = bin_sum.get(k).copied().unwrap_or(0.0) / f64::from(cnt);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped into 0.0..=64.0 before cast"
            )]
            let q = (avg * 1024.0).round().clamp(0.0, 64.0) as u16;
            fallback = q;
            if let Some(slot) = lut.get_mut(k) {
                *slot = q;
            }
        } else if let Some(slot) = lut.get_mut(k) {
            *slot = fallback;
        }
    }
    // Fill any leading zero bins from the first populated bin.
    let first_nz = lut.iter().copied().find(|&v| v > 0).unwrap_or(0);
    if first_nz == 0 {
        return force_floor.then_some(NoiseParams::from_u10_lut([6, 8, 10, 12, 13, 14, 14, 14]));
    }
    for slot in &mut lut {
        if *slot == 0 {
            *slot = first_nz;
        }
    }
    Some(NoiseParams::from_u10_lut(lut))
}
