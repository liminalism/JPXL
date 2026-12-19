//! Normative adaptive LF smoothing pass (ISO/IEC 18181-1 §I.5.2).
//!
//! Shared, direction-neutral math for the 3×3 data-gated LF smoothing pass.
//! Both `jpxl-decode` and `jpxl-plan-render` execute this exact function over
//! the assembled frame-wide 1/8-resolution LF planes whenever
//! `kSkipAdaptiveLFSmoothing` is not set.

use crate::error::{JpxlError, Result};

/// I.5.2 centre weight in `f32`.
pub const SMOOTH_CENTRE: f32 = 0.052_262_735;
/// I.5.2 cardinal-neighbour weight in `f32`.
pub const SMOOTH_EDGE: f32 = 0.203_451_4;
/// I.5.2 diagonal-neighbour weight in `f32`.
pub const SMOOTH_DIAG: f32 = 0.033_482_92;

#[inline(always)]
#[allow(
    clippy::indexing_slicing,
    reason = "caller guarantees r0/r1/r2 all have length >= w and 1 <= px < w - 1"
)]
fn weighted_average_rows(r0: &[f32], r1: &[f32], r2: &[f32], px: usize) -> f32 {
    SMOOTH_CENTRE * r1[px]
        + SMOOTH_EDGE * (r1[px - 1] + r1[px + 1] + r0[px] + r2[px])
        + SMOOTH_DIAG * (r0[px - 1] + r0[px + 1] + r2[px - 1] + r2[px + 1])
}

#[allow(
    clippy::too_many_arguments,
    clippy::indexing_slicing,
    reason = "row slices are proven to cover [y0-1..y1+1] x [0..w] by caller"
)]
fn smooth_row_band(
    x: &[f32],
    y: &[f32],
    b: &[f32],
    w: usize,
    y_start: usize,
    ox_band: &mut [f32],
    oy_band: &mut [f32],
    ob_band: &mut [f32],
    multipliers: [f32; 3],
) {
    let [mx, my, mb] = multipliers;
    let rows = ox_band.len() / w;
    for rel_y in 0..rows {
        let py = y_start + rel_y;
        let up = (py - 1) * w;
        let cur = py * w;
        let dn = (py + 1) * w;
        let out_off = rel_y * w;

        let xr0 = &x[up..up + w];
        let xr1 = &x[cur..cur + w];
        let xr2 = &x[dn..dn + w];
        let yr0 = &y[up..up + w];
        let yr1 = &y[cur..cur + w];
        let yr2 = &y[dn..dn + w];
        let br0 = &b[up..up + w];
        let br1 = &b[cur..cur + w];
        let br2 = &b[dn..dn + w];

        let ox_row = &mut ox_band[out_off..out_off + w];
        let oy_row = &mut oy_band[out_off..out_off + w];
        let ob_row = &mut ob_band[out_off..out_off + w];

        for px in 1..w - 1 {
            let sx = xr1[px];
            let sy = yr1[px];
            let sb = br1[px];
            let wax = weighted_average_rows(xr0, xr1, xr2, px);
            let way = weighted_average_rows(yr0, yr1, yr2, px);
            let wab = weighted_average_rows(br0, br1, br2, px);
            let gap = 0.5f32
                .max((wax - sx).abs() / mx)
                .max((way - sy).abs() / my)
                .max((wab - sb).abs() / mb);
            let factor = (3.0 - 4.0 * gap).max(0.0);
            ox_row[px] = (wax - sx) * factor + sx;
            oy_row[px] = (way - sy) * factor + sy;
            ob_row[px] = (wab - sb) * factor + sb;
        }
    }
}

/// Runs 18181-1 §I.5.2 adaptive LF smoothing over interior rows
/// `y_start .. y_start + (ox_band.len() / width)` into caller-provided output
/// row bands, for callers combining smoothing with other work on a shared
/// thread pool.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit band slices avoid intermediate allocations on shared scopes"
)]
pub fn adaptive_smooth_lf_band(
    x: &[f32],
    y: &[f32],
    b: &[f32],
    width: usize,
    y_start: usize,
    ox_band: &mut [f32],
    oy_band: &mut [f32],
    ob_band: &mut [f32],
    multipliers: [f32; 3],
) {
    if width < 3 || ox_band.is_empty() {
        return;
    }
    let rows = ox_band.len() / width;
    let needed_end = y_start
        .saturating_add(rows)
        .saturating_add(1)
        .saturating_mul(width);
    if y_start < 1
        || x.len() < needed_end
        || y.len() < needed_end
        || b.len() < needed_end
        || oy_band.len() < rows * width
        || ob_band.len() < rows * width
    {
        return;
    }
    smooth_row_band(
        x,
        y,
        b,
        width,
        y_start,
        ox_band,
        oy_band,
        ob_band,
        multipliers,
    );
}

/// Applies 18181-1 §I.5.2's adaptive LF smoothing pass to three frame-wide
/// CfL-corrected LF planes `[X, Y, B]` of dimensions `width × height` using
/// the dequantization multipliers `[m_x_dc, m_y_dc, m_b_dc]`.
///
/// The first and last row and column of the frame-wide LF image are left
/// unchanged per §I.5.2.
///
/// # Errors
///
/// Returns [`JpxlError::InvalidHeader`] if any plane's length disagrees with
/// `width * height`.
pub fn adaptive_smooth_lf(
    x: &[f32],
    y: &[f32],
    b: &[f32],
    width: u32,
    height: u32,
    multipliers: [f32; 3],
) -> Result<[Vec<f32>; 3]> {
    let w = width as usize;
    let h = height as usize;
    let expected = w
        .checked_mul(h)
        .ok_or_else(|| JpxlError::InvalidHeader("LF plane dimensions overflow (I.5.2)".into()))?;
    if x.len() != expected || y.len() != expected || b.len() != expected {
        return Err(JpxlError::InvalidHeader(format!(
            "LF plane length mismatch for adaptive smoothing (I.5.2): expected {expected}"
        )));
    }

    let mut ox = x.to_vec();
    let mut oy = y.to_vec();
    let mut ob = b.to_vec();

    if w >= 3 && h >= 3 {
        let interior_rows = h - 2;
        let inner_start = w;
        let inner_end = (h - 1) * w;
        #[allow(
            clippy::indexing_slicing,
            reason = "w >= 3, h >= 3, and ox/oy/ob all have length w * h"
        )]
        let (ox_in, oy_in, ob_in) = (
            &mut ox[inner_start..inner_end],
            &mut oy[inner_start..inner_end],
            &mut ob[inner_start..inner_end],
        );

        let workers = if interior_rows >= 64 && w >= 64 {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .clamp(1, 4)
        } else {
            1
        };

        if workers <= 1 {
            smooth_row_band(x, y, b, w, 1, ox_in, oy_in, ob_in, multipliers);
        } else {
            let band_rows = interior_rows.div_ceil(workers);
            let chunk_elems = band_rows * w;
            std::thread::scope(|scope| {
                for (i, ((ox_c, oy_c), ob_c)) in ox_in
                    .chunks_mut(chunk_elems)
                    .zip(oy_in.chunks_mut(chunk_elems))
                    .zip(ob_in.chunks_mut(chunk_elems))
                    .enumerate()
                {
                    let y_start = 1 + i * band_rows;
                    scope.spawn(move || {
                        smooth_row_band(x, y, b, w, y_start, ox_c, oy_c, ob_c, multipliers);
                    });
                }
            });
        }
    }

    Ok([ox, oy, ob])
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "unit-test 3x3 fixture has statically known length 9"
)]
mod tests {
    use super::*;

    #[test]
    fn weights_sum_to_one_and_border_stays_unchanged() {
        let sum =
            f64::from(SMOOTH_CENTRE) + 4.0 * f64::from(SMOOTH_EDGE) + 4.0 * f64::from(SMOOTH_DIAG);
        assert!((sum - 1.0).abs() < 1e-6);

        let mut y = vec![0.0f32; 9];
        if let Some(centre) = y.get_mut(4) {
            *centre = 0.2;
        }
        let x = vec![0.0f32; 9];
        let b = vec![0.0f32; 9];
        let [_, oy, _] = adaptive_smooth_lf(&x, &y, &b, 3, 3, [1.0, 1.0, 1.0]).expect("smooths");
        assert!(oy[4] < 0.2 && oy[4] > 0.0);
        for idx in [0usize, 1, 2, 3, 5, 6, 7, 8] {
            assert_eq!(oy[idx], 0.0);
        }
    }
}
