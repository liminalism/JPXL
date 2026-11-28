//! §K.4.1 `Splines` codestream parser (ISO/IEC 18181-1 §K.4.1, Table M.1).

use jpxl_bitstream::BitReader;
use jpxl_core::limits::AllocGuard;
use jpxl_core::splines::{NUM_SPLINE_CONTEXTS, SPLINE_DCT_LEN, Spline, SplinesBundle};
use jpxl_entropy::SymbolDecoder;

use super::error::{FrameError, Result};

/// Table M.1 `num_splines` upper bound: `min(1 << 24, fwidth * fheight / 4)`.
#[must_use]
pub fn max_num_splines(width: u32, height: u32) -> u64 {
    (u64::from(width).saturating_mul(u64::from(height)) / 4).min(1 << 24)
}

/// Table M.1 `total_num_control_points` upper bound: `min(1 << 20, fwidth * fheight / 2)`.
#[must_use]
pub fn max_total_control_points(width: u32, height: u32) -> u64 {
    (u64::from(width).saturating_mul(u64::from(height)) / 2).min(1 << 20)
}

#[inline]
const fn unpack_signed(u: u32) -> i64 {
    if (u & 1) == 0 {
        (u >> 1) as i64
    } else {
        -((u >> 1) as i64) - 1
    }
}

/// Reads the §K.4.1 `Splines` bundle from `reader`.
///
/// # Errors
///
/// [`FrameError`] on malformed entropy coding, duplicate consecutive control
/// points, or Table M.1 resource-limit violations.
pub fn read_splines(
    reader: &mut BitReader<'_>,
    width: u32,
    height: u32,
    guard: &mut AllocGuard,
) -> Result<SplinesBundle> {
    let mut decoder = SymbolDecoder::open(reader, NUM_SPLINE_CONTEXTS, guard)?;

    let raw_count = decoder.read_uint(reader, 2)?;
    let num_splines_u64 = u64::from(raw_count).saturating_add(1);
    let max_splines = max_num_splines(width, height);
    if num_splines_u64 > max_splines {
        return Err(FrameError::LimitExceeded {
            what: "num_splines",
            clause: "K.4.1",
            value: num_splines_u64,
            limit: max_splines,
        });
    }
    let num_splines = usize::try_from(num_splines_u64)
        .map_err(|_| FrameError::out_of_range("num_splines", "K.4.1", num_splines_u64))?;

    guard.charge(
        num_splines_u64.saturating_mul((size_of::<(i64, i64)>() + size_of::<Spline>()) as u64),
    )?;
    let mut starts = Vec::with_capacity(num_splines);
    let mut last_x = 0i64;
    let mut last_y = 0i64;
    for i in 0..num_splines {
        let rx = decoder.read_uint(reader, 1)?;
        let ry = decoder.read_uint(reader, 1)?;
        let (sx, sy) = if i == 0 {
            (i64::from(rx), i64::from(ry))
        } else {
            (
                last_x
                    .checked_add(unpack_signed(rx))
                    .ok_or_else(|| FrameError::out_of_range("sp_x", "K.4.1", u64::from(rx)))?,
                last_y
                    .checked_add(unpack_signed(ry))
                    .ok_or_else(|| FrameError::out_of_range("sp_y", "K.4.1", u64::from(ry)))?,
            )
        };
        starts.push((sx, sy));
        last_x = sx;
        last_y = sy;
    }

    let raw_qa = decoder.read_uint(reader, 0)?;
    let quant_adjust_i64 = unpack_signed(raw_qa);
    let quant_adjust = i32::try_from(quant_adjust_i64)
        .map_err(|_| FrameError::out_of_range("quant_adjust", "K.4.1", u64::from(raw_qa)))?;

    let max_pts = max_total_control_points(width, height);
    let max_manhattan = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(1024)
        .saturating_add(1u64 << 32)
        .min(1u64 << 42);
    let mut total_pts = 0u64;
    let mut manhattan_distance = 0u64;
    let mut splines = Vec::with_capacity(num_splines);

    for &(sp_x, sp_y) in &starts {
        let extra_pts = u64::from(decoder.read_uint(reader, 3)?);
        let num_pts_u64 = extra_pts.saturating_add(1);
        total_pts = total_pts.saturating_add(num_pts_u64);
        if total_pts > max_pts {
            return Err(FrameError::LimitExceeded {
                what: "total_num_control_points",
                clause: "K.4.1",
                value: total_pts,
                limit: max_pts,
            });
        }
        let num_pts = usize::try_from(num_pts_u64)
            .map_err(|_| FrameError::out_of_range("num_control_points", "K.4.1", num_pts_u64))?;
        guard.charge(num_pts_u64.saturating_mul(size_of::<(i64, i64)>() as u64))?;

        let mut control_points = Vec::with_capacity(num_pts);
        control_points.push((sp_x, sp_y));
        let mut cur_x = sp_x;
        let mut cur_y = sp_y;
        let mut dx = 0i64;
        let mut dy = 0i64;
        for _ in 1..num_pts {
            let ddx = unpack_signed(decoder.read_uint(reader, 4)?);
            let ddy = unpack_signed(decoder.read_uint(reader, 4)?);
            dx = dx
                .checked_add(ddx)
                .ok_or_else(|| FrameError::out_of_range("spline delta_x", "K.4.1", 0))?;
            dy = dy
                .checked_add(ddy)
                .ok_or_else(|| FrameError::out_of_range("spline delta_y", "K.4.1", 0))?;
            if dx == 0 && dy == 0 {
                return Err(FrameError::out_of_range(
                    "identical consecutive control points",
                    "K.4.1",
                    0,
                ));
            }
            cur_x = cur_x
                .checked_add(dx)
                .ok_or_else(|| FrameError::out_of_range("spline x", "K.4.1", 0))?;
            cur_y = cur_y
                .checked_add(dy)
                .ok_or_else(|| FrameError::out_of_range("spline y", "K.4.1", 0))?;
            manhattan_distance = manhattan_distance
                .saturating_add(dx.unsigned_abs())
                .saturating_add(dy.unsigned_abs());
            if manhattan_distance > max_manhattan {
                return Err(FrameError::LimitExceeded {
                    what: "manhattan_distance",
                    clause: "K.4.1",
                    value: manhattan_distance,
                    limit: max_manhattan,
                });
            }
            control_points.push((cur_x, cur_y));
        }

        let mut q_dct = [[0i32; SPLINE_DCT_LEN]; 4];
        for chan in &mut q_dct {
            for coeff in chan.iter_mut() {
                let raw_c = decoder.read_uint(reader, 5)?;
                let val_i64 = unpack_signed(raw_c);
                *coeff = i32::try_from(val_i64)
                    .map_err(|_| FrameError::out_of_range("q_dct", "K.4.1", u64::from(raw_c)))?;
            }
        }

        splines.push(Spline {
            control_points,
            q_dct,
        });
    }

    decoder.finish()?;
    Ok(SplinesBundle {
        quant_adjust,
        splines,
    })
}
