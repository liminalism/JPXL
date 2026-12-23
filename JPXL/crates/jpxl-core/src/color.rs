//! The XYB color model.
//!
//! XYB is JPEG XL's internal color space for lossy coding. It is an absolute
//! space derived from a model of the long/medium/short-wavelength cone
//! responses of the human retina, and it is opponent in the same sense as
//! CIELAB: a luminance axis `Y`, a red-green axis `X`, and a blue-yellow axis
//! `B`.
//!
//! The forward transform, starting from linear sRGB with a nominal `[0, 1]`
//! range where `(1, 1, 1)` is white at `intensity_target` nits:
//!
//! 1. mix R, G, B into cone-like `(Lm, Mm, Sm)` with a 3x3 matrix, adding a
//!    small bias `b` that models spontaneous opsin activation;
//! 2. gamma-compress each channel with a cube root, subtracting `cbrt(b)` so
//!    that black maps to zero;
//! 3. rotate into opponent axes: `X = (Lg - Mg) / 2`, `Y = (Lg + Mg) / 2`,
//!    `B = Sg`.
//!
//! The inverse undoes each step; the cube root becomes a cube, which is why
//! the decoder side is the cheap one.
//!
//! # Constant provenance
//!
//! The bias and the forward mixing matrix are taken verbatim from the JPEG XL
//! paper (arXiv:2506.05987, "RGB to XYB conversion"). The inverse matrix was
//! computed here by exact rational inversion of the forward matrix, rounded
//! to `f32`, and subsequently **verified digit-for-digit against the
//! normative defaults in 18181-1 L.2.1 Table L.1** (`inv_mat00..inv_mat22`).
//!
//! Sign convention: 18181-1 signals the per-channel `opsin_bias0..2` defaults
//! as `-0.0037930732552754493` (applied on the decoder's inverse path); the
//! fixed-constant helpers in this module ([`linear_srgb_to_xyb`] and
//! [`xyb_to_linear_srgb`]) apply the same magnitude with a positive sign,
//! writing the arithmetic as `+ OPSIN_BIAS_CBRT` / `- OPSIN_BIAS`.
//!
//! [`OpsinInverse`] — the matrix-driven entry point the VarDCT decoder uses —
//! takes the bias **exactly as signalled**, i.e. negative, and evaluates
//! L.2.2's printed expression `pow(gamma - cbrt(bias), 3) + bias` verbatim.
//! The two forms agree identically: with `bias < 0`, `cbrt(bias)` is negative,
//! so `gamma - cbrt(bias)` is `gamma + 0.15595...` and `+ bias` is
//! `- 0.0037930...`. That equivalence is asserted in
//! [`tests::signalled_defaults_match_the_fixed_constant_path`]. Everything
//! that reads a bias off the wire uses the signalled sign; nothing converts
//! between the two conventions at run time.
//!
//! Everything here is software-defined `f32` arithmetic: no FMA contraction is
//! relied on, no platform intrinsics, no fast-math. Results are reproducible
//! across targets.

use std::sync::OnceLock;

/// `[provisional]` Opsin bias `b`, modelling spontaneous opsin activation.
///
/// The paper gives `0.00379307325527544933`; this is the nearest `f32`.
pub const OPSIN_BIAS: f32 = 0.003_793_073_4;

/// `[provisional]` Linear sRGB -> `(Lm, Mm, Sm)` mixing matrix, row-major.
///
/// Each row sums to 1, so the neutral axis maps to `Lm == Mm == Sm`.
pub const OPSIN_ABSORBANCE_MATRIX: [[f32; 3]; 3] = [
    [0.3, 0.622, 0.078],
    [0.23, 0.692, 0.078],
    [0.243_422_7, 0.204_767_4, 0.551_809_9],
];

/// Exact inverse of [`OPSIN_ABSORBANCE_MATRIX`], row-major.
///
/// Matches the normative defaults of 18181-1 L.2.1 Table L.1 at `f32`
/// precision (`inv_mat00 = 11.031566901960783`, ...).
pub const OPSIN_ABSORBANCE_INVERSE_MATRIX: [[f32; 3]; 3] = [
    [11.031_567, -9.866_944, -0.164_622_98],
    [-3.254_147_4, 4.418_770_3, -0.164_622_98],
    [-3.658_851_6, 2.712_923_5, 1.945_928_1],
];

/// Cube root of [`OPSIN_BIAS`], subtracted after gamma compression so that
/// linear black maps to the XYB origin.
const OPSIN_BIAS_CBRT: f32 = 0.155_954_2;

/// Converts one linear-sRGB triple to XYB.
///
/// Input is `[r, g, b]` in linear light relative to the sRGB primaries and the
/// D65 white point, nominally in `[0, 1]`. Out-of-range values are allowed
/// (wide gamut, HDR) and are transformed by the same formula.
#[must_use]
pub fn linear_srgb_to_xyb(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;

    let lm0 = ml[0] * r + ml[1] * g + ml[2] * b;
    let mm0 = mm[0] * r + mm[1] * g + mm[2] * b;
    let sm0 = ms[0] * r + ms[1] * g + ms[2] * b;

    let lm = (if lm0 < 0.0 { 0.0 } else { lm0 }) + OPSIN_BIAS;
    let mm_ = (if mm0 < 0.0 { 0.0 } else { mm0 }) + OPSIN_BIAS;
    let sm = (if sm0 < 0.0 { 0.0 } else { sm0 }) + OPSIN_BIAS;

    let lg = crate::simd::reproducible_cbrt(lm) - OPSIN_BIAS_CBRT;
    let mg = crate::simd::reproducible_cbrt(mm_) - OPSIN_BIAS_CBRT;
    let sg = crate::simd::reproducible_cbrt(sm) - OPSIN_BIAS_CBRT;

    [0.5 * (lg - mg), 0.5 * (lg + mg), sg]
}

/// Converts one XYB triple back to linear sRGB.
///
/// Exact inverse of [`linear_srgb_to_xyb`] up to `f32` rounding.
#[must_use]
pub fn xyb_to_linear_srgb(xyb: [f32; 3]) -> [f32; 3] {
    let [x, y, b] = xyb;

    let lg = y + x;
    let mg = y - x;
    let sg = b;

    let lm = cube(lg + OPSIN_BIAS_CBRT) - OPSIN_BIAS;
    let mm = cube(mg + OPSIN_BIAS_CBRT) - OPSIN_BIAS;
    let sm = cube(sg + OPSIN_BIAS_CBRT) - OPSIN_BIAS;

    let [ir, ig, ib] = OPSIN_ABSORBANCE_INVERSE_MATRIX;
    [
        ir[0] * lm + ir[1] * mm + ir[2] * sm,
        ig[0] * lm + ig[1] * mm + ig[2] * sm,
        ib[0] * lm + ib[1] * mm + ib[2] * sm,
    ]
}

/// Converts three planar linear-sRGB channels to XYB in place.
///
/// With `simd`, processes four pixels at a time: the opsin matrix is applied
/// with `wide::f32x4`, then per-lane scalar `cbrt` matches the single-pixel
/// path (Contract B vs a pure-`powf` SIMD cube root).
///
/// # Panics
///
/// Panics if the three planes do not have equal length.
pub fn linear_srgb_to_xyb_planes(r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    assert!(
        r.len() == g.len() && g.len() == b.len(),
        "planar XYB conversion needs three equally sized planes"
    );
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::cpu::has_avx2() {
        // SAFETY: `linear_srgb_to_xyb_planes_avx2` only requires that the
        // host support AVX2, which `has_avx2` has just confirmed.
        #[allow(unsafe_code)]
        unsafe {
            avx2::linear_srgb_to_xyb_planes_avx2(r, g, b);
        }
        return;
    }
    #[cfg(feature = "simd")]
    {
        linear_srgb_to_xyb_planes_simd(r, g, b);
    }
    #[cfg(not(feature = "simd"))]
    {
        for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
            let [x, y, bb] = linear_srgb_to_xyb([*rp, *gp, *bp]);
            *rp = x;
            *gp = y;
            *bp = bb;
        }
    }
}

/// The forward planar conversion on 256-bit AVX2 registers, eight pixels at a
/// time, selected at run time by [`linear_srgb_to_xyb_planes`].
///
/// The mixing arithmetic runs on [`crate::simd::avx2::F32x8`] in exactly
/// [`linear_srgb_to_xyb`]'s operation order, and the cube root is
/// `F32x8::cbrt`, which matches the software-defined scalar cube root for
/// normal inputs; a chunk containing a zero, subnormal, infinite or NaN cone
/// value goes through the scalar function instead. So the whole path is
/// bit-identical to the single-pixel one
/// (`tests::planes_match_single_pixel_bitwise` pins it).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2 {
    use super::{OPSIN_ABSORBANCE_MATRIX, OPSIN_BIAS, OPSIN_BIAS_CBRT, linear_srgb_to_xyb};
    use crate::simd::{F32Vec, avx2::F32x8};

    /// Safe to call only when the host supports AVX2 (see
    /// [`crate::cpu::has_avx2`]); that is the whole contract, and it is why a
    /// call site must be `unsafe`. The three planes must have equal length
    /// (the public entry point asserts it).
    #[target_feature(enable = "avx2")]
    pub(super) fn linear_srgb_to_xyb_planes_avx2(r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
        let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;
        let zero = F32x8::splat(0.0);
        let bias = F32x8::splat(OPSIN_BIAS);
        let bias_c = F32x8::splat(OPSIN_BIAS_CBRT);
        let half = F32x8::splat(0.5);
        let m = [
            [
                F32x8::splat(ml[0]),
                F32x8::splat(ml[1]),
                F32x8::splat(ml[2]),
            ],
            [
                F32x8::splat(mm[0]),
                F32x8::splat(mm[1]),
                F32x8::splat(mm[2]),
            ],
            [
                F32x8::splat(ms[0]),
                F32x8::splat(ms[1]),
                F32x8::splat(ms[2]),
            ],
        ];
        let n = r.len().min(g.len()).min(b.len());
        let mut i = 0usize;
        while i + 8 <= n {
            let (Some(rs), Some(gs), Some(bs)) = (
                r.get_mut(i..i + 8),
                g.get_mut(i..i + 8),
                b.get_mut(i..i + 8),
            ) else {
                break;
            };
            let rv = F32x8::load(rs);
            let gv = F32x8::load(gs);
            let bv = F32x8::load(bs);
            let mix = |row: &[F32x8; 3]| {
                let raw = row[0] * rv + row[1] * gv + row[2] * bv;
                raw.cmp_lt(zero).blend(zero, raw) + bias
            };
            let lm = mix(&m[0]);
            let mm_ = mix(&m[1]);
            let sm = mix(&m[2]);
            if let (Some(lc), Some(mc), Some(sc)) = (lm.cbrt(), mm_.cbrt(), sm.cbrt()) {
                let lg = lc - bias_c;
                let mg = mc - bias_c;
                let sg = sc - bias_c;
                (half * (lg - mg)).store(rs);
                (half * (lg + mg)).store(gs);
                sg.store(bs);
            } else {
                for ((rp, gp), bp) in rs.iter_mut().zip(gs.iter_mut()).zip(bs.iter_mut()) {
                    let [x, y, bb] = linear_srgb_to_xyb([*rp, *gp, *bp]);
                    *rp = x;
                    *gp = y;
                    *bp = bb;
                }
            }
            i += 8;
        }
        for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()).skip(i) {
            let [x, y, bb] = linear_srgb_to_xyb([*rp, *gp, *bp]);
            *rp = x;
            *gp = y;
            *bp = bb;
        }
    }

    /// AVX2 8-lane [`super::linear_to_srgb_slice`], bit-identical to
    /// [`super::linear_to_srgb_fast`].
    #[target_feature(enable = "avx2")]
    pub(super) fn linear_to_srgb_slice_avx2(values: &mut [f32]) {
        let zero = F32x8::splat(0.0);
        let one = F32x8::splat(1.0);
        let thresh = F32x8::splat(0.003_130_8);
        let slope = F32x8::splat(12.92);
        let scale = F32x8::splat(1.055);
        let offset = F32x8::splat(0.055);
        let exp = 1.0f32 / 2.4;
        let signed_linear = super::NEGATIVES_TAKE_THE_LINEAR_SEGMENT[0];

        let mut chunks = values.chunks_exact_mut(8);
        for chunk in &mut chunks {
            let v = F32x8::load(chunk);
            if signed_linear {
                let is_lin = v.cmp_le(thresh);
                let v_safe = is_lin.blend(one, v);
                if let Some(p) = v_safe.powf_pos(exp) {
                    let out = is_lin.blend(slope * v, scale * p - offset);
                    out.store(chunk);
                    continue;
                }
            } else {
                let a = v.abs();
                let is_lin = a.cmp_le(thresh);
                let a_safe = is_lin.blend(one, a);
                if let Some(p) = a_safe.powf_pos(exp) {
                    let encoded = is_lin.blend(slope * a, scale * p - offset);
                    let out = v.cmp_lt(zero).blend(zero - encoded, encoded);
                    out.store(chunk);
                    continue;
                }
            }
            for slot in chunk.iter_mut() {
                *slot = super::linear_to_srgb_fast(*slot);
            }
        }
        for slot in chunks.into_remainder() {
            *slot = super::linear_to_srgb_fast(*slot);
        }
    }

    /// AVX2 8-lane [`super::linear_to_rec709_slice`], bit-identical to
    /// [`super::linear_to_rec709_fast`].
    #[target_feature(enable = "avx2")]
    pub(super) fn linear_to_rec709_slice_avx2(values: &mut [f32]) {
        let zero = F32x8::splat(0.0);
        let one = F32x8::splat(1.0);
        let thresh = F32x8::splat(0.018);
        let slope = F32x8::splat(4.5);
        let scale = F32x8::splat(1.099);
        let offset = F32x8::splat(0.099);
        let exp = 0.45f32;
        let signed_linear = super::NEGATIVES_TAKE_THE_LINEAR_SEGMENT[1];

        let mut chunks = values.chunks_exact_mut(8);
        for chunk in &mut chunks {
            let v = F32x8::load(chunk);
            if signed_linear {
                let is_lin = v.cmp_lt(thresh);
                let v_safe = is_lin.blend(one, v);
                if let Some(p) = v_safe.powf_pos(exp) {
                    let out = is_lin.blend(slope * v, scale * p - offset);
                    out.store(chunk);
                    continue;
                }
            } else {
                let a = v.abs();
                let is_lin = a.cmp_lt(thresh);
                let a_safe = is_lin.blend(one, a);
                if let Some(p) = a_safe.powf_pos(exp) {
                    let encoded = is_lin.blend(slope * a, scale * p - offset);
                    let out = v.cmp_lt(zero).blend(zero - encoded, encoded);
                    out.store(chunk);
                    continue;
                }
            }
            for slot in chunk.iter_mut() {
                *slot = super::linear_to_rec709_fast(*slot);
            }
        }
        for slot in chunks.into_remainder() {
            *slot = super::linear_to_rec709_fast(*slot);
        }
    }
}

#[cfg(feature = "simd")]
fn linear_srgb_to_xyb_planes_simd(r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    use crate::simd::F32Vec;
    use wide::f32x4;
    let n = r.len();
    let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;
    let zero = f32x4::splat(0.0);
    let bias = f32x4::splat(OPSIN_BIAS);
    let bias_c = f32x4::splat(OPSIN_BIAS_CBRT);
    let half = f32x4::splat(0.5);
    let mut i = 0usize;
    while i + 4 <= n {
        let rv = f32x4::new([
            r.get(i).copied().unwrap_or(0.0),
            r.get(i + 1).copied().unwrap_or(0.0),
            r.get(i + 2).copied().unwrap_or(0.0),
            r.get(i + 3).copied().unwrap_or(0.0),
        ]);
        let gv = f32x4::new([
            g.get(i).copied().unwrap_or(0.0),
            g.get(i + 1).copied().unwrap_or(0.0),
            g.get(i + 2).copied().unwrap_or(0.0),
            g.get(i + 3).copied().unwrap_or(0.0),
        ]);
        let bv = f32x4::new([
            b.get(i).copied().unwrap_or(0.0),
            b.get(i + 1).copied().unwrap_or(0.0),
            b.get(i + 2).copied().unwrap_or(0.0),
            b.get(i + 3).copied().unwrap_or(0.0),
        ]);
        let clamp_bias = |raw: f32x4| F32Vec::cmp_lt(raw, zero).blend(zero, raw) + bias;
        let lm = clamp_bias(
            f32x4::splat(ml[0]) * rv + f32x4::splat(ml[1]) * gv + f32x4::splat(ml[2]) * bv,
        );
        let mm_ = clamp_bias(
            f32x4::splat(mm[0]) * rv + f32x4::splat(mm[1]) * gv + f32x4::splat(mm[2]) * bv,
        );
        let sm = clamp_bias(
            f32x4::splat(ms[0]) * rv + f32x4::splat(ms[1]) * gv + f32x4::splat(ms[2]) * bv,
        );
        // The software-defined scalar cbrt per lane keeps this fallback
        // identical to both linear_srgb_to_xyb and the AVX2 path.
        let lma = lm.to_array();
        let mma = mm_.to_array();
        let sma = sm.to_array();
        let lg = f32x4::new([
            crate::simd::reproducible_cbrt(lma[0]),
            crate::simd::reproducible_cbrt(lma[1]),
            crate::simd::reproducible_cbrt(lma[2]),
            crate::simd::reproducible_cbrt(lma[3]),
        ]) - bias_c;
        let mg = f32x4::new([
            crate::simd::reproducible_cbrt(mma[0]),
            crate::simd::reproducible_cbrt(mma[1]),
            crate::simd::reproducible_cbrt(mma[2]),
            crate::simd::reproducible_cbrt(mma[3]),
        ]) - bias_c;
        let sg = f32x4::new([
            crate::simd::reproducible_cbrt(sma[0]),
            crate::simd::reproducible_cbrt(sma[1]),
            crate::simd::reproducible_cbrt(sma[2]),
            crate::simd::reproducible_cbrt(sma[3]),
        ]) - bias_c;
        let x = half * (lg - mg);
        let y = half * (lg + mg);
        let xa = x.to_array();
        let ya = y.to_array();
        let sa = sg.to_array();
        for j in 0..4 {
            if let (Some(slot), Some(&v)) = (r.get_mut(i + j), xa.get(j)) {
                *slot = v;
            }
            if let (Some(slot), Some(&v)) = (g.get_mut(i + j), ya.get(j)) {
                *slot = v;
            }
            if let (Some(slot), Some(&v)) = (b.get_mut(i + j), sa.get(j)) {
                *slot = v;
            }
        }
        i += 4;
    }
    while i < n {
        let [x, y, bb] = linear_srgb_to_xyb([
            r.get(i).copied().unwrap_or(0.0),
            g.get(i).copied().unwrap_or(0.0),
            b.get(i).copied().unwrap_or(0.0),
        ]);
        if let Some(slot) = r.get_mut(i) {
            *slot = x;
        }
        if let Some(slot) = g.get_mut(i) {
            *slot = y;
        }
        if let Some(slot) = b.get_mut(i) {
            *slot = bb;
        }
        i += 1;
    }
}

/// Converts three planar XYB channels back to linear sRGB in place.
///
/// # Panics
///
/// Panics if the three planes do not have equal length.
pub fn xyb_to_linear_srgb_planes(x: &mut [f32], y: &mut [f32], b: &mut [f32]) {
    assert!(
        x.len() == y.len() && y.len() == b.len(),
        "planar XYB conversion needs three equally sized planes"
    );
    #[cfg(feature = "simd")]
    {
        xyb_to_linear_srgb_planes_simd(x, y, b);
    }
    #[cfg(not(feature = "simd"))]
    {
        for ((xp, yp), bp) in x.iter_mut().zip(y.iter_mut()).zip(b.iter_mut()) {
            let [r, g, bb] = xyb_to_linear_srgb([*xp, *yp, *bp]);
            *xp = r;
            *yp = g;
            *bp = bb;
        }
    }
}

#[cfg(feature = "simd")]
fn xyb_to_linear_srgb_planes_simd(x: &mut [f32], y: &mut [f32], b: &mut [f32]) {
    use wide::f32x4;
    let n = x.len();
    let [ir, ig, ib] = OPSIN_ABSORBANCE_INVERSE_MATRIX;
    let bias = f32x4::splat(OPSIN_BIAS);
    let bias_c = f32x4::splat(OPSIN_BIAS_CBRT);
    let mut i = 0usize;
    while i + 4 <= n {
        let xv = f32x4::new([
            x.get(i).copied().unwrap_or(0.0),
            x.get(i + 1).copied().unwrap_or(0.0),
            x.get(i + 2).copied().unwrap_or(0.0),
            x.get(i + 3).copied().unwrap_or(0.0),
        ]);
        let yv = f32x4::new([
            y.get(i).copied().unwrap_or(0.0),
            y.get(i + 1).copied().unwrap_or(0.0),
            y.get(i + 2).copied().unwrap_or(0.0),
            y.get(i + 3).copied().unwrap_or(0.0),
        ]);
        let bv = f32x4::new([
            b.get(i).copied().unwrap_or(0.0),
            b.get(i + 1).copied().unwrap_or(0.0),
            b.get(i + 2).copied().unwrap_or(0.0),
            b.get(i + 3).copied().unwrap_or(0.0),
        ]);
        let lg = yv + xv;
        let mg = yv - xv;
        let sg = bv;
        // cube(v + bias_cbrt) - bias  (scalar cube per lane for exactness)
        let cube_lane = |t: f32x4| -> f32x4 {
            let a = (t + bias_c).to_array();
            f32x4::new([cube(a[0]), cube(a[1]), cube(a[2]), cube(a[3])]) - bias
        };
        let lm = cube_lane(lg);
        let mm = cube_lane(mg);
        let sm = cube_lane(sg);
        let r = f32x4::splat(ir[0]) * lm + f32x4::splat(ir[1]) * mm + f32x4::splat(ir[2]) * sm;
        let g = f32x4::splat(ig[0]) * lm + f32x4::splat(ig[1]) * mm + f32x4::splat(ig[2]) * sm;
        let bb = f32x4::splat(ib[0]) * lm + f32x4::splat(ib[1]) * mm + f32x4::splat(ib[2]) * sm;
        let ra = r.to_array();
        let ga = g.to_array();
        let ba = bb.to_array();
        for j in 0..4 {
            if let (Some(slot), Some(&v)) = (x.get_mut(i + j), ra.get(j)) {
                *slot = v;
            }
            if let (Some(slot), Some(&v)) = (y.get_mut(i + j), ga.get(j)) {
                *slot = v;
            }
            if let (Some(slot), Some(&v)) = (b.get_mut(i + j), ba.get(j)) {
                *slot = v;
            }
        }
        i += 4;
    }
    while i < n {
        let [r, g, bb] = xyb_to_linear_srgb([
            x.get(i).copied().unwrap_or(0.0),
            y.get(i).copied().unwrap_or(0.0),
            b.get(i).copied().unwrap_or(0.0),
        ]);
        if let Some(slot) = x.get_mut(i) {
            *slot = r;
        }
        if let Some(slot) = y.get_mut(i) {
            *slot = g;
        }
        if let Some(slot) = b.get_mut(i) {
            *slot = bb;
        }
        i += 1;
    }
}

/// `v^3`, written out so the cube is three multiplies rather than a `powf`.
#[inline]
fn cube(v: f32) -> f32 {
    v * v * v
}

// ---------------------------------------------------------------------------
// Transfer functions (18181-1 Table E.6)
// ---------------------------------------------------------------------------

/// Flip point: how a piecewise OETF with a linear toe is extended below zero.
///
/// L.2.2's output is explicitly allowed outside the coded gamut and 18181-3
/// §4.2 forbids clipping before the conformance comparison, so a decoder that
/// signals `TransferFunction::kSRGB` or `k709` has to evaluate its OETF at
/// negative arguments. Neither 18181-1 Table E.6 nor the referenced transfer
/// standards (IEC 61966-2-1, ITU-R BT.709-6) says what happens there: both
/// print a two-branch curve whose stated domain starts at zero.
///
/// Two readings are defensible:
///
/// * *literal* — evaluate the printed condition on the **signed** value.
///   Every negative argument is below the toe threshold, so it takes the
///   linear branch: `12.92 * v` (sRGB), `4.5 * v` (BT.709).
/// * *odd* — extend the whole curve with odd symmetry, `f(-v) == -f(v)`, so a
///   negative argument takes the *power* branch on its magnitude.
///
/// The two disagree by a lot — at `v == -0.13` BT.709 gives `-0.587` literally
/// and `-0.341` under odd symmetry — and, measured against published
/// references, **the two curves do not answer the same way**: this array is
/// `[sRGB, BT.709] = [odd, literal]`. Both entries are measurements, not
/// deductions; see
/// `docs/experiments/2026-08-04-negative-transfer-function-branch.md` for the
/// evidence and the residuals.
///
/// [`linear_to_gamma`] is not covered: a pure power law has no linear branch,
/// so odd symmetry is the only continuous extension available there.
pub const NEGATIVES_TAKE_THE_LINEAR_SEGMENT: [bool; 2] = [false, true];

/// The IEC 61966-2-1 (sRGB) opto-electronic transfer function.
///
/// L.2.2 hands back **linear** light; the samples a conformance reference or a
/// PNG holds are in the signalled colour encoding, whose transfer function for
/// `TransferFunction::kSRGB` is this curve.
///
/// Negative (out-of-gamut) samples are extended with odd symmetry,
/// `f(-v) == -f(v)` — see [`NEGATIVES_TAKE_THE_LINEAR_SEGMENT`], entry 0.
/// Nothing is clipped.
#[must_use]
pub fn linear_to_srgb(v: f32) -> f32 {
    if NEGATIVES_TAKE_THE_LINEAR_SEGMENT[0] && v <= 0.003_130_8 {
        return 12.92 * v;
    }
    let a = v.abs();
    let encoded = if a <= 0.003_130_8 {
        12.92 * a
    } else {
        1.055 * a.powf(1.0 / 2.4) - 0.055
    };
    if v < 0.0 { -encoded } else { encoded }
}

/// The inverse of [`linear_to_srgb`]: the IEC 61966-2-1 electro-optical
/// transfer function.
///
/// An encoder starts where a decoder stops. A PNG or Netpbm sample is in the
/// signalled colour encoding, and L.2's forward direction wants linear light,
/// so this is the first stage of any encode from 8-bit sRGB.
///
/// It is written as the algebraic inverse of [`linear_to_srgb`], branch for
/// branch and constant for constant, including the negative extension: with
/// [`NEGATIVES_TAKE_THE_LINEAR_SEGMENT`] entry 0 false the sRGB curve is odd,
/// so this one is too. `srgb_to_linear(linear_to_srgb(v)) == v` to `f32`
/// rounding for every finite `v`, which is what
/// [`tests::the_srgb_transfer_pair_round_trips`] asserts.
#[must_use]
pub fn srgb_to_linear(v: f32) -> f32 {
    if NEGATIVES_TAKE_THE_LINEAR_SEGMENT[0] && v <= 12.92 * 0.003_130_8 {
        return v / 12.92;
    }
    let a = v.abs();
    let decoded = if a <= 12.92 * 0.003_130_8 {
        a / 12.92
    } else {
        ((a + 0.055) / 1.055).powf(2.4)
    };
    if v < 0.0 { -decoded } else { decoded }
}

/// Process-wide cached exact 16-bit sRGB-to-linear LUT (`65,536` entries,
/// `v as f32 / 65535.0`), avoiding repeated `powf` sweeps on 16-bit encodes.
#[must_use]
pub fn srgb16_to_linear_lut() -> &'static [f32; 65_536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65_536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = Vec::with_capacity(65_536);
        for i in 0..65_536u32 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "0..65536 is exact in IEEE-754 binary32"
            )]
            v.push(srgb_to_linear(i as f32 / 65_535.0));
        }
        v.into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| Box::new([0.0; 65_536]))
    })
}

/// Process-wide cached exact 8-bit sRGB-to-linear LUT (`256` entries).
#[must_use]
pub fn srgb8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        core::array::from_fn(|i| {
            #[allow(clippy::cast_precision_loss, reason = "0..256 is exact in f32")]
            srgb_to_linear(i as f32 / 255.0)
        })
    })
}

/// The ITU-R BT.709-6 opto-electronic transfer function.
///
/// `E' = 4.5 E` below `0.018` and `1.099 E^0.45 - 0.099` above. This is the
/// curve `TransferFunction::k709` names, and it is *not* the sRGB curve — the
/// two differ by up to about 0.02 in the shadows, which is five times the
/// no-filters conformance budget, so the distinction is load-bearing.
///
/// The difference extends below zero, where the two curves are extended
/// *differently*: this one takes its printed condition on the signed value, so
/// a negative sample lands on the linear branch and encodes as `4.5 * v` —
/// see [`NEGATIVES_TAKE_THE_LINEAR_SEGMENT`], entry 1.
#[must_use]
pub fn linear_to_rec709(v: f32) -> f32 {
    if NEGATIVES_TAKE_THE_LINEAR_SEGMENT[1] && v < 0.018 {
        return 4.5 * v;
    }
    let a = v.abs();
    let encoded = if a < 0.018 {
        4.5 * a
    } else {
        1.099 * a.powf(0.45) - 0.099
    };
    if v < 0.0 { -encoded } else { encoded }
}

/// A pure power-law OETF, `v^exponent`, extended below zero with odd
/// symmetry.
///
/// Unlike [`linear_to_rec709`] this curve has no linear toe to fall back on,
/// so odd symmetry is the only continuous, monotonic, sign-preserving
/// extension available. See [`NEGATIVES_TAKE_THE_LINEAR_SEGMENT`].
///
/// 18181-1 E.7 signals `gamma` as an integer scaled by `10^7`, and the value
/// it names is the OETF exponent itself, so the caller passes `gamma / 1e7`
/// directly.
#[must_use]
pub fn linear_to_gamma(v: f32, exponent: f32) -> f32 {
    let encoded = v.abs().powf(exponent);
    if v < 0.0 { -encoded } else { encoded }
}

/// Fast, host-independent reproducible IEC 61966-2-1 (sRGB) OETF.
///
/// Uses [`crate::simd::reproducible_powf_pos`] instead of host `libm::powf`,
/// achieving `< 1e-6` max error relative to [`linear_to_srgb`] across `[0, 1]`
/// (and out-of-gamut / HDR values) while staying bit-identical across scalar
/// and AVX2 builds ([`linear_to_srgb_slice`]). Honors
/// [`NEGATIVES_TAKE_THE_LINEAR_SEGMENT`] entry 0.
#[must_use]
pub fn linear_to_srgb_fast(v: f32) -> f32 {
    if NEGATIVES_TAKE_THE_LINEAR_SEGMENT[0] && v <= 0.003_130_8 {
        return 12.92 * v;
    }
    let a = v.abs();
    let encoded = if a <= 0.003_130_8 {
        12.92 * a
    } else {
        1.055 * crate::simd::reproducible_powf_pos(a, 1.0 / 2.4) - 0.055
    };
    if v < 0.0 { -encoded } else { encoded }
}

/// Applies [`linear_to_srgb_fast`] to every element of `values` in place.
///
/// Uses 8-lane AVX2 on hosts that support it; the output is bit-identical to
/// mapping [`linear_to_srgb_fast`] element by element.
pub fn linear_to_srgb_slice(values: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::cpu::has_avx2() {
        // SAFETY: `linear_to_srgb_slice_avx2` only requires AVX2, confirmed above.
        #[allow(unsafe_code)]
        unsafe {
            avx2::linear_to_srgb_slice_avx2(values);
        }
        return;
    }
    for slot in values.iter_mut() {
        *slot = linear_to_srgb_fast(*slot);
    }
}

/// Fast, host-independent reproducible ITU-R BT.709-6 OETF.
///
/// Matches [`linear_to_rec709`] to `< 1e-6` while remaining bit-identical
/// between scalar and AVX2 ([`linear_to_rec709_slice`]). Honors
/// [`NEGATIVES_TAKE_THE_LINEAR_SEGMENT`] entry 1.
#[must_use]
pub fn linear_to_rec709_fast(v: f32) -> f32 {
    if NEGATIVES_TAKE_THE_LINEAR_SEGMENT[1] && v < 0.018 {
        return 4.5 * v;
    }
    let a = v.abs();
    let encoded = if a < 0.018 {
        4.5 * a
    } else {
        1.099 * crate::simd::reproducible_powf_pos(a, 0.45) - 0.099
    };
    if v < 0.0 { -encoded } else { encoded }
}

/// Applies [`linear_to_rec709_fast`] to every element of `values` in place.
///
/// Uses 8-lane AVX2 on hosts that support it; bit-identical to mapping
/// [`linear_to_rec709_fast`] element by element.
pub fn linear_to_rec709_slice(values: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::cpu::has_avx2() {
        // SAFETY: `linear_to_rec709_slice_avx2` only requires AVX2, confirmed above.
        #[allow(unsafe_code)]
        unsafe {
            avx2::linear_to_rec709_slice_avx2(values);
        }
        return;
    }
    for slot in values.iter_mut() {
        *slot = linear_to_rec709_fast(*slot);
    }
}

// ---------------------------------------------------------------------------
// Exact zero-powf 8-bit sRGB quantization
// ---------------------------------------------------------------------------

/// IEEE-754 bit pattern of `2^-9` (`exponent = 118`), the base of the 8-bit
/// sRGB power-branch lookup table (covers `[2^-9, 1.0)` which includes all of
/// `[0.0031308, 1.0)`).
const SRGB_U8_BASE_BITS: u32 = 118 << 23;
/// Number of 7-bit mantissa bins across exponents `118..=126` (`9 * 128`).
const SRGB_U8_BINS: usize = 9 * 128;

struct SrgbU8Table {
    /// Exact linear threshold `srgb_to_linear((q + 0.5) / 255.0)` for
    /// `q in 0..255`, plus `f32::INFINITY` at index 255.
    thresholds: [f32; 256],
    /// Lower-bound `u8` code point at the start of each mantissa bin. Because
    /// the sRGB derivative is bounded by `0.66` code points per bin, every
    /// input in bin `idx` quantizes to either `bin_low[idx]` or
    /// `bin_low[idx] + 1`, settled by one comparison against `thresholds`.
    bin_low: [u8; SRGB_U8_BINS],
}

static SRGB_U8_TABLE: OnceLock<SrgbU8Table> = OnceLock::new();

fn srgb_u8_table() -> &'static SrgbU8Table {
    SRGB_U8_TABLE.get_or_init(|| {
        let mut thresholds = [f32::INFINITY; 256];
        for (q, slot) in thresholds.iter_mut().take(255).enumerate() {
            #[allow(clippy::cast_precision_loss, reason = "q is in 0..255, exact in f64")]
            let mid = (q as f64 + 0.5) / 255.0;
            let lin = if mid <= 12.92 * 0.003_130_8 {
                mid / 12.92
            } else {
                ((mid + 0.055) / 1.055).powf(2.4)
            };
            #[allow(
                clippy::cast_possible_truncation,
                reason = "intentional rounding of exact f64 threshold to f32"
            )]
            {
                *slot = lin as f32;
            }
        }

        let mut bin_low = [0u8; SRGB_U8_BINS];
        for (idx, slot) in bin_low.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation, reason = "idx < 1152, fits in u32")]
            let base = SRGB_U8_BASE_BITS + ((idx as u32) << 16);
            let v_min = f32::from_bits(base);
            let v_max = f32::from_bits(base + 0xffff);
            let q_min = thresholds.partition_point(|&t| v_min >= t);
            let q_max = thresholds.partition_point(|&t| v_max >= t);
            debug_assert!(
                q_max <= q_min + 1,
                "sRGB u8 bin {idx} spans more than one step: {q_min}..={q_max}"
            );
            #[allow(clippy::cast_possible_truncation, reason = "q_min is in 0..=255")]
            {
                *slot = q_min as u8;
            }
        }

        SrgbU8Table {
            thresholds,
            bin_low,
        }
    })
}

/// Converts one linear-sRGB `f32` value to an 8-bit sRGB `u8` sample using
/// exact monotonic `srgb_to_linear` midpoint thresholds, with zero `powf`
/// calls.
///
/// Values `<= 0.0` (and `NaN`) map to `0`; values `>= 1.0` map to `255`.
#[must_use]
#[inline]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    linear_to_srgb_u8_with_table(v, srgb_u8_table())
}

#[inline(always)]
fn linear_to_srgb_u8_with_table(v: f32, table: &SrgbU8Table) -> u8 {
    if v <= 0.0 || v.is_nan() {
        return 0;
    }
    if v >= 1.0 {
        return 255;
    }
    if v <= 0.003_130_8 {
        // `3294.0 * v` stays strictly below `12.92 * 255.0 * v = 3294.6 * v`
        // across `(0, 0.0031308]`, so `q` is guaranteed to be either the exact
        // code point or one below it, settled by the exact threshold table.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "0 < v <= 0.0031308 so 3294.0 * v is in (0, 10.32)"
        )]
        let q = (3294.0 * v) as u8;
        let thresh = table
            .thresholds
            .get(usize::from(q))
            .copied()
            .unwrap_or(f32::INFINITY);
        return q + u8::from(v >= thresh);
    }
    let idx = ((v.to_bits().saturating_sub(SRGB_U8_BASE_BITS)) >> 16) as usize;
    let q = table.bin_low.get(idx).copied().unwrap_or(255);
    let thresh = table
        .thresholds
        .get(usize::from(q))
        .copied()
        .unwrap_or(f32::INFINITY);
    q + u8::from(v >= thresh)
}

/// Converts a slice of linear-sRGB `f32` samples to 8-bit sRGB `u8` samples
/// using [`linear_to_srgb_u8`] (zero `powf` calls, monotonic, exact midpoint
/// thresholds).
///
/// Writes `linear.len().min(out.len())` samples.
pub fn linear_to_srgb_u8_slice(linear: &[f32], out: &mut [u8]) {
    let table = srgb_u8_table();
    for (&v, dst) in linear.iter().zip(out.iter_mut()) {
        *dst = linear_to_srgb_u8_with_table(v, table);
    }
}

/// Scalar 8-bit quantization matching `jpxl-decode`'s `quantize_sample(v, 255.0)`.
#[inline(always)]
fn quantize_srgb_255(v: f32) -> u8 {
    let scaled = (v * 255.0).round();
    if scaled.is_finite() {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped into [0.0, 255.0] before narrowing"
        )]
        let q = scaled.clamp(0.0, 255.0) as u8;
        q
    } else {
        0
    }
}

/// One bin of [`SrgbFastU8Table`]: packs threshold and base code point into 8
/// contiguous bytes so each lookup is a single L1 cache-line load.
#[derive(Clone, Copy)]
#[repr(C)]
struct SrgbFastBin {
    thresh: f32,
    q: u8,
}

/// Lookup table whose thresholds match `quantize_srgb_255(linear_to_srgb_fast(v))`
/// bit-for-bit across every `f32` value.
struct SrgbFastU8Table {
    bins: [SrgbFastBin; SRGB_U8_BINS],
    /// Exact flip thresholds for the linear toe `0 < v <= 0.003_130_8`
    /// (`q` in `0..=10`), eliminating `f32::round()` libcalls on shadow pixels.
    toe_thresholds: [f32; 11],
}

static SRGB_FAST_U8_TABLE: OnceLock<SrgbFastU8Table> = OnceLock::new();

fn srgb_fast_u8_table() -> &'static SrgbFastU8Table {
    SRGB_FAST_U8_TABLE.get_or_init(|| {
        let toe_end_bits = 0.003_130_8f32.to_bits();
        let one_bits = 1.0f32.to_bits();

        // Exact flip points for the linear toe `(0.0, 0.003_130_8]` (`q = 0..=10`).
        let mut toe_thresholds = [f32::INFINITY; 11];
        for (q, slot) in toe_thresholds.iter_mut().enumerate() {
            #[allow(clippy::cast_possible_truncation, reason = "q < 11 fits in u8")]
            let q_u8 = q as u8;
            let mut lo = 0u32;
            let mut hi = toe_end_bits + 1;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                if quantize_srgb_255(12.92 * f32::from_bits(mid)) > q_u8 {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            if lo <= toe_end_bits {
                *slot = f32::from_bits(lo);
            }
        }

        // Exact flip points of `quantize_srgb_255(linear_to_srgb_fast(v))` on
        // `(0.003_130_8, 1.0)` via binary search over IEEE-754 bit patterns.
        let mut thresholds = [f32::INFINITY; 256];
        for (q, slot) in thresholds.iter_mut().take(255).enumerate() {
            #[allow(clippy::cast_possible_truncation, reason = "q < 255 fits in u8")]
            let q_u8 = q as u8;
            let mut lo = toe_end_bits + 1;
            let mut hi = one_bits;
            while lo < hi {
                let mid = lo + ((hi - lo) >> 1);
                if quantize_srgb_255(linear_to_srgb_fast(f32::from_bits(mid))) > q_u8 {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            *slot = f32::from_bits(lo);
        }

        let mut bins = [SrgbFastBin {
            thresh: f32::INFINITY,
            q: 0,
        }; SRGB_U8_BINS];
        for idx in 0..SRGB_U8_BINS {
            #[allow(clippy::cast_possible_truncation, reason = "idx < 1152 fits in u32")]
            let base = SRGB_U8_BASE_BITS + ((idx as u32) << 16);
            let lo_bits = base.max(toe_end_bits + 1);
            let hi_bits = (base + 0xffff).max(lo_bits);
            let q_min = quantize_srgb_255(linear_to_srgb_fast(f32::from_bits(lo_bits)));
            let q_max = quantize_srgb_255(linear_to_srgb_fast(f32::from_bits(hi_bits)));
            debug_assert!(
                q_max <= q_min.saturating_add(1),
                "sRGB fast u8 bin {idx} spans more than one step: {q_min}..={q_max}"
            );
            if let Some(slot) = bins.get_mut(idx) {
                slot.q = q_min;
                slot.thresh = thresholds
                    .get(usize::from(q_min))
                    .copied()
                    .unwrap_or(f32::INFINITY);
            }
        }

        SrgbFastU8Table {
            bins,
            toe_thresholds,
        }
    })
}

/// Scalar lookup matching `quantize_srgb_255(linear_to_srgb_fast(v))` bit-for-bit,
/// with zero `f32::round()` calls even in the linear toe.
#[inline(always)]
fn linear_to_srgb_fast_u8_with_table(v: f32, table: &SrgbFastU8Table) -> u8 {
    if v <= 0.003_130_8 {
        if v <= 0.0 {
            return 0;
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "0 < v <= 0.003_130_8 so 3294.0 * v is in (0, 10.32)"
        )]
        let q = (3294.0 * v) as u8;
        let thresh = table
            .toe_thresholds
            .get(usize::from(q))
            .copied()
            .unwrap_or(f32::INFINITY);
        return q + u8::from(v >= thresh);
    }
    if v < 1.0 {
        let idx = ((v.to_bits().wrapping_sub(SRGB_U8_BASE_BITS)) >> 16) as usize;
        if let Some(bin) = table.bins.get(idx) {
            return bin.q + u8::from(v >= bin.thresh);
        }
    }
    if v.is_finite() && v >= 1.0 {
        return 255;
    }
    0
}

/// Converts one linear-sRGB `f32` value to 8-bit sRGB `u8`, bit-identical to
/// `quantize_sample(linear_to_srgb_fast(v), 255.0)`.
#[must_use]
#[inline(always)]
pub fn linear_to_srgb_fast_u8(v: f32) -> u8 {
    quantize_srgb_255(linear_to_srgb_fast(v))
}

// ---------------------------------------------------------------------------
// ITU-R BT.2100 HDR transfer functions (PQ and HLG)
// ---------------------------------------------------------------------------

/// Peak display luminance represented by `1.0` in normalized PQ linear light:
/// 10,000 cd/m² (nits), per SMPTE ST 2084 / ITU-R BT.2100 Table 4.
pub const PQ_MAX_NITS: f32 = 10_000.0;

/// ITU-R BT.2100 Table 4 PQ constants (exact rational fractions in `f64`).
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 32.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 128.0;
const PQ_C3: f64 = 2392.0 / 128.0;

/// ITU-R BT.2100 Table 4 PQ EOTF (SMPTE ST 2084).
///
/// Maps a non-linear PQ signal `v` in `[0.0, 1.0]` to display-referred linear
/// luminance normalized so **`1.0` = 10,000 nits** ([`PQ_MAX_NITS`]). Inputs
/// outside `[0.0, 1.0]` are clamped (`<= 0.0 -> 0.0`, `>= 1.0 -> 1.0`).
#[must_use]
pub fn pq_eotf(v: f32) -> f32 {
    if v <= 0.0 || v.is_nan() {
        return 0.0;
    }
    if v >= 1.0 {
        return 1.0;
    }
    let p = f64::from(v).powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * p;
    if den <= 0.0 {
        return 1.0;
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "intentional f64-to-f32 narrowing of normalized [0, 1] luminance"
    )]
    {
        (num / den).powf(1.0 / PQ_M1) as f32
    }
}

/// ITU-R BT.2100 Table 4 PQ inverse EOTF (OETF / encoding curve).
///
/// Maps display-referred linear luminance `nits_norm` (normalized so **`1.0` =
/// 10,000 nits**, [`PQ_MAX_NITS`]) to a non-linear PQ signal in `[0.0, 1.0]`.
/// Non-positive or NaN inputs return `0.0`.
#[must_use]
pub fn pq_oetf(nits_norm: f32) -> f32 {
    if nits_norm <= 0.0 || nits_norm.is_nan() {
        return 0.0;
    }
    let y = f64::from(nits_norm).powf(PQ_M1);
    let signal = ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "intentional f64-to-f32 narrowing of PQ signal"
    )]
    {
        signal as f32
    }
}

/// Convenience wrapper around [`pq_eotf`] returning absolute luminance in nits
/// (`[0.0, 10_000.0]`).
#[must_use]
pub fn pq_eotf_nits(v: f32) -> f32 {
    pq_eotf(v) * PQ_MAX_NITS
}

/// Convenience wrapper around [`pq_oetf`] taking absolute luminance in nits.
#[must_use]
pub fn pq_oetf_nits(nits: f32) -> f32 {
    pq_oetf(nits / PQ_MAX_NITS)
}

/// ITU-R BT.2100 Table 5 HLG constants.
const HLG_A: f64 = 0.178_832_77;
const HLG_B: f64 = 1.0 - 4.0 * HLG_A;
const HLG_C: f64 = 0.559_910_73;

/// ITU-R BT.2100 Table 5 HLG OETF.
///
/// Maps normalized scene-referred linear light `scene` in `[0.0, 1.0]` to the
/// non-linear HLG signal in `[0.0, 1.0]`. Non-positive or NaN inputs return
/// `0.0`.
#[must_use]
pub fn hlg_oetf(scene: f32) -> f32 {
    if scene <= 0.0 || scene.is_nan() {
        return 0.0;
    }
    let e = f64::from(scene);
    let signal = if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        HLG_A * (12.0 * e - HLG_B).ln() + HLG_C
    };
    #[allow(
        clippy::cast_possible_truncation,
        reason = "intentional f64-to-f32 narrowing of HLG signal"
    )]
    {
        signal as f32
    }
}

/// ITU-R BT.2100 Table 5 HLG inverse OETF.
///
/// Maps a non-linear HLG signal `signal` in `[0.0, 1.0]` back to normalized
/// scene-referred linear light in `[0.0, 1.0]`. Non-positive or NaN inputs
/// return `0.0`.
#[must_use]
pub fn hlg_inverse_oetf(signal: f32) -> f32 {
    if signal <= 0.0 || signal.is_nan() {
        return 0.0;
    }
    let ep = f64::from(signal);
    let scene = if ep <= 0.5 {
        (ep * ep) / 3.0
    } else {
        (((ep - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    };
    #[allow(
        clippy::cast_possible_truncation,
        reason = "intentional f64-to-f32 narrowing of HLG scene light"
    )]
    {
        scene as f32
    }
}

/// HLG OOTF system gamma as a function of peak display luminance `L_W` in nits,
/// per ISO/IEC 18181-1 §E.2 NOTE 4: `gamma = 1.2 * 1.111^(log2(L_W / 1000))`.
///
/// Non-positive or non-finite `intensity_target` falls back to the 1000-nit
/// reference (`gamma = 1.2`).
#[must_use]
pub fn hlg_system_gamma(intensity_target: f32) -> f32 {
    let lw = if intensity_target.is_finite() && intensity_target > 0.0 {
        f64::from(intensity_target)
    } else {
        1000.0
    };
    let gamma = 1.2 * 1.111f64.powf((lw / 1000.0).log2());
    #[allow(
        clippy::cast_possible_truncation,
        reason = "intentional f64-to-f32 narrowing of HLG system gamma"
    )]
    {
        gamma as f32
    }
}

/// ITU-R BT.2100 Table 5 HLG Opto-Optical Transfer Function (OOTF) on linear
/// BT.2020 scene-referred RGB.
///
/// Uses BT.2020 luminance `Y_S = 0.2627 R + 0.6780 G + 0.0593 B` and the
/// ISO/IEC 18181-1 §E.2 NOTE 4 system gamma
/// `gamma = 1.2 * 1.111^(log2(intensity_target / 1000))`, returning normalized
/// display-referred linear RGB (`1.0 = intensity_target` nits).
#[must_use]
pub fn hlg_ootf_rgb(r: f32, g: f32, b: f32, intensity_target: f32) -> [f32; 3] {
    let y = 0.2627 * f64::from(r) + 0.6780 * f64::from(g) + 0.0593 * f64::from(b);
    if y <= 0.0 || y.is_nan() {
        return [0.0, 0.0, 0.0];
    }
    let gamma = f64::from(hlg_system_gamma(intensity_target));
    #[allow(
        clippy::cast_possible_truncation,
        reason = "intentional f64-to-f32 narrowing of positive luminance scale"
    )]
    let scale = y.powf(gamma - 1.0) as f32;
    [r * scale, g * scale, b * scale]
}

// ---------------------------------------------------------------------------
// 3x3 chromaticity / gamut conversion matrices (CIE 1931 xy, D65 white point)
// ---------------------------------------------------------------------------
//
// Derived from standard CIE xy primaries with D65 (0.3127, 0.3290):
// * sRGB / Rec.709: R(0.640, 0.330), G(0.300, 0.600), B(0.150, 0.060)
// * BT.2020:        R(0.708, 0.292), G(0.170, 0.797), B(0.131, 0.046)
// * Display P3:     R(0.680, 0.320), G(0.265, 0.690), B(0.150, 0.060)
// Every row sums to 1.0 so D65 white `[1, 1, 1]` is an exact fixed point.

/// Linear sRGB/Rec.709 (D65) to linear ITU-R BT.2020 (D65), row-major.
pub const SRGB_TO_BT2020: [[f32; 3]; 3] = [
    [0.627_403_9, 0.329_283_03, 0.043_313_067],
    [0.069_097_29, 0.919_540_4, 0.011_362_315],
    [0.016_391_44, 0.088_013_31, 0.895_595_25],
];

/// Linear ITU-R BT.2020 (D65) to linear sRGB/Rec.709 (D65), row-major.
pub const BT2020_TO_SRGB: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_86],
    [-0.124_550_48, 1.132_899_9, -0.008_349_422],
    [-0.018_150_764, -0.100_578_9, 1.118_729_7],
];

/// Linear sRGB/Rec.709 (D65) to linear Display P3 (D65), row-major.
pub const SRGB_TO_P3: [[f32; 3]; 3] = [
    [0.822_461_96, 0.177_538_04, 0.0],
    [0.033_194_2, 0.966_805_8, 0.0],
    [0.017_082_632, 0.072_397_44, 0.910_519_96],
];

/// Linear Display P3 (D65) to linear sRGB/Rec.709 (D65), row-major.
pub const P3_TO_SRGB: [[f32; 3]; 3] = [
    [1.224_940_2, -0.224_940_18, 0.0],
    [-0.042_056_955, 1.042_056_9, 0.0],
    [-0.019_637_555, -0.078_636_04, 1.098_273_6],
];

/// Applies a row-major 3x3 chromaticity conversion matrix to one linear RGB
/// triple.
#[must_use]
#[inline]
pub fn apply_3x3_matrix(matrix: &[[f32; 3]; 3], rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    let [m0, m1, m2] = *matrix;
    [
        m0[0] * r + m0[1] * g + m0[2] * b,
        m1[0] * r + m1[1] * g + m1[2] * b,
        m2[0] * r + m2[1] * g + m2[2] * b,
    ]
}

/// Applies a row-major 3x3 chromaticity conversion matrix to three planar
/// linear RGB channels in place.
///
/// Processes `r.len().min(g.len()).min(b.len())` pixels.
pub fn apply_3x3_matrix_planes(
    matrix: &[[f32; 3]; 3],
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
) {
    debug_assert!(
        r.len() == g.len() && g.len() == b.len(),
        "planar 3x3 matrix conversion expects equally sized planes"
    );
    for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
        let [nr, ng, nb] = apply_3x3_matrix(matrix, [*rp, *gp, *bp]);
        *rp = nr;
        *gp = ng;
        *bp = nb;
    }
}

// ---------------------------------------------------------------------------
// L.2.2 — the signalled inverse XYB transform
// ---------------------------------------------------------------------------

/// Table L.1's default `quant_bias`, the small-coefficient shrink of I.5.3.
///
/// I.5.3 adjusts every quantized HF coefficient before dequantizing it:
/// `|q| <= 1` is multiplied by `quant_bias[channel]`, everything else has
/// `quant_bias_numerator / q` subtracted. Both directions need the same
/// numbers — a decoder to reconstruct, an encoder to *choose* the integer whose
/// reconstruction is nearest its target — so they live here rather than only on
/// the read side.
///
/// The printed defaults are the expressions `1 - 0.05465007330715401`,
/// `1 - 0.07005449891748593` and `1 - 0.049935103337343655`; both OCR
/// conversions collapsed the leading `1 -` into an ambiguous glyph, and the
/// values below are the evaluated results of the scan-verified expressions.
/// `jpxl-decode`'s `headers::opsin` carries the same three constants for the
/// signalled-bundle path, and the encoder's test suite asserts the two agree —
/// see `crates/jpxl-encode/tests/vardct_roundtrip.rs`.
pub const DEFAULT_QUANT_BIAS: [f32; 3] =
    [1.0 - 0.054_650_073, 1.0 - 0.070_054_5, 1.0 - 0.049_935_103];

/// Table L.1's default `quant_bias_numerator`. See [`DEFAULT_QUANT_BIAS`].
pub const DEFAULT_QUANT_BIAS_NUMERATOR: f32 = 0.145;

/// The nominal display intensity, in nits, that L.2.2's `itscale` normalises
/// against: `itscale = 255 / intensity_target`.
///
/// At the Table D.x default `intensity_target == 255` the scale is exactly 1.
pub const NOMINAL_INTENSITY_TARGET: f32 = 255.0;

/// 18181-1 L.2.2's inverse XYB transform, driven by the signalled
/// `OpsinInverseMatrix` bundle (Table L.1) rather than by fixed constants.
///
/// This is the decoder's entry point: a `kVarDCT` frame decodes to XYB and
/// L.2.2 turns it into linear sRGB (D65 primaries, linear transfer, display
/// referred, `1.0` = `intensity_target` nits). The clause's code is
///
/// ```text
/// Lgamma = Y + X;  Mgamma = Y - X;  Sgamma = B;
/// itscale = 255 / metadata.tone_mapping.intensity_target;
/// Lmix = (pow(Lgamma - cbrt(oim.opsin_bias0), 3) + oim.opsin_bias0) * itscale;
/// ...
/// R = oim.inv_mat00 * Lmix + oim.inv_mat01 * Mmix + oim.inv_mat02 * Smix;
/// ```
///
/// and is implemented verbatim, with the three cube roots hoisted into the
/// constructor because they depend only on the bundle.
///
/// # Sign convention
///
/// `opsin_bias` is taken **as signalled** — the Table L.1 defaults are
/// negative. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpsinInverse {
    /// `inv_mat00 .. inv_mat22`, row-major.
    matrix: [f32; 9],
    /// `opsin_bias0..2`, as signalled.
    bias: [f32; 3],
    /// `cbrt(opsin_bias[c])`, precomputed.
    bias_cbrt: [f32; 3],
    /// `255 / intensity_target`.
    itscale: f32,
}

impl OpsinInverse {
    /// Builds the transform from a signalled bundle.
    ///
    /// `intensity_target` is `metadata.tone_mapping.intensity_target`. A
    /// non-positive or non-finite target would make `itscale` meaningless, so
    /// it falls back to [`NOMINAL_INTENSITY_TARGET`] — the header layer has
    /// already rejected such a value, and silently producing infinities here
    /// would be worse than the one documented clamp.
    #[must_use]
    pub fn new(matrix: [f32; 9], bias: [f32; 3], intensity_target: f32) -> Self {
        let target = if intensity_target.is_finite() && intensity_target > 0.0 {
            intensity_target
        } else {
            NOMINAL_INTENSITY_TARGET
        };
        Self {
            matrix,
            bias,
            bias_cbrt: [
                crate::simd::reproducible_cbrt(bias[0]),
                crate::simd::reproducible_cbrt(bias[1]),
                crate::simd::reproducible_cbrt(bias[2]),
            ],
            itscale: NOMINAL_INTENSITY_TARGET / target,
        }
    }

    /// L.2.2's `itscale`.
    #[must_use]
    pub const fn itscale(&self) -> f32 {
        self.itscale
    }

    /// Converts one XYB triple to linear sRGB.
    #[must_use]
    #[inline(always)]
    pub fn convert(&self, xyb: [f32; 3]) -> [f32; 3] {
        let [x, y, b] = xyb;
        let gamma = [y + x, y - x, b];

        let mut mix = [0.0f32; 3];
        for c in 0..3 {
            // Indices 0..3 into three fixed-size arrays; `get` keeps the
            // indexing_slicing lint satisfied without an allow.
            let g = gamma.get(c).copied().unwrap_or(0.0);
            let bias = self.bias.get(c).copied().unwrap_or(0.0);
            let root = self.bias_cbrt.get(c).copied().unwrap_or(0.0);
            if let Some(slot) = mix.get_mut(c) {
                *slot = (cube(g - root) + bias) * self.itscale;
            }
        }

        let mut out = [0.0f32; 3];
        for row in 0..3 {
            let mut acc = 0.0f32;
            for col in 0..3 {
                let m = self.matrix.get(row * 3 + col).copied().unwrap_or(0.0);
                acc = m.mul_add(mix.get(col).copied().unwrap_or(0.0), acc);
            }
            if let Some(slot) = out.get_mut(row) {
                *slot = acc;
            }
        }
        out
    }

    /// Converts three planar XYB channels to linear sRGB in place.
    ///
    /// The planes are `[X, Y, B]` on entry and `[R, G, B]` on exit. Extra
    /// samples in a longer plane are left untouched; the caller is expected to
    /// pass three equal-length planes.
    pub fn convert_planes(&self, x: &mut [f32], y: &mut [f32], b: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if crate::cpu::has_fma() {
            // SAFETY: `convert_planes_fma` only requires that the host
            // support AVX2 and FMA, which `has_fma` has just confirmed.
            #[allow(unsafe_code)]
            unsafe {
                self.convert_planes_fma(x, y, b);
            }
            return;
        }
        self.convert_planes_impl(x, y, b);
    }

    /// [`Self::convert_planes`] compiled with hardware fused multiply-add;
    /// the per-sample arithmetic is `mul_add` either way, so the result is
    /// bit-identical.
    ///
    /// Calling it is `unsafe` unless the host supports AVX2 and FMA (see
    /// [`crate::cpu::has_fma`]); that is the whole contract.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn convert_planes_fma(&self, x: &mut [f32], y: &mut [f32], b: &mut [f32]) {
        self.convert_planes_impl(x, y, b);
    }

    #[inline(always)]
    fn convert_planes_impl(&self, x: &mut [f32], y: &mut [f32], b: &mut [f32]) {
        for ((xp, yp), bp) in x.iter_mut().zip(y.iter_mut()).zip(b.iter_mut()) {
            let [r, g, bb] = self.convert([*xp, *yp, *bp]);
            *xp = r;
            *yp = g;
            *bp = bb;
        }
    }

    /// Fused L.2.2 XYB -> linear sRGB -> sRGB OETF -> 8-bit quantization ->
    /// packed RGB8 output.
    ///
    /// Reads `n = x.len().min(y.len()).min(b.len()).min(out.len() / 3)` pixels
    /// and writes `3 * n` interleaved `[R, G, B]` bytes into `out`, bit-identical
    /// to running [`Self::convert`], [`linear_to_srgb_fast`], and rounding to
    /// `0..=255` with non-finite values mapped to `0`.
    pub fn xyb_to_srgb_u8_interleaved(&self, x: &[f32], y: &[f32], b: &[f32], out: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if crate::cpu::has_fma() {
            // SAFETY: `xyb_to_srgb_u8_interleaved_fma` only requires AVX2+FMA,
            // which `has_fma` has just confirmed.
            #[allow(unsafe_code)]
            unsafe {
                self.xyb_to_srgb_u8_interleaved_fma(x, y, b, out);
            }
            return;
        }
        self.xyb_to_srgb_u8_interleaved_scalar(x, y, b, out);
    }

    /// Scalar reference for [`Self::xyb_to_srgb_u8_interleaved`].
    pub fn xyb_to_srgb_u8_interleaved_scalar(
        &self,
        x: &[f32],
        y: &[f32],
        b: &[f32],
        out: &mut [u8],
    ) {
        let n = x.len().min(y.len()).min(b.len()).min(out.len() / 3);
        let (xs, ys, bs) = (
            x.get(..n).unwrap_or_default(),
            y.get(..n).unwrap_or_default(),
            b.get(..n).unwrap_or_default(),
        );
        let dst = out.get_mut(..n * 3).unwrap_or_default();
        for (((&xv, &yv), &bv), rgb) in xs
            .iter()
            .zip(ys.iter())
            .zip(bs.iter())
            .zip(dst.chunks_exact_mut(3))
        {
            let [r, g, bb] = self.convert([xv, yv, bv]);
            rgb.copy_from_slice(&[
                linear_to_srgb_fast_u8(r),
                linear_to_srgb_fast_u8(g),
                linear_to_srgb_fast_u8(bb),
            ]);
        }
    }

    /// AVX2+FMA 8-wide fused XYB -> linear sRGB -> exact 8-bit sRGB -> packed
    /// RGB8 kernel, bit-identical to [`Self::xyb_to_srgb_u8_interleaved_scalar`].
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(
        unsafe_code,
        reason = "AVX2+FMA intrinsics and proven-in-bounds slice pointers"
    )]
    unsafe fn xyb_to_srgb_u8_interleaved_fma(
        &self,
        x: &[f32],
        y: &[f32],
        b: &[f32],
        out: &mut [u8],
    ) {
        use core::arch::x86_64::{
            _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
            _mm_cvtsi128_si64, _mm_extract_epi32, _mm_storeu_si128, _mm256_add_ps, _mm256_and_ps,
            _mm256_andnot_ps, _mm256_blendv_ps, _mm256_castsi256_si128, _mm256_cmp_ps,
            _mm256_cvtps_epi32, _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_loadu_ps,
            _mm256_max_ps, _mm256_min_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_packus_epi16,
            _mm256_packus_epi32, _mm256_round_ps, _mm256_set1_ps, _mm256_setr_epi8,
            _mm256_shuffle_epi8, _mm256_sqrt_ps, _mm256_storeu_ps, _mm256_sub_ps,
        };

        let n = x.len().min(y.len()).min(b.len()).min(out.len() / 3);
        let table = srgb_fast_u8_table();

        let root0 = _mm256_set1_ps(self.bias_cbrt[0]);
        let root1 = _mm256_set1_ps(self.bias_cbrt[1]);
        let root2 = _mm256_set1_ps(self.bias_cbrt[2]);
        let bias0 = _mm256_set1_ps(self.bias[0]);
        let bias1 = _mm256_set1_ps(self.bias[1]);
        let bias2 = _mm256_set1_ps(self.bias[2]);
        let itscale = _mm256_set1_ps(self.itscale);

        let m00 = _mm256_set1_ps(self.matrix[0]);
        let m01 = _mm256_set1_ps(self.matrix[1]);
        let m02 = _mm256_set1_ps(self.matrix[2]);
        let m10 = _mm256_set1_ps(self.matrix[3]);
        let m11 = _mm256_set1_ps(self.matrix[4]);
        let m12 = _mm256_set1_ps(self.matrix[5]);
        let m20 = _mm256_set1_ps(self.matrix[6]);
        let m21 = _mm256_set1_ps(self.matrix[7]);
        let m22 = _mm256_set1_ps(self.matrix[8]);

        let zero = _mm256_set1_ps(0.0);
        let one = _mm256_set1_ps(1.0);
        let inf_v = _mm256_set1_ps(f32::INFINITY);
        let toe_thresh = _mm256_set1_ps(0.003_130_8);
        let toe_scale = _mm256_set1_ps(255.0 * 12.92);
        let sign_mask = _mm256_set1_ps(-0.0);
        // Degree-6 Chebyshev polynomial for `255 * (1.055 * u^(5/3) - 0.055)` on
        // `u = x^(1/4) in [0.0031308^0.25, 1.0]`: max error < 0.00055 out of 255.
        // Any lane with `|y - round(y)| < 0.4985` is guaranteed > 2.7x away from
        // every rounding boundary and matches `linear_to_srgb_fast_u8` bitwise.
        let c6 = _mm256_set1_ps(15.742_249);
        let c5 = _mm256_set1_ps(-75.033_15);
        let c4 = _mm256_set1_ps(158.355_58);
        let c3 = _mm256_set1_ps(-210.446_41);
        let c2 = _mm256_set1_ps(345.416_02);
        let c1 = _mm256_set1_ps(36.199_356);
        let c0 = _mm256_set1_ps(-15.233_448);
        let safe_lim = _mm256_set1_ps(0.498_5);
        let shuf_rgb = _mm256_setr_epi8(
            0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, -1, -1, -1, -1, 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7,
            11, -1, -1, -1, -1,
        );

        let xp = x.as_ptr();
        let yp = y.as_ptr();
        let bp = b.as_ptr();
        let dstp = out.as_mut_ptr();
        let mut r_arr = [0.0f32; 8];
        let mut g_arr = [0.0f32; 8];
        let mut b_arr = [0.0f32; 8];
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= x.len(), y.len(), b.len()` and
            // `3 * i + 24 <= 3 * n <= out.len()`. The two-vector store writes
            // 28 bytes only when `i + 10 <= n` (`3 * i + 28 <= 3 * n`).
            unsafe {
                let xv = _mm256_loadu_ps(xp.add(i));
                let yv = _mm256_loadu_ps(yp.add(i));
                let bv = _mm256_loadu_ps(bp.add(i));

                let d0 = _mm256_sub_ps(_mm256_add_ps(yv, xv), root0);
                let d1 = _mm256_sub_ps(_mm256_sub_ps(yv, xv), root1);
                let d2 = _mm256_sub_ps(bv, root2);

                let l_mix = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(d0, d0), d0), bias0),
                    itscale,
                );
                let m_mix = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(d1, d1), d1), bias1),
                    itscale,
                );
                let s_mix = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(d2, d2), d2), bias2),
                    itscale,
                );

                // Exact scalar `mul_add` accumulation order from `OpsinInverse::convert`.
                let r = _mm256_fmadd_ps(
                    m02,
                    s_mix,
                    _mm256_fmadd_ps(m01, m_mix, _mm256_fmadd_ps(m00, l_mix, zero)),
                );
                let g = _mm256_fmadd_ps(
                    m12,
                    s_mix,
                    _mm256_fmadd_ps(m11, m_mix, _mm256_fmadd_ps(m10, l_mix, zero)),
                );
                let bl = _mm256_fmadd_ps(
                    m22,
                    s_mix,
                    _mm256_fmadd_ps(m21, m_mix, _mm256_fmadd_ps(m20, l_mix, zero)),
                );

                // Clamp to [0, 1] (`vmaxps(NaN, 0) = 0`, matching `linear_to_srgb_fast_u8(NaN) = 0`).
                let cr = _mm256_min_ps(_mm256_max_ps(r, zero), one);
                let cg = _mm256_min_ps(_mm256_max_ps(g, zero), one);
                let cb = _mm256_min_ps(_mm256_max_ps(bl, zero), one);

                let ur = _mm256_sqrt_ps(_mm256_sqrt_ps(cr));
                let ug = _mm256_sqrt_ps(_mm256_sqrt_ps(cg));
                let ub = _mm256_sqrt_ps(_mm256_sqrt_ps(cb));

                // Interleaved degree-6 Horner across R, G, B to saturate FMA ports.
                let pr = _mm256_fmadd_ps(c6, ur, c5);
                let pg = _mm256_fmadd_ps(c6, ug, c5);
                let pb = _mm256_fmadd_ps(c6, ub, c5);
                let pr = _mm256_fmadd_ps(pr, ur, c4);
                let pg = _mm256_fmadd_ps(pg, ug, c4);
                let pb = _mm256_fmadd_ps(pb, ub, c4);
                let pr = _mm256_fmadd_ps(pr, ur, c3);
                let pg = _mm256_fmadd_ps(pg, ug, c3);
                let pb = _mm256_fmadd_ps(pb, ub, c3);
                let pr = _mm256_fmadd_ps(pr, ur, c2);
                let pg = _mm256_fmadd_ps(pg, ug, c2);
                let pb = _mm256_fmadd_ps(pb, ub, c2);
                let pr = _mm256_fmadd_ps(pr, ur, c1);
                let pg = _mm256_fmadd_ps(pg, ug, c1);
                let pb = _mm256_fmadd_ps(pb, ub, c1);
                let pr = _mm256_fmadd_ps(pr, ur, c0);
                let pg = _mm256_fmadd_ps(pg, ug, c0);
                let pb = _mm256_fmadd_ps(pb, ub, c0);

                let yr = _mm256_blendv_ps(
                    _mm256_mul_ps(cr, toe_scale),
                    pr,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(cr, toe_thresh),
                );
                let yg = _mm256_blendv_ps(
                    _mm256_mul_ps(cg, toe_scale),
                    pg,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(cg, toe_thresh),
                );
                let yb = _mm256_blendv_ps(
                    _mm256_mul_ps(cb, toe_scale),
                    pb,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(cb, toe_thresh),
                );

                let qr = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yr);
                let qg = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yg);
                let qb = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yb);

                let safe_r = _mm256_cmp_ps::<_CMP_LT_OQ>(
                    _mm256_andnot_ps(sign_mask, _mm256_sub_ps(yr, qr)),
                    safe_lim,
                );
                let safe_g = _mm256_cmp_ps::<_CMP_LT_OQ>(
                    _mm256_andnot_ps(sign_mask, _mm256_sub_ps(yg, qg)),
                    safe_lim,
                );
                let safe_b = _mm256_cmp_ps::<_CMP_LT_OQ>(
                    _mm256_andnot_ps(sign_mask, _mm256_sub_ps(yb, qb)),
                    safe_lim,
                );
                // `+Inf` must map to `0` (not `255`), matching `linear_to_srgb_fast_u8`;
                // route any lane with `+Inf` (or trailing `NaN`) through the scalar fixup.
                let no_pos_inf =
                    _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_max_ps(_mm256_max_ps(r, g), bl), inf_v);
                let all_safe = _mm256_movemask_ps(_mm256_and_ps(
                    _mm256_and_ps(safe_r, safe_g),
                    _mm256_and_ps(safe_b, no_pos_inf),
                ));

                let ri = _mm256_cvtps_epi32(qr);
                let gi = _mm256_cvtps_epi32(qg);
                let bi = _mm256_cvtps_epi32(qb);

                let rg16 = _mm256_packus_epi32(ri, gi);
                let bb16 = _mm256_packus_epi32(bi, bi);
                let rgb8 = _mm256_packus_epi16(rg16, bb16);
                let packed = _mm256_shuffle_epi8(rgb8, shuf_rgb);
                let lo128 = _mm256_castsi256_si128(packed);
                let hi128 = _mm256_extracti128_si256::<1>(packed);

                let p = dstp.add(i * 3);
                if i + 10 <= n {
                    _mm_storeu_si128(p.cast(), lo128);
                    _mm_storeu_si128(p.add(12).cast(), hi128);
                } else {
                    _mm_storeu_si128(p.cast(), lo128);
                    core::ptr::write_unaligned(p.add(12).cast::<i64>(), _mm_cvtsi128_si64(hi128));
                    core::ptr::write_unaligned(
                        p.add(20).cast::<i32>(),
                        _mm_extract_epi32::<2>(hi128),
                    );
                }

                // Cold fixup (~7% of 8-pixel chunks): resolve only the individual
                // pixel(s) where any channel landed within 0.0015 of a half-integer.
                if all_safe != 0xFF {
                    _mm256_storeu_ps(r_arr.as_mut_ptr(), r);
                    _mm256_storeu_ps(g_arr.as_mut_ptr(), g);
                    _mm256_storeu_ps(b_arr.as_mut_ptr(), bl);
                    let mut bad = (!all_safe) & 0xFF;
                    while bad != 0 {
                        let k = bad.trailing_zeros() as usize;
                        bad &= bad - 1;
                        *p.add(k * 3) =
                            linear_to_srgb_fast_u8_with_table(*r_arr.get_unchecked(k), table);
                        *p.add(k * 3 + 1) =
                            linear_to_srgb_fast_u8_with_table(*g_arr.get_unchecked(k), table);
                        *p.add(k * 3 + 2) =
                            linear_to_srgb_fast_u8_with_table(*b_arr.get_unchecked(k), table);
                    }
                }
            }
            i += 8;
        }
        if i < n
            && let (Some(xr), Some(yr), Some(br), Some(or)) = (
                x.get(i..n),
                y.get(i..n),
                b.get(i..n),
                out.get_mut(i * 3..n * 3),
            )
        {
            self.xyb_to_srgb_u8_interleaved_scalar(xr, yr, br, or);
        }
    }

    /// Fused L.2.2 XYB -> linear sRGB -> exact 8-bit sRGB level -> linear LUT
    /// in place over three planes. Bit-identical to running [`Self::convert`],
    /// quantizing through [`linear_to_srgb_fast_u8`], and looking up `lut[q]`.
    pub fn xyb_to_linear_srgb8_planes_in_place(
        &self,
        x: &mut [f32],
        y: &mut [f32],
        b: &mut [f32],
        lut: &[f32; 256],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::cpu::has_fma() {
            // SAFETY: `xyb_to_linear_srgb8_planes_in_place_fma` only requires
            // AVX2+FMA, which `has_fma` has just confirmed.
            #[allow(unsafe_code)]
            unsafe {
                self.xyb_to_linear_srgb8_planes_in_place_fma(x, y, b, lut);
            }
            return;
        }
        self.xyb_to_linear_srgb8_planes_in_place_scalar(x, y, b, lut);
    }

    /// Scalar reference for [`Self::xyb_to_linear_srgb8_planes_in_place`].
    pub fn xyb_to_linear_srgb8_planes_in_place_scalar(
        &self,
        x: &mut [f32],
        y: &mut [f32],
        b: &mut [f32],
        lut: &[f32; 256],
    ) {
        let table = srgb_fast_u8_table();
        let n = x.len().min(y.len()).min(b.len());
        let (Some(xs), Some(ys), Some(bs)) = (x.get_mut(..n), y.get_mut(..n), b.get_mut(..n))
        else {
            return;
        };
        for ((xp, yp), bp) in xs.iter_mut().zip(ys.iter_mut()).zip(bs.iter_mut()) {
            let [r, g, bl] = self.convert([*xp, *yp, *bp]);
            let qr = usize::from(linear_to_srgb_fast_u8_with_table(r, table));
            let qg = usize::from(linear_to_srgb_fast_u8_with_table(g, table));
            let qb = usize::from(linear_to_srgb_fast_u8_with_table(bl, table));
            *xp = lut.get(qr).copied().unwrap_or(0.0);
            *yp = lut.get(qg).copied().unwrap_or(0.0);
            *bp = lut.get(qb).copied().unwrap_or(0.0);
        }
    }

    /// AVX2+FMA 8-wide fused XYB -> exact 8-bit sRGB -> 1 KiB L1 linear LUT
    /// in place. Eliminates `DepthClassifier`'s 768 KiB L2 table lookups while
    /// matching [`Self::xyb_to_linear_srgb8_planes_in_place_scalar`] bitwise.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(
        unsafe_code,
        reason = "AVX2+FMA intrinsics and proven-in-bounds slice pointers"
    )]
    unsafe fn xyb_to_linear_srgb8_planes_in_place_fma(
        &self,
        x: &mut [f32],
        y: &mut [f32],
        b: &mut [f32],
        lut: &[f32; 256],
    ) {
        use core::arch::x86_64::{
            _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm256_add_ps,
            _mm256_and_ps, _mm256_andnot_ps, _mm256_blendv_ps, _mm256_cmp_ps, _mm256_cvtps_epi32,
            _mm256_fmadd_ps, _mm256_i32gather_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps,
            _mm256_movemask_ps, _mm256_mul_ps, _mm256_round_ps, _mm256_set1_ps, _mm256_sqrt_ps,
            _mm256_storeu_ps, _mm256_sub_ps,
        };

        let n = x.len().min(y.len()).min(b.len());
        let table = srgb_fast_u8_table();
        let lut_ptr = lut.as_ptr();

        let root0 = _mm256_set1_ps(self.bias_cbrt[0]);
        let root1 = _mm256_set1_ps(self.bias_cbrt[1]);
        let root2 = _mm256_set1_ps(self.bias_cbrt[2]);
        let bias0 = _mm256_set1_ps(self.bias[0]);
        let bias1 = _mm256_set1_ps(self.bias[1]);
        let bias2 = _mm256_set1_ps(self.bias[2]);
        let itscale = _mm256_set1_ps(self.itscale);

        let m00 = _mm256_set1_ps(self.matrix[0]);
        let m01 = _mm256_set1_ps(self.matrix[1]);
        let m02 = _mm256_set1_ps(self.matrix[2]);
        let m10 = _mm256_set1_ps(self.matrix[3]);
        let m11 = _mm256_set1_ps(self.matrix[4]);
        let m12 = _mm256_set1_ps(self.matrix[5]);
        let m20 = _mm256_set1_ps(self.matrix[6]);
        let m21 = _mm256_set1_ps(self.matrix[7]);
        let m22 = _mm256_set1_ps(self.matrix[8]);

        let zero = _mm256_set1_ps(0.0);
        let one = _mm256_set1_ps(1.0);
        let inf_v = _mm256_set1_ps(f32::INFINITY);
        let toe_thresh = _mm256_set1_ps(0.003_130_8);
        let toe_scale = _mm256_set1_ps(255.0 * 12.92);
        let sign_mask = _mm256_set1_ps(-0.0);
        let c6 = _mm256_set1_ps(15.742_249);
        let c5 = _mm256_set1_ps(-75.033_15);
        let c4 = _mm256_set1_ps(158.355_58);
        let c3 = _mm256_set1_ps(-210.446_41);
        let c2 = _mm256_set1_ps(345.416_02);
        let c1 = _mm256_set1_ps(36.199_356);
        let c0 = _mm256_set1_ps(-15.233_448);
        let safe_lim = _mm256_set1_ps(0.498_5);

        let xp = x.as_mut_ptr();
        let yp = y.as_mut_ptr();
        let bp = b.as_mut_ptr();
        let mut r_arr = [0.0f32; 8];
        let mut g_arr = [0.0f32; 8];
        let mut b_arr = [0.0f32; 8];
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= x.len(), y.len(), b.len()`, `lut` has 256
            // entries and `qr/qg/qb` are clamped to `0..=255`, and AVX2+FMA is
            // enabled by the function's `#[target_feature]`.
            unsafe {
                let xv = _mm256_loadu_ps(xp.add(i));
                let yv = _mm256_loadu_ps(yp.add(i));
                let bv = _mm256_loadu_ps(bp.add(i));

                let d0 = _mm256_sub_ps(_mm256_add_ps(yv, xv), root0);
                let d1 = _mm256_sub_ps(_mm256_sub_ps(yv, xv), root1);
                let d2 = _mm256_sub_ps(bv, root2);

                let l_mix = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(d0, d0), d0), bias0),
                    itscale,
                );
                let m_mix = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(d1, d1), d1), bias1),
                    itscale,
                );
                let s_mix = _mm256_mul_ps(
                    _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(d2, d2), d2), bias2),
                    itscale,
                );

                let r = _mm256_fmadd_ps(
                    m02,
                    s_mix,
                    _mm256_fmadd_ps(m01, m_mix, _mm256_fmadd_ps(m00, l_mix, zero)),
                );
                let g = _mm256_fmadd_ps(
                    m12,
                    s_mix,
                    _mm256_fmadd_ps(m11, m_mix, _mm256_fmadd_ps(m10, l_mix, zero)),
                );
                let bl = _mm256_fmadd_ps(
                    m22,
                    s_mix,
                    _mm256_fmadd_ps(m21, m_mix, _mm256_fmadd_ps(m20, l_mix, zero)),
                );

                let cr = _mm256_min_ps(_mm256_max_ps(r, zero), one);
                let cg = _mm256_min_ps(_mm256_max_ps(g, zero), one);
                let cb = _mm256_min_ps(_mm256_max_ps(bl, zero), one);

                let ur = _mm256_sqrt_ps(_mm256_sqrt_ps(cr));
                let ug = _mm256_sqrt_ps(_mm256_sqrt_ps(cg));
                let ub = _mm256_sqrt_ps(_mm256_sqrt_ps(cb));

                let pr = _mm256_fmadd_ps(c6, ur, c5);
                let pg = _mm256_fmadd_ps(c6, ug, c5);
                let pb = _mm256_fmadd_ps(c6, ub, c5);
                let pr = _mm256_fmadd_ps(pr, ur, c4);
                let pg = _mm256_fmadd_ps(pg, ug, c4);
                let pb = _mm256_fmadd_ps(pb, ub, c4);
                let pr = _mm256_fmadd_ps(pr, ur, c3);
                let pg = _mm256_fmadd_ps(pg, ug, c3);
                let pb = _mm256_fmadd_ps(pb, ub, c3);
                let pr = _mm256_fmadd_ps(pr, ur, c2);
                let pg = _mm256_fmadd_ps(pg, ug, c2);
                let pb = _mm256_fmadd_ps(pb, ub, c2);
                let pr = _mm256_fmadd_ps(pr, ur, c1);
                let pg = _mm256_fmadd_ps(pg, ug, c1);
                let pb = _mm256_fmadd_ps(pb, ub, c1);
                let pr = _mm256_fmadd_ps(pr, ur, c0);
                let pg = _mm256_fmadd_ps(pg, ug, c0);
                let pb = _mm256_fmadd_ps(pb, ub, c0);

                let yr = _mm256_blendv_ps(
                    _mm256_mul_ps(cr, toe_scale),
                    pr,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(cr, toe_thresh),
                );
                let yg = _mm256_blendv_ps(
                    _mm256_mul_ps(cg, toe_scale),
                    pg,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(cg, toe_thresh),
                );
                let yb = _mm256_blendv_ps(
                    _mm256_mul_ps(cb, toe_scale),
                    pb,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(cb, toe_thresh),
                );

                let qr = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yr);
                let qg = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yg);
                let qb = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yb);

                let safe_r = _mm256_cmp_ps::<_CMP_LT_OQ>(
                    _mm256_andnot_ps(sign_mask, _mm256_sub_ps(yr, qr)),
                    safe_lim,
                );
                let safe_g = _mm256_cmp_ps::<_CMP_LT_OQ>(
                    _mm256_andnot_ps(sign_mask, _mm256_sub_ps(yg, qg)),
                    safe_lim,
                );
                let safe_b = _mm256_cmp_ps::<_CMP_LT_OQ>(
                    _mm256_andnot_ps(sign_mask, _mm256_sub_ps(yb, qb)),
                    safe_lim,
                );
                let no_pos_inf =
                    _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_max_ps(_mm256_max_ps(r, g), bl), inf_v);
                let all_safe = _mm256_movemask_ps(_mm256_and_ps(
                    _mm256_and_ps(safe_r, safe_g),
                    _mm256_and_ps(safe_b, no_pos_inf),
                ));

                let ri = _mm256_cvtps_epi32(qr);
                let gi = _mm256_cvtps_epi32(qg);
                let bi = _mm256_cvtps_epi32(qb);

                _mm256_storeu_ps(xp.add(i), _mm256_i32gather_ps::<4>(lut_ptr, ri));
                _mm256_storeu_ps(yp.add(i), _mm256_i32gather_ps::<4>(lut_ptr, gi));
                _mm256_storeu_ps(bp.add(i), _mm256_i32gather_ps::<4>(lut_ptr, bi));

                if all_safe != 0xFF {
                    _mm256_storeu_ps(r_arr.as_mut_ptr(), r);
                    _mm256_storeu_ps(g_arr.as_mut_ptr(), g);
                    _mm256_storeu_ps(b_arr.as_mut_ptr(), bl);
                    let mut bad = (!all_safe) & 0xFF;
                    while bad != 0 {
                        let k = bad.trailing_zeros() as usize;
                        bad &= bad - 1;
                        let qr_s = usize::from(linear_to_srgb_fast_u8_with_table(
                            *r_arr.get_unchecked(k),
                            table,
                        ));
                        let qg_s = usize::from(linear_to_srgb_fast_u8_with_table(
                            *g_arr.get_unchecked(k),
                            table,
                        ));
                        let qb_s = usize::from(linear_to_srgb_fast_u8_with_table(
                            *b_arr.get_unchecked(k),
                            table,
                        ));
                        *xp.add(i + k) = *lut.get_unchecked(qr_s);
                        *yp.add(i + k) = *lut.get_unchecked(qg_s);
                        *bp.add(i + k) = *lut.get_unchecked(qb_s);
                    }
                }
            }
            i += 8;
        }
        if i < n
            && let (Some(xr), Some(yr), Some(br)) =
                (x.get_mut(i..n), y.get_mut(i..n), b.get_mut(i..n))
        {
            self.xyb_to_linear_srgb8_planes_in_place_scalar(xr, yr, br, lut);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The planar conversion (whichever path the host selects: AVX2, `wide`,
    /// or scalar) equals the single-pixel function bit for bit, including
    /// chunks that contain the scalar special cases (a zero cone value from
    /// a negative pixel, an infinite input) and a ragged tail.
    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "test fixture indexes buffers it sized itself"
    )]
    fn planes_match_single_pixel_bitwise() {
        let mut state = 0x0bad_f00du32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            #[allow(clippy::cast_precision_loss)]
            let r = (state >> 8) as f32 / 16_777_216.0;
            r
        };
        let n = 8 * 700 + 5;
        let mut r: Vec<f32> = (0..n).map(|_| next() * 1.2 - 0.05).collect();
        let mut g: Vec<f32> = (0..n).map(|_| next() * 1.2 - 0.05).collect();
        let mut b: Vec<f32> = (0..n).map(|_| next() * 1.2 - 0.05).collect();
        // Force scalar special cases into a few chunks.
        r[16] = -1.0;
        g[16] = -1.0;
        b[16] = -1.0; // negative cone values (fine) ...
        r[24] = -0.012_643_578;
        g[24] = 0.0;
        b[24] = 0.0; // ... and one that lands near zero
        r[40] = f32::INFINITY;
        r[48] = f32::NAN;
        let (mut xr, mut yg, mut bb) = (r.clone(), g.clone(), b.clone());
        linear_srgb_to_xyb_planes(&mut xr, &mut yg, &mut bb);
        for i in 0..n {
            let [x, y, z] = linear_srgb_to_xyb([r[i], g[i], b[i]]);
            assert_eq!(x.to_bits(), xr[i].to_bits(), "pixel {i} X");
            assert_eq!(y.to_bits(), yg[i].to_bits(), "pixel {i} Y");
            assert_eq!(z.to_bits(), bb[i].to_bits(), "pixel {i} B");
        }
    }

    /// Sanity-check that the tabulated cube root of the bias is right.
    #[test]
    fn bias_cbrt_matches_bias() {
        assert!((OPSIN_BIAS_CBRT - crate::simd::reproducible_cbrt(OPSIN_BIAS)).abs() < 1e-7);
    }

    #[test]
    fn matrix_rows_sum_to_one() {
        for row in OPSIN_ABSORBANCE_MATRIX {
            let sum = row[0] + row[1] + row[2];
            assert!((sum - 1.0).abs() < 1e-6, "row sums to {sum}");
        }
    }

    #[test]
    fn inverse_matrix_is_an_inverse() {
        for (i, inv_row) in OPSIN_ABSORBANCE_INVERSE_MATRIX.into_iter().enumerate() {
            // Row i of M^-1 times M is a linear combination of M's rows.
            let mut product_row = [0.0f32; 3];
            for (coeff, fwd_row) in inv_row.into_iter().zip(OPSIN_ABSORBANCE_MATRIX) {
                for (acc, v) in product_row.iter_mut().zip(fwd_row) {
                    *acc += coeff * v;
                }
            }
            for (j, acc) in product_row.into_iter().enumerate() {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((acc - expected).abs() < 1e-5, "M^-1 M [{i}][{j}] = {acc}");
            }
        }
    }

    #[test]
    fn black_maps_near_the_origin() {
        let xyb = linear_srgb_to_xyb([0.0, 0.0, 0.0]);
        for c in xyb {
            assert!(
                c.abs() < 1e-6,
                "black should map to the XYB origin, got {xyb:?}"
            );
        }
    }

    #[test]
    fn neutral_gray_has_no_chroma_on_x() {
        // Every matrix row sums to 1, so R == G == B gives Lg == Mg and X == 0.
        for v in [0.1f32, 0.25, 0.5, 1.0] {
            let [x, y, _] = linear_srgb_to_xyb([v, v, v]);
            assert!(x.abs() < 1e-6, "gray {v} produced X = {x}");
            assert!(y > 0.0, "gray {v} should have positive luminance");
        }
    }

    #[test]
    fn luminance_is_monotonic_in_intensity() {
        let mut prev = f32::NEG_INFINITY;
        for step in 0..=16u8 {
            let v = f32::from(step) / 16.0;
            let [_, y, _] = linear_srgb_to_xyb([v, v, v]);
            assert!(y > prev, "Y must increase with intensity at v = {v}");
            prev = y;
        }
    }

    #[test]
    fn round_trips_over_a_color_grid() {
        const STEPS: u8 = 8;
        let mut worst = 0.0f32;
        for ri in 0..=STEPS {
            for gi in 0..=STEPS {
                for bi in 0..=STEPS {
                    let rgb = [
                        f32::from(ri) / f32::from(STEPS),
                        f32::from(gi) / f32::from(STEPS),
                        f32::from(bi) / f32::from(STEPS),
                    ];
                    let back = xyb_to_linear_srgb(linear_srgb_to_xyb(rgb));
                    for (a, b) in rgb.into_iter().zip(back) {
                        let err = (a - b).abs();
                        worst = worst.max(err);
                        assert!(err < 1e-4, "round trip {rgb:?} -> {back:?} erred by {err}");
                    }
                }
            }
        }
        assert!(worst < 1e-4, "worst round-trip error {worst}");
    }

    #[test]
    fn round_trips_outside_the_srgb_gamut() {
        // Wide-gamut and HDR values are legal inputs.
        for rgb in [
            [1.5f32, 0.2, -0.1],
            [-0.05, 1.0, 2.0],
            [4.0, 4.0, 4.0],
            [0.001, 0.002, 0.0005],
        ] {
            let back = xyb_to_linear_srgb(linear_srgb_to_xyb(rgb));
            for (a, b) in rgb.into_iter().zip(back) {
                assert!(
                    (a - b).abs() < 1e-3 * a.abs().max(1.0),
                    "round trip {rgb:?} -> {back:?}"
                );
            }
        }
    }

    #[test]
    fn planar_matches_scalar() {
        let source = [[0.0f32, 0.25, 1.0], [0.5, 0.5, 0.5], [1.0, 0.75, 0.0]];
        let expected: Vec<[f32; 3]> = source.into_iter().map(linear_srgb_to_xyb).collect();

        let mut r: Vec<f32> = source.iter().map(|px| px[0]).collect();
        let mut g: Vec<f32> = source.iter().map(|px| px[1]).collect();
        let mut b: Vec<f32> = source.iter().map(|px| px[2]).collect();

        linear_srgb_to_xyb_planes(&mut r, &mut g, &mut b);
        let planar = r.iter().zip(&g).zip(&b).map(|((x, y), z)| [*x, *y, *z]);
        for (got, want) in planar.zip(&expected) {
            assert_eq!(got, *want, "planar must match the scalar path exactly");
        }

        xyb_to_linear_srgb_planes(&mut r, &mut g, &mut b);
        let back = r.iter().zip(&g).zip(&b).map(|((x, y), z)| [*x, *y, *z]);
        for (got, want) in back.zip(source) {
            for (a, e) in got.into_iter().zip(want) {
                assert!((a - e).abs() < 1e-4, "{got:?} vs {want:?}");
            }
        }
    }

    // ------------------------------------------------------------------
    // L.2.2 — the signalled entry point
    // ------------------------------------------------------------------

    /// The Table L.1 defaults, in the sign the standard prints them in.
    fn default_oim() -> OpsinInverse {
        OpsinInverse::new(
            [
                11.031_567,
                -9.866_944,
                -0.164_622_98,
                -3.254_147_4,
                4.418_770_3,
                -0.164_622_98,
                -3.658_851_6,
                2.712_923_5,
                1.945_928_1,
            ],
            [-OPSIN_BIAS; 3],
            NOMINAL_INTENSITY_TARGET,
        )
    }

    /// Proves the sign convention decided at this boundary: L.2.2's printed
    /// `pow(gamma - cbrt(bias), 3) + bias` with the **negative** signalled
    /// bias is the same function as the fixed-constant path's
    /// `cube(gamma + cbrt(|bias|)) - |bias|`. If a future reader "fixes" the
    /// sign in either place, this test fails.
    #[test]
    fn signalled_defaults_match_the_fixed_constant_path() {
        let oim = default_oim();
        for xyb in [
            [0.0f32, 0.0, 0.0],
            [0.01, 0.4, 0.5],
            [-0.02, 0.2, 0.18],
            [0.0, 0.75, 0.75],
        ] {
            let a = oim.convert(xyb);
            let b = xyb_to_linear_srgb(xyb);
            for (p, q) in a.into_iter().zip(b) {
                assert!((p - q).abs() < 1e-5, "{xyb:?}: {a:?} vs {b:?}");
            }
        }
    }

    /// Proves `itscale` is applied and is the identity at the default target.
    #[test]
    fn itscale_scales_the_mixed_values() {
        assert!((default_oim().itscale() - 1.0).abs() < 1e-7);

        // At twice the nominal target the mix values halve, and the matrix is
        // linear in them, so every output halves — for XYB inputs that map to
        // a *zero* bias contribution this is exact. Use the general property
        // instead: convert with target T and with 255, and check the ratio of
        // the (linear) matrix stage. Doing that end to end needs the bias to
        // cancel, so compare the pre-matrix behaviour through a black input,
        // where Lmix == bias * itscale exactly.
        let hot = OpsinInverse::new(
            default_oim().matrix,
            default_oim().bias,
            2.0 * NOMINAL_INTENSITY_TARGET,
        );
        assert!((hot.itscale() - 0.5).abs() < 1e-7);

        let black_ref = default_oim().convert([0.0, 0.0, 0.0]);
        let black_hot = hot.convert([0.0, 0.0, 0.0]);
        for (a, b) in black_ref.into_iter().zip(black_hot) {
            assert!((a - 2.0 * b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    /// A degenerate `intensity_target` must not produce infinities.
    #[test]
    fn non_positive_intensity_target_falls_back_to_nominal() {
        for target in [0.0f32, -5.0, f32::NAN, f32::INFINITY] {
            let oim = OpsinInverse::new([1.0; 9], [-OPSIN_BIAS; 3], target);
            assert!((oim.itscale() - 1.0).abs() < 1e-7, "target {target}");
        }
    }

    /// The planar form must agree with the scalar form sample for sample.
    #[test]
    fn planar_conversion_matches_the_scalar_one() {
        let oim = default_oim();
        let source = [[0.01f32, 0.3, 0.4], [-0.01, 0.5, 0.45], [0.0, 0.0, 0.0]];
        let expected: Vec<[f32; 3]> = source.into_iter().map(|s| oim.convert(s)).collect();

        let mut x: Vec<f32> = source.iter().map(|p| p[0]).collect();
        let mut y: Vec<f32> = source.iter().map(|p| p[1]).collect();
        let mut b: Vec<f32> = source.iter().map(|p| p[2]).collect();
        oim.convert_planes(&mut x, &mut y, &mut b);

        for (i, want) in expected.into_iter().enumerate() {
            let got = [
                x.get(i).copied().unwrap_or_default(),
                y.get(i).copied().unwrap_or_default(),
                b.get(i).copied().unwrap_or_default(),
            ];
            assert_eq!(got, want, "sample {i}");
        }
    }

    /// The sRGB curve's two branches must meet, and the round numbers must
    /// come out round: 0 -> 0, 1 -> 1.
    #[test]
    fn srgb_transfer_is_continuous_and_hits_its_endpoints() {
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-6);
        let below = linear_to_srgb(0.003_130_8 - 1e-7);
        let above = linear_to_srgb(0.003_130_8 + 1e-7);
        assert!((below - above).abs() < 1e-5, "{below} vs {above}");
        // The mid-grey landmark: 0.5 encoded is about 0.2140 linear.
        assert!((linear_to_srgb(0.214_041_14) - 0.5).abs() < 1e-4);
    }

    /// The encode-side EOTF must undo the decode-side OETF exactly, including
    /// below zero and outside `[0, 1]`, or an 8-bit sRGB encode starts from
    /// the wrong linear values and every later measurement is off by a
    /// constant nobody can localise.
    #[test]
    fn the_srgb_transfer_pair_round_trips() {
        let mut worst = 0.0f32;
        for i in -200i32..=400 {
            let v = i as f32 / 200.0;
            let back = srgb_to_linear(linear_to_srgb(v));
            worst = worst.max((back - v).abs());
            assert!(
                (back - v).abs() < 1e-5 * v.abs().max(1.0),
                "linear {v} -> {} -> {back}",
                linear_to_srgb(v)
            );
        }
        assert!(worst < 1e-4, "worst sRGB round-trip error {worst}");

        // Landmarks: 0, 1 and mid-grey, from the encoded side.
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-6);
        assert!((srgb_to_linear(0.5) - 0.214_041_14).abs() < 1e-5);
        // Every 8-bit code point survives the trip back and forth.
        for code in 0..=255u16 {
            let encoded = f32::from(code) / 255.0;
            let back = linear_to_srgb(srgb_to_linear(encoded));
            assert!((back - encoded).abs() < 1e-6, "code {code}");
        }
    }

    /// The BT.709 curve must differ measurably from sRGB — if it did not,
    /// there would be no point distinguishing them, and a decoder that used
    /// the wrong one would still pass.
    #[test]
    fn rec709_is_not_the_srgb_curve() {
        assert_eq!(linear_to_rec709(0.0), 0.0);
        assert!((linear_to_rec709(1.0) - 1.0).abs() < 1e-5);
        let worst = (0..=100)
            .map(|i: u8| {
                let v = f32::from(i) / 100.0;
                (linear_to_srgb(v) - linear_to_rec709(v)).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(worst > 0.01, "the two curves differ by only {worst}");
    }

    /// Negative (out-of-gamut) samples must survive with their sign, because
    /// 18181-3 forbids clipping before the conformance comparison.
    ///
    /// Which *branch* they take is [`NEGATIVES_TAKE_THE_LINEAR_SEGMENT`];
    /// this test only pins sign preservation, strict monotonicity and the
    /// absence of clipping, which hold under either reading.
    #[test]
    fn transfer_functions_preserve_sign_and_never_clip() {
        for v in [-0.001f32, -0.25, -1.5] {
            assert!(linear_to_srgb(v) < 0.0, "{v}");
            assert!(linear_to_rec709(v) < 0.0, "{v}");
            assert!(linear_to_gamma(v, 0.45) < 0.0, "{v}");
        }
        for pair in [(-1.5f32, -0.25), (-0.25, -0.001), (-0.001, 0.0)] {
            assert!(linear_to_srgb(pair.0) < linear_to_srgb(pair.1), "{pair:?}");
            assert!(
                linear_to_rec709(pair.0) < linear_to_rec709(pair.1),
                "{pair:?}"
            );
        }
        assert!(linear_to_srgb(2.0) > 1.0);
        // A pure power law has no toe, so it stays odd whatever the flip
        // point says.
        assert!((linear_to_gamma(-0.25, 0.45) + linear_to_gamma(0.25, 0.45)).abs() < 1e-6);
    }

    /// The flip point itself, in both directions. Below zero BT.709 takes its
    /// *linear* branch while sRGB stays odd — measured, not deduced (see the
    /// experiment note). Flipping BT.709 back to odd moves `bike`'s blue
    /// channel by up to 0.25, 35x its conformance budget; flipping sRGB to the
    /// linear branch moves an out-of-gamut synthetic by over 1.0.
    #[test]
    fn negatives_take_the_branch_each_curve_was_measured_to_take() {
        assert_eq!(NEGATIVES_TAKE_THE_LINEAR_SEGMENT, [false, true]);
        for v in [-0.001f32, -0.13, -0.25, -1.5] {
            assert!((linear_to_rec709(v) - 4.5 * v).abs() < 1e-6, "709 {v}");
            assert!(
                (linear_to_srgb(v) + linear_to_srgb(-v)).abs() < 1e-6,
                "sRGB {v}"
            );
        }
        // -0.13 is where the two readings are furthest apart in practice.
        assert!((linear_to_rec709(-0.13) + 0.585).abs() < 1e-3);
        assert!((linear_to_srgb(-0.13) + 0.396).abs() < 1e-3);
    }

    /// A custom (non-default) matrix must actually be used: swapping two rows
    /// of the identity has to swap the corresponding outputs.
    #[test]
    fn the_signalled_matrix_is_the_one_applied() {
        // Identity matrix, zero bias, nominal target: R/G/B are Lmix/Mmix/Smix
        // and hence Y+X, Y-X, B exactly.
        let id = OpsinInverse::new(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0; 3],
            NOMINAL_INTENSITY_TARGET,
        );
        // The gamma stage still cubes: Lmix = (Y+X)^3, Mmix = (Y-X)^3,
        // Smix = B^3.
        let got = id.convert([0.25, 0.75, -0.5]);
        assert!((got[0] - 1.0).abs() < 1e-6, "{got:?}");
        assert!((got[1] - 0.125).abs() < 1e-6, "{got:?}");
        assert!((got[2] + 0.125).abs() < 1e-6, "{got:?}");

        // Swap rows 0 and 1: the outputs must swap.
        let swapped = OpsinInverse::new(
            [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0; 3],
            NOMINAL_INTENSITY_TARGET,
        );
        let got2 = swapped.convert([0.25, 0.75, -0.5]);
        assert!((got2[0] - 0.125).abs() < 1e-6, "{got2:?}");
        assert!((got2[1] - 1.0).abs() < 1e-6, "{got2:?}");
    }

    #[test]
    fn negative_cone_absorbances_clamp_smoothly_without_cbrt_singularity() {
        let mut prev_y = f32::NEG_INFINITY;
        for step in -50i32..=50 {
            let v = step as f32 * 0.001;
            let [x, y, b] = linear_srgb_to_xyb([v, v, v]);
            assert!(x.abs() < 1e-6, "neutral {v} produced X = {x}");
            if step <= 0 {
                assert!(y.abs() < 1e-6, "clamped negative {v} produced Y = {y}");
                assert!(b.abs() < 1e-6, "clamped negative {v} produced B = {b}");
            } else {
                assert!(y >= prev_y, "Y decreased at {v}: {prev_y} -> {y}");
            }
            prev_y = y;
        }
    }

    #[test]
    fn fast_srgb_and_rec709_match_reference_and_slices_are_bit_identical() {
        let mut samples = Vec::new();
        for i in -500i32..=2500 {
            #[allow(clippy::cast_precision_loss)]
            let v = i as f32 / 1000.0;
            samples.push(v);
        }
        samples.extend_from_slice(&[
            -0.0,
            0.0,
            1e-6,
            0.003_130_7,
            0.003_130_8,
            0.003_130_9,
            0.017_999,
            0.018,
            0.018_001,
            10.0,
            -10.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);

        let mut srgb_slice = samples.clone();
        linear_to_srgb_slice(&mut srgb_slice);
        let mut rec709_slice = samples.clone();
        linear_to_rec709_slice(&mut rec709_slice);

        let mut max_srgb_err = 0.0f32;
        let mut max_709_err = 0.0f32;
        for (i, &v) in samples.iter().enumerate() {
            let fs = linear_to_srgb_fast(v);
            let f7 = linear_to_rec709_fast(v);
            let ss = srgb_slice.get(i).copied().unwrap_or(0.0);
            let s7 = rec709_slice.get(i).copied().unwrap_or(0.0);
            if v.is_nan() {
                assert!(fs.is_nan() && ss.is_nan(), "srgb NaN at {i}");
                assert!(f7.is_nan() && s7.is_nan(), "709 NaN at {i}");
            } else {
                assert_eq!(fs.to_bits(), ss.to_bits(), "srgb slice vs scalar at {v}");
                assert_eq!(f7.to_bits(), s7.to_bits(), "709 slice vs scalar at {v}");
                if v.is_finite() {
                    let ref_s = linear_to_srgb(v);
                    let ref_7 = linear_to_rec709(v);
                    let es = (fs - ref_s).abs();
                    let e7 = (f7 - ref_7).abs();
                    max_srgb_err = max_srgb_err.max(es);
                    max_709_err = max_709_err.max(e7);
                }
            }
        }
        assert!(max_srgb_err < 1e-5, "max srgb error {max_srgb_err}");
        assert!(max_709_err < 1e-5, "max rec709 error {max_709_err}");
    }

    #[test]
    fn linear_to_srgb_u8_matches_exact_thresholds_and_is_monotonic() {
        assert_eq!(linear_to_srgb_u8(-1.0), 0);
        assert_eq!(linear_to_srgb_u8(-0.0), 0);
        assert_eq!(linear_to_srgb_u8(0.0), 0);
        assert_eq!(linear_to_srgb_u8(f32::NAN), 0);
        assert_eq!(linear_to_srgb_u8(1.0), 255);
        assert_eq!(linear_to_srgb_u8(2.5), 255);

        let table = srgb_u8_table();
        // Verify exact step transitions at every midpoint threshold.
        for q in 0..255usize {
            let t = table.thresholds.get(q).copied().unwrap_or(0.0);
            let below = f32::from_bits(t.to_bits() - 1);
            let above = f32::from_bits(t.to_bits() + 1);
            #[allow(clippy::cast_possible_truncation)]
            let q_u8 = q as u8;
            assert_eq!(linear_to_srgb_u8(below), q_u8, "just below threshold {q}");
            assert_eq!(linear_to_srgb_u8(t), q_u8 + 1, "at threshold {q}");
            assert_eq!(
                linear_to_srgb_u8(above),
                q_u8 + 1,
                "just above threshold {q}"
            );
        }

        // Dense sweep: monotonicity + agreement with reference `linear_to_srgb`.
        let n = 65_536usize;
        let linear: Vec<f32> = (0..=n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let v = i as f32 / n as f32;
                v
            })
            .collect();
        let mut out = vec![0u8; linear.len()];
        linear_to_srgb_u8_slice(&linear, &mut out);
        let mut prev = 0u8;
        for (&v, &got) in linear.iter().zip(out.iter()) {
            assert!(got >= prev, "non-monotonic at {v}: {prev} -> {got}");
            prev = got;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ref_u8 = (linear_to_srgb(v).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            assert_eq!(got, ref_u8, "mismatch at linear {v}");
        }
    }

    #[test]
    fn pq_and_hlg_landmarks_and_round_trips() {
        // PQ endpoints and ITU-R BT.2100 landmarks (100 nits ~ 0.5081, 1000 nits ~ 0.7518).
        assert_eq!(pq_eotf(0.0), 0.0);
        assert_eq!(pq_eotf(-0.1), 0.0);
        assert_eq!(pq_eotf(1.0), 1.0);
        assert_eq!(pq_eotf(1.5), 1.0);
        assert_eq!(pq_oetf(0.0), 0.0);
        assert_eq!(pq_oetf(-0.1), 0.0);
        assert!((pq_oetf(1.0) - 1.0).abs() < 1e-6);
        assert!((pq_oetf_nits(100.0) - 0.508_078_4).abs() < 1e-4);
        assert!((pq_oetf_nits(1000.0) - 0.751_827).abs() < 1e-4);
        assert!((pq_eotf_nits(pq_oetf_nits(100.0)) - 100.0).abs() < 1e-3);

        for i in 0..=200u32 {
            #[allow(clippy::cast_precision_loss)]
            let v = i as f32 / 200.0;
            let lin = pq_eotf(v);
            let back = pq_oetf(lin);
            assert!(
                (back - v).abs() < 1e-5,
                "PQ EOTF->OETF {v} -> {lin} -> {back}"
            );
        }

        // HLG endpoints, continuity at 1/12 <-> 0.5, and round-trip.
        assert_eq!(hlg_oetf(0.0), 0.0);
        assert_eq!(hlg_oetf(-0.5), 0.0);
        assert!((hlg_oetf(1.0 / 12.0) - 0.5).abs() < 1e-6);
        assert!((hlg_oetf(1.0) - 1.0).abs() < 1e-6);
        assert_eq!(hlg_inverse_oetf(0.0), 0.0);
        assert!((hlg_inverse_oetf(0.5) - 1.0 / 12.0).abs() < 1e-6);
        assert!((hlg_inverse_oetf(1.0) - 1.0).abs() < 1e-6);

        for i in 0..=200u32 {
            #[allow(clippy::cast_precision_loss)]
            let e = i as f32 / 200.0;
            let sig = hlg_oetf(e);
            let back = hlg_inverse_oetf(sig);
            assert!(
                (back - e).abs() < 1e-5,
                "HLG OETF->inv {e} -> {sig} -> {back}"
            );
        }

        // HLG OOTF: gamma == 1.2 at 1000 nits, white stays white, black stays black.
        assert!((hlg_system_gamma(1000.0) - 1.2).abs() < 1e-6);
        assert!(hlg_system_gamma(2000.0) > 1.2);
        assert!(hlg_system_gamma(500.0) < 1.2);
        assert_eq!(hlg_ootf_rgb(0.0, 0.0, 0.0, 1000.0), [0.0, 0.0, 0.0]);
        let white = hlg_ootf_rgb(1.0, 1.0, 1.0, 1000.0);
        for c in white {
            assert!((c - 1.0).abs() < 1e-6, "HLG OOTF white {white:?}");
        }
        let mid = hlg_ootf_rgb(0.5, 0.5, 0.5, 1000.0);
        let want_mid = 0.5f32.powf(1.2);
        for c in mid {
            assert!((c - want_mid).abs() < 1e-5, "HLG OOTF mid {mid:?}");
        }
    }

    #[test]
    fn gamut_matrices_invert_and_preserve_d65_white() {
        for (fwd, inv, name) in [
            (&SRGB_TO_BT2020, &BT2020_TO_SRGB, "sRGB<->BT.2020"),
            (&SRGB_TO_P3, &P3_TO_SRGB, "sRGB<->P3"),
        ] {
            // Each row sums to 1 (D65 white preservation).
            for (r, row) in fwd.iter().enumerate() {
                let sum: f32 = row.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "{name} fwd row {r} sum {sum}");
            }
            for (r, row) in inv.iter().enumerate() {
                let sum: f32 = row.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "{name} inv row {r} sum {sum}");
            }
            // Round-trip over RGB cube corners.
            for rgb in [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.25, 0.5, 0.75],
            ] {
                let mid = apply_3x3_matrix(fwd, rgb);
                let back = apply_3x3_matrix(inv, mid);
                for c in 0..3 {
                    let a = rgb.get(c).copied().unwrap_or(0.0);
                    let b = back.get(c).copied().unwrap_or(0.0);
                    assert!(
                        (a - b).abs() < 1e-5,
                        "{name} round-trip {rgb:?} -> {back:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn xyb_to_srgb_u8_interleaved_matches_scalar_bitwise() {
        let mut mat = [0.0f32; 9];
        for (r, row) in OPSIN_ABSORBANCE_INVERSE_MATRIX.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if let Some(slot) = mat.get_mut(r * 3 + c) {
                    *slot = v;
                }
            }
        }
        let opsin = OpsinInverse::new(mat, [-0.003_793_073_4; 3], NOMINAL_INTENSITY_TARGET);
        let mut state = 0x1357_9bdfu32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            #[allow(clippy::cast_precision_loss)]
            let r = (state >> 8) as f32 / 16_777_216.0;
            r
        };
        let n = 8 * 512 + 5;
        let mut x: Vec<f32> = (0..n).map(|_| (next() - 0.5) * 0.16).collect();
        let mut y: Vec<f32> = (0..n).map(|_| next() * 1.15 - 0.08).collect();
        let mut b: Vec<f32> = (0..n).map(|_| next() * 1.15 - 0.08).collect();
        // Inject edge values: 0, negatives, out-of-gamut >1, NaN, +/-Inf, toe boundary.
        if let (Some(x0), Some(y0), Some(b0)) = (x.first_mut(), y.first_mut(), b.first_mut()) {
            *x0 = 0.0;
            *y0 = 0.0;
            *b0 = 0.0;
        }
        if let Some(slot) = x.get_mut(1) {
            *slot = f32::NAN;
        }
        if let Some(slot) = y.get_mut(2) {
            *slot = f32::INFINITY;
        }
        if let Some(slot) = b.get_mut(3) {
            *slot = f32::NEG_INFINITY;
        }
        if let Some(slot) = y.get_mut(4) {
            *slot = 1.5;
        }
        if let Some(slot) = b.get_mut(5) {
            *slot = -0.5;
        }
        if let (Some(y6), Some(b6)) = (y.get_mut(6), b.get_mut(6)) {
            *y6 = 0.01;
            *b6 = 0.01;
        }

        let mut fast = vec![0u8; n * 3];
        let mut scalar = vec![0u8; n * 3];
        opsin.xyb_to_srgb_u8_interleaved(&x, &y, &b, &mut fast);
        opsin.xyb_to_srgb_u8_interleaved_scalar(&x, &y, &b, &mut scalar);
        assert_eq!(fast, scalar);

        // Exhaustive check around every sRGB threshold flip point.
        let table = srgb_fast_u8_table();
        for (idx, bin) in table.bins.iter().enumerate() {
            let t = bin.thresh;
            if t.is_finite() {
                let bits = t.to_bits();
                for delta in -8i32..=8 {
                    let v = f32::from_bits(bits.wrapping_add_signed(delta));
                    let expected = linear_to_srgb_fast_u8(v);
                    if v > 0.003_130_8 && v < 1.0 {
                        let bidx = ((v.to_bits() - SRGB_U8_BASE_BITS) >> 16) as usize;
                        if bidx == idx {
                            let got = bin.q + u8::from(v >= t);
                            assert_eq!(got, expected, "bin {idx} v={v:e} ({bits:#x})");
                        }
                    }
                }
            }
        }
    }
}
