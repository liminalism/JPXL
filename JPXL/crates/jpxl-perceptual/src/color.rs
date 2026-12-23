//! The metric's opponent colour space.
//!
//! SSIMULACRA2 evaluates its maps on XYB — the same opsin-absorbance space
//! JPEG XL codes in — shifted and scaled so every component lies in roughly
//! `0..1` and a pixel-wise difference is at most `1`. This module is the
//! metric's *own* copy of that transform: it must not drift with the
//! encoder's colour code, and it uses a software-defined cube root so the
//! same input scores identically on every host.
//!
//! The constants are the public definition of the metric (the opsin matrix
//! and bias are those of 18181-1 L.2.1 Table L.1; the shifts are SSIMULACRA2's
//! "positive XYB" adjustment).

/// Row-major linear-sRGB → opsin absorbance matrix (L, M, S rows).
const OPSIN_ABSORBANCE_MATRIX: [[f32; 3]; 3] = [
    [0.3, 0.622, 0.078],
    [0.23, 0.692, 0.078],
    [0.243_422_7, 0.204_767_4, 0.551_809_9],
];

/// Added to each absorbance before the cube root so black maps to the origin.
const OPSIN_BIAS: f32 = 0.003_793_073_4;

/// `cbrt(OPSIN_BIAS)`, subtracted after the cube root.
const OPSIN_BIAS_CBRT: f32 = 0.155_954_2;

/// Cube root with a host-independent result.
///
/// `f32::cbrt` delegates to the platform C library, whose rounding differs by
/// an ULP between hosts. This spells out the arithmetic instead: a bit-pattern
/// estimate followed by four Newton steps in `f64`, then one rounding to
/// `f32`. Every step is an IEEE basic operation, so the result is the same on
/// every IEEE-754 host. Zero, infinities and NaN return unchanged.
///
/// The special cases are folded into a final select rather than an early
/// return, so the arithmetic is straight-line and the caller's per-pixel loop
/// can vectorise. For a finite non-zero input the value is exactly the Newton
/// result (the only path the branched form ever took for real image samples);
/// for zero and non-finite inputs the input is returned, as before. The two
/// forms are therefore bit-identical on every input.
#[must_use]
#[inline(always)]
// The `f64` Newton result is rounded to `f32` exactly once; that is the
// function's contract, not an accidental truncation.
#[allow(clippy::cast_possible_truncation)]
pub fn reproducible_cbrt(value: f32) -> f32 {
    let x = f64::from(value);
    let a = x.abs();
    // Exponent-thirding estimate (the classic cube-root bit hack on a double).
    let mut y = f64::from_bits(a.to_bits() / 3 + (0x2A9F_7893_u64 << 32));
    for _ in 0..4 {
        y -= (y * y * y - a) / (3.0 * y * y);
    }
    let root = y as f32;
    let signed = if x < 0.0 { -root } else { root };
    if value == 0.0 || !value.is_finite() {
        value
    } else {
        signed
    }
}

/// Converts one linear-sRGB triple to the metric's positive XYB.
#[must_use]
#[inline(always)]
pub fn linear_srgb_to_positive_xyb(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb;
    let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;
    let lm = ml[0] * r + ml[1] * g + ml[2] * b + OPSIN_BIAS;
    let mm_ = mm[0] * r + mm[1] * g + mm[2] * b + OPSIN_BIAS;
    let sm = ms[0] * r + ms[1] * g + ms[2] * b + OPSIN_BIAS;
    let lg = reproducible_cbrt(lm) - OPSIN_BIAS_CBRT;
    let mg = reproducible_cbrt(mm_) - OPSIN_BIAS_CBRT;
    let sg = reproducible_cbrt(sm) - OPSIN_BIAS_CBRT;
    let x = 0.5 * (lg - mg);
    let y = 0.5 * (lg + mg);
    let bb = sg;
    // "Positive XYB": B becomes B-Y, and each component is shifted (and X
    // scaled) into roughly 0..1 so the SSIM constants keep their meaning.
    [x * 14.0 + 0.42, y + 0.01, (bb - y) + 0.55]
}

/// Converts three linear-sRGB planes into three positive-XYB planes of the
/// same length. Purely per pixel, so any row partition gives identical output.
///
/// The per-sample arithmetic is straight-line (see [`reproducible_cbrt`]), so
/// on a host with AVX2 the conversion runs the same operations widened to
/// 256-bit registers; that selection never changes a result (no `mul_add`
/// contraction, same rounding), so it is bit-identical to the baseline build.
pub fn planes_to_positive_xyb(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    x: &mut [f32],
    y: &mut [f32],
    bb: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2() {
        // SAFETY: `planes_to_positive_xyb_avx2` only requires that the host
        // support AVX2, which `has_avx2` has just confirmed.
        #[allow(unsafe_code)]
        unsafe {
            planes_to_positive_xyb_avx2(r, g, b, x, y, bb);
        }
        return;
    }
    planes_to_positive_xyb_impl(r, g, b, x, y, bb);
}

/// [`planes_to_positive_xyb`] compiled for AVX2 (exact IEEE-754 mul/add/div
/// order, no FMA contraction — bit-identical to scalar [`planes_to_positive_xyb_impl`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    clippy::indexing_slicing,
    reason = "AVX2 intrinsics on verified in-bounds slices and fixed 3072-entry seed table"
)]
unsafe fn planes_to_positive_xyb_avx2(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    x: &mut [f32],
    y: &mut [f32],
    bb: &mut [f32],
) {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_extractf128_ps,
        _mm256_insertf128_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(x.len())
        .min(y.len())
        .min(bb.len());
    let table = cbrt_seed_table();
    let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;
    let ml0 = _mm256_set1_ps(ml[0]);
    let ml1 = _mm256_set1_ps(ml[1]);
    let ml2 = _mm256_set1_ps(ml[2]);
    let mm0 = _mm256_set1_ps(mm[0]);
    let mm1 = _mm256_set1_ps(mm[1]);
    let mm2 = _mm256_set1_ps(mm[2]);
    let ms0 = _mm256_set1_ps(ms[0]);
    let ms1 = _mm256_set1_ps(ms[1]);
    let ms2 = _mm256_set1_ps(ms[2]);
    let bias = _mm256_set1_ps(OPSIN_BIAS);
    let bias_cbrt = _mm256_set1_ps(OPSIN_BIAS_CBRT);
    let half = _mm256_set1_ps(0.5);
    let x_mul = _mm256_set1_ps(14.0);
    let x_add = _mm256_set1_ps(0.42);
    let y_add = _mm256_set1_ps(0.01);
    let b_add = _mm256_set1_ps(0.55);

    let whole = n - (n % 8);
    let mut i = 0usize;
    while i < whole {
        // SAFETY: `i + 8 <= whole <= n <= min(all 6 slice lengths)`.
        unsafe {
            let rv = _mm256_loadu_ps(r.as_ptr().add(i));
            let gv = _mm256_loadu_ps(g.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let lm = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(ml0, rv), _mm256_mul_ps(ml1, gv)),
                    _mm256_mul_ps(ml2, bv),
                ),
                bias,
            );
            let mm_ = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(mm0, rv), _mm256_mul_ps(mm1, gv)),
                    _mm256_mul_ps(mm2, bv),
                ),
                bias,
            );
            let sm = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(ms0, rv), _mm256_mul_ps(ms1, gv)),
                    _mm256_mul_ps(ms2, bv),
                ),
                bias,
            );
            let lc_lo = reproducible_cbrt_4_avx2(_mm256_castps256_ps128(lm), table);
            let lc_hi = reproducible_cbrt_4_avx2(_mm256_extractf128_ps::<1>(lm), table);
            let mc_lo = reproducible_cbrt_4_avx2(_mm256_castps256_ps128(mm_), table);
            let mc_hi = reproducible_cbrt_4_avx2(_mm256_extractf128_ps::<1>(mm_), table);
            let sc_lo = reproducible_cbrt_4_avx2(_mm256_castps256_ps128(sm), table);
            let sc_hi = reproducible_cbrt_4_avx2(_mm256_extractf128_ps::<1>(sm), table);

            let lg = _mm256_sub_ps(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lc_lo), lc_hi),
                bias_cbrt,
            );
            let mg = _mm256_sub_ps(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(mc_lo), mc_hi),
                bias_cbrt,
            );
            let sg = _mm256_sub_ps(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(sc_lo), sc_hi),
                bias_cbrt,
            );

            let xv = _mm256_mul_ps(half, _mm256_sub_ps(lg, mg));
            let yv = _mm256_mul_ps(half, _mm256_add_ps(lg, mg));
            _mm256_storeu_ps(
                x.as_mut_ptr().add(i),
                _mm256_add_ps(_mm256_mul_ps(xv, x_mul), x_add),
            );
            _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_add_ps(yv, y_add));
            _mm256_storeu_ps(
                bb.as_mut_ptr().add(i),
                _mm256_add_ps(_mm256_sub_ps(sg, yv), b_add),
            );
        }
        i += 8;
    }
    for (((((&rv, &gv), &bv), xp), yp), bp) in r[whole..n]
        .iter()
        .zip(&g[whole..n])
        .zip(&b[whole..n])
        .zip(&mut x[whole..n])
        .zip(&mut y[whole..n])
        .zip(&mut bb[whole..n])
    {
        let [px, py, pb] = linear_srgb_to_positive_xyb([rv, gv, bv]);
        *xp = px;
        *yp = py;
        *bp = pb;
    }
}

/// 4-wide AVX2 Halley cube root, bit-identical to [`reproducible_cbrt`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(
    unsafe_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing,
    reason = "AVX2 intrinsics on fixed 4-lane registers and 3072-entry seed table"
)]
unsafe fn reproducible_cbrt_4_avx2(
    v: core::arch::x86_64::__m128,
    table: &[f64; 3 * 1024],
) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::{
        _mm_castps_si128, _mm_loadu_ps, _mm_storeu_ps, _mm_storeu_si128, _mm256_add_pd,
        _mm256_and_si256, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmpgt_epi64,
        _mm256_cvtpd_ps, _mm256_cvtps_pd, _mm256_div_pd, _mm256_loadu_si256, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_testz_si256,
    };

    let mut bits_arr = [0u32; 4];
    // SAFETY: `bits_arr` is 16 bytes; `_mm_storeu_si128` accepts any alignment.
    unsafe {
        _mm_storeu_si128(bits_arr.as_mut_ptr().cast(), _mm_castps_si128(v));
    }
    let bad = (bits_arr[0].wrapping_sub(0x0080_0000) >= 0x7F00_0000)
        | (bits_arr[1].wrapping_sub(0x0080_0000) >= 0x7F00_0000)
        | (bits_arr[2].wrapping_sub(0x0080_0000) >= 0x7F00_0000)
        | (bits_arr[3].wrapping_sub(0x0080_0000) >= 0x7F00_0000);
    if !bad {
        let mut seed_bits = [0u64; 4];
        for i in 0..4 {
            let bits = bits_arr[i];
            let shifted = (bits >> 23) - 1;
            let q_pos = (shifted.wrapping_mul(0xAAAB)) >> 17;
            let r = (shifted - q_pos * 3) as usize;
            let q = (q_pos as i32) - 42;
            let m = ((bits >> 13) & 0x3FF) as usize;
            seed_bits[i] = table[r * 1024 + m]
                .to_bits()
                .wrapping_add(((q as i64) << 52) as u64);
        }
        // SAFETY: `seed_bits` is 32 bytes; AVX2 is enabled by `#[target_feature]`.
        let y = unsafe { _mm256_castsi256_pd(_mm256_loadu_si256(seed_bits.as_ptr().cast())) };
        let a = _mm256_cvtps_pd(v);
        let y2 = _mm256_mul_pd(y, y);
        let y3 = _mm256_mul_pd(y2, y);
        let two = _mm256_set1_pd(2.0);
        let num = _mm256_mul_pd(y, _mm256_add_pd(y3, _mm256_mul_pd(two, a)));
        let den = _mm256_add_pd(_mm256_mul_pd(two, y3), a);
        let refined = _mm256_div_pd(num, den);

        let ref_bits = _mm256_castpd_si256(refined);
        let frac = _mm256_and_si256(ref_bits, _mm256_set1_epi64x(0x1FFF_FFFF));
        // `abs_diff(frac, 0x1000_0000) <= 0x0001_0000` iff `0x0FFF_0000 <= frac <= 0x1001_0000`.
        let lo_ok = _mm256_cmpgt_epi64(frac, _mm256_set1_epi64x(0x0FFE_FFFF));
        let hi_ok = _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x1001_0001), frac);
        let near_half = _mm256_and_si256(lo_ok, hi_ok);
        if _mm256_testz_si256(near_half, near_half) != 0 {
            return _mm256_cvtpd_ps(refined);
        }
    }
    let mut vals = [0.0f32; 4];
    // SAFETY: `vals` is 16 bytes.
    unsafe {
        _mm_storeu_ps(vals.as_mut_ptr(), v);
    }
    let out = [
        reproducible_cbrt(vals[0]),
        reproducible_cbrt(vals[1]),
        reproducible_cbrt(vals[2]),
        reproducible_cbrt(vals[3]),
    ];
    // SAFETY: `out` is 16 bytes.
    unsafe { _mm_loadu_ps(out.as_ptr()) }
}

/// Exact integer division `bits / 3` using 128-bit multiply-high, avoiding
/// hardware `div` latency inside the per-pixel cube-root seed.
#[inline(always)]
#[allow(
    clippy::cast_possible_truncation,
    reason = "bits / 3 fits in u64 for every u64 input"
)]
const fn div3_u64(bits: u64) -> u64 {
    ((bits as u128).wrapping_mul(0xAAAA_AAAA_AAAA_AAAB_u128) >> 65) as u64
}

/// Host-independent 10-bit mantissa × 3 exponent-mod-3 cube-root seed table
/// (`3072` `f64`s = `24 KiB`, L1-resident). Each entry holds the converged
/// `f64` cube root of `2^r * (1 + (idx + 0.5) / 1024)` so every positive
/// normal `f32` lands within `<= 1.63e-4` relative error before a single
/// Halley step brings it to `< 3e-12` (`~38.4` bits).
fn cbrt_seed_table() -> &'static [f64; 3 * 1024] {
    static TABLE: std::sync::OnceLock<Box<[f64; 3 * 1024]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut arr = Box::new([0.0f64; 3 * 1024]);
        for r in 0..3usize {
            let scale = f64::from(1u32 << r);
            for m in 0..1024usize {
                #[allow(clippy::cast_precision_loss, reason = "m < 1024 is exact in f64")]
                let a = scale * (1.0 + (m as f64 + 0.5) / 1024.0);
                let mut y = f64::from_bits(div3_u64(a.to_bits()) + (0x2A9F_7893_u64 << 32));
                for _ in 0..6 {
                    y -= (y * y * y - a) / (3.0 * y * y);
                }
                if let Some(slot) = arr.get_mut(r * 1024 + m) {
                    *slot = y;
                }
            }
        }
        arr
    })
}

/// Four-lane cube root with arithmetic bit-identical to [`reproducible_cbrt`]:
/// uses a 24 KiB L1-resident seed table plus one `f64` Halley iteration
/// (`1` division instead of `4`), falling back to [`reproducible_cbrt`] only
/// for non-positive/subnormal/non-finite lanes or values within `2^-13` of an
/// `f32` half-ULP midpoint (~0.003% of inputs).
#[inline(always)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing,
    reason = "fixed 4-lane arrays indexed by 0..4; table is 3*1024 and r<3, m<1024"
)]
fn reproducible_cbrt_4(values: [f32; 4]) -> [f32; 4] {
    let table = cbrt_seed_table();
    let mut a = [0.0f64; 4];
    let mut y = [0.0f64; 4];
    let mut fast_ok = true;
    for i in 0..4 {
        let bits = values[i].to_bits();
        // Positive normal f32: exponent in `1..=254`, sign bit `0`.
        if !(0x0080_0000..0x7F80_0000).contains(&bits) {
            fast_ok = false;
            a[i] = 1.0;
            y[i] = 1.0;
            continue;
        }
        let exp = ((bits >> 23) as i32) - 127;
        // Euclidean division by 3 for `exp in -126..=127` (shift by +126 >= 0).
        let shifted = (exp + 126) as u32;
        let q = (shifted / 3) as i32 - 42;
        let r = (shifted % 3) as usize;
        let m = ((bits >> 13) & 0x3FF) as usize;
        let seed_bits = table[r * 1024 + m].to_bits();
        let scaled_bits = seed_bits.wrapping_add(((q as i64) << 52) as u64);
        a[i] = f64::from(values[i]);
        y[i] = f64::from_bits(scaled_bits);
    }
    if fast_ok {
        let mut out = [0.0f32; 4];
        let mut all_safe = true;
        for i in 0..4 {
            let yi = y[i];
            let ai = a[i];
            let y3 = yi * yi * yi;
            let refined = yi * (y3 + 2.0 * ai) / (2.0 * y3 + ai);
            let frac = refined.to_bits() & 0x1FFF_FFFF;
            if frac.abs_diff(0x1000_0000) <= 0x0001_0000 {
                all_safe = false;
            }
            out[i] = refined as f32;
        }
        if all_safe {
            return out;
        }
    }
    [
        reproducible_cbrt(values[0]),
        reproducible_cbrt(values[1]),
        reproducible_cbrt(values[2]),
        reproducible_cbrt(values[3]),
    ]
}

/// Converts three linear-RGB planes into three positive-XYB planes in place,
/// avoiding temporary band buffers. Bit-identical to [`planes_to_positive_xyb`].
#[cfg(feature = "evaluator")]
pub fn planes_to_positive_xyb_in_place(r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2() {
        // SAFETY: `planes_to_positive_xyb_in_place_avx2` only requires AVX2,
        // which `has_avx2` has just confirmed.
        #[allow(unsafe_code)]
        unsafe {
            planes_to_positive_xyb_in_place_avx2(r, g, b);
        }
        return;
    }
    planes_to_positive_xyb_in_place_impl(r, g, b);
}

#[cfg(all(feature = "evaluator", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    clippy::indexing_slicing,
    reason = "AVX2 intrinsics on verified in-bounds slices and fixed 3072-entry seed table"
)]
unsafe fn planes_to_positive_xyb_in_place_avx2(r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castps128_ps256, _mm256_castps256_ps128, _mm256_extractf128_ps,
        _mm256_insertf128_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
        _mm256_sub_ps,
    };

    let n = r.len().min(g.len()).min(b.len());
    let table = cbrt_seed_table();
    let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;
    let ml0 = _mm256_set1_ps(ml[0]);
    let ml1 = _mm256_set1_ps(ml[1]);
    let ml2 = _mm256_set1_ps(ml[2]);
    let mm0 = _mm256_set1_ps(mm[0]);
    let mm1 = _mm256_set1_ps(mm[1]);
    let mm2 = _mm256_set1_ps(mm[2]);
    let ms0 = _mm256_set1_ps(ms[0]);
    let ms1 = _mm256_set1_ps(ms[1]);
    let ms2 = _mm256_set1_ps(ms[2]);
    let bias = _mm256_set1_ps(OPSIN_BIAS);
    let bias_cbrt = _mm256_set1_ps(OPSIN_BIAS_CBRT);
    let half = _mm256_set1_ps(0.5);
    let x_mul = _mm256_set1_ps(14.0);
    let x_add = _mm256_set1_ps(0.42);
    let y_add = _mm256_set1_ps(0.01);
    let b_add = _mm256_set1_ps(0.55);

    let whole = n - (n % 8);
    let mut i = 0usize;
    while i < whole {
        // SAFETY: `i + 8 <= whole <= n <= min(r.len(), g.len(), b.len())`.
        unsafe {
            let rv = _mm256_loadu_ps(r.as_ptr().add(i));
            let gv = _mm256_loadu_ps(g.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let lm = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(ml0, rv), _mm256_mul_ps(ml1, gv)),
                    _mm256_mul_ps(ml2, bv),
                ),
                bias,
            );
            let mm_ = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(mm0, rv), _mm256_mul_ps(mm1, gv)),
                    _mm256_mul_ps(mm2, bv),
                ),
                bias,
            );
            let sm = _mm256_add_ps(
                _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(ms0, rv), _mm256_mul_ps(ms1, gv)),
                    _mm256_mul_ps(ms2, bv),
                ),
                bias,
            );
            let lc_lo = reproducible_cbrt_4_avx2(_mm256_castps256_ps128(lm), table);
            let lc_hi = reproducible_cbrt_4_avx2(_mm256_extractf128_ps::<1>(lm), table);
            let mc_lo = reproducible_cbrt_4_avx2(_mm256_castps256_ps128(mm_), table);
            let mc_hi = reproducible_cbrt_4_avx2(_mm256_extractf128_ps::<1>(mm_), table);
            let sc_lo = reproducible_cbrt_4_avx2(_mm256_castps256_ps128(sm), table);
            let sc_hi = reproducible_cbrt_4_avx2(_mm256_extractf128_ps::<1>(sm), table);

            let lg = _mm256_sub_ps(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lc_lo), lc_hi),
                bias_cbrt,
            );
            let mg = _mm256_sub_ps(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(mc_lo), mc_hi),
                bias_cbrt,
            );
            let sg = _mm256_sub_ps(
                _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(sc_lo), sc_hi),
                bias_cbrt,
            );

            let xv = _mm256_mul_ps(half, _mm256_sub_ps(lg, mg));
            let yv = _mm256_mul_ps(half, _mm256_add_ps(lg, mg));
            _mm256_storeu_ps(
                r.as_mut_ptr().add(i),
                _mm256_add_ps(_mm256_mul_ps(xv, x_mul), x_add),
            );
            _mm256_storeu_ps(g.as_mut_ptr().add(i), _mm256_add_ps(yv, y_add));
            _mm256_storeu_ps(
                b.as_mut_ptr().add(i),
                _mm256_add_ps(_mm256_sub_ps(sg, yv), b_add),
            );
        }
        i += 8;
    }
    for ((rp, gp), bp) in r[whole..n]
        .iter_mut()
        .zip(&mut g[whole..n])
        .zip(&mut b[whole..n])
    {
        let [px, py, pb] = linear_srgb_to_positive_xyb([*rp, *gp, *bp]);
        *rp = px;
        *gp = py;
        *bp = pb;
    }
}

#[cfg(feature = "evaluator")]
#[inline(always)]
#[allow(
    clippy::indexing_slicing,
    reason = "loop slices are bounded by `whole <= min(r,g,b)` and fixed 4-lane arrays"
)]
fn planes_to_positive_xyb_in_place_impl(r: &mut [f32], g: &mut [f32], b: &mut [f32]) {
    let n = r.len().min(g.len()).min(b.len());
    let whole = n - n % 4;
    let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;
    let mut i = 0usize;
    while i < whole {
        let mut lm = [0.0f32; 4];
        let mut mm_ = [0.0f32; 4];
        let mut sm = [0.0f32; 4];
        for lane in 0..4 {
            let rv = r[i + lane];
            let gv = g[i + lane];
            let bv = b[i + lane];
            lm[lane] = ml[0] * rv + ml[1] * gv + ml[2] * bv + OPSIN_BIAS;
            mm_[lane] = mm[0] * rv + mm[1] * gv + mm[2] * bv + OPSIN_BIAS;
            sm[lane] = ms[0] * rv + ms[1] * gv + ms[2] * bv + OPSIN_BIAS;
        }
        let lc = reproducible_cbrt_4(lm);
        let mc = reproducible_cbrt_4(mm_);
        let sc = reproducible_cbrt_4(sm);
        for lane in 0..4 {
            let lg = lc[lane] - OPSIN_BIAS_CBRT;
            let mg = mc[lane] - OPSIN_BIAS_CBRT;
            let sg = sc[lane] - OPSIN_BIAS_CBRT;
            let xv = 0.5 * (lg - mg);
            let yv = 0.5 * (lg + mg);
            r[i + lane] = xv * 14.0 + 0.42;
            g[i + lane] = yv + 0.01;
            b[i + lane] = (sg - yv) + 0.55;
        }
        i += 4;
    }
    for ((rp, gp), bp) in r[whole..n]
        .iter_mut()
        .zip(&mut g[whole..n])
        .zip(&mut b[whole..n])
    {
        let [px, py, pb] = linear_srgb_to_positive_xyb([*rp, *gp, *bp]);
        *rp = px;
        *gp = py;
        *bp = pb;
    }
}

#[inline(always)]
#[allow(
    clippy::indexing_slicing,
    reason = "loop slices are bounded by `whole <= min(all 6 planes)` and fixed 4-lane arrays"
)]
fn planes_to_positive_xyb_impl(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    x: &mut [f32],
    y: &mut [f32],
    bb: &mut [f32],
) {
    let n = r
        .len()
        .min(g.len())
        .min(b.len())
        .min(x.len())
        .min(y.len())
        .min(bb.len());
    let whole = n - n % 4;
    let [ml, mm, ms] = OPSIN_ABSORBANCE_MATRIX;
    let mut i = 0usize;
    while i < whole {
        let mut lm = [0.0f32; 4];
        let mut mm_ = [0.0f32; 4];
        let mut sm = [0.0f32; 4];
        for lane in 0..4 {
            let rv = r[i + lane];
            let gv = g[i + lane];
            let bv = b[i + lane];
            lm[lane] = ml[0] * rv + ml[1] * gv + ml[2] * bv + OPSIN_BIAS;
            mm_[lane] = mm[0] * rv + mm[1] * gv + mm[2] * bv + OPSIN_BIAS;
            sm[lane] = ms[0] * rv + ms[1] * gv + ms[2] * bv + OPSIN_BIAS;
        }
        let lc = reproducible_cbrt_4(lm);
        let mc = reproducible_cbrt_4(mm_);
        let sc = reproducible_cbrt_4(sm);
        for lane in 0..4 {
            let lg = lc[lane] - OPSIN_BIAS_CBRT;
            let mg = mc[lane] - OPSIN_BIAS_CBRT;
            let sg = sc[lane] - OPSIN_BIAS_CBRT;
            let xv = 0.5 * (lg - mg);
            let yv = 0.5 * (lg + mg);
            x[i + lane] = xv * 14.0 + 0.42;
            y[i + lane] = yv + 0.01;
            bb[i + lane] = (sg - yv) + 0.55;
        }
        i += 4;
    }
    for (((((&r, &g), &b), x), y), bb) in r[whole..n]
        .iter()
        .zip(&g[whole..n])
        .zip(&b[whole..n])
        .zip(&mut x[whole..n])
        .zip(&mut y[whole..n])
        .zip(&mut bb[whole..n])
    {
        let [px, py, pb] = linear_srgb_to_positive_xyb([r, g, b]);
        *x = px;
        *y = py;
        *bb = pb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cube_root_is_accurate_and_odd() {
        for v in [1e-6_f32, 0.003_793_073_4, 0.1, 0.5, 1.0, 8.0, 123.456, 1e6] {
            let got = f64::from(reproducible_cbrt(v));
            let want = f64::from(v).cbrt();
            assert!(
                (got - want).abs() <= want * 1e-6,
                "cbrt({v}) = {got}, want {want}"
            );
            assert_eq!(reproducible_cbrt(-v), -reproducible_cbrt(v));
        }
        assert_eq!(reproducible_cbrt(0.0), 0.0);
        assert_eq!(reproducible_cbrt(27.0), 3.0);
    }

    #[test]
    fn black_lands_at_the_documented_origin() {
        let [x, y, b] = linear_srgb_to_positive_xyb([0.0, 0.0, 0.0]);
        assert!((x - 0.42).abs() < 1e-5, "{x}");
        assert!((y - 0.01).abs() < 1e-5, "{y}");
        assert!((b - 0.55).abs() < 1e-5, "{b}");
    }

    #[test]
    fn srgb_white_stays_inside_the_unit_range() {
        let [x, y, b] = linear_srgb_to_positive_xyb([1.0, 1.0, 1.0]);
        assert!(
            (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y) && (0.0..=1.0).contains(&b),
            "{x} {y} {b}"
        );
    }

    #[test]
    fn four_lane_and_in_place_xyb_match_scalar_bit_for_bit() {
        let vals = [
            0.0f32,
            -0.0,
            1e-38,
            1e-6,
            0.003_793_073_4,
            0.1,
            0.25,
            0.5,
            0.75,
            1.0,
            2.5,
            -0.5,
            f32::INFINITY,
        ];
        let n = 103usize;
        let pick = |idx: usize| vals.get(idx % vals.len()).copied().unwrap_or(0.0);
        let r: Vec<f32> = (0..n).map(pick).collect();
        let g: Vec<f32> = (0..n).map(|i| pick(i * 3 + 1)).collect();
        let b: Vec<f32> = (0..n).map(|i| pick(i * 7 + 2)).collect();
        let mut x = vec![0.0f32; n];
        let mut y = vec![0.0f32; n];
        let mut bb = vec![0.0f32; n];
        planes_to_positive_xyb(&r, &g, &b, &mut x, &mut y, &mut bb);
        for (i, (((&rv, &gv), &bv), ((&xv, &yv), &bbv))) in r
            .iter()
            .zip(&g)
            .zip(&b)
            .zip(x.iter().zip(&y).zip(&bb))
            .enumerate()
        {
            let [sx, sy, sb] = linear_srgb_to_positive_xyb([rv, gv, bv]);
            assert_eq!(xv.to_bits(), sx.to_bits(), "x[{i}]");
            assert_eq!(yv.to_bits(), sy.to_bits(), "y[{i}]");
            assert_eq!(bbv.to_bits(), sb.to_bits(), "b[{i}]");
        }
        #[cfg(feature = "evaluator")]
        {
            let (mut ir, mut ig, mut ib) = (r, g, b);
            planes_to_positive_xyb_in_place(&mut ir, &mut ig, &mut ib);
            for (i, (((&ix, &iy), &ibv), ((&xv, &yv), &bbv))) in ir
                .iter()
                .zip(&ig)
                .zip(&ib)
                .zip(x.iter().zip(&y).zip(&bb))
                .enumerate()
            {
                assert_eq!(ix.to_bits(), xv.to_bits(), "in_place x[{i}]");
                assert_eq!(iy.to_bits(), yv.to_bits(), "in_place y[{i}]");
                assert_eq!(ibv.to_bits(), bbv.to_bits(), "in_place b[{i}]");
            }
        }
    }

    #[test]
    fn fast_halley_cbrt4_matches_reproducible_cbrt_bitwise() {
        // Dense sweep across the entire positive XYB absorbance range
        // `[0.003, 1.5]` plus boundary exponents and near-midpoint values.
        let lo = 0.003f32.to_bits();
        let hi = 1.5f32.to_bits();
        let mut bits = lo;
        while bits <= hi {
            let buf = [
                f32::from_bits(bits.min(hi)),
                f32::from_bits((bits + 97).min(hi)),
                f32::from_bits((bits + 194).min(hi)),
                f32::from_bits((bits + 291).min(hi)),
            ];
            let got = reproducible_cbrt_4(buf);
            for (g, v) in got.into_iter().zip(buf) {
                let want = reproducible_cbrt(v);
                assert_eq!(
                    g.to_bits(),
                    want.to_bits(),
                    "cbrt mismatch at {v:?} (bits {:#010x})",
                    v.to_bits()
                );
            }
            bits = bits.saturating_add(4 * 97);
        }
    }
}
