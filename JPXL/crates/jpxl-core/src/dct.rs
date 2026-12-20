//! Discrete cosine transforms for the VarDCT path (slice 8 of `docs/PLAN.md`).
//!
//! This module is *spec-independent* transform math: it implements the textbook
//! DCT-II (analysis / "forward") and DCT-III (synthesis / "inverse") pair for
//! the block sizes VarDCT needs, and nothing else. No bitstream concepts, no
//! quantization, no JPEG XL constants live here. Everything was derived from
//! the standard definitions below; no reference implementation was consulted.
//!
//! # Definitions
//!
//! For a length-`N` signal `x`, the forward transform computed here is
//!
//! ```text
//! X[u] = s(u) * sum_{n=0}^{N-1} x[n] * cos(pi * (2n + 1) * u / (2N))
//! s(0) = sqrt(1/N),   s(u) = sqrt(2/N) for u > 0
//! ```
//!
//! and the inverse is its transpose,
//!
//! ```text
//! x[n] = sum_{u=0}^{N-1} s(u) * X[u] * cos(pi * (2n + 1) * u / (2N)).
//! ```
//!
//! # Normalization convention: ORTHONORMAL
//!
//! The `s(u)` factors above make the transform matrix orthogonal, so that:
//!
//! * `idct(dct(x)) == x` exactly in exact arithmetic (round trip is identity,
//!   with no external `1/N`, `2/N` or `4/N` fudge factor anywhere),
//! * Parseval holds: `sum(x[n]^2) == sum(X[u]^2)`,
//! * a DC-only coefficient block decodes to a constant-valued sample block,
//! * the 2-D transform is just the 1-D transform applied to rows then columns,
//!   with no extra scaling in between.
//!
//! This convention is chosen because it is self-checking: every test in this
//! file is an identity that fails loudly if a scale factor drifts. It is
//! deliberately *not* asserted to be JPEG XL's convention.
//!
//! # Relation to the normative transform (18181-1 I.7.2) — RESOLVED
//!
//! The `[provisional]` note that used to sit here predicted that the standard's
//! transform would differ from the orthonormal one by a scalar prefactor
//! applied at the call boundary. It was read out of `latex/part1.tex` I.7.2 and
//! that prediction is correct. The normative 1-D pair for a length-`s` vector is
//!
//! ```text
//! forward (I.1):  out_k = (1/s) * (k == 0 ? 1 : sqrt(2))
//!                       * sum_{n=0}^{s-1} in_n * cos((pi*k/s) * (n + 1/2))
//! inverse (I.2):  in_k  = out_0 + sum_{n=1}^{s-1} sqrt(2) * out_n
//!                       * cos((pi*n/s) * (k + 1/2))
//! ```
//!
//! Both use the same cosine kernel as the orthonormal pair above; only the
//! per-coefficient constants differ, and they differ *uniformly*:
//!
//! * forward: `(1/s) / sqrt(1/s) == 1/sqrt(s)` at `k == 0` and
//!   `(sqrt(2)/s) / sqrt(2/s) == 1/sqrt(s)` at `k > 0`,
//! * inverse: `1 / sqrt(1/s) == sqrt(s)` at `k == 0` and
//!   `sqrt(2) / sqrt(2/s) == sqrt(s)` at `k > 0`.
//!
//! So the normative transform is `orthonormal * (1/sqrt(s))` forward and
//! `orthonormal * sqrt(s)` inverse, **per 1-D pass**. A 2-D `IDCT_2D` over an
//! `R x C` block runs two 1-D passes and therefore differs from an orthonormal
//! 2-D IDCT by `sqrt(R * C)`.
//!
//! The kernels below stay orthonormal. [`dct_1d`] and [`idct_1d`] are the
//! normative wrappers; nothing JPEG-XL-specific is baked into a kernel.
//!
//! The single load-bearing consequence, and the one the tests pin: under I.7.2
//! a DC-only coefficient block inverts to a **constant equal to the DC value**,
//! for every block size. Under the orthonormal convention it inverts to
//! `dc / sqrt(R*C)`.
//!
//! # Coefficient layout (read this before debugging a VarDCT bug)
//!
//! All 2-D buffers are **row-major**. For an `H`-row by `W`-column block,
//! sample `(row, col)` lives at index `row * W + col`, and after a forward
//! transform coefficient `(u, v)` lives at index **`u * W + v`**, where
//!
//! * `u` is the **vertical** frequency (varies down the block, index of the
//!   column-direction transform),
//! * `v` is the **horizontal** frequency (varies across a row).
//!
//! So for 8x8, coefficient `(u, v)` is at `u * 8 + v`; DC is index 0; the
//! lowest *horizontal* frequency AC coefficient is index 1; the lowest
//! *vertical* frequency AC coefficient is index 8. Transposing these two is
//! the single most common VarDCT failure mode, so the tests below pin the
//! layout explicitly rather than only checking round trips.
//!
//! # Structure
//!
//! Two implementations of the same math are kept side by side:
//!
//! * [`dct2_naive`] / [`dct3_naive`] — direct `O(N^2)` evaluation of the
//!   definitions in `f64`. This is the oracle, not the production path.
//! * `dct_ii_*` / `dct_iii_*` — a factored `O(N log N)`-ish version built from
//!   an even/odd decomposition. The fast and naive paths are cross-checked in
//!   the tests.
//!
//! The fast path is written as straight-line operations on fixed-size arrays so
//! a later SIMD pass can lift the butterflies to vectors and the DCT-IV leaves
//! to small matrix products without restructuring anything.
//!
//! # Fast-path derivation
//!
//! Split the input into sums and differences of mirrored pairs,
//! `a[n] = x[n] + x[N-1-n]`, `b[n] = x[n] - x[N-1-n]`, for `n < M`, `M = N/2`.
//! Using `cos(pi*(2(N-1-n)+1)*k/(2N)) = (-1)^k * cos(pi*(2n+1)*k/(2N))`, the
//! even-indexed outputs depend only on `a` and the odd-indexed only on `b`:
//!
//! ```text
//! X[2u]     = DCT-II_M (a)[u] / sqrt(2)
//! X[2u + 1] = DCT-IV_M (b)[u] / sqrt(2)
//! ```
//!
//! where DCT-IV is the orthonormal transform with kernel
//! `sqrt(2/M) * cos(pi * (2n+1) * (2u+1) / (4M))`. Both scale factors come out
//! to the same `1/sqrt(2)`, which is what keeps the recursion clean. The
//! inverse is the exact transpose of that network: scale, run DCT-III on the
//! even coefficients and DCT-IV (which is symmetric, hence self-transposed) on
//! the odd ones, then undo the mirrored butterfly.

// Every index in this module is derived from a locally computed loop bound over
// a buffer whose length was checked at the top of the function, so bounds checks
// here would be noise rather than a defence.
#![allow(clippy::indexing_slicing)]

use core::f32::consts::FRAC_1_SQRT_2;
use std::sync::OnceLock;

use crate::varblock::{CoeffMatrix, SampleBlock, TransformType};

// ---------------------------------------------------------------------------
// DCT-IV leaf kernels
// ---------------------------------------------------------------------------
//
// These are the leaves of the even/odd recursion. They are kept as explicit
// matrix products: at these sizes that is a handful of fused multiply-adds, it
// is trivially verifiable against the definition, and it is the shape a SIMD
// pass wants anyway. Entries are `sqrt(2/M) * cos(pi*(2n+1)*(2u+1)/(4M))`.

/// `cos(pi/8)`, the DCT-IV_2 rotation cosine.
const COS_PI_8: f32 = 0.923_879_5;
/// `sin(pi/8)`, the DCT-IV_2 rotation sine.
const SIN_PI_8: f32 = 0.382_683_43;

#[rustfmt::skip]
const DCT4_4: [[f32; 4]; 4] = [
    [0.693_519_95, 0.587_937_8, 0.392_847_48, 0.137_949_69],
    [0.587_937_8, -0.137_949_69, -0.693_519_95, -0.392_847_48],
    [0.392_847_48, -0.693_519_95, 0.137_949_69, 0.587_937_8],
    [0.137_949_69, -0.392_847_48, 0.587_937_8, -0.693_519_95],
];

#[rustfmt::skip]
const DCT4_8: [[f32; 8]; 8] = [
    [0.497_592_36, 0.478_470_18, 0.440_960_65, 0.386_505_22,
     0.317_196_64, 0.235_698_37, 0.145_142_33, 0.049_008_57],
    [0.478_470_18, 0.317_196_64, 0.049_008_57, -0.235_698_37,
     -0.440_960_65, -0.497_592_36, -0.386_505_22, -0.145_142_33],
    [0.440_960_65, 0.049_008_57, -0.386_505_22, -0.478_470_18,
     -0.145_142_33, 0.317_196_64, 0.497_592_36, 0.235_698_37],
    [0.386_505_22, -0.235_698_37, -0.478_470_18, 0.049_008_57,
     0.497_592_36, 0.145_142_33, -0.440_960_65, -0.317_196_64],
    [0.317_196_64, -0.440_960_65, -0.145_142_33, 0.497_592_36,
     -0.049_008_57, -0.478_470_18, 0.235_698_37, 0.386_505_22],
    [0.235_698_37, -0.497_592_36, 0.317_196_64, 0.145_142_33,
     -0.478_470_18, 0.386_505_22, 0.049_008_57, -0.440_960_65],
    [0.145_142_33, -0.386_505_22, 0.497_592_36, -0.440_960_65,
     0.235_698_37, 0.049_008_57, -0.317_196_64, 0.478_470_18],
    [0.049_008_57, -0.145_142_33, 0.235_698_37, -0.317_196_64,
     0.386_505_22, -0.440_960_65, 0.478_470_18, -0.497_592_36],
];

/// Orthonormal 16-point DCT-IV matrix entries
/// `sqrt(2/16) * cos(pi * (2n+1) * (2u+1) / 64)`.
#[rustfmt::skip]
const DCT4_16: [[f32; 16]; 16] = [
    [0.353_127_5, 0.349_726_7, 0.342_957_84, 0.332_886_1, 0.319_608_48, 0.303_252_86, 0.283_976_75, 0.261_965_78,
     0.237_431_95, 0.210_611_5, 0.181_762_77, 0.151_163_55, 0.119_108_55, 0.085_906_47, 0.051_877_06, 0.017_348_04],
    [0.349_726_7, 0.319_608_48, 0.261_965_78, 0.181_762_77, 0.085_906_47, -0.017_348_04, -0.119_108_55, -0.210_611_5,
     -0.283_976_75, -0.332_886_1, -0.353_127_5, -0.342_957_84, -0.303_252_86, -0.237_431_95, -0.151_163_55, -0.051_877_06],
    [0.342_957_84, 0.261_965_78, 0.119_108_55, -0.051_877_06, -0.210_611_5, -0.319_608_48, -0.353_127_5, -0.303_252_86,
     -0.181_762_77, -0.017_348_04, 0.151_163_55, 0.283_976_75, 0.349_726_7, 0.332_886_1, 0.237_431_95, 0.085_906_47],
    [0.332_886_1, 0.181_762_77, -0.051_877_06, -0.261_965_78, -0.353_127_5, -0.283_976_75, -0.085_906_47, 0.151_163_55,
     0.319_608_48, 0.342_957_84, 0.210_611_5, -0.017_348_04, -0.237_431_95, -0.349_726_7, -0.303_252_86, -0.119_108_55],
    [0.319_608_48, 0.085_906_47, -0.210_611_5, -0.353_127_5, -0.237_431_95, 0.051_877_06, 0.303_252_86, 0.332_886_1,
     0.119_108_55, -0.181_762_77, -0.349_726_7, -0.261_965_78, 0.017_348_04, 0.283_976_75, 0.342_957_84, 0.151_163_55],
    [0.303_252_86, -0.017_348_04, -0.319_608_48, -0.283_976_75, 0.051_877_06, 0.332_886_1, 0.261_965_78, -0.085_906_47,
     -0.342_957_84, -0.237_431_95, 0.119_108_55, 0.349_726_7, 0.210_611_5, -0.151_163_55, -0.353_127_5, -0.181_762_77],
    [0.283_976_75, -0.119_108_55, -0.353_127_5, -0.085_906_47, 0.303_252_86, 0.261_965_78, -0.151_163_55, -0.349_726_7,
     -0.051_877_06, 0.319_608_48, 0.237_431_95, -0.181_762_77, -0.342_957_84, -0.017_348_04, 0.332_886_1, 0.210_611_5],
    [0.261_965_78, -0.210_611_5, -0.303_252_86, 0.151_163_55, 0.332_886_1, -0.085_906_47, -0.349_726_7, 0.017_348_04,
     0.353_127_5, 0.051_877_06, -0.342_957_84, -0.119_108_55, 0.319_608_48, 0.181_762_77, -0.283_976_75, -0.237_431_95],
    [0.237_431_95, -0.283_976_75, -0.181_762_77, 0.319_608_48, 0.119_108_55, -0.342_957_84, -0.051_877_06, 0.353_127_5,
     -0.017_348_04, -0.349_726_7, 0.085_906_47, 0.332_886_1, -0.151_163_55, -0.303_252_86, 0.210_611_5, 0.261_965_78],
    [0.210_611_5, -0.332_886_1, -0.017_348_04, 0.342_957_84, -0.181_762_77, -0.237_431_95, 0.319_608_48, 0.051_877_06,
     -0.349_726_7, 0.151_163_55, 0.261_965_78, -0.303_252_86, -0.085_906_47, 0.353_127_5, -0.119_108_55, -0.283_976_75],
    [0.181_762_77, -0.353_127_5, 0.151_163_55, 0.210_611_5, -0.349_726_7, 0.119_108_55, 0.237_431_95, -0.342_957_84,
     0.085_906_47, 0.261_965_78, -0.332_886_1, 0.051_877_06, 0.283_976_75, -0.319_608_48, 0.017_348_04, 0.303_252_86],
    [0.151_163_55, -0.342_957_84, 0.283_976_75, -0.017_348_04, -0.261_965_78, 0.349_726_7, -0.181_762_77, -0.119_108_55,
     0.332_886_1, -0.303_252_86, 0.051_877_06, 0.237_431_95, -0.353_127_5, 0.210_611_5, 0.085_906_47, -0.319_608_48],
    [0.119_108_55, -0.303_252_86, 0.349_726_7, -0.237_431_95, 0.017_348_04, 0.210_611_5, -0.342_957_84, 0.319_608_48,
     -0.151_163_55, -0.085_906_47, 0.283_976_75, -0.353_127_5, 0.261_965_78, -0.051_877_06, -0.181_762_77, 0.332_886_1],
    [0.085_906_47, -0.237_431_95, 0.332_886_1, -0.349_726_7, 0.283_976_75, -0.151_163_55, -0.017_348_04, 0.181_762_77,
     -0.303_252_86, 0.353_127_5, -0.319_608_48, 0.210_611_5, -0.051_877_06, -0.119_108_55, 0.261_965_78, -0.342_957_84],
    [0.051_877_06, -0.151_163_55, 0.237_431_95, -0.303_252_86, 0.342_957_84, -0.353_127_5, 0.332_886_1, -0.283_976_75,
     0.210_611_5, -0.119_108_55, 0.017_348_04, 0.085_906_47, -0.181_762_77, 0.261_965_78, -0.319_608_48, 0.349_726_7],
    [0.017_348_04, -0.051_877_06, 0.085_906_47, -0.119_108_55, 0.151_163_55, -0.181_762_77, 0.210_611_5, -0.237_431_95,
     0.261_965_78, -0.283_976_75, 0.303_252_86, -0.319_608_48, 0.332_886_1, -0.342_957_84, 0.349_726_7, -0.353_127_5],
];

// ---------------------------------------------------------------------------
// Lanes: one implementation of every kernel, for one value or several columns
// ---------------------------------------------------------------------------
//
// Each 1-D kernel below is written once, generically over a `Lane` (the
// crate's `simd::F32Vec`): either a single `f32`, or (with the `simd`
// feature) a `wide` or AVX2 vector holding one value from each of several
// adjacent columns. The kernel body performs exactly the
// same sequence of IEEE-754 additions, subtractions and multiplications on
// every lane that it performs on a scalar — no fused multiply-add, no
// reassociation — so a vector lane and the scalar path produce bit-identical
// results. That property is what lets the encoder and decoder run the same
// transform through either build without changing a single output byte, and
// `tests::lanes_match_scalar` pins it.

/// One value, or one value per column: the element type the kernels run on.
/// This is [`crate::simd::F32Vec`]; the kernels use only its `splat`, `load`,
/// `store` and arithmetic, and inherit its bit-identity contract.
use crate::simd::F32Vec as Lane;

/// Orthonormal 2-point DCT-IV, in place. A single Givens rotation.
#[inline(always)]
fn dct_iv_2<L: Lane>(v: &mut [L; 2]) {
    let (x0, x1) = (v[0], v[1]);
    v[0] = L::splat(COS_PI_8) * x0 + L::splat(SIN_PI_8) * x1;
    v[1] = L::splat(SIN_PI_8) * x0 - L::splat(COS_PI_8) * x1;
}

/// Orthonormal 4-point DCT-IV, in place.
#[inline(always)]
fn dct_iv_4<L: Lane>(v: &mut [L; 4]) {
    let x = *v;
    for (out, row) in v.iter_mut().zip(DCT4_4.iter()) {
        let mut acc = L::splat(0.0);
        for (c, xn) in row.iter().zip(x.iter()) {
            acc = acc + L::splat(*c) * *xn;
        }
        *out = acc;
    }
}

/// Orthonormal 8-point DCT-IV, in place.
#[inline(always)]
fn dct_iv_8<L: Lane>(v: &mut [L; 8]) {
    let x = *v;
    for (out, row) in v.iter_mut().zip(DCT4_8.iter()) {
        let mut acc = L::splat(0.0);
        for (c, xn) in row.iter().zip(x.iter()) {
            acc = acc + L::splat(*c) * *xn;
        }
        *out = acc;
    }
}

/// Orthonormal 16-point DCT-IV, in place.
#[inline(always)]
fn dct_iv_16<L: Lane>(v: &mut [L; 16]) {
    let x = *v;
    for (out, row) in v.iter_mut().zip(DCT4_16.iter()) {
        let mut acc = L::splat(0.0);
        for (c, xn) in row.iter().zip(x.iter()) {
            acc = acc + L::splat(*c) * *xn;
        }
        *out = acc;
    }
}

/// Cached Givens-rotation tables `[cos(pi*(2n+1)/(4M)), sin(pi*(2n+1)/(4M))]`
/// for factored orthonormal DCT-IV of lengths 32, 64 and 128 (`n in 0..M/2`).
///
/// Computed in `f64` and rounded once to `f32`, the same determinism contract
/// as [`FOLD_WEIGHTS`].
static DCT4_ROTATIONS: [OnceLock<Vec<[f32; 2]>>; 3] = [const { OnceLock::new() }; 3];

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn dct_iv_rotations(m: usize) -> &'static [[f32; 2]] {
    let slot = match m {
        32 => 0usize,
        64 => 1,
        128 => 2,
        _ => {
            debug_assert!(false, "unsupported factored DCT-IV length {m}");
            return &[];
        }
    };
    DCT4_ROTATIONS[slot].get_or_init(|| {
        let half = m / 2;
        let denom = (4 * m) as f64;
        (0..half)
            .map(|n| {
                let angle = core::f64::consts::PI * ((2 * n + 1) as f64) / denom;
                [angle.cos() as f32, angle.sin() as f32]
            })
            .collect()
    })
}

/// Orthogonal pre-rotation stage of the factored `M`-point DCT-IV (`H = M / 2`),
/// writing into caller-provided `a` and `b` buffers so large sizes never return
/// oversized arrays by value.
///
/// Rotates each mirrored pair `(v[n], v[M-1-n])` by `phi_n = pi*(2n+1)/(4M)`
/// and folds the `(-1)^n` alternating sign into `b` so the sine component
/// reduces to a second length-`H` DCT-II. Every stage is orthogonal (condition
/// number 1), keeping `f32` error near machine epsilon through length 256.
#[inline(always)]
fn dct_iv_pre_rotate_into<L: Lane, const M: usize, const H: usize>(
    v: &[L; M],
    rotations: &[[f32; 2]],
    a: &mut [L; H],
    b: &mut [L; H],
) {
    for n in 0..H {
        let c = L::splat(rotations[n][0]);
        let s = L::splat(rotations[n][1]);
        let lo = v[n];
        let hi = v[M - 1 - n];
        a[n] = c * lo + s * hi;
        b[n] = if n % 2 == 0 {
            c * hi - s * lo
        } else {
            s * lo - c * hi
        };
    }
}

/// Orthogonal post-butterfly stage of the factored `M`-point DCT-IV (`H = M / 2`).
///
/// Combines `a = DCT-II_H(rotated_cos)` and `b = DCT-II_H(signed_rotated_sin)`
/// back into the orthonormal `M`-point DCT-IV output.
#[inline(always)]
fn dct_iv_post_butterfly<L: Lane, const M: usize, const H: usize>(
    v: &mut [L; M],
    a: &[L; H],
    b: &[L; H],
) {
    let half_sqrt = L::splat(FRAC_1_SQRT_2);
    v[0] = a[0];
    v[M - 1] = L::splat(0.0) - b[0];
    for k in 1..H {
        let ca = a[k];
        let sb = b[H - k];
        v[2 * k - 1] = (ca - sb) * half_sqrt;
        v[2 * k] = (ca + sb) * half_sqrt;
    }
}

/// In-place even/odd split of a length-`2N` array into caller buffers.
#[inline(always)]
fn split_even_odd_into<L: Lane, const N: usize>(v: &[L], even: &mut [L; N], odd: &mut [L; N]) {
    for k in 0..N {
        even[k] = v[k] + v[2 * N - 1 - k];
        odd[k] = v[k] - v[2 * N - 1 - k];
    }
}

/// In-place scaled de-interleave of a length-`2N` array into caller buffers.
#[inline(always)]
fn split_scaled_into<L: Lane, const N: usize>(v: &[L], even: &mut [L; N], odd: &mut [L; N]) {
    let s = L::splat(FRAC_1_SQRT_2);
    for k in 0..N {
        even[k] = v[2 * k] * s;
        odd[k] = v[2 * k + 1] * s;
    }
}

/// Generates non-inlined factored length-64/128/256 kernels for a concrete
/// [`Lane`] type (with optional `#[target_feature]` so AVX2 builds keep every
/// call site on native 256-bit instructions without blowing up LLVM IR).
macro_rules! define_large_dct_kernels {
    ($mod_name:ident, $lane:ty $(, #[$attr:meta])*) => {
        mod $mod_name {
            use super::*;

            $(#[$attr])*
            pub(super) fn dct_iv_32(v: &mut [$lane; 32]) {
                let mut a = [<$lane as Lane>::splat(0.0); 16];
                let mut b = [<$lane as Lane>::splat(0.0); 16];
                dct_iv_pre_rotate_into::<$lane, 32, 16>(v, dct_iv_rotations(32), &mut a, &mut b);
                dct_ii_16_lanes(&mut a);
                dct_ii_16_lanes(&mut b);
                dct_iv_post_butterfly::<$lane, 32, 16>(v, &a, &b);
            }

            $(#[$attr])*
            pub(super) fn dct_ii_64(v: &mut [$lane; 64]) {
                let mut even = [<$lane as Lane>::splat(0.0); 32];
                let mut odd = [<$lane as Lane>::splat(0.0); 32];
                split_even_odd_into::<$lane, 32>(v, &mut even, &mut odd);
                dct_ii_32_lanes(&mut even);
                dct_iv_32(&mut odd);
                merge_scaled(v, &even, &odd);
            }

            $(#[$attr])*
            pub(super) fn dct_iii_64(v: &mut [$lane; 64]) {
                let mut even = [<$lane as Lane>::splat(0.0); 32];
                let mut odd = [<$lane as Lane>::splat(0.0); 32];
                split_scaled_into::<$lane, 32>(v, &mut even, &mut odd);
                dct_iii_32_lanes(&mut even);
                dct_iv_32(&mut odd);
                merge_even_odd(v, &even, &odd);
            }

            $(#[$attr])*
            pub(super) fn dct_iv_64(v: &mut [$lane; 64]) {
                let mut a = [<$lane as Lane>::splat(0.0); 32];
                let mut b = [<$lane as Lane>::splat(0.0); 32];
                dct_iv_pre_rotate_into::<$lane, 64, 32>(v, dct_iv_rotations(64), &mut a, &mut b);
                dct_ii_32_lanes(&mut a);
                dct_ii_32_lanes(&mut b);
                dct_iv_post_butterfly::<$lane, 64, 32>(v, &a, &b);
            }

            $(#[$attr])*
            pub(super) fn dct_ii_128(v: &mut [$lane; 128]) {
                let mut even = [<$lane as Lane>::splat(0.0); 64];
                let mut odd = [<$lane as Lane>::splat(0.0); 64];
                split_even_odd_into::<$lane, 64>(v, &mut even, &mut odd);
                dct_ii_64(&mut even);
                dct_iv_64(&mut odd);
                merge_scaled(v, &even, &odd);
            }

            $(#[$attr])*
            pub(super) fn dct_iii_128(v: &mut [$lane; 128]) {
                let mut even = [<$lane as Lane>::splat(0.0); 64];
                let mut odd = [<$lane as Lane>::splat(0.0); 64];
                split_scaled_into::<$lane, 64>(v, &mut even, &mut odd);
                dct_iii_64(&mut even);
                dct_iv_64(&mut odd);
                merge_even_odd(v, &even, &odd);
            }

            $(#[$attr])*
            pub(super) fn dct_iv_128(v: &mut [$lane; 128]) {
                let mut a = [<$lane as Lane>::splat(0.0); 64];
                let mut b = [<$lane as Lane>::splat(0.0); 64];
                dct_iv_pre_rotate_into::<$lane, 128, 64>(v, dct_iv_rotations(128), &mut a, &mut b);
                dct_ii_64(&mut a);
                dct_ii_64(&mut b);
                dct_iv_post_butterfly::<$lane, 128, 64>(v, &a, &b);
            }

            $(#[$attr])*
            pub(super) fn dct_ii_256(v: &mut [$lane; 256]) {
                let mut even = [<$lane as Lane>::splat(0.0); 128];
                let mut odd = [<$lane as Lane>::splat(0.0); 128];
                split_even_odd_into::<$lane, 128>(v, &mut even, &mut odd);
                dct_ii_128(&mut even);
                dct_iv_128(&mut odd);
                merge_scaled(v, &even, &odd);
            }

            $(#[$attr])*
            pub(super) fn dct_iii_256(v: &mut [$lane; 256]) {
                let mut even = [<$lane as Lane>::splat(0.0); 128];
                let mut odd = [<$lane as Lane>::splat(0.0); 128];
                split_scaled_into::<$lane, 128>(v, &mut even, &mut odd);
                dct_iii_128(&mut even);
                dct_iv_128(&mut odd);
                merge_even_odd(v, &even, &odd);
            }

            #[allow(clippy::cast_precision_loss)]
            $(#[$attr])*
            pub(super) fn column_pass_large(m: &mut [f32], rows: usize, cols: usize, forward: bool) {
                let factor = if forward {
                    1.0 / (rows as f32).sqrt()
                } else {
                    (rows as f32).sqrt()
                };
                let scale = <$lane as Lane>::splat(factor);
                macro_rules! run_large {
                    ($n:literal, $fwd:ident, $inv:ident) => {{
                        for c in (0..cols).step_by(<$lane as Lane>::LANES) {
                            let mut col = [<$lane as Lane>::splat(0.0); $n];
                            for (r, slot) in col.iter_mut().enumerate() {
                                *slot = <$lane as Lane>::load(&m[r * cols + c..]);
                            }
                            if forward {
                                $fwd(&mut col);
                            } else {
                                $inv(&mut col);
                            }
                            for (r, slot) in col.iter().enumerate() {
                                (*slot * scale).store(&mut m[r * cols + c..]);
                            }
                        }
                    }};
                }
                match rows {
                    64 => run_large!(64, dct_ii_64, dct_iii_64),
                    128 => run_large!(128, dct_ii_128, dct_iii_128),
                    256 => run_large!(256, dct_ii_256, dct_iii_256),
                    n => debug_assert!(false, "unsupported large DCT length {n}"),
                }
            }

            #[allow(clippy::cast_precision_loss)]
            $(#[$attr])*
            pub(super) fn half_column_pass_large(m: &mut [f32], rows: usize, cols: usize) {
                let half = rows / 2;
                let weights = fold_weights(rows);
                let scale = <$lane as Lane>::splat((half as f32).sqrt());
                macro_rules! run_half_large {
                    ($h:literal, $inv:ident) => {{
                        for c in (0..cols).step_by(<$lane as Lane>::LANES) {
                            let mut col = [<$lane as Lane>::splat(0.0); $h];
                            col[0] = <$lane as Lane>::load(&m[c..]);
                            for (j, slot) in col.iter_mut().enumerate().skip(1) {
                                let low = <$lane as Lane>::load(&m[j * cols + c..]);
                                let high = <$lane as Lane>::load(&m[(rows - j) * cols + c..]);
                                *slot = <$lane as Lane>::splat(weights[j][0]) * low
                                    - <$lane as Lane>::splat(weights[j][1]) * high;
                            }
                            $inv(&mut col);
                            for (r, slot) in col.iter().enumerate() {
                                (*slot * scale).store(&mut m[r * cols + c..]);
                            }
                        }
                    }};
                }
                match half {
                    64 => run_half_large!(64, dct_iii_64),
                    128 => run_half_large!(128, dct_iii_128),
                    n => debug_assert!(false, "unsupported large half IDCT length {n}"),
                }
            }
        }
    };
}

define_large_dct_kernels!(large_scalar, f32);
#[cfg(feature = "simd")]
define_large_dct_kernels!(large_f32x4, wide::f32x4);
#[cfg(feature = "simd")]
define_large_dct_kernels!(large_f32x8, wide::f32x8);
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
define_large_dct_kernels!(
    large_avx2,
    crate::simd::avx2::F32x8,
    #[target_feature(enable = "avx2")]
);

// ---------------------------------------------------------------------------
// 1-D fast kernels
// ---------------------------------------------------------------------------

/// Orthonormal 2-point DCT-II (also its own DCT-III), in place.
#[inline(always)]
fn dct_ii_2<L: Lane>(v: &mut [L; 2]) {
    let (x0, x1) = (v[0], v[1]);
    v[0] = (x0 + x1) * L::splat(FRAC_1_SQRT_2);
    v[1] = (x0 - x1) * L::splat(FRAC_1_SQRT_2);
}

/// Orthonormal 4-point DCT-II, in place.
#[inline(always)]
fn dct_ii_4<L: Lane>(v: &mut [L; 4]) {
    let mut even = [v[0] + v[3], v[1] + v[2]];
    let mut odd = [v[0] - v[3], v[1] - v[2]];
    dct_ii_2(&mut even);
    dct_iv_2(&mut odd);
    v[0] = even[0] * L::splat(FRAC_1_SQRT_2);
    v[1] = odd[0] * L::splat(FRAC_1_SQRT_2);
    v[2] = even[1] * L::splat(FRAC_1_SQRT_2);
    v[3] = odd[1] * L::splat(FRAC_1_SQRT_2);
}

/// Orthonormal 4-point DCT-III, in place. Transpose of [`dct_ii_4`].
#[inline(always)]
fn dct_iii_4<L: Lane>(v: &mut [L; 4]) {
    let mut even = [
        v[0] * L::splat(FRAC_1_SQRT_2),
        v[2] * L::splat(FRAC_1_SQRT_2),
    ];
    let mut odd = [
        v[1] * L::splat(FRAC_1_SQRT_2),
        v[3] * L::splat(FRAC_1_SQRT_2),
    ];
    dct_ii_2(&mut even);
    dct_iv_2(&mut odd);
    v[0] = even[0] + odd[0];
    v[3] = even[0] - odd[0];
    v[1] = even[1] + odd[1];
    v[2] = even[1] - odd[1];
}

/// Even/odd split of a length-`2N` vector: `even[k] = v[k] + v[2N-1-k]`,
/// `odd[k] = v[k] - v[2N-1-k]`. The first half of every DCT-II butterfly.
#[inline(always)]
fn split_even_odd<L: Lane, const N: usize>(v: &[L]) -> ([L; N], [L; N]) {
    let mut even = [L::splat(0.0); N];
    let mut odd = [L::splat(0.0); N];
    for k in 0..N {
        even[k] = v[k] + v[2 * N - 1 - k];
        odd[k] = v[k] - v[2 * N - 1 - k];
    }
    (even, odd)
}

/// Interleaves the scaled even and odd halves back into `v`: the second half
/// of every DCT-II butterfly.
#[inline(always)]
fn merge_scaled<L: Lane, const N: usize>(v: &mut [L], even: &[L; N], odd: &[L; N]) {
    for k in 0..N {
        v[2 * k] = even[k] * L::splat(FRAC_1_SQRT_2);
        v[2 * k + 1] = odd[k] * L::splat(FRAC_1_SQRT_2);
    }
}

/// De-interleaves and scales `v` into even and odd halves: the first half of
/// every DCT-III butterfly (the transpose of [`merge_scaled`]).
#[inline(always)]
fn split_scaled<L: Lane, const N: usize>(v: &[L]) -> ([L; N], [L; N]) {
    let mut even = [L::splat(0.0); N];
    let mut odd = [L::splat(0.0); N];
    for k in 0..N {
        even[k] = v[2 * k] * L::splat(FRAC_1_SQRT_2);
        odd[k] = v[2 * k + 1] * L::splat(FRAC_1_SQRT_2);
    }
    (even, odd)
}

/// Undoes the mirrored butterfly: `v[k] = even[k] + odd[k]`,
/// `v[2N-1-k] = even[k] - odd[k]`. The second half of every DCT-III.
#[inline(always)]
fn merge_even_odd<L: Lane, const N: usize>(v: &mut [L], even: &[L; N], odd: &[L; N]) {
    for k in 0..N {
        v[k] = even[k] + odd[k];
        v[2 * N - 1 - k] = even[k] - odd[k];
    }
}

/// Orthonormal 8-point DCT-II (forward transform), in place, on lanes.
#[inline(always)]
fn dct_ii_8_lanes<L: Lane>(v: &mut [L; 8]) {
    let (mut even, mut odd) = split_even_odd::<L, 4>(v);
    dct_ii_4(&mut even);
    dct_iv_4(&mut odd);
    merge_scaled(v, &even, &odd);
}

/// Orthonormal 8-point DCT-III (inverse transform), in place, on lanes.
#[inline(always)]
fn dct_iii_8_lanes<L: Lane>(v: &mut [L; 8]) {
    let (mut even, mut odd) = split_scaled::<L, 4>(v);
    dct_iii_4(&mut even);
    dct_iv_4(&mut odd);
    merge_even_odd(v, &even, &odd);
}

/// Orthonormal 16-point DCT-II (forward transform), in place, on lanes.
#[inline(always)]
fn dct_ii_16_lanes<L: Lane>(v: &mut [L; 16]) {
    let (mut even, mut odd) = split_even_odd::<L, 8>(v);
    dct_ii_8_lanes(&mut even);
    dct_iv_8(&mut odd);
    merge_scaled(v, &even, &odd);
}

/// Orthonormal 16-point DCT-III (inverse transform), in place, on lanes.
#[inline(always)]
fn dct_iii_16_lanes<L: Lane>(v: &mut [L; 16]) {
    let (mut even, mut odd) = split_scaled::<L, 8>(v);
    dct_iii_8_lanes(&mut even);
    dct_iv_8(&mut odd);
    merge_even_odd(v, &even, &odd);
}

/// Orthonormal 32-point DCT-II (forward transform), in place, on lanes.
///
/// Factored even/odd split over [`dct_ii_16_lanes`] and [`dct_iv_16`].
/// Replaces the dense matrix path for length 32 (Opt-D / flamegraph
/// `matrix_pass` hotspot).
#[inline(always)]
fn dct_ii_32_lanes<L: Lane>(v: &mut [L; 32]) {
    let (mut even, mut odd) = split_even_odd::<L, 16>(v);
    dct_ii_16_lanes(&mut even);
    dct_iv_16(&mut odd);
    merge_scaled(v, &even, &odd);
}

/// Orthonormal 32-point DCT-III (inverse transform), in place, on lanes.
#[inline(always)]
fn dct_iii_32_lanes<L: Lane>(v: &mut [L; 32]) {
    let (mut even, mut odd) = split_scaled::<L, 16>(v);
    dct_iii_16_lanes(&mut even);
    dct_iv_16(&mut odd);
    merge_even_odd(v, &even, &odd);
}

/// Orthonormal 8-point DCT-II (forward transform), in place.
///
/// Output `v[u]` is the coefficient for frequency `u`; `v[0]` is DC.
pub fn dct_ii_8(v: &mut [f32; 8]) {
    dct_ii_8_lanes(v);
}

/// Orthonormal 8-point DCT-III (inverse transform), in place.
///
/// Exact inverse of [`dct_ii_8`]: input `v[u]` is the coefficient for
/// frequency `u`, output `v[n]` is sample `n`.
pub fn dct_iii_8(v: &mut [f32; 8]) {
    dct_iii_8_lanes(v);
}

/// Orthonormal 16-point DCT-II (forward transform), in place.
pub fn dct_ii_16(v: &mut [f32; 16]) {
    dct_ii_16_lanes(v);
}

/// Orthonormal 16-point DCT-III (inverse transform), in place.
///
/// Exact inverse of [`dct_ii_16`].
pub fn dct_iii_16(v: &mut [f32; 16]) {
    dct_iii_16_lanes(v);
}

/// Orthonormal 32-point DCT-II (forward transform), in place.
pub fn dct_ii_32(v: &mut [f32; 32]) {
    dct_ii_32_lanes(v);
}

/// Orthonormal 32-point DCT-III (inverse transform), in place.
///
/// Exact inverse of [`dct_ii_32`].
pub fn dct_iii_32(v: &mut [f32; 32]) {
    dct_iii_32_lanes(v);
}

/// Orthonormal 64-point DCT-II (forward transform), in place.
pub fn dct_ii_64(v: &mut [f32; 64]) {
    large_scalar::dct_ii_64(v);
}

/// Orthonormal 64-point DCT-III (inverse transform), in place.
///
/// Exact inverse of [`dct_ii_64`].
pub fn dct_iii_64(v: &mut [f32; 64]) {
    large_scalar::dct_iii_64(v);
}

/// Orthonormal 128-point DCT-II (forward transform), in place.
pub fn dct_ii_128(v: &mut [f32; 128]) {
    large_scalar::dct_ii_128(v);
}

/// Orthonormal 128-point DCT-III (inverse transform), in place.
///
/// Exact inverse of [`dct_ii_128`].
pub fn dct_iii_128(v: &mut [f32; 128]) {
    large_scalar::dct_iii_128(v);
}

/// Orthonormal 256-point DCT-II (forward transform), in place.
pub fn dct_ii_256(v: &mut [f32; 256]) {
    large_scalar::dct_ii_256(v);
}

/// Orthonormal 256-point DCT-III (inverse transform), in place.
///
/// Exact inverse of [`dct_ii_256`].
pub fn dct_iii_256(v: &mut [f32; 256]) {
    large_scalar::dct_iii_256(v);
}

/// Longest 1-D length handled directly inside the small inlined column pass;
/// lengths 64, 128 and 256 dispatch to the dedicated factored large kernels.
const MAX_SMALL_BUTTERFLY_LENGTH: usize = 32;
/// Longest 1-D length the factored butterflies cover (every Table I.1 length).
const MAX_BUTTERFLY_LENGTH: usize = 256;

// ---------------------------------------------------------------------------
// Separable 2-D transforms
// ---------------------------------------------------------------------------

/// Applies a 1-D kernel of length `W` to every row of a row-major block.
fn transform_rows<const W: usize>(block: &mut [f32], kernel: fn(&mut [f32; W])) {
    for row in block.chunks_exact_mut(W) {
        let mut buf = [0.0f32; W];
        buf.copy_from_slice(row);
        kernel(&mut buf);
        row.copy_from_slice(&buf);
    }
}

/// Applies a 1-D kernel of length `H` to every column of a row-major block
/// that is `width` samples wide.
fn transform_cols<const H: usize>(block: &mut [f32], width: usize, kernel: fn(&mut [f32; H])) {
    for col in 0..width {
        let mut buf = [0.0f32; H];
        for (r, slot) in buf.iter_mut().enumerate() {
            *slot = block[r * width + col];
        }
        kernel(&mut buf);
        for (r, slot) in buf.iter().enumerate() {
            block[r * width + col] = *slot;
        }
    }
}

/// Forward 8x8 DCT-II, in place on a row-major block.
///
/// Input is samples in raster order (`row * 8 + col`); output is coefficients
/// with `(u, v)` at index `u * 8 + v`, `u` vertical frequency, `v` horizontal.
pub fn dct2d_8x8(block: &mut [f32; 64]) {
    transform_rows::<8>(block, dct_ii_8);
    transform_cols::<8>(block, 8, dct_ii_8);
}

/// Inverse 8x8 DCT-III, in place. Exact inverse of [`dct2d_8x8`].
pub fn idct2d_8x8(block: &mut [f32; 64]) {
    transform_cols::<8>(block, 8, dct_iii_8);
    transform_rows::<8>(block, dct_iii_8);
}

/// Forward 16x16 DCT-II, in place on a row-major block.
///
/// Coefficient `(u, v)` lands at index `u * 16 + v`.
pub fn dct2d_16x16(block: &mut [f32; 256]) {
    transform_rows::<16>(block, dct_ii_16);
    transform_cols::<16>(block, 16, dct_ii_16);
}

/// Inverse 16x16 DCT-III, in place. Exact inverse of [`dct2d_16x16`].
pub fn idct2d_16x16(block: &mut [f32; 256]) {
    transform_cols::<16>(block, 16, dct_iii_16);
    transform_rows::<16>(block, dct_iii_16);
}

/// Forward DCT-II on a block of **16 rows by 8 columns**, in place.
///
/// The buffer is row-major with a stride of 8, so sample `(row, col)` is at
/// `row * 8 + col` and coefficient `(u, v)` is at `u * 8 + v` with `u` in
/// `0..16` (vertical frequency) and `v` in `0..8` (horizontal frequency).
pub fn dct2d_16x8(block: &mut [f32; 128]) {
    transform_rows::<8>(block, dct_ii_8);
    transform_cols::<16>(block, 8, dct_ii_16);
}

/// Inverse DCT-III for a 16-row by 8-column block. Inverse of [`dct2d_16x8`].
pub fn idct2d_16x8(block: &mut [f32; 128]) {
    transform_cols::<16>(block, 8, dct_iii_16);
    transform_rows::<8>(block, dct_iii_8);
}

/// Forward DCT-II on a block of **8 rows by 16 columns**, in place.
///
/// The buffer is row-major with a stride of 16, so coefficient `(u, v)` is at
/// `u * 16 + v` with `u` in `0..8` and `v` in `0..16`.
pub fn dct2d_8x16(block: &mut [f32; 128]) {
    transform_rows::<16>(block, dct_ii_16);
    transform_cols::<8>(block, 16, dct_ii_8);
}

/// Inverse DCT-III for an 8-row by 16-column block. Inverse of [`dct2d_8x16`].
pub fn idct2d_8x16(block: &mut [f32; 128]) {
    transform_cols::<8>(block, 16, dct_iii_8);
    transform_rows::<16>(block, dct_iii_16);
}

// ---------------------------------------------------------------------------
// Generic power-of-two kernels (orthonormal), sizes 1..=256
// ---------------------------------------------------------------------------
//
// Table I.1 needs 1-D lengths 1, 2, 4, 8, 16, 32, 64, 128 and 256. Length 1 is
// reachable: I.8 runs `DCT_2D` over the `bwidth/8 x bheight/8` LF rectangle,
// which is 1 x 1 for DCT8x8 and 1 x N for the flat rectangular transforms.
//
// All power-of-two lengths from 2 through 256 run on the factored butterflies
// (using orthogonal Givens-rotation DCT-IV factorization from length 32 up),
// and every size is cross-checked against the `f64` `dct2_naive` / `dct3_naive`
// oracles in the tests.

/// Largest 1-D transform length VarDCT can ask for (DCT256x256, 18181-1 I.1).
pub const MAX_TRANSFORM_SIZE: usize = 256;

/// Is `n` a 1-D length this module can transform?
#[must_use]
pub const fn is_supported_length(n: usize) -> bool {
    n.is_power_of_two() && n <= MAX_TRANSFORM_SIZE
}

/// Runs a fixed-size kernel over a slice already known to have length `N`.
fn apply_fixed<const N: usize>(v: &mut [f32], kernel: fn(&mut [f32; N])) {
    let mut buf = [0.0f32; N];
    buf.copy_from_slice(v);
    kernel(&mut buf);
    v.copy_from_slice(&buf);
}

/// Orthonormal DCT-II over any supported length. Lengths 0 and 1 are the
/// identity; unsupported lengths leave `v` untouched.
fn dct_ii_any(v: &mut [f32]) {
    match v.len() {
        0 | 1 => {}
        2 => apply_fixed::<2>(v, dct_ii_2),
        4 => apply_fixed::<4>(v, dct_ii_4),
        8 => apply_fixed::<8>(v, dct_ii_8),
        16 => apply_fixed::<16>(v, dct_ii_16),
        32 => apply_fixed::<32>(v, dct_ii_32),
        64 => apply_fixed::<64>(v, dct_ii_64),
        128 => apply_fixed::<128>(v, dct_ii_128),
        256 => apply_fixed::<256>(v, dct_ii_256),
        n => debug_assert!(false, "unsupported DCT length {n}"),
    }
}

/// Orthonormal DCT-III over any supported length; exact inverse of
/// [`dct_ii_any`].
fn dct_iii_any(v: &mut [f32]) {
    match v.len() {
        0 | 1 => {}
        // The orthonormal 2-point DCT-II is its own inverse.
        2 => apply_fixed::<2>(v, dct_ii_2),
        4 => apply_fixed::<4>(v, dct_iii_4),
        8 => apply_fixed::<8>(v, dct_iii_8),
        16 => apply_fixed::<16>(v, dct_iii_16),
        32 => apply_fixed::<32>(v, dct_iii_32),
        64 => apply_fixed::<64>(v, dct_iii_64),
        128 => apply_fixed::<128>(v, dct_iii_128),
        256 => apply_fixed::<256>(v, dct_iii_256),
        n => debug_assert!(false, "unsupported IDCT length {n}"),
    }
}

// ---------------------------------------------------------------------------
// 18181-1 I.7.2 — the normative 1-D pair
// ---------------------------------------------------------------------------

/// The normative forward 1-D DCT of 18181-1 I.7.2, equation (I.1), in place.
///
/// This is the orthonormal DCT-II scaled by `1 / sqrt(s)`; see the module
/// documentation for the derivation. Lengths must satisfy
/// [`is_supported_length`]; anything else leaves `v` unchanged.
#[allow(clippy::cast_precision_loss)]
pub fn dct_1d(v: &mut [f32]) {
    let s = v.len();
    if !is_supported_length(s) {
        debug_assert!(false, "unsupported DCT length {s}");
        return;
    }
    dct_ii_any(v);
    let factor = 1.0 / (s as f32).sqrt();
    for slot in v.iter_mut() {
        *slot *= factor;
    }
}

/// The normative inverse 1-D DCT of 18181-1 I.7.2, equation (I.2), in place.
///
/// This is the orthonormal DCT-III scaled by `sqrt(s)`. Exact inverse of
/// [`dct_1d`].
#[allow(clippy::cast_precision_loss)]
pub fn idct_1d(v: &mut [f32]) {
    let s = v.len();
    if !is_supported_length(s) {
        debug_assert!(false, "unsupported IDCT length {s}");
        return;
    }
    dct_iii_any(v);
    let factor = (s as f32).sqrt();
    for slot in v.iter_mut() {
        *slot *= factor;
    }
}

// ---------------------------------------------------------------------------
// 18181-1 I.7.3 — the normative 2-D pair
// ---------------------------------------------------------------------------

/// Transposes a row-major `rows x cols` matrix into a `cols x rows` one.
///
/// I.7.3 calls this three times inside `IDCT_2D`; it is exported because
/// coefficient orientation is the single highest-risk convention in Annex I and
/// a shared, tested helper is cheaper than three open-coded index swaps.
#[must_use]
pub fn transpose(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    transpose_into(src, &mut dst, rows, cols);
    dst
}

/// [`transpose`] into a caller-provided buffer; the allocation-free form.
///
/// `dst[..rows * cols]` receives the `cols x rows` transpose. Buffers that are
/// too short leave `dst` untouched (in a debug build, they assert).
pub fn transpose_into(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    let n = rows * cols;
    if src.len() < n || dst.len() < n {
        debug_assert!(false, "transpose buffers are too short");
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if rows.is_multiple_of(8) && cols.is_multiple_of(8) && crate::cpu::has_avx2() {
        // SAFETY: `has_avx2()` confirmed AVX2 support, `rows` and `cols` are
        // multiples of 8, and `src.len() >= rows * cols && dst.len() >= rows * cols`.
        #[allow(unsafe_code, reason = "AVX2 8x8 tiled transpose verified by has_avx2")]
        unsafe {
            avx2::transpose_tiled_8x8(src, dst, rows, cols);
        }
        return;
    }
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

/// One small column pass (`rows <= 32`) of `DCT_2D` / `IDCT_2D`, `L::LANES`
/// columns at a time.
#[allow(clippy::cast_precision_loss)]
#[inline(always)]
fn column_pass_small_lanes<L: Lane, const FORWARD: bool>(m: &mut [f32], rows: usize, cols: usize) {
    let factor = if FORWARD {
        1.0 / (rows as f32).sqrt()
    } else {
        (rows as f32).sqrt()
    };
    let scale = L::splat(factor);
    macro_rules! run_pass {
        ($n:literal, $fwd:ident, $inv:ident) => {{
            for c in (0..cols).step_by(L::LANES) {
                let mut col = [L::splat(0.0); $n];
                for (r, slot) in col.iter_mut().enumerate() {
                    *slot = L::load(&m[r * cols + c..]);
                }
                if FORWARD {
                    $fwd(&mut col);
                } else {
                    $inv(&mut col);
                }
                for (r, slot) in col.iter().enumerate() {
                    (*slot * scale).store(&mut m[r * cols + c..]);
                }
            }
        }};
    }
    match rows {
        0 => {}
        1 => {
            for c in (0..cols).step_by(L::LANES) {
                (L::load(&m[c..]) * scale).store(&mut m[c..]);
            }
        }
        2 => run_pass!(2, dct_ii_2, dct_ii_2),
        4 => run_pass!(4, dct_ii_4, dct_iii_4),
        8 => run_pass!(8, dct_ii_8_lanes, dct_iii_8_lanes),
        16 => run_pass!(16, dct_ii_16_lanes, dct_iii_16_lanes),
        32 => run_pass!(32, dct_ii_32_lanes, dct_iii_32_lanes),
        n => debug_assert!(false, "unsupported small lane DCT length {n}"),
    }
}

/// Scalar column-by-column reference used by tests to prove lane passes match
/// the 1-D `dct_1d` / `idct_1d` path bit for bit.
#[cfg(test)]
fn column_pass_scalar(m: &mut [f32], rows: usize, cols: usize, forward: bool) {
    let mut buf = [0.0f32; MAX_TRANSFORM_SIZE];
    for c in 0..cols {
        let col = &mut buf[..rows];
        for (r, slot) in col.iter_mut().enumerate() {
            *slot = m[r * cols + c];
        }
        if forward {
            dct_1d(col);
        } else {
            idct_1d(col);
        }
        for r in 0..rows {
            m[r * cols + c] = buf[r];
        }
    }
}

/// `ColumnDCT` / `ColumnIDCT` of I.7.3: the normative 1-D transform down every
/// column of a row-major `rows x cols` matrix, in place.
///
/// Picks the widest lane type that divides `cols` across all Table I.1 lengths
/// (1 through 256).
fn column_pass(m: &mut [f32], rows: usize, cols: usize, forward: bool) {
    if rows > MAX_BUTTERFLY_LENGTH {
        debug_assert!(false, "unsupported column_pass length {rows}");
        return;
    }
    #[cfg(feature = "simd")]
    {
        if cols.is_multiple_of(8) {
            #[cfg(target_arch = "x86_64")]
            if crate::cpu::has_avx2() {
                // SAFETY: `column_pass_f32x8` only requires that the host
                // support AVX2, which `has_avx2` has just confirmed.
                #[allow(unsafe_code)]
                unsafe {
                    avx2::column_pass_f32x8(m, rows, cols, forward);
                }
                return;
            }
            if rows <= MAX_SMALL_BUTTERFLY_LENGTH {
                if forward {
                    column_pass_small_lanes::<wide::f32x8, true>(m, rows, cols);
                } else {
                    column_pass_small_lanes::<wide::f32x8, false>(m, rows, cols);
                }
            } else {
                large_f32x8::column_pass_large(m, rows, cols, forward);
            }
            return;
        }
        if cols.is_multiple_of(4) {
            if rows <= MAX_SMALL_BUTTERFLY_LENGTH {
                if forward {
                    column_pass_small_lanes::<wide::f32x4, true>(m, rows, cols);
                } else {
                    column_pass_small_lanes::<wide::f32x4, false>(m, rows, cols);
                }
            } else {
                large_f32x4::column_pass_large(m, rows, cols, forward);
            }
            return;
        }
    }
    if rows <= MAX_SMALL_BUTTERFLY_LENGTH {
        if forward {
            column_pass_small_lanes::<f32, true>(m, rows, cols);
        } else {
            column_pass_small_lanes::<f32, false>(m, rows, cols);
        }
    } else {
        large_scalar::column_pass_large(m, rows, cols, forward);
    }
}

/// The 8-lane column pass on 256-bit AVX2 registers, selected at run time by
/// [`column_pass`] through [`crate::cpu::has_avx2`].
///
/// It runs the *same* generic kernels over [`crate::simd::avx2::F32x8`] — the
/// same IEEE-754 operations on the same values in the same order — so it is
/// bit-identical to every other lane width; only the register width differs
/// (`tests::lane_widths_are_bit_identical_to_scalar` pins this on AVX2
/// hosts). The lane type's contract lives with the type; this module only
/// adds the target-feature entry point.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2 {
    /// [`super::column_pass`] over AVX2 lanes, compiled with AVX2.
    ///
    /// Safe to call only when the host supports AVX2 (see
    /// [`crate::cpu::has_avx2`]); that is the whole contract, and it is why a
    /// call site must be `unsafe`.
    #[target_feature(enable = "avx2")]
    pub(super) fn column_pass_f32x8(m: &mut [f32], rows: usize, cols: usize, forward: bool) {
        if rows <= super::MAX_SMALL_BUTTERFLY_LENGTH {
            if forward {
                column_pass_f32x8_small_fwd(m, rows, cols);
            } else {
                column_pass_f32x8_small_inv(m, rows, cols);
            }
        } else {
            super::large_avx2::column_pass_large(m, rows, cols, forward);
        }
    }

    #[target_feature(enable = "avx2")]
    fn column_pass_f32x8_small_fwd(m: &mut [f32], rows: usize, cols: usize) {
        super::column_pass_small_lanes::<crate::simd::avx2::F32x8, true>(m, rows, cols);
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_precision_loss)]
    fn column_pass_f32x8_small_inv(m: &mut [f32], rows: usize, cols: usize) {
        use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};

        use crate::simd::F32Vec;
        use crate::simd::avx2::F32x8;

        let n = rows.saturating_mul(cols);
        if m.len() < n || !cols.is_multiple_of(8) {
            super::column_pass_small_lanes::<F32x8, false>(m, rows, cols);
            return;
        }
        let scale = F32x8::splat((rows as f32).sqrt());
        let mp = m.as_mut_ptr();
        macro_rules! run_inv {
            ($n:literal, $inv:ident) => {{
                for c in (0..cols).step_by(8) {
                    let mut col = [F32x8::splat(0.0); $n];
                    // SAFETY: `m.len() >= rows * cols`, `r < rows == $n`,
                    // `c + 8 <= cols`, and AVX2 is enabled on this fn.
                    #[allow(unsafe_code, reason = "proven in-bounds AVX2 column IDCT")]
                    unsafe {
                        for (r, slot) in col.iter_mut().enumerate() {
                            *slot = F32x8(_mm256_loadu_ps(mp.add(r * cols + c)));
                        }
                    }
                    super::$inv(&mut col);
                    // SAFETY: same in-bounds contract as load above.
                    #[allow(unsafe_code, reason = "proven in-bounds AVX2 column IDCT")]
                    unsafe {
                        for (r, slot) in col.iter().enumerate() {
                            _mm256_storeu_ps(mp.add(r * cols + c), (*slot * scale).0);
                        }
                    }
                }
            }};
        }
        match rows {
            0 => {}
            1 => {
                for c in (0..cols).step_by(8) {
                    // SAFETY: `c + 8 <= cols <= m.len()`.
                    #[allow(unsafe_code, reason = "proven in-bounds AVX2 scale")]
                    unsafe {
                        let v = F32x8(_mm256_loadu_ps(mp.add(c)));
                        _mm256_storeu_ps(mp.add(c), (v * scale).0);
                    }
                }
            }
            2 => run_inv!(2, dct_ii_2),
            4 => run_inv!(4, dct_iii_4),
            8 => run_inv!(8, dct_iii_8_lanes),
            16 => run_inv!(16, dct_iii_16_lanes),
            32 => run_inv!(32, dct_iii_32_lanes),
            _ => super::column_pass_small_lanes::<F32x8, false>(m, rows, cols),
        }
    }

    /// [`super::half_column_pass`] over AVX2 lanes, compiled with AVX2.
    ///
    /// Safe to call only when the host supports AVX2 (see
    /// [`crate::cpu::has_avx2`]), exactly as [`column_pass_f32x8`].
    #[target_feature(enable = "avx2")]
    pub(super) fn half_column_pass_f32x8(m: &mut [f32], rows: usize, cols: usize) {
        if rows / 2 <= super::MAX_SMALL_BUTTERFLY_LENGTH {
            super::half_column_pass_small_lanes::<crate::simd::avx2::F32x8>(m, rows, cols);
        } else {
            super::large_avx2::half_column_pass_large(m, rows, cols);
        }
    }

    /// 8x8 tiled AVX2 transpose for `rows x cols` matrices whose dimensions
    /// are multiples of 8. Bit-identical to scalar transposition.
    #[target_feature(enable = "avx2")]
    pub(super) fn transpose_tiled_8x8(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
        use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};

        use crate::simd::avx2::F32x8;

        let n = rows.saturating_mul(cols);
        if src.len() < n || dst.len() < n || !rows.is_multiple_of(8) || !cols.is_multiple_of(8) {
            return;
        }
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        for r0 in (0..rows).step_by(8) {
            for c0 in (0..cols).step_by(8) {
                let base = r0 * cols + c0;
                // SAFETY: `r0 + 7 < rows`, `c0 + 8 <= cols`, `src.len() >= rows * cols`,
                // `dst.len() >= rows * cols`, and AVX2 is enabled on this fn.
                #[allow(unsafe_code, reason = "proven in-bounds 8x8 AVX2 transpose")]
                unsafe {
                    let mut block = [
                        F32x8(_mm256_loadu_ps(sp.add(base))),
                        F32x8(_mm256_loadu_ps(sp.add(base + cols))),
                        F32x8(_mm256_loadu_ps(sp.add(base + 2 * cols))),
                        F32x8(_mm256_loadu_ps(sp.add(base + 3 * cols))),
                        F32x8(_mm256_loadu_ps(sp.add(base + 4 * cols))),
                        F32x8(_mm256_loadu_ps(sp.add(base + 5 * cols))),
                        F32x8(_mm256_loadu_ps(sp.add(base + 6 * cols))),
                        F32x8(_mm256_loadu_ps(sp.add(base + 7 * cols))),
                    ];
                    F32x8::transpose_8x8(&mut block);
                    let dbase = c0 * rows + r0;
                    _mm256_storeu_ps(dp.add(dbase), block[0].0);
                    _mm256_storeu_ps(dp.add(dbase + rows), block[1].0);
                    _mm256_storeu_ps(dp.add(dbase + 2 * rows), block[2].0);
                    _mm256_storeu_ps(dp.add(dbase + 3 * rows), block[3].0);
                    _mm256_storeu_ps(dp.add(dbase + 4 * rows), block[4].0);
                    _mm256_storeu_ps(dp.add(dbase + 5 * rows), block[5].0);
                    _mm256_storeu_ps(dp.add(dbase + 6 * rows), block[6].0);
                    _mm256_storeu_ps(dp.add(dbase + 7 * rows), block[7].0);
                }
            }
        }
    }

    /// In-register 8x8 normative `IDCT_2D` over AVX2 lanes: loads 8 rows,
    /// runs `dct_iii_8_lanes` + `* sqrt(8)`, transposes in registers, runs
    /// `dct_iii_8_lanes` + `* sqrt(8)`, and stores directly to `out`.
    ///
    /// Executes the exact same IEEE-754 operations in the exact same order as
    /// `idct_2d_in_place` for `(8, 8)`, so every output float is bit-identical.
    #[target_feature(enable = "avx2")]
    pub(super) fn idct_8x8_into(coeffs: &[f32], out: &mut [f32]) {
        use crate::simd::F32Vec;
        use crate::simd::avx2::F32x8;

        let scale = F32x8::splat(8.0f32.sqrt());
        let mut v = [
            F32x8::load(&coeffs[0..]),
            F32x8::load(&coeffs[8..]),
            F32x8::load(&coeffs[16..]),
            F32x8::load(&coeffs[24..]),
            F32x8::load(&coeffs[32..]),
            F32x8::load(&coeffs[40..]),
            F32x8::load(&coeffs[48..]),
            F32x8::load(&coeffs[56..]),
        ];
        super::dct_iii_8_lanes(&mut v);
        for slot in &mut v {
            *slot = *slot * scale;
        }
        F32x8::transpose_8x8(&mut v);
        super::dct_iii_8_lanes(&mut v);
        for (r, slot) in v.into_iter().enumerate() {
            (slot * scale).store(&mut out[r * 8..]);
        }
    }

    /// Fused AVX2 column-IDCT + in-register 8x8 tiled transpose from `src`
    /// (`in_rows x in_cols`) directly into `dst` (`in_cols x in_rows`), for
    /// `in_rows in {8, 16, 32}` and `in_cols` a multiple of 8. Bit-identical
    /// to running `column_pass(src, in_rows, in_cols, false)` followed by
    /// `transpose_into(src, dst, in_rows, in_cols)`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn column_idct_transpose_into(
        src: &[f32],
        dst: &mut [f32],
        in_rows: usize,
        in_cols: usize,
    ) {
        use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};

        use crate::simd::F32Vec;
        use crate::simd::avx2::F32x8;

        let n = in_rows.saturating_mul(in_cols);
        if src.len() < n
            || dst.len() < n
            || !in_cols.is_multiple_of(8)
            || !matches!(in_rows, 8 | 16 | 32)
        {
            return;
        }
        let scale = F32x8::splat((in_rows as f32).sqrt());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();

        macro_rules! run_fused {
            ($nr:literal, $inv:ident) => {{
                for c0 in (0..in_cols).step_by(8) {
                    let mut col = [F32x8::splat(0.0); $nr];
                    // SAFETY: `src.len() >= in_rows * in_cols`, `r < $nr == in_rows`,
                    // `c0 + 8 <= in_cols`, and AVX2 is enabled on this fn.
                    #[allow(unsafe_code, reason = "proven in-bounds fused AVX2 column IDCT")]
                    unsafe {
                        for (r, slot) in col.iter_mut().enumerate() {
                            *slot = F32x8(_mm256_loadu_ps(sp.add(r * in_cols + c0)));
                        }
                    }
                    super::$inv(&mut col);
                    for slot in &mut col {
                        *slot = *slot * scale;
                    }
                    for r0 in (0..$nr).step_by(8) {
                        let mut blk = [
                            col[r0],
                            col[r0 + 1],
                            col[r0 + 2],
                            col[r0 + 3],
                            col[r0 + 4],
                            col[r0 + 5],
                            col[r0 + 6],
                            col[r0 + 7],
                        ];
                        F32x8::transpose_8x8(&mut blk);
                        #[allow(
                            unsafe_code,
                            reason = "proven in-bounds fused AVX2 transpose store"
                        )]
                        // SAFETY: `dst.len() >= in_cols * in_rows`, `c0 + i < in_cols`,
                        // `r0 + 8 <= in_rows`.
                        unsafe {
                            for (i, row) in blk.into_iter().enumerate() {
                                _mm256_storeu_ps(dp.add((c0 + i) * in_rows + r0), row.0);
                            }
                        }
                    }
                }
            }};
        }

        match in_rows {
            8 => run_fused!(8, dct_iii_8_lanes),
            16 => run_fused!(16, dct_iii_16_lanes),
            32 => run_fused!(32, dct_iii_32_lanes),
            _ => {}
        }
    }

    /// In-register 8x8 normative `DCT_2D` over AVX2 lanes: loads 8 rows,
    /// runs `dct_ii_8_lanes` + `* (1 / sqrt(8))`, transposes in registers,
    /// runs `dct_ii_8_lanes` + `* (1 / sqrt(8))`, and stores directly to `out`.
    ///
    /// Executes the exact same IEEE-754 operations in the exact same order as
    /// `dct_2d_in_place` for `(8, 8)`, so every output float is bit-identical.
    #[target_feature(enable = "avx2")]
    pub(super) fn dct_8x8_into(samples: &[f32], out: &mut [f32]) {
        use crate::simd::F32Vec;
        use crate::simd::avx2::F32x8;

        let scale = F32x8::splat(1.0 / 8.0f32.sqrt());
        let mut v = [
            F32x8::load(&samples[0..]),
            F32x8::load(&samples[8..]),
            F32x8::load(&samples[16..]),
            F32x8::load(&samples[24..]),
            F32x8::load(&samples[32..]),
            F32x8::load(&samples[40..]),
            F32x8::load(&samples[48..]),
            F32x8::load(&samples[56..]),
        ];
        super::dct_ii_8_lanes(&mut v);
        for slot in &mut v {
            *slot = *slot * scale;
        }
        F32x8::transpose_8x8(&mut v);
        super::dct_ii_8_lanes(&mut v);
        for (r, slot) in v.into_iter().enumerate() {
            (slot * scale).store(&mut out[r * 8..]);
        }
    }

    /// Fused AVX2 column-DCT + in-register 8x8 tiled transpose from `src`
    /// (`in_rows x in_cols`) directly into `dst` (`in_cols x in_rows`), for
    /// `in_rows in {8, 16, 32}` and `in_cols` a multiple of 8. Bit-identical
    /// to running `column_pass(src, in_rows, in_cols, true)` followed by
    /// `transpose_into(src, dst, in_rows, in_cols)`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn column_dct_transpose_into(
        src: &[f32],
        dst: &mut [f32],
        in_rows: usize,
        in_cols: usize,
    ) {
        use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};

        use crate::simd::F32Vec;
        use crate::simd::avx2::F32x8;

        let n = in_rows.saturating_mul(in_cols);
        if src.len() < n
            || dst.len() < n
            || !in_cols.is_multiple_of(8)
            || !matches!(in_rows, 8 | 16 | 32)
        {
            return;
        }
        let scale = F32x8::splat(1.0 / (in_rows as f32).sqrt());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();

        macro_rules! run_fused {
            ($nr:literal, $fwd:ident) => {{
                for c0 in (0..in_cols).step_by(8) {
                    let mut col = [F32x8::splat(0.0); $nr];
                    // SAFETY: `src.len() >= in_rows * in_cols`, `r < $nr == in_rows`,
                    // `c0 + 8 <= in_cols`, and AVX2 is enabled on this fn.
                    #[allow(unsafe_code, reason = "proven in-bounds fused AVX2 column DCT")]
                    unsafe {
                        for (r, slot) in col.iter_mut().enumerate() {
                            *slot = F32x8(_mm256_loadu_ps(sp.add(r * in_cols + c0)));
                        }
                    }
                    super::$fwd(&mut col);
                    for slot in &mut col {
                        *slot = *slot * scale;
                    }
                    for r0 in (0..$nr).step_by(8) {
                        let mut blk = [
                            col[r0],
                            col[r0 + 1],
                            col[r0 + 2],
                            col[r0 + 3],
                            col[r0 + 4],
                            col[r0 + 5],
                            col[r0 + 6],
                            col[r0 + 7],
                        ];
                        F32x8::transpose_8x8(&mut blk);
                        #[allow(
                            unsafe_code,
                            reason = "proven in-bounds fused AVX2 transpose store"
                        )]
                        // SAFETY: `dst.len() >= in_cols * in_rows`, `c0 + i < in_cols`,
                        // `r0 + 8 <= in_rows`.
                        unsafe {
                            for (i, row) in blk.into_iter().enumerate() {
                                _mm256_storeu_ps(dp.add((c0 + i) * in_rows + r0), row.0);
                            }
                        }
                    }
                }
            }};
        }

        match in_rows {
            8 => run_fused!(8, dct_ii_8_lanes),
            16 => run_fused!(16, dct_ii_16_lanes),
            32 => run_fused!(32, dct_ii_32_lanes),
            _ => {}
        }
    }

    /// Out-of-place AVX2 column-DCT from `src` (`in_rows x in_cols`) directly
    /// into `dst` (`in_rows x in_cols`), for `in_rows in {8, 16, 32}` and
    /// `in_cols` a multiple of 8. Bit-identical to `column_pass(..., true)`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn column_dct_into(src: &[f32], dst: &mut [f32], in_rows: usize, in_cols: usize) {
        use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};

        use crate::simd::F32Vec;
        use crate::simd::avx2::F32x8;

        let n = in_rows.saturating_mul(in_cols);
        if src.len() < n
            || dst.len() < n
            || !in_cols.is_multiple_of(8)
            || !matches!(in_rows, 8 | 16 | 32)
        {
            return;
        }
        let scale = F32x8::splat(1.0 / (in_rows as f32).sqrt());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();

        macro_rules! run_fwd {
            ($nr:literal, $fwd:ident) => {{
                for c0 in (0..in_cols).step_by(8) {
                    let mut col = [F32x8::splat(0.0); $nr];
                    // SAFETY: `src.len() >= in_rows * in_cols`, `r < $nr == in_rows`,
                    // `c0 + 8 <= in_cols`, and AVX2 is enabled on this fn.
                    #[allow(unsafe_code, reason = "proven in-bounds AVX2 column DCT")]
                    unsafe {
                        for (r, slot) in col.iter_mut().enumerate() {
                            *slot = F32x8(_mm256_loadu_ps(sp.add(r * in_cols + c0)));
                        }
                    }
                    super::$fwd(&mut col);
                    // SAFETY: same in-bounds contract as load above.
                    #[allow(unsafe_code, reason = "proven in-bounds AVX2 column DCT")]
                    unsafe {
                        for (r, slot) in col.iter().enumerate() {
                            _mm256_storeu_ps(dp.add(r * in_cols + c0), (*slot * scale).0);
                        }
                    }
                }
            }};
        }

        match in_rows {
            8 => run_fwd!(8, dct_ii_8_lanes),
            16 => run_fwd!(16, dct_ii_16_lanes),
            32 => run_fwd!(32, dct_ii_32_lanes),
            _ => {}
        }
    }

    /// Fused AVX2 `DCT_2D` for all `{8, 16, 32} x {8, 16, 32}` shapes.
    #[target_feature(enable = "avx2")]
    pub(super) fn dct_2d_small_into(
        samples: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        column_dct_transpose_into(samples, scratch, rows, cols);
        if cols <= rows {
            column_dct_into(scratch, out, cols, rows);
        } else {
            column_dct_transpose_into(scratch, out, cols, rows);
        }
    }

    /// Fused AVX2 `IDCT_2D` for all `{8, 16, 32} x {8, 16, 32}` shapes.
    #[target_feature(enable = "avx2")]
    pub(super) fn idct_2d_small_into(
        coeffs: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        if cols > rows {
            transpose_tiled_8x8(coeffs, scratch, rows, cols);
            column_idct_transpose_into(scratch, out, cols, rows);
        } else {
            column_idct_transpose_into(coeffs, out, cols, rows);
        }
        column_pass_f32x8_small_inv(out, rows, cols);
    }
}

/// Column-first reference for tests of the lane-batched pipeline: every column
/// gathered and transformed one at a time through the scalar [`dct_1d`].
#[cfg(test)]
fn column_dct(m: &mut [f32], rows: usize, cols: usize) {
    column_pass_scalar(m, rows, cols, true);
}

/// The shape of the coefficient matrix produced by `DCT_2D` on `rows x cols`
/// samples, as `(coefficient rows, coefficient columns)`.
///
/// I.7.3's final conditional transpose makes this **always landscape**:
/// `(min(rows, cols), max(rows, cols))`. That is the same rule as I.3.2's
/// `bheight = max(8, min(N, M))`, `bwidth = max(8, max(N, M))` for the
/// transforms whose varblock is at least 8x8, and it is why a DCT16x8 varblock
/// has 16x8 samples but 8x16 coefficients.
#[must_use]
pub const fn coeff_dims(rows: usize, cols: usize) -> (usize, usize) {
    if cols > rows {
        (rows, cols)
    } else {
        (cols, rows)
    }
}

/// Is `(rows, cols)` a shape `DCT_2D` / `IDCT_2D` can handle, and is `buf` long
/// enough to hold a matrix of that many cells?
fn shape_is_ok(buf_len: usize, rows: usize, cols: usize) -> bool {
    is_supported_length(rows) && is_supported_length(cols) && buf_len >= rows * cols
}

/// `DCT_2D` of 18181-1 I.7.3, in place on a caller-provided buffer.
///
/// On entry `work[..rows * cols]` holds the row-major `rows x cols` samples; on
/// exit it holds the landscape coefficient matrix described by [`coeff_dims`]
/// (the same cell count, a possibly different shape). `scratch` is clobbered
/// and must be at least as long.
///
/// This is the allocation-free entry point and the single implementation of
/// I.7.3's forward direction; [`dct_2d_into`] and [`dct_2d_raw`] wrap it.
pub fn dct_2d_in_place(work: &mut [f32], scratch: &mut [f32], rows: usize, cols: usize) {
    let n = rows * cols;
    if !shape_is_ok(work.len(), rows, cols) || scratch.len() < n {
        debug_assert!(false, "bad DCT_2D shape {rows}x{cols}");
        return;
    }
    // I.7.3's column-then-row evaluation order, including its floating
    // rounding: the column pass runs straight down the row-major samples, and
    // the row pass is a column pass over the transpose.
    column_pass(work, rows, cols, true);
    transpose_into(work, scratch, rows, cols);
    column_pass(scratch, cols, rows, true);
    // `scratch` is now the `cols x rows` matrix of I.7.3's transposed result;
    // the clause keeps that orientation exactly when it is landscape.
    if cols <= rows {
        work[..n].copy_from_slice(&scratch[..n]);
    } else {
        transpose_into(scratch, work, cols, rows);
    }
}

/// `IDCT_2D` of 18181-1 I.7.3, in place on a caller-provided buffer.
///
/// On entry `work[..rows * cols]` holds the landscape coefficient matrix of
/// [`coeff_dims`]; on exit it holds the row-major `rows x cols` samples.
/// `scratch` is clobbered.
pub fn idct_2d_in_place(work: &mut [f32], scratch: &mut [f32], rows: usize, cols: usize) {
    let n = rows * cols;
    if !shape_is_ok(work.len(), rows, cols) || scratch.len() < n {
        debug_assert!(false, "bad IDCT_2D shape {rows}x{cols}");
        return;
    }
    // `scratch` is `cols x rows` here, whichever branch produced it.
    if cols > rows {
        transpose_into(work, scratch, rows, cols);
    } else {
        scratch[..n].copy_from_slice(&work[..n]);
    }
    column_pass(scratch, cols, rows, false);
    transpose_into(scratch, work, cols, rows);
    column_pass(work, rows, cols, false);
}

/// `DCT_2D` of 18181-1 I.7.3, into caller-provided buffers.
///
/// `out[..rows * cols]` receives the landscape coefficient matrix described by
/// [`coeff_dims`]; `scratch` is clobbered. Both buffers must hold at least
/// `rows * cols` values.
pub fn dct_2d_into(
    samples: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) {
    let n = rows * cols;
    if samples.len() != n || !shape_is_ok(out.len(), rows, cols) || scratch.len() < n {
        debug_assert!(false, "bad DCT_2D shape {rows}x{cols}");
        out.iter_mut().take(n).for_each(|s| *s = 0.0);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::cpu::has_avx2() {
        if rows == 8 && cols == 8 {
            // SAFETY: `has_avx2()` confirmed AVX2 support, and `samples.len() == 64`
            // and `out.len() >= 64` were checked above.
            #[allow(unsafe_code, reason = "in-register AVX2 8x8 DCT verified by has_avx2")]
            unsafe {
                avx2::dct_8x8_into(samples, out);
            }
            return;
        }
        if matches!(rows, 8 | 16 | 32) && matches!(cols, 8 | 16 | 32) {
            // SAFETY: `has_avx2()` confirmed AVX2 support, and `samples.len() == n`,
            // `out.len() >= n`, and `scratch.len() >= n` were checked above.
            #[allow(unsafe_code, reason = "fused AVX2 small 2D DCT verified by has_avx2")]
            unsafe {
                avx2::dct_2d_small_into(samples, rows, cols, out, scratch);
            }
            return;
        }
    }
    out[..n].copy_from_slice(samples);
    dct_2d_in_place(out, scratch, rows, cols);
}

/// Constant sample produced by [`idct_2d_into`] on an 8x8 coefficient block
/// whose AC entries are all `+0.0` and whose DC entry is `dc` (provided `dc`
/// is finite and not `-0.0`).
///
/// Executes the exact same IEEE-754 operations in the exact same order as the
/// two 8-point `dct_iii_8` passes plus `* sqrt(8)`, so filling all 64 output
/// samples with this value is bit-identical to running full 8x8 `IDCT_2D`.
#[must_use]
#[inline(always)]
pub fn idct_8x8_dc_only_sample(dc: f32) -> f32 {
    let s = FRAC_1_SQRT_2;
    let scale = 8.0f32.sqrt();
    let pass1 = (((dc * s) * s) * s) * scale;
    (((pass1 * s) * s) * s) * scale
}

/// `IDCT_2D` of 18181-1 I.7.3, into caller-provided buffers.
///
/// `out[..rows * cols]` receives the `rows x cols` samples; `scratch` is
/// clobbered. `coeffs` is the landscape matrix of [`coeff_dims`].
pub fn idct_2d_into(
    coeffs: &[f32],
    rows: usize,
    cols: usize,
    out: &mut [f32],
    scratch: &mut [f32],
) {
    let n = rows * cols;
    if coeffs.len() != n || !shape_is_ok(out.len(), rows, cols) || scratch.len() < n {
        debug_assert!(false, "bad IDCT_2D shape {rows}x{cols}");
        out.iter_mut().take(n).for_each(|s| *s = 0.0);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::cpu::has_avx2() {
        if rows == 8 && cols == 8 {
            // SAFETY: `has_avx2()` confirmed AVX2 support, and `coeffs.len() == 64`
            // and `out.len() >= 64` were checked above.
            #[allow(unsafe_code, reason = "in-register AVX2 8x8 IDCT verified by has_avx2")]
            unsafe {
                avx2::idct_8x8_into(coeffs, out);
            }
            return;
        }
        if matches!(rows, 8 | 16 | 32) && matches!(cols, 8 | 16 | 32) {
            // SAFETY: `has_avx2()` confirmed AVX2 support, and `coeffs.len() == n`,
            // `out.len() >= n`, and `scratch.len() >= n` were checked above.
            #[allow(unsafe_code, reason = "fused AVX2 small 2D IDCT verified by has_avx2")]
            unsafe {
                avx2::idct_2d_small_into(coeffs, rows, cols, out, scratch);
            }
            return;
        }
    }
    // Copy/transpose `coeffs` straight into `scratch` (avoiding the extra copy
    // into `out` that `idct_2d_in_place` would overwrite immediately).
    if cols > rows {
        transpose_into(coeffs, scratch, rows, cols);
    } else {
        scratch[..n].copy_from_slice(coeffs);
    }
    column_pass(scratch, cols, rows, false);
    transpose_into(scratch, out, cols, rows);
    column_pass(out, rows, cols, false);
}

/// `DCT_2D` of 18181-1 I.7.3 on a row-major `rows x cols` sample matrix.
///
/// Returns the landscape coefficient matrix described by [`coeff_dims`].
/// Owning wrapper around [`dct_2d_into`].
#[must_use]
pub fn dct_2d_raw(samples: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let (cr, cc) = coeff_dims(rows, cols);
    if !is_supported_length(rows) || !is_supported_length(cols) || samples.len() != rows * cols {
        debug_assert!(false, "bad DCT_2D shape {rows}x{cols}");
        return vec![0.0f32; cr * cc];
    }
    let mut out = vec![0.0f32; rows * cols];
    let mut scratch = vec![0.0f32; rows * cols];
    dct_2d_into(samples, rows, cols, &mut out, &mut scratch);
    out
}

/// `IDCT_2D` of 18181-1 I.7.3: landscape coefficients to `rows x cols` samples.
///
/// `coeffs` must be laid out as [`coeff_dims`] says, i.e. row-major
/// `min(rows, cols) x max(rows, cols)`. Owning wrapper around
/// [`idct_2d_into`].
#[must_use]
pub fn idct_2d_raw(coeffs: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    if !is_supported_length(rows) || !is_supported_length(cols) || coeffs.len() != rows * cols {
        debug_assert!(false, "bad IDCT_2D shape {rows}x{cols}");
        return vec![0.0f32; rows * cols];
    }
    let mut out = vec![0.0f32; rows * cols];
    let mut scratch = vec![0.0f32; rows * cols];
    idct_2d_into(coeffs, rows, cols, &mut out, &mut scratch);
    out
}

// ---------------------------------------------------------------------------
// Typed entry points
// ---------------------------------------------------------------------------

/// `DCT_2D` over the typed sample block, yielding a landscape [`CoeffMatrix`].
#[must_use]
pub fn dct_2d(samples: &SampleBlock) -> CoeffMatrix {
    let (rows, cols) = (samples.rows(), samples.cols());
    let (cr, cc) = coeff_dims(rows, cols);
    CoeffMatrix::from_landscape(cr, cc, dct_2d_raw(samples.as_slice(), rows, cols))
}

/// `IDCT_2D` over the typed coefficient matrix, yielding `rows x cols` samples.
///
/// The `rows`/`cols` arguments are the **sample** dimensions `R`/`C` of I.7.3;
/// `coeffs` is the landscape matrix, so for `R > C` it is the transpose of the
/// output shape. That asymmetry is the whole point of having two types.
#[must_use]
pub fn idct_2d(coeffs: &CoeffMatrix, rows: usize, cols: usize) -> SampleBlock {
    SampleBlock::from_rows_cols(rows, cols, idct_2d_raw(coeffs.as_slice(), rows, cols))
}

/// Runtime dispatch of `IDCT_2D` on a [`TransformType`] (18181-1 I.9.2).
///
/// Returns `None` for the transform types that are *not* a plain `DCTRxC`
/// (Hornuss, DCT2x2, DCT4x4, DCT4x8, DCT8x4, AFV0-3); those have their own
/// reconstructions in I.9.3-I.9.8, dispatched by
/// [`TransformType::samples_from_coefficients`].
#[must_use]
pub fn idct_2d_for_transform(
    transform: TransformType,
    coeffs: &CoeffMatrix,
) -> Option<SampleBlock> {
    let (rows, cols) = transform.dct_shape()?;
    Some(idct_2d(coeffs, rows, cols))
}

// ---------------------------------------------------------------------------
// Half-resolution inverse: IDCT_2D composed with a 2:1 box average
// ---------------------------------------------------------------------------
//
// NOT part of Annex I: this is the encoder's half-resolution surrogate
// reconstruction. The derivation is exact, not an approximation. For the
// normative length-`N` inverse (I.2, `c_0 = 1`, `c_k = sqrt(2)`),
//
// ```text
// x[n] = sum_k c_k * X_k * cos((pi*k/N) * (n + 1/2))
// ```
//
// the pairwise mean `y[m] = (x[2m] + x[2m+1]) / 2` satisfies, via
// `cos A + cos B = 2 cos((A+B)/2) cos((A-B)/2)`,
//
// ```text
// y[m] = sum_k c_k * X_k * cos(pi*k/(2N)) * cos((pi*k/M) * (m + 1/2)),  M = N/2
// ```
//
// whose basis index `k` folds onto the length-`M` normative inverse:
// `k = M` contributes zero at every `m` (`cos(pi*(m + 1/2)) = 0`), and
// `k = 2M - j` lands on basis `j` with weight `-1` and
// `cos(pi*(2M-j)/(2N)) = sin(pi*j/(2N))`. Since `c_j = c_{2M-j} = sqrt(2)`
// for `1 <= j < M`, the folded vector
//
// ```text
// Y_0 = X_0
// Y_j = cos(pi*j/(2N)) * X_j - sin(pi*j/(2N)) * X_{N-j},   1 <= j < M
// ```
//
// plugs straight into the *existing* normative length-`M` inverse. Three
// successive octaves multiply a surviving index `j` by
// `cos(pi*j/(2N)) * cos(pi*j/N) * cos(2*pi*j/N)`, which is exactly
// `1 / ScaleF(j, N)` (see `varblock::scale_f`) — the same Dirichlet identity
// I.8 uses, one octave at a time; the tests pin that composition.
//
// The 2-D 2x2 box average is the tensor product of two 1-D pairwise means, so
// each coefficient axis folds independently and the passes mirror
// [`idct_2d_in_place`] exactly, on shrinking data.

/// Fold-weight tables for lengths 2, 4, ..., 256, filled on first use.
static FOLD_WEIGHTS: [OnceLock<Vec<[f32; 2]>>; 8] = [const { OnceLock::new() }; 8];

/// `[cos(pi*j/(2n)), sin(pi*j/(2n))]` for `j` in `0..n/2`: the weights that
/// fold a length-`n` coefficient vector onto the length-`n/2` one whose
/// normative inverse is the pairwise mean of the length-`n` inverse.
///
/// Computed in `f64` and cast, the same determinism contract as
/// [`DCT_MATRICES`] and `varblock`'s `SCALE_F_TABLES`. `n` must be a
/// supported length of at least 2; anything else gets an empty table (and
/// asserts in a debug build).
// The weights are cosines/sines in [0, 1]; the f64->f32 cast is the same
// deliberate rounding `build_dct_matrix` and `scale_f_closed_form` perform.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn fold_weights(n: usize) -> &'static [[f32; 2]] {
    if n < 2 || !is_supported_length(n) {
        debug_assert!(false, "unsupported fold length {n}");
        return &[];
    }
    let slot = n.trailing_zeros() as usize - 1;
    FOLD_WEIGHTS[slot].get_or_init(|| {
        (0..n / 2)
            .map(|j| {
                let angle = core::f64::consts::PI * (j as f64) / (2.0 * n as f64);
                [angle.cos() as f32, angle.sin() as f32]
            })
            .collect()
    })
}

/// One small column pass (`rows/2 <= 32`) of the half-resolution inverse.
#[allow(clippy::cast_precision_loss)]
#[inline(always)]
fn half_column_pass_small_lanes<L: Lane>(m: &mut [f32], rows: usize, cols: usize) {
    let half = rows / 2;
    let weights = fold_weights(rows);
    let scale = L::splat((half as f32).sqrt());
    macro_rules! run_half_pass {
        ($h:literal, $inv:ident) => {{
            for c in (0..cols).step_by(L::LANES) {
                let mut col = [L::splat(0.0); $h];
                col[0] = L::load(&m[c..]);
                for (j, slot) in col.iter_mut().enumerate().skip(1) {
                    let low = L::load(&m[j * cols + c..]);
                    let high = L::load(&m[(rows - j) * cols + c..]);
                    *slot = L::splat(weights[j][0]) * low - L::splat(weights[j][1]) * high;
                }
                $inv(&mut col);
                for (r, slot) in col.iter().enumerate() {
                    (*slot * scale).store(&mut m[r * cols + c..]);
                }
            }
        }};
    }
    match half {
        0 => {}
        1 => {
            for c in (0..cols).step_by(L::LANES) {
                (L::load(&m[c..]) * scale).store(&mut m[c..]);
            }
        }
        2 => run_half_pass!(2, dct_ii_2),
        4 => run_half_pass!(4, dct_iii_4),
        8 => run_half_pass!(8, dct_iii_8_lanes),
        16 => run_half_pass!(16, dct_iii_16_lanes),
        32 => run_half_pass!(32, dct_iii_32_lanes),
        n => debug_assert!(false, "unsupported small half lane IDCT length {n}"),
    }
}

/// The fold-and-invert column pass down every column of a row-major
/// `rows x cols` matrix, in place; the half-resolution sibling of
/// [`column_pass`], with the same lane dispatch.
fn half_column_pass(m: &mut [f32], rows: usize, cols: usize) {
    if rows / 2 > MAX_BUTTERFLY_LENGTH {
        debug_assert!(false, "unsupported half_column_pass length {rows}");
        return;
    }
    #[cfg(feature = "simd")]
    {
        if cols.is_multiple_of(8) {
            #[cfg(target_arch = "x86_64")]
            if crate::cpu::has_avx2() {
                // SAFETY: `half_column_pass_f32x8` only requires that the host
                // support AVX2, which `has_avx2` has just confirmed.
                #[allow(unsafe_code)]
                unsafe {
                    avx2::half_column_pass_f32x8(m, rows, cols);
                }
                return;
            }
            if rows / 2 <= MAX_SMALL_BUTTERFLY_LENGTH {
                half_column_pass_small_lanes::<wide::f32x8>(m, rows, cols);
            } else {
                large_f32x8::half_column_pass_large(m, rows, cols);
            }
            return;
        }
        if cols.is_multiple_of(4) {
            if rows / 2 <= MAX_SMALL_BUTTERFLY_LENGTH {
                half_column_pass_small_lanes::<wide::f32x4>(m, rows, cols);
            } else {
                large_f32x4::half_column_pass_large(m, rows, cols);
            }
            return;
        }
    }
    if rows / 2 <= MAX_SMALL_BUTTERFLY_LENGTH {
        half_column_pass_small_lanes::<f32>(m, rows, cols);
    } else {
        large_scalar::half_column_pass_large(m, rows, cols);
    }
}

/// The sample shape of the half-resolution inverse of a `rows x cols` block.
#[must_use]
pub const fn half_dims(rows: usize, cols: usize) -> (usize, usize) {
    (rows / 2, cols / 2)
}

/// Is `(rows, cols)` a shape the half-resolution inverse can handle? Both
/// dimensions must be supported lengths of at least 2 so their halves exist.
fn half_shape_is_ok(buf_len: usize, rows: usize, cols: usize) -> bool {
    shape_is_ok(buf_len, rows, cols) && rows >= 2 && cols >= 2
}

/// `IDCT_2D` composed with a 2:1 box average, evaluated in the coefficient
/// domain, in place on a caller-provided buffer.
///
/// On entry `work[..rows * cols]` holds the landscape coefficient matrix of
/// [`coeff_dims`]; on exit `work[..(rows/2) * (cols/2)]` holds the row-major
/// `(rows/2) x (cols/2)` samples, equal to the raster-order 2x2 mean of
/// [`idct_2d_in_place`]'s output up to `f32` rounding (the fold above is an
/// exact identity in real arithmetic). `scratch` is clobbered; both buffers
/// must hold at least `rows * cols` values.
pub fn half_idct_2d_in_place(work: &mut [f32], scratch: &mut [f32], rows: usize, cols: usize) {
    let n = rows * cols;
    if !half_shape_is_ok(work.len(), rows, cols) || scratch.len() < n {
        debug_assert!(false, "bad half IDCT_2D shape {rows}x{cols}");
        return;
    }
    // The same conditional-transpose structure as `idct_2d_in_place`, with
    // each pass folding its axis: `scratch` starts as the `cols x rows`
    // matrix, the first pass leaves `(cols/2) x rows`, and the second leaves
    // the `(rows/2) x (cols/2)` samples.
    if cols > rows {
        transpose_into(work, scratch, rows, cols);
    } else {
        scratch[..n].copy_from_slice(&work[..n]);
    }
    half_column_pass(scratch, cols, rows);
    transpose_into(scratch, work, cols / 2, rows);
    half_column_pass(work, rows, cols / 2);
}

/// [`half_idct_2d_in_place`] with the low-quarter shortcut: valid only when
/// every coefficient the fold reaches through its `sin` partner term is zero,
/// i.e. every cell with column `x >= max(rows,cols)/2` or row
/// `y >= min(rows,cols)/2` of the landscape matrix.
///
/// Under that precondition the fold degenerates to a diagonal
/// `cos(pi*y/(2*cr)) * cos(pi*x/(2*cc))` scale on the retained low quarter
/// followed by the ordinary half-size [`idct_2d_in_place`] — a quarter of the
/// data through every pass. The two orderings round differently (~1e-6
/// relative), so this is *not* bit-identical to the fused path; it is a pure
/// function of the input either way, so worker count and lane width still
/// cannot change a sample. Same buffer contract as [`half_idct_2d_in_place`].
pub fn lowpass_half_idct_2d_in_place(
    work: &mut [f32],
    scratch: &mut [f32],
    rows: usize,
    cols: usize,
) {
    let n = rows * cols;
    if !half_shape_is_ok(work.len(), rows, cols) || scratch.len() < n {
        debug_assert!(false, "bad half IDCT_2D shape {rows}x{cols}");
        return;
    }
    let (cr, cc) = coeff_dims(rows, cols);
    let (hcr, hcc) = (cr / 2, cc / 2);
    let row_weights = fold_weights(cr);
    let col_weights = fold_weights(cc);
    for y in 0..hcr {
        for x in 0..hcc {
            scratch[y * hcc + x] = work[y * cc + x] * row_weights[y][0] * col_weights[x][0];
        }
    }
    let hn = hcr * hcc;
    work[..hn].copy_from_slice(&scratch[..hn]);
    idct_2d_in_place(work, scratch, rows / 2, cols / 2);
}

/// [`half_idct_2d_in_place`] as an owning wrapper: landscape coefficients to
/// the `(rows/2) x (cols/2)` half-resolution samples.
#[must_use]
pub fn half_idct_2d_raw(coeffs: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let (hr, hc) = half_dims(rows, cols);
    if !half_shape_is_ok(coeffs.len(), rows, cols) || coeffs.len() != rows * cols {
        debug_assert!(false, "bad half IDCT_2D shape {rows}x{cols}");
        return vec![0.0f32; hr * hc];
    }
    let mut work = coeffs.to_vec();
    let mut scratch = vec![0.0f32; rows * cols];
    half_idct_2d_in_place(&mut work, &mut scratch, rows, cols);
    work.truncate(hr * hc);
    work
}

// ---------------------------------------------------------------------------
// Naive reference implementations
// ---------------------------------------------------------------------------

/// Orthonormal DCT-II evaluated directly from the definition, in `f64`.
///
/// Reference oracle for the factored kernels; `O(n^2)` and not for production
/// use. `input` and `output` must both hold at least `n` values.
// Kept crate-visible (not `cfg(test)`) so other slices can use it as an
// oracle; unused in the production path by design.
#[allow(dead_code)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) fn dct2_naive(input: &[f32], output: &mut [f32], n: usize) {
    let nf = n as f64;
    for (u, out) in output.iter_mut().take(n).enumerate() {
        let scale = if u == 0 { 1.0 / nf } else { 2.0 / nf }.sqrt();
        let mut acc = 0.0f64;
        for (x, sample) in input.iter().take(n).enumerate() {
            let angle = core::f64::consts::PI * ((2 * x + 1) as f64) * (u as f64) / (2.0 * nf);
            acc += f64::from(*sample) * angle.cos();
        }
        *out = (scale * acc) as f32;
    }
}

/// Orthonormal DCT-III evaluated directly from the definition, in `f64`.
///
/// Reference oracle and exact inverse of [`dct2_naive`].
#[allow(dead_code)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) fn dct3_naive(input: &[f32], output: &mut [f32], n: usize) {
    let nf = n as f64;
    for (x, out) in output.iter_mut().take(n).enumerate() {
        let mut acc = 0.0f64;
        for (u, coeff) in input.iter().take(n).enumerate() {
            let scale = if u == 0 { 1.0 / nf } else { 2.0 / nf }.sqrt();
            let angle = core::f64::consts::PI * ((2 * x + 1) as f64) * (u as f64) / (2.0 * nf);
            acc += scale * f64::from(*coeff) * angle.cos();
        }
        *out = acc as f32;
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    use super::*;

    /// Deterministic linear congruential generator (Numerical Recipes
    /// constants) so the tests need no `rand` dependency.
    struct Lcg(u32);

    impl Lcg {
        fn new(seed: u32) -> Self {
            Self(seed)
        }

        /// Uniform value in `[-scale, scale)`.
        fn next(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = f32::from(u16::try_from(self.0 >> 16).unwrap_or(0)) / 65536.0;
            (unit * 2.0 - 1.0) * scale
        }
    }

    fn assert_close(a: f32, b: f32, tol: f32, what: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{what}: {a} vs {b} (delta {})",
            (a - b).abs()
        );
    }

    fn assert_slice_close(a: &[f32], b: &[f32], tol: f32, what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length mismatch");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_close(*x, *y, tol, &format!("{what}[{i}]"));
        }
    }

    // -- 1-D: fast kernels agree with the definition ------------------------

    #[test]
    fn dct_ii_8_matches_naive() {
        let mut rng = Lcg::new(0x1234_5678);
        for _ in 0..64 {
            let mut fast = [0.0f32; 8];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 8];
            dct2_naive(&input, &mut reference, 8);
            dct_ii_8(&mut fast);
            assert_slice_close(&fast, &reference, 1e-5, "dct_ii_8");
        }
    }

    #[test]
    fn dct_iii_8_matches_naive() {
        let mut rng = Lcg::new(0x0bad_c0de);
        for _ in 0..64 {
            let mut fast = [0.0f32; 8];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 8];
            dct3_naive(&input, &mut reference, 8);
            dct_iii_8(&mut fast);
            assert_slice_close(&fast, &reference, 1e-5, "dct_iii_8");
        }
    }

    #[test]
    fn dct_ii_16_matches_naive() {
        let mut rng = Lcg::new(0xfeed_face);
        for _ in 0..64 {
            let mut fast = [0.0f32; 16];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 16];
            dct2_naive(&input, &mut reference, 16);
            dct_ii_16(&mut fast);
            assert_slice_close(&fast, &reference, 1e-5, "dct_ii_16");
        }
    }

    #[test]
    fn dct_iii_16_matches_naive() {
        let mut rng = Lcg::new(0x5eed_1e55);
        for _ in 0..64 {
            let mut fast = [0.0f32; 16];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 16];
            dct3_naive(&input, &mut reference, 16);
            dct_iii_16(&mut fast);
            assert_slice_close(&fast, &reference, 1e-5, "dct_iii_16");
        }
    }

    #[test]
    fn dct_ii_32_matches_naive() {
        let mut rng = Lcg::new(0x32dc_f000);
        for _ in 0..64 {
            let mut fast = [0.0f32; 32];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 32];
            dct2_naive(&input, &mut reference, 32);
            dct_ii_32(&mut fast);
            assert_slice_close(&fast, &reference, 1e-4, "dct_ii_32");
        }
    }

    #[test]
    fn dct_iii_32_matches_naive() {
        let mut rng = Lcg::new(0x33dc_f001);
        for _ in 0..64 {
            let mut fast = [0.0f32; 32];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 32];
            dct3_naive(&input, &mut reference, 32);
            dct_iii_32(&mut fast);
            assert_slice_close(&fast, &reference, 1e-4, "dct_iii_32");
        }
    }

    #[test]
    fn dct_ii_32_round_trips_through_dct_iii_32() {
        let mut rng = Lcg::new(0x32f0_0001);
        for _ in 0..32 {
            let mut v = [0.0f32; 32];
            for slot in &mut v {
                *slot = rng.next(1.0);
            }
            let original = v;
            dct_ii_32(&mut v);
            dct_iii_32(&mut v);
            assert_slice_close(&v, &original, 1e-4, "ii/iii_32 round trip");
        }
    }

    #[test]
    fn dct_ii_64_matches_naive() {
        let mut rng = Lcg::new(0x64dc_f000);
        for _ in 0..64 {
            let mut fast = [0.0f32; 64];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 64];
            dct2_naive(&input, &mut reference, 64);
            dct_ii_64(&mut fast);
            assert_slice_close(&fast, &reference, 1e-4, "dct_ii_64");
        }
    }

    #[test]
    fn dct_iii_64_matches_naive() {
        let mut rng = Lcg::new(0x65dc_f001);
        for _ in 0..64 {
            let mut fast = [0.0f32; 64];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast;
            let mut reference = [0.0f32; 64];
            dct3_naive(&input, &mut reference, 64);
            dct_iii_64(&mut fast);
            assert_slice_close(&fast, &reference, 1e-4, "dct_iii_64");
        }
    }

    #[test]
    fn dct_ii_64_round_trips_through_dct_iii_64() {
        let mut rng = Lcg::new(0x64f0_0001);
        for _ in 0..32 {
            let mut v = [0.0f32; 64];
            for slot in &mut v {
                *slot = rng.next(1.0);
            }
            let original = v;
            dct_ii_64(&mut v);
            dct_iii_64(&mut v);
            assert_slice_close(&v, &original, 1e-4, "ii/iii_64 round trip");
        }
    }

    #[test]
    fn dct_128_and_256_match_naive_and_round_trip() {
        let mut rng = Lcg::new(0x128_0256);
        for _ in 0..16 {
            let mut v128 = [0.0f32; 128];
            for slot in &mut v128 {
                *slot = rng.next(1.0);
            }
            let orig128 = v128;
            let mut ref128 = [0.0f32; 128];
            dct2_naive(&orig128, &mut ref128, 128);
            dct_ii_128(&mut v128);
            assert_slice_close(&v128, &ref128, 1e-4, "dct_ii_128");
            dct_iii_128(&mut v128);
            assert_slice_close(&v128, &orig128, 1e-4, "ii/iii_128 round trip");

            let mut v256 = [0.0f32; 256];
            for slot in &mut v256 {
                *slot = rng.next(1.0);
            }
            let orig256 = v256;
            let mut ref256 = [0.0f32; 256];
            dct2_naive(&orig256, &mut ref256, 256);
            dct_ii_256(&mut v256);
            assert_slice_close(&v256, &ref256, 1e-4, "dct_ii_256");
            dct_iii_256(&mut v256);
            assert_slice_close(&v256, &orig256, 1e-4, "ii/iii_256 round trip");
        }
    }

    /// Hand-derived value. For a constant input `x[n] = 1` (n = 0..7) only the
    /// DC term survives, because for `u > 0` the cosines over a full set of
    /// half-integer sample points sum to zero. For `u = 0`:
    ///
    /// ```text
    /// X[0] = sqrt(1/8) * sum_{n=0}^{7} 1 * cos(0) = 8 / sqrt(8) = sqrt(8)
    ///      = 2.8284271...
    /// ```
    ///
    /// Second hand-derived value, unit impulse `x = [1, 0, 0, 0, 0, 0, 0, 0]`:
    ///
    /// ```text
    /// X[0] = sqrt(1/8) * cos(0)      = 0.35355339
    /// X[1] = sqrt(2/8) * cos(pi/16)  = 0.5 * 0.98078528 = 0.49039264
    /// ```
    #[test]
    fn hand_derived_values() {
        let mut constant = [1.0f32; 8];
        dct_ii_8(&mut constant);
        assert_close(constant[0], 2.828_427, 1e-5, "DC of constant block");
        for (u, c) in constant.iter().enumerate().skip(1) {
            assert_close(*c, 0.0, 1e-6, &format!("AC[{u}] of constant block"));
        }

        let mut impulse = [0.0f32; 8];
        impulse[0] = 1.0;
        dct_ii_8(&mut impulse);
        assert_close(impulse[0], 0.353_553_39, 1e-6, "impulse X[0]");
        assert_close(impulse[1], 0.490_392_64, 1e-6, "impulse X[1]");
    }

    // -- 2-D round trips ----------------------------------------------------

    #[test]
    fn round_trip_8x8_random() {
        let mut rng = Lcg::new(0x00c0_ffee);
        for _ in 0..32 {
            let mut block = [0.0f32; 64];
            for slot in &mut block {
                *slot = rng.next(1.0);
            }
            let original = block;
            dct2d_8x8(&mut block);
            idct2d_8x8(&mut block);
            assert_slice_close(&block, &original, 1e-5, "8x8 round trip");
        }
    }

    #[test]
    fn round_trip_16x16_random() {
        let mut rng = Lcg::new(0x1337_beef);
        for _ in 0..32 {
            let mut block = [0.0f32; 256];
            for slot in &mut block {
                *slot = rng.next(1.0);
            }
            let original = block;
            dct2d_16x16(&mut block);
            idct2d_16x16(&mut block);
            assert_slice_close(&block, &original, 1e-5, "16x16 round trip");
        }
    }

    #[test]
    fn round_trip_rectangular_random() {
        let mut rng = Lcg::new(0x2bad_f00d);
        for _ in 0..32 {
            let mut tall = [0.0f32; 128];
            for slot in &mut tall {
                *slot = rng.next(1.0);
            }
            let original = tall;
            dct2d_16x8(&mut tall);
            idct2d_16x8(&mut tall);
            assert_slice_close(&tall, &original, 1e-5, "16x8 round trip");

            let mut wide = original;
            dct2d_8x16(&mut wide);
            idct2d_8x16(&mut wide);
            assert_slice_close(&wide, &original, 1e-5, "8x16 round trip");
        }
    }

    /// Extreme inputs: saturated white, and an alternating +/-255 checkerboard
    /// (the worst case for high-frequency coefficient growth). Tolerance is
    /// scaled with the input magnitude (255 * f32 epsilon * a few operations).
    #[test]
    fn round_trip_extreme_blocks() {
        let tol = 255.0 * 1e-5;

        let mut white = [255.0f32; 64];
        dct2d_8x8(&mut white);
        idct2d_8x8(&mut white);
        assert_slice_close(&white, &[255.0f32; 64], tol, "all-255 8x8 round trip");

        let mut checker = [0.0f32; 64];
        for (i, slot) in checker.iter_mut().enumerate() {
            *slot = if (i / 8 + i % 8) % 2 == 0 {
                255.0
            } else {
                -255.0
            };
        }
        let original = checker;
        dct2d_8x8(&mut checker);
        idct2d_8x8(&mut checker);
        assert_slice_close(&checker, &original, tol, "checker round trip");

        let mut big16 = [255.0f32; 256];
        dct2d_16x16(&mut big16);
        idct2d_16x16(&mut big16);
        assert_slice_close(&big16, &[255.0f32; 256], tol, "all-255 16x16 round trip");
    }

    #[test]
    fn dc_only_decodes_to_constant() {
        // DC coefficient c over an NxN block decodes to the constant c/N.
        let mut block = [0.0f32; 64];
        block[0] = 8.0;
        idct2d_8x8(&mut block);
        for (i, s) in block.iter().enumerate() {
            assert_close(*s, 1.0, 1e-6, &format!("8x8 dc-only sample {i}"));
        }

        let mut block16 = [0.0f32; 256];
        block16[0] = 16.0;
        idct2d_16x16(&mut block16);
        for (i, s) in block16.iter().enumerate() {
            assert_close(*s, 1.0, 1e-6, &format!("16x16 dc-only sample {i}"));
        }
    }

    #[test]
    fn parseval_energy_is_preserved() {
        let mut rng = Lcg::new(0x9e37_79b9);
        for _ in 0..16 {
            let mut block = [0.0f32; 64];
            for slot in &mut block {
                *slot = rng.next(4.0);
            }
            let before: f32 = block.iter().map(|s| s * s).sum();
            dct2d_8x8(&mut block);
            let after: f32 = block.iter().map(|s| s * s).sum();
            assert_close(after, before, before * 1e-4, "8x8 Parseval");

            let mut wide = [0.0f32; 128];
            for slot in &mut wide {
                *slot = rng.next(4.0);
            }
            let before: f32 = wide.iter().map(|s| s * s).sum();
            dct2d_8x16(&mut wide);
            let after: f32 = wide.iter().map(|s| s * s).sum();
            assert_close(after, before, before * 1e-4, "8x16 Parseval");
        }
    }

    // -- Coefficient layout: the important tests ---------------------------
    //
    // These pin down *where* a coefficient lives, not just that the transform
    // inverts. A transposed 2-D implementation passes every round-trip test
    // above and fails everything below.

    /// A pattern that varies only horizontally must produce coefficients only
    /// in row 0 (`u = 0`), i.e. at indices `0..8`. A vertical-only pattern must
    /// produce coefficients only in column 0, i.e. at indices `0, 8, 16, ...`.
    #[test]
    fn layout_horizontal_ramp_lands_in_row_zero() {
        let angle = |c: usize, v: usize| {
            (core::f64::consts::PI * ((2 * c + 1) as f64) * (v as f64) / 16.0).cos() as f32
        };

        // Horizontal cosine at v = 1, constant down the columns.
        let mut block = [0.0f32; 64];
        for r in 0..8 {
            for c in 0..8 {
                block[r * 8 + c] = angle(c, 1);
            }
        }
        dct2d_8x8(&mut block);
        // (u, v) = (0, 1) -> index 0 * 8 + 1 = 1.
        assert!(
            block[1].abs() > 1.0,
            "horizontal cosine should excite index 1, got {}",
            block[1]
        );
        // Its transpose, (1, 0) -> index 8, must be silent.
        assert_close(block[8], 0.0, 1e-4, "index 8 (u=1,v=0) must be zero");
        for (i, c) in block.iter().enumerate() {
            if i != 1 {
                assert_close(*c, 0.0, 1e-4, &format!("horizontal ramp coeff {i}"));
            }
        }

        // Vertical cosine at u = 1, constant across the rows.
        let mut block = [0.0f32; 64];
        for r in 0..8 {
            for c in 0..8 {
                block[r * 8 + c] = angle(r, 1);
            }
        }
        dct2d_8x8(&mut block);
        assert!(
            block[8].abs() > 1.0,
            "vertical cosine should excite index 8, got {}",
            block[8]
        );
        assert_close(block[1], 0.0, 1e-4, "index 1 (u=0,v=1) must be zero");
    }

    /// An impulse at sample `(r, c)` must produce the separable basis pattern
    /// `X[u * 8 + v] = C[u][r] * C[v][c]`, where `C` is the orthonormal DCT-II
    /// matrix. This checks both the layout and the exact basis values.
    #[test]
    fn layout_impulse_produces_analytic_basis() {
        let basis = |u: usize, n: usize| -> f32 {
            let scale = if u == 0 { 1.0f64 / 8.0 } else { 2.0f64 / 8.0 }.sqrt();
            let angle = core::f64::consts::PI * ((2 * n + 1) as f64) * (u as f64) / 16.0;
            (scale * angle.cos()) as f32
        };

        for &(r, c) in &[(0usize, 0usize), (0, 3), (3, 0), (2, 5), (7, 1)] {
            let mut block = [0.0f32; 64];
            block[r * 8 + c] = 1.0;
            dct2d_8x8(&mut block);
            for u in 0..8 {
                for v in 0..8 {
                    let expected = basis(u, r) * basis(v, c);
                    assert_close(
                        block[u * 8 + v],
                        expected,
                        1e-5,
                        &format!("impulse ({r},{c}) coeff ({u},{v})"),
                    );
                }
            }
        }
    }

    /// The same check for a rectangular block, where a transposed
    /// implementation would not even have the right buffer shape but a
    /// row/column swap inside the kernel would still "work".
    #[test]
    fn layout_rectangular_impulse() {
        let basis = |u: usize, n: usize, len: usize| -> f32 {
            let lf = len as f64;
            let scale = if u == 0 { 1.0 / lf } else { 2.0 / lf }.sqrt();
            let angle = core::f64::consts::PI * ((2 * n + 1) as f64) * (u as f64) / (2.0 * lf);
            (scale * angle.cos()) as f32
        };

        // 16 rows x 8 columns, impulse at row 5, column 2.
        let (r, c) = (5usize, 2usize);
        let mut tall = [0.0f32; 128];
        tall[r * 8 + c] = 1.0;
        dct2d_16x8(&mut tall);
        for u in 0..16 {
            for v in 0..8 {
                let expected = basis(u, r, 16) * basis(v, c, 8);
                assert_close(
                    tall[u * 8 + v],
                    expected,
                    1e-5,
                    &format!("16x8 impulse coeff ({u},{v})"),
                );
            }
        }

        // 8 rows x 16 columns, impulse at row 2, column 5.
        let (r, c) = (2usize, 5usize);
        let mut wide = [0.0f32; 128];
        wide[r * 16 + c] = 1.0;
        dct2d_8x16(&mut wide);
        for u in 0..8 {
            for v in 0..16 {
                let expected = basis(u, r, 8) * basis(v, c, 16);
                assert_close(
                    wide[u * 16 + v],
                    expected,
                    1e-5,
                    &format!("8x16 impulse coeff ({u},{v})"),
                );
            }
        }
    }

    /// An asymmetric block transformed directly must equal the same block
    /// transformed with the naive 1-D reference applied rows-then-columns.
    /// This is the belt-and-braces layout check against the definition.
    #[test]
    fn layout_matches_naive_separable_reference() {
        let mut rng = Lcg::new(0xa5a5_5a5a);
        let mut block = [0.0f32; 64];
        for slot in &mut block {
            *slot = rng.next(1.0);
        }

        let mut reference = block;
        let mut buf = [0.0f32; 8];
        for r in 0..8 {
            let row: [f32; 8] = core::array::from_fn(|c| reference[r * 8 + c]);
            dct2_naive(&row, &mut buf, 8);
            for (c, value) in buf.iter().enumerate() {
                reference[r * 8 + c] = *value;
            }
        }
        for c in 0..8 {
            let col: [f32; 8] = core::array::from_fn(|r| reference[r * 8 + c]);
            dct2_naive(&col, &mut buf, 8);
            for (r, value) in buf.iter().enumerate() {
                reference[r * 8 + c] = *value;
            }
        }

        dct2d_8x8(&mut block);
        assert_slice_close(&block, &reference, 1e-5, "2-D vs naive separable");
    }

    // -- 18181-1 I.7: the normative transform ------------------------------
    //
    // Everything above pins the orthonormal kernels. Everything below pins the
    // *standard's* transform, which differs by 1/sqrt(s) per forward pass and
    // sqrt(s) per inverse pass (see the module documentation). These are the
    // tests that would fail if the orthonormal convention leaked out of the
    // kernels and into the VarDCT pipeline.

    /// Every 1-D length Table I.1 can ask for, largest first so a missing size
    /// fails loudly rather than silently no-op'ing.
    const LENGTHS: [usize; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

    /// Every distinct `(R, C)` sample shape in Table I.1.
    const TABLE_I1_SHAPES: [(usize, usize); 17] = [
        (8, 8),
        (16, 16),
        (32, 32),
        (16, 8),
        (8, 16),
        (32, 8),
        (8, 32),
        (32, 16),
        (16, 32),
        (64, 64),
        (64, 32),
        (32, 64),
        (128, 128),
        (128, 64),
        (64, 128),
        (256, 256),
        (256, 128),
    ];

    /// The generic kernels must agree with the `f64` evaluation of the
    /// orthonormal definition at every length, including the ones with no
    /// hand-factored butterfly (32 and up). Proves the cached matrices are
    /// built correctly and that the DCT-III path really is the transpose.
    #[test]
    fn generic_kernels_match_the_definition() {
        let mut rng = Lcg::new(0x0c0f_fee1);
        for &n in &LENGTHS {
            let mut fast = vec![0.0f32; n];
            for slot in &mut fast {
                *slot = rng.next(1.0);
            }
            let input = fast.clone();

            let mut reference = vec![0.0f32; n];
            dct2_naive(&input, &mut reference, n);
            dct_ii_any(&mut fast);
            assert_slice_close(&fast, &reference, 1e-4, &format!("dct_ii_any({n})"));

            let mut fast3 = input.clone();
            let mut reference3 = vec![0.0f32; n];
            dct3_naive(&input, &mut reference3, n);
            dct_iii_any(&mut fast3);
            assert_slice_close(&fast3, &reference3, 1e-4, &format!("dct_iii_any({n})"));
        }
    }

    /// **The single most load-bearing test in the DCT engine.**
    ///
    /// I.7.2's inverse is `in_k = out_0 + sum_{n>0} sqrt(2)*out_n*cos(...)`, so
    /// a DC-only vector inverts to the constant `out_0` *at every length*. The
    /// orthonormal DCT-III would give `out_0 / sqrt(s)` instead. This is what
    /// discriminates the two conventions; no round-trip test can.
    #[test]
    fn i72_dc_only_inverts_to_the_dc_value() {
        for &n in &LENGTHS {
            let mut v = vec![0.0f32; n];
            v[0] = 3.5;
            idct_1d(&mut v);
            for (k, s) in v.iter().enumerate() {
                assert_close(*s, 3.5, 1e-4, &format!("idct_1d({n}) sample {k}"));
            }
        }
    }

    /// The same statement in two dimensions, for every Table I.1 shape: a
    /// DC-only coefficient matrix inverts to a constant block equal to the DC.
    /// Under the orthonormal convention this would be `dc / sqrt(R*C)`, which
    /// is wrong by up to 256x at DCT256x256.
    #[test]
    fn i73_dc_only_inverts_to_a_constant_block() {
        for &(r, c) in &TABLE_I1_SHAPES {
            let (cr, cc) = coeff_dims(r, c);
            let mut coeffs = vec![0.0f32; cr * cc];
            coeffs[0] = -2.25;
            let samples = idct_2d_raw(&coeffs, r, c);
            assert_eq!(samples.len(), r * c, "{r}x{c} sample count");
            for (i, s) in samples.iter().enumerate() {
                assert_close(*s, -2.25, 1e-3, &format!("{r}x{c} dc-only sample {i}"));
            }
        }
    }

    /// I.7.2 equation (I.2) states the inverse basis explicitly: a unit
    /// coefficient at index `n > 0` must produce `sqrt(2) * cos(pi*n/s *
    /// (k + 1/2))`, and at `n == 0` the constant 1. Checked against the closed
    /// form rather than against the forward transform, so a matched pair of
    /// wrong scale factors cannot hide.
    #[test]
    fn i72_impulse_response_matches_the_closed_form() {
        for &s in &LENGTHS {
            for n in 0..s {
                let mut v = vec![0.0f32; s];
                v[n] = 1.0;
                idct_1d(&mut v);
                for (k, got) in v.iter().enumerate() {
                    let expected = if n == 0 {
                        1.0f64
                    } else {
                        let angle =
                            core::f64::consts::PI * (n as f64) / (s as f64) * ((k as f64) + 0.5);
                        core::f64::consts::SQRT_2 * angle.cos()
                    };
                    assert_close(
                        *got,
                        expected as f32,
                        1e-4,
                        &format!("idct_1d({s}) impulse {n} sample {k}"),
                    );
                }
            }
        }
    }

    /// I.7.2 equation (I.1) evaluated directly. Proves the forward wrapper's
    /// `1/sqrt(s)` and, together with the test above, that the two wrappers are
    /// not merely each other's inverse.
    #[test]
    fn i72_forward_matches_the_closed_form() {
        let mut rng = Lcg::new(0x51de_8a1a);
        for &s in &LENGTHS {
            let input: Vec<f32> = (0..s).map(|_| rng.next(1.0)).collect();
            let mut got = input.clone();
            dct_1d(&mut got);
            for (k, out) in got.iter().enumerate() {
                let scale = if k == 0 {
                    1.0
                } else {
                    core::f64::consts::SQRT_2
                } / (s as f64);
                let mut acc = 0.0f64;
                for (n, x) in input.iter().enumerate() {
                    let angle =
                        core::f64::consts::PI * (k as f64) / (s as f64) * ((n as f64) + 0.5);
                    acc += f64::from(*x) * angle.cos();
                }
                assert_close(
                    *out,
                    (scale * acc) as f32,
                    1e-4,
                    &format!("dct_1d({s}) coefficient {k}"),
                );
            }
        }
    }

    /// `IDCT_2D(DCT_2D(x)) == x` for every `(R, C)` in Table I.1.
    ///
    /// Proves that the leading conditional transpose of `IDCT_2D`, its two
    /// `ColumnIDCT` passes and the transpose between them are mutually
    /// consistent with the forward pipeline — three orientation decisions in
    /// five lines of I.7.3, and a rectangular shape catches a swap that a
    /// square one cannot.
    #[test]
    fn i73_round_trips_every_table_i1_shape() {
        let mut rng = Lcg::new(0x2bad_1dea);
        for &(r, c) in &TABLE_I1_SHAPES {
            let samples: Vec<f32> = (0..r * c).map(|_| rng.next(1.0)).collect();
            let coeffs = dct_2d_raw(&samples, r, c);
            let (cr, cc) = coeff_dims(r, c);
            assert_eq!(coeffs.len(), cr * cc, "{r}x{c} coefficient count");
            let back = idct_2d_raw(&coeffs, r, c);
            assert_slice_close(&back, &samples, 2e-3, &format!("{r}x{c} round trip"));
        }
    }

    /// The contiguous pipeline preserves the original column-first evaluation
    /// exactly for every Table I.1 shape, including coefficient storage order
    /// and floating-point rounding.
    #[test]
    fn i73_contiguous_forward_matches_column_first_reference() {
        let mut rng = Lcg::new(0xc017_1d17);
        for &(rows, cols) in &TABLE_I1_SHAPES {
            let samples: Vec<f32> = (0..rows * cols).map(|_| rng.next(1.0)).collect();
            let got = dct_2d_raw(&samples, rows, cols);

            let mut reference = samples;
            let mut scratch = vec![0.0f32; rows * cols];
            column_dct(&mut reference, rows, cols);
            transpose_into(&reference, &mut scratch, rows, cols);
            column_dct(&mut scratch, cols, rows);
            if cols > rows {
                transpose_into(&scratch, &mut reference, cols, rows);
            } else {
                reference.copy_from_slice(&scratch);
            }

            assert_slice_close(
                &got,
                &reference,
                0.0,
                &format!("{rows}x{cols} contiguous/column-first coefficients"),
            );
        }
    }

    /// The inverse pipeline preserves I.7.3's column-first evaluation exactly
    /// for every Table I.1 shape: `IDCT_2D` through the lane-batched column
    /// passes equals the same passes run one scalar column at a time.
    #[test]
    fn i73_inverse_matches_column_first_reference() {
        let mut rng = Lcg::new(0x1d17_c017);
        for &(rows, cols) in &TABLE_I1_SHAPES {
            let coeffs: Vec<f32> = (0..rows * cols).map(|_| rng.next(1.0)).collect();
            let got = idct_2d_raw(&coeffs, rows, cols);

            let n = rows * cols;
            let mut reference = vec![0.0f32; n];
            let mut scratch = vec![0.0f32; n];
            if cols > rows {
                transpose_into(&coeffs, &mut scratch, rows, cols);
            } else {
                scratch.copy_from_slice(&coeffs);
            }
            column_pass_scalar(&mut scratch, cols, rows, false);
            transpose_into(&scratch, &mut reference, cols, rows);
            column_pass_scalar(&mut reference, rows, cols, false);

            assert_slice_close(
                &got,
                &reference,
                0.0,
                &format!("{rows}x{cols} lane/column-first samples"),
            );
        }
    }

    /// Every lane width runs the identical operation sequence: for each
    /// butterfly length and both directions, a pass over `wide` lanes is
    /// bit-for-bit (`to_bits`, so signed zeros count) equal to the scalar
    /// pass over the same matrix. This is the invariant that lets `simd` and
    /// non-`simd` builds emit byte-identical codestreams.
    #[cfg(feature = "simd")]
    #[test]
    fn lane_widths_are_bit_identical_to_scalar() {
        let mut rng = Lcg::new(0x5ca1_ab1e);
        for &rows in &[1usize, 2, 4, 8, 16, 32, 64, 128, 256] {
            for &cols in &[4usize, 8, 16, 32, 64] {
                for forward in [true, false] {
                    let rounds = if rows >= 128 { 2 } else { 4 };
                    for round in 0..rounds {
                        let amplitude = if round % 2 == 0 { 1.0 } else { 4096.0 };
                        let base: Vec<f32> =
                            (0..rows * cols).map(|_| rng.next(amplitude)).collect();
                        let mut scalar = base.clone();
                        if rows <= MAX_SMALL_BUTTERFLY_LENGTH {
                            if forward {
                                column_pass_small_lanes::<f32, true>(&mut scalar, rows, cols);
                            } else {
                                column_pass_small_lanes::<f32, false>(&mut scalar, rows, cols);
                            }
                        } else {
                            large_scalar::column_pass_large(&mut scalar, rows, cols, forward);
                        }
                        let mut four = base.clone();
                        if rows <= MAX_SMALL_BUTTERFLY_LENGTH {
                            if forward {
                                column_pass_small_lanes::<wide::f32x4, true>(&mut four, rows, cols);
                            } else {
                                column_pass_small_lanes::<wide::f32x4, false>(
                                    &mut four, rows, cols,
                                );
                            }
                        } else {
                            large_f32x4::column_pass_large(&mut four, rows, cols, forward);
                        }
                        let mut dispatched = base.clone();
                        column_pass(&mut dispatched, rows, cols, forward);
                        let mut variants = vec![("f32x4", four), ("dispatched", dispatched)];
                        if cols.is_multiple_of(8) {
                            let mut eight = base.clone();
                            if rows <= MAX_SMALL_BUTTERFLY_LENGTH {
                                if forward {
                                    column_pass_small_lanes::<wide::f32x8, true>(
                                        &mut eight, rows, cols,
                                    );
                                } else {
                                    column_pass_small_lanes::<wide::f32x8, false>(
                                        &mut eight, rows, cols,
                                    );
                                }
                            } else {
                                large_f32x8::column_pass_large(&mut eight, rows, cols, forward);
                            }
                            variants.push(("f32x8", eight));
                            #[cfg(target_arch = "x86_64")]
                            if crate::cpu::has_avx2() {
                                let mut wide256 = base;
                                // SAFETY: AVX2 support was just confirmed.
                                #[allow(unsafe_code)]
                                unsafe {
                                    avx2::column_pass_f32x8(&mut wide256, rows, cols, forward);
                                }
                                variants.push(("avx2", wide256));
                            }
                        }
                        for (name, values) in &variants {
                            for (i, (s, v)) in scalar.iter().zip(values.iter()).enumerate() {
                                assert_eq!(
                                    s.to_bits(),
                                    v.to_bits(),
                                    "{rows}x{cols} forward={forward} {name} cell {i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// 2-D `Dct64x64`, `Dct64x32`, and `Dct32x64` forward/inverse transforms:
    /// (a) dispatched (AVX2/SIMD) matches scalar column-first bit-for-bit,
    /// (b) forward->inverse roundtrip error < 1e-4, and
    /// (c) matches exact `f64` separable reference within < 1e-4.
    #[test]
    fn dct64_2d_shapes_verify_bit_identity_roundtrip_and_f64_reference() {
        let mut rng = Lcg::new(0x6464_3264);
        for &(rows, cols) in &[(64usize, 64usize), (64, 32), (32, 64)] {
            let n = rows * cols;
            let samples: Vec<f32> = (0..n).map(|_| rng.next(1.0)).collect();

            // Dispatched forward & inverse vs scalar reference (bit-identical).
            let coeffs = dct_2d_raw(&samples, rows, cols);
            let mut scalar_coeffs = samples.clone();
            let mut scratch = vec![0.0f32; n];
            column_dct(&mut scalar_coeffs, rows, cols);
            transpose_into(&scalar_coeffs, &mut scratch, rows, cols);
            column_dct(&mut scratch, cols, rows);
            if cols > rows {
                transpose_into(&scratch, &mut scalar_coeffs, cols, rows);
            } else {
                scalar_coeffs.copy_from_slice(&scratch);
            }
            for (i, (g, s)) in coeffs.iter().zip(scalar_coeffs.iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    s.to_bits(),
                    "{rows}x{cols} forward bit-identity cell {i}"
                );
            }

            let back = idct_2d_raw(&coeffs, rows, cols);
            assert_slice_close(&back, &samples, 1e-4, &format!("{rows}x{cols} roundtrip"));

            // Compare IDCT_2D against exact f64 separable DCT-III + sqrt(R*C).
            let (cr, cc) = coeff_dims(rows, cols);
            let mut f64_ref = vec![0.0f32; n];
            let mut tmp = vec![0.0f32; n];
            if cols > rows {
                transpose_into(&coeffs, &mut tmp, cr, cc);
            } else {
                tmp.copy_from_slice(&coeffs);
            }
            // Column pass over `cols x rows`: length `cols` down each of `rows` cols.
            let mut col_in = vec![0.0f32; cols.max(rows)];
            let mut col_out = vec![0.0f32; cols.max(rows)];
            let scale_c = (cols as f32).sqrt();
            for c in 0..rows {
                for r in 0..cols {
                    col_in[r] = tmp[r * rows + c];
                }
                dct3_naive(&col_in[..cols], &mut col_out[..cols], cols);
                for r in 0..cols {
                    tmp[r * rows + c] = col_out[r] * scale_c;
                }
            }
            transpose_into(&tmp, &mut f64_ref, cols, rows);
            let scale_r = (rows as f32).sqrt();
            for c in 0..cols {
                for r in 0..rows {
                    col_in[r] = f64_ref[r * cols + c];
                }
                dct3_naive(&col_in[..rows], &mut col_out[..rows], rows);
                for r in 0..rows {
                    f64_ref[r * cols + c] = col_out[r] * scale_r;
                }
            }
            assert_slice_close(
                &back,
                &f64_ref,
                1e-4,
                &format!("{rows}x{cols} vs f64 reference"),
            );
        }
    }

    /// Sample shapes the half-resolution inverse is exercised over: every
    /// plain-DCT shape with both dims in 8..=32, plus 64x64 (lane path at the
    /// largest butterfly half) and 128x128 (the scalar gather path,
    /// `rows/2 > MAX_BUTTERFLY_LENGTH`).
    const HALF_IDCT_SHAPES: [(usize, usize); 11] = [
        (8, 8),
        (16, 16),
        (32, 32),
        (16, 8),
        (8, 16),
        (32, 8),
        (8, 32),
        (32, 16),
        (16, 32),
        (64, 64),
        (128, 128),
    ];

    /// The raster-order 2x2 box mean of a row-major `rows x cols` sample
    /// matrix: the pixel-domain oracle the coefficient-domain fold must match.
    fn box_mean(samples: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let (hr, hc) = (rows / 2, cols / 2);
        let mut out = vec![0.0f32; hr * hc];
        for y in 0..hr {
            for x in 0..hc {
                let a = samples[2 * y * cols + 2 * x];
                let b = samples[2 * y * cols + 2 * x + 1];
                let c = samples[(2 * y + 1) * cols + 2 * x];
                let d = samples[(2 * y + 1) * cols + 2 * x + 1];
                out[y * hc + x] = (a + b + c + d) * 0.25;
            }
        }
        out
    }

    /// The fold identity is exact: the coefficient-domain half inverse equals
    /// the full normative inverse followed by the pixel-domain 2x2 mean, to
    /// f32 rounding, at small and large amplitudes, for every shape family
    /// (squares, both rectangle orientations, the dense-matrix lengths).
    ///
    /// This is the test that promotes the module-doc derivation from
    /// hand-verified-at-N<=4 to verified: the algebra has no size-dependent
    /// step, so passing at 8..128 pins it everywhere.
    #[test]
    fn half_idct_matches_the_box_average_of_the_full_idct() {
        let mut rng = Lcg::new(0xf01d_ed01);
        for &(rows, cols) in &HALF_IDCT_SHAPES {
            for round in 0..4 {
                let amplitude = if round % 2 == 0 { 1.0 } else { 4096.0 };
                let coeffs: Vec<f32> = (0..rows * cols).map(|_| rng.next(amplitude)).collect();
                let full = idct_2d_raw(&coeffs, rows, cols);
                let want = box_mean(&full, rows, cols);
                let got = half_idct_2d_raw(&coeffs, rows, cols);
                assert_eq!(got.len(), want.len(), "{rows}x{cols} half sample count");
                let peak = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
                assert_slice_close(
                    &got,
                    &want,
                    3e-5 * peak,
                    &format!("{rows}x{cols} amp {amplitude} half samples"),
                );
            }
        }
    }

    /// `Y_0 = X_0` on both axes and the normative half-length inverse maps a
    /// DC-only block to a constant equal to DC (the same property the full
    /// inverse pins at `dct.rs`'s module docs), so a DC-only block's half
    /// reconstruction is that constant too. Guards the `sqrt(half)` scale.
    #[test]
    fn half_idct_of_dc_only_is_the_dc_constant() {
        for &(rows, cols) in &HALF_IDCT_SHAPES {
            let mut coeffs = vec![0.0f32; rows * cols];
            coeffs[0] = 3.25;
            for (i, s) in half_idct_2d_raw(&coeffs, rows, cols).iter().enumerate() {
                assert_close(*s, 3.25, 1e-5, &format!("{rows}x{cols} dc cell {i}"));
            }
        }
    }

    /// The half column pass keeps the full pipeline's lane contract: every
    /// lane width (and the AVX2 entry, on hosts that have it) is bit-for-bit
    /// equal to the scalar pass over the same matrix, stale tail rows
    /// included.
    #[cfg(feature = "simd")]
    #[test]
    fn half_lane_widths_are_bit_identical_to_scalar() {
        let mut rng = Lcg::new(0x0f_a11ed);
        for &rows in &[2usize, 4, 8, 16, 32, 64, 128, 256] {
            for &cols in &[4usize, 8, 16, 32] {
                let rounds = if rows >= 128 { 2 } else { 4 };
                for round in 0..rounds {
                    let amplitude = if round % 2 == 0 { 1.0 } else { 4096.0 };
                    let base: Vec<f32> = (0..rows * cols).map(|_| rng.next(amplitude)).collect();
                    let mut scalar = base.clone();
                    if rows / 2 <= MAX_SMALL_BUTTERFLY_LENGTH {
                        half_column_pass_small_lanes::<f32>(&mut scalar, rows, cols);
                    } else {
                        large_scalar::half_column_pass_large(&mut scalar, rows, cols);
                    }
                    let mut four = base.clone();
                    if rows / 2 <= MAX_SMALL_BUTTERFLY_LENGTH {
                        half_column_pass_small_lanes::<wide::f32x4>(&mut four, rows, cols);
                    } else {
                        large_f32x4::half_column_pass_large(&mut four, rows, cols);
                    }
                    let mut dispatched = base.clone();
                    half_column_pass(&mut dispatched, rows, cols);
                    let mut variants = vec![("f32x4", four), ("dispatched", dispatched)];
                    if cols.is_multiple_of(8) {
                        let mut eight = base.clone();
                        if rows / 2 <= MAX_SMALL_BUTTERFLY_LENGTH {
                            half_column_pass_small_lanes::<wide::f32x8>(&mut eight, rows, cols);
                        } else {
                            large_f32x8::half_column_pass_large(&mut eight, rows, cols);
                        }
                        variants.push(("f32x8", eight));
                        #[cfg(target_arch = "x86_64")]
                        if crate::cpu::has_avx2() {
                            let mut wide256 = base;
                            // SAFETY: AVX2 support was just confirmed.
                            #[allow(unsafe_code)]
                            unsafe {
                                avx2::half_column_pass_f32x8(&mut wide256, rows, cols);
                            }
                            variants.push(("avx2", wide256));
                        }
                    }
                    for (name, values) in &variants {
                        for (i, (s, v)) in scalar
                            .iter()
                            .zip(values.iter())
                            .take(rows / 2 * cols)
                            .enumerate()
                        {
                            assert_eq!(
                                s.to_bits(),
                                v.to_bits(),
                                "{rows}x{cols} {name} half cell {i}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// When the partner region is zero the low-pass quarter route agrees with
    /// the exact fused fold to rounding (~1e-6 relative; the two orderings
    /// are deliberately not bit-identical — the weight lands on a different
    /// side of the horizontal inverse).
    #[test]
    fn lowpass_agrees_with_the_exact_fold_when_the_high_region_is_zero() {
        let mut rng = Lcg::new(0x0100_9a55);
        for &(rows, cols) in &HALF_IDCT_SHAPES {
            let (cr, cc) = coeff_dims(rows, cols);
            let mut coeffs = vec![0.0f32; rows * cols];
            for y in 0..cr / 2 {
                for x in 0..cc / 2 {
                    coeffs[y * cc + x] = rng.next(64.0);
                }
            }
            let mut fused = coeffs.clone();
            let mut scratch = vec![0.0f32; rows * cols];
            half_idct_2d_in_place(&mut fused, &mut scratch, rows, cols);
            let mut low = coeffs;
            lowpass_half_idct_2d_in_place(&mut low, &mut scratch, rows, cols);
            let hn = (rows / 2) * (cols / 2);
            let peak = fused[..hn].iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert_slice_close(
                &low[..hn],
                &fused[..hn],
                1e-5 * peak,
                &format!("{rows}x{cols} lowpass vs fused"),
            );
        }
    }

    /// Three successive octaves of the fold multiply a surviving low index by
    /// `cos(pi*j/(2N)) * cos(pi*j/N) * cos(2*pi*j/N)`, which is I.8's
    /// `1 / ScaleF(j, N)` — the shipped Dirichlet identity, one octave at a
    /// time. Ties the fold table to a constant the LF path already probes end
    /// to end.
    #[test]
    fn fold_weights_compose_to_the_scale_f_reciprocal() {
        for &n in &[8usize, 16, 32, 64, 128, 256] {
            for j in 0..n / 8 {
                let product = f64::from(fold_weights(n)[j][0])
                    * f64::from(fold_weights(n / 2)[j][0])
                    * f64::from(fold_weights(n / 4)[j][0]);
                let scale = f64::from(crate::varblock::scale_f(j, n / 8));
                assert!(
                    (product * scale - 1.0).abs() < 1e-5,
                    "n {n} j {j}: fold product {product} vs 1/ScaleF {}",
                    1.0 / scale
                );
            }
        }
    }

    /// Coefficient matrices are landscape for every Table I.1 shape: the
    /// coefficient array of a portrait varblock is the transpose of its sample
    /// array's shape. Storage-order statement, not a value statement.
    #[test]
    fn coefficient_shape_is_always_landscape() {
        for &(r, c) in &TABLE_I1_SHAPES {
            let (cr, cc) = coeff_dims(r, c);
            assert!(cr <= cc, "{r}x{c} coefficients {cr}x{cc} are not landscape");
            assert_eq!((cr, cc), (r.min(c), r.max(c)), "{r}x{c} coefficient dims");
        }
    }

    /// Storage-order snapshot for the two rectangular 8x16 families.
    ///
    /// In the landscape coefficient matrix the *column* index `x` selects the
    /// frequency of whichever axis has length `max(R, C)`. For DCT16x8 that is
    /// the vertical axis, so coefficient `(x = 1, y = 0)` must vary down the
    /// block and be constant across it; for DCT8x16 it is the horizontal axis
    /// and the pattern is transposed. A row/column swap anywhere in `IDCT_2D`
    /// flips exactly this and nothing that a round trip would notice.
    #[test]
    fn layout_landscape_column_index_selects_the_long_axis() {
        // DCT16x8: 16 rows x 8 columns of samples, 8 x 16 coefficients.
        let mut coeffs = vec![0.0f32; 8 * 16];
        coeffs[1] = 1.0; // (x, y) = (1, 0)
        let tall = idct_2d_raw(&coeffs, 16, 8);
        for row in 0..16 {
            for col in 1..8 {
                assert_close(
                    tall[row * 8 + col],
                    tall[row * 8],
                    1e-5,
                    "DCT16x8 must be constant along a row",
                );
            }
        }
        assert!(
            (tall[0] - tall[15 * 8]).abs() > 1.0,
            "DCT16x8 must vary down the block"
        );

        // DCT8x16: 8 rows x 16 columns of samples, also 8 x 16 coefficients.
        let wide = idct_2d_raw(&coeffs, 8, 16);
        for row in 1..8 {
            for col in 0..16 {
                assert_close(
                    wide[row * 16 + col],
                    wide[col],
                    1e-5,
                    "DCT8x16 must be constant down a column",
                );
            }
        }
        assert!(
            (wide[0] - wide[15]).abs() > 1.0,
            "DCT8x16 must vary across the block"
        );
    }

    /// `transpose` is an involution and moves `(r, c)` to `(c, r)`.
    #[test]
    fn transpose_round_trips() {
        let src: Vec<f32> = (0..4 * 6).map(|i| i as f32).collect();
        let t = transpose(&src, 4, 6);
        assert_eq!(t.len(), 24);
        for r in 0..4 {
            for c in 0..6 {
                assert_close(t[c * 4 + r], src[r * 6 + c], 0.0, "transpose entry");
            }
        }
        assert_slice_close(&transpose(&t, 6, 4), &src, 0.0, "double transpose");
    }

    /// `idct_2d_into` (which uses the in-register AVX2 8x8 path and tiled 8x8
    /// AVX2 transpose on AVX2 hosts) matches `idct_2d_in_place` bit for bit on
    /// 8x8 and rectangular/larger Table I.1 shapes.
    #[test]
    fn idct_2d_into_matches_in_place_bitwise() {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            #[allow(clippy::cast_precision_loss)]
            let v = ((state >> 8) as f32 / 8_388_608.0) - 1.0;
            v
        };
        for &(rows, cols) in &[
            (8, 8),
            (8, 16),
            (16, 8),
            (16, 16),
            (8, 32),
            (32, 8),
            (16, 32),
            (32, 16),
            (32, 32),
        ] {
            let n = rows * cols;
            let coeffs: Vec<f32> = (0..n).map(|_| next()).collect();
            let mut expected = coeffs.clone();
            let mut scratch_ref = vec![0.0f32; n];
            idct_2d_in_place(&mut expected, &mut scratch_ref, rows, cols);

            let mut actual = vec![0.0f32; n];
            let mut scratch = vec![0.0f32; n];
            idct_2d_into(&coeffs, rows, cols, &mut actual, &mut scratch);

            for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "idct_2d_into {rows}x{cols} mismatch at {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn dct_2d_into_matches_dct_2d_in_place_bit_for_bit() {
        for &(rows, cols) in &[
            (8usize, 8usize),
            (8, 16),
            (16, 8),
            (16, 16),
            (8, 32),
            (32, 8),
            (16, 32),
            (32, 16),
            (32, 32),
        ] {
            let n = rows * cols;
            let samples: Vec<f32> = (0..n)
                .map(|i| (i as f32 * 0.37).sin() * 1.3 + (i as f32 * 0.11).cos() * 0.7)
                .collect();
            let mut expected = samples.clone();
            let mut scratch = vec![0.0f32; n];
            dct_2d_in_place(&mut expected, &mut scratch, rows, cols);

            let mut actual = vec![0.0f32; n];
            dct_2d_into(&samples, rows, cols, &mut actual, &mut scratch);

            for (i, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "dct_2d_into {rows}x{cols} mismatch at {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn idct_8x8_dc_only_sample_matches_idct_2d_bitwise() {
        let mut coeffs = [0.0f32; 64];
        let mut out = [0.0f32; 64];
        let mut scratch = [0.0f32; 64];
        for dc in [
            0.0f32,
            1.0,
            -1.0,
            0.123_456_7,
            -0.987_654_3,
            42.5,
            1e-20,
            -1e-20,
            1e10,
        ] {
            coeffs[0] = dc;
            idct_2d_into(&coeffs, 8, 8, &mut out, &mut scratch);
            let fast = idct_8x8_dc_only_sample(dc);
            for (i, &sample) in out.iter().enumerate() {
                assert_eq!(
                    fast.to_bits(),
                    sample.to_bits(),
                    "dc={dc} mismatch at {i}: {fast} vs {sample}"
                );
            }
        }
    }
}
