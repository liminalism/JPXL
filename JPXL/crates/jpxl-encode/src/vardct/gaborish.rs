//! Approximate inverse of the J.3 Gabor-like transform (slice 20).
//!
//! The decoder applies a normalized 3×3 kernel with default weights
//! `w1 = 0.115169525`, `w2 = 0.061248592`. The encoder undoes that filter
//! before DCT so that decoder Gaborish restores the intended samples.
//!
//! The exact inverse of a space-varying mirror-boundary convolution is a
//! large sparse solve. This module uses a fixed number of Jacobi iterations
//! against the same kernel, which is enough for the lossy Part 3 peak-error
//! class when the planner enables gaborish. Bit-exact recovery is not claimed.

/// Table J.1 default edge weight.
pub const DEFAULT_GAB_WEIGHT1: f32 = 0.115_169_525;
/// Table J.1 default corner weight.
pub const DEFAULT_GAB_WEIGHT2: f32 = 0.061_248_592;

/// Normalized Gabor kernel (weights already sum to 1).
#[derive(Debug, Clone, Copy)]
pub struct GaborKernel {
    /// Centre weight.
    pub centre: f32,
    /// Edge weight (4-neighbour).
    pub edge: f32,
    /// Corner weight.
    pub corner: f32,
}

impl GaborKernel {
    /// Builds the normalized kernel from unnormalized `weight1` / `weight2`.
    #[must_use]
    pub fn new(weight1: f32, weight2: f32) -> Option<Self> {
        let unnorm = 1.0 + 4.0 * weight1 + 4.0 * weight2;
        if !unnorm.is_finite() || unnorm == 0.0 {
            return None;
        }
        let scale = 1.0 / unnorm;
        Some(Self {
            centre: scale,
            edge: weight1 * scale,
            corner: weight2 * scale,
        })
    }

    /// Default Table J.1 kernel.
    #[must_use]
    pub fn default_j1() -> Self {
        Self::new(DEFAULT_GAB_WEIGHT1, DEFAULT_GAB_WEIGHT2).expect("default weights are legal")
    }

    fn weight_at(self, dx: i32, dy: i32) -> f32 {
        let adx = dx.unsigned_abs();
        let ady = dy.unsigned_abs();
        match (adx, ady) {
            (0, 0) => self.centre,
            (1, 0) | (0, 1) => self.edge,
            (1, 1) => self.corner,
            _ => 0.0,
        }
    }
}

/// Forward J.3 convolution (mirror edges) for testing inverse quality.
///
/// With `simd`, the interior (no edge mirror) is evaluated in `f32x4` lanes
/// (Opt-P leaf). Boundary rows/columns stay scalar.
pub fn gaborish_forward(
    input: &[f32],
    width: usize,
    height: usize,
    kernel: GaborKernel,
) -> Vec<f32> {
    let mut out = vec![0.0f32; width.saturating_mul(height)];
    if width == 0 || height == 0 {
        return out;
    }

    // Boundary: full scalar path with mirror.
    for y in 0..height {
        for x in 0..width {
            let on_edge = x == 0 || y == 0 || x + 1 == width || y + 1 == height;
            if !on_edge {
                continue;
            }
            let mut acc = 0.0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let sx = mirror1d(i32::try_from(x).unwrap_or(i32::MAX) + dx, width);
                    let sy = mirror1d(i32::try_from(y).unwrap_or(i32::MAX) + dy, height);
                    let sample = input
                        .get(sy.saturating_mul(width).saturating_add(sx))
                        .copied()
                        .unwrap_or(0.0);
                    acc += kernel.weight_at(dx, dy) * sample;
                }
            }
            if let Some(slot) = out.get_mut(y.saturating_mul(width).saturating_add(x)) {
                *slot = acc;
            }
        }
    }

    // Interior: no mirror needed (neighbours are in-bounds).
    if height >= 3 && width >= 3 {
        #[cfg(feature = "simd")]
        {
            gaborish_forward_interior_simd(input, width, height, kernel, &mut out);
        }
        #[cfg(not(feature = "simd"))]
        {
            gaborish_forward_interior_scalar(input, width, height, kernel, &mut out);
        }
    }
    out
}

#[cfg(not(feature = "simd"))]
fn gaborish_forward_interior_scalar(
    input: &[f32],
    width: usize,
    height: usize,
    kernel: GaborKernel,
    out: &mut [f32],
) {
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let mut acc = 0.0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let sx = x.saturating_add_signed(dx as isize);
                    let sy = y.saturating_add_signed(dy as isize);
                    let sample = input
                        .get(sy.saturating_mul(width).saturating_add(sx))
                        .copied()
                        .unwrap_or(0.0);
                    acc += kernel.weight_at(dx, dy) * sample;
                }
            }
            if let Some(slot) = out.get_mut(y.saturating_mul(width).saturating_add(x)) {
                *slot = acc;
            }
        }
    }
}

#[cfg(feature = "simd")]
fn gaborish_forward_interior_simd(
    input: &[f32],
    width: usize,
    height: usize,
    kernel: GaborKernel,
    out: &mut [f32],
) {
    use wide::f32x4;
    let c = f32x4::splat(kernel.centre);
    let e = f32x4::splat(kernel.edge);
    let k = f32x4::splat(kernel.corner);
    for y in 1..height.saturating_sub(1) {
        let mut x = 1usize;
        let x_end = width.saturating_sub(1);
        while x + 4 <= x_end {
            // Load 3×6 window rows at y-1,y,y+1 starting at x-1 (6 samples for 4 outputs).
            let load = |row: usize, col: usize| -> f32x4 {
                let base = row.saturating_mul(width).saturating_add(col);
                f32x4::new([
                    input.get(base).copied().unwrap_or(0.0),
                    input.get(base + 1).copied().unwrap_or(0.0),
                    input.get(base + 2).copied().unwrap_or(0.0),
                    input.get(base + 3).copied().unwrap_or(0.0),
                ])
            };
            // For outputs at x..x+3, centre samples are input[y][x..x+3].
            let mid = load(y, x);
            let north = load(y - 1, x);
            let south = load(y + 1, x);
            let west = load(y, x - 1);
            let east = load(y, x + 1);
            let nw = load(y - 1, x - 1);
            let ne = load(y - 1, x + 1);
            let sw = load(y + 1, x - 1);
            let se = load(y + 1, x + 1);
            let acc = mid * c + (north + south + west + east) * e + (nw + ne + sw + se) * k;
            let a = acc.to_array();
            for (i, &val) in a.iter().enumerate() {
                if let Some(slot) = out.get_mut(y.saturating_mul(width).saturating_add(x + i)) {
                    *slot = val;
                }
            }
            x += 4;
        }
        // Tail interior columns.
        while x < x_end {
            let mut acc = 0.0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let sx = x.saturating_add_signed(dx as isize);
                    let sy = y.saturating_add_signed(dy as isize);
                    let sample = input
                        .get(sy.saturating_mul(width).saturating_add(sx))
                        .copied()
                        .unwrap_or(0.0);
                    acc += kernel.weight_at(dx, dy) * sample;
                }
            }
            if let Some(slot) = out.get_mut(y.saturating_mul(width).saturating_add(x)) {
                *slot = acc;
            }
            x += 1;
        }
    }
}

/// Compact octant-symmetric 5×5 Tikhonov-regularized Wiener inverse of a J.3
/// `GaborKernel`.
///
/// Minimizes $\iint (|H(\omega) G(\omega) - 1|^2 + \mu (2 - \cos\omega_x -
/// \cos\omega_y)^2 |G(\omega)|^2)\,d\omega$ subject to exact DC preservation
/// $G(0, 0) = 1.0$. With $\mu = 0.045$, worst-case Nyquist gain across
/// $[-\pi, \pi]^2$ is $\le 1.35\times$ (vs $2.26\times$ unregularized) and
/// impulse support is strictly bounded to radius $\le 2$ pixels ($5\times 5$).
#[derive(Debug, Clone, Copy)]
pub struct WienerKernel5x5 {
    /// Tap `(0, 0)` (multiplicity 1).
    pub h00: f32,
    /// Taps `(±1, 0), (0, ±1)` (multiplicity 4).
    pub h10: f32,
    /// Taps `(±1, ±1)` (multiplicity 4).
    pub h11: f32,
    /// Taps `(±2, 0), (0, ±2)` (multiplicity 4).
    pub h20: f32,
    /// Taps `(±2, ±1), (±1, ±2)` (multiplicity 8).
    pub h21: f32,
    /// Taps `(±2, ±2)` (multiplicity 4).
    pub h22: f32,
}

impl WienerKernel5x5 {
    /// Builds the Tikhonov-regularized 5×5 Wiener inverse for `kernel`.
    #[must_use]
    pub fn for_kernel(kernel: GaborKernel, mu: f64) -> Self {
        const GRID: usize = 32;
        const MULT: [f64; 5] = [4.0, 4.0, 4.0, 8.0, 4.0];

        let c = f64::from(kernel.centre);
        let e = f64::from(kernel.edge);
        let k = f64::from(kernel.corner);

        let mut a = [[0.0f64; 5]; 5];
        let mut b = [0.0f64; 5];

        for iy in 0..=GRID {
            let wy_weight = if iy == 0 || iy == GRID { 0.5 } else { 1.0 };
            let wy = core::f64::consts::PI * (iy as f64) / (GRID as f64);
            let cy1 = wy.cos();
            let cy2 = (2.0 * wy).cos();
            for ix in 0..=GRID {
                let wx_weight = if ix == 0 || ix == GRID { 0.5 } else { 1.0 };
                let q_weight = wx_weight * wy_weight;
                let wx = core::f64::consts::PI * (ix as f64) / (GRID as f64);
                let cx1 = wx.cos();
                let cx2 = (2.0 * wx).cos();

                let h_w = c + 2.0 * e * (cx1 + cy1) + 4.0 * k * cx1 * cy1;
                let lap = 2.0 - cx1 - cy1;
                let pen = mu * lap * lap;
                let w_tot = h_w * h_w + pen;
                let rhs = h_w - w_tot;

                let basis = [
                    2.0 * (cx1 + cy1) - MULT[0],
                    4.0 * cx1 * cy1 - MULT[1],
                    2.0 * (cx2 + cy2) - MULT[2],
                    4.0 * (cx2 * cy1 + cx1 * cy2) - MULT[3],
                    4.0 * cx2 * cy2 - MULT[4],
                ];
                for (row_i, (&bi, (a_row, b_slot))) in
                    basis.iter().zip(a.iter_mut().zip(b.iter_mut())).enumerate()
                {
                    *b_slot += q_weight * rhs * bi;
                    for (col_j, &bj) in basis.iter().enumerate().skip(row_i) {
                        if let Some(cell) = a_row.get_mut(col_j) {
                            *cell += q_weight * w_tot * bi * bj;
                        }
                    }
                }
            }
        }
        for i in 0..5 {
            for j in 0..i {
                let sym = a.get(j).and_then(|r| r.get(i)).copied().unwrap_or(0.0);
                if let Some(cell) = a.get_mut(i).and_then(|r| r.get_mut(j)) {
                    *cell = sym;
                }
            }
        }

        let u = solve_5x5(a, b);
        let h00 = 1.0
            - (MULT[0] * u[0] + MULT[1] * u[1] + MULT[2] * u[2] + MULT[3] * u[3] + MULT[4] * u[4]);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "5x5 FIR weights are O(1) filter taps narrowed to f32"
        )]
        Self {
            h00: h00 as f32,
            h10: u[0] as f32,
            h11: u[1] as f32,
            h20: u[2] as f32,
            h21: u[3] as f32,
            h22: u[4] as f32,
        }
    }

    /// Evaluates the 2D frequency response $G(\omega_x, \omega_y)$.
    #[must_use]
    pub fn response_at(self, wx: f64, wy: f64) -> f64 {
        let (cx1, cy1) = (wx.cos(), wy.cos());
        let (cx2, cy2) = ((2.0 * wx).cos(), (2.0 * wy).cos());
        f64::from(self.h00)
            + 2.0 * f64::from(self.h10) * (cx1 + cy1)
            + 4.0 * f64::from(self.h11) * cx1 * cy1
            + 2.0 * f64::from(self.h20) * (cx2 + cy2)
            + 4.0 * f64::from(self.h21) * (cx2 * cy1 + cx1 * cy2)
            + 4.0 * f64::from(self.h22) * cx2 * cy2
    }

    #[inline]
    fn weight_at(self, dx: i32, dy: i32) -> f32 {
        let a = dx.unsigned_abs();
        let b = dy.unsigned_abs();
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        match (lo, hi) {
            (0, 0) => self.h00,
            (0, 1) => self.h10,
            (1, 1) => self.h11,
            (0, 2) => self.h20,
            (1, 2) => self.h21,
            (2, 2) => self.h22,
            _ => 0.0,
        }
    }
}

fn solve_5x5(mut a: [[f64; 5]; 5], mut b: [f64; 5]) -> [f64; 5] {
    for k in 0..5 {
        let mut pivot_row = k;
        let mut pivot_abs = a.get(k).and_then(|r| r.get(k)).map_or(0.0, |v| v.abs());
        for (r, row) in a.iter().enumerate().skip(k + 1) {
            let v = row.get(k).map_or(0.0, |x| x.abs());
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs < 1e-15 {
            return [0.0; 5];
        }
        if pivot_row != k {
            a.swap(k, pivot_row);
            b.swap(k, pivot_row);
        }
        let diag = a.get(k).and_then(|r| r.get(k)).copied().unwrap_or(1.0);
        let bk = b.get(k).copied().unwrap_or(0.0);
        let pivot_vals = a.get(k).copied().unwrap_or([0.0; 5]);
        for r in (k + 1)..5 {
            let factor = a.get(r).and_then(|row| row.get(k)).copied().unwrap_or(0.0) / diag;
            if let Some(row) = a.get_mut(r) {
                for (c, &pv) in pivot_vals.iter().enumerate().skip(k) {
                    if let Some(cell) = row.get_mut(c) {
                        *cell -= factor * pv;
                    }
                }
            }
            if let Some(br) = b.get_mut(r) {
                *br -= factor * bk;
            }
        }
    }

    let mut x = [0.0f64; 5];
    for k in (0..5).rev() {
        let mut sum = b.get(k).copied().unwrap_or(0.0);
        if let Some(row) = a.get(k) {
            for c in (k + 1)..5 {
                sum -= row.get(c).copied().unwrap_or(0.0) * x.get(c).copied().unwrap_or(0.0);
            }
            let diag = row.get(k).copied().unwrap_or(1.0);
            if let Some(xk) = x.get_mut(k) {
                *xk = sum / diag;
            }
        }
    }
    x
}

/// Preconditions one plane with [`WienerKernel5x5`] (`mu = 0.065`, peak gain
/// `<= 1.35x`) and clamps each sample to its local 3×3 `[min - margin,
/// max + margin]` envelope (`margin = 0.18 * (max - min)`) so sharp step edges
/// never pre-ring into flat backgrounds.
#[must_use]
pub fn gaborish_precondition_plane(
    plane: &[f32],
    width: usize,
    height: usize,
    kernel: GaborKernel,
) -> Vec<f32> {
    gaborish_precondition_plane_with(plane, width, height, kernel, None)
}

/// [`gaborish_precondition_plane`] spreading independent 64-row bands across
/// `executor`. Bit-identical to [`gaborish_precondition_plane`] at any worker
/// count.
#[must_use]
pub fn gaborish_precondition_plane_with(
    plane: &[f32],
    width: usize,
    height: usize,
    kernel: GaborKernel,
    executor: Option<&crate::EncodeExecutor>,
) -> Vec<f32> {
    const BAND_ROWS: usize = 64;
    let n = width.saturating_mul(height);
    if width == 0 || height == 0 || plane.len() < n {
        return plane.to_vec();
    }
    let wiener = WienerKernel5x5::for_kernel(kernel, 0.065);
    let mut out = vec![0.0f32; n];
    let has_interior = width >= 5 && height >= 5;
    let h00 = wiener.h00;
    let h10 = wiener.h10;
    let h11 = wiener.h11;
    let h20 = wiener.h20;
    let h21 = wiener.h21;
    let h22 = wiener.h22;

    type GaborBand<'a> = std::sync::Mutex<Option<(usize, &'a mut [f32])>>;
    let band_len = width.saturating_mul(BAND_ROWS).max(1);
    let bands: Vec<GaborBand<'_>> = out
        .chunks_mut(band_len)
        .enumerate()
        .map(|(i, sl)| std::sync::Mutex::new(Some((i * BAND_ROWS, sl))))
        .collect();

    let process_band = |index: usize| {
        let Some((y0, dst_band)) = bands.get(index).and_then(|m| m.lock().ok()?.take()) else {
            return;
        };
        let rows = dst_band.len() / width.max(1);
        for local_y in 0..rows {
            let y = y0 + local_y;
            let Some(dst) = dst_band.get_mut(local_y * width..(local_y + 1) * width) else {
                continue;
            };
            let interior_y = has_interior && y >= 2 && y + 2 < height;
            if interior_y
                && let (Some(rm2), Some(rm1), Some(r0), Some(rp1), Some(rp2)) = (
                    plane.get((y - 2) * width..(y - 1) * width),
                    plane.get((y - 1) * width..y * width),
                    plane.get(y * width..(y + 1) * width),
                    plane.get((y + 1) * width..(y + 2) * width),
                    plane.get((y + 2) * width..(y + 3) * width),
                )
            {
                for x in 2..(width - 2) {
                    if let (
                        Some(&[a0, a1, a2, a3, a4]),
                        Some(&[b0, b1, b2, b3, b4]),
                        Some(&[c0, c1, c2, c3, c4]),
                        Some(&[d0, d1, d2, d3, d4]),
                        Some(&[e0, e1, e2, e3, e4]),
                        Some(slot),
                    ) = (
                        rm2.get(x - 2..=x + 2),
                        rm1.get(x - 2..=x + 2),
                        r0.get(x - 2..=x + 2),
                        rp1.get(x - 2..=x + 2),
                        rp2.get(x - 2..=x + 2),
                        dst.get_mut(x),
                    ) {
                        let acc = h22 * (a0 + a4 + e0 + e4)
                            + h21 * (a1 + a3 + b0 + b4 + d0 + d4 + e1 + e3)
                            + h20 * (a2 + c0 + c4 + e2)
                            + h11 * (b1 + b3 + d1 + d3)
                            + h10 * (b2 + c1 + c3 + d2)
                            + h00 * c2;
                        let min3 = b1
                            .min(b2)
                            .min(b3)
                            .min(c1)
                            .min(c2)
                            .min(c3)
                            .min(d1)
                            .min(d2)
                            .min(d3);
                        let max3 = b1
                            .max(b2)
                            .max(b3)
                            .max(c1)
                            .max(c2)
                            .max(c3)
                            .max(d1)
                            .max(d2)
                            .max(d3);
                        let margin = 0.18 * (max3 - min3);
                        *slot = acc.clamp(min3 - margin, max3 + margin);
                    }
                }
            }
            let yi = i32::try_from(y).unwrap_or(i32::MAX);
            for (x, slot) in dst.iter_mut().enumerate() {
                if interior_y && x >= 2 && x + 2 < width {
                    continue;
                }
                let xi = i32::try_from(x).unwrap_or(i32::MAX);
                let mut acc = 0.0f32;
                let mut min3 = f32::INFINITY;
                let mut max3 = f32::NEG_INFINITY;
                for dy in -2i32..=2 {
                    let sy = mirror1d(yi.saturating_add(dy), height);
                    let row_base = sy.saturating_mul(width);
                    for dx in -2i32..=2 {
                        let sx = mirror1d(xi.saturating_add(dx), width);
                        let s = plane
                            .get(row_base.saturating_add(sx))
                            .copied()
                            .unwrap_or(0.0);
                        acc += wiener.weight_at(dx, dy) * s;
                        if (-1..=1).contains(&dx) && (-1..=1).contains(&dy) {
                            min3 = min3.min(s);
                            max3 = max3.max(s);
                        }
                    }
                }
                let margin = 0.18 * (max3 - min3);
                *slot = acc.clamp(min3 - margin, max3 + margin);
            }
        }
    };

    if let Some(executor) = executor {
        let _: core::result::Result<Vec<()>, core::convert::Infallible> =
            executor.map_ordered(bands.len(), |i| {
                process_band(i);
                Ok(())
            });
    } else {
        for i in 0..bands.len() {
            process_band(i);
        }
    }
    out
}

/// Precondition XYB planes for decoder Gaborish (default J.1 weights).
///
/// Call this **before** DCT when [`crate::vardct::plan::RestorationDecision::gaborish`]
/// is set. Uses a compact 5×5 Tikhonov-regularized Wiener filter (`<= 1.35x`
/// Nyquist gain) with local 3×3 edge-overshoot clamping.
#[must_use]
pub fn precondition_xyb_planes(
    y: &[f32],
    x: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    precondition_xyb_planes_with(y, x, b, width, height, None)
}

/// [`precondition_xyb_planes`] spreading independent 64-row bands across
/// `executor`. Bit-identical to [`precondition_xyb_planes`] at any worker count.
#[must_use]
pub fn precondition_xyb_planes_with(
    y: &[f32],
    x: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    executor: Option<&crate::EncodeExecutor>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let k = GaborKernel::default_j1();
    (
        gaborish_precondition_plane_with(y, width, height, k, executor),
        gaborish_precondition_plane_with(x, width, height, k, executor),
        gaborish_precondition_plane_with(b, width, height, k, executor),
    )
}

/// Approximate inverse: `iters` Jacobi steps starting from `filtered`.
///
/// Solves `K * x ≈ filtered` where `K` is the Gaborish convolution.
#[must_use]
pub fn gaborish_inverse(
    filtered: &[f32],
    width: usize,
    height: usize,
    kernel: GaborKernel,
    iters: usize,
) -> Vec<f32> {
    let n = width.saturating_mul(height);
    let mut x = filtered.to_vec();
    if x.len() != n {
        x.resize(n, 0.0);
    }
    let centre = kernel.centre;
    if centre == 0.0 {
        return x;
    }
    for _ in 0..iters {
        let kx = gaborish_forward(&x, width, height, kernel);
        #[cfg(feature = "simd")]
        {
            use wide::f32x4;
            let inv_c = f32x4::splat(1.0 / centre);
            let mut i = 0usize;
            while i + 4 <= n {
                let f4 = f32x4::new([
                    filtered.get(i).copied().unwrap_or(0.0),
                    filtered.get(i + 1).copied().unwrap_or(0.0),
                    filtered.get(i + 2).copied().unwrap_or(0.0),
                    filtered.get(i + 3).copied().unwrap_or(0.0),
                ]);
                let kx4 = f32x4::new([
                    kx.get(i).copied().unwrap_or(0.0),
                    kx.get(i + 1).copied().unwrap_or(0.0),
                    kx.get(i + 2).copied().unwrap_or(0.0),
                    kx.get(i + 3).copied().unwrap_or(0.0),
                ]);
                let x4 = f32x4::new([
                    x.get(i).copied().unwrap_or(0.0),
                    x.get(i + 1).copied().unwrap_or(0.0),
                    x.get(i + 2).copied().unwrap_or(0.0),
                    x.get(i + 3).copied().unwrap_or(0.0),
                ]);
                // Jacobi: x' = x + (f - Kx) / centre
                let next = x4 + (f4 - kx4) * inv_c;
                let a = next.to_array();
                for (j, &val) in a.iter().enumerate() {
                    if let Some(slot) = x.get_mut(i + j) {
                        *slot = val;
                    }
                }
                i += 4;
            }
            while i < n {
                let f = filtered.get(i).copied().unwrap_or(0.0);
                let kxi = kx.get(i).copied().unwrap_or(0.0);
                let xi = x.get(i).copied().unwrap_or(0.0);
                if let Some(slot) = x.get_mut(i) {
                    *slot = xi + (f - kxi) / centre;
                }
                i += 1;
            }
        }
        #[cfg(not(feature = "simd"))]
        {
            for i in 0..n {
                let f = filtered.get(i).copied().unwrap_or(0.0);
                let kxi = kx.get(i).copied().unwrap_or(0.0);
                let xi = x.get(i).copied().unwrap_or(0.0);
                // Jacobi: x' = x + (f - Kx) / centre
                if let Some(slot) = x.get_mut(i) {
                    *slot = xi + (f - kxi) / centre;
                }
            }
        }
    }
    x
}

fn mirror1d(coord: i32, size: usize) -> usize {
    if size == 0 {
        return 0;
    }
    let size_i = i32::try_from(size).unwrap_or(i32::MAX);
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

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "unit-test 32x16 fixture has statically known length"
)]
mod tests {
    use super::*;

    #[test]
    fn inverse_recovers_a_smooth_field_within_tolerance() {
        let w = 16usize;
        let h = 12usize;
        let original: Vec<f32> = (0..w * h)
            .map(|i| {
                let x = (i % w) as f32;
                let y = (i / w) as f32;
                0.1 * x + 0.07 * y + 0.02 * (x * y).sin()
            })
            .collect();
        let k = GaborKernel::default_j1();
        let filtered = gaborish_forward(&original, w, h, k);
        let recovered = gaborish_inverse(&filtered, w, h, k, 12);
        let mut peak = 0.0f32;
        for (a, b) in original.iter().zip(recovered.iter()) {
            peak = peak.max((a - b).abs());
        }
        // Lossy class: well under Part 3 peak budgets for this smooth field.
        assert!(peak < 1e-3, "peak error {peak}");
    }

    #[test]
    fn default_kernel_weights_sum_to_one() {
        let k = GaborKernel::default_j1();
        let sum = k.centre + 4.0 * k.edge + 4.0 * k.corner;
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn regularized_wiener_bounds_nyquist_gain_and_halo_support() {
        let k = GaborKernel::default_j1();
        let w = WienerKernel5x5::for_kernel(k, 0.065);
        assert!(
            (w.response_at(0.0, 0.0) - 1.0).abs() < 1e-5,
            "DC gain must stay 1.0"
        );
        let mut max_gain = 0.0f64;
        for iy in 0..=64 {
            let wy = core::f64::consts::PI * (iy as f64) / 64.0;
            for ix in 0..=64 {
                let wx = core::f64::consts::PI * (ix as f64) / 64.0;
                max_gain = max_gain.max(w.response_at(wx, wy).abs());
            }
        }
        assert!(
            max_gain <= 1.35,
            "worst-case frequency gain {max_gain:.4} must stay <= 1.35x"
        );

        // Step-edge test: flat background on x < 16 (`0.2`), step on x >= 16 (`0.9`).
        // Halo at distance >= 2 px from the step edge (`x <= 14`) must be 0!
        let width = 32usize;
        let height = 16usize;
        let step: Vec<f32> = (0..width * height)
            .map(|i| if (i % width) < 16 { 0.2 } else { 0.9 })
            .collect();
        let pre = gaborish_precondition_plane(&step, width, height, k);
        for y in 0..height {
            for x in 0..=14 {
                let v = pre[y * width + x];
                assert!(
                    (v - 0.2).abs() < 1e-6,
                    "flat-side pixel ({x}, {y}) = {v} has halo >= 2 px from step edge"
                );
            }
        }
    }
}
