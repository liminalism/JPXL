//! Patch dictionary representation and K.3.2 blending (ISO/IEC 18181-1 §K.3).

use crate::error::{JpxlError, Result};

/// Table K.1 `PatchBlendMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum PatchBlendMode {
    /// `0`: `sample = old_sample`.
    #[default]
    None = 0,
    /// `1`: `sample = new_sample`.
    Replace = 1,
    /// `2`: `sample = old_sample + new_sample`.
    Add = 2,
    /// `3`: `sample = old_sample * new_sample`.
    Mul = 3,
    /// `4`: alpha-blend `new_sample` over `old_sample`.
    BlendAbove = 4,
    /// `5`: alpha-blend `new_sample` under `old_sample`.
    BlendBelow = 5,
    /// `6`: `old_sample + alpha_new * new_sample`.
    MulAddAbove = 6,
    /// `7`: `new_sample + alpha_old * old_sample`.
    MulAddBelow = 7,
}

impl PatchBlendMode {
    /// Converts a raw `0..=7` code into [`PatchBlendMode`].
    #[must_use]
    pub const fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::None,
            1 => Self::Replace,
            2 => Self::Add,
            3 => Self::Mul,
            4 => Self::BlendAbove,
            5 => Self::BlendBelow,
            6 => Self::MulAddAbove,
            7 => Self::MulAddBelow,
            _ => return None,
        })
    }

    /// Wire code (`0..=7`).
    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Whether this blend mode reads an alpha channel (`mode > 3`).
    #[must_use]
    pub const fn uses_alpha(self) -> bool {
        (self as u8) > 3
    }
}

/// Per-channel-group blending rule at one patch placement (`K.3.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PatchBlending {
    /// Blend mode (`Table K.1`).
    pub mode: PatchBlendMode,
    /// Extra-channel index supplying alpha when `mode > 3`.
    pub alpha_channel: u32,
    /// Whether alpha is clamped to `[0, 1]` before blending (`mode > 2`).
    pub clamp: bool,
}

/// One destination placement `(x, y)` of a [`PatchEntry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchPlacement {
    /// Top-left destination column in upsampled frame coordinates.
    pub x: u32,
    /// Top-left destination row in upsampled frame coordinates.
    pub y: u32,
    /// One rule for colour (`index 0`) plus one per extra channel (`1..=num_extra`).
    pub blending: Vec<PatchBlending>,
}

/// One patch definition referencing `Reference[ref_slot]` (`K.3.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchEntry {
    /// Reference slot `0..=3`.
    pub ref_slot: u32,
    /// Source x0 inside `Reference[ref_slot]`.
    pub x0: u32,
    /// Source y0 inside `Reference[ref_slot]`.
    pub y0: u32,
    /// Patch width (`>= 1`).
    pub width: u32,
    /// Patch height (`>= 1`).
    pub height: u32,
    /// Destination placements (`>= 1`).
    pub positions: Vec<PatchPlacement>,
}

/// Pre-colour-transform reference atlas stored in `Reference[slot]` (`F.2` / `K.3`).
#[derive(Debug, Clone, PartialEq)]
pub struct PatchReference {
    /// Reference slot index (`0..=3`).
    pub slot: u32,
    /// Atlas width in samples.
    pub width: u32,
    /// Atlas height in samples.
    pub height: u32,
    /// Pre-CT colour planes `[X, Y, B]` in raster order (`width * height` each).
    pub planes: [Vec<f32>; 3],
    /// Optional `[0, 1]` extra-channel planes (`width * height` each).
    pub extra: Vec<Vec<f32>>,
}

impl PatchReference {
    /// Reads colour sample `(x, y)` in `channel` (`0..3`), returning `0.0` out of bounds.
    #[must_use]
    pub fn colour_at(&self, channel: usize, x: u32, y: u32) -> f32 {
        if x >= self.width || y >= self.height {
            return 0.0;
        }
        let idx = (y as usize)
            .saturating_mul(self.width as usize)
            .saturating_add(x as usize);
        self.planes
            .get(channel)
            .and_then(|p| p.get(idx))
            .copied()
            .unwrap_or(0.0)
    }

    /// Quantizes `[X, Y, B]` into `[y', x', b']` Modular integer planes under
    /// Table G.2's default `LfChannelDequantization` (`m_x = 1/4096`,
    /// `m_y = 1/512`, `m_b = 1/256`) and returns both `[y', x', b']` and the
    /// exact reconstructed [`PatchReference`] a conforming decoder produces via
    /// §L.2.2's `kModular` pre-step.
    #[must_use]
    pub fn quantize_xyb_default(&self) -> ([Vec<i32>; 3], Self) {
        const M_X: f32 = 1.0 / 4096.0;
        const M_Y: f32 = 1.0 / 512.0;
        const M_B: f32 = 1.0 / 256.0;
        let n = (self.width as usize).saturating_mul(self.height as usize);
        let mut y_p = vec![0i32; n];
        let mut x_p = vec![0i32; n];
        let mut b_p = vec![0i32; n];
        let mut rx = vec![0.0f32; n];
        let mut ry = vec![0.0f32; n];
        let mut rb = vec![0.0f32; n];
        let [px, py, pb] = &self.planes;
        for i in 0..n {
            let xs = px.get(i).copied().unwrap_or(0.0);
            let ys = py.get(i).copied().unwrap_or(0.0);
            let bs = pb.get(i).copied().unwrap_or(0.0);
            #[allow(clippy::cast_possible_truncation, reason = "bounded XYB samples")]
            let (yq, xq, b_sum_q) = (
                (ys * 512.0).round().clamp(-32_000.0, 32_000.0) as i32,
                (xs * 4096.0).round().clamp(-32_000.0, 32_000.0) as i32,
                (bs * 256.0).round().clamp(-32_000.0, 32_000.0) as i32,
            );
            let bq = (b_sum_q - yq).clamp(-32_000, 32_000);
            if let Some(s) = y_p.get_mut(i) {
                *s = yq;
            }
            if let Some(s) = x_p.get_mut(i) {
                *s = xq;
            }
            if let Some(s) = b_p.get_mut(i) {
                *s = bq;
            }
            #[allow(clippy::cast_precision_loss, reason = "i16-bounded integer")]
            {
                if let Some(s) = rx.get_mut(i) {
                    *s = xq as f32 * M_X;
                }
                if let Some(s) = ry.get_mut(i) {
                    *s = yq as f32 * M_Y;
                }
                if let Some(s) = rb.get_mut(i) {
                    *s = (bq + yq) as f32 * M_B;
                }
            }
        }
        (
            [y_p, x_p, b_p],
            Self {
                slot: self.slot,
                width: self.width,
                height: self.height,
                planes: [rx, ry, rb],
                extra: self.extra.clone(),
            },
        )
    }
}

/// Evaluates Table K.1 for one sample (unassociated alpha by default).
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "Table K.1 primitive evaluates old/new sample + alpha + blend flags"
)]
pub fn blend_patch_sample(
    mode: PatchBlendMode,
    old_sample: f32,
    new_sample: f32,
    old_alpha: f32,
    new_alpha: f32,
    clamp: bool,
    alpha_associated: bool,
    is_alpha_channel: bool,
) -> f32 {
    let oa = if clamp {
        old_alpha.clamp(0.0, 1.0)
    } else {
        old_alpha
    };
    let na = if clamp {
        new_alpha.clamp(0.0, 1.0)
    } else {
        new_alpha
    };
    match mode {
        PatchBlendMode::None => old_sample,
        PatchBlendMode::Replace => new_sample,
        PatchBlendMode::Add => old_sample + new_sample,
        PatchBlendMode::Mul => old_sample * new_sample,
        PatchBlendMode::BlendAbove => {
            if is_alpha_channel {
                oa + na * (1.0 - oa)
            } else if alpha_associated {
                new_sample + old_sample * (1.0 - na)
            } else {
                let denom = na + oa * (1.0 - na);
                if denom == 0.0 {
                    0.0
                } else {
                    (na * new_sample + oa * old_sample * (1.0 - na)) / denom
                }
            }
        }
        PatchBlendMode::BlendBelow => {
            if is_alpha_channel {
                na + oa * (1.0 - na)
            } else if alpha_associated {
                old_sample + new_sample * (1.0 - oa)
            } else {
                let denom = oa + na * (1.0 - oa);
                if denom == 0.0 {
                    0.0
                } else {
                    (oa * old_sample + na * new_sample * (1.0 - oa)) / denom
                }
            }
        }
        PatchBlendMode::MulAddAbove => {
            if is_alpha_channel {
                oa
            } else {
                old_sample + na * new_sample
            }
        }
        PatchBlendMode::MulAddBelow => {
            if is_alpha_channel {
                na
            } else {
                new_sample + oa * old_sample
            }
        }
    }
}

/// Applies §K.3.2 patch rendering in place on pre-CT `[X, Y, B]` planes.
///
/// # Errors
///
/// [`JpxlError::InvalidHeader`] if a patch references a missing slot or falls
/// outside the frame bounds.
pub fn apply_patches_xyb(
    planes: &mut [Vec<f32>; 3],
    width: u32,
    height: u32,
    patches: &[PatchEntry],
    references: &[PatchReference],
) -> Result<()> {
    let w_usize = usize::try_from(width).unwrap_or(0);
    for patch in patches {
        let Some(atlas) = references.iter().find(|r| r.slot == patch.ref_slot) else {
            return Err(JpxlError::InvalidHeader(format!(
                "patch references missing slot {}",
                patch.ref_slot
            )));
        };
        if patch.x0.saturating_add(patch.width) > atlas.width
            || patch.y0.saturating_add(patch.height) > atlas.height
        {
            return Err(JpxlError::InvalidHeader(
                "patch source rectangle exceeds reference atlas".into(),
            ));
        }
        for pos in &patch.positions {
            if pos.x.saturating_add(patch.width) > width
                || pos.y.saturating_add(patch.height) > height
            {
                return Err(JpxlError::InvalidHeader(
                    "patch destination rectangle exceeds frame".into(),
                ));
            }
            let rule = pos.blending.first().copied().unwrap_or_default();
            if rule.mode == PatchBlendMode::None {
                continue;
            }
            for iy in 0..patch.height {
                let fy = (pos.y + iy) as usize;
                for ix in 0..patch.width {
                    let fx = (pos.x + ix) as usize;
                    let dst_idx = fy * w_usize + fx;
                    for (c, plane) in planes.iter_mut().enumerate() {
                        let new_s = atlas.colour_at(c, patch.x0 + ix, patch.y0 + iy);
                        if let Some(slot) = plane.get_mut(dst_idx) {
                            *slot = blend_patch_sample(
                                rule.mode, *slot, new_s, 1.0, 1.0, rule.clamp, false, false,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
