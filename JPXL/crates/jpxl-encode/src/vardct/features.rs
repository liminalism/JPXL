//! Annex F / G / K / D.3.6 VarDCT feature writers: `kReferenceOnly` patch
//! atlases, §K.3.1 `Patches`, §K.4.1 `Splines`, §K.5.1 `Noise`, and empty
//! oversized-EC `GlobalModular` headers.

use jpxl_bitstream::{BitWriter, U32Dist, U32Spec};
use jpxl_core::noise::NoiseParams;
use jpxl_core::patches::{PatchEntry, PatchReference};
use jpxl_core::splines::{NUM_SPLINE_CONTEXTS, SplinesBundle};
use jpxl_entropy::HybridUintConfig;
use jpxl_entropy::encode::{
    CodingMode, ContextMap, EncoderPlan, EntropyTables, SymbolEncoder, TokenCensus,
};

use crate::entropy::pack_signed;
use crate::error::{EncodeError, Result};
use crate::frame::Geometry;
use crate::modular::{MaTree, ModularSource, Plane, Predictor};
use crate::section::SectionStore;
use crate::vardct::plan::ExtraChannelDecision;

/// §K.3.1 pre-clustered context count.
const NUM_PATCH_CONTEXTS: usize = 10;

/// 18181-1 F.2: `U32(1, 2, 4, 8)` for `upsampling`.
const UPSAMPLING_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(1),
    U32Dist::Val(2),
    U32Dist::Val(4),
    U32Dist::Val(8),
]);

/// 18181-1 F.2: `U32(u(8), 256 + u(11), 2304 + u(14), 18688 + u(30))` for crop dimensions.
const CROP_SPEC: U32Spec = U32Spec::new([
    U32Dist::bits(8),
    U32Dist::BitsOffset {
        bits: 11,
        offset: 256,
    },
    U32Dist::BitsOffset {
        bits: 14,
        offset: 2304,
    },
    U32Dist::BitsOffset {
        bits: 30,
        offset: 18688,
    },
]);

/// 18181-1 F.2: `U32(0, u(4), 16 + u(5), 48 + u(10))` for `name_len`.
const NAME_LEN_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::bits(4),
    U32Dist::BitsOffset {
        bits: 5,
        offset: 16,
    },
    U32Dist::BitsOffset {
        bits: 10,
        offset: 48,
    },
]);

/// 18181-1 H.2: `U32(0, 1, 2 + u(4), 18 + u(8))` for `nb_transforms`.
const NB_TRANSFORMS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 4, offset: 2 },
    U32Dist::BitsOffset {
        bits: 8,
        offset: 18,
    },
]);

#[inline]
fn pack_signed_i64(value: i64) -> Result<u32> {
    let v = i32::try_from(value).map_err(|_| EncodeError::ValueOutOfRange {
        what: "signed feature delta",
        value,
    })?;
    Ok(pack_signed(v))
}

/// Compiles a small self-contained entropy stream (`Prefix` vs `Ans`, single vs
/// identity `ContextMap`) and appends the shortest encoding to `w`.
fn write_self_contained_stream(
    w: &mut BitWriter,
    num_contexts: usize,
    events: &[(usize, u32)],
) -> Result<()> {
    let mut census = TokenCensus::new(num_contexts)?;
    for &(ctx, val) in events {
        census.record(ctx, val)?;
    }
    for ctx in 0..num_contexts {
        if census.context(ctx).is_none_or(|h| h.total() == 0) {
            census.record(ctx, 0)?;
        }
    }
    let single_map = ContextMap::new(vec![0u8; num_contexts])?;
    let id_map = ContextMap::identity(num_contexts)?;
    let configs_to_try = [
        HybridUintConfig::new(4, 2, 0)?,
        HybridUintConfig::new(4, 1, 1)?,
        HybridUintConfig::new(2, 0, 0)?,
        HybridUintConfig::new(0, 0, 0)?,
    ];

    let mut best: Option<BitWriter> = None;
    for cmap in [&single_map, &id_map] {
        for mode in [CodingMode::Prefix, CodingMode::Ans] {
            for &conf in &configs_to_try {
                let configs = vec![conf; cmap.num_clusters()];
                let Ok(plan) = EncoderPlan::clustered(cmap.clone(), mode, configs) else {
                    continue;
                };
                let Ok(tables) = EntropyTables::build(&plan, &census) else {
                    continue;
                };
                let mut probe = BitWriter::new();
                if tables.write_bundle(&mut probe).is_err() {
                    continue;
                }
                let mut enc = SymbolEncoder::new(&tables);
                let mut ok = true;
                for &(ctx, val) in events {
                    if enc.push_uint(ctx, val).is_err() {
                        ok = false;
                        break;
                    }
                }
                if !ok || enc.write_stream(&mut probe).is_err() {
                    continue;
                }
                if best.as_ref().is_none_or(|b| probe.bit_len() < b.bit_len()) {
                    best = Some(probe);
                }
            }
        }
    }

    let chosen = best.ok_or_else(|| {
        EncodeError::unsupported("Annex K feature entropy stream compilation", "K")
    })?;
    w.append_writer(&chosen)?;
    Ok(())
}

/// Emits one preceding `kReferenceOnly` Modular frame (`save_before_ct = true`)
/// holding `atlas` in pre-CT XYB (`y', x', b'`) for §K.3 patch referencing.
pub fn write_patch_reference_frame(
    w: &mut BitWriter,
    atlas: &PatchReference,
    extra_channels: &[ExtraChannelDecision],
) -> Result<()> {
    if atlas.slot > 3 {
        return Err(EncodeError::ValueOutOfRange {
            what: "patch reference slot",
            value: i64::from(atlas.slot),
        });
    }
    w.zero_pad_to_byte();

    // Table F.2 `FrameHeader` for `kReferenceOnly` + `kModular` under `xyb_encoded == true`.
    w.write_bool(false); // all_default
    w.write_bits(2, 2)?; // frame_type = kReferenceOnly
    w.write_bits(1, 1)?; // encoding = kModular
    w.write_u64(0)?; // flags = 0
    // metadata.xyb_encoded is true -> do_YCbCr absent.
    w.write_u32(&UPSAMPLING_SPEC, 1)?;
    for _ in extra_channels {
        w.write_u32(&UPSAMPLING_SPEC, 1)?;
    }
    w.write_bits(2, 1)?; // group_size_shift = 1 (group_dim = 256)
    // encoding == kModular -> x_qm_scale / b_qm_scale absent.
    // frame_type == kReferenceOnly -> passes absent, lf_level absent.
    w.write_bool(true); // have_crop (ux0, uy0 absent on kReferenceOnly!)
    w.write_u32(&CROP_SPEC, atlas.width)?;
    w.write_u32(&CROP_SPEC, atlas.height)?;
    // !normal_frame -> blending_info, duration, timecode, is_last all absent!
    w.write_bits(2, atlas.slot)?; // save_as_reference
    w.write_bool(true); // save_before_ct
    w.write_u32(&NAME_LEN_SPEC, 0)?; // name_len = 0
    // RestorationFilter off:
    w.write_bool(false); // all_default
    w.write_bool(false); // gab
    w.write_bits(2, 0)?; // epf_iters = 0
    w.write_u64(0)?; // filter extensions
    w.write_u64(0)?; // frame extensions

    let ([y_p, x_p, b_p], _) = atlas.quantize_xyb_default();
    let mut planes: Vec<Plane> = vec![y_p, x_p, b_p];
    let cells = (atlas.width as usize).saturating_mul(atlas.height as usize);
    for (idx, ec) in extra_channels.iter().enumerate() {
        let max = ((1u32 << ec.bits_per_sample.clamp(1, 16)) - 1) as f32;
        let mut ep = vec![0i32; cells];
        if let Some(src) = atlas.extra.get(idx) {
            for (dst, &val) in ep.iter_mut().zip(src.iter()) {
                #[allow(clippy::cast_possible_truncation, reason = "clamped to [0, max]")]
                {
                    *dst = (val * max).round().clamp(0.0, max) as i32;
                }
            }
        }
        planes.push(ep);
    }

    let geom = Geometry::new(atlas.width, atlas.height, 1)?;
    let source = ModularSource::direct_with_rct(
        atlas.width,
        atlas.height,
        &planes,
        None,
        MaTree::single_leaf(Predictor::Gradient),
        true,
    );
    let mut store = SectionStore::new();
    if geom.is_single_section() {
        store.push(crate::modular::encode_lf_global(&source, &geom)?);
    } else {
        let (local, global, _) = crate::modular::build_multi_section_stores_cached(
            &source,
            &geom,
            crate::EncodeResources::serial(),
        )?;
        store = if global.total_len() <= local.total_len() {
            global
        } else {
            local
        };
    }
    store.write(w)?;
    Ok(())
}

/// Writes §K.3.1's 10-context `Patches` dictionary stream into `LfGlobal`.
pub fn write_patches_bundle(
    w: &mut BitWriter,
    patches: &[PatchEntry],
    extra_channels: &[ExtraChannelDecision],
) -> Result<()> {
    let mut events: Vec<(usize, u32)> = Vec::new();
    let num_patches = u32::try_from(patches.len()).map_err(|_| EncodeError::ValueOutOfRange {
        what: "num_patches",
        value: i64::try_from(patches.len()).unwrap_or(i64::MAX),
    })?;
    events.push((0, num_patches));
    let num_extra = extra_channels.len();
    let more_than_one_alpha = num_extra > 1;

    for patch in patches {
        if patch.width == 0 || patch.height == 0 || patch.positions.is_empty() {
            return Err(EncodeError::ValueOutOfRange {
                what: "patch dimensions or count",
                value: 0,
            });
        }
        events.push((1, patch.ref_slot));
        events.push((3, patch.x0));
        events.push((3, patch.y0));
        events.push((2, patch.width - 1));
        events.push((2, patch.height - 1));
        let count = u32::try_from(patch.positions.len()).unwrap_or(1);
        events.push((7, count - 1));

        let mut prev_x = 0i64;
        let mut prev_y = 0i64;
        for (j, pos) in patch.positions.iter().enumerate() {
            if j == 0 {
                events.push((4, pos.x));
                events.push((4, pos.y));
            } else {
                events.push((6, pack_signed_i64(i64::from(pos.x) - prev_x)?));
                events.push((6, pack_signed_i64(i64::from(pos.y) - prev_y)?));
            }
            prev_x = i64::from(pos.x);
            prev_y = i64::from(pos.y);

            for k in 0..=num_extra {
                let rule = pos.blending.get(k).copied().unwrap_or_default();
                let mode_code = rule.mode.code();
                events.push((5, mode_code));
                if mode_code > 3 && more_than_one_alpha {
                    events.push((8, rule.alpha_channel));
                }
                if mode_code > 2 {
                    events.push((9, u32::from(rule.clamp)));
                }
            }
        }
    }

    write_self_contained_stream(w, NUM_PATCH_CONTEXTS, &events)
}

/// Writes §K.4.1's 6-context `Splines` stream into `LfGlobal`.
pub fn write_splines_bundle(w: &mut BitWriter, bundle: &SplinesBundle) -> Result<()> {
    if bundle.splines.is_empty() {
        return Ok(());
    }
    let mut events: Vec<(usize, u32)> = Vec::new();
    let num_splines =
        u32::try_from(bundle.splines.len()).map_err(|_| EncodeError::ValueOutOfRange {
            what: "num_splines",
            value: i64::try_from(bundle.splines.len()).unwrap_or(i64::MAX),
        })?;
    events.push((2, num_splines - 1));

    let mut last_x = 0i64;
    let mut last_y = 0i64;
    for (i, spline) in bundle.splines.iter().enumerate() {
        let &(sp_x, sp_y) = spline
            .control_points
            .first()
            .ok_or(EncodeError::ValueOutOfRange {
                what: "spline control_points",
                value: 0,
            })?;
        if i == 0 {
            let ux = u32::try_from(sp_x).map_err(|_| EncodeError::ValueOutOfRange {
                what: "first spline sp_x",
                value: sp_x,
            })?;
            let uy = u32::try_from(sp_y).map_err(|_| EncodeError::ValueOutOfRange {
                what: "first spline sp_y",
                value: sp_y,
            })?;
            events.push((1, ux));
            events.push((1, uy));
        } else {
            events.push((1, pack_signed_i64(sp_x - last_x)?));
            events.push((1, pack_signed_i64(sp_y - last_y)?));
        }
        last_x = sp_x;
        last_y = sp_y;
    }

    events.push((0, pack_signed(bundle.quant_adjust)));

    for spline in &bundle.splines {
        let extra_pts = u32::try_from(spline.control_points.len().saturating_sub(1)).unwrap_or(0);
        events.push((3, extra_pts));
        let mut cur_dx = 0i64;
        let mut cur_dy = 0i64;
        for pair in spline.control_points.windows(2) {
            let (Some(&(x0, y0)), Some(&(x1, y1))) = (pair.first(), pair.get(1)) else {
                continue;
            };
            let dx = x1 - x0;
            let dy = y1 - y0;
            if dx == 0 && dy == 0 {
                return Err(EncodeError::ValueOutOfRange {
                    what: "identical consecutive spline control points",
                    value: 0,
                });
            }
            events.push((4, pack_signed_i64(dx - cur_dx)?));
            events.push((4, pack_signed_i64(dy - cur_dy)?));
            cur_dx = dx;
            cur_dy = dy;
        }
        for chan in &spline.q_dct {
            for &coeff in chan {
                events.push((5, pack_signed(coeff)));
            }
        }
    }

    write_self_contained_stream(w, NUM_SPLINE_CONTEXTS, &events)
}

/// Writes §K.5.1's `8 x u(10)` noise synthesis LUT into `LfGlobal`.
pub fn write_noise_params(w: &mut BitWriter, params: &NoiseParams) -> Result<()> {
    for raw in params.to_u10_lut() {
        w.write_bits(10, u32::from(raw))?;
    }
    Ok(())
}

/// Writes an empty §G.1.3 `GlobalModular` sub-bitstream when `num_extra > 0`
/// and the first extra channel exceeds `group_dim` (`256`), so `ChannelStop::GlobalModular`
/// decodes zero channels in `LfGlobal` and defers all extra-channel rectangles
/// to `PassGroup` (`G.4.2`).
pub fn write_empty_global_modular_header(w: &mut BitWriter) -> Result<()> {
    w.write_bool(false); // use_global_tree
    w.write_bool(true); // WPHeader default
    w.write_u32(&NB_TRANSFORMS_SPEC, 0)?;
    crate::modular::write_ma_tree(w, &MaTree::single_leaf(Predictor::Gradient))?;
    write_self_contained_stream(w, 1, &[])
}
