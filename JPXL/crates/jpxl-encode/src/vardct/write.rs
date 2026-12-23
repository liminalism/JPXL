//! The section writers: a validated plan becomes a kVarDCT codestream
//! (18181-1 Annexes F, G, I).
//!
//! ```text
//! ImageHeaders  D.1 D.2 D.3        headers::write_image_headers
//! FrameHeader   F.2                headers::write_frame_header
//! TOC           F.3                section::SectionStore
//!   LfGlobal    G.1   quantizer, block context, LF correlation, GlobalModular
//!   LfGroup[n]  G.2   LfQuant, ModularLfGroup, HfMetadata
//!   HfGlobal    G.3   dequant matrices, num_hf_presets, HfPass[num_passes]
//!   PassGroup   G.4   hfp, the HF coefficient stream, modular group data
//! ```
//!
//! # The single-section shape is not "the same thing, padded"
//!
//! F.3.1 gives a frame **one** TOC entry when `num_groups == 1` and
//! `num_passes == 1`, and then every structure above is carried consecutively
//! in that one bit stream — with no `ZeroPadToByte()` between them. Every other
//! frame gets one section per structure, each byte-aligned because the TOC
//! measures it in bytes. So the two shapes are not the same bits with different
//! framing: a writer that padded between structures in the single-section case
//! would desynchronise `LfGroup` from the first bit. [`write_frame`] therefore
//! composes the structures into one [`BitWriter`] in that case and into
//! separate buffers otherwise.
//!
//! # What milestone 2 emits, and what it refuses
//!
//! [`check_supported`] is the list. Everything it rejects is rejected because
//! the *writer* for it does not exist yet, not because the plan IR cannot say
//! it — `validate` already accepted the plan, and refusing here rather than
//! emitting an approximation is the difference between "not implemented" and
//! "silently wrong".
//!
//! # Entropy: one bundle per pass, one stream per pass group
//!
//! I.3.3 puts the HF histograms in `HfGlobal`, once per pass, while C.3.2's ANS
//! state restarts in every `PassGroup`. That maps exactly onto `jpxl-entropy`'s
//! split: [`EntropyTables::write_bundle`] goes in `HfGlobal` and one
//! [`SymbolEncoder`] per pass group writes its own seeded, terminal-state-exact
//! stream. The tables are built from a census taken over **every** group of the
//! pass, because a per-group histogram would have nowhere to be signalled.

use jpxl_bitstream::{BitWriter, U32Dist, U32Spec};
#[cfg(test)]
use jpxl_core::varblock::TransformType;
use jpxl_entropy::HybridUintConfig;
use jpxl_entropy::encode::{
    CodingMode, ContextMap, ContextMapForm, EncoderPlan, EntropyTables, SymbolEncoder, TokenCensus,
};
#[cfg(feature = "hf-token-tape")]
use jpxl_entropy::encode::{TokenTape, TokenTapeRecorder, merge_token_counts};

use crate::entropy::pack_signed;
use crate::error::{EncodeError, Result};
use crate::section::SectionStore;
use crate::vardct::diagnostics;
use crate::vardct::features;
use crate::vardct::geometry::VardctGeometry;
use crate::vardct::headers::{
    FLAG_NOISE, FLAG_PATCHES, FLAG_SKIP_ADAPTIVE_LF_SMOOTHING, FLAG_SPLINES,
    VARDCT_GROUP_SIZE_SHIFT, VardctFrameHeaderSpec, write_image_headers_full_with_colour,
    write_vardct_frame_header,
};
use crate::vardct::ids::{ClusterId, LfGroupId, PreContextId};
use crate::vardct::modular_out::{OutChannel, write_modular_stream};
use crate::vardct::plan::{
    EmissionPlan, HfBlockContextPlan, LfCorrelationDecision, LfDecision, NUM_CHANNELS,
};
use crate::vardct::sink::{CensusSink, HfEventSink};
use crate::vardct::size::{CodestreamSizing, Emission, SectionSize};
use crate::vardct::validate::ValidatedEmissionPlan;
use crate::vardct::walk::{
    OrderTables, PassGroupWalk, PassSlice, WalkVarblock, pre_context_count, walk_pass_group_sliced,
};

/// 18181-1 I.2.1: `U32(1 + u(11), 2049 + u(11), 4097 + u(12), 8193 + u(16))`.
const GLOBAL_SCALE_SPEC: U32Spec = U32Spec::new([
    U32Dist::BitsOffset {
        bits: 11,
        offset: 1,
    },
    U32Dist::BitsOffset {
        bits: 11,
        offset: 2049,
    },
    U32Dist::BitsOffset {
        bits: 12,
        offset: 4097,
    },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 8193,
    },
]);

/// 18181-1 I.2.1: `U32(16, 1 + u(5), 1 + u(8), 1 + u(16))`.
const QUANT_LF_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(16),
    U32Dist::BitsOffset { bits: 5, offset: 1 },
    U32Dist::BitsOffset { bits: 8, offset: 1 },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 1,
    },
]);

/// 18181-1 I.2.3: `U32(84, 256, 2 + u(8), 258 + u(16))`.
const COLOUR_FACTOR_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(84),
    U32Dist::Val(256),
    U32Dist::BitsOffset { bits: 8, offset: 2 },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 258,
    },
]);

/// 18181-1 I.2.2 `ReadThreshold()`:
/// `U32(u(4), 16 + u(8), 272 + u(16), 65808 + u(32))`.
const LF_THRESHOLD_SPEC: U32Spec = U32Spec::new([
    U32Dist::bits(4),
    U32Dist::BitsOffset {
        bits: 8,
        offset: 16,
    },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 272,
    },
    U32Dist::BitsOffset {
        bits: 32,
        offset: 65808,
    },
]);

/// 18181-1 I.2.2 `qf_thresholds` loop:
/// `U32(u(2), 4 + u(3), 12 + u(5), 44 + u(8))` of the raw value; the decoder
/// then adds one, so the wire stores `threshold - 1`.
const QF_THRESHOLD_SPEC: U32Spec = U32Spec::new([
    U32Dist::bits(2),
    U32Dist::BitsOffset { bits: 3, offset: 4 },
    U32Dist::BitsOffset {
        bits: 5,
        offset: 12,
    },
    U32Dist::BitsOffset {
        bits: 8,
        offset: 44,
    },
]);

/// 18181-1 I.3.1: `U32(0x5F, 0x13, 0x00, u(13))` for `used_orders`.
///
/// The third distribution is the constant zero, which is how the clause says
/// "natural order everywhere" in two bits.
const USED_ORDERS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0x5F),
    U32Dist::Val(0x13),
    U32Dist::Val(0x00),
    U32Dist::bits(13),
]);

/// `ceil(log2(n))` for `n >= 1`; zero for `n <= 1`.
const fn ceil_log2(n: u64) -> u32 {
    if n <= 1 {
        return 0;
    }
    (n - 1).ilog2() + 1
}

/// Refuses every plan shape milestone 2's writer cannot emit.
///
/// # Errors
///
/// [`EncodeError::Unsupported`], naming the clause whose writer is missing.
pub fn check_supported(plan: &EmissionPlan) -> Result<()> {
    let spatial = &plan.spatial;
    if spatial.frame.group_size_shift != VARDCT_GROUP_SIZE_SHIFT {
        return Err(EncodeError::unsupported(
            "a kVarDCT frame with a group_size_shift other than 1 (F.2 does not \
             signal the field outside kModular, so group_dim is always 256)",
            "F.2",
        ));
    }
    if spatial.frame.num_passes == 0 || spatial.frame.num_passes > 2 {
        return Err(EncodeError::unsupported("more than two passes", "F.6"));
    }
    if spatial.lf.extra_precision > 3 {
        return Err(EncodeError::ValueOutOfRange {
            what: "extra_precision",
            value: i64::from(spatial.lf.extra_precision),
        });
    }
    if spatial.lf.channel_dequant != LfDecision::default().channel_dequant {
        for &w in &spatial.lf.channel_dequant {
            if !(w.is_finite() && w > 0.0) || jpxl_bitstream::f32_to_f16_bits(w).is_err() {
                return Err(EncodeError::unsupported(
                    "unrepresentable F16 LF channel dequantization weight",
                    "G.1.2",
                ));
            }
        }
    }
    if let Some(ref dm) = spatial.dequant_matrices {
        for index in 0..jpxl_core::varblock::NUM_DEQUANT_MATRICES {
            let entry = dm
                .params(index)
                .map_err(|_| EncodeError::unsupported("missing I.2.4 entry", "I.2.4"))?;
            if entry.mode() == jpxl_core::dequant::EncodingMode::Raw {
                return Err(EncodeError::unsupported(
                    "RAW dequantization matrix emission",
                    "I.2.4",
                ));
            }
        }
    }
    let corr = spatial.lf.correlation;
    if corr.colour_factor != 84 || corr.base_correlation_x != 0.0 || corr.base_correlation_b != 1.0
    {
        return Err(EncodeError::unsupported(
            "a non-default CfL divisor or base correlation",
            "I.2.3",
        ));
    }
    // Restoration filters may be signalled (slice 20). Without inverse
    // Gaborish preconditioning of the XYB planes the reconstructed samples
    // will not match the encoder's quant targets; that preconditioning is a
    // planner responsibility. Emission only refuses illegal epf_iters.
    if spatial.restoration.epf_iters > 3 {
        return Err(EncodeError::ValueOutOfRange {
            what: "epf_iters",
            value: i64::from(spatial.restoration.epf_iters),
        });
    }
    // I.2.2 custom maps and I.2.6 multi-preset counts are written by the
    // section writers; validate() is the gate for density, bsize, and the
    // num_hf_presets ≤ num_groups bound.
    // All 27 Table I.1 TransformTypes are supported by `validate()`, `walk()`,
    // `DequantMatrices`, and `jpxl-plan-render` / external decoders.
    for group in &plan.spatial.lf_groups {
        if group
            .cfl
            .x_from_y()
            .iter()
            .chain(group.cfl.b_from_y())
            .any(|factor| !(-128..=127).contains(&factor.get()))
        {
            return Err(EncodeError::unsupported(
                "an HF chroma-from-luma factor outside the interoperable signed-byte range",
                "G.2.4",
            ));
        }
        if group.blocks.iter().any(|block| block.hf_mul.get() > 256) {
            return Err(EncodeError::unsupported(
                "an HF quantizer multiplier above the interoperable 1..=256 BlockInfo range",
                "G.2.4",
            ));
        }
    }
    Ok(())
}

/// Encodes a validated plan as a naked kVarDCT codestream.
///
/// # Errors
///
/// As [`emit_codestream`].
pub fn write_codestream(plan: &ValidatedEmissionPlan) -> Result<Vec<u8>> {
    Ok(emit_codestream(plan)?.bytes)
}

/// As [`write_codestream`], with an explicit resource policy for section
/// parallelism (Opt-P).
///
/// # Errors
///
/// As [`emit_codestream`].
pub fn write_codestream_with(
    plan: &ValidatedEmissionPlan,
    resources: crate::EncodeResources,
) -> Result<Vec<u8>> {
    Ok(emit_codestream_with(plan, resources)?.bytes)
}

/// The exact size of the codestream `plan` emits, without keeping the bytes.
///
/// Uses the **same** write path as [`emit_codestream`] with count-only
/// [`BitWriter`]s and a length-only [`SectionStore`]: no second size model.
/// See [`size`](crate::vardct::size).
///
/// # Errors
///
/// As [`emit_codestream`].
pub fn price_codestream(plan: &ValidatedEmissionPlan) -> Result<CodestreamSizing> {
    let executor = crate::EncodeResources::serial().executor();
    price_codestream_with(plan, &executor)
}

/// Exact count-only size using a caller-owned executor.
///
/// This is the target-rate path: the same request-scoped worker pool is
/// reused across every candidate Count and the final Store emission.
///
/// # Errors
///
/// As [`price_codestream`].
pub fn price_codestream_with(
    plan: &ValidatedEmissionPlan,
    executor: &crate::EncodeExecutor,
) -> Result<CodestreamSizing> {
    Ok(emit_codestream_mode(plan, EmitMode::Count, executor)?.sizing)
}

/// Whether section bodies and the final codestream buffer are retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitMode {
    /// Full payload for the returned codestream.
    Store,
    /// Exact bit accounting only (rate-loop intermediate prices).
    Count,
}

/// Encodes a validated plan, reporting where every byte went.
///
/// # Errors
///
/// [`EncodeError::Unsupported`] for a plan shape [`check_supported`] refuses,
/// [`EncodeError::Entropy`] if the entropy layer rejects a symbol, and
/// [`EncodeError::ValueOutOfRange`] for a field that cannot be expressed.
pub fn emit_codestream(plan: &ValidatedEmissionPlan) -> Result<Emission> {
    emit_codestream_with(plan, crate::EncodeResources::serial())
}

/// As [`emit_codestream`], with an explicit resource policy.
///
/// Independent multi-section bodies may run on multiple workers; results are
/// reduced in F.3.1 order so Contract A holds across thread counts.
///
/// # Errors
///
/// As [`emit_codestream`].
pub fn emit_codestream_with(
    plan: &ValidatedEmissionPlan,
    resources: crate::EncodeResources,
) -> Result<Emission> {
    let executor = resources.executor();
    emit_codestream_with_executor(plan, &executor)
}

/// Stored emission using a caller-owned request-scoped executor.
///
/// # Errors
///
/// As [`emit_codestream`].
pub fn emit_codestream_with_executor(
    plan: &ValidatedEmissionPlan,
    executor: &crate::EncodeExecutor,
) -> Result<Emission> {
    emit_codestream_mode(plan, EmitMode::Store, executor)
}

fn emit_codestream_mode(
    plan: &ValidatedEmissionPlan,
    mode: EmitMode,
    executor: &crate::EncodeExecutor,
) -> Result<Emission> {
    match mode {
        EmitMode::Count => {
            diagnostics::time_count_emission(|| emit_codestream_mode_inner(plan, mode, executor))
        }
        EmitMode::Store => {
            diagnostics::time_stored_emission(|| emit_codestream_mode_inner(plan, mode, executor))
        }
    }
}

fn emit_codestream_mode_inner(
    plan: &ValidatedEmissionPlan,
    mode: EmitMode,
    executor: &crate::EncodeExecutor,
) -> Result<Emission> {
    let inner = plan.plan();
    check_supported(inner)?;
    let geometry = inner.spatial.frame.geometry().map_err(EncodeError::Plan)?;

    let mut w = match mode {
        EmitMode::Store => BitWriter::new(),
        EmitMode::Count => BitWriter::counting(),
    };
    let ext = inner.extensions.as_deref();
    let (img_w, img_h) = ext.map_or((geometry.width(), geometry.height()), |e| {
        e.image_dimensions(geometry.width(), geometry.height())
    });
    let extra_channels = ext.map_or(&[][..], |e| e.extra_channels.as_slice());
    let lf_fits_16bit = inner
        .quantized
        .lf_groups
        .iter()
        .flat_map(|group| (0..3).flat_map(|c| group.lf.plane(c).unwrap_or(&[])))
        .all(|&sample| i16::try_from(sample).is_ok());
    write_image_headers_full_with_colour(
        &mut w,
        img_w,
        img_h,
        inner.spatial.frame.bits_per_sample,
        lf_fits_16bit,
        extra_channels,
        ext.is_some_and(|e| e.greyscale),
    )?;
    // F.1: every frame starts on a byte boundary, so this division is exact.
    w.zero_pad_to_byte();
    let image_headers = w.bit_len() / 8;

    if let Some(e) = ext {
        for atlas in &e.patch_references {
            features::write_patch_reference_frame(&mut w, atlas, extra_channels)?;
        }
    }
    let var_frame_start_bits = w.bit_len();

    let mut flags = if !inner.spatial.lf.adaptive_smoothing {
        FLAG_SKIP_ADAPTIVE_LF_SMOOTHING
    } else {
        0
    };
    if ext.is_some_and(|e| !e.patches.is_empty()) {
        flags |= FLAG_PATCHES;
    }
    if ext.is_some_and(|e| !e.splines.is_empty()) {
        flags |= FLAG_SPLINES;
    }
    if ext.is_some_and(|e| e.noise.is_some()) {
        flags |= FLAG_NOISE;
    }
    let upsampling = ext.map_or(1, |e| e.effective_upsampling());
    let default_two_pass_shift = [2u8];
    let pass_shifts: &[u8] = match (inner.spatial.frame.num_passes, ext) {
        (1, _) => &[],
        (_, Some(e)) if !e.pass_shifts.is_empty() => &e.pass_shifts,
        _ => &default_two_pass_shift,
    };

    write_vardct_frame_header(
        &mut w,
        &VardctFrameHeaderSpec {
            x_qm_scale: inner.spatial.quantizer.x_qm_scale.get(),
            b_qm_scale: inner.spatial.quantizer.b_qm_scale.get(),
            restoration: inner.spatial.restoration,
            flags,
            upsampling,
            num_extra: extra_channels.len(),
            num_passes: inner.spatial.frame.num_passes,
            pass_shifts,
        },
    )?;
    let frame_header_bits = w.bit_len() - var_frame_start_bits;

    let store = write_frame_body(inner, &geometry, mode, executor)?;
    let lengths = store.lengths();
    let before_toc = w.bit_len();
    store.write(&mut w)?;
    // `write_toc` ends byte-aligned and every body is appended whole, so the
    // table's own width is what is left after the bodies are subtracted. There
    // is no second measurement of the bodies: `lengths` is the very array the
    // TOC entries were written from.
    let body_bits: u64 = lengths
        .iter()
        .map(|&n| u64::try_from(n).unwrap_or(u64::MAX).saturating_mul(8))
        .sum();
    let toc_bits = w
        .bit_len()
        .saturating_sub(before_toc)
        .saturating_sub(body_bits);

    if inner.sections.kinds.len() != lengths.len() {
        return Err(EncodeError::unsupported(
            "a section layout that does not match the sections written",
            "F.3.1",
        ));
    }
    let sections: Box<[SectionSize]> = inner
        .sections
        .kinds
        .iter()
        .zip(&lengths)
        .map(|(&kind, &bytes)| SectionSize {
            kind,
            bytes: u64::try_from(bytes).unwrap_or(u64::MAX),
        })
        .collect();

    let total = w.byte_len();
    let bytes = match mode {
        EmitMode::Store => w.into_bytes(),
        EmitMode::Count => Vec::new(),
    };
    let sizing = CodestreamSizing {
        total,
        image_headers,
        frame_header_bits,
        toc_bits,
        sections,
    };
    debug_assert!(
        mode == EmitMode::Count || sizing.total == u64::try_from(bytes.len()).unwrap_or(u64::MAX),
        "stored emit total must equal buffer length"
    );
    Ok(Emission { bytes, sizing })
}

/// Builds every section of the frame, in F.3.1 order.
fn write_frame_body(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    mode: EmitMode,
    executor: &crate::EncodeExecutor,
) -> Result<SectionStore> {
    let num_passes = usize::try_from(plan.spatial.frame.num_passes).unwrap_or(1);
    let mut pass_orders = Vec::with_capacity(num_passes);
    let mut prepared_passes = Vec::with_capacity(num_passes);
    for p in 0..num_passes {
        let pass_plan = plan
            .entropy
            .passes
            .get(p)
            .ok_or_else(|| EncodeError::unsupported("a frame with missing pass", "F.6"))?;
        let orders = OrderTables::from_order_set(&pass_plan.orders);
        let p_u32 = u32::try_from(p).unwrap_or(0);
        let prepared = prepare_pass_groups(plan, geometry, p_u32, &orders, executor)?;
        pass_orders.push(orders);
        prepared_passes.push(prepared);
    }

    let mut store = match mode {
        EmitMode::Store => SectionStore::new(),
        EmitMode::Count => SectionStore::counting(),
    };
    let n_lf = usize::try_from(geometry.num_lf_groups()).unwrap_or(0);
    let n_pg = usize::try_from(geometry.num_groups()).unwrap_or(0);
    diagnostics::note_sections(plan.sections.kinds.len(), n_lf, n_pg * num_passes);
    if geometry.is_single_section() {
        let mut body = match mode {
            EmitMode::Store => BitWriter::new(),
            EmitMode::Count => BitWriter::counting(),
        };
        write_lf_global(plan, geometry, &mut body)?;
        write_lf_group(plan, geometry, LfGroupId::new(0), &mut body)?;
        write_hf_global(plan, geometry, &prepared_passes, &mut body)?;
        if let (Some(orders), Some(prepared)) = (pass_orders.first(), prepared_passes.first()) {
            prepared.write_pass_group(plan, geometry, orders, 0, 0, &mut body)?;
        }
        body.zero_pad_to_byte();
        if mode == EmitMode::Store {
            store.push(body.into_bytes());
        } else {
            store.push_len(usize::try_from(body.byte_len()).unwrap_or(usize::MAX));
        }
        return Ok(store);
    }

    store_push(
        &mut store,
        mode,
        section_result(mode, |w| write_lf_global(plan, geometry, w))?,
    );

    let total_pg = n_pg.saturating_mul(num_passes);
    let parts = crate::resources::ordered_map_with(n_lf + 1 + total_pg, executor, |index| {
        if index < n_lf {
            let id = LfGroupId::new(u32::try_from(index).unwrap_or(u32::MAX));
            section_result(mode, |w| write_lf_group(plan, geometry, id, w))
        } else if index == n_lf {
            section_result(mode, |w| {
                write_hf_global(plan, geometry, &prepared_passes, w)
            })
        } else {
            let pg_linear = index - n_lf - 1;
            let pass_idx = pg_linear / n_pg.max(1);
            let group = u64::try_from(pg_linear % n_pg.max(1)).unwrap_or(u64::MAX);
            let pass_u32 = u32::try_from(pass_idx).unwrap_or(0);
            let orders = pass_orders
                .get(pass_idx)
                .ok_or_else(|| EncodeError::unsupported("pass index out of bounds", "G.4"))?;
            let prepared = prepared_passes
                .get(pass_idx)
                .ok_or_else(|| EncodeError::unsupported("pass index out of bounds", "G.4"))?;
            section_result(mode, |w| {
                prepared.write_pass_group(plan, geometry, orders, pass_u32, group, w)
            })
        }
    })?;
    for part in parts {
        store_push(&mut store, mode, part);
    }
    Ok(store)
}

/// One section as either retained bytes or a count-only length.
enum SectionPart {
    Bytes(Vec<u8>),
    Len(usize),
}

fn section_result(
    mode: EmitMode,
    body: impl FnOnce(&mut BitWriter) -> Result<()>,
) -> Result<SectionPart> {
    match mode {
        EmitMode::Store => Ok(SectionPart::Bytes(section_bytes(body)?)),
        EmitMode::Count => Ok(SectionPart::Len(section_len(body)?)),
    }
}

fn store_push(store: &mut SectionStore, mode: EmitMode, part: SectionPart) {
    match (mode, part) {
        (EmitMode::Store, SectionPart::Bytes(b)) => store.push(b),
        (EmitMode::Count, SectionPart::Len(n)) => store.push_len(n),
        (EmitMode::Store, SectionPart::Len(n)) => store.push(vec![0; n]),
        (EmitMode::Count, SectionPart::Bytes(b)) => store.push_len(b.len()),
    }
}

/// Runs `body` into a fresh byte-aligned section buffer.
fn section_bytes(body: impl FnOnce(&mut BitWriter) -> Result<()>) -> Result<Vec<u8>> {
    let mut w = BitWriter::new();
    body(&mut w)?;
    w.zero_pad_to_byte();
    Ok(w.into_bytes())
}

/// Runs `body` into a counting writer and returns the byte-aligned length.
fn section_len(body: impl FnOnce(&mut BitWriter) -> Result<()>) -> Result<usize> {
    let mut w = BitWriter::counting();
    body(&mut w)?;
    w.zero_pad_to_byte();
    Ok(usize::try_from(w.byte_len()).unwrap_or(usize::MAX))
}

// ---------------------------------------------------------------------------
// I.2.2 — HF block context
// ---------------------------------------------------------------------------

/// Writes the HF block-context model (18181-1 I.2.2).
///
/// The default map is one bit. A custom model writes the three LF threshold
/// vectors, the QF thresholds, and a C.2.2 clustering map of length `bsize`.
fn write_hf_block_context(model: &HfBlockContextPlan, w: &mut BitWriter) -> Result<()> {
    match model {
        HfBlockContextPlan::Default => {
            w.write_bits(1, 1)?;
            Ok(())
        }
        HfBlockContextPlan::Custom {
            lf_thresholds,
            qf_thresholds,
            map,
        } => {
            w.write_bits(1, 0)?;
            for row in lf_thresholds {
                let count = u32::try_from(row.len()).map_err(|_| EncodeError::ValueOutOfRange {
                    what: "nb_lf_thr",
                    value: i64::try_from(row.len()).unwrap_or(i64::MAX),
                })?;
                if count > 15 {
                    return Err(EncodeError::ValueOutOfRange {
                        what: "nb_lf_thr",
                        value: i64::from(count),
                    });
                }
                w.write_bits(4, count)?;
                for &threshold in row {
                    w.write_u32(&LF_THRESHOLD_SPEC, pack_signed(threshold))?;
                }
            }
            let qf_count =
                u32::try_from(qf_thresholds.len()).map_err(|_| EncodeError::ValueOutOfRange {
                    what: "nb_qf_thr",
                    value: i64::try_from(qf_thresholds.len()).unwrap_or(i64::MAX),
                })?;
            if qf_count > 15 {
                return Err(EncodeError::ValueOutOfRange {
                    what: "nb_qf_thr",
                    value: i64::from(qf_count),
                });
            }
            w.write_bits(4, qf_count)?;
            for &threshold in qf_thresholds {
                // Decoder stores `1 + U32(...)`; refuse a zero threshold so the
                // subtraction cannot wrap.
                let raw = threshold
                    .checked_sub(1)
                    .ok_or(EncodeError::ValueOutOfRange {
                        what: "qf_threshold",
                        value: i64::from(threshold),
                    })?;
                w.write_u32(&QF_THRESHOLD_SPEC, raw)?;
            }
            let context_map = ContextMap::new(map.clone())?;
            context_map.write(w, ContextMapForm::Auto)?;
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// G.1 — LfGlobal
// ---------------------------------------------------------------------------

fn write_lf_global(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    w: &mut BitWriter,
) -> Result<()> {
    let ext = plan.extensions.as_deref();
    if let Some(e) = ext {
        if !e.patches.is_empty() {
            features::write_patches_bundle(w, &e.patches, &e.extra_channels)?;
        }
        if !e.splines.is_empty() {
            features::write_splines_bundle(w, &e.splines)?;
        }
        if let Some(ref noise) = e.noise {
            features::write_noise_params(w, noise)?;
        }
    }

    // G.1.2 LfChannelDequantization: 1-bit `all_default` when matching Table G.2
    // defaults, otherwise three F16() channel multipliers (`m_x_lf`, `m_y_lf`, `m_b_lf`).
    let lf_deq = plan.spatial.lf.channel_dequant;
    if lf_deq == LfDecision::default().channel_dequant {
        w.write_bool(true);
    } else {
        w.write_bool(false);
        for val in lf_deq {
            w.write_f16(val)?;
        }
    }

    // I.2.1 Quantizer.
    w.write_u32(
        &GLOBAL_SCALE_SPEC,
        plan.spatial.quantizer.global_scale.get(),
    )?;
    w.write_u32(&QUANT_LF_SPEC, plan.spatial.quantizer.quant_lf.get())?;

    write_hf_block_context(&plan.entropy.block_context, w)?;

    let corr = plan.spatial.lf.correlation;
    if corr == LfCorrelationDecision::default() {
        w.write_bool(true);
    } else {
        w.write_bool(false);
        w.write_u32(&COLOUR_FACTOR_SPEC, corr.colour_factor)?;
        w.write_bits(16, 0x0000)?;
        w.write_bits(16, 0x3c00)?;
        w.write_bits(8, u32::from(corr.x_factor_lf))?;
        w.write_bits(8, u32::from(corr.b_factor_lf))?;
    }

    // G.1.3 GlobalModular: leading Bool() (`have_global_tree = false`), followed
    // by the GlobalModular sub-bitstream over `num_extra` channels.
    w.write_bool(false);
    let extra_planes = ext.map_or(&[][..], |e| e.extra_planes.as_slice());
    if extra_planes.is_empty() {
        write_modular_stream(w, &[])?;
    } else if geometry.width() <= geometry.group_dim() && geometry.height() <= geometry.group_dim()
    {
        if let Some(slice) = ext
            .and_then(|e| e.extra_cache.as_deref())
            .and_then(|c| c.global.as_ref())
        {
            w.write_raw_bitstream(&slice.bytes, slice.bit_len)?;
        } else {
            let channels: Vec<(&[i32], u32, u32)> = extra_planes
                .iter()
                .map(|samples| (samples.as_slice(), geometry.width(), geometry.height()))
                .collect();
            let (bytes, bit_len) = crate::modular::encode_extra_channels_modular_rect(&channels)?;
            w.write_raw_bitstream(&bytes, bit_len)?;
        }
    } else {
        features::write_empty_global_modular_header(w)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// G.2 — LfGroup
// ---------------------------------------------------------------------------

fn write_lf_group(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    id: LfGroupId,
    w: &mut BitWriter,
) -> Result<()> {
    let index = usize::try_from(id.index()).unwrap_or(usize::MAX);
    let spatial = plan
        .spatial
        .lf_groups
        .get(index)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;
    let quantized = plan
        .quantized
        .lf_groups
        .get(index)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;
    let grid = geometry
        .lf_group_blocks(id)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;

    // --- G.2.2 LF coefficients ---
    w.write_bits(2, u32::from(plan.spatial.lf.extra_precision))?;
    // The three LfQuant channels go on the wire as Y, X, B — I.4 states that
    // order for HF coefficients and G.2.2's "three channels" was found to obey
    // it too; `jpxl-decode`'s `LF_QUANT_CHANNEL_ORDER_IS_XYB` records the
    // fixture evidence. A `[X, Y, B]` stream decodes to swapped chroma, which
    // the oracle tests below would catch immediately.
    let planes: [&[i32]; NUM_CHANNELS] = [
        quantized.lf.plane(1).unwrap_or(&[]),
        quantized.lf.plane(0).unwrap_or(&[]),
        quantized.lf.plane(2).unwrap_or(&[]),
    ];
    let lf_channels: Vec<OutChannel<'_>> = planes
        .into_iter()
        .map(|samples| OutChannel {
            width: grid.width,
            height: grid.height,
            samples,
        })
        .collect();
    write_modular_stream(w, &lf_channels)?;

    // --- G.2.3 ModularLfGroup: no extra channels, so nothing at all ---
    write_modular_stream(w, &[])?;

    // --- G.2.4 HF metadata ---
    let total_blocks = grid.area();
    let nb_blocks = spatial.nb_blocks();
    let extra =
        u32::try_from(nb_blocks.saturating_sub(1)).map_err(|_| EncodeError::ValueOutOfRange {
            what: "nb_blocks",
            value: i64::try_from(nb_blocks).unwrap_or(i64::MAX),
        })?;
    w.write_bits(ceil_log2(total_blocks.max(1)), extra)?;

    let tiles = geometry
        .lf_group_cfl_tiles(id)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;
    let x_from_y: Vec<i32> = spatial.cfl.x_from_y().iter().map(|f| f.get()).collect();
    let b_from_y: Vec<i32> = spatial.cfl.b_from_y().iter().map(|f| f.get()).collect();
    // BlockInfo is two rows by nb_blocks columns: DctSelect then mul.
    let [dct_select, mul] = spatial.block_info_rows();
    let block_info: Vec<i32> = dct_select.into_iter().chain(mul).collect();
    let sharpness: Vec<i32> = spatial
        .sharpness
        .values()
        .iter()
        .map(|&v| i32::from(v))
        .collect();
    let nb_blocks_u32 = u32::try_from(nb_blocks).unwrap_or(u32::MAX);

    write_modular_stream(
        w,
        &[
            OutChannel {
                width: tiles.width,
                height: tiles.height,
                samples: &x_from_y,
            },
            OutChannel {
                width: tiles.width,
                height: tiles.height,
                samples: &b_from_y,
            },
            OutChannel {
                width: nb_blocks_u32,
                height: 2,
                samples: &block_info,
            },
            OutChannel {
                width: grid.width,
                height: grid.height,
                samples: &sharpness,
            },
        ],
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// G.3 — HfGlobal
// ---------------------------------------------------------------------------

fn write_f16_scaled(w: &mut BitWriter, val: f64, scale: f64) -> Result<()> {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "wire F16() parameters are converted via f32_to_f16_bits"
    )]
    let wire = (val / scale) as f32;
    w.write_f16(wire).map_err(EncodeError::from)
}

fn write_dct_params_3xn(w: &mut BitWriter, rows: &[Vec<f64>; 3]) -> Result<()> {
    let n = rows.first().map_or(0, Vec::len);
    if !(1..=16).contains(&n) || rows.iter().any(|r| r.len() != n) {
        return Err(EncodeError::ValueOutOfRange {
            what: "dequant num_params",
            value: i64::try_from(n).unwrap_or(i64::MAX),
        });
    }
    w.write_bits(4, u32::try_from(n - 1).unwrap_or(0))?;
    for row in rows {
        for (i, &val) in row.iter().enumerate() {
            write_f16_scaled(w, val, if i == 0 { 64.0 } else { 1.0 })?;
        }
    }
    Ok(())
}

fn write_dequant_matrices(
    dm: Option<&jpxl_core::dequant::DequantMatrices>,
    w: &mut BitWriter,
) -> Result<()> {
    use jpxl_core::dequant::{EncodingMode, default_params};
    let Some(dm) = dm else {
        w.write_bool(true);
        return Ok(());
    };
    let all_def = (0..jpxl_core::varblock::NUM_DEQUANT_MATRICES)
        .all(|idx| matches!((dm.params(idx), default_params(idx)), (Ok(a), Ok(b)) if *a == b));
    if all_def {
        w.write_bool(true);
        return Ok(());
    }

    w.write_bool(false);
    for index in 0..jpxl_core::varblock::NUM_DEQUANT_MATRICES {
        let entry = dm
            .params(index)
            .map_err(|_| EncodeError::unsupported("missing I.2.4 entry", "I.2.4"))?;
        if let Ok(def) = default_params(index)
            && *entry == def
        {
            w.write_bits(3, EncodingMode::Library as u32)?;
            continue;
        }
        w.write_bits(3, entry.mode() as u32)?;
        match entry.mode() {
            EncodingMode::Library => {}
            EncodingMode::Hornuss | EncodingMode::Dct2 => {
                for row in entry.mode_params() {
                    for &val in row {
                        write_f16_scaled(w, val, 64.0)?;
                    }
                }
            }
            EncodingMode::Dct4 => {
                for row in entry.mode_params() {
                    for &val in row {
                        write_f16_scaled(w, val, 64.0)?;
                    }
                }
                write_dct_params_3xn(w, entry.dct_params())?;
            }
            EncodingMode::Dct4x8 => {
                for row in entry.mode_params() {
                    for &val in row {
                        write_f16_scaled(w, val, 1.0)?;
                    }
                }
                write_dct_params_3xn(w, entry.dct_params())?;
            }
            EncodingMode::Afv => {
                for row in entry.mode_params() {
                    for (i, &val) in row.iter().enumerate() {
                        write_f16_scaled(w, val, if i < 6 { 64.0 } else { 1.0 })?;
                    }
                }
                write_dct_params_3xn(w, entry.dct_params())?;
                write_dct_params_3xn(w, entry.dct4x4_params())?;
            }
            EncodingMode::Dct => {
                write_dct_params_3xn(w, entry.dct_params())?;
            }
            EncodingMode::Raw => {
                return Err(EncodeError::unsupported(
                    "RAW dequantization matrix emission",
                    "I.2.4",
                ));
            }
        }
    }
    Ok(())
}

fn write_hf_global(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    prepared_passes: &[PreparedPassGroups],
    w: &mut BitWriter,
) -> Result<()> {
    write_dequant_matrices(plan.spatial.dequant_matrices.as_deref(), w)?;

    // I.2.6: num_hf_presets = u(ceil(log2(num_groups))) + 1.
    let bits = ceil_log2(geometry.num_groups().max(1));
    w.write_bits(bits, plan.entropy.num_hf_presets.saturating_sub(1))?;

    // I.3 HfPass, once per pass.
    for pass in 0..plan.spatial.frame.num_passes {
        let p_idx = usize::try_from(pass).unwrap_or(usize::MAX);
        let entropy_pass = plan
            .entropy
            .passes
            .get(p_idx)
            .ok_or_else(|| EncodeError::unsupported("a frame with missing pass", "F.6"))?;
        let prepared = prepared_passes
            .get(p_idx)
            .ok_or_else(|| EncodeError::unsupported("missing prepared pass tables", "I.3"))?;
        write_hf_coeff_orders(entropy_pass, w)?;
        prepared.tables.write_bundle(w)?;
    }
    Ok(())
}

/// F.3.2's `GetContext(x) = min(7, ceil(log2(x + 1)))`.
const fn permutation_context(x: u32) -> usize {
    let bits = if x == 0 { 0 } else { 32 - x.leading_zeros() };
    if bits > 7 { 7 } else { bits as usize }
}

/// Number of pre-clustered distributions of the F.3.2 permutation stream —
/// the count `GetContext` can address. The decoder pins the same value in
/// `jpxl-decode`'s `frame::toc`.
const PERMUTATION_NUM_DIST: usize = 8;

/// A permutation's Lehmer code: the exact inverse of F.3.2's reconstruction
/// (`temp` starts as `[0, size)`; each step emits the index of the next
/// element and removes it).
///
/// # Errors
///
/// [`EncodeError::Unsupported`] if `perm` is not a permutation of `0..len`.
fn permutation_to_lehmer(perm: &[u32]) -> Result<Vec<u32>> {
    let mut temp: Vec<u32> = (0..u32::try_from(perm.len()).unwrap_or(u32::MAX)).collect();
    let mut lehmer = Vec::with_capacity(perm.len());
    for &element in perm {
        let Some(index) = temp.iter().position(|&t| t == element) else {
            return Err(EncodeError::unsupported(
                "a coefficient order that is not a permutation",
                "F.3.2",
            ));
        };
        lehmer.push(u32::try_from(index).unwrap_or(u32::MAX));
        temp.remove(index);
    }
    Ok(lehmer)
}

/// Writes I.3.1's `used_orders` and, when non-zero, the shared F.3.2
/// permutation stream the decoder consumes for every used `(Order ID,
/// channel)` pair.
///
/// The stream mirrors `jpxl-decode`'s `read_hf_coeff_orders` exactly: one
/// entropy stream (eight pre-clustered distributions, C.1) opened once,
/// carrying per permutation an `end` symbol in context `GetContext(size)`
/// followed by `end` Lehmer values, each in the context of its predecessor;
/// permutations trim their trailing zero Lehmer entries and never permute the
/// LLF prefix (`skip = size / 64`). An override on some channels of a used
/// Order ID writes identity permutations (`end = 0`) for the others.
fn write_hf_coeff_orders(
    pass: &crate::vardct::plan::HfPassEntropyPlan,
    w: &mut BitWriter,
) -> Result<()> {
    use jpxl_core::varblock::{NUM_ORDER_IDS, natural_coeff_order_ref, order_id_dims};

    let overrides = pass.orders.overrides();
    let mut used = 0u32;
    for over in overrides {
        used |= 1u32 << u32::from(over.order_id.get());
    }
    w.write_u32(&USED_ORDERS_SPEC, used)?;
    if used == 0 {
        return Ok(());
    }

    // The symbol sequence, in exactly the order the decoder reads it.
    let mut symbols: Vec<(usize, u32)> = Vec::new();
    for order_id in 0..NUM_ORDER_IDS {
        if (used >> order_id) & 1 == 0 {
            continue;
        }
        let natural = order_id_dims(order_id)
            .and_then(|(bw, bh)| natural_coeff_order_ref(bw, bh))
            .unwrap_or_default();
        let size = u32::try_from(natural.len()).unwrap_or(u32::MAX);
        let skip = size / 64;
        // Cell -> natural-order position, for deriving `nat_ord_perm` from a
        // stored order table (which holds cells).
        let mut position_of = vec![u32::MAX; natural.len()];
        for (position, &cell) in natural.iter().enumerate() {
            if let Some(slot) = position_of.get_mut(usize::try_from(cell).unwrap_or(usize::MAX)) {
                *slot = u32::try_from(position).unwrap_or(u32::MAX);
            }
        }

        for channel in 0..3u8 {
            let perm: Vec<u32> = match overrides
                .iter()
                .find(|o| usize::from(o.order_id.get()) == order_id && o.channel == channel)
            {
                None => (0..size).collect(),
                Some(over) => over
                    .table
                    .iter()
                    .map(|&cell| {
                        position_of
                            .get(usize::try_from(cell).unwrap_or(usize::MAX))
                            .copied()
                            .unwrap_or(u32::MAX)
                    })
                    .collect(),
            };
            let lehmer = permutation_to_lehmer(&perm)?;
            if lehmer
                .iter()
                .take(usize::try_from(skip).unwrap_or(0))
                .any(|&l| l != 0)
            {
                return Err(EncodeError::unsupported(
                    "a coefficient order that permutes the LLF prefix",
                    "F.3.2",
                ));
            }
            let end = lehmer
                .iter()
                .rposition(|&l| l != 0)
                .map_or(0, |last| last + 1)
                .saturating_sub(usize::try_from(skip).unwrap_or(0));

            symbols.push((
                permutation_context(size),
                u32::try_from(end).unwrap_or(u32::MAX),
            ));
            let mut previous = 0u32;
            for index in 0..end {
                let value = lehmer
                    .get(usize::try_from(skip).unwrap_or(0) + index)
                    .copied()
                    .unwrap_or(0);
                let context = permutation_context(if index > 0 { previous } else { 0 });
                symbols.push((context, value));
                previous = value;
            }
        }
    }

    // One self-contained stream: trial single-cluster and per-context Prefix vs
    // ANS bundles over the Lehmer sequence and emit the shortest encoding.
    let mut census = TokenCensus::new(PERMUTATION_NUM_DIST)?;
    for &(context, value) in &symbols {
        census.record(context, value)?;
    }
    if symbols.is_empty() {
        census.record(0, 0)?;
    }
    let candidate_maps = [
        ContextMap::new(vec![0u8; PERMUTATION_NUM_DIST])?,
        ContextMap::identity(PERMUTATION_NUM_DIST)?,
    ];
    let candidate_modes = [CodingMode::Prefix, CodingMode::Ans];
    let candidate_confs = [
        HybridUintConfig::new(4, 2, 0)?,
        HybridUintConfig::new(2, 0, 0)?,
        HybridUintConfig::new(0, 0, 0)?,
    ];
    let mut best_stream: Option<BitWriter> = None;
    for cmap in &candidate_maps {
        for &mode in &candidate_modes {
            for &conf in &candidate_confs {
                let configs = vec![conf; cmap.num_clusters()];
                let Ok(encoder_plan) = EncoderPlan::clustered(cmap.clone(), mode, configs) else {
                    continue;
                };
                let Ok(tables) = EntropyTables::build(&encoder_plan, &census) else {
                    continue;
                };
                let mut probe = BitWriter::new();
                if tables.write_bundle(&mut probe).is_err() {
                    continue;
                }
                let mut encoder = SymbolEncoder::new(&tables);
                let mut ok = true;
                for &(context, value) in &symbols {
                    if encoder.push_uint(context, value).is_err() {
                        ok = false;
                        break;
                    }
                }
                if !ok || encoder.write_stream(&mut probe).is_err() {
                    continue;
                }
                if best_stream
                    .as_ref()
                    .is_none_or(|b| probe.bit_len() < b.bit_len())
                {
                    best_stream = Some(probe);
                }
            }
        }
    }
    let chosen = best_stream.ok_or_else(|| {
        EncodeError::unsupported("no legal entropy encoding for HfCoeffOrder", "F.3.2")
    })?;
    w.append_writer(&chosen)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// G.4 — PassGroup
// ---------------------------------------------------------------------------

#[must_use]
pub fn pass_slice_for(plan: &EmissionPlan, pass: u32) -> PassSlice {
    if plan.spatial.frame.num_passes <= 1 {
        return PassSlice::All;
    }
    let shift = plan
        .extensions
        .as_deref()
        .and_then(|e| e.pass_shifts.first().copied())
        .unwrap_or(2)
        .clamp(1, 3);
    if pass == 0 {
        PassSlice::Coarse { shift }
    } else {
        PassSlice::Refinement { shift }
    }
}

/// Pre-encodes all extra-channel Modular sections (`GlobalModular` for
/// single-group frames, or per-`PassGroup` tiles in parallel for multi-group
/// frames) so rate/quality probes never re-encode invariant extra channels.
pub fn preencode_extra_channels(
    geometry: &VardctGeometry,
    extra_planes: &[Vec<i32>],
    executor: &crate::EncodeExecutor,
) -> Result<crate::vardct::plan::PreEncodedExtraChannels> {
    use crate::vardct::plan::{EncodedBitSlice, PreEncodedExtraChannels};

    if extra_planes.is_empty() {
        return Ok(PreEncodedExtraChannels {
            global: None,
            groups: Vec::new(),
            total_bits: 0,
        });
    }
    if geometry.width() <= geometry.group_dim() && geometry.height() <= geometry.group_dim() {
        let channels: Vec<(&[i32], u32, u32)> = extra_planes
            .iter()
            .map(|samples| (samples.as_slice(), geometry.width(), geometry.height()))
            .collect();
        let (bytes, bit_len) = crate::modular::encode_extra_channels_modular_rect(&channels)?;
        return Ok(PreEncodedExtraChannels {
            global: Some(EncodedBitSlice { bytes, bit_len }),
            groups: Vec::new(),
            total_bits: bit_len,
        });
    }
    let n_groups = usize::try_from(geometry.num_groups()).unwrap_or(0);
    let fw = geometry.width() as usize;
    let groups = executor.map_ordered(n_groups, |group_idx| {
        let rect = geometry
            .group_rect(group_idx as u64)
            .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4.2"))?;
        let rw = rect.width as usize;
        let rh = rect.height as usize;
        let mut sub_planes: Vec<Vec<i32>> = Vec::with_capacity(extra_planes.len());
        for full in extra_planes {
            let mut sub = vec![0i32; rw.saturating_mul(rh)];
            for ry in 0..rh {
                let src_start = (rect.y0 as usize + ry)
                    .saturating_mul(fw)
                    .saturating_add(rect.x0 as usize);
                if let (Some(dst), Some(src)) = (
                    sub.get_mut(ry * rw..(ry + 1) * rw),
                    full.get(src_start..src_start + rw),
                ) {
                    dst.copy_from_slice(src);
                }
            }
            sub_planes.push(sub);
        }
        let channels: Vec<(&[i32], u32, u32)> = sub_planes
            .iter()
            .map(|samples| (samples.as_slice(), rect.width, rect.height))
            .collect();
        let (bytes, bit_len) = crate::modular::encode_extra_channels_modular_rect(&channels)?;
        Ok::<EncodedBitSlice, EncodeError>(EncodedBitSlice { bytes, bit_len })
    })?;
    let total_bits = groups
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(s.bit_len));
    Ok(PreEncodedExtraChannels {
        global: None,
        groups,
        total_bits,
    })
}

/// Writes G.4.2 Modular group extra-channel rectangles for `(pass, group)`.
fn write_pass_group_extra_channels(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    pass: u32,
    group: u64,
    w: &mut BitWriter,
) -> Result<()> {
    let Some(ext) = plan.extensions.as_deref() else {
        return write_modular_stream(w, &[]);
    };
    if ext.extra_planes.is_empty() {
        return write_modular_stream(w, &[]);
    }
    // Small frames (`<= group_dim` on both axes) already emitted all extra
    // channels in `GlobalModular`; multi-pass streams with `num_ds == 0` emit
    // extra channels only in the final pass (`pass + 1 == num_passes`).
    if (geometry.width() <= geometry.group_dim() && geometry.height() <= geometry.group_dim())
        || pass + 1 != plan.spatial.frame.num_passes
    {
        return write_modular_stream(w, &[]);
    }
    if let Some(slice) = ext
        .extra_cache
        .as_deref()
        .and_then(|c| usize::try_from(group).ok().and_then(|g| c.groups.get(g)))
    {
        w.write_raw_bitstream(&slice.bytes, slice.bit_len)?;
        return Ok(());
    }
    let rect = geometry
        .group_rect(group)
        .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4.2"))?;
    let fw = geometry.width() as usize;
    let rw = rect.width as usize;
    let rh = rect.height as usize;
    let mut sub_planes: Vec<Vec<i32>> = Vec::with_capacity(ext.extra_planes.len());
    for full in &ext.extra_planes {
        let mut sub = vec![0i32; rw.saturating_mul(rh)];
        for ry in 0..rh {
            let src_start = (rect.y0 as usize + ry)
                .saturating_mul(fw)
                .saturating_add(rect.x0 as usize);
            if let (Some(dst), Some(src)) = (
                sub.get_mut(ry * rw..(ry + 1) * rw),
                full.get(src_start..src_start + rw),
            ) {
                dst.copy_from_slice(src);
            }
        }
        sub_planes.push(sub);
    }
    let channels: Vec<(&[i32], u32, u32)> = sub_planes
        .iter()
        .map(|samples| (samples.as_slice(), rect.width, rect.height))
        .collect();
    let (bytes, bit_len) = crate::modular::encode_extra_channels_modular_rect(&channels)?;
    w.write_raw_bitstream(&bytes, bit_len)?;
    Ok(())
}

#[cfg(not(feature = "hf-token-tape"))]
fn write_pass_group(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    orders: &OrderTables,
    tables: &EntropyTables,
    pass: u32,
    group: u64,
    w: &mut BitWriter,
) -> Result<()> {
    let bits = ceil_log2(u64::from(plan.entropy.num_hf_presets.max(1)));
    let hfp = group_hfp(plan, pass, group)?;
    w.write_bits(bits, hfp)?;

    let (walk, varblocks) = pass_group_walk(plan, geometry, orders, pass, group)?;
    let slice = pass_slice_for(plan, pass);
    let mut sink = SymbolSinkAdapter {
        encoder: SymbolEncoder::new(tables),
        error: None,
    };
    walk_pass_group_sliced(&walk, &varblocks, slice, &mut sink).map_err(EncodeError::Plan)?;
    if let Some(error) = sink.error {
        return Err(EncodeError::from(error));
    }
    sink.encoder.write_stream(w)?;

    write_pass_group_extra_channels(plan, geometry, pass, group, w)?;
    Ok(())
}

/// I.4's `hfp` for one pass group, from the pass's assignment table.
fn group_hfp(plan: &EmissionPlan, pass: u32, group: u64) -> Result<u32> {
    let p_idx = usize::try_from(pass).unwrap_or(0);
    let pass_plan = plan
        .entropy
        .passes
        .get(p_idx)
        .or_else(|| plan.entropy.passes.first())
        .ok_or_else(|| EncodeError::unsupported("a frame with no pass", "F.6"))?;
    let index = usize::try_from(group).unwrap_or(usize::MAX);
    let preset = pass_plan
        .group_presets
        .get(index)
        .ok_or_else(|| EncodeError::unsupported("a group past the preset table", "I.4"))?;
    Ok(preset.get())
}

/// Feeds I.4's events into `jpxl-entropy`'s replay encoder.
///
/// [`HfEventSink`] is infallible by design — a census cannot fail — so the
/// first entropy error is parked here and raised by the caller. Dropping it
/// silently would produce a short stream that no decoder could explain.
#[cfg(not(feature = "hf-token-tape"))]
struct SymbolSinkAdapter<'a> {
    encoder: SymbolEncoder<'a>,
    error: Option<jpxl_entropy::EntropyError>,
}

#[cfg(not(feature = "hf-token-tape"))]
impl SymbolSinkAdapter<'_> {
    fn push(&mut self, context: PreContextId, value: u32) {
        if self.error.is_some() {
            return;
        }
        let ctx = usize::try_from(context.get()).unwrap_or(usize::MAX);
        if let Err(e) = self.encoder.push_uint(ctx, value) {
            self.error = Some(e);
        }
    }
}

#[cfg(not(feature = "hf-token-tape"))]
impl HfEventSink for SymbolSinkAdapter<'_> {
    fn nonzeros(&mut self, context: PreContextId, value: u32) {
        self.push(context, value);
    }

    fn coefficient(&mut self, context: PreContextId, value: u32) {
        self.push(context, value);
    }
}

// ---------------------------------------------------------------------------
// The walk's inputs
// ---------------------------------------------------------------------------

/// Builds one pass group's walk inputs from the plan.
///
/// The varblocks come out of their LF group's `BlockInfo` sequence, filtered to
/// this pass group and rebased on it: I.4's `NonZeros` grid is group-scoped, so
/// a varblock's coordinates in the walk are group-relative even though the plan
/// stores them LF-group-relative. Validation has already proved no varblock
/// straddles a pass-group edge, which is what makes the filter a partition.
fn pass_group_walk<'a>(
    plan: &'a EmissionPlan,
    geometry: &VardctGeometry,
    orders: &'a OrderTables,
    pass: u32,
    group: u64,
) -> Result<(PassGroupWalk<'a>, Vec<WalkVarblock<'a>>)> {
    let rect = geometry
        .group_rect(group)
        .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4"))?;
    let id = geometry
        .lf_group_of(group)
        .ok_or_else(|| EncodeError::unsupported("a group outside every LF group", "G.2"))?;
    let lf_rect = geometry
        .lf_group_rect(id)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;
    let lf_grid = geometry
        .lf_group_blocks(id)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;
    let index = usize::try_from(id.index()).unwrap_or(usize::MAX);
    let spatial = plan
        .spatial
        .lf_groups
        .get(index)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;
    let quantized = plan
        .quantized
        .lf_groups
        .get(index)
        .ok_or_else(|| EncodeError::unsupported("an LF group past the grid", "G.2"))?;

    let origin_bx = (rect.x0 - lf_rect.x0) / 8;
    let origin_by = (rect.y0 - lf_rect.y0) / 8;
    let blocks_w = rect.width.div_ceil(8);
    let blocks_h = rect.height.div_ceil(8);

    // The LF group's varblocks are in raster order of their origins (the
    // cover invariant `validate` enforces, "greedy raster origin"), so the
    // group's varblocks all lie in the contiguous run of rows
    // `origin_by..origin_by + blocks_h`: start at the first block of that row
    // band and stop at its end instead of scanning the whole LF group for
    // every one of its pass groups.
    debug_assert!(
        spatial
            .blocks
            .iter()
            .zip(spatial.blocks.iter().skip(1))
            .all(|(a, b)| (a.origin.by(), a.origin.bx()) <= (b.origin.by(), b.origin.bx())),
        "LF group varblocks must be in raster order"
    );
    let first = spatial
        .blocks
        .partition_point(|block| block.origin.by() < origin_by);
    let mut varblocks = Vec::new();
    for (i, block) in spatial.blocks.iter().enumerate().skip(first) {
        let (bx, by) = (block.origin.bx(), block.origin.by());
        if by >= origin_by + blocks_h {
            break;
        }
        if bx < origin_bx || by < origin_by {
            continue;
        }
        let (lx, ly) = (bx - origin_bx, by - origin_by);
        if lx >= blocks_w || ly >= blocks_h {
            continue;
        }
        let cell = usize::try_from(u64::from(by) * u64::from(lf_grid.width) + u64::from(bx))
            .unwrap_or(usize::MAX);
        let qdc = core::array::from_fn(|c| {
            quantized
                .lf
                .plane(c)
                .and_then(|p| p.get(cell))
                .copied()
                .unwrap_or(0)
        });
        let coefficients = quantized
            .coefficients
            .get(i)
            .ok_or_else(|| EncodeError::unsupported("a varblock with no coefficients", "I.4"))?;
        varblocks.push(WalkVarblock {
            bx: lx,
            by: ly,
            transform: block.transform,
            hf_mul: block.hf_mul.get(),
            qdc,
            coefficients,
        });
    }

    let hfp = u64::from(group_hfp(plan, pass, group)?);
    let nb_block_ctx = plan.entropy.block_context.nb_block_ctx();
    // I.4: `offset = 495 * nb_block_ctx * hfp`.
    let offset = 495u64.saturating_mul(nb_block_ctx).saturating_mul(hfp);

    Ok((
        PassGroupWalk {
            blocks_w,
            blocks_h,
            block_context: &plan.entropy.block_context,
            orders,
            offset,
        },
        varblocks,
    ))
}

// ---------------------------------------------------------------------------
// The entropy census (Encoder-plan1.md §9.2)
// ---------------------------------------------------------------------------

/// Drives every I.4 event of the frame's single pass through `sink`.
///
/// Public because the policy crate needs the same events to *choose* a
/// clustering, and it must not re-derive the walk to get them: two walks means
/// two chances to disagree about a context index, and the disagreement would
/// surface as an unexplainable entropy error at emission time.
///
/// # Errors
///
/// As [`walk_pass_group`], plus [`EncodeError::Unsupported`] for a geometry the
/// plan does not cover.
pub fn walk_frame(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    sink: &mut impl HfEventSink,
) -> Result<()> {
    walk_pass(plan, geometry, 0, sink)
}

/// Drives every I.4 event of `pass` (`0..num_passes`) through `sink`.
pub fn walk_pass(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    pass: u32,
    sink: &mut impl HfEventSink,
) -> Result<()> {
    let p_idx = usize::try_from(pass).unwrap_or(0);
    let orders = OrderTables::from_order_set(
        &plan
            .entropy
            .passes
            .get(p_idx)
            .or_else(|| plan.entropy.passes.first())
            .ok_or_else(|| EncodeError::unsupported("a frame with no pass", "F.6"))?
            .orders,
    );
    let slice = pass_slice_for(plan, pass);
    for group in 0..geometry.num_groups() {
        let (walk, varblocks) = pass_group_walk(plan, geometry, &orders, pass, group)?;
        walk_pass_group_sliced(&walk, &varblocks, slice, sink).map_err(EncodeError::Plan)?;
    }
    Ok(())
}

/// The number of pre-clustering contexts a plan's HF model covers (I.3.3).
#[must_use]
pub fn plan_pre_contexts(plan: &EmissionPlan) -> u64 {
    pre_context_count(
        plan.entropy.num_hf_presets,
        plan.entropy.block_context.nb_block_ctx(),
    )
}

/// Counts every I.4 event of the frame, for policy's clustering decision.
///
/// # Errors
///
/// As [`walk_frame`].
pub fn census_frame(plan: &EmissionPlan, geometry: &VardctGeometry) -> Result<CensusSink> {
    let contexts = usize::try_from(plan_pre_contexts(plan)).unwrap_or(0);
    let mut census = CensusSink::new(contexts);
    walk_frame(plan, geometry, &mut census)?;
    Ok(census)
}

/// Counts every I.4 event with pass-group walks scheduled on `executor`.
///
/// Group-local histograms contain integers, so merging them in pass-group
/// index order is byte-deterministic across worker counts.
///
/// # Errors
///
/// As [`census_frame`].
pub fn census_frame_with_executor(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    executor: &crate::EncodeExecutor,
) -> Result<CensusSink> {
    census_pass_with_executor(plan, geometry, 0, executor)
}

/// Counts every I.4 event of `pass` (`0..num_passes`) on `executor`.
pub fn census_pass_with_executor(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    pass: u32,
    executor: &crate::EncodeExecutor,
) -> Result<CensusSink> {
    let contexts = usize::try_from(plan_pre_contexts(plan)).unwrap_or(0);
    let p_idx = usize::try_from(pass).unwrap_or(0);
    let orders = OrderTables::from_order_set(
        &plan
            .entropy
            .passes
            .get(p_idx)
            .or_else(|| plan.entropy.passes.first())
            .ok_or_else(|| EncodeError::unsupported("a frame with no pass", "F.6"))?
            .orders,
    );
    let slice = pass_slice_for(plan, pass);
    let n_groups = usize::try_from(geometry.num_groups()).unwrap_or(0);
    let workers = executor.resources().workers_for(n_groups).max(1);
    let chunk = n_groups.div_ceil(workers);
    let parts = executor.map_ordered(workers, |worker| {
        let mut census = CensusSink::new(contexts);
        let start = worker.saturating_mul(chunk).min(n_groups);
        let end = start.saturating_add(chunk).min(n_groups);
        for index in start..end {
            let group = u64::try_from(index).unwrap_or(u64::MAX);
            let (walk, varblocks) = pass_group_walk(plan, geometry, &orders, pass, group)?;
            walk_pass_group_sliced(&walk, &varblocks, slice, &mut census)
                .map_err(EncodeError::Plan)?;
        }
        Ok::<_, EncodeError>(census)
    })?;
    let mut parts_iter = parts.into_iter();
    let mut census = parts_iter
        .next()
        .unwrap_or_else(|| CensusSink::new(contexts));
    for part in parts_iter {
        if !census.merge_from(part) {
            return Err(EncodeError::unsupported(
                "pass-group censuses with different context counts",
                "I.4",
            ));
        }
    }
    Ok(census)
}

/// A [`TokenCensus`] behind the [`HfEventSink`] interface.
#[cfg(not(feature = "hf-token-tape"))]
struct TokenCensusSink {
    census: TokenCensus,
    error: Option<jpxl_entropy::EntropyError>,
}

#[cfg(not(feature = "hf-token-tape"))]
impl TokenCensusSink {
    fn record(&mut self, context: PreContextId, value: u32) {
        if self.error.is_some() {
            return;
        }
        let ctx = usize::try_from(context.get()).unwrap_or(usize::MAX);
        if let Err(e) = self.census.record(ctx, value) {
            self.error = Some(e);
        }
    }
}

#[cfg(not(feature = "hf-token-tape"))]
impl HfEventSink for TokenCensusSink {
    fn nonzeros(&mut self, context: PreContextId, value: u32) {
        self.record(context, value);
    }

    fn coefficient(&mut self, context: PreContextId, value: u32) {
        self.record(context, value);
    }
}

/// The frame's entropy tables plus, with the `hf-token-tape` feature, every
/// pass group's recorded token tape (Phase 41).
///
/// Without the feature the tables come from a census walk and each pass group
/// is walked again at emission (the two-walk oracle path); with it, one walk
/// per group records a [`TokenTape`] whose per-cluster token counts build the
/// same tables, and emission replays the tape. Both paths produce identical
/// bytes (`jpxl_entropy::encode::stream::tests::token_tape_matches_symbol_encoder`
/// pins the mechanism; the canonical stream hashes pin the whole writer).
struct PreparedPassGroups {
    tables: EntropyTables,
    #[cfg(feature = "hf-token-tape")]
    tapes: Vec<TokenTape>,
}

impl PreparedPassGroups {
    /// Writes one pass group's section body (G.4).
    fn write_pass_group(
        &self,
        plan: &EmissionPlan,
        geometry: &VardctGeometry,
        orders: &OrderTables,
        pass: u32,
        group: u64,
        w: &mut BitWriter,
    ) -> Result<()> {
        #[cfg(feature = "hf-token-tape")]
        {
            let _ = orders;
            let tape = usize::try_from(group)
                .ok()
                .and_then(|index| self.tapes.get(index))
                .ok_or_else(|| {
                    EncodeError::unsupported("a pass group without a recorded token tape", "G.4")
                })?;
            write_pass_group_from_tape(plan, geometry, tape, &self.tables, pass, group, w)
        }
        #[cfg(not(feature = "hf-token-tape"))]
        {
            write_pass_group(plan, geometry, orders, &self.tables, pass, group, w)
        }
    }
}

/// Builds the entropy tables (and, with `hf-token-tape`, the token tapes) for
/// every pass group of `pass`.
fn prepare_pass_groups(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    pass: u32,
    orders: &OrderTables,
    executor: &crate::EncodeExecutor,
) -> Result<PreparedPassGroups> {
    #[cfg(feature = "hf-token-tape")]
    {
        record_pass_group_tapes(plan, geometry, pass, orders, executor)
    }
    #[cfg(not(feature = "hf-token-tape"))]
    {
        Ok(PreparedPassGroups {
            tables: build_entropy_tables(plan, geometry, pass, orders, executor)?,
        })
    }
}

/// The pass's clustering and hybrid-uint choices as an [`EncoderPlan`].
fn encoder_plan_for(plan: &EmissionPlan, pass: u32) -> Result<EncoderPlan> {
    let p_idx = usize::try_from(pass).unwrap_or(0);
    let pass_plan = plan
        .entropy
        .passes
        .get(p_idx)
        .or_else(|| plan.entropy.passes.first())
        .ok_or_else(|| EncodeError::unsupported("a frame with no pass", "F.6"))?;
    let clusters: Vec<u8> = pass_plan
        .distributions
        .context_map
        .iter()
        .map(|c| ClusterId::get(*c))
        .collect();
    let context_map = ContextMap::new(clusters)?;
    let configs: Vec<HybridUintConfig> = pass_plan
        .distributions
        .hybrid_uint
        .iter()
        .map(|c| {
            HybridUintConfig::new(
                u32::from(c.split_exponent),
                u32::from(c.msb_in_token),
                u32::from(c.lsb_in_token),
            )
        })
        .collect::<core::result::Result<_, _>>()?;
    Ok(EncoderPlan::clustered(
        context_map,
        CodingMode::Ans,
        configs,
    )?)
}

#[cfg(feature = "hf-token-tape")]
fn record_pass_group_tapes(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    pass: u32,
    orders: &OrderTables,
    executor: &crate::EncodeExecutor,
) -> Result<PreparedPassGroups> {
    let encoder_plan = encoder_plan_for(plan, pass)?;
    let slice = pass_slice_for(plan, pass);
    let n_groups = usize::try_from(geometry.num_groups()).unwrap_or(0);
    let workers = executor.resources().workers_for(n_groups).max(1);
    let chunk = n_groups.div_ceil(workers);
    let parts = diagnostics::time_tape_record(|| {
        executor.map_ordered(workers, |worker| {
            let mut sink = TapeSink {
                recorder: TokenTapeRecorder::new(&encoder_plan)?,
                error: None,
            };
            let start = worker.saturating_mul(chunk).min(n_groups);
            let end = start.saturating_add(chunk).min(n_groups);
            let mut tapes = Vec::with_capacity(end - start);
            for index in start..end {
                let group = u64::try_from(index).unwrap_or(u64::MAX);
                let (walk, varblocks) = pass_group_walk(plan, geometry, orders, pass, group)?;
                walk_pass_group_sliced(&walk, &varblocks, slice, &mut sink)
                    .map_err(EncodeError::Plan)?;
                if let Some(error) = sink.error {
                    return Err(EncodeError::from(error));
                }
                tapes.push(sink.recorder.take_tape());
            }
            Ok::<_, EncodeError>((sink.recorder.into_counts(), tapes))
        })
    })?;
    let mut counts: Vec<Vec<u64>> = vec![Vec::new(); encoder_plan.context_map.num_clusters()];
    let mut tapes = Vec::with_capacity(n_groups);
    for (part_counts, part_tapes) in parts {
        merge_token_counts(&mut counts, part_counts)?;
        tapes.extend(part_tapes);
    }
    if tapes.len() != n_groups {
        return Err(EncodeError::unsupported(
            "a token tape count that does not match the pass-group count",
            "G.4",
        ));
    }
    diagnostics::note_tape_stats(
        tapes.iter().map(TokenTape::len).sum(),
        tapes.iter().map(TokenTape::extra_len).sum(),
        tapes.iter().map(TokenTape::byte_size).sum(),
        tapes.iter().map(TokenTape::legacy_byte_size).sum(),
    );
    // The per-cluster alias tables (a few hundred clusters on a photograph)
    // build on the executor; each is a pure function of its own counts.
    let total_tokens: usize = tapes.iter().map(TokenTape::len).sum();
    let ans_tables =
        EntropyTables::build_from_token_counts_with(&encoder_plan, counts.clone(), |n, build| {
            executor.map_ordered(n, build)
        })?;
    let tables = if total_tokens < 4096 {
        let mut prefix_plan = encoder_plan;
        prefix_plan.mode = CodingMode::Prefix;
        if let Ok(prefix_tables) = EntropyTables::build_from_token_counts(&prefix_plan, counts) {
            let price = |tbl: &EntropyTables| -> Option<u64> {
                let mut bw = BitWriter::counting();
                tbl.write_bundle(&mut bw).ok()?;
                for tape in &tapes {
                    tape.write_stream(tbl, &mut bw).ok()?;
                }
                Some(bw.bit_len())
            };
            match (price(&prefix_tables), price(&ans_tables)) {
                (Some(p_bits), Some(a_bits)) if p_bits < a_bits => prefix_tables,
                _ => ans_tables,
            }
        } else {
            ans_tables
        }
    } else {
        ans_tables
    };
    Ok(PreparedPassGroups { tables, tapes })
}

/// A [`TokenTapeRecorder`] behind the [`HfEventSink`] interface.
#[cfg(feature = "hf-token-tape")]
struct TapeSink<'a> {
    recorder: TokenTapeRecorder<'a>,
    error: Option<jpxl_entropy::EntropyError>,
}

#[cfg(feature = "hf-token-tape")]
impl TapeSink<'_> {
    fn record(&mut self, context: PreContextId, value: u32) {
        if self.error.is_some() {
            return;
        }
        let ctx = usize::try_from(context.get()).unwrap_or(usize::MAX);
        if let Err(e) = self.recorder.record(ctx, value) {
            self.error = Some(e);
        }
    }
}

#[cfg(feature = "hf-token-tape")]
impl HfEventSink for TapeSink<'_> {
    fn nonzeros(&mut self, context: PreContextId, value: u32) {
        self.record(context, value);
    }

    fn coefficient(&mut self, context: PreContextId, value: u32) {
        self.record(context, value);
    }
}

/// G.4 from a recorded tape: the `hfp` bits, the replayed token stream, and
/// the (empty) modular group data.
#[cfg(feature = "hf-token-tape")]
fn write_pass_group_from_tape(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    tape: &TokenTape,
    tables: &EntropyTables,
    pass: u32,
    group: u64,
    w: &mut BitWriter,
) -> Result<()> {
    let bits = ceil_log2(u64::from(plan.entropy.num_hf_presets.max(1)));
    let hfp = group_hfp(plan, pass, group)?;
    w.write_bits(bits, hfp)?;
    tape.write_stream(tables, w)?;
    write_pass_group_extra_channels(plan, geometry, pass, group, w)?;
    Ok(())
}

/// Applies the plan's clustering and hybrid-uint choices to the pass's census.
#[cfg(not(feature = "hf-token-tape"))]
fn build_entropy_tables(
    plan: &EmissionPlan,
    geometry: &VardctGeometry,
    pass: u32,
    orders: &OrderTables,
    executor: &crate::EncodeExecutor,
) -> Result<EntropyTables> {
    let contexts = usize::try_from(plan_pre_contexts(plan)).unwrap_or(0);
    let slice = pass_slice_for(plan, pass);
    let n_groups = usize::try_from(geometry.num_groups()).unwrap_or(0);
    let workers = executor.resources().workers_for(n_groups).max(1);
    let chunk = n_groups.div_ceil(workers);
    let parts = executor.map_ordered(workers, |worker| {
        let mut sink = TokenCensusSink {
            census: TokenCensus::new(contexts)?,
            error: None,
        };
        let start = worker.saturating_mul(chunk).min(n_groups);
        let end = start.saturating_add(chunk).min(n_groups);
        for index in start..end {
            let group = u64::try_from(index).unwrap_or(u64::MAX);
            let (walk, varblocks) = pass_group_walk(plan, geometry, orders, pass, group)?;
            walk_pass_group_sliced(&walk, &varblocks, slice, &mut sink)
                .map_err(EncodeError::Plan)?;
        }
        if let Some(error) = sink.error {
            return Err(EncodeError::from(error));
        }
        Ok::<_, EncodeError>(sink.census)
    })?;
    let mut counts = TokenCensus::new(contexts)?;
    for part in parts {
        counts.merge_from(part)?;
    }
    let encoder_plan = encoder_plan_for(plan, pass)?;
    Ok(EntropyTables::build(&encoder_plan, &counts)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vardct::headers::DEFAULT_BITS_PER_SAMPLE;
    use crate::vardct::ids::{GlobalScale, HfMul, QmScale, QuantLf};
    use crate::vardct::plan::{
        CflGrid, EntropyModelPlan, EntropyPlan, FrameDecision, HfPassEntropyPlan, HistogramPlan,
        HybridUintPlan, LfGroupPlan, LfQuantPlanes, OrderSet, QuantizedFrameIr, QuantizedLfGroup,
        QuantizerDecision, RestorationDecision, SectionLayout, SharpnessGrid, SpatialPlan,
        VarblockCoefficients, VarblockDecision,
    };
    use crate::vardct::validate::validate;
    use jpxl_core::geometry::LfBlockPos;

    /// The smallest legal all-DCT8x8 plan: one 8x8 frame, everything zero.
    fn tiny_plan() -> EmissionPlan {
        let frame = FrameDecision {
            width: 8,
            height: 8,
            group_size_shift: VARDCT_GROUP_SIZE_SHIFT,
            num_passes: 1,
            bits_per_sample: DEFAULT_BITS_PER_SAMPLE,
        };
        let geometry = frame.geometry().expect("legal geometry");
        let id = LfGroupId::new(0);
        let blocks = geometry.lf_group_blocks(id).expect("one LF group");
        let tiles = geometry.lf_group_cfl_tiles(id).expect("one LF group");

        let nb_block_ctx = HfBlockContextPlan::Default.nb_block_ctx();
        let pre_contexts = usize::try_from(495 * nb_block_ctx).unwrap_or(0);

        EmissionPlan::new(
            SpatialPlan {
                frame,
                quantizer: QuantizerDecision {
                    global_scale: GlobalScale::new(4096).expect("legal"),
                    quant_lf: QuantLf::new(16).expect("legal"),
                    x_qm_scale: QmScale::NEUTRAL,
                    b_qm_scale: QmScale::NEUTRAL,
                },
                lf: LfDecision::vardct_neutral(),
                restoration: RestorationDecision::default(),
                dequant_matrices: None,
                lf_groups: vec![LfGroupPlan {
                    id,
                    blocks: vec![VarblockDecision {
                        origin: LfBlockPos::new(0, 0),
                        transform: TransformType::Dct8x8,
                        hf_mul: HfMul::new(1).expect("legal"),
                    }]
                    .into_boxed_slice(),
                    cfl: CflGrid::zeros(tiles),
                    sharpness: SharpnessGrid::zeros(blocks),
                }]
                .into_boxed_slice(),
            },
            QuantizedFrameIr {
                lf_groups: vec![QuantizedLfGroup {
                    id,
                    lf: LfQuantPlanes::zeros(blocks),
                    coefficients: vec![VarblockCoefficients::zeros(TransformType::Dct8x8)]
                        .into_boxed_slice(),
                }]
                .into_boxed_slice(),
            },
            EntropyPlan {
                block_context: HfBlockContextPlan::Default,
                num_hf_presets: 1,
                passes: vec![HfPassEntropyPlan {
                    orders: OrderSet::natural(),
                    distributions: EntropyModelPlan {
                        context_map: vec![ClusterId::new(0); pre_contexts].into_boxed_slice(),
                        histograms: vec![HistogramPlan::new(vec![1u32]).expect("legal")]
                            .into_boxed_slice(),
                        hybrid_uint: vec![HybridUintPlan {
                            split_exponent: 4,
                            msb_in_token: 2,
                            lsb_in_token: 0,
                        }]
                        .into_boxed_slice(),
                    },
                    group_presets: vec![crate::vardct::ids::PresetId::new(0)].into_boxed_slice(),
                }]
                .into_boxed_slice(),
            },
            SectionLayout::for_geometry(&geometry),
        )
    }

    /// The composition-direction gate for the F.3.2 writer: two plans with
    /// identical coefficients, one at natural orders and one with a custom
    /// permutation, must produce different bytes and identical pixels — the
    /// order sequences symbols, it never moves values between cells. The
    /// decode side is `jpxl-decode`'s independent I.3.1 reader, so a writer
    /// that stored the permutation the wrong way round (or composed it on the
    /// wrong side) scrambles the coefficient array and fails the pixel
    /// comparison immediately.
    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "test-only fixture construction over containers built above"
    )]
    fn a_custom_coefficient_order_round_trips_to_the_same_pixels() {
        use jpxl_core::varblock::{natural_coeff_order, order_id_dims};

        let mut plan = tiny_plan();
        let mut channels: [Vec<i32>; NUM_CHANNELS] = core::array::from_fn(|_| vec![0i32; 64]);
        for (cell, value) in [(1usize, 3i32), (8, -2), (9, 1), (17, 5), (26, -4), (63, 1)] {
            for (index, channel) in channels.iter_mut().enumerate() {
                channel[cell] = value + i32::try_from(index).unwrap_or(0);
            }
        }
        plan.quantized_mut().lf_groups[0].coefficients =
            vec![VarblockCoefficients::new(TransformType::Dct8x8, channels).expect("legal")]
                .into_boxed_slice();

        let natural =
            write_codestream(&validate(plan.clone()).expect("legal")).expect("writes natural");

        // Reverse the non-LLF tail of Order ID 0 (DCT8x8) for every channel:
        // a maximally un-natural but legal permutation.
        let dims = order_id_dims(0).expect("order 0");
        let mut table = natural_coeff_order(dims.0, dims.1);
        let skip = table.len() / 64;
        table[skip..].reverse();
        let mut orders = OrderSet::natural();
        for channel in 0..3u8 {
            orders = orders
                .with_order(crate::vardct::ids::OrderId::new(0), channel, table.clone())
                .expect("a legal permutation");
        }
        plan.entropy.passes[0].orders = orders;
        let custom =
            write_codestream(&validate(plan).expect("legal")).expect("writes custom order");

        assert_ne!(natural, custom, "the permutation must reach the wire");

        let limits = jpxl_core::limits::Limits::default();
        let natural_image =
            jpxl_decode::decode::decode(&natural, &limits).expect("natural decodes");
        let custom_image = jpxl_decode::decode::decode(&custom, &limits).expect("custom decodes");
        for (a, b) in natural_image.planes.iter().zip(custom_image.planes.iter()) {
            assert_eq!(
                a.samples, b.samples,
                "a coefficient order must never move values between cells"
            );
        }
    }

    /// I.2.2 custom-map gate: a hand-built non-default block context must
    /// survive the writer and round-trip through the decoder's independent
    /// reader with thresholds and map entries bit-exact. Pixels stay equal to
    /// the default-map encoding of the same coefficients — the model only
    /// renames contexts.
    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "test-only fixture construction over containers built above"
    )]
    fn a_custom_block_context_round_trips_and_keeps_pixels() {
        use jpxl_bitstream::BitReader;
        use jpxl_core::limits::{AllocGuard, Limits};
        use jpxl_decode::vardct::block_ctx::read_hf_block_context;

        let mut plan = tiny_plan();
        // Non-trivial coefficients so entropy actually fires under both maps.
        let mut channels: [Vec<i32>; NUM_CHANNELS] = core::array::from_fn(|_| vec![0i32; 64]);
        for (cell, value) in [(1usize, 4i32), (9, -3), (18, 2), (27, -1), (45, 6)] {
            for (index, channel) in channels.iter_mut().enumerate() {
                channel[cell] = value + i32::try_from(index).unwrap_or(0);
            }
        }
        plan.quantized_mut().lf_groups[0].coefficients =
            vec![VarblockCoefficients::new(TransformType::Dct8x8, channels).expect("legal")]
                .into_boxed_slice();
        // One LF threshold per channel and one QF threshold expand bsize to
        // 39 * 2 * 2^3 = 312; keep the map dense with 8 clusters so the
        // C.2.2 writer has something non-trivial to emit.
        let bsize = 39 * 2 * 2 * 2 * 2;
        let map: Vec<u8> = (0..bsize)
            .map(|i| u8::try_from(i % 8).unwrap_or(0))
            .collect();
        plan.entropy.block_context = HfBlockContextPlan::Custom {
            lf_thresholds: [vec![0], vec![-1], vec![2]],
            qf_thresholds: vec![1],
            map: map.clone(),
        };
        // Rebuild the provisional entropy model size for the new nb_block_ctx.
        let nb = plan.entropy.block_context.nb_block_ctx();
        let pre = usize::try_from(495 * nb).unwrap_or(0);
        plan.entropy.passes[0].distributions.context_map =
            vec![ClusterId::new(0); pre].into_boxed_slice();

        let default_plan = {
            let mut p = plan.clone();
            p.entropy.block_context = HfBlockContextPlan::Default;
            let pre_d = usize::try_from(495 * 15).unwrap_or(0);
            p.entropy.passes[0].distributions.context_map =
                vec![ClusterId::new(0); pre_d].into_boxed_slice();
            p
        };
        let default_bytes =
            write_codestream(&validate(default_plan).expect("legal default")).expect("writes");
        let custom_bytes =
            write_codestream(&validate(plan).expect("legal custom")).expect("writes custom");
        assert_ne!(
            default_bytes, custom_bytes,
            "a custom I.2.2 model must reach the wire"
        );

        // Locate LfGlobal's I.2.2 field by decoding the whole frame: the
        // public decode path is the oracle; for field-level exactness, re-read
        // the block-context bits from a hand-written fragment matching what
        // `write_hf_block_context` emits.
        let mut fragment = BitWriter::new();
        write_hf_block_context(
            &HfBlockContextPlan::Custom {
                lf_thresholds: [vec![0], vec![-1], vec![2]],
                qf_thresholds: vec![1],
                map: map.clone(),
            },
            &mut fragment,
        )
        .expect("writes fragment");
        let frag_bytes = fragment.into_bytes();
        let mut reader = BitReader::new(&frag_bytes);
        let mut guard = AllocGuard::new(&Limits::default());
        let decoded = read_hf_block_context(&mut reader, &mut guard).expect("decodes I.2.2");
        assert_eq!(decoded.lf_thresholds(0), &[0]);
        assert_eq!(decoded.lf_thresholds(1), &[-1]);
        assert_eq!(decoded.lf_thresholds(2), &[2]);
        assert_eq!(decoded.qf_thresholds(), &[1]);
        assert_eq!(decoded.map(), map.as_slice());
        assert_eq!(decoded.nb_block_ctx(), 8);

        let limits = Limits::default();
        let default_image =
            jpxl_decode::decode::decode(&default_bytes, &limits).expect("default decodes");
        let custom_image =
            jpxl_decode::decode::decode(&custom_bytes, &limits).expect("custom decodes");
        for (a, b) in default_image.planes.iter().zip(custom_image.planes.iter()) {
            assert_eq!(
                a.samples, b.samples,
                "block context renames distributions; it must not move samples"
            );
        }
    }

    #[test]
    fn the_smallest_legal_plan_emits_a_codestream() {
        let plan = validate(tiny_plan()).expect("legal plan");
        let bytes = write_codestream(&plan).expect("writes");
        assert_eq!(bytes.get(..2), Some(&[0xFFu8, 0x0A][..]));
        // One section: F.3.1's single-section form for one group and one pass.
        assert_eq!(plan.plan().sections.kinds.len(), 1);
    }

    #[test]
    fn a_group_size_shift_the_frame_header_cannot_signal_is_refused() {
        let mut plan = tiny_plan();
        plan.spatial_mut().frame.group_size_shift = 2;
        // The plan is still *structurally* legal — validate accepts it — and it
        // is the writer that has nowhere to put the field.
        assert!(validate(plan.clone()).is_ok());
        assert!(matches!(
            check_supported(&plan),
            Err(EncodeError::Unsupported { clause: "F.2", .. })
        ));
    }

    #[test]
    fn adaptive_lf_smoothing_and_custom_channel_dequant_are_accepted() {
        let mut plan = tiny_plan();
        plan.spatial_mut().lf.adaptive_smoothing = true;
        plan.spatial_mut().lf.channel_dequant = [0.0625, 0.25, 0.5];
        assert!(check_supported(&plan).is_ok());
        let validated = validate(plan).expect("valid plan");
        let bytes = write_codestream(&validated).expect("codestream");
        assert_eq!(bytes.get(..2), Some(&[0xFFu8, 0x0A][..]));

        let mut bad = tiny_plan();
        bad.spatial_mut().lf.channel_dequant = [-0.25, 0.25, 0.5];
        assert!(matches!(
            check_supported(&bad),
            Err(EncodeError::Unsupported {
                clause: "G.1.2",
                ..
            })
        ));
    }

    #[test]
    fn restoration_filters_may_be_signalled() {
        // Slice 20: gab/EPF are legal on the wire; inverse preconditioning of
        // the XYB planes is a planner duty, not an emission refusal.
        let mut plan = tiny_plan();
        plan.spatial_mut().restoration.gaborish = true;
        plan.spatial_mut().restoration.epf_iters = 2;
        assert!(check_supported(&plan).is_ok());
        let mut plan = tiny_plan();
        plan.spatial_mut().restoration.epf_iters = 4;
        assert!(matches!(
            check_supported(&plan),
            Err(EncodeError::ValueOutOfRange {
                what: "epf_iters",
                ..
            })
        ));
    }

    #[test]
    fn a_same_footprint_special_transform_is_accepted() {
        // Phase 5O/5P: Hornuss and friends have decoder-parity evidence; the
        // writer must not refuse them at the evidence gate.
        let mut plan = tiny_plan();
        if let Some(group) = plan.spatial_mut().lf_groups.first_mut()
            && let Some(block) = group.blocks.first_mut()
        {
            block.transform = TransformType::Hornuss;
        }
        assert!(
            check_supported(&plan).is_ok(),
            "same-8x8 specials are in the supported vocabulary"
        );
    }

    #[test]
    fn all_twenty_seven_table_i1_transforms_are_accepted() {
        for transform in TransformType::ALL {
            let mut plan = tiny_plan();
            if let Some(group) = plan.spatial_mut().lf_groups.first_mut()
                && let Some(block) = group.blocks.first_mut()
            {
                block.transform = transform;
            }
            assert!(
                check_supported(&plan).is_ok(),
                "{transform:?} must be accepted by check_supported"
            );
        }
    }

    /// F.3.2 forbids permuting the LLF prefix (`skip = size / 64`): those
    /// coefficients are never coded by I.4, so an order that moves them has
    /// no wire representation and must be refused, not silently repaired.
    #[test]
    fn an_order_permuting_the_llf_prefix_is_refused() {
        use jpxl_core::varblock::{natural_coeff_order, order_id_dims};

        let mut plan = tiny_plan();
        // Order ID 2 is large enough to have a non-empty LLF prefix.
        let dims = order_id_dims(2).expect("order 2");
        let mut table = natural_coeff_order(dims.0, dims.1);
        assert!(
            table.len() / 64 >= 1,
            "the fixture needs a non-empty prefix"
        );
        let last = table.len() - 1;
        table.swap(0, last);
        if let Some(pass) = plan.entropy.passes.first_mut() {
            pass.orders = OrderSet::natural()
                .with_order(crate::vardct::ids::OrderId::new(2), 1, table)
                .expect("a permutation");
        }
        assert!(matches!(
            write_codestream(&validate(plan).expect("legal")),
            Err(EncodeError::Unsupported {
                clause: "F.3.2",
                ..
            })
        ));
    }

    /// The claim the whole rate loop rests on: the priced size **is** the
    /// emitted size, because it is the same run of the same writer.
    #[test]
    fn a_priced_size_is_the_emitted_size_byte_for_byte() {
        let plan = validate(tiny_plan()).expect("legal plan");
        let emission = emit_codestream(&plan).expect("emits");
        let sizing = price_codestream(&plan).expect("prices");
        assert_eq!(sizing, emission.sizing);
        assert_eq!(
            sizing.total,
            u64::try_from(emission.bytes.len()).expect("small"),
            "the accounted total must be the buffer length"
        );
        assert_eq!(
            write_codestream(&plan).expect("writes"),
            emission.bytes,
            "write_codestream is emit_codestream's bytes"
        );
    }

    #[test]
    fn writer_diagnostics_count_real_count_and_store_traversals() {
        use crate::vardct::diagnostics::{
            self, CountEmissionKind, DiagnosticPhase, WriterDiagnostics,
        };

        let plan = validate(tiny_plan()).expect("legal plan");
        diagnostics::set_enabled(true);
        diagnostics::reset();
        diagnostics::with_phase(DiagnosticPhase::Fast, || {
            diagnostics::with_count_kind(CountEmissionKind::Outer, || {
                price_codestream(&plan).expect("prices");
            });
        });
        diagnostics::with_phase(DiagnosticPhase::Full, || {
            emit_codestream(&plan).expect("stores");
        });
        let observed = diagnostics::snapshot();
        assert_eq!(observed.fast.outer_count_emissions, 1);
        assert_eq!(observed.fast.section_body_traversals, 1);
        assert_eq!(observed.fast.lf_section_encodes, 1);
        assert_eq!(observed.fast.pass_group_section_encodes, 1);
        assert_eq!(observed.full.stored_emissions, 1);
        assert_eq!(observed.full.section_body_traversals, 1);
        diagnostics::set_enabled(false);
        diagnostics::reset();
        assert_eq!(diagnostics::snapshot(), WriterDiagnostics::default());
    }

    /// Every byte is attributed to exactly one of headers, TOC or a section.
    #[test]
    fn the_accounting_partitions_the_stream() {
        let plan = validate(tiny_plan()).expect("legal plan");
        let sizing = price_codestream(&plan).expect("prices");
        // The frame header and the TOC share one alignment boundary: F.2 does
        // not pad after the header, and F.3.3 pads inside the table.
        let header_and_toc = (sizing.frame_header_bits + sizing.toc_bits).div_ceil(8);
        assert_eq!(
            sizing.image_headers + header_and_toc + sizing.section_bytes(),
            sizing.total
        );
        assert_eq!(sizing.overhead(), sizing.image_headers + header_and_toc);
        // One 8x8 frame is F.3.1's single-section form, and its one section
        // carries the coefficients.
        assert_eq!(sizing.sections.len(), 1);
        assert_eq!(
            sizing.sections.first().map(|s| s.kind),
            Some(crate::vardct::geometry::SectionKind::Whole)
        );
        assert_eq!(sizing.coefficient_bytes(), sizing.section_bytes());
    }

    #[test]
    fn ceil_log2_is_the_field_width_i26_and_g24_need() {
        assert_eq!(ceil_log2(0), 0);
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(2), 1);
        assert_eq!(ceil_log2(3), 2);
        assert_eq!(ceil_log2(4), 2);
        assert_eq!(ceil_log2(5), 3);
        assert_eq!(ceil_log2(1024), 10);
    }
}
