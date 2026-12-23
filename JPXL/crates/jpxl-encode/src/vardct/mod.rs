//! VarDCT plan IR, validation and emission (18181-1 Annexes G and I).
//!
//! This module is the normative half of the encoder's one-way boundary
//! (`docs/PLAN.md` slice 11, `docs/Encoder-plan1.md` milestone 1):
//!
//! ```text
//! jpxl-encode-policy   search, heuristics, R-D, clustering
//!         │  builds an EmissionPlan
//!         ▼
//! jpxl-encode          validate() -> ValidatedEmissionPlan -> bits
//! ```
//!
//! The dependency runs one way — policy depends on this crate, never the
//! reverse — and it is enforced by the workspace manifest, not by convention:
//! `jpxl-encode` does not list `jpxl-encode-policy` as a dependency, so a
//! heuristic added here would not compile against anything it needs.
//!
//! Nothing in this module chooses. It defines what a plan *is*
//! ([`plan`]), what makes one structurally legal ([`validate`]), how to look
//! at one ([`dump`]), the interface entropy coding is driven through
//! ([`sink`]), and the writer that will only accept a validated one
//! ([`emit`]).

pub mod diagnostics;
pub mod dump;
pub mod emit;
pub mod error;
pub mod features;
pub mod gaborish;
pub mod geometry;
pub mod headers;
pub mod ids;
pub mod modular_out;
pub mod plan;
pub mod sink;
pub mod size;
pub mod validate;
pub mod walk;
pub mod write;

pub use dump::dump;
pub use error::{PlanError, PlanResult};
pub use geometry::{BlockGrid, Rect, SectionKind, VardctGeometry};
pub use plan::{
    COMPACT_OVERFLOW_SENTINEL, CflGrid, CoeffSlice, EmissionPlan, EncodedBitSlice,
    EntropyModelPlan, EntropyPlan, ExtraChannelDecision, FrameDecision, FrameExtensions,
    HfBlockContextPlan, HfPassEntropyPlan, HistogramPlan, HybridUintPlan, LfDecision, LfGroupPlan,
    LfQuantPlanes, OrderSet, PixelPlan, PreEncodedExtraChannels, QuantizedFrameIr,
    QuantizedLfGroup, QuantizerDecision, RestorationDecision, SectionLayout, SharpnessGrid,
    SpatialPlan, VarblockCoefficients, VarblockDecision,
};
pub use sink::{CensusSink, HfEventSink};
pub use size::{CodestreamSizing, Emission, SectionSize};
pub use validate::{
    ValidatedEmissionPlan, ValidatedPixelPlan, attach_and_validate_entropy, validate,
    validate_pixels,
};
pub use walk::{
    OrderTables, PassGroupWalk, PassSlice, WalkVarblock, pre_context_count, walk_pass_group,
    walk_pass_group_sliced,
};
pub use write::{
    census_frame, census_frame_with_executor, census_pass_with_executor, check_supported,
    emit_codestream, emit_codestream_with, emit_codestream_with_executor, pass_slice_for,
    plan_pre_contexts, preencode_extra_channels, price_codestream, price_codestream_with,
    walk_frame, walk_pass, write_codestream, write_codestream_with,
};
