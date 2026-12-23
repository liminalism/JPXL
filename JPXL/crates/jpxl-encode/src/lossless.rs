//! The lossless-modular track's plan type.
//!
//! Slice 19: the plan names **group size**, **predictor**, and **MA tree
//! shape** (learned under depth/leaf caps). Residual ANS tables (and optional
//! LZ77) are built at emission from a census.
//!
//! ```text
//! plan_for(...)  ──▶  LosslessPlan  ──validate──▶  ValidatedLosslessPlan
//!  (policy: predictor + greedy tree search)             │
//!                                                       ▼
//!                                         encode_codestream_with_plan
//! ```

use crate::EncodeOptions;
use crate::error::{EncodeError, Result};
use crate::frame::{DEFAULT_GROUP_SIZE_SHIFT, MAX_GROUP_SIZE_SHIFT};
use crate::modular::{self, MaTree, PaletteForward, Plane, Predictor, squeeze};

/// Every choice the lossless modular path makes before emission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LosslessPlan {
    /// F.2's `group_size_shift`.
    pub group_size_shift: u32,
    /// Whether the planes carry H.6.3's `kRCT` (YCoCg) transform.
    ///
    /// Mutually exclusive with [`palette`](Self::palette) in wave 1.
    pub rct: bool,
    /// Exact-colour palette when cheaper than RCT/direct (wave 1).
    pub palette: Option<PaletteForward>,
    /// Default squeeze (`num_sq = 0` on wire) after optional RCT.
    ///
    /// Mutually exclusive with palette in wave 1.
    pub squeeze: bool,
    /// MA tree (predictors + optional property splits).
    pub tree: MaTree,
}

/// A [`LosslessPlan`] that has passed validation, carrying the active H.6.3
/// `rct_type` (`0..42`) when `plan.rct` is true.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedLosslessPlan {
    plan: LosslessPlan,
    rct_type: Option<u32>,
}

impl ValidatedLosslessPlan {
    /// The plan.
    #[must_use]
    pub const fn plan(&self) -> &LosslessPlan {
        &self.plan
    }

    /// The H.6.3 `rct_type` (`1..42`) when `plan.rct` is true, or `None`.
    #[must_use]
    pub const fn rct_type(&self) -> Option<u32> {
        self.rct_type
    }
}

/// Checks a lossless plan (defaulting `rct_type` to [`modular::RCT_TYPE_YCOCG`]).
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] if `group_size_shift` is above
/// [`MAX_GROUP_SIZE_SHIFT`].
pub fn validate(plan: LosslessPlan) -> Result<ValidatedLosslessPlan> {
    validate_with_rct_type(plan, modular::RCT_TYPE_YCOCG)
}

/// Checks a lossless plan with an explicit H.6.3 `rct_type` (`0..42`).
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] if `group_size_shift > MAX_GROUP_SIZE_SHIFT`
/// or `rct_type >= 42`.
pub fn validate_with_rct_type(
    mut plan: LosslessPlan,
    rct_type: u32,
) -> Result<ValidatedLosslessPlan> {
    if plan.group_size_shift > MAX_GROUP_SIZE_SHIFT {
        return Err(EncodeError::ValueOutOfRange {
            what: "group_size_shift",
            value: i64::from(plan.group_size_shift),
        });
    }
    if rct_type >= modular::NUM_RCT_TYPES {
        return Err(EncodeError::ValueOutOfRange {
            what: "rct_type",
            value: i64::from(rct_type),
        });
    }
    if plan.rct && rct_type == 0 {
        plan.rct = false;
    }
    if plan.palette.is_some() && (plan.rct || plan.squeeze) {
        return Err(EncodeError::unsupported(
            "combining exact palette with RCT or Squeeze in the same LosslessPlan",
            "H.6",
        ));
    }
    if let Some(ref pal) = plan.palette {
        let expected_meta = u64::from(pal.params.nb_colours) * u64::from(pal.params.num_c);
        let expected_idx = u64::from(pal.width) * u64::from(pal.height);
        if pal.meta.len() as u64 != expected_meta || pal.index.len() as u64 != expected_idx {
            return Err(EncodeError::SampleCountMismatch {
                expected: expected_idx,
                found: pal.index.len() as u64,
            });
        }
    }
    let resolved_rct = plan.rct.then_some(rct_type);
    Ok(ValidatedLosslessPlan {
        plan,
        rct_type: resolved_rct,
    })
}

/// All 14 Table H.3 predictors considered by the full search (level 7+).
const PREDICTOR_CANDIDATES: &[Predictor] = &[
    Predictor::Zero,
    Predictor::West,
    Predictor::North,
    Predictor::AverageWestNorth,
    Predictor::Select,
    Predictor::Gradient,
    Predictor::Weighted,
    Predictor::NorthEast,
    Predictor::NorthWest,
    Predictor::WestWest,
    Predictor::AverageWestNorthWest,
    Predictor::AverageNorthNorthWest,
    Predictor::AverageNorthNorthEast,
    Predictor::AverageAll,
];

/// Table H.4 property indices tried for splits (`0` channel index, `4..=15`
/// neighbourhood magnitudes, signed gradients, and H.5 `max_error`, plus
/// `16, 18` previous-channel magnitude and gradient residual verified across
/// `jpxl-decode`, `djxl 0.13.0`, and `jxl-oxide 0.12.6`).
const SPLIT_PROPERTIES: &[u32] = &[0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18];

/// Signed and magnitude thresholds tried for `property > value` decisions.
const SPLIT_THRESHOLDS: &[i32] = &[-64, -16, -4, -1, 0, 1, 2, 4, 8, 16, 32, 64, 128, 256];

/// Cap on MA tree depth (root = 0) at level 7.
const MAX_TREE_DEPTH: u32 = 6;
/// Cap on residual contexts / leaves at level 7.
const MAX_TREE_LEAVES: usize = 24;
/// Unbounded sample cap: the binned single-pass learner scales in milliseconds
/// at any resolution, retiring the historical `64 * 64` 2-leaf collapse.
const DEEP_SEARCH_SAMPLE_CAP: u64 = u64::MAX;

/// The lossless-modular encoder's **effort** budget: how hard the planner
/// searches for a small file, from `1` (fastest, largest) to `9` (slowest,
/// densest). Effort is an encoder-side *speed/size* dial the standard leaves
/// entirely free; every level is exact-lossless, so it never changes the
/// pixels a conforming decoder reconstructs — only the encoded byte count and
/// the time the search spends.
///
/// Effort and a (future) *quality* target are separate axes
/// (`docs/Encoder-plan1.md` §12): quality picks the fidelity, effort picks how
/// much compute is spent reaching it. This type is the effort axis for the
/// lossless track. It is expanded **once**, at the [`plan_for`] stage
/// boundary, into a `ModularSearchBudget`; no kernel re-reads the level.
///
/// [`Effort::DEFAULT`] is [`Effort::ADAPTIVE`] — a single content-adaptive
/// operating mode that inspects cheap content signals once at the stage
/// boundary to choose between sparse exact/delta palette coding (Branch A) and
/// continuous-tone RCT + pre-baked Weighted/Gradient coding (Branch B). Fixed
/// levels `1..=9` remain available via [`Effort::new`]: level 1 (`Effort::MIN`)
/// is the lean single-predictor short-circuit, and level 7 is retained as the
/// full pre-ramp search density anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effort(u8);

impl Effort {
    /// Content-adaptive default operating mode (`Effort::DEFAULT`).
    pub const ADAPTIVE: Effort = Effort(0);
    /// Fastest, leanest fixed search: one strong predictor, no transform
    /// trials, collapsed tree search.
    pub const MIN: Effort = Effort(1);
    /// Slowest, densest output.
    pub const MAX: Effort = Effort(9);
    /// The default effort: [`Effort::ADAPTIVE`].
    pub const DEFAULT: Effort = Self::ADAPTIVE;

    /// Wraps a fixed effort `level`, which must be in `1..=9`.
    ///
    /// # Errors
    ///
    /// [`EncodeError::ValueOutOfRange`] if `level` is `0` or above `9`.
    pub fn new(level: u8) -> Result<Self> {
        if !(1..=9).contains(&level) {
            return Err(EncodeError::ValueOutOfRange {
                what: "effort",
                value: i64::from(level),
            });
        }
        Ok(Self(level))
    }

    /// Whether this effort selects the content-adaptive default planner.
    #[must_use]
    pub const fn is_adaptive(self) -> bool {
        self.0 == 0
    }

    /// The numeric effort level: `0` for [`Effort::ADAPTIVE`], or `1..=9` for
    /// fixed effort levels.
    #[must_use]
    pub const fn level(self) -> u8 {
        self.0
    }
}

impl Default for Effort {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The concrete search levers an [`Effort`] expands into, chosen **once** at
/// the [`plan_for`] stage boundary (`docs/Encoder-plan1.md` §12: select the
/// budget at a stage boundary, never scatter effort checks through kernels).
/// Every field controls only the *search*: none of them affects decoded pixels
/// (lossless is exact at every level), and the Stage-C exact-price gate
/// re-prices the settled winner regardless of how cheaply the search ranked it.
#[derive(Debug, Clone, Copy)]
struct ModularSearchBudget {
    /// Predictors tried in the single-leaf sweep and per-leaf refinement.
    predictors: &'static [Predictor],
    /// Table H.4 property indices tried for splits.
    split_properties: &'static [u32],
    /// Thresholds tried for `property > value` decisions.
    split_thresholds: &'static [i32],
    /// Cap on MA-tree depth (root = 0).
    max_tree_depth: u32,
    /// Cap on MA-tree leaves / residual contexts.
    max_tree_leaves: usize,
    /// Above this sample count the tree search collapses to one split.
    deep_search_sample_cap: u64,
    /// Whether to run per-leaf predictor refinement.
    refine_leaves: bool,
    /// Whether to trial an exact-colour palette transform.
    try_palette: bool,
    /// Whether to trial the default squeeze transform.
    try_squeeze: bool,
    /// **Minimum** row stride for the sampled cheap-tier scorer (`1` = every
    /// row). A floor, not the stride itself: the stride actually used is
    /// [`effective_cheap_stride`], which raises this when the frame would
    /// otherwise blow [`Self::cheap_sample_budget`].
    cheap_row_stride: u32,
    /// Target number of samples the cheap tier may score per candidate,
    /// summed across score planes.
    ///
    /// This is what keeps ranking cost *bounded*. A stride is a ratio, so a
    /// fixed stride still costs `frame_area / stride` — linear in frame size,
    /// which is why the tree had to be collapsed on large frames
    /// ([`Self::deep_search_sample_cap`]). A sample budget is an absolute
    /// bound: the stride is derived from it, so a 12 MP frame costs the same
    /// per candidate as a 1 MP one and depth becomes affordable at any size.
    ///
    /// [`u64::MAX`] means "unbounded" — the floor stride wins and behaviour is
    /// exactly the pre-budget fixed-stride search.
    cheap_sample_budget: u64,
    /// Whether to exact-price a single-leaf [`Predictor::Weighted`] tree
    /// against the searched finalist (see [`weighted_challenger`]).
    weighted_challenger: bool,
    /// Multi-RCT candidate list (`H.6.3`) screened on 3-channel RGB inputs.
    rct_candidates: &'static [u32],
    /// Whether to detect exact integer GCD lattice multipliers (`H.4.2`).
    try_gcd_multiplier: bool,
    /// Maximum unique-colour count for the exact-palette candidate (`H.6.4`).
    max_palette_colours: u32,
    /// Whether to sort exact-palette entries by luminance/component proximity.
    sort_palette: bool,
    /// Whether to coordinate-tune Table H.5 `WpHeader` parameters when Weighted wins.
    tune_wp: bool,
    /// Whether planning & emission use the bounded-lookback fast LZ77 path.
    fast_lz77: bool,
}

/// The row stride the cheap tier actually uses: [`ModularSearchBudget::cheap_row_stride`]
/// raised until scoring one candidate costs at most `sample_budget` samples.
///
/// Pure in its arguments — constants and frame dimensions only, no RNG and no
/// ambient state — so the search stays a deterministic function of its budget
/// (`same_effort_is_deterministic`).
///
/// Never returns less than `floor_stride`, so a frame already inside the budget
/// is scored exactly as before and this can only ever *remove* work, never add
/// it. A zero budget (or arithmetic that saturates) also falls back to the
/// floor rather than inventing a stride.
fn effective_cheap_stride(
    sample_budget: u64,
    floor_stride: u32,
    width: u32,
    height: u32,
    num_planes: usize,
) -> u32 {
    if sample_budget == 0 {
        return floor_stride;
    }
    let samples = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(u64::try_from(num_planes).unwrap_or(u64::MAX));
    // Ceiling division: the smallest stride whose scored-sample count fits.
    let needed = samples.div_ceil(sample_budget).max(1);
    let needed = u32::try_from(needed).unwrap_or(u32::MAX);
    floor_stride.max(needed)
}

// Predictor ladders. Every subset keeps `PREDICTOR_CANDIDATES`' order so that
// level 7's tie-breaks (the sweep keeps the earliest predictor at the minimum
// cost) match the pre-ramp search exactly. Efforts 1-6 exclude the stateful
// Weighted predictor (6), whose every trial forces a full sequential scan
// (`estimate_residual_bits_sampled` falls back to the full scan for any
// Weighted-containing tree) — dropping it is the single largest low-effort
// speed win.
const PREDS_E1: &[Predictor] = &[Predictor::Gradient];
const PREDS_E2: &[Predictor] = &[Predictor::West, Predictor::North, Predictor::Gradient];
const PREDS_E3: &[Predictor] = &[
    Predictor::Zero,
    Predictor::West,
    Predictor::North,
    Predictor::Gradient,
];
/// The six order-independent predictors (the pre-4A set): `PREDICTOR_CANDIDATES`
/// without Weighted. Used by efforts 4-6.
const PREDS_STATELESS: &[Predictor] = &[
    Predictor::Zero,
    Predictor::West,
    Predictor::North,
    Predictor::AverageWestNorth,
    Predictor::Select,
    Predictor::Gradient,
];

const PROPS_E2: &[u32] = &[0, 6, 7];
const PROPS_E3: &[u32] = &[0, 4, 5, 6, 7];
const PROPS_E4: &[u32] = &[0, 4, 5, 6, 7, 8, 9, 10, 11];
const PROPS_E5: &[u32] = &[0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

const THRESH_E2: &[i32] = &[0, 4];
const THRESH_E3: &[i32] = &[-4, 0, 2, 8];
const THRESH_E4: &[i32] = &[-16, -2, 0, 1, 4, 16, 64];
const THRESH_E5: &[i32] = &[-32, -8, -1, 0, 1, 2, 8, 32, 128];
const THRESH_FINE: &[i32] = &[
    -128, -64, -32, -16, -8, -4, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256,
];

const RCTS_SINGLE_YCOCG: &[u32] = &[modular::RCT_TYPE_YCOCG];
const RCTS_MULTI: &[u32] = &[
    modular::RCT_TYPE_YCOCG,
    modular::RCT_TYPE_SUBTRACT_GREEN,
    0,
    9,
    20,
];
const RCTS_FINE: &[u32] = &[
    modular::RCT_TYPE_YCOCG,
    modular::RCT_TYPE_SUBTRACT_GREEN,
    0,
    9,
    20,
    13,
    27,
];

impl ModularSearchBudget {
    /// Expands an [`Effort`] level into concrete search levers.
    fn for_effort(effort: Effort) -> Self {
        let default = Self {
            predictors: PREDICTOR_CANDIDATES,
            split_properties: SPLIT_PROPERTIES,
            split_thresholds: SPLIT_THRESHOLDS,
            max_tree_depth: MAX_TREE_DEPTH,
            max_tree_leaves: MAX_TREE_LEAVES,
            deep_search_sample_cap: DEEP_SEARCH_SAMPLE_CAP,
            refine_leaves: true,
            try_palette: true,
            try_squeeze: true,
            cheap_row_stride: SAMPLED_GATHER_ROW_STRIDE,
            cheap_sample_budget: u64::MAX,
            weighted_challenger: false,
            rct_candidates: RCTS_MULTI,
            try_gcd_multiplier: true,
            max_palette_colours: 4096,
            sort_palette: true,
            tune_wp: false,
            fast_lz77: effort.is_adaptive() || effort.level() <= 3,
        };
        match effort.level() {
            0 | 1 => Self {
                predictors: PREDS_E1,
                split_properties: &[],
                split_thresholds: &[],
                max_tree_depth: 0,
                max_tree_leaves: 1,
                refine_leaves: false,
                try_palette: false,
                try_squeeze: false,
                cheap_row_stride: 8,
                rct_candidates: RCTS_SINGLE_YCOCG,
                try_gcd_multiplier: false,
                max_palette_colours: modular::MAX_PALETTE_COLOURS,
                sort_palette: false,
                ..default
            },
            2 => Self {
                weighted_challenger: true,
                predictors: PREDS_E2,
                split_properties: PROPS_E2,
                split_thresholds: THRESH_E2,
                max_tree_depth: 1,
                max_tree_leaves: 2,
                refine_leaves: false,
                try_palette: true,
                try_squeeze: false,
                cheap_row_stride: 8,
                rct_candidates: RCTS_SINGLE_YCOCG,
                try_gcd_multiplier: false,
                max_palette_colours: modular::MAX_PALETTE_COLOURS,
                sort_palette: false,
                ..default
            },
            3 => Self {
                weighted_challenger: true,
                predictors: PREDS_E3,
                split_properties: PROPS_E3,
                split_thresholds: THRESH_E3,
                max_tree_depth: 2,
                max_tree_leaves: 4,
                refine_leaves: false,
                cheap_row_stride: 6,
                ..default
            },
            4 => Self {
                weighted_challenger: true,
                predictors: PREDS_STATELESS,
                split_properties: PROPS_E4,
                split_thresholds: THRESH_E4,
                max_tree_depth: 3,
                max_tree_leaves: 6,
                ..default
            },
            5 => Self {
                weighted_challenger: true,
                predictors: PREDS_STATELESS,
                split_properties: PROPS_E5,
                split_thresholds: THRESH_E5,
                max_tree_depth: 4,
                max_tree_leaves: 12,
                ..default
            },
            6 => Self {
                weighted_challenger: true,
                predictors: PREDS_STATELESS,
                split_properties: PROPS_E5,
                max_tree_depth: 5,
                max_tree_leaves: 16,
                ..default
            },
            8 => Self {
                split_thresholds: THRESH_FINE,
                max_tree_depth: 7,
                max_tree_leaves: 36,
                deep_search_sample_cap: u64::MAX,
                cheap_row_stride: 2,
                rct_candidates: RCTS_FINE,
                tune_wp: true,
                ..default
            },
            9 => Self {
                split_thresholds: THRESH_FINE,
                max_tree_depth: 8,
                max_tree_leaves: 48,
                deep_search_sample_cap: u64::MAX,
                cheap_row_stride: 1,
                rct_candidates: RCTS_FINE,
                tune_wp: true,
                ..default
            },
            // 7 (and any out-of-range level a caller forced past `Effort::new`).
            _ => default,
        }
    }

    /// Applies the caller's measurement overrides on top of the effort's
    /// levers, at the same stage boundary the effort itself is expanded.
    ///
    /// Each `None` keeps the effort's choice, so an empty override set is the
    /// identity and the shipped ladder is untouched.
    fn with_palette_fast(mut self, palette_fast: bool, effort: Effort) -> Self {
        if palette_fast && !effort.is_adaptive() && effort.level() > 2 {
            self.fast_lz77 = false;
        }
        self
    }

    fn with_overrides(self, overrides: &crate::ModularSearchOverrides) -> Self {
        Self {
            max_tree_depth: overrides.max_tree_depth.unwrap_or(self.max_tree_depth),
            max_tree_leaves: overrides.max_tree_leaves.unwrap_or(self.max_tree_leaves),
            cheap_sample_budget: overrides
                .cheap_sample_budget
                .unwrap_or(self.cheap_sample_budget),
            deep_search_sample_cap: overrides
                .deep_search_sample_cap
                .unwrap_or(self.deep_search_sample_cap),
            ..self
        }
    }

    /// Whether this budget makes [`plan_for`]'s search a foregone conclusion.
    ///
    /// With a single predictor there is nothing for the sweep to rank; with an
    /// empty property *or* threshold grid the greedy split loop's inner loops
    /// never execute, so it breaks on its first round having improved nothing;
    /// without leaf refinement and without the palette and squeeze trials there
    /// is no later stage that can move the answer. The plan is then exactly
    /// `single_leaf(predictors[0])` with the caller's `rct` and neither
    /// transform — reachable without wrapping a single plane or scanning a
    /// single residual.
    ///
    /// This is a pure work-elision predicate: when it holds, the short-circuit
    /// must emit the same plan the full path would have, and
    /// `degenerate_budget_plans_what_the_full_search_would_have` proves it.
    fn search_is_a_foregone_conclusion(&self) -> bool {
        self.predictors.len() == 1
            && (self.split_properties.is_empty() || self.split_thresholds.is_empty())
            && !self.refine_leaves
            && !self.try_palette
            && !self.try_squeeze
            && !self.weighted_challenger
            && self.rct_candidates.len() <= 1
            && !self.try_gcd_multiplier
            && !self.tune_wp
    }
}

/// Chooses a plan for already-transformed `planes`.
pub fn plan_for(
    width: u32,
    height: u32,
    planes: &[Plane],
    rct: bool,
    options: &EncodeOptions,
) -> Result<ValidatedLosslessPlan> {
    plan_for_with_store(width, height, planes, rct, options, false).map(|(plan, _)| plan)
}

/// Like [`plan_for`], optionally returning the winning candidate's already
/// serialized [`crate::section::SectionStore`] when Stage-C exact pricing ran
/// so [`crate::encode`] does not re-encode the winning plan from scratch.
pub(crate) fn plan_for_with_store(
    width: u32,
    height: u32,
    planes: &[Plane],
    rct: bool,
    options: &EncodeOptions,
    want_store: bool,
) -> Result<(ValidatedLosslessPlan, Option<crate::section::SectionStore>)> {
    reset_multiplicity();
    if options.effort.is_adaptive()
        && options.modular_max_error == 0
        && options.modular_search_overrides.is_empty()
    {
        return plan_adaptive(width, height, planes, rct, options).map(|plan| (plan, None));
    }
    let eff_level = if options.effort.is_adaptive() {
        2
    } else {
        options.effort.level()
    };
    let budget = ModularSearchBudget::for_effort(options.effort)
        .with_overrides(&options.modular_search_overrides)
        .with_palette_fast(options.palette_fast, options.effort);
    let group_size_shift = options.group_size_shift.unwrap_or(
        if eff_level >= 2 && width <= 1024 && height <= 1024 && (width > 512 || height > 512) {
            MAX_GROUP_SIZE_SHIFT
        } else {
            DEFAULT_GROUP_SIZE_SHIFT
        },
    );

    // Near-lossless Modular (`options.modular_max_error > 0`): quantizes
    // residuals in closed-loop DPCM with mathematical `L_inf <= max_error`
    // bound per channel! For `E == 1`, direct planes (`rct = false`) with
    // `multiplier = 3` guarantee `|Δc| <= 1`; for `E >= 2` on RGB/RGBA,
    // `SubtractGreen` (`rct_type = 10`) with luma `m_g = 2*(E/2)+1` and chroma
    // `m_c = 2*(E - E/2)+1` decorrelates colour while strictly guaranteeing
    // `|ΔG| <= E/2` and `|ΔR|, |ΔB| <= (E - E/2) + E/2 = E`!
    if options.modular_max_error > 0 {
        let e = options.modular_max_error.min(8192);
        let pred = if eff_level >= 3 {
            Predictor::Weighted
        } else {
            Predictor::Gradient
        };
        let split_prop = if pred == Predictor::Weighted { 15 } else { 5 };
        let split_thr = if pred == Predictor::Weighted { 16 } else { 8 };
        let make_band = |mul: u32| -> Box<modular::MaNode> {
            let thr_scaled = split_thr / i32::try_from(mul.max(1)).unwrap_or(1).max(1);
            Box::new(modular::MaNode::Decision {
                property: split_prop,
                value: thr_scaled,
                left: Box::new(modular::MaNode::Leaf {
                    predictor: pred,
                    offset: 0,
                    multiplier: mul,
                    ctx_id: 0,
                }),
                right: Box::new(modular::MaNode::Leaf {
                    predictor: pred,
                    offset: 0,
                    multiplier: mul,
                    ctx_id: 0,
                }),
            })
        };

        let m_direct = 2 * e + 1;
        let direct_tree = MaTree::from_root(if planes.len() >= 2 {
            modular::MaNode::Decision {
                property: 0,
                value: 0,
                left: make_band(m_direct),
                right: make_band(m_direct),
            }
        } else {
            *make_band(m_direct)
        });

        let (nl_rct, tree) = if rct && planes.len() >= 3 && eff_level >= 2 {
            let eg = e / 2;
            let ec = e - eg;
            let mg = 2 * eg + 1;
            let mc = 2 * ec + 1;
            let sg_root = if planes.len() == 4 {
                modular::MaNode::Decision {
                    property: 0,
                    value: 2,
                    left: make_band(m_direct),
                    right: Box::new(modular::MaNode::Decision {
                        property: 0,
                        value: 0,
                        left: make_band(mc),
                        right: make_band(mg),
                    }),
                }
            } else {
                modular::MaNode::Decision {
                    property: 0,
                    value: 0,
                    left: make_band(mc),
                    right: make_band(mg),
                }
            };
            let sg_tree = MaTree::from_root(sg_root);

            let direct_src = modular::ModularSource::direct_with_rct(
                width,
                height,
                planes,
                None,
                direct_tree.clone(),
                false,
            )
            .with_allow_lossy(true);
            let mut sg_planes = planes.to_vec();
            modular::apply_rct_type(&mut sg_planes, modular::RCT_TYPE_SUBTRACT_GREEN)?;
            let sg_src = modular::ModularSource::direct_with_rct(
                width,
                height,
                &sg_planes,
                Some(modular::RCT_TYPE_SUBTRACT_GREEN),
                sg_tree.clone(),
                false,
            )
            .with_allow_lossy(true);

            let workers = options.resources.workers_for(planes.len());
            let direct_bits =
                modular::estimate_residual_bits_full_with(&direct_src, workers).unwrap_or(u64::MAX);
            let sg_bits =
                modular::estimate_residual_bits_full_with(&sg_src, workers).unwrap_or(u64::MAX);
            if sg_bits < direct_bits {
                (Some(modular::RCT_TYPE_SUBTRACT_GREEN), sg_tree)
            } else {
                (None, direct_tree)
            }
        } else {
            (None, direct_tree)
        };
        return validate_with_rct_type(
            LosslessPlan {
                group_size_shift,
                rct: nl_rct.is_some(),
                palette: None,
                squeeze: false,
                tree,
            },
            nl_rct.unwrap_or(modular::RCT_TYPE_YCOCG),
        )
        .map(|plan| (plan, None));
    }

    if budget.search_is_a_foregone_conclusion() {
        let predictor = budget
            .predictors
            .first()
            .copied()
            .unwrap_or(Predictor::Gradient);
        return validate(LosslessPlan {
            group_size_shift,
            rct,
            palette: None,
            squeeze: false,
            tree: MaTree::single_leaf(predictor),
        })
        .map(|plan| (plan, None));
    }

    if options.palette_fast && budget.try_palette && matches!(planes.len(), 1 | 3 | 4) {
        let num_c = planes.len();
        let workers = options.resources.workers_for(usize::MAX);
        let max_pal_colours = budget.max_palette_colours;
        let exact_cand = modular::try_exact_palette_up_to(
            width,
            height,
            planes,
            0,
            num_c,
            max_pal_colours,
            budget.sort_palette,
        )?
        .map(|fwd| {
            let tree = build_palette_ma_tree(&fwd);
            (fwd, tree)
        });
        let delta_cand = if exact_cand.is_none() && budget.sort_palette && num_c >= 3 {
            let inferred_bps = if planes
                .iter()
                .flat_map(|p| p.iter().step_by(16))
                .any(|&v| v > 255)
            {
                16
            } else {
                8
            };
            modular::try_delta_palette(
                width,
                height,
                planes,
                0,
                num_c,
                inferred_bps,
                max_pal_colours.min(1024),
            )?
            .map(|dfwd| {
                let dtree = build_palette_ma_tree(&dfwd);
                (dfwd, dtree)
            })
        } else {
            None
        };
        let winning_pal = match (exact_cand, delta_cand) {
            (Some((ef, et)), Some((df, dt))) => {
                let esrc = modular::ModularSource::from_palette(ef.clone(), et.clone(), false);
                let dsrc = modular::ModularSource::from_palette(df.clone(), dt.clone(), false);
                let stride = effective_cheap_stride(
                    budget.cheap_sample_budget,
                    budget.cheap_row_stride,
                    width,
                    height,
                    1,
                );
                let e_est = modular::estimate_residual_bits_sampled_with(&esrc, stride, workers)?;
                let d_est = modular::estimate_residual_bits_sampled_with(&dsrc, stride, workers)?;
                if d_est < e_est {
                    Some((df, dt))
                } else {
                    Some((ef, et))
                }
            }
            (Some(e), None) => Some(e),
            (None, Some(d)) => Some(d),
            (None, None) => None,
        };
        if let Some((fwd, tree)) = winning_pal {
            return validate_with_rct_type(
                LosslessPlan {
                    group_size_shift,
                    rct: false,
                    palette: Some(fwd),
                    squeeze: false,
                    tree,
                },
                modular::RCT_TYPE_YCOCG,
            )
            .map(|plan| (plan, None));
        }
    }

    plan_by_full_search(
        width,
        height,
        planes,
        rct,
        budget,
        group_size_shift,
        options.resources,
        want_store,
        #[cfg(test)]
        FullSearchProbe::Normal,
    )
}

/// In tests, forces [`plan_by_full_search`] to run even for a budget the
/// short-circuit would have answered — the only way to compare the two paths.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FullSearchProbe {
    Normal,
    /// Run the full search on a budget [`plan_for`] would have short-circuited.
    ForegoneBudget,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal stage-boundary search entry point"
)]
fn plan_by_full_search(
    width: u32,
    height: u32,
    planes: &[Plane],
    rct: bool,
    budget: ModularSearchBudget,
    group_size_shift: u32,
    resources: crate::EncodeResources,
    want_store: bool,
    #[cfg(test)] probe: FullSearchProbe,
) -> Result<(ValidatedLosslessPlan, Option<crate::section::SectionStore>)> {
    let workers = resources.workers_for(usize::MAX);
    #[cfg(test)]
    debug_assert!(
        probe == FullSearchProbe::ForegoneBudget || !budget.search_is_a_foregone_conclusion(),
        "plan_for should have short-circuited this budget"
    );
    let samples = u64::from(width).saturating_mul(u64::from(height));
    let max_leaves = if samples > budget.deep_search_sample_cap {
        2
    } else {
        budget.max_tree_leaves
    };
    let max_depth = if samples > budget.deep_search_sample_cap {
        1
    } else {
        budget.max_tree_depth
    };

    // Multi-RCT screening (H.6.3): screen the budget's candidate RCTs on a
    // strided `Gradient` pass (crediting any preserved integer lattice GCD step,
    // since YCoCg's `>> 1` destroys odd steps like `257` whereas SubtractGreen
    // preserves them!).
    let mut chosen_rct_type: Option<u32> = rct.then_some(modular::RCT_TYPE_YCOCG);
    let rct_planes_storage: Option<Vec<Plane>> = if rct && planes.len() >= 3 {
        if budget.rct_candidates.len() > 1 {
            let screen_stride = effective_cheap_stride(65_536, 4, width, height, planes.len());
            let sampled_count = modular::sampled_rows(height, screen_stride).len() as f64
                * f64::from(width)
                * planes.len() as f64;
            let mut best_rct: Option<(f64, u32, Option<Vec<Plane>>)> = None;
            for &rt in budget.rct_candidates {
                let transformed = if rt == 0 {
                    None
                } else {
                    let mut copy = planes.to_vec();
                    modular::apply_rct_type(&mut copy, rt)?;
                    Some(copy)
                };
                let view: &[Plane] = transformed.as_deref().unwrap_or(planes);
                let mut cost = quick_gradient_entropy(width, height, view, screen_stride);
                if budget.try_gcd_multiplier
                    && let Some(step) = exact_planes_gcd(view)
                    && step > 1
                {
                    cost = (cost - sampled_count * f64::from(step).log2()).max(0.0);
                }
                bump_cheap();
                if best_rct.as_ref().is_none_or(|(b, _, _)| cost < *b) {
                    best_rct = Some((cost, rt, transformed));
                }
            }
            if let Some((_, rt, storage)) = best_rct {
                chosen_rct_type = (rt != 0).then_some(rt);
                storage
            } else {
                let mut p = planes.to_vec();
                modular::apply_rct(&mut p)?;
                Some(p)
            }
        } else {
            let mut p = planes.to_vec();
            modular::apply_rct(&mut p)?;
            Some(p)
        }
    } else {
        None
    };
    let score_planes: &[Plane] = rct_planes_storage.as_deref().unwrap_or(planes);

    let shared_score: Vec<modular::SharedPlane> = score_planes
        .iter()
        .map(|p| {
            let bytes = (p.len() as u64).saturating_mul(4);
            note_plane_clone_bytes(bytes);
            std::sync::Arc::<[i32]>::from(p.as_slice())
        })
        .collect();

    let cheap_row_stride = effective_cheap_stride(
        budget.cheap_sample_budget,
        budget.cheap_row_stride,
        width,
        height,
        shared_score.len(),
    );

    let mut best_tree = learn_ma_tree_fast(
        width,
        height,
        score_planes,
        &budget,
        max_depth,
        max_leaves,
        cheap_row_stride,
        workers,
    )?;

    // Effort 8-9 custom `WpHeader` search (Table H.5) when Weighted is active.
    if budget.tune_wp && best_tree.uses_weighted_state() {
        best_tree = tune_wp_header(width, height, &shared_score, best_tree, workers)?;
    }

    // Effort 7-9 ramp/smoothness guard: if the cheap search swept Weighted
    // directly and selected Weighted (or property 15), verify on the full
    // unsampled planes that it actually beats a stateless `Gradient` root!
    if budget.predictors.contains(&Predictor::Weighted) && best_tree.uses_weighted_state() {
        let cur_src = modular::ModularSource::direct_shared(
            width,
            height,
            &shared_score,
            false,
            best_tree.clone(),
            false,
        );
        let grad_tree = MaTree::single_leaf(Predictor::Gradient);
        let grad_src = modular::ModularSource::direct_shared(
            width,
            height,
            &shared_score,
            false,
            grad_tree.clone(),
            false,
        );
        bump_cheap();
        bump_cheap();
        let cur_est = modular::estimate_residual_bits_full_with(&cur_src, workers)?
            .saturating_add(modular::ma_tree_bit_cost(&best_tree)?);
        let grad_est = modular::estimate_residual_bits_full_with(&grad_src, workers)?
            .saturating_add(modular::ma_tree_bit_cost(&grad_tree)?);
        if grad_est < cur_est {
            best_tree = grad_tree;
        }
    }

    // Exact GCD step multiplier detection (H.3 / H.4.2): on upscaled or
    // bit-shifted sources where every post-transform sample is an exact multiple
    // of `g > 1` (e.g. `257` for 8->16 bit), trial dividing residuals by `g`!
    if budget.try_gcd_multiplier
        && let Some(gcd_step) = exact_planes_gcd(score_planes)
        && gcd_step > 1
        && let Ok(scaled_tree) = best_tree.with_lattice_multipliers(0, gcd_step)
    {
        let cur_src = modular::ModularSource::direct_shared(
            width,
            height,
            &shared_score,
            false,
            best_tree.clone(),
            false,
        );
        let sc_src = modular::ModularSource::direct_shared(
            width,
            height,
            &shared_score,
            false,
            scaled_tree.clone(),
            false,
        );
        bump_cheap();
        let cur_est =
            modular::estimate_residual_bits_sampled_with(&cur_src, cheap_row_stride, workers)?
                .saturating_add(modular::ma_tree_bit_cost(&best_tree)?);
        let sc_est =
            modular::estimate_residual_bits_sampled_with(&sc_src, cheap_row_stride, workers)?
                .saturating_add(modular::ma_tree_bit_cost(&scaled_tree)?);
        if sc_est < cur_est {
            best_tree = scaled_tree;
        }
    }

    let mut best_cost = u64::MAX;
    let mut best_store: Option<crate::section::SectionStore> = None;
    let mut best_cheap_est: Option<u64> = None;
    let price_candidate =
        |source: &modular::ModularSource| -> Result<(u64, Option<crate::section::SectionStore>)> {
            if want_store {
                bump_exact();
                let geometry =
                    crate::frame::Geometry::new(source.width, source.height, group_size_shift)?;
                let store = modular::build_best_sections(source, &geometry, resources)?;
                let bits = u64::try_from(store.total_len())
                    .unwrap_or(u64::MAX / 8)
                    .saturating_mul(8);
                Ok((bits, Some(store)))
            } else {
                let bits =
                    total_cost_source(source, group_size_shift, PriceTier::Exact { workers })?;
                Ok((bits, None))
            }
        };
    let stage_c_fast_lz77 = if want_store { budget.fast_lz77 } else { true };

    if budget.try_palette || budget.try_squeeze || budget.weighted_challenger {
        let ma_source = modular::ModularSource::direct_shared_with_rct(
            width,
            height,
            &shared_score,
            chosen_rct_type,
            best_tree.clone(),
            true,
        )
        .with_fast_lz77(stage_c_fast_lz77);
        let (cost, store) = price_candidate(&ma_source)?;
        best_cost = cost;
        best_store = store;
        let high_depth = score_planes
            .iter()
            .flat_map(|p| p.iter().step_by(32))
            .any(|&v| i64::from(v).abs() > 512);
        if high_depth && budget.refine_leaves && best_tree.num_contexts() > 1 {
            let grad_tree = MaTree::single_leaf(Predictor::Gradient);
            let grad_src = modular::ModularSource::direct_shared_with_rct(
                width,
                height,
                &shared_score,
                chosen_rct_type,
                grad_tree.clone(),
                true,
            )
            .with_fast_lz77(stage_c_fast_lz77);
            let (grad_cost, grad_store) = price_candidate(&grad_src)?;
            if grad_cost < best_cost {
                best_cost = grad_cost;
                best_tree = grad_tree;
                best_store = grad_store;
            }
        }
    }
    if budget.weighted_challenger && !best_tree.contains_predictor(Predictor::Weighted) {
        // Stage-B cheap pre-screen (conservative +4% margin) before paying for
        // a full Stage-C Exact price on the Weighted challenger.
        let weighted_tree = MaTree::single_leaf(Predictor::Weighted);
        let weighted_src = modular::ModularSource::direct_shared_with_rct(
            width,
            height,
            &shared_score,
            chosen_rct_type,
            weighted_tree.clone(),
            true,
        )
        .with_fast_lz77(stage_c_fast_lz77);
        let ma_est = match best_cheap_est {
            Some(v) => v,
            None => {
                let cur_src = modular::ModularSource::direct_shared_with_rct(
                    width,
                    height,
                    &shared_score,
                    chosen_rct_type,
                    best_tree.clone(),
                    false,
                );
                bump_cheap();
                modular::estimate_residual_bits_sampled_with(&cur_src, cheap_row_stride, workers)?
                    .saturating_add(modular::ma_tree_bit_cost(&best_tree)?)
            }
        };
        bump_cheap();
        let w_est =
            modular::estimate_residual_bits_sampled_with(&weighted_src, cheap_row_stride, workers)?
                .saturating_add(modular::ma_tree_bit_cost(&weighted_tree)?);
        if w_est <= ma_est.saturating_add(ma_est / 25).saturating_add(64) {
            let (cost, store) = price_candidate(&weighted_src)?;
            if cost < best_cost {
                best_cost = cost;
                best_tree = weighted_tree;
                best_store = store;
                best_cheap_est = Some(w_est);
            }
        }
    }

    // Exact-colour palette trial on *source* samples (sorted tuples + universal
    // meta/index MA tree separating `meta` from `index`).
    let mut palette: Option<PaletteForward> = None;
    let mut use_squeeze = false;
    let num_c = planes.len();
    let max_pal_colours = if budget.sort_palette {
        u32::try_from((samples / 2).clamp(2, u64::from(budget.max_palette_colours)))
            .unwrap_or(budget.max_palette_colours)
    } else {
        budget.max_palette_colours
    };
    if budget.try_palette && (num_c == 1 || num_c == 3 || num_c == 4) {
        let exact_cand = modular::try_exact_palette_up_to(
            width,
            height,
            planes,
            0,
            num_c,
            max_pal_colours,
            budget.sort_palette,
        )?
        .map(|fwd| {
            let tree = build_palette_ma_tree(&fwd);
            (fwd, tree)
        });

        // §H.6.4 `DeltaPalette` (`nb_deltas = 0`, `d_pred = Gradient`, negative
        // `kDeltaPalette` indices `-1..=-143` + static fallback colours) trial at
        // effort >= 5 (`budget.sort_palette`) on 3+ channel images where the
        // 142-entry 3-channel `kDeltaPalette` table is active.
        let delta_cand = if budget.sort_palette && num_c >= 3 {
            let inferred_bps = if planes
                .iter()
                .flat_map(|p| p.iter().step_by(16))
                .any(|&v| v > 255)
            {
                16
            } else {
                8
            };
            modular::try_delta_palette(
                width,
                height,
                planes,
                0,
                num_c,
                inferred_bps,
                max_pal_colours.min(1024),
            )?
            .map(|dfwd| {
                let dtree = build_palette_ma_tree(&dfwd);
                (dfwd, dtree)
            })
        } else {
            None
        };

        // Screen exact vs delta palette cheaply when both fit so at most ONE
        // palette finalist pays for Stage-C `PriceTier::Exact` pricing!
        let winning_pal = match (exact_cand, delta_cand) {
            (Some((ef, et)), Some((df, dt))) => {
                let esrc = modular::ModularSource::from_palette(ef.clone(), et.clone(), false);
                let dsrc = modular::ModularSource::from_palette(df.clone(), dt.clone(), false);
                bump_cheap();
                bump_cheap();
                let e_est =
                    modular::estimate_residual_bits_sampled_with(&esrc, cheap_row_stride, workers)?;
                let d_est =
                    modular::estimate_residual_bits_sampled_with(&dsrc, cheap_row_stride, workers)?;
                if d_est < e_est {
                    Some((df, dt))
                } else {
                    Some((ef, et))
                }
            }
            (Some(e), None) => Some(e),
            (None, Some(d)) => Some(d),
            (None, None) => None,
        };

        if let Some((fwd, tree)) = winning_pal {
            let pal_src = modular::ModularSource::from_palette(fwd.clone(), tree.clone(), true)
                .with_fast_lz77(budget.fast_lz77);
            let (cost, store) = price_candidate(&pal_src)?;
            if cost < best_cost {
                best_cost = cost;
                best_tree = tree;
                palette = Some(fwd);
                chosen_rct_type = None;
                best_store = store;
            }
        }
    }

    // Default squeeze with a multi-context low-pass/HF-band MA tree.
    if budget.try_squeeze
        && palette.is_none()
        && squeeze::default_would_run(width, height, score_planes.len())
    {
        let tree = modular::default_squeeze_tree(score_planes.len(), Predictor::Gradient);
        let source = modular::ModularSource::with_default_squeeze_rct(
            width,
            height,
            score_planes,
            chosen_rct_type,
            tree.clone(),
            true,
        )?
        .with_fast_lz77(stage_c_fast_lz77);
        // Stage-B cheap pre-screen (+4% margin) before paying for a full
        // Stage-C Exact squeeze encode.
        let ma_est = match best_cheap_est {
            Some(v) => v,
            None => {
                let cur_src = modular::ModularSource::direct_shared_with_rct(
                    width,
                    height,
                    &shared_score,
                    chosen_rct_type,
                    best_tree.clone(),
                    false,
                );
                bump_cheap();
                modular::estimate_residual_bits_sampled_with(&cur_src, cheap_row_stride, workers)?
                    .saturating_add(modular::ma_tree_bit_cost(&best_tree)?)
            }
        };
        bump_cheap();
        let sq_est =
            modular::estimate_residual_bits_sampled_with(&source, cheap_row_stride, workers)?
                .saturating_add(modular::ma_tree_bit_cost(&tree)?);
        if sq_est <= ma_est.saturating_add(ma_est / 25).saturating_add(64) {
            let (cost, store) = price_candidate(&source)?;
            if cost < best_cost {
                best_tree = tree;
                use_squeeze = true;
                best_store = store;
            }
        }
    }

    let no_palette = palette.is_none();
    let active_rct = if no_palette { chosen_rct_type } else { None };
    let validated = validate_with_rct_type(
        LosslessPlan {
            group_size_shift,
            rct: active_rct.is_some(),
            palette,
            squeeze: use_squeeze && no_palette,
            tree: best_tree,
        },
        active_rct.unwrap_or(modular::RCT_TYPE_YCOCG),
    )?;
    Ok((validated, best_store))
}

/// Fast strided `Gradient` order-0 token-entropy estimate for screening RCTs.
#[allow(clippy::cast_precision_loss, reason = "entropy ranking only")]
fn quick_gradient_entropy(width: u32, height: u32, planes: &[Plane], row_stride: u32) -> f64 {
    let rows = modular::sampled_rows(height, row_stride);
    let stride = usize::try_from(width).unwrap_or(0);
    let mut total_bits = 0.0f64;
    for plane in planes {
        let mut bins = [0u64; 32];
        let mut extra = 0.0f64;
        let mut total = 0u64;
        let at = |x: u32, y: u32| -> i64 {
            let idx = (y as usize)
                .saturating_mul(stride)
                .saturating_add(x as usize);
            plane.get(idx).map_or(0, |&v| i64::from(v))
        };
        for &y in &rows {
            for x in 0..width {
                let pred = modular::predict_at(&at, x, y, width, Predictor::Gradient);
                let res = i32::try_from(at(x, y) - pred).unwrap_or(0);
                let (tb, eb) = token_bin_and_extra(crate::entropy::pack_signed(res));
                if let Some(slot) = bins.get_mut(tb as usize) {
                    *slot += 1;
                }
                extra += f64::from(eb);
                total += 1;
            }
        }
        total_bits += shannon_bins_bits(&bins, total) + extra;
    }
    total_bits
}

#[inline]
fn token_bin_and_extra(packed: u32) -> (u8, u8) {
    if packed < 16 {
        #[allow(clippy::cast_possible_truncation, reason = "packed < 16")]
        (packed as u8, 0)
    } else {
        let exp = (31 - packed.leading_zeros()).min(30);
        let extra = exp.saturating_sub(3);
        let msb = (packed >> extra) & 1;
        let tok = (16 + ((exp - 4) * 2 + msb)).min(31);
        #[allow(clippy::cast_possible_truncation, reason = "bounded <= 31")]
        (tok as u8, extra as u8)
    }
}

#[allow(clippy::cast_precision_loss, reason = "entropy pricing only")]
fn shannon_bins_bits(bins: &[u64; 32], total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let tf = total as f64;
    let mut sum = 0.0f64;
    for &c in bins {
        if c != 0 {
            let p = c as f64 / tf;
            sum += -(c as f64) * p.log2();
        }
    }
    sum
}

/// Fast single-pass binned MA-tree learner over all active predictors and
/// static Table H.4 properties.
///
/// Precomputes `WeightedState` (`(pred, max_error)`) **once** per channel, bins
/// every active property against the sorted threshold ladder once, and scores
/// each greedy split round in a single linear pass over the sampled table!
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bounded histogram counts and feature indices inside cheap ranker"
)]
fn learn_ma_tree_fast(
    width: u32,
    height: u32,
    score_planes: &[Plane],
    budget: &ModularSearchBudget,
    max_depth: u32,
    max_leaves: usize,
    cheap_row_stride: u32,
    workers: usize,
) -> Result<MaTree> {
    if budget.predictors.is_empty() {
        return Ok(MaTree::single_leaf(Predictor::Gradient));
    }
    if budget.predictors.len() == 1
        && (budget.split_properties.is_empty()
            || budget.split_thresholds.is_empty()
            || max_leaves <= 1
            || max_depth == 0)
    {
        bump_cheap();
        return Ok(MaTree::single_leaf(
            budget
                .predictors
                .first()
                .copied()
                .unwrap_or(Predictor::Gradient),
        ));
    }

    // Cap the in-memory learner table at 131,072 samples across planes so high-MP
    // frames run in single-digit milliseconds with bounded memory.
    let table_stride =
        effective_cheap_stride(131_072, cheap_row_stride, width, height, score_planes.len());
    let rows = modular::sampled_rows(height, table_stride);
    if rows.is_empty() || width == 0 || score_planes.is_empty() {
        bump_cheap();
        return Ok(MaTree::single_leaf(
            budget
                .predictors
                .first()
                .copied()
                .unwrap_or(Predictor::Gradient),
        ));
    }

    let need_wp =
        budget.predictors.contains(&Predictor::Weighted) || budget.split_properties.contains(&15);

    // Precompute Weighted `(pred, max_err)` on `rows` in at most ONE sequential
    // pass per channel (parallelized across channels).
    let wp_per_plane: Vec<Vec<(i64, i32)>> = if need_wp {
        let ch_workers = workers.min(score_planes.len()).max(1);
        crate::resources::ordered_map(score_planes.len(), ch_workers, |ch_idx| {
            use jpxl_core::limits::{AllocGuard, Limits};
            use jpxl_core::modular_weighted::{SelfCorrectingNeighbours, WeightedState, WpHeader};
            let Some(plane) = score_planes.get(ch_idx) else {
                return Ok::<_, EncodeError>(Vec::new());
            };
            let stride = usize::try_from(width).unwrap_or(0);
            let at = |x: u32, y: u32| -> i64 {
                plane
                    .get(
                        (y as usize)
                            .saturating_mul(stride)
                            .saturating_add(x as usize),
                    )
                    .map_or(0, |&v| i64::from(v))
            };
            let header = WpHeader::default_wp();
            let mut guard = AllocGuard::new(&Limits::relaxed());
            let mut wp_state = WeightedState::new(width, &mut guard)?;
            let mut row_cursor = 0usize;
            let mut captured = Vec::with_capacity(rows.len() * stride);
            for y in 0..height {
                let keep = rows.get(row_cursor).copied() == Some(y);
                for x in 0..width {
                    let w = if x > 0 {
                        at(x - 1, y)
                    } else if y > 0 {
                        at(x, y - 1)
                    } else {
                        0
                    };
                    let n = if y > 0 { at(x, y - 1) } else { w };
                    let nw = if x > 0 && y > 0 { at(x - 1, y - 1) } else { w };
                    let ne = if x + 1 < width && y > 0 {
                        at(x + 1, y - 1)
                    } else {
                        n
                    };
                    let nn = if y > 1 { at(x, y - 2) } else { n };
                    let nee = if x + 2 < width && y > 0 {
                        at(x + 2, y - 1)
                    } else {
                        ne
                    };
                    let ww = if x > 1 { at(x - 2, y) } else { w };
                    let nb = SelfCorrectingNeighbours {
                        w,
                        n,
                        nw,
                        ne,
                        nn,
                        nee,
                        ww,
                    };
                    let wp = wp_state.predict(&header, &nb, x);
                    if keep {
                        captured.push(((wp.prediction + 3) >> 3, wp.max_error));
                    }
                    let sample_i32 = i32::try_from(at(x, y)).unwrap_or(0);
                    wp_state.update(x, &wp, sample_i32);
                }
                if keep {
                    row_cursor += 1;
                }
                wp_state.advance_row();
            }
            Ok(captured)
        })?
    } else {
        Vec::new()
    };

    // Determine active sorted thresholds, extending with bit-depth-scaled rungs
    // when high-bit-depth planes exceed 8-bit dynamic range (`> 512`).
    let max_abs = score_planes
        .iter()
        .flat_map(|p| p.iter().step_by(16))
        .map(|&v| i64::from(v).abs())
        .max()
        .unwrap_or(0);
    let mut thresholds: Vec<i32> = budget.split_thresholds.to_vec();
    if max_abs > 512 && !thresholds.is_empty() {
        for shift in [6u32, 4, 2] {
            let scaled =
                i32::try_from((max_abs >> shift).clamp(1, i64::from(i32::MAX / 2))).unwrap_or(1024);
            thresholds.push(scaled);
            thresholds.push(-scaled);
        }
    }
    thresholds.sort_unstable();
    thresholds.dedup();

    let num_preds = budget.predictors.len();
    let expected_plane_len = (width as usize).saturating_mul(height as usize);
    let uniform_multi =
        score_planes.len() >= 2 && score_planes.iter().all(|p| p.len() == expected_plane_len);
    let active_props: Vec<u32> = budget
        .split_properties
        .iter()
        .copied()
        .filter(|&p| {
            if p == 0 && score_planes.len() <= 1 {
                return false;
            }
            if p >= 16 && !uniform_multi {
                return false;
            }
            true
        })
        .collect();
    let num_props = active_props.len();
    let num_t_bins = thresholds.len() + 1;

    let samples_per_plane = rows.len().saturating_mul(width as usize);
    let total_sampled = samples_per_plane.saturating_mul(score_planes.len());
    let total_frame_samples = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(score_planes.len() as u64);

    // Flattened per-sample arrays:
    // - `prop_bins[s * num_props + p_idx]`: u8 threshold interval `0..=T`
    // - `pred_toks[s * num_preds + pred_idx]`: `(tok_bin, extra_bits)`
    let mut prop_bins: Vec<u8> = vec![0u8; total_sampled.saturating_mul(num_props)];
    let mut pred_toks: Vec<(u8, u8)> = vec![(0, 0); total_sampled.saturating_mul(num_preds)];

    let stride_usize = usize::try_from(width).unwrap_or(0);
    let mut s_idx = 0usize;
    for (ch_idx, plane) in score_planes.iter().enumerate() {
        let at = |x: u32, y: u32| -> i64 {
            plane
                .get(
                    (y as usize)
                        .saturating_mul(stride_usize)
                        .saturating_add(x as usize),
                )
                .map_or(0, |&v| i64::from(v))
        };
        let prev_views: Vec<modular::PrevChannel<'_>> = if uniform_multi && ch_idx > 0 {
            score_planes
                .get(..ch_idx)
                .unwrap_or(&[])
                .iter()
                .rev()
                .map(|p| modular::PrevChannel {
                    data: p.as_slice(),
                    stride: width,
                    rect: modular::Rect {
                        x0: 0,
                        y0: 0,
                        width,
                        height,
                    },
                })
                .collect()
        } else {
            Vec::new()
        };
        let wp_slice = wp_per_plane.get(ch_idx).map_or(&[][..], Vec::as_slice);
        let mut wp_cursor = 0usize;
        for &y in &rows {
            for x in 0..width {
                let (wp_pred, wp_max_err) = wp_slice.get(wp_cursor).copied().unwrap_or((0, 0));
                wp_cursor += 1;
                let env = modular::PropertyEnv {
                    local_channel: ch_idx as u32,
                    stream_index: 0,
                    width,
                    max_error: wp_max_err,
                };
                let props16 = modular::static_properties_at(&at, x, y, env);
                let pb_base = s_idx * num_props;
                for (k, &prop_id) in active_props.iter().enumerate() {
                    let val = if prop_id >= 16 {
                        modular::prev_channel_property(&prev_views, x, y, prop_id)
                    } else {
                        props16.get(prop_id as usize).copied().unwrap_or(0)
                    };
                    let bin = thresholds.partition_point(|&t| t < val);
                    if let Some(slot) = prop_bins.get_mut(pb_base + k) {
                        *slot = bin as u8;
                    }
                }
                let sample = at(x, y);
                let pt_base = s_idx * num_preds;
                for (pi, &pred) in budget.predictors.iter().enumerate() {
                    let prediction = if pred == Predictor::Weighted {
                        wp_pred
                    } else {
                        modular::predict_at(&at, x, y, width, pred)
                    };
                    let res = i32::try_from(sample - prediction).unwrap_or(0);
                    if let Some(slot) = pred_toks.get_mut(pt_base + pi) {
                        *slot = token_bin_and_extra(crate::entropy::pack_signed(res));
                    }
                }
                s_idx += 1;
            }
        }
    }

    let best_pred_on_subset = |indices: &[u32]| -> (usize, f64) {
        let mut best_pi = 0usize;
        let mut best_bits = f64::INFINITY;
        for pi in 0..num_preds {
            let mut bins = [0u64; 32];
            let mut extra = 0.0f64;
            for &si in indices {
                let (tb, eb) = pred_toks
                    .get((si as usize) * num_preds + pi)
                    .copied()
                    .unwrap_or((0, 0));
                if let Some(slot) = bins.get_mut(tb as usize) {
                    *slot += 1;
                }
                extra += f64::from(eb);
            }
            let cost = shannon_bins_bits(&bins, indices.len() as u64) + extra;
            bump_cheap();
            if cost < best_bits {
                best_bits = cost;
                best_pi = pi;
            }
        }
        (best_pi, best_bits)
    };

    let all_indices: Vec<u32> = (0..total_sampled as u32).collect();
    let (root_pi, root_bits) = best_pred_on_subset(&all_indices);
    let root_pred = budget
        .predictors
        .get(root_pi)
        .copied()
        .unwrap_or(Predictor::Gradient);

    if num_props == 0 || thresholds.is_empty() || max_leaves <= 1 || max_depth == 0 {
        return Ok(MaTree::single_leaf(root_pred));
    }

    // MDL split threshold scaled from whole-frame bits (`128` bits per extra leaf)
    // into sampled-table bits so strided sampling never penalizes true splits!
    let sample_ratio = if total_frame_samples > 0 {
        (total_sampled as f64 / total_frame_samples as f64).clamp(1e-4, 1.0)
    } else {
        1.0
    };
    let mdl_split_bits = 128.0 * sample_ratio;
    let min_leaf_samples = (64.0 * sample_ratio).ceil().max(16.0) as usize;

    #[derive(Clone)]
    struct LeafWork {
        samples: Vec<u32>,
        pred_idx: usize,
        cost: f64,
        depth: u32,
        best_split: Option<(f64, usize, usize)>, // (gain, prop_slot, thresh_idx)
    }

    enum BuildNode {
        Leaf(usize), // index into `leaves`
        Decision {
            property: u32,
            value: i32,
            left: Box<BuildNode>,
            right: Box<BuildNode>,
        },
    }

    let eval_leaf_best_split = |leaf: &mut LeafWork| {
        leaf.best_split = None;
        if leaf.depth >= max_depth || leaf.samples.len() < min_leaf_samples * 2 {
            return;
        }
        // Accumulate `[num_props][num_t_bins]` token histograms + extra bits for
        // `leaf.pred_idx` in ONE linear pass over `leaf.samples`!
        let stride_t = num_t_bins;
        let total_cells = num_props * stride_t;
        let mut cell_bins = vec![[0u32; 32]; total_cells];
        let mut cell_extra = vec![0u64; total_cells];
        let mut cell_count = vec![0u32; total_cells];
        let pi = leaf.pred_idx;
        for &si in &leaf.samples {
            let su = si as usize;
            let (tb, eb) = pred_toks
                .get(su * num_preds + pi)
                .copied()
                .unwrap_or((0, 0));
            let pb_base = su * num_props;
            for k in 0..num_props {
                let t_bin = usize::from(prop_bins.get(pb_base + k).copied().unwrap_or(0));
                let cell = k * stride_t + t_bin;
                if let Some(hist) = cell_bins.get_mut(cell)
                    && let Some(slot) = hist.get_mut(tb as usize)
                {
                    *slot += 1;
                }
                if let Some(ex) = cell_extra.get_mut(cell) {
                    *ex += u64::from(eb);
                }
                if let Some(cnt) = cell_count.get_mut(cell) {
                    *cnt += 1;
                }
            }
        }

        let mut best: Option<(f64, usize, usize)> = None;
        for k in 0..num_props {
            bump_cheap();
            let base = k * stride_t;
            let mut total_hist = [0u64; 32];
            let mut total_extra = 0u64;
            let mut total_n = 0u64;
            for b in 0..stride_t {
                if let Some(h) = cell_bins.get(base + b) {
                    for (dst, &src) in total_hist.iter_mut().zip(h.iter()) {
                        *dst += u64::from(src);
                    }
                }
                total_extra += cell_extra.get(base + b).copied().unwrap_or(0);
                total_n += u64::from(cell_count.get(base + b).copied().unwrap_or(0));
            }
            // Do not split a nearly-exact leaf (`>= 95%` zero residuals): its
            // `< 5%` wraparound/boundary seam compresses better via LZ77 in one
            // context than paying an extra MA node and breaking runs.
            if total_n > 0 && total_hist[0].saturating_mul(100) >= total_n.saturating_mul(95) {
                return;
            }
            // Prefix = `right` (`prop <= thresholds[m]` <=> `bin <= m`);
            // Complement = `left` (`prop > thresholds[m]` <=> `bin > m`).
            let mut right_hist = [0u64; 32];
            let mut right_extra = 0u64;
            let mut right_n = 0u64;
            for m in 0..thresholds.len() {
                if let Some(h) = cell_bins.get(base + m) {
                    for (dst, &src) in right_hist.iter_mut().zip(h.iter()) {
                        *dst += u64::from(src);
                    }
                }
                right_extra += cell_extra.get(base + m).copied().unwrap_or(0);
                right_n += u64::from(cell_count.get(base + m).copied().unwrap_or(0));
                let left_n = total_n.saturating_sub(right_n);
                if (right_n as usize) < min_leaf_samples || (left_n as usize) < min_leaf_samples {
                    continue;
                }
                let mut left_hist = [0u64; 32];
                for ((lh, &th), &rh) in left_hist
                    .iter_mut()
                    .zip(total_hist.iter())
                    .zip(right_hist.iter())
                {
                    *lh = th.saturating_sub(rh);
                }
                let left_extra = total_extra.saturating_sub(right_extra);
                let split_cost = shannon_bins_bits(&left_hist, left_n)
                    + (left_extra as f64)
                    + shannon_bins_bits(&right_hist, right_n)
                    + (right_extra as f64);
                let gain = leaf.cost - split_cost - mdl_split_bits;
                if gain > 0.0 && best.is_none_or(|(bg, _, _)| gain > bg) {
                    best = Some((gain, k, m));
                }
            }
        }
        leaf.best_split = best;
    };

    let mut leaves: Vec<LeafWork> = vec![LeafWork {
        samples: all_indices,
        pred_idx: root_pi,
        cost: root_bits,
        depth: 0,
        best_split: None,
    }];
    if let Some(first) = leaves.first_mut() {
        eval_leaf_best_split(first);
    }
    let mut build_root = BuildNode::Leaf(0);

    fn replace_build_leaf(
        node: &mut BuildNode,
        target: usize,
        property: u32,
        value: i32,
        left_id: usize,
        right_id: usize,
    ) -> bool {
        match node {
            BuildNode::Leaf(id) if *id == target => {
                *node = BuildNode::Decision {
                    property,
                    value,
                    left: Box::new(BuildNode::Leaf(left_id)),
                    right: Box::new(BuildNode::Leaf(right_id)),
                };
                true
            }
            BuildNode::Leaf(_) => false,
            BuildNode::Decision { left, right, .. } => {
                replace_build_leaf(left, target, property, value, left_id, right_id)
                    || replace_build_leaf(right, target, property, value, left_id, right_id)
            }
        }
    }

    let mut active_leaf_count = 1usize;
    while active_leaf_count < max_leaves {
        let mut best_leaf: Option<(usize, f64, usize, usize)> = None;
        for (li, lw) in leaves.iter().enumerate() {
            if let Some((gain, k, m)) = lw.best_split
                && best_leaf.is_none_or(|(_, bg, _, _)| gain > bg)
            {
                best_leaf = Some((li, gain, k, m));
            }
        }
        let Some((target_li, _, prop_slot, thresh_idx)) = best_leaf else {
            break;
        };
        let property = active_props.get(prop_slot).copied().unwrap_or(4);
        let value = thresholds.get(thresh_idx).copied().unwrap_or(0);
        let (parent_samples, parent_pi, parent_depth) = match leaves.get_mut(target_li) {
            Some(lw) => {
                lw.best_split = None;
                (std::mem::take(&mut lw.samples), lw.pred_idx, lw.depth)
            }
            None => break,
        };
        let mut left_samples = Vec::new();
        let mut right_samples = Vec::new();
        for si in parent_samples {
            let bin = usize::from(
                prop_bins
                    .get((si as usize) * num_props + prop_slot)
                    .copied()
                    .unwrap_or(0),
            );
            if bin > thresh_idx {
                left_samples.push(si);
            } else {
                right_samples.push(si);
            }
        }
        let (left_pi, left_cost) = if budget.refine_leaves {
            best_pred_on_subset(&left_samples)
        } else {
            let mut bins = [0u64; 32];
            let mut extra = 0.0f64;
            for &si in &left_samples {
                let (tb, eb) = pred_toks
                    .get((si as usize) * num_preds + parent_pi)
                    .copied()
                    .unwrap_or((0, 0));
                if let Some(slot) = bins.get_mut(tb as usize) {
                    *slot += 1;
                }
                extra += f64::from(eb);
            }
            (
                parent_pi,
                shannon_bins_bits(&bins, left_samples.len() as u64) + extra,
            )
        };
        let (right_pi, right_cost) = if budget.refine_leaves {
            best_pred_on_subset(&right_samples)
        } else {
            let mut bins = [0u64; 32];
            let mut extra = 0.0f64;
            for &si in &right_samples {
                let (tb, eb) = pred_toks
                    .get((si as usize) * num_preds + parent_pi)
                    .copied()
                    .unwrap_or((0, 0));
                if let Some(slot) = bins.get_mut(tb as usize) {
                    *slot += 1;
                }
                extra += f64::from(eb);
            }
            (
                parent_pi,
                shannon_bins_bits(&bins, right_samples.len() as u64) + extra,
            )
        };

        let mut left_lw = LeafWork {
            samples: left_samples,
            pred_idx: left_pi,
            cost: left_cost,
            depth: parent_depth + 1,
            best_split: None,
        };
        let mut right_lw = LeafWork {
            samples: right_samples,
            pred_idx: right_pi,
            cost: right_cost,
            depth: parent_depth + 1,
            best_split: None,
        };
        eval_leaf_best_split(&mut left_lw);
        eval_leaf_best_split(&mut right_lw);
        let left_id = leaves.len();
        leaves.push(left_lw);
        let right_id = leaves.len();
        leaves.push(right_lw);
        replace_build_leaf(
            &mut build_root,
            target_li,
            property,
            value,
            left_id,
            right_id,
        );
        active_leaf_count += 1;
    }

    fn lower_node(node: &BuildNode, leaves: &[LeafWork], preds: &[Predictor]) -> modular::MaNode {
        match *node {
            BuildNode::Leaf(id) => {
                let pi = leaves.get(id).map_or(0, |lw| lw.pred_idx);
                let pred = preds.get(pi).copied().unwrap_or(Predictor::Gradient);
                modular::MaNode::Leaf {
                    predictor: pred,
                    offset: 0,
                    multiplier: 1,
                    ctx_id: 0,
                }
            }
            BuildNode::Decision {
                property,
                value,
                ref left,
                ref right,
            } => modular::MaNode::Decision {
                property,
                value,
                left: Box::new(lower_node(left, leaves, preds)),
                right: Box::new(lower_node(right, leaves, preds)),
            },
        }
    }

    Ok(MaTree::from_root(lower_node(
        &build_root,
        &leaves,
        budget.predictors,
    )))
}

/// Screens custom Table H.5 `WpHeader` presets against `default_wp` at Effort 8-9.
fn tune_wp_header(
    width: u32,
    height: u32,
    shared_score: &[modular::SharedPlane],
    tree: MaTree,
    workers: usize,
) -> Result<MaTree> {
    use jpxl_core::modular_weighted::WpHeader;
    let sharp_wp = WpHeader {
        p1: 20,
        p2: 12,
        p3: [10, 10, 10, 0, 0],
        w: [14, 12, 12, 11],
    };
    let smooth_wp = WpHeader {
        p1: 12,
        p2: 8,
        p3: [5, 5, 5, 1, 1],
        w: [12, 13, 13, 13],
    };
    let crisp_wp = WpHeader {
        p1: 24,
        p2: 14,
        p3: [12, 12, 12, 0, 0],
        w: [15, 11, 11, 10],
    };
    let base_src = modular::ModularSource::direct_shared(
        width,
        height,
        shared_score,
        false,
        tree.clone(),
        false,
    );
    bump_cheap();
    let mut best_bits = modular::estimate_residual_bits_full_with(&base_src, workers)?;
    let mut best_tree = tree;
    for cand_wp in [sharp_wp, smooth_wp, crisp_wp] {
        let cand_tree = best_tree.clone().with_wp_header(cand_wp);
        let src = modular::ModularSource::direct_shared(
            width,
            height,
            shared_score,
            false,
            cand_tree.clone(),
            false,
        );
        bump_cheap();
        // Custom `WpHeader` costs 51 extra bits per Modular header.
        let bits = modular::estimate_residual_bits_full_with(&src, workers)?.saturating_add(52);
        if bits < best_bits {
            best_bits = bits;
            best_tree = cand_tree;
        }
    }
    Ok(best_tree)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Detects an exact integer lattice step `g > 1` shared by every sample across
/// `planes` (fast-pathing `None` in ~16 operations on ordinary 1-step images).
fn exact_planes_gcd(planes: &[Plane]) -> Option<u32> {
    let mut g = 0u64;
    for plane in planes {
        for &v in plane.iter().step_by(32) {
            let av = i64::from(v).unsigned_abs();
            if av != 0 {
                g = gcd_u64(g, av);
                if g == 1 {
                    return None;
                }
            }
        }
    }
    if g <= 1 {
        return None;
    }
    for plane in planes {
        for &v in plane {
            let av = i64::from(v).unsigned_abs();
            if av % g != 0 {
                return None;
            }
        }
    }
    u32::try_from(g).ok().filter(|&step| step > 1)
}

/// Content-adaptive default Modular lossless planner (`Effort::ADAPTIVE`).
///
/// Uses cheap bounded-sample content signals to route each frame into one of two
/// fast, memory-bounded paths with zero full-frame plane clones and zero Stage-C
/// multi-candidate serialization:
///
/// - **Branch A (sparse / UI / diagram / palette-eligible):** 3- or 4-channel
///   frames with `<= min(pixels / 4, 4096)` unique colours (or `<= 1024`
///   delta-palette entries on `<= 0.5 MP` 3-channel diagrams) use exact/delta
///   palette + compact palette MA tree + full LZ77 on wave-streamed global
///   sections.
/// - **Branch B (continuous-tone / photographic / 16-bit / grayscale):** extracts
///   4 evenly spaced contiguous mini-bands (`<= 32` rows, `~0.5–1.8 MB` RAM —
///   zero full-frame plane clones), screens `YCoCg` / `SubtractGreen` / direct
///   RCT (or exact integer GCD lattice `SubtractGreen` + `multiplier = g`), and
///   runs the binned single-pass learner [`learn_ma_tree_fast`] (`<= 18` leaves,
///   depth `<= 5`) in ~15–40 ms before emitting a single wave-streamed
///   global-tree store.
fn plan_adaptive(
    width: u32,
    height: u32,
    planes: &[Plane],
    rct: bool,
    options: &EncodeOptions,
) -> Result<ValidatedLosslessPlan> {
    const ADAPTIVE_MAX_PALETTE: u32 = 4096;
    const ADAPTIVE_DELTA_CHECK_THRESHOLD: u32 = 512;
    const ADAPTIVE_MAX_DELTA_PALETTE: u32 = 1024;
    const ADAPTIVE_PREDS: &[Predictor] = &[
        Predictor::Zero,
        Predictor::West,
        Predictor::North,
        Predictor::AverageWestNorth,
        Predictor::Select,
        Predictor::Gradient,
        Predictor::Weighted,
        Predictor::AverageWestNorthWest,
        Predictor::AverageNorthNorthWest,
        Predictor::AverageNorthNorthEast,
        Predictor::AverageAll,
    ];
    const ADAPTIVE_GCD_PREDS: &[Predictor] = &[
        Predictor::Zero,
        Predictor::West,
        Predictor::North,
        Predictor::Select,
        Predictor::Gradient,
    ];
    const ADAPTIVE_GCD_PROPS: &[u32] = &[0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

    // Branch B always stays on `DEFAULT_GROUP_SIZE_SHIFT` (`512x512`) so 1024x1024
    // frames run 4-way parallel across workers; 1-channel Branch A palettes on
    // `<= 1024x1024` frames use `MAX_GROUP_SIZE_SHIFT` (1 section, full-frame LZ77).
    let branch_b_shift = options.group_size_shift.unwrap_or(DEFAULT_GROUP_SIZE_SHIFT);
    let palette_shift = options.group_size_shift.unwrap_or(
        if width <= 1024 && height <= 1024 && (width > 512 || height > 512) {
            MAX_GROUP_SIZE_SHIFT
        } else {
            DEFAULT_GROUP_SIZE_SHIFT
        },
    );
    let expected = (width as usize).saturating_mul(height as usize);
    let num_c = planes.len();
    let workers = options.resources.workers_for(usize::MAX);

    // Branch A: sparse / UI / diagram frames with 3 or 4 channels.
    // Require strong pixel-to-colour reuse (`>= 512 px/colour` above 512
    // colours, and at least `4 px/colour` on tiny images) so large palettes on
    // smooth/anti-aliased `1024x1024` scenes (`edge_highcontrast_1024`) fall
    // through to Branch B + full LZ77 where they compress 3x tighter, while
    // genuine UI/diagram frames (`ui_code_dark`, `ui_terminal_docs`,
    // `diag_flowchart`) stay on Branch A.
    let max_exact_pal = u32::try_from((expected / 512).max(512).min(expected / 4))
        .unwrap_or(ADAPTIVE_MAX_PALETTE)
        .min(ADAPTIVE_MAX_PALETTE);
    let max_delta_pal = u32::try_from(expected / 8)
        .unwrap_or(ADAPTIVE_MAX_DELTA_PALETTE)
        .min(ADAPTIVE_MAX_DELTA_PALETTE);
    if matches!(num_c, 3 | 4) && max_exact_pal >= 2 {
        let p0 = planes.first().map_or(&[][..], Vec::as_slice);
        let p1 = planes.get(1).map_or(&[][..], Vec::as_slice);
        let p2 = planes.get(2).map_or(&[][..], Vec::as_slice);
        let p3 = if num_c == 4 {
            planes.get(3).map_or(&[][..], Vec::as_slice)
        } else {
            &[]
        };
        let stride = (expected / 16_384).max(1);
        let mut seen = std::collections::HashSet::<[i32; 4]>::with_capacity(1024);
        let mut exact_possible = true;
        let mut i = 0usize;
        while i < expected {
            let key = [
                p0.get(i).copied().unwrap_or(0),
                p1.get(i).copied().unwrap_or(0),
                p2.get(i).copied().unwrap_or(0),
                p3.get(i).copied().unwrap_or(0),
            ];
            seen.insert(key);
            if seen.len() > max_exact_pal as usize {
                exact_possible = false;
                break;
            }
            i = i.saturating_add(stride);
        }

        let exact_cand = if exact_possible {
            modular::try_exact_palette_up_to(width, height, planes, 0, num_c, max_exact_pal, true)?
                .map(|fwd| {
                    let tree = build_palette_ma_tree(&fwd);
                    (fwd, tree)
                })
        } else {
            None
        };

        // Try delta-palette on compact (`<= 1 MP`) 3-channel diagrams/high-contrast
        // images whenever exact palette either failed or needed > 512 colours
        // (e.g. `diag_delta_palette`, `edge_highcontrast_1024`). `FastTupleMap`
        // exits in < 0.5 ms on continuous-tone photos.
        let need_delta = num_c == 3
            && max_delta_pal >= 2
            && expected <= 1_048_576
            && width >= 2
            && height >= 2
            && exact_cand
                .as_ref()
                .is_none_or(|(ef, _)| ef.params.nb_colours > ADAPTIVE_DELTA_CHECK_THRESHOLD);
        let delta_cand = if need_delta {
            let inferred_bps = if planes
                .iter()
                .flat_map(|p| p.iter().step_by(32))
                .any(|&v| v > 255)
            {
                16
            } else {
                8
            };
            modular::try_delta_palette(width, height, planes, 0, 3, inferred_bps, max_delta_pal)?
                .map(|dfwd| {
                    let dtree = build_palette_ma_tree(&dfwd);
                    (dfwd, dtree)
                })
        } else {
            None
        };

        let winning_pal = match (exact_cand, delta_cand) {
            (Some((ef, et)), Some((df, dt))) => {
                let esrc = modular::ModularSource::from_palette(ef.clone(), et.clone(), false);
                let dsrc = modular::ModularSource::from_palette(df.clone(), dt.clone(), false);
                let pstride = effective_cheap_stride(65_536, 4, width, height, 1);
                let e_est = modular::estimate_residual_bits_sampled_with(&esrc, pstride, workers)?;
                let d_est = modular::estimate_residual_bits_sampled_with(&dsrc, pstride, workers)?;
                if d_est < e_est {
                    Some((df, dt))
                } else {
                    Some((ef, et))
                }
            }
            (Some(e), None) => Some(e),
            (None, Some(d)) => Some(d),
            (None, None) => None,
        };
        if let Some((fwd, tree)) = winning_pal {
            return validate_with_rct_type(
                LosslessPlan {
                    group_size_shift: palette_shift,
                    rct: false,
                    palette: Some(fwd),
                    squeeze: false,
                    tree,
                },
                modular::RCT_TYPE_YCOCG,
            );
        }
    }

    // Branch B: continuous-tone / photographic / 16-bit / grayscale.
    // Extract 2 deep contiguous horizontal bands (`band_h = 32..=48` rows ->
    // ~97% seam-free interior rows for `Weighted` state warmup) on ALL channel
    // counts (including 1-channel grayscale, avoiding full-frame serial
    // `WeightedState` warmup on `1920x1000` gradients) so RCT screening,
    // `learn_ma_tree_fast`, and mini-band `tune_wp_header` finish in ~15–35 ms
    // with ~1–2.5 MB RAM and ZERO full-frame plane clones.
    let w_usize = width as usize;
    let h_usize = height as usize;
    let target_rows = 131_072usize
        .checked_div(w_usize.saturating_mul(num_c.max(1)))
        .map_or(0, |r| r.clamp(64, 96));
    let (mini_h, mut mini_planes): (u32, Vec<Plane>) = if h_usize <= target_rows || w_usize == 0 {
        (height, Vec::new())
    } else {
        const BANDS: usize = 2;
        let band_h = (target_rows / BANDS).max(32).min(h_usize / 2);
        let total_rows = BANDS * band_h;
        let s0 = (h_usize / 4).min(h_usize.saturating_sub(band_h));
        let s1 = ((h_usize * 3) / 4)
            .saturating_sub(band_h / 2)
            .min(h_usize.saturating_sub(band_h));
        let starts = [s0, s1];
        let mut out: Vec<Plane> = Vec::with_capacity(num_c);
        for plane in planes {
            let mut buf = Vec::with_capacity(total_rows.saturating_mul(w_usize));
            for &sy in &starts {
                let from = sy.saturating_mul(w_usize);
                let to = (sy + band_h).saturating_mul(w_usize).min(plane.len());
                if let Some(slice) = plane.get(from..to) {
                    buf.extend_from_slice(slice);
                }
            }
            out.push(buf);
        }
        (u32::try_from(total_rows).unwrap_or(height), out)
    };
    let use_source_direct = mini_planes.is_empty();
    let learn_stride: u32 = if use_source_direct {
        effective_cheap_stride(131_072, 4, width, height, num_c)
    } else {
        1
    };

    let gcd_step = exact_planes_gcd(planes).filter(|&g| g > 1);

    // Choose RCT on the tiny mini-bands (< 0.8 ms, ~2 MB scratch).
    let chosen_rct_type: Option<u32> = if let Some(_g) = gcd_step {
        if rct && num_c >= 3 {
            if use_source_direct {
                mini_planes = planes.to_vec();
            }
            modular::apply_rct_type(&mut mini_planes, modular::RCT_TYPE_SUBTRACT_GREEN)?;
            Some(modular::RCT_TYPE_SUBTRACT_GREEN)
        } else {
            None
        }
    } else if rct && num_c >= 3 {
        if use_source_direct {
            mini_planes = planes.to_vec();
        }
        let mut best_rt = modular::RCT_TYPE_YCOCG;
        let mut best_cost = f64::INFINITY;
        let mut best_planes: Option<Vec<Plane>> = None;
        for &rt in RCTS_FINE {
            let mut cand = mini_planes.clone();
            if rt != 0 {
                modular::apply_rct_type(&mut cand, rt)?;
            }
            let cost = quick_gradient_entropy(width, mini_h, &cand, 1);
            if cost < best_cost {
                best_cost = cost;
                best_rt = rt;
                best_planes = Some(cand);
            }
        }
        if let Some(bp) = best_planes {
            mini_planes = bp;
        }
        (best_rt != 0).then_some(best_rt)
    } else {
        None
    };

    let learn_view: &[Plane] = if mini_planes.is_empty() {
        planes
    } else {
        &mini_planes
    };

    let smooth_plane = quick_gradient_entropy(width, mini_h, learn_view, 1) < 1.25;
    let adaptive_max_leaves = if smooth_plane { 12 } else { 36 };
    let adaptive_max_depth = if smooth_plane { 5 } else { 7 };

    let learn_budget = ModularSearchBudget {
        predictors: if gcd_step.is_some() {
            ADAPTIVE_GCD_PREDS
        } else {
            ADAPTIVE_PREDS
        },
        split_properties: if gcd_step.is_some() {
            ADAPTIVE_GCD_PROPS
        } else {
            SPLIT_PROPERTIES
        },
        split_thresholds: THRESH_FINE,
        max_tree_depth: adaptive_max_depth,
        max_tree_leaves: adaptive_max_leaves,
        deep_search_sample_cap: u64::MAX,
        refine_leaves: true,
        try_palette: false,
        try_squeeze: false,
        cheap_row_stride: learn_stride,
        cheap_sample_budget: u64::MAX,
        weighted_challenger: false,
        rct_candidates: RCTS_SINGLE_YCOCG,
        try_gcd_multiplier: false,
        max_palette_colours: 0,
        sort_palette: false,
        tune_wp: false,
        fast_lz77: false,
    };

    let mut tree = learn_ma_tree_fast(
        width,
        mini_h,
        learn_view,
        &learn_budget,
        adaptive_max_depth,
        adaptive_max_leaves,
        learn_stride,
        workers,
    )?;

    if gcd_step.is_none() && !smooth_plane && tree.uses_weighted_state() {
        // Tune `WpHeader` on the compact mini-band (for direct 1-ch frames
        // taller than 96 rows, tune on a center 64-row slice to keep < 3 ms).
        let (wp_h, wp_shared): (u32, Vec<modular::SharedPlane>) = if !mini_planes.is_empty()
            || h_usize <= 96
            || w_usize == 0
        {
            (
                mini_h,
                learn_view
                    .iter()
                    .map(|p| std::sync::Arc::<[i32]>::from(p.as_slice()))
                    .collect(),
            )
        } else {
            let crop_h = 64usize.min(h_usize);
            let sy = (h_usize.saturating_sub(crop_h)) / 2;
            let from = sy.saturating_mul(w_usize);
            let to = (sy + crop_h).saturating_mul(w_usize);
            (
                u32::try_from(crop_h).unwrap_or(mini_h),
                learn_view
                    .iter()
                    .map(|p| std::sync::Arc::<[i32]>::from(p.get(from..to).unwrap_or(p.as_slice())))
                    .collect(),
            )
        };
        tree = tune_wp_header(width, wp_h, &wp_shared, tree, workers)?;
    }

    if let Some(g) = gcd_step
        && let Ok(scaled) = tree.with_lattice_multipliers(0, g)
    {
        tree = scaled;
    }

    validate_with_rct_type(
        LosslessPlan {
            group_size_shift: branch_b_shift,
            rct: chosen_rct_type.is_some(),
            palette: None,
            squeeze: false,
            tree,
        },
        chosen_rct_type.unwrap_or(modular::RCT_TYPE_YCOCG),
    )
}

/// Builds a universal single/multi-section Palette MA tree separating `meta`
/// (`stream_index == 0 && local_channel == 0`) from `index` (`stream_index > 0`
/// or `local_channel > 0`), choosing the best index predictor cheaply on `fwd.index`.
fn build_palette_ma_tree(fwd: &PaletteForward) -> MaTree {
    let stride = usize::try_from(fwd.width).unwrap_or(0);
    let rows = modular::sampled_rows(fwd.height, 4);
    let at = |x: u32, y: u32| -> i64 {
        fwd.index
            .get(
                (y as usize)
                    .saturating_mul(stride)
                    .saturating_add(x as usize),
            )
            .map_or(0, |&v| i64::from(v))
    };
    let mut best_idx_pred = Predictor::Zero;
    let mut best_bits = f64::INFINITY;
    // For compact palettes (`<= 512` entries, including all routed text/UI
    // candidates), `Predictor::Zero` preserves exact 2D LZ77 glyph/motif
    // copies across scanlines instead of breaking them on neighboring pixels.
    let candidates: &[Predictor] = if fwd.params.nb_colours <= 512 {
        &[Predictor::Zero]
    } else {
        &[Predictor::Zero, Predictor::Select, Predictor::West]
    };
    for &pred in candidates {
        let mut bins = [0u64; 32];
        let mut extra = 0.0f64;
        let mut total = 0u64;
        for &y in &rows {
            for x in 0..fwd.width {
                let p = modular::predict_at(&at, x, y, fwd.width, pred);
                let res = i32::try_from(at(x, y) - p).unwrap_or(0);
                let (tb, eb) = token_bin_and_extra(crate::entropy::pack_signed(res));
                if let Some(slot) = bins.get_mut(tb as usize) {
                    *slot += 1;
                }
                extra += f64::from(eb);
                total += 1;
            }
        }
        let bits = shannon_bins_bits(&bins, total) + extra;
        if bits < best_bits {
            best_bits = bits;
            best_idx_pred = pred;
        }
    }
    if fwd.params.nb_colours <= 8 && best_idx_pred == Predictor::Zero {
        return MaTree::single_leaf(Predictor::Zero);
    }
    let meta_pred = if fwd.params.nb_colours <= 4 {
        Predictor::Zero
    } else {
        Predictor::West
    };
    let idx_leaf = || {
        Box::new(modular::MaNode::Leaf {
            predictor: best_idx_pred,
            offset: 0,
            multiplier: 1,
            ctx_id: 0,
        })
    };
    MaTree::from_root(modular::MaNode::Decision {
        property: 1, // stream_index > 0 -> PassGroup index channel
        value: 0,
        left: idx_leaf(),
        right: Box::new(modular::MaNode::Decision {
            property: 0, // local_channel > 0 -> single-section GlobalModular index channel
            value: 0,
            left: idx_leaf(),
            right: Box::new(modular::MaNode::Leaf {
                predictor: meta_pred,
                offset: 0,
                multiplier: 1,
                ctx_id: 0,
            }),
        }),
    })
}

/// How residual candidates are priced (Stage-C exact finalist pricing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PriceTier {
    /// Full residual ANS write path (count-only BitWriter).
    Exact { workers: usize },
}

// Both tiers carry the request's worker budget. The prices they compute are
// integer sums over independent channels or sections, reduced in order, so
// the worker count cannot change a price, a planning decision or a byte
// (Contract A); it only decides how much of the planner's scanning runs on
// the encode's threads.

/// Multiplicity counters for one [`plan_for`] call (Opt-M + Phase-0 diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PlanMultiplicity {
    /// Exact residual stream prices (finalists + palette/squeeze trials).
    pub exact_residual_prices: u32,
    /// Cheap ranking scores during tree search.
    pub cheap_scores: u32,
    /// Full residual-field scans (cheap + exact combined).
    pub residual_scans: u32,
    /// Approximate bytes deep-cloned when building modular sources (planes × 4).
    pub plane_clone_bytes: u64,
    /// Wall time spent building the complete local-tree section candidate.
    pub local_section_ns: u64,
    /// Wall time spent collecting residuals and building shared global tables.
    pub global_model_ns: u64,
    /// Wall time spent building global-tree sections after the model exists.
    pub global_section_ns: u64,
    /// Serialized section payload bytes in the local-tree candidate.
    pub local_payload_bytes: u64,
    /// Serialized section payload bytes in the global-tree candidate.
    pub global_payload_bytes: u64,
}

impl PlanMultiplicity {
    /// One-line summary for CLI diagnostics.
    #[must_use]
    pub fn summary_line(self) -> String {
        format!(
            "cheap_scores={} exact_prices={} residual_scans={} plane_clone_bytes={} \
             local_section_ms={:.1} global_model_ms={:.1} global_section_ms={:.1} \
             local_payload_bytes={} global_payload_bytes={}",
            self.cheap_scores,
            self.exact_residual_prices,
            self.residual_scans,
            self.plane_clone_bytes,
            ns_ms(self.local_section_ns),
            ns_ms(self.global_model_ns),
            ns_ms(self.global_section_ns),
            self.local_payload_bytes,
            self.global_payload_bytes,
        )
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "diagnostic nanosecond timings are approximate wall measurements"
)]
fn ns_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

std::thread_local! {
    static PLAN_DIAGNOSTICS_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_PLAN_MULTIPLICITY: std::cell::Cell<PlanMultiplicity> =
        const { std::cell::Cell::new(PlanMultiplicity {
            exact_residual_prices: 0,
            cheap_scores: 0,
            residual_scans: 0,
            plane_clone_bytes: 0,
            local_section_ns: 0,
            global_model_ns: 0,
            global_section_ns: 0,
            local_payload_bytes: 0,
            global_payload_bytes: 0,
        }) };
}

/// Enables or disables modular planning diagnostics on the current thread.
///
/// The normal encoder leaves this off. `jpxl bench --diag` enables it around
/// its warm-up and timed iterations so production planning does not pay for
/// counter updates nobody reads.
pub fn set_plan_diagnostics_enabled(enabled: bool) {
    PLAN_DIAGNOSTICS_ENABLED.with(|cell| cell.set(enabled));
}

#[inline]
pub(crate) fn plan_diagnostics_enabled() -> bool {
    PLAN_DIAGNOSTICS_ENABLED.with(std::cell::Cell::get)
}

/// Multiplicity counters from the most recent [`plan_for`] on this thread.
#[must_use]
pub fn last_plan_multiplicity() -> PlanMultiplicity {
    LAST_PLAN_MULTIPLICITY.with(std::cell::Cell::get)
}

fn reset_multiplicity() {
    LAST_PLAN_MULTIPLICITY.with(|c| {
        c.set(PlanMultiplicity::default());
    });
}

fn bump_exact() {
    if !plan_diagnostics_enabled() {
        return;
    }
    LAST_PLAN_MULTIPLICITY.with(|c| {
        let mut m = c.get();
        m.exact_residual_prices = m.exact_residual_prices.saturating_add(1);
        m.residual_scans = m.residual_scans.saturating_add(1);
        c.set(m);
    });
}

/// Records plane deep-clone traffic from modular source construction (Phase-0).
pub(crate) fn note_plane_clone_bytes(bytes: u64) {
    if !plan_diagnostics_enabled() {
        return;
    }
    LAST_PLAN_MULTIPLICITY.with(|c| {
        let mut m = c.get();
        m.plane_clone_bytes = m.plane_clone_bytes.saturating_add(bytes);
        c.set(m);
    });
}

/// Records the two complete multi-section candidates that exact adoption
/// compares. Timings are wall nanoseconds; the global section time excludes
/// the separately recorded shared-model build.
pub(crate) fn note_section_candidates(
    local_ns: u64,
    global_ns: u64,
    local_bytes: usize,
    global_bytes: usize,
) {
    if !plan_diagnostics_enabled() {
        return;
    }
    LAST_PLAN_MULTIPLICITY.with(|c| {
        let mut m = c.get();
        m.local_section_ns = local_ns;
        m.global_section_ns = global_ns.saturating_sub(m.global_model_ns);
        m.local_payload_bytes = u64::try_from(local_bytes).unwrap_or(u64::MAX);
        m.global_payload_bytes = u64::try_from(global_bytes).unwrap_or(u64::MAX);
        c.set(m);
    });
}

/// Records the serial residual collection and shared-table build within the
/// global-tree candidate.
pub(crate) fn note_global_model_time(ns: u64) {
    if !plan_diagnostics_enabled() {
        return;
    }
    LAST_PLAN_MULTIPLICITY.with(|c| {
        let mut m = c.get();
        m.global_model_ns = ns;
        c.set(m);
    });
}

fn bump_cheap() {
    if !plan_diagnostics_enabled() {
        return;
    }
    LAST_PLAN_MULTIPLICITY.with(|c| {
        let mut m = c.get();
        m.cheap_scores = m.cheap_scores.saturating_add(1);
        m.residual_scans = m.residual_scans.saturating_add(1);
        c.set(m);
    });
}

#[cfg(test)]
fn total_cost_shared(
    width: u32,
    height: u32,
    planes: &[modular::SharedPlane],
    tree: &MaTree,
    group_size_shift: u32,
    tier: PriceTier,
) -> Result<u64> {
    let source =
        modular::ModularSource::direct_shared(width, height, planes, false, tree.clone(), false);
    total_cost_source(&source, group_size_shift, tier)
}

fn total_cost_source(
    source: &modular::ModularSource,
    group_size_shift: u32,
    tier: PriceTier,
) -> Result<u64> {
    let residual = residual_stream_cost_source(source, group_size_shift, tier)?;
    let tree_bits = modular::ma_tree_bit_cost(&source.tree)?;
    // Phase 4C: multi-section emission pays the MA tree once at G.1.3; the
    // single-section path also pays it once. Search must not charge tree ×
    // group count or it over-prices every multi-group frame.
    let _ = crate::frame::Geometry::new(source.width, source.height, group_size_shift)?;
    Ok(residual.saturating_add(tree_bits))
}

/// Residual-section bit cost under the chosen tier.
fn residual_stream_cost_source(
    source: &modular::ModularSource,
    group_size_shift: u32,
    tier: PriceTier,
) -> Result<u64> {
    match tier {
        PriceTier::Exact { workers } => {
            bump_exact();
            exact_residual_bits(source, group_size_shift, workers)
        }
    }
}

/// The level-7 (default) cheap-tier row stride: every 4th row (plus the last),
/// so the topology search costs roughly a quarter of a full-plane scan. The
/// effort budget varies this (efforts 1-2 use `8`, effort 9 uses `1` = every
/// row); `ModularSearchBudget::for_effort` reads this for the default level, so
/// it is compiled in every configuration.
const SAMPLED_GATHER_ROW_STRIDE: u32 = 4;

/// Phase 4B additive scorer: rows a strided subset instead of a full plane
/// scan, serially. Test-only, so decision-preservation tests can compare it
/// against [`cheap_residual_bits`] directly; the search path calls
/// [`modular::estimate_residual_bits_sampled_with`] through
/// [`residual_stream_cost_source`]'s feature-gated dispatch, which differs
/// only in running a Weighted fallback on the planner's workers.
///
/// See jpegxl-rs.work.arch-phase4b-sampled-gather-scoped.
#[cfg(test)]
fn sampled_cheap_residual_bits(source: &modular::ModularSource, row_stride: u32) -> Result<u64> {
    modular::estimate_residual_bits_sampled(source, row_stride)
}

/// Stage-B estimate: one residual collect + hybrid Shannon cost (no ANS emit).
///
/// Always compiled when the Phase 4B feature is off (the default search
/// path); also compiled under `test` (feature on or off) so decision-
/// preservation tests can compare it against
/// [`sampled_cheap_residual_bits`] directly.
#[cfg(any(not(feature = "phase4b-sampled-gather"), test))]
fn cheap_residual_bits(
    source: &modular::ModularSource,
    group_size_shift: u32,
    workers: usize,
) -> Result<u64> {
    let geometry = crate::frame::Geometry::new(source.width, source.height, group_size_shift)?;
    if geometry.is_single_section() {
        return modular::estimate_residual_bits_full_with(source, workers);
    }
    // Multi-section: estimate full-frame residuals once (ranking quality), not
    // per-group exact streams. Finalist Exact re-prices with the real layout.
    modular::estimate_residual_bits_full_with(source, workers)
}

/// Stage-C exact residual ANS cost (count-only writer; no payload retain).
///
/// Each section's payload is written independently, so the sections are
/// priced on up to `workers` threads and summed in section order; the total
/// is an integer sum (saturating sums of non-negative terms equal
/// `min(sum, MAX)` in any order) and the first error in section order is
/// the one returned, so the price is the serial price.
fn exact_residual_bits(
    source: &modular::ModularSource,
    group_size_shift: u32,
    workers: usize,
) -> Result<u64> {
    use jpxl_bitstream::BitWriter;

    let geometry = crate::frame::Geometry::new(source.width, source.height, group_size_shift)?;
    if geometry.is_single_section() {
        let mut w = BitWriter::counting();
        modular::write_residual_payload_full(&mut w, source)?;
        return Ok(w.bit_len());
    }
    modular::exact_multi_section_residual_bits(source, &geometry, workers)
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::cast_possible_truncation)]
mod tests {
    use super::*;
    use crate::modular::try_exact_palette;

    #[test]
    fn disabled_plan_diagnostics_do_not_accumulate() {
        set_plan_diagnostics_enabled(false);
        reset_multiplicity();
        bump_exact();
        bump_cheap();
        note_plane_clone_bytes(4096);
        assert_eq!(last_plan_multiplicity(), PlanMultiplicity::default());
    }
    use crate::EncodeOptions;

    /// Phase 4B decision-preservation regret harness (echoes S8 Phase C's
    /// independent-second-walk pattern from `regret.rs`): for a handful of
    /// representative planes, compares the predictor the sampled scorer
    /// ([`sampled_cheap_residual_bits`]) would pick against the one the
    /// full-scan baseline ([`cheap_residual_bits`]) picks, at Phase 4B's
    /// production row stride. When they disagree, the sampled winner's
    /// EXACT price (the real safety net -- see [`PriceTier::Exact`]) must
    /// not exceed the baseline winner's exact price by more than a small,
    /// explicit tolerance. Runs regardless of the `phase4b-sampled-gather`
    /// feature (both scorers are always compiled under `test`, see their
    /// `#[cfg]`s) so this regresses even when the search path isn't wired.
    #[test]
    fn sampled_gather_regret_stays_within_tolerance_of_full_scan() {
        const REGRET_TOLERANCE: f64 = 0.02; // 2% of the baseline's exact price.

        let width = 96u32;
        let height = 96u32;
        let planes: Vec<Plane> = vec![
            // Smooth ramp: predictors should agree trivially.
            (0..height)
                .flat_map(|y| (0..width).map(move |x| (x + y) as i32))
                .collect(),
            // Higher-frequency texture: closer to where sampling could miss
            // structure a full scan would catch.
            (0..height)
                .flat_map(|y| (0..width).map(move |x| ((x * 7 + y * 13) % 251) as i32))
                .collect(),
            // Sparse edges on a flat field: a case where most sampled rows
            // are uninformative and the edge rows matter disproportionately.
            (0..height)
                .flat_map(|y| (0..width).map(move |x| if (x + y) % 17 == 0 { 200 } else { 20 }))
                .collect(),
        ];

        for plane in planes {
            let shared: modular::SharedPlane = std::sync::Arc::from(plane.as_slice());

            let mut baseline_best: Option<(u64, Predictor)> = None;
            let mut sampled_best: Option<(u64, Predictor)> = None;
            for &predictor in PREDICTOR_CANDIDATES {
                let tree = MaTree::single_leaf(predictor);
                let source = modular::ModularSource::direct_shared(
                    width,
                    height,
                    std::slice::from_ref(&shared),
                    false,
                    tree,
                    false,
                );
                let full_cost =
                    cheap_residual_bits(&source, DEFAULT_GROUP_SIZE_SHIFT, 1).expect("full cost");
                let sampled_cost = sampled_cheap_residual_bits(&source, SAMPLED_GATHER_ROW_STRIDE)
                    .expect("sampled cost");
                if baseline_best.as_ref().is_none_or(|(c, _)| full_cost < *c) {
                    baseline_best = Some((full_cost, predictor));
                }
                if sampled_best.as_ref().is_none_or(|(c, _)| sampled_cost < *c) {
                    sampled_best = Some((sampled_cost, predictor));
                }
            }
            let (_, baseline_predictor) = baseline_best.expect("candidates non-empty");
            let (_, sampled_predictor) = sampled_best.expect("candidates non-empty");

            let exact_price_of = |predictor: Predictor| -> u64 {
                let tree = MaTree::single_leaf(predictor);
                let source = modular::ModularSource::direct_shared(
                    width,
                    height,
                    std::slice::from_ref(&shared),
                    false,
                    tree,
                    false,
                );
                total_cost_source(
                    &source,
                    DEFAULT_GROUP_SIZE_SHIFT,
                    PriceTier::Exact { workers: 1 },
                )
                .expect("exact price")
            };

            let baseline_exact = exact_price_of(baseline_predictor);
            let sampled_exact = exact_price_of(sampled_predictor);
            if sampled_predictor != baseline_predictor {
                let regret = sampled_exact.saturating_sub(baseline_exact) as f64;
                let bound = baseline_exact as f64 * REGRET_TOLERANCE;
                assert!(
                    regret <= bound,
                    "sampled scorer picked {sampled_predictor:?} (exact {sampled_exact}) over \
                     baseline's {baseline_predictor:?} (exact {baseline_exact}); regret {regret} \
                     exceeds {REGRET_TOLERANCE:.0}% tolerance ({bound})"
                );
            }
        }
    }

    /// Edge case the "always include the last row" rule in
    /// [`modular::estimate_residual_bits_sampled`]'s row selection exists
    /// for: a frame shorter than the sample stride must not panic or starve
    /// the estimate down to zero rows.
    #[test]
    fn sampled_gather_handles_frames_shorter_than_the_row_stride() {
        let width = 5u32;
        let height = 3u32; // < SAMPLED_GATHER_ROW_STRIDE (4).
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x + y * 2) as i32))
            .collect();
        let shared: modular::SharedPlane = std::sync::Arc::from(plane.as_slice());
        let tree = MaTree::single_leaf(Predictor::Gradient);
        let source = modular::ModularSource::direct_shared(
            width,
            height,
            std::slice::from_ref(&shared),
            false,
            tree,
            false,
        );
        let cost = sampled_cheap_residual_bits(&source, SAMPLED_GATHER_ROW_STRIDE)
            .expect("sampled cost on a tiny frame");
        assert!(cost > 0, "a non-empty frame must not cost zero bits");
    }

    /// The short-circuit in [`plan_for`] claims that for a budget where
    /// [`ModularSearchBudget::search_is_a_foregone_conclusion`] holds, running
    /// the search would land on the same plan. Prove it rather than argue it:
    /// run both paths on the same input and compare the plans field for field.
    ///
    /// Covers both `rct` polarities and both channel counts that matter (one
    /// plane, and the three-plane case where the skipped work includes the RCT
    /// scoring copy), on content with enough structure that a search which
    /// *could* move the answer would.
    #[test]
    fn degenerate_budget_plans_what_the_full_search_would_have() {
        let width = 37u32; // Deliberately not a multiple of any stride.
        let height = 29u32;
        let planes: Vec<Plane> = (0..3)
            .map(|c: i32| {
                (0..height)
                    .flat_map(|y| {
                        (0..width).map(move |x| {
                            // Structured but not flat: gradient, a diagonal
                            // edge, and a per-channel offset, so the split
                            // properties see real variation.
                            let base = (x as i32) * 3 + (y as i32) * 5;
                            let edge = if x as i32 > y as i32 { 90 } else { 0 };
                            (base + edge + c * 17) & 0xff
                        })
                    })
                    .collect()
            })
            .collect();

        for level in 1..=9u8 {
            let effort = Effort::new(level).expect("level in range");
            let budget = ModularSearchBudget::for_effort(effort);
            if !budget.search_is_a_foregone_conclusion() {
                continue;
            }
            for rct in [false, true] {
                for channels in [1usize, 3] {
                    let subset = &planes[..channels];
                    let options = EncodeOptions {
                        effort,
                        ..EncodeOptions::default()
                    };
                    let group_size_shift =
                        options.group_size_shift.unwrap_or(DEFAULT_GROUP_SIZE_SHIFT);

                    let short = plan_for(width, height, subset, rct, &options)
                        .expect("short-circuited plan");
                    let (full, _) = plan_by_full_search(
                        width,
                        height,
                        subset,
                        rct,
                        budget,
                        group_size_shift,
                        crate::EncodeResources::serial(),
                        false,
                        FullSearchProbe::ForegoneBudget,
                    )
                    .expect("full-search plan");

                    let (s, f) = (short.plan(), full.plan());
                    let where_ = format!("effort {level}, rct {rct}, {channels} channel(s)");
                    assert_eq!(s.group_size_shift, f.group_size_shift, "{where_}");
                    assert_eq!(s.rct, f.rct, "{where_}");
                    assert_eq!(s.squeeze, f.squeeze, "{where_}");
                    assert_eq!(s.palette.is_some(), f.palette.is_some(), "{where_}");
                    assert_eq!(
                        s.tree.leaf_predictors(),
                        f.tree.leaf_predictors(),
                        "{where_}"
                    );
                    assert_eq!(s.tree.num_contexts(), f.tree.num_contexts(), "{where_}");
                    assert_eq!(s.tree.depth(), f.tree.depth(), "{where_}");
                }
            }
        }
    }

    /// The short-circuit is only worth its risk if it is actually reached by
    /// the lean effort 1 (`Effort::MIN`). If a future budget edit makes level 1
    /// non-degenerate, this fails loudly rather than silently restoring the two
    /// 144 MB plane copies.
    #[test]
    fn the_default_effort_reaches_the_short_circuit() {
        assert!(
            ModularSearchBudget::for_effort(Effort::MIN).search_is_a_foregone_conclusion(),
            "Effort::MIN (level 1) must skip the search it cannot use"
        );
        assert!(
            !ModularSearchBudget::for_effort(Effort::new(7).expect("7"))
                .search_is_a_foregone_conclusion(),
            "the density anchor must still run the full search"
        );
    }

    #[test]
    fn plan_for_returns_a_validated_tree() {
        // Smooth ramp: predictor search + optional splits must not panic.
        let width = 32u32;
        let height = 32u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x + y) as i32))
            .collect();
        let plan =
            plan_for(width, height, &[plane], false, &EncodeOptions::default()).expect("plan");
        assert!(plan.plan().tree.num_contexts() >= 1);
        assert!(plan.plan().tree.num_contexts() <= MAX_TREE_LEAVES);
        assert!(plan.plan().tree.depth() <= MAX_TREE_DEPTH);
    }

    /// Opt-M: exact residual prices only for finalists (MA winner + optional
    /// palette/squeeze), not for every property×threshold trial.
    #[test]
    fn plan_for_prices_exact_only_on_finalists() {
        set_plan_diagnostics_enabled(true);
        let width = 48u32;
        let height = 48u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 3 + y * 5) % 200) as i32))
            .collect();
        let _ = plan_for(width, height, &[plane], false, &full_search_options()).expect("plan");
        let m = last_plan_multiplicity();
        assert!(
            m.cheap_scores >= 6,
            "predictor search alone should cheap-score every candidate: {m:?}"
        );
        // At most: 1 MA exact + 1 palette + 1 squeeze.
        assert!(
            m.exact_residual_prices <= 3,
            "exact residual prices must stay on finalists only: {m:?}"
        );
        assert!(
            m.exact_residual_prices >= 1,
            "the MA winner must be exact-priced: {m:?}"
        );
        set_plan_diagnostics_enabled(false);
        assert!(
            m.cheap_scores > m.exact_residual_prices * 5,
            "cheap ranking should dominate exact finalist prices: {m:?}"
        );
    }

    #[test]
    fn exact_finalist_pricing_sees_residual_lz77() {
        // Phase 4D: Exact-tier sources must use allow_lz77=true so ranking
        // matches emission. On a multi-value repeating residual pattern the
        // LZ77 stream is strictly shorter than plain ANS (constant zeros are
        // near-free under plain ANS and do not adopt LZ77). Pricing with
        // allow_lz77=false would over-estimate that finalist.
        use jpxl_bitstream::BitWriter;
        let width = 32u32;
        let height = 40u32;
        // Zero predictor ⇒ residual == sample. Period-32 values repeated for
        // 40 rows match residual_lz77_beats_plain_on_a_repeating_multi_value_pattern.
        let plane: Plane = (0..height)
            .flat_map(|_| (0..width).map(|x| x as i32))
            .collect();
        let tree = MaTree::single_leaf(Predictor::Zero);
        let with = modular::ModularSource::direct(
            width,
            height,
            std::slice::from_ref(&plane),
            false,
            tree.clone(),
            true,
        );
        let without = modular::ModularSource::direct(width, height, &[plane], false, tree, false);
        let mut w_lz = BitWriter::counting();
        modular::write_residual_payload_full(&mut w_lz, &with).expect("lz");
        let mut w_plain = BitWriter::counting();
        modular::write_residual_payload_full(&mut w_plain, &without).expect("plain");
        assert!(
            w_lz.bit_len() < w_plain.bit_len(),
            "allow_lz77=true must price a repeating residual cheaper than plain: {} vs {}",
            w_lz.bit_len(),
            w_plain.bit_len()
        );
    }

    #[test]
    fn plan_for_adopts_palette_on_scattered_few_colours() {
        // Few unique levels with NO exploitable structure between
        // neighbours -> every predictor loses, including Phase 4A's
        // Weighted, AND the index sequence has no runs an LZ77 pass could
        // exploit either. Phase 4D prices Exact finalists with allow_lz77
        // (matching emission); a weaker scatter than a full avalanche hash
        // left enough residual periodicity for LZ77 to distort ranking in
        // older fixtures. A murmur3-style finalizer avalanches (x, y) well
        // enough that neither prediction nor LZ77 can find structure, so
        // exact-price palette should still win cleanly.
        let width = 48u32;
        let height = 48u32;
        let levels = [10i32, 80, 160, 240];
        let plane: Plane = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let mut h = u64::from(x) ^ (u64::from(y) << 32);
                    h ^= h >> 33;
                    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
                    h ^= h >> 33;
                    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
                    h ^= h >> 33;
                    levels[(h % 4) as usize]
                })
            })
            .collect();
        let plan = plan_for(width, height, &[plane], false, &full_search_options()).expect("plan");
        assert!(
            plan.plan().palette.is_some(),
            "scattered few-colour gray should adopt an exact palette"
        );
        assert_eq!(
            plan.plan().palette.as_ref().map(|p| p.params.nb_colours),
            Some(4)
        );
    }

    #[test]
    fn multi_section_palette_roundtrips_through_jpxl_decode() {
        use jpxl_core::limits::Limits;

        // group_dim = 128 with group_size_shift 0 → 200×200 is multi-section.
        let width = 200u32;
        let height = 200u32;
        let levels = [0i32, 80, 160];
        let plane: Plane = (0..height)
            .flat_map(|y| {
                (0..width)
                    .map(move |x| levels[((x.wrapping_mul(5) + y.wrapping_mul(3)) % 3) as usize])
            })
            .collect();
        let fwd = try_exact_palette(width, height, std::slice::from_ref(&plane), 0, 1)
            .expect("ok")
            .expect("palette");
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");
        let forced = validate(LosslessPlan {
            group_size_shift: 0,
            rct: false,
            palette: Some(fwd),
            squeeze: false,
            tree: MaTree::single_leaf(Predictor::Zero),
        })
        .expect("validate");
        let bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &forced).expect("encode");
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        let got = &decoded.planes.first().expect("plane").samples;
        assert_eq!(got.len(), plane.len());
        for (i, (&a, &b)) in got.iter().zip(plane.iter()).enumerate() {
            assert_eq!(a, b, "sample {i}");
        }
    }

    #[test]
    fn multi_section_squeeze_roundtrips_through_jpxl_decode() {
        use jpxl_core::limits::Limits;

        let width = 300u32;
        let height = 200u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x + 2 * y) % 180) as i32))
            .collect();
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");
        let forced = validate(LosslessPlan {
            group_size_shift: 0, // group_dim 128
            rct: false,
            palette: None,
            squeeze: true,
            tree: MaTree::single_leaf(Predictor::Gradient),
        })
        .expect("validate");
        let bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &forced).expect("encode");
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        let got = &decoded.planes.first().expect("plane").samples;
        assert_eq!(got.len(), plane.len());
        for (i, (&a, &b)) in got.iter().zip(plane.iter()).enumerate() {
            assert_eq!(a, b, "sample {i}");
        }
    }

    #[test]
    fn forced_squeeze_roundtrips_through_jpxl_decode() {
        use jpxl_core::limits::Limits;

        // Large enough that default squeeze runs (w,h > 8).
        let width = 32u32;
        let height = 24u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x + 3 * y) % 200) as i32))
            .collect();
        assert!(squeeze::default_would_run(width, height, 1));
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");
        let forced = validate(LosslessPlan {
            group_size_shift: DEFAULT_GROUP_SIZE_SHIFT,
            rct: false,
            palette: None,
            squeeze: true,
            tree: MaTree::single_leaf(Predictor::Gradient),
        })
        .expect("validate");
        let bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &forced).expect("encode");
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        let got = &decoded.planes.first().expect("plane").samples;
        assert_eq!(got.len(), plane.len());
        for (i, (&a, &b)) in got.iter().zip(plane.iter()).enumerate() {
            assert_eq!(a, b, "sample {i}");
        }
    }

    #[test]
    fn forced_palette_roundtrips_through_jpxl_decode() {
        use jpxl_core::limits::Limits;

        let width = 32u32;
        let height = 24u32;
        let levels = [0i32, 100, 200];
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| levels[((x + y) % 3) as usize]))
            .collect();
        let fwd = try_exact_palette(width, height, std::slice::from_ref(&plane), 0, 1)
            .expect("ok")
            .expect("palette");
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");
        let forced = validate(LosslessPlan {
            group_size_shift: DEFAULT_GROUP_SIZE_SHIFT,
            rct: false,
            palette: Some(fwd),
            squeeze: false,
            tree: MaTree::single_leaf(Predictor::Zero),
        })
        .expect("validate");
        let bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &forced).expect("encode");
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        let got = &decoded.planes.first().expect("plane").samples;
        assert_eq!(got.len(), plane.len());
        for (i, (&a, &b)) in got.iter().zip(plane.iter()).enumerate() {
            assert_eq!(a, b, "sample {i}");
        }
    }

    /// Phase 4A correctness gate, part 1 (jpegxl-rs.work.arch-phase4a-
    /// weighted-predictor-scoped): a forced single-leaf Weighted tree
    /// round-trips through jpxl-decode. See
    /// `tests/oracle.rs::djxl_decodes_a_forced_weighted_stream_to_the_
    /// source_samples` for the independent-decoder half of this gate (this
    /// crate and jpxl-decode share `jpxl_core::modular_weighted`, so a
    /// round trip against jpxl-decode alone cannot distinguish "correct"
    /// from "the same shared bug on both sides" -- djxl can).
    #[test]
    fn forced_weighted_predictor_roundtrips_through_jpxl_decode() {
        use jpxl_core::limits::Limits;

        let width = 40u32;
        let height = 37u32; // odd height: exercises advance_row on a ragged end.
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 5 + y * 11) % 200) as i32))
            .collect();
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");
        let forced = validate(LosslessPlan {
            group_size_shift: DEFAULT_GROUP_SIZE_SHIFT,
            rct: false,
            palette: None,
            squeeze: false,
            tree: MaTree::single_leaf(Predictor::Weighted),
        })
        .expect("validate");
        let bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &forced).expect("encode");
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        let got = &decoded.planes.first().expect("plane").samples;
        assert_eq!(got.len(), plane.len());
        for (i, (&a, &b)) in got.iter().zip(plane.iter()).enumerate() {
            assert_eq!(a, b, "sample {i}");
        }
    }

    /// Phase 4A correctness gate, part 2: a forced MIXED tree (Weighted on
    /// one leaf, Gradient on the other) round-trips. This is the case
    /// H.5.1's "invoked for every sample regardless of which leaf it
    /// selects" rule is actually about -- a single-leaf-only test can't
    /// exercise the error state advancing on samples a non-Weighted leaf
    /// produced.
    #[test]
    fn forced_mixed_weighted_tree_roundtrips_through_jpxl_decode() {
        use jpxl_core::limits::Limits;

        let width = 40u32;
        let height = 37u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 5 + y * 11) % 200) as i32))
            .collect();
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");
        let tree = MaTree::binary_split_preds(6, 100, Predictor::Weighted, Predictor::Gradient);
        let forced = validate(LosslessPlan {
            group_size_shift: DEFAULT_GROUP_SIZE_SHIFT,
            rct: false,
            palette: None,
            squeeze: false,
            tree,
        })
        .expect("validate");
        let bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &forced).expect("encode");
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        let got = &decoded.planes.first().expect("plane").samples;
        assert_eq!(got.len(), plane.len());
        for (i, (&a, &b)) in got.iter().zip(plane.iter()).enumerate() {
            assert_eq!(a, b, "sample {i}");
        }
    }

    /// Phase 4A correctness gate, part 3 -- the one novel architectural
    /// claim this sub-phase rests on: `WeightedState` resets at group
    /// boundaries, not the full channel, matching how every other
    /// predictor's H.3 edge substitution already treats a group rect as a
    /// self-contained scan region (`neighbours`'s `x > 0` / `y > 0` tests
    /// are rect-relative). A 300x200 image at `group_size_shift = 0`
    /// (group_dim 128) is multi-section -- more than one group per channel
    /// -- so this actually exercises `collect_plane_residuals_weighted`
    /// being invoked once per group with a fresh `WeightedState`, not just
    /// once for a whole single-section channel.
    #[test]
    fn multi_section_weighted_roundtrips_through_jpxl_decode() {
        use jpxl_core::limits::Limits;

        let width = 300u32;
        let height = 200u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 5 + y * 11) % 200) as i32))
            .collect();
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");
        let forced = validate(LosslessPlan {
            group_size_shift: 0, // group_dim 128 -> multi-section at 300x200
            rct: false,
            palette: None,
            squeeze: false,
            tree: MaTree::single_leaf(Predictor::Weighted),
        })
        .expect("validate");
        let bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &forced).expect("encode");
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        let got = &decoded.planes.first().expect("plane").samples;
        assert_eq!(got.len(), plane.len());
        for (i, (&a, &b)) in got.iter().zip(plane.iter()).enumerate() {
            assert_eq!(a, b, "sample {i}");
        }
    }

    /// Phase 4A's decision-preservation guarantee is structural, not a
    /// tolerance check like Phase 4B's: Weighted is a strictly ADDED
    /// candidate scored by the same exact final-price gate every other
    /// predictor goes through (`total_cost_source(..., PriceTier::Exact { workers: 1 })`,
    /// unconditional regardless of which tier's search proposed the
    /// finalist), so adding it can only ever match or beat what the
    /// pre-4A six-predictor search would have chosen -- never lose. This
    /// pins that down directly: plan_for's real total size for a
    /// Weighted-friendly pattern must be <= a forced six-predictor-only
    /// baseline's, not merely "close".
    #[test]
    fn plan_for_with_weighted_never_loses_to_the_pre_4a_six_predictor_search() {
        let width = 40u32;
        let height = 37u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x * 5 + y * 11) % 200) as i32))
            .collect();
        let image = crate::Image::new(width, height, 8, vec![plane.clone()]).expect("image");

        let plan = plan_for(
            width,
            height,
            std::slice::from_ref(&plane),
            false,
            &full_search_options(),
        )
        .expect("plan");
        let with_weighted =
            crate::encode_codestream_with_plan(&image, image.planes(), &plan).expect("encode");

        // The pre-4A baseline: best of the original six predictors only,
        // exact-priced the same way plan_for's own Stage C does.
        let shared: modular::SharedPlane = std::sync::Arc::from(plane.as_slice());
        let six_predictors = [
            Predictor::Zero,
            Predictor::West,
            Predictor::North,
            Predictor::AverageWestNorth,
            Predictor::Select,
            Predictor::Gradient,
        ];
        let mut best: Option<(u64, Predictor)> = None;
        for &predictor in &six_predictors {
            let tree = MaTree::single_leaf(predictor);
            let cost = total_cost_shared(
                width,
                height,
                std::slice::from_ref(&shared),
                &tree,
                DEFAULT_GROUP_SIZE_SHIFT,
                PriceTier::Exact { workers: 1 },
            )
            .expect("exact cost");
            if best.as_ref().is_none_or(|(c, _)| cost < *c) {
                best = Some((cost, predictor));
            }
        }
        let (_, baseline_predictor) = best.expect("six candidates");
        let baseline_plan = validate(LosslessPlan {
            group_size_shift: DEFAULT_GROUP_SIZE_SHIFT,
            rct: false,
            palette: None,
            squeeze: false,
            tree: MaTree::single_leaf(baseline_predictor),
        })
        .expect("validate");
        let baseline_bytes =
            crate::encode_codestream_with_plan(&image, image.planes(), &baseline_plan)
                .expect("encode");

        assert!(
            with_weighted.len() <= baseline_bytes.len(),
            "Weighted-enabled plan ({} bytes) must never exceed the six-predictor \
             baseline ({} bytes)",
            with_weighted.len(),
            baseline_bytes.len()
        );
    }

    // --- Effort ramp (speed/size dial) ---

    /// Level 7's levers are the pre-ramp search, field for field.
    ///
    /// This pins the *budget*, not the output. Level 7's bytes intentionally
    /// changed when the cheap tier stopped comparing a sampled residual
    /// estimate against an unscaled whole-frame tree cost; see
    /// [`ModularSearchBudget::for_effort`]. The default effort (1) is the one
    /// whose byte-identity the corpus fingerprint gate still proves, and it
    /// short-circuits this search entirely.
    #[test]
    fn effort_7_budget_is_the_pre_ramp_search() {
        let b = ModularSearchBudget::for_effort(Effort::new(7).expect("valid"));
        assert_eq!(b.predictors, PREDICTOR_CANDIDATES);
        assert_eq!(b.split_properties, SPLIT_PROPERTIES);
        assert_eq!(b.split_thresholds, SPLIT_THRESHOLDS);
        assert_eq!(b.max_tree_depth, MAX_TREE_DEPTH);
        assert_eq!(b.max_tree_leaves, MAX_TREE_LEAVES);
        assert_eq!(b.deep_search_sample_cap, DEEP_SEARCH_SAMPLE_CAP);
        assert!(b.refine_leaves && b.try_palette && b.try_squeeze);
        assert_eq!(b.cheap_row_stride, SAMPLED_GATHER_ROW_STRIDE);
        // The anchor must never acquire a finite sample budget: a bounded
        // cheap tier would re-rank candidates on a subset and could move the
        // emitted tree, which is exactly what this level exists not to do.
        assert_eq!(
            b.cheap_sample_budget,
            u64::MAX,
            "level 7 is the byte-identical density anchor; it must stay unbounded"
        );
    }

    /// The sample budget is a *bound*, not a replacement policy: whenever the
    /// frame already fits inside it, the derived stride must be exactly the
    /// effort's floor, so scoring is identical to the pre-budget search. This
    /// is what makes the plumbing step provably output-preserving.
    #[test]
    fn bounded_budget_is_a_noop_below_the_budget() {
        // Every shipped effort level, against a frame comfortably inside any
        // plausible budget.
        for level in 1..=9u8 {
            let b = ModularSearchBudget::for_effort(Effort::new(level).expect("level in range"));
            let stride =
                effective_cheap_stride(b.cheap_sample_budget, b.cheap_row_stride, 64, 64, 3);
            assert_eq!(
                stride, b.cheap_row_stride,
                "effort {level}: a sub-budget frame must score at the floor stride"
            );
        }

        // The boundary itself: exactly at the budget is still "fits".
        assert_eq!(effective_cheap_stride(3 * 100 * 100, 4, 100, 100, 3), 4);
        // One sample over, but the implied stride (2) is below the floor (4),
        // so the floor still wins — the budget can only ever *raise* it.
        assert_eq!(effective_cheap_stride(3 * 100 * 100 - 1, 4, 100, 100, 3), 4);
    }

    /// The other half of the contract: above the budget the stride rises so
    /// that scored samples stay bounded, and it rises with frame size rather
    /// than staying a fixed ratio. This is the property that lets the tree
    /// depth cap be retired.
    #[test]
    fn bounded_budget_raises_the_stride_with_frame_size() {
        let budget = 1u64 << 16; // 65,536 scored samples.
        let floor = 1u32;

        let small = effective_cheap_stride(budget, floor, 256, 256, 3);
        let large = effective_cheap_stride(budget, floor, 4000, 3000, 3);
        assert!(
            large > small,
            "a bigger frame must be scored more sparsely, not proportionally: {small} vs {large}"
        );

        // The bound actually holds, and — the point of the whole change — it
        // does NOT grow with frame size. Sampling is row-granular, so the
        // scored count can exceed the budget by at most the two partial rows
        // the ceiling and the always-included final row contribute; that slack
        // is a function of row cost, not of frame area.
        for (w, h) in [(256u32, 256u32), (2400, 1800), (4000, 3000)] {
            let stride = effective_cheap_stride(budget, floor, w, h, 3);
            let row_cost = u64::from(w) * 3;
            let rows = u64::from(h).div_ceil(u64::from(stride)) + 1;
            let scored = rows * row_cost;
            assert!(
                scored <= budget + 2 * row_cost,
                "{w}x{h}: scored {scored} samples against a {budget} budget \
                 (stride {stride}, slack {} for two partial rows)",
                2 * row_cost
            );
        }
    }

    /// The measurement escape hatch must be inert unless asked: an empty
    /// override set is the identity on every effort's budget, so the shipped
    /// ladder cannot drift just because the hatch exists.
    #[test]
    fn empty_overrides_leave_every_effort_budget_untouched() {
        let none = crate::ModularSearchOverrides::default();
        assert!(none.is_empty());
        for level in 1..=9u8 {
            let base = ModularSearchBudget::for_effort(Effort::new(level).expect("level in range"));
            let after = base.with_overrides(&none);
            let where_ = format!("effort {level}");
            assert_eq!(after.max_tree_depth, base.max_tree_depth, "{where_}");
            assert_eq!(after.max_tree_leaves, base.max_tree_leaves, "{where_}");
            assert_eq!(
                after.cheap_sample_budget, base.cheap_sample_budget,
                "{where_}"
            );
            assert_eq!(
                after.deep_search_sample_cap, base.deep_search_sample_cap,
                "{where_}"
            );
            assert_eq!(after.predictors, base.predictors, "{where_}");
            assert_eq!(after.cheap_row_stride, base.cheap_row_stride, "{where_}");
            assert_eq!(after.refine_leaves, base.refine_leaves, "{where_}");
        }
    }

    /// And when asked, each override replaces exactly its own lever.
    #[test]
    fn each_override_replaces_only_its_own_lever() {
        let base = ModularSearchBudget::for_effort(Effort::new(7).expect("7"));
        let after = base.with_overrides(&crate::ModularSearchOverrides {
            max_tree_depth: Some(6),
            cheap_sample_budget: Some(1 << 20),
            ..crate::ModularSearchOverrides::default()
        });
        assert_eq!(after.max_tree_depth, 6);
        assert_eq!(after.cheap_sample_budget, 1 << 20);
        // Untouched levers keep the effort's values.
        assert_eq!(after.max_tree_leaves, base.max_tree_leaves);
        assert_eq!(after.deep_search_sample_cap, base.deep_search_sample_cap);
    }

    /// Degenerate inputs must fall back to the floor rather than inventing a
    /// stride: a zero budget is "unset", not "score nothing".
    #[test]
    fn a_zero_budget_falls_back_to_the_floor_stride() {
        assert_eq!(effective_cheap_stride(0, 4, 4000, 3000, 3), 4);
        assert_eq!(effective_cheap_stride(u64::MAX, 4, 4000, 3000, 3), 4);
        // Never below the floor, whatever the arithmetic.
        assert!(effective_cheap_stride(u64::MAX, 8, 1, 1, 1) >= 8);
    }

    #[test]
    fn default_effort_is_adaptive() {
        assert_eq!(Effort::default(), Effort::DEFAULT);
        assert_eq!(EncodeOptions::default().effort, Effort::DEFAULT);
        assert_eq!(Effort::DEFAULT, Effort::ADAPTIVE);
        assert!(Effort::DEFAULT.is_adaptive());
        assert_eq!(Effort::DEFAULT.level(), 0);
        assert!(!Effort::MIN.is_adaptive());
        assert_eq!(Effort::MIN.level(), 1);
        assert_eq!(Effort::MAX.level(), 9);
    }

    #[test]
    fn effort_new_rejects_out_of_range() {
        assert!(Effort::new(0).is_err());
        assert!(Effort::new(10).is_err());
        assert!(Effort::new(255).is_err());
        for level in 1..=9u8 {
            assert_eq!(Effort::new(level).expect("valid").level(), level);
        }
    }

    /// A multi-group RGB fixture: gradient plus a hashed speckle so the tree
    /// search has real decisions but no single predictor trivially wins.
    fn effort_fixture() -> crate::Image {
        let (width, height) = (160u32, 160u32);
        let make = |seed: u32| -> Plane {
            (0..height)
                .flat_map(|y| {
                    (0..width).map(move |x| {
                        let h = x
                            .wrapping_mul(2_654_435_761)
                            .wrapping_add(y.wrapping_mul(40_503))
                            .wrapping_add(seed.wrapping_mul(2_246_822_519));
                        (((x + y).wrapping_add(h >> 27)) % 256) as i32
                    })
                })
                .collect()
        };
        crate::Image::new(width, height, 8, vec![make(0), make(1), make(2)]).expect("image")
    }

    /// Options that force the full pre-ramp search (effort 7), for tests that
    /// exercise methods the lean default (effort 1) deliberately skips: the
    /// multi-predictor sweep, greedy splits, per-leaf refinement, Weighted, and
    /// the palette/squeeze transform trials.
    fn full_search_options() -> EncodeOptions {
        EncodeOptions {
            effort: Effort::new(7).expect("valid effort"),
            ..EncodeOptions::default()
        }
    }

    /// Every effort level must plan without panicking on the full (non-collapsed)
    /// deep-search path, and honour its own leaf cap. 48×48 is below every
    /// level's `deep_search_sample_cap`, so this exercises efforts 1-9 through
    /// the multi-split search cheaply.
    /// Pins the Weighted challenger's contract on efforts 2-6: it is taken
    /// exactly when its Stage-C exact price beats the searched finalist's, so
    /// the plan an effort emits is never priced above the one it would have
    /// emitted without the challenger; efforts 1 and 7+ never run it. On a
    /// noisy textured plane (where the self-correcting predictor wins) the
    /// plan switches to it; on a smooth ramp (where the cheap tier's
    /// full-vs-sampled mismatch once picked a 43%-larger Weighted root) it
    /// does not.
    #[test]
    fn the_weighted_challenger_is_taken_only_when_exactly_cheaper() {
        let (w, h) = (96u32, 80u32);
        let mut state = 0x2545_f491_u32;
        let textured: Plane = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let wave = ((x as f32 * 0.31).sin() * 40.0 + (y as f32 * 0.17).cos() * 30.0) as i32;
                (128 + wave + (state % 9) as i32 - 4).clamp(0, 255)
            })
            .collect();
        let ramp: Plane = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x * 600 + y * 300) as i32))
            .collect();
        let exact = |plane: &Plane, tree: &MaTree| -> u64 {
            let shared = vec![std::sync::Arc::<[i32]>::from(plane.as_slice())];
            let source =
                modular::ModularSource::direct_shared(w, h, &shared, false, tree.clone(), true);
            total_cost_source(
                &source,
                DEFAULT_GROUP_SIZE_SHIFT,
                PriceTier::Exact { workers: 1 },
            )
            .expect("exact price")
        };
        let weighted = MaTree::single_leaf(Predictor::Weighted);
        let mut checked = [0usize; 2];
        for level in 1..=9u8 {
            let effort = Effort::new(level).expect("valid");
            let budget = ModularSearchBudget::for_effort(effort);
            assert_eq!(
                budget.weighted_challenger,
                (2..=6).contains(&level),
                "level {level}"
            );
            if !budget.weighted_challenger {
                continue;
            }
            let options = EncodeOptions {
                effort,
                ..EncodeOptions::default()
            };
            let without = ModularSearchBudget {
                weighted_challenger: false,
                ..budget
            };
            for (name, plane) in [("textured", &textured), ("ramp", &ramp)] {
                let with =
                    plan_for(w, h, std::slice::from_ref(plane), false, &options).expect("plan");
                let (base, _) = plan_by_full_search(
                    w,
                    h,
                    std::slice::from_ref(plane),
                    false,
                    without,
                    DEFAULT_GROUP_SIZE_SHIFT,
                    crate::EncodeResources::serial(),
                    false,
                    FullSearchProbe::Normal,
                )
                .expect("plan");
                let (with, base) = (with.plan(), base.plan());
                if with.palette.is_some() || base.palette.is_some() || with.squeeze || base.squeeze
                {
                    continue;
                }
                let took = with.tree == weighted && base.tree != weighted;
                assert_eq!(
                    took,
                    exact(plane, &weighted) < exact(plane, &base.tree),
                    "level {level} {name}"
                );
                assert!(
                    exact(plane, &with.tree) <= exact(plane, &base.tree),
                    "level {level} {name}"
                );
                if name == "textured" {
                    assert!(took, "level {level}: Weighted should win on texture");
                    checked[0] += 1;
                } else {
                    assert!(!took, "level {level}: Weighted must not win on the ramp");
                    checked[1] += 1;
                }
            }
        }
        assert!(
            checked.iter().all(|&n| n > 0),
            "both planes exercised: {checked:?}"
        );
    }

    #[test]
    fn every_effort_plans_a_valid_tree_on_the_deep_path() {
        let (w, h) = (48u32, 48u32);
        let plane: Plane = (0..h)
            .flat_map(|y| (0..w).map(move |x| ((x * 3 + y * 5) % 200) as i32))
            .collect();
        for level in 1..=9u8 {
            let effort = Effort::new(level).expect("valid");
            let options = EncodeOptions {
                effort,
                ..EncodeOptions::default()
            };
            let plan = plan_for(w, h, std::slice::from_ref(&plane), false, &options)
                .unwrap_or_else(|e| panic!("effort {level} failed to plan: {e}"));
            let contexts = plan.plan().tree.num_contexts();
            let budget = ModularSearchBudget::for_effort(effort);
            assert!(contexts >= 1, "effort {level}: at least one context");
            assert!(
                contexts <= budget.max_tree_leaves.max(1),
                "effort {level}: {contexts} contexts exceeds cap {}",
                budget.max_tree_leaves
            );
        }
    }

    /// The ramp's correctness gate: every effort level reconstructs the source
    /// pixels exactly (lossless is exact at every level) and round-trips
    /// through the in-tree decoder on a multi-group frame; level 7 matches the
    /// default-options encode byte for byte. Speed and size may vary across
    /// levels; pixels may not.
    #[test]
    fn every_effort_round_trips_losslessly_on_a_multi_group_frame() {
        use jpxl_core::limits::Limits;
        let image = effort_fixture();
        let opts = |effort: Effort| EncodeOptions {
            group_size_shift: Some(0), // group_dim 128 -> 160x160 is a 2x2 grid
            resources: crate::EncodeResources::serial(),
            effort,
            ..EncodeOptions::default()
        };
        for level in 1..=9u8 {
            let effort = Effort::new(level).expect("valid");
            let bytes = crate::encode(&image, &opts(effort)).expect("encode");
            let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
            assert_eq!(
                decoded.planes.len(),
                image.planes().len(),
                "effort {level}: channel count"
            );
            for (ch, src) in image.planes().iter().enumerate() {
                let got = &decoded.planes.get(ch).expect("plane").samples;
                assert!(
                    got == src,
                    "effort {level} channel {ch}: pixels must be exact"
                );
            }
        }
        let default = crate::encode(
            &image,
            &EncodeOptions {
                group_size_shift: Some(0),
                resources: crate::EncodeResources::serial(),
                ..EncodeOptions::default()
            },
        )
        .expect("encode default");
        let default_again = crate::encode(&image, &opts(Effort::ADAPTIVE)).expect("encode adapt");
        assert_eq!(
            default, default_again,
            "default options must encode identically to explicit Effort::ADAPTIVE"
        );
        let decoded = jpxl_decode::decode(&default, &Limits::default()).expect("decode default");
        assert_eq!(decoded.planes.len(), image.planes().len());
        for (ch, src) in image.planes().iter().enumerate() {
            let got = &decoded.planes.get(ch).expect("plane").samples;
            assert!(
                got == src,
                "adaptive default channel {ch}: pixels must be exact"
            );
        }
    }

    /// Adaptive default (`Effort::ADAPTIVE`) routes sparse multi-group UI frames
    /// to Branch A (exact palette), continuous-tone frames to Branch B
    /// (YCoCg + Weighted), and 8->16-bit `* 257` frames to SubtractGreen + GCD
    /// multiplier, round-tripping identically across serial and 4-thread runs.
    #[test]
    fn adaptive_default_routes_and_round_trips_deterministically() {
        use jpxl_core::limits::Limits;

        // 1. Sparse 4-colour UI multi-group frame -> Branch A (exact palette).
        let (w, h) = (160u32, 160u32);
        let palette = [[16, 20, 28], [240, 240, 240], [50, 120, 220], [220, 60, 40]];
        let mut p_planes = vec![vec![0i32; (w * h) as usize]; 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (((x / 16) + (y / 16)) % 4) as usize;
                let rgb = palette[idx];
                let at = (y * w + x) as usize;
                p_planes[0][at] = rgb[0];
                p_planes[1][at] = rgb[1];
                p_planes[2][at] = rgb[2];
            }
        }
        let ui_img = crate::Image::new(w, h, 8, p_planes.clone()).expect("ui image");
        let ui_plan = plan_for(w, h, &p_planes, true, &EncodeOptions::default()).expect("ui plan");
        assert!(
            ui_plan.plan().palette.is_some(),
            "sparse UI frame should route to Branch A palette"
        );

        // 2. Continuous-tone noisy multi-group frame -> Branch B (YCoCg + Weighted).
        let mut rng_state = 0x1234_5678u32;
        let mut next_u8 = || -> i32 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 17;
            rng_state ^= rng_state << 5;
            (rng_state & 0xff) as i32
        };
        let mut c_planes = vec![vec![0i32; (w * h) as usize]; 3];
        for y in 0..h {
            for x in 0..w {
                let at = (y * w + x) as usize;
                // Correlated continuous-tone RGB (shared luma + gentle chroma
                // jitter) so > 6400 unique colours & > 3200 deltas while RCT wins.
                let base = (next_u8() * 3 / 4 + ((x + y) as i32 / 4)).clamp(16, 239);
                let dr = (next_u8() & 31) - 16;
                let db = (next_u8() & 31) - 16;
                c_planes[0][at] = (base + dr).clamp(0, 255);
                c_planes[1][at] = base;
                c_planes[2][at] = (base + db).clamp(0, 255);
            }
        }
        let photo_img = crate::Image::new(w, h, 8, c_planes).expect("photo image");
        let photo_plan = plan_for(w, h, photo_img.planes(), true, &EncodeOptions::default())
            .expect("photo plan");
        assert!(
            photo_plan.plan().palette.is_none() && photo_plan.plan().rct,
            "continuous-tone RGB frame should route to Branch B YCoCg"
        );

        for (name, img) in [("ui", &ui_img), ("photo", &photo_img)] {
            let s1 = crate::encode(
                img,
                &EncodeOptions {
                    group_size_shift: Some(0),
                    resources: crate::EncodeResources::serial(),
                    ..EncodeOptions::default()
                },
            )
            .expect("encode 1t");
            let s4 = crate::encode(
                img,
                &EncodeOptions {
                    group_size_shift: Some(0),
                    resources: crate::EncodeResources::groups(4),
                    ..EncodeOptions::default()
                },
            )
            .expect("encode 4t");
            assert_eq!(s1, s4, "{name}: 1t vs 4t adaptive bytes must be identical");
            let dec = jpxl_decode::decode(&s1, &Limits::default()).expect("decode");
            for (c, want) in img.planes().iter().enumerate() {
                assert_eq!(&dec.planes[c].samples, want, "{name} channel {c}");
            }
        }
    }

    /// Same source + same effort + same options is byte-identical: the search
    /// is a pure function of its budget.
    #[test]
    fn wave7_effort_7_to_9_never_regresses_16bit_ramp_above_effort_2() {
        use jpxl_core::limits::Limits;

        let (w, h) = (256u32, 256u32);
        let ramp: Plane = (0..h)
            .flat_map(|y| (0..w).map(move |x| ((x * 200 + y * 55) & 0xffff) as i32))
            .collect();
        let image = crate::Image::new(w, h, 16, vec![ramp.clone()]).expect("image");
        let e2_bytes = crate::encode(
            &image,
            &EncodeOptions {
                effort: Effort::new(2).expect("2"),
                ..EncodeOptions::default()
            },
        )
        .expect("e2");

        for level in 7..=9u8 {
            let bytes = crate::encode(
                &image,
                &EncodeOptions {
                    effort: Effort::new(level).expect("level"),
                    ..EncodeOptions::default()
                },
            )
            .expect("encode");
            assert!(
                bytes.len() <= e2_bytes.len(),
                "effort {level} ({} bytes) regressed 16-bit 2D ramp above effort 2 ({} bytes)",
                bytes.len(),
                e2_bytes.len()
            );
            let dec = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
            assert_eq!(dec.planes[0].samples, ramp);
        }
    }

    #[test]
    fn wave7_mixed_256x256_learns_multi_context_ma_tree_and_shrinks_stream() {
        use jpxl_core::limits::Limits;

        // 256x256 (> old 64x64 collapse cap!) combining smooth ramp quadrant,
        // sharp horizontal stripes, sharp vertical stripes, and noisy texture:
        // single-leaf prediction loses badly to a >= 3-leaf context-split tree!
        let (w, h) = (256u32, 256u32);
        let make = |c: u32| -> Plane {
            (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let v = if x < 128 && y < 128 {
                            (x * 2 + y + c * 11) % 256
                        } else if x >= 128 && y < 128 {
                            if (y % 4) < 2 {
                                220 - c * 20
                            } else {
                                20 + c * 15
                            }
                        } else if x < 128 {
                            if (x % 4) < 2 {
                                240 - c * 10
                            } else {
                                15 + c * 25
                            }
                        } else {
                            let hash = x
                                .wrapping_mul(0x9e37_79b9)
                                .wrapping_add(y.wrapping_mul(0x85eb_ca6b))
                                .wrapping_add(c.wrapping_mul(0xc2b2_ae35));
                            100 + ((hash >> 26) & 63)
                        };
                        v as i32
                    })
                })
                .collect()
        };
        let planes = vec![make(0), make(1), make(2)];
        let image = crate::Image::new(w, h, 8, planes.clone()).expect("image");
        let opts = EncodeOptions {
            effort: Effort::new(7).expect("7"),
            ..EncodeOptions::default()
        };
        let plan = plan_for(w, h, &planes, true, &opts).expect("plan");
        assert!(
            plan.plan().tree.num_contexts() >= 3,
            "256x256 mixed frame must learn >= 3 MA leaves (retired 64x64 cap), got {}",
            plan.plan().tree.num_contexts()
        );
        let multi_bytes = crate::encode(&image, &opts).expect("encode multi");
        let e1_bytes = crate::encode(
            &image,
            &EncodeOptions {
                effort: Effort::MIN,
                ..EncodeOptions::default()
            },
        )
        .expect("encode e1");
        assert!(
            multi_bytes.len() < e1_bytes.len(),
            "learned multi-context tree ({} B) must beat single-leaf Gradient ({} B)",
            multi_bytes.len(),
            e1_bytes.len()
        );
        let decoded = jpxl_decode::decode(&multi_bytes, &Limits::default()).expect("decode");
        for (c, want_plane) in planes.iter().enumerate() {
            assert_eq!(&decoded.planes[c].samples, want_plane);
        }
    }

    #[test]
    fn wave7_upscaled_8_to_16_bit_uses_leaf_multiplier_257() {
        use jpxl_core::limits::Limits;

        // 96x96 3-channel RGB image promoted from 8-bit to 16-bit (`* 257`),
        // with > 5000 distinct RGB tuples so exact Palette does not apply and
        // RCT screening must pick a lattice-preserving RCT (SubtractGreen/Identity
        // rather than YCoCg's `>> 1`) paired with MA leaf `multiplier = 257`!
        let (w, h) = (96u32, 96u32);
        let make = |c: u32| -> Plane {
            (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let hash = x
                            .wrapping_mul(17 + c * 13)
                            .wrapping_add(y.wrapping_mul(31 + c * 7))
                            .wrapping_add((x ^ y).wrapping_mul(5 + c * 3));
                        let v8 = (hash % 256) as i32;
                        v8 * 257
                    })
                })
                .collect()
        };
        let planes = vec![make(0), make(1), make(2)];
        let image = crate::Image::new(w, h, 16, planes.clone()).expect("image");
        let opts = EncodeOptions {
            effort: Effort::new(7).expect("7"),
            ..EncodeOptions::default()
        };
        let plan = plan_for(w, h, &planes, true, &opts).expect("plan");
        assert!(
            plan.plan().tree.has_scaled_leaf(),
            "8->16 bit upscaled RGB (`* 257`) should adopt exact GCD leaf multiplier > 1"
        );
        let bytes = crate::encode(&image, &opts).expect("encode");
        let e1_bytes = crate::encode(
            &image,
            &EncodeOptions {
                effort: Effort::MIN,
                ..EncodeOptions::default()
            },
        )
        .expect("encode e1");
        assert!(
            bytes.len() * 3 < e1_bytes.len() * 2,
            "multiplier = 257 stream ({} B) should be substantially smaller than E1 ({} B)",
            bytes.len(),
            e1_bytes.len()
        );
        let decoded = jpxl_decode::decode(&bytes, &Limits::default()).expect("decode");
        for (c, want) in planes.iter().enumerate() {
            assert_eq!(&decoded.planes[c].samples, want);
        }
    }

    #[test]
    fn same_effort_is_deterministic() {
        let image = effort_fixture();
        for level in [1u8, 4, 7, 9] {
            let options = EncodeOptions {
                group_size_shift: Some(0),
                resources: crate::EncodeResources::serial(),
                effort: Effort::new(level).expect("valid"),
                ..EncodeOptions::default()
            };
            let a = crate::encode(&image, &options).expect("encode a");
            let b = crate::encode(&image, &options).expect("encode b");
            assert_eq!(
                a, b,
                "effort {level}: repeated encode must be byte-identical"
            );
        }
    }
}
