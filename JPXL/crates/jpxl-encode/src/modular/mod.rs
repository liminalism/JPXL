//! The modular sub-bitstreams: `LfGlobal` and the group sections it precedes
//! (18181-1 G.1, G.4, Annex H).
//!
//! # One channel list, several sections
//!
//! Annex G splits one logical modular image across sections. `GlobalModular`
//! (G.1.3) decodes only the meta channels and any channel that fits inside
//! `group_dim`; whatever is left is decoded per group by G.4.2. This encoder
//! therefore has exactly two shapes:
//!
//! * **single section** — the image fits in one group, so `LfGlobal` carries
//!   every sample and the LF-group / `HfGlobal` / pass-group sections do not
//!   exist at all (F.3.1);
//! * **multi-section** — `LfGlobal` carries the transform list, an MA tree and
//!   an entropy bundle but *no samples*, the LF-group and `HfGlobal` sections
//!   are empty, and one pass-group section per group carries that group's
//!   rectangle of every channel.
//!
//! Nothing here ever produces a channel with `hshift >= 3` (only Squeeze
//! does), so the LF-group sections are always empty, and `HfGlobal` is
//! VarDCT-only. Both still occupy a TOC entry.
//!
//! # Coding choices (slice 19 + palette)
//!
//! | Field | Value | Clause |
//! |---|---|---|
//! | `LfChannelDequantization` | all-default | G.1.2 |
//! | global MA tree | present on multi-section frames (Phase 4C) | G.1.3 |
//! | `use_global_tree` | true on multi-section; false on single-section | H.2 |
//! | `wp_params` | all-default | H.5.1 |
//! | `nb_transforms` | 0, 1 `kRCT`, or 1 `kPalette` in `LfGlobal` | H.2 |
//! | MA tree | learned under depth/leaf caps | H.4.2 |
//! | residual entropy | ANS, trained hybrid-uint; LZ77 when cheaper (local);
//!   multi-section global path: plain ANS, one shared D bundle | C.2 / C.3 |
//!
//! Policy (`lossless::plan_for`) picks transforms, predictors, and MA trees.
//! Residuals use the Annex C ANS path and adopt LZ77 when strictly shorter on
//! the single-section path. Multi-section frames share one residual D bundle
//! with the global tree (decoder `GLOBAL_TREE_SHARES_DISTRIBUTIONS`).
//!
//! # The residual
//!
//! H.3 reconstructs a sample as
//! `UnpackSigned(token) * multiplier + offset + prediction`. With
//! `multiplier = 1` and `offset = 0` the encoder writes
//! `PackSigned(sample - prediction)`. Group sub-bitstreams predict inside the
//! group rectangle only (G.4.2).

pub mod palette;
pub mod squeeze;

pub use palette::{
    DELTA_PALETTE_72, MAX_PALETTE_COLOURS, MAX_SPEC_PALETTE_COLOURS, PaletteForward, PaletteParams,
    try_delta_palette, try_exact_palette, try_exact_palette_up_to,
};
pub use squeeze::{
    default_lossy_squeeze_tree, default_squeeze_tree, horiz_fsqueeze, tendency, vert_fsqueeze,
};

use jpxl_bitstream::{BitWriter, U32Dist, U32Spec};
use jpxl_core::modular_weighted::WpHeader;
use jpxl_entropy::HybridUintConfig;
use jpxl_entropy::encode::{
    CodingMode, ContextMap, ContextMapForm, EncoderPlan, EntropyTables, Histogram,
    Lz77EncodeParams, PrefixEncoder, SymbolEncoder, TokenCensus,
};

use crate::entropy::{TREE_CODE, pack_signed};
use crate::error::{EncodeError, Result};
use crate::frame::Geometry;

/// All fourteen Table H.3 predictor indices (18181-1 H.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Predictor {
    /// 0: Always 0.
    Zero = 0,
    /// 1: West neighbour (`W`).
    West = 1,
    /// 2: North neighbour (`N`).
    North = 2,
    /// 3: `(W + N) Idiv 2`.
    AverageWestNorth = 3,
    /// 4: `abs(N - NW) < abs(W - NW) ? W : N`.
    Select = 4,
    /// 5: `clamp(W + N - NW, min(W, N), max(W, N))`.
    Gradient = 5,
    /// 6: Self-correcting (H.5), `(prediction + 3) >> 3`.
    Weighted = 6,
    /// 7: North-east neighbour (`NE`).
    NorthEast = 7,
    /// 8: North-west neighbour (`NW`).
    NorthWest = 8,
    /// 9: Two-west neighbour (`WW`).
    WestWest = 9,
    /// 10: `(W + NW) Idiv 2`.
    AverageWestNorthWest = 10,
    /// 11: `(N + NW) Idiv 2`.
    AverageNorthNorthWest = 11,
    /// 12: `(N + NE) Idiv 2`.
    AverageNorthNorthEast = 12,
    /// 13: `(6*N - 2*NN + 7*W + WW + NEE + 3*NE + 8) Idiv 16`.
    AverageAll = 13,
}

impl Predictor {
    /// All 14 Table H.3 predictors in index order.
    pub const ALL: [Self; 14] = [
        Self::Zero,
        Self::West,
        Self::North,
        Self::AverageWestNorth,
        Self::Select,
        Self::Gradient,
        Self::Weighted,
        Self::NorthEast,
        Self::NorthWest,
        Self::WestWest,
        Self::AverageWestNorthWest,
        Self::AverageNorthNorthWest,
        Self::AverageNorthNorthEast,
        Self::AverageAll,
    ];

    /// The Table H.3 index written into the MA leaf.
    #[must_use]
    pub const fn index(self) -> u32 {
        self as u32
    }

    /// Whether `predict` always stays on an integer multiple of `G` whenever
    /// every neighbour sample is a multiple of `G` (true for pure neighbour
    /// selection and integer linear combinations without division).
    #[must_use]
    pub const fn preserves_lattice_step(self) -> bool {
        matches!(
            self,
            Self::Zero
                | Self::West
                | Self::North
                | Self::Select
                | Self::Gradient
                | Self::NorthEast
                | Self::NorthWest
                | Self::WestWest
        )
    }
}

/// One node of an H.4.2 MA tree.
///
/// Decision children are stored left/right where **left** is taken when
/// `property[k] > value` (same convention as the decoder). Leaf `ctx_id`
/// values are assigned in breadth-first leaf encounter order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaNode {
    /// Inner node: `property[k] > value` → left, else right.
    Decision {
        /// Table H.4 property index.
        property: u32,
        /// Decision threshold (signed).
        value: i32,
        /// Child when the test is true.
        left: Box<MaNode>,
        /// Child when the test is false.
        right: Box<MaNode>,
    },
    /// Terminal residual context (`UnpackSigned(tok) * multiplier + offset + pred`).
    Leaf {
        /// Table H.3 predictor for this leaf.
        predictor: Predictor,
        /// Additive leaf offset (H.4.2 context 3); `0` by default.
        offset: i32,
        /// Positive step multiplier (H.4.2 contexts 4–5); `1` by default.
        multiplier: u32,
        /// Residual context id (0..num_leaves).
        ctx_id: usize,
    },
}

/// MA tree this track can emit (H.4.2), together with its Table H.5 `WPHeader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaTree {
    root: MaNode,
    num_leaves: usize,
    wp_header: WpHeader,
}

/// Context passed to MA-tree property evaluation (`GetProperties`, H.4.1).
#[derive(Debug, Clone, Copy)]
pub struct PropertyEnv {
    /// Property 0: 0-based channel index inside the active Modular sub-bitstream.
    pub local_channel: u32,
    /// Property 1: H.4.1 sub-bitstream index.
    pub stream_index: u32,
    /// Active rectangle width (bounds `NE`/`NEE` edge substitution).
    pub width: u32,
    /// Property 15: H.5.1 `max_error` (`0` when Weighted state is inactive).
    pub max_error: i32,
}

impl PropertyEnv {
    /// Default single-channel, stream-0 environment for unit tests.
    #[must_use]
    pub const fn standalone(width: u32) -> Self {
        Self {
            local_channel: 0,
            stream_index: 0,
            width,
            max_error: 0,
        }
    }
}

/// Validates that `multiplier` is representable under H.4.2's
/// `(mul_bits + 1) << mul_log` encoding (`1..=i32::MAX as u32`).
fn check_leaf_multiplier(multiplier: u32) -> Result<(u32, u32)> {
    if multiplier == 0 || multiplier > i32::MAX as u32 {
        return Err(EncodeError::ValueOutOfRange {
            what: "MA leaf multiplier",
            value: i64::from(multiplier),
        });
    }
    let mul_log = multiplier.trailing_zeros();
    if mul_log > 30 {
        return Err(EncodeError::ValueOutOfRange {
            what: "MA leaf mul_log",
            value: i64::from(mul_log),
        });
    }
    let mul_bits = (multiplier >> mul_log).saturating_sub(1);
    let max_bits = (1u32 << (31 - mul_log)).saturating_sub(2);
    if mul_bits > max_bits {
        return Err(EncodeError::ValueOutOfRange {
            what: "MA leaf mul_bits",
            value: i64::from(mul_bits),
        });
    }
    Ok((mul_log, mul_bits))
}

impl MaTree {
    /// Builds an [`MaTree`] from an arbitrary root node, assigning BFS `ctx_id`s.
    #[must_use]
    pub fn from_root(root: MaNode) -> Self {
        let (root, num_leaves) = reassign_ctx_ids_bfs(root);
        Self {
            root,
            num_leaves,
            wp_header: WpHeader::default_wp(),
        }
    }

    /// Single leaf → one residual context (`offset = 0, multiplier = 1`).
    #[must_use]
    pub fn single_leaf(predictor: Predictor) -> Self {
        Self {
            root: MaNode::Leaf {
                predictor,
                offset: 0,
                multiplier: 1,
                ctx_id: 0,
            },
            num_leaves: 1,
            wp_header: WpHeader::default_wp(),
        }
    }

    /// Single leaf with explicit `offset` and `multiplier` (`>= 1`).
    ///
    /// # Errors
    ///
    /// [`EncodeError::ValueOutOfRange`] if `multiplier` is outside H.4.2's range.
    pub fn single_leaf_scaled(predictor: Predictor, offset: i32, multiplier: u32) -> Result<Self> {
        check_leaf_multiplier(multiplier)?;
        Ok(Self {
            root: MaNode::Leaf {
                predictor,
                offset,
                multiplier,
                ctx_id: 0,
            },
            num_leaves: 1,
            wp_header: WpHeader::default_wp(),
        })
    }

    /// Root decision with the same predictor on both leaves (ctx 0 left, 1 right).
    #[must_use]
    pub fn binary_split(property: u32, value: i32, predictor: Predictor) -> Self {
        Self::binary_split_preds(property, value, predictor, predictor)
    }

    /// Root decision with independent predictors on the two leaves.
    #[must_use]
    pub fn binary_split_preds(
        property: u32,
        value: i32,
        left_predictor: Predictor,
        right_predictor: Predictor,
    ) -> Self {
        Self::from_root(MaNode::Decision {
            property,
            value,
            left: Box::new(MaNode::Leaf {
                predictor: left_predictor,
                offset: 0,
                multiplier: 1,
                ctx_id: 0,
            }),
            right: Box::new(MaNode::Leaf {
                predictor: right_predictor,
                offset: 0,
                multiplier: 1,
                ctx_id: 1,
            }),
        })
    }

    /// Attaches custom Table H.5 self-correcting predictor parameters.
    #[must_use]
    pub fn with_wp_header(mut self, wp_header: WpHeader) -> Self {
        self.wp_header = wp_header;
        self
    }

    /// The Table H.5 `WPHeader` bundle carried by this tree.
    #[must_use]
    pub const fn wp_header(&self) -> &WpHeader {
        &self.wp_header
    }

    /// Root node reference.
    #[must_use]
    pub const fn root(&self) -> &MaNode {
        &self.root
    }

    /// Number of residual contexts (= leaf count).
    #[must_use]
    pub const fn num_contexts(&self) -> usize {
        self.num_leaves
    }

    /// Maximum depth of the tree (root depth 0).
    #[must_use]
    pub fn depth(&self) -> u32 {
        fn depth_of(node: &MaNode) -> u32 {
            match node {
                MaNode::Leaf { .. } => 0,
                MaNode::Decision { left, right, .. } => 1 + depth_of(left).max(depth_of(right)),
            }
        }
        depth_of(&self.root)
    }

    /// Predictor of the first leaf in BFS order (for single-leaf trees: the only one).
    #[must_use]
    pub fn primary_predictor(&self) -> Predictor {
        fn first_leaf(node: &MaNode) -> Predictor {
            match node {
                MaNode::Leaf { predictor, .. } => *predictor,
                MaNode::Decision { left, .. } => first_leaf(left),
            }
        }
        first_leaf(&self.root)
    }

    /// Leaf context for the sample at rectangle-relative `(x, y)` under a
    /// standalone environment (`width = u32::MAX`, `local_channel = 0`, `stream_index = 0`).
    #[must_use]
    pub fn context(&self, at: &impl Fn(u32, u32) -> i64, x: u32, y: u32) -> usize {
        self.leaf_at(at, x, y).0
    }

    /// `(ctx_id, predictor)` for the sample at rectangle-relative `(x, y)`.
    #[must_use]
    pub fn leaf_at(&self, at: &impl Fn(u32, u32) -> i64, x: u32, y: u32) -> (usize, Predictor) {
        let (ctx, pred, _, _) = self.leaf_full_at(at, x, y, PropertyEnv::standalone(u32::MAX));
        (ctx, pred)
    }

    /// Full `(ctx_id, predictor, offset, multiplier)` under `env` at `(x, y)`.
    #[must_use]
    pub fn leaf_full_at(
        &self,
        at: &impl Fn(u32, u32) -> i64,
        x: u32,
        y: u32,
        env: PropertyEnv,
    ) -> (usize, Predictor, i32, u32) {
        self.leaf_full_at_with_prev(at, x, y, env, &[])
    }

    /// Full `(ctx_id, predictor, offset, multiplier)` under `env` and earlier
    /// same-dimension channels (for Table H.4 properties `>= 16`).
    #[must_use]
    pub(crate) fn leaf_full_at_with_prev(
        &self,
        at: &impl Fn(u32, u32) -> i64,
        x: u32,
        y: u32,
        env: PropertyEnv,
        prev: &[PrevChannel<'_>],
    ) -> (usize, Predictor, i32, u32) {
        fn walk(
            node: &MaNode,
            at: &impl Fn(u32, u32) -> i64,
            x: u32,
            y: u32,
            env: PropertyEnv,
            prev: &[PrevChannel<'_>],
        ) -> (usize, Predictor, i32, u32) {
            match *node {
                MaNode::Leaf {
                    predictor,
                    offset,
                    multiplier,
                    ctx_id,
                } => (ctx_id, predictor, offset, multiplier.max(1)),
                MaNode::Decision {
                    property,
                    value,
                    ref left,
                    ref right,
                } => {
                    let p = property_value_with_prev(at, x, y, property, env, prev);
                    if p > value {
                        walk(left, at, x, y, env, prev)
                    } else {
                        walk(right, at, x, y, env, prev)
                    }
                }
            }
        }
        walk(&self.root, at, x, y, env, prev)
    }

    /// Whether any decision node tests Table H.4 previous-channel properties (`>= 16`).
    #[must_use]
    pub fn uses_previous_channels(&self) -> bool {
        fn any(node: &MaNode) -> bool {
            match node {
                MaNode::Leaf { .. } => false,
                MaNode::Decision {
                    property,
                    left,
                    right,
                    ..
                } => *property >= 16 || any(left) || any(right),
            }
        }
        any(&self.root)
    }

    /// Breadth-first list of leaf predictors (ctx order).
    #[must_use]
    pub fn leaf_predictors(&self) -> Vec<Predictor> {
        let mut out = vec![Predictor::Zero; self.num_leaves];
        fn collect(node: &MaNode, out: &mut [Predictor]) {
            match node {
                MaNode::Leaf {
                    predictor, ctx_id, ..
                } => {
                    if let Some(slot) = out.get_mut(*ctx_id) {
                        *slot = *predictor;
                    }
                }
                MaNode::Decision { left, right, .. } => {
                    collect(left, out);
                    collect(right, out);
                }
            }
        }
        collect(&self.root, &mut out);
        out
    }

    /// Whether any leaf uses `predictor`.
    #[must_use]
    pub fn contains_predictor(&self, predictor: Predictor) -> bool {
        fn any(node: &MaNode, predictor: Predictor) -> bool {
            match node {
                MaNode::Leaf { predictor: p, .. } => *p == predictor,
                MaNode::Decision { left, right, .. } => {
                    any(left, predictor) || any(right, predictor)
                }
            }
        }
        any(&self.root, predictor)
    }

    /// Whether evaluating this tree requires running H.5's `WeightedState` on
    /// every sample in raster order (true when any leaf selects
    /// [`Predictor::Weighted`] OR any decision node tests Table H.4 property
    /// `15`, `max_error`).
    #[must_use]
    pub fn uses_weighted_state(&self) -> bool {
        fn any(node: &MaNode) -> bool {
            match node {
                MaNode::Leaf { predictor, .. } => *predictor == Predictor::Weighted,
                MaNode::Decision {
                    property,
                    left,
                    right,
                    ..
                } => *property == 15 || any(left) || any(right),
            }
        }
        any(&self.root)
    }

    /// Whether any leaf carries a non-trivial `offset != 0` or `multiplier != 1`.
    #[must_use]
    pub fn has_scaled_leaf(&self) -> bool {
        fn any(node: &MaNode) -> bool {
            match node {
                MaNode::Leaf {
                    offset, multiplier, ..
                } => *offset != 0 || *multiplier != 1,
                MaNode::Decision { left, right, .. } => any(left) || any(right),
            }
        }
        any(&self.root)
    }

    /// Replaces the leaf with `ctx_id` by a decision whose children are leaves.
    ///
    /// # Errors
    ///
    /// If `ctx_id` is not a leaf of this tree.
    pub fn split_leaf(
        &self,
        ctx_id: usize,
        property: u32,
        value: i32,
        left_predictor: Predictor,
        right_predictor: Predictor,
    ) -> Result<Self> {
        let mut found = false;
        let root = split_leaf_node(
            &self.root,
            ctx_id,
            property,
            value,
            left_predictor,
            right_predictor,
            &mut found,
        )?;
        if !found {
            return Err(EncodeError::unsupported(
                "MA tree leaf ctx_id not found for split",
                "H.4.2",
            ));
        }
        let mut tree = Self {
            root,
            num_leaves: self.num_leaves + 1,
            wp_header: self.wp_header,
        };
        tree.reassign_ctx_ids();
        Ok(tree)
    }

    /// Sets the predictor of the leaf with `ctx_id`.
    ///
    /// # Errors
    ///
    /// If `ctx_id` is not a leaf of this tree.
    pub fn with_leaf_predictor(&self, ctx_id: usize, predictor: Predictor) -> Result<Self> {
        let mut found = false;
        let root = set_leaf_predictor(&self.root, ctx_id, predictor, &mut found)?;
        if !found {
            return Err(EncodeError::unsupported(
                "MA tree leaf ctx_id not found for predictor change",
                "H.4.2",
            ));
        }
        Ok(Self {
            root,
            num_leaves: self.num_leaves,
            wp_header: self.wp_header,
        })
    }

    /// Sets `(offset, multiplier)` on every leaf, replacing any non-lattice
    /// averaging predictor with [`Predictor::Gradient`] when `multiplier > 1` so
    /// multi-leaf learned trees keep their context splits on lattice-stepped planes.
    pub fn with_lattice_multipliers(&self, offset: i32, multiplier: u32) -> Result<Self> {
        check_leaf_multiplier(multiplier)?;
        fn apply(node: &MaNode, offset: i32, multiplier: u32) -> MaNode {
            match *node {
                MaNode::Leaf {
                    predictor, ctx_id, ..
                } => {
                    let pred = if multiplier > 1 && !predictor.preserves_lattice_step() {
                        Predictor::Gradient
                    } else {
                        predictor
                    };
                    MaNode::Leaf {
                        predictor: pred,
                        offset,
                        multiplier,
                        ctx_id,
                    }
                }
                MaNode::Decision {
                    property,
                    value,
                    ref left,
                    ref right,
                } => MaNode::Decision {
                    property,
                    value,
                    left: Box::new(apply(left, offset, multiplier)),
                    right: Box::new(apply(right, offset, multiplier)),
                },
            }
        }
        Ok(Self {
            root: apply(&self.root, offset, multiplier),
            num_leaves: self.num_leaves,
            wp_header: self.wp_header,
        })
    }

    /// Assigns `ctx_id` in breadth-first leaf encounter order (H.4.2).
    fn reassign_ctx_ids(&mut self) {
        let root = std::mem::replace(
            &mut self.root,
            MaNode::Leaf {
                predictor: Predictor::Zero,
                offset: 0,
                multiplier: 1,
                ctx_id: 0,
            },
        );
        let (root, count) = reassign_ctx_ids_bfs(root);
        self.root = root;
        self.num_leaves = count;
    }
}

/// Rebuilds `root` with `ctx_id` assigned in BFS leaf order.
fn reassign_ctx_ids_bfs(root: MaNode) -> (MaNode, usize) {
    #[derive(Clone)]
    enum Flat {
        Decision {
            property: u32,
            value: i32,
            left: usize,
            right: usize,
        },
        Leaf {
            predictor: Predictor,
            offset: i32,
            multiplier: u32,
        },
    }
    let mut flats: Vec<Flat> = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(root);
    while let Some(node) = queue.pop_front() {
        match node {
            MaNode::Leaf {
                predictor,
                offset,
                multiplier,
                ..
            } => {
                flats.push(Flat::Leaf {
                    predictor,
                    offset,
                    multiplier: multiplier.max(1),
                });
            }
            MaNode::Decision {
                property,
                value,
                left,
                right,
            } => {
                // Children land at the end of the current queue (BFS).
                let left_idx = flats.len() + 1 + queue.len();
                let right_idx = left_idx + 1;
                flats.push(Flat::Decision {
                    property,
                    value,
                    left: left_idx,
                    right: right_idx,
                });
                queue.push_back(*left);
                queue.push_back(*right);
            }
        }
    }
    let mut next = 0usize;
    let mut ctx_of = vec![0usize; flats.len()];
    for (i, flat) in flats.iter().enumerate() {
        if matches!(flat, Flat::Leaf { .. }) {
            if let Some(slot) = ctx_of.get_mut(i) {
                *slot = next;
            }
            next += 1;
        }
    }
    fn rebuild(flats: &[Flat], ctx_of: &[usize], index: usize) -> MaNode {
        match flats.get(index) {
            Some(Flat::Leaf {
                predictor,
                offset,
                multiplier,
            }) => MaNode::Leaf {
                predictor: *predictor,
                offset: *offset,
                multiplier: *multiplier,
                ctx_id: ctx_of.get(index).copied().unwrap_or(0),
            },
            Some(Flat::Decision {
                property,
                value,
                left,
                right,
            }) => MaNode::Decision {
                property: *property,
                value: *value,
                left: Box::new(rebuild(flats, ctx_of, *left)),
                right: Box::new(rebuild(flats, ctx_of, *right)),
            },
            None => MaNode::Leaf {
                predictor: Predictor::Zero,
                offset: 0,
                multiplier: 1,
                ctx_id: 0,
            },
        }
    }
    (rebuild(&flats, &ctx_of, 0), next)
}

fn split_leaf_node(
    node: &MaNode,
    target: usize,
    property: u32,
    value: i32,
    left_predictor: Predictor,
    right_predictor: Predictor,
    found: &mut bool,
) -> Result<MaNode> {
    match *node {
        MaNode::Leaf {
            offset,
            multiplier,
            ctx_id,
            ..
        } if ctx_id == target => {
            *found = true;
            let left_mul = if left_predictor.preserves_lattice_step() {
                multiplier
            } else {
                1
            };
            let right_mul = if right_predictor.preserves_lattice_step() {
                multiplier
            } else {
                1
            };
            Ok(MaNode::Decision {
                property,
                value,
                left: Box::new(MaNode::Leaf {
                    predictor: left_predictor,
                    offset: if left_mul == multiplier { offset } else { 0 },
                    multiplier: left_mul,
                    ctx_id: 0,
                }),
                right: Box::new(MaNode::Leaf {
                    predictor: right_predictor,
                    offset: if right_mul == multiplier { offset } else { 0 },
                    multiplier: right_mul,
                    ctx_id: 0,
                }),
            })
        }
        MaNode::Leaf {
            predictor,
            offset,
            multiplier,
            ctx_id,
        } => Ok(MaNode::Leaf {
            predictor,
            offset,
            multiplier,
            ctx_id,
        }),
        MaNode::Decision {
            property: p,
            value: v,
            ref left,
            ref right,
        } => Ok(MaNode::Decision {
            property: p,
            value: v,
            left: Box::new(split_leaf_node(
                left,
                target,
                property,
                value,
                left_predictor,
                right_predictor,
                found,
            )?),
            right: Box::new(split_leaf_node(
                right,
                target,
                property,
                value,
                left_predictor,
                right_predictor,
                found,
            )?),
        }),
    }
}

fn set_leaf_predictor(
    node: &MaNode,
    target: usize,
    predictor: Predictor,
    found: &mut bool,
) -> Result<MaNode> {
    match *node {
        MaNode::Leaf {
            offset,
            multiplier,
            ctx_id,
            ..
        } if ctx_id == target => {
            *found = true;
            let (new_off, new_mul) = if multiplier > 1 && !predictor.preserves_lattice_step() {
                (0, 1)
            } else {
                (offset, multiplier)
            };
            Ok(MaNode::Leaf {
                predictor,
                offset: new_off,
                multiplier: new_mul,
                ctx_id,
            })
        }
        MaNode::Leaf {
            predictor: pred,
            offset,
            multiplier,
            ctx_id,
        } => Ok(MaNode::Leaf {
            predictor: pred,
            offset,
            multiplier,
            ctx_id,
        }),
        MaNode::Decision {
            property,
            value,
            ref left,
            ref right,
        } => Ok(MaNode::Decision {
            property,
            value,
            left: Box::new(set_leaf_predictor(left, target, predictor, found)?),
            right: Box::new(set_leaf_predictor(right, target, predictor, found)?),
        }),
    }
}

/// Evaluates all 16 static Table H.4 properties (`0..=15`) at `(x, y)` per
/// 18181-1 H.4.1.
#[must_use]
pub fn static_properties_at(
    at: &impl Fn(u32, u32) -> i64,
    x: u32,
    y: u32,
    env: PropertyEnv,
) -> [i32; 16] {
    let nb = weighted_neighbours(at, x, y, env.width);
    let prop8 = if x > 0 {
        let left = weighted_neighbours(at, x - 1, y, env.width);
        nb.w - (left.w + left.n - left.nw)
    } else {
        nb.w
    };
    let raw = [
        i64::from(env.local_channel),
        i64::from(env.stream_index),
        i64::from(y),
        i64::from(x),
        nb.n.abs(),
        nb.w.abs(),
        nb.n,
        nb.w,
        prop8,
        nb.w + nb.n - nb.nw,
        nb.w - nb.nw,
        nb.nw - nb.n,
        nb.n - nb.ne,
        nb.n - nb.nn,
        nb.w - nb.ww,
        i64::from(env.max_error),
    ];
    raw.map(narrow)
}

/// View of one previously coded same-dimension channel in the active Modular
/// sub-bitstream, for Table H.4 properties `>= 16` (`c-1`, `c-2`, ...).
#[derive(Clone, Copy)]
pub(crate) struct PrevChannel<'a> {
    pub(crate) data: &'a [i32],
    pub(crate) stride: u32,
    pub(crate) rect: Rect,
}

impl PrevChannel<'_> {
    #[inline]
    fn at(&self, x: u32, y: u32) -> i64 {
        let stride = usize::try_from(self.stride).unwrap_or(usize::MAX);
        let idx = usize::try_from(self.rect.y0 + y)
            .ok()
            .and_then(|row| row.checked_mul(stride))
            .and_then(|row| {
                usize::try_from(self.rect.x0 + x)
                    .ok()
                    .and_then(|col| row.checked_add(col))
            });
        idx.and_then(|i| self.data.get(i))
            .map_or(0, |&v| i64::from(v))
    }
}

/// Evaluates Table H.4 property `>= 16` (`16 + 4*j + sub`) against `prev`.
pub(crate) fn prev_channel_property(
    prev: &[PrevChannel<'_>],
    x: u32,
    y: u32,
    property: u32,
) -> i32 {
    if property < 16 {
        return 0;
    }
    let idx = usize::try_from((property - 16) / 4).unwrap_or(usize::MAX);
    let Some(other) = prev.get(idx) else {
        return 0;
    };
    let sub = (property - 16) % 4;
    let rc = other.at(x, y);
    let raw = match sub {
        0 => rc.abs(),
        1 => rc,
        2 | 3 => {
            let rw = if x > 0 { other.at(x - 1, y) } else { 0 };
            let rn = if y > 0 { other.at(x, y - 1) } else { rw };
            let rnw = if x > 0 && y > 0 {
                other.at(x - 1, y - 1)
            } else {
                rw
            };
            let rg = (rw + rn - rnw).clamp(rw.min(rn), rw.max(rn));
            let diff = rc - rg;
            if sub == 2 { diff.abs() } else { diff }
        }
        _ => 0,
    };
    narrow(raw)
}

/// Table H.4 property lookup supporting both static (`0..=15`) and previous-
/// channel (`>= 16`) properties.
fn property_value_with_prev(
    at: &impl Fn(u32, u32) -> i64,
    x: u32,
    y: u32,
    property: u32,
    env: PropertyEnv,
    prev: &[PrevChannel<'_>],
) -> i32 {
    if property >= 16 {
        return prev_channel_property(prev, x, y, property);
    }
    let nb = weighted_neighbours(at, x, y, env.width);
    let raw = match property {
        0 => i64::from(env.local_channel),
        1 => i64::from(env.stream_index),
        2 => i64::from(y),
        3 => i64::from(x),
        4 => nb.n.abs(),
        5 => nb.w.abs(),
        6 => nb.n,
        7 => nb.w,
        8 => {
            if x > 0 {
                let left = weighted_neighbours(at, x - 1, y, env.width);
                nb.w - (left.w + left.n - left.nw)
            } else {
                nb.w
            }
        }
        9 => nb.w + nb.n - nb.nw,
        10 => nb.w - nb.nw,
        11 => nb.nw - nb.n,
        12 => nb.n - nb.ne,
        13 => nb.n - nb.nn,
        14 => nb.w - nb.ww,
        15 => i64::from(env.max_error),
        _ => 0,
    };
    narrow(raw)
}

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

/// 18181-1 Table H.7: `U32(u(3), 8 + u(6), 72 + u(10), 1096 + u(13))` for
/// `begin_c`.
const BEGIN_C_SPEC: U32Spec = U32Spec::new([
    U32Dist::bits(3),
    U32Dist::BitsOffset { bits: 6, offset: 8 },
    U32Dist::BitsOffset {
        bits: 10,
        offset: 72,
    },
    U32Dist::BitsOffset {
        bits: 13,
        offset: 1096,
    },
]);

/// 18181-1 Table H.7: `U32(6, u(2), 2 + u(4), 10 + u(6))` for `rct_type`.
///
/// The first distribution being the constant 6 is the clause telling you which
/// transform it expects: `rct_type = 6` is `permutation = 0`, `type = 6`, the
/// YCoCg form, and it costs two bits.
const RCT_TYPE_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(6),
    U32Dist::bits(2),
    U32Dist::BitsOffset { bits: 4, offset: 2 },
    U32Dist::BitsOffset {
        bits: 6,
        offset: 10,
    },
]);

/// Table H.6 `TransformId`: `kRCT`.
const TRANSFORM_ID_RCT: u32 = 0;
/// Table H.6 `TransformId`: `kPalette`.
const TRANSFORM_ID_PALETTE: u32 = 1;
/// Table H.6 `TransformId`: `kSqueeze`.
const TRANSFORM_ID_SQUEEZE: u32 = 2;

/// H.6.1 `num_sq`: `U32(0, 1 + u(4), 9 + u(6), 41 + u(8))`.
const NUM_SQ_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::BitsOffset { bits: 4, offset: 1 },
    U32Dist::BitsOffset { bits: 6, offset: 9 },
    U32Dist::BitsOffset {
        bits: 8,
        offset: 41,
    },
]);

/// The `rct_type` this encoder writes: `permutation = 0`, `type = 6` (YCoCg).
pub const RCT_TYPE_YCOCG: u32 = 6;

/// H.6.1 palette `num_c`: `U32(1, 3, 4, 1 + u(13))`.
const PALETTE_NUM_C_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(1),
    U32Dist::Val(3),
    U32Dist::Val(4),
    U32Dist::BitsOffset {
        bits: 13,
        offset: 1,
    },
]);

/// H.6.1 `nb_colours`: `U32(u(8), 256 + u(10), 1280 + u(12), 5376 + u(16))`.
const NB_COLOURS_SPEC: U32Spec = U32Spec::new([
    U32Dist::BitsOffset { bits: 8, offset: 0 },
    U32Dist::BitsOffset {
        bits: 10,
        offset: 256,
    },
    U32Dist::BitsOffset {
        bits: 12,
        offset: 1280,
    },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 5376,
    },
]);

/// H.6.1 `nb_deltas`: `U32(0, 1 + u(8), 257 + u(10), 1281 + u(16))`.
const NB_DELTAS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::BitsOffset { bits: 8, offset: 1 },
    U32Dist::BitsOffset {
        bits: 10,
        offset: 257,
    },
    U32Dist::BitsOffset {
        bits: 16,
        offset: 1281,
    },
]);

/// Number of pre-clustered contexts the MA-tree stream uses (18181-1 H.4.2).
const TREE_NUM_CONTEXTS: usize = 6;

/// Hybrid-uint configurations tried for a residual stream (including `(4, 1, 1)`
/// and `(5, 1, 1)` parity-split configurations for symmetric Modular residuals).
const HYBRID_CANDIDATES: &[(u32, u32, u32)] = &[
    (4, 2, 0),
    (4, 1, 1),
    (5, 1, 1),
    (0, 0, 0),
    (1, 0, 0),
    (2, 1, 0),
    (3, 1, 0),
    (3, 2, 0),
    (4, 1, 0),
    (5, 2, 0),
    (6, 2, 0),
];

/// Table C.1 default `min_length`.
const RESIDUAL_LZ77_MIN_LENGTH: u32 = 3;
/// ANS `log_alphabet_size ≤ 8` ⇒ tokens fit in `0..255`. Length triggers start
/// at `min_symbol`, so that value must stay ≤ 224 to leave room for copies.
const RESIDUAL_LZ77_MAX_MIN_SYMBOL: u32 = 224;
/// Minimum residual LZ77 lookback window (symbols).
const RESIDUAL_LZ77_LOOKBACK_FLOOR: usize = 262_144;
/// Maximum LZ77 copy length representable under `HybridUintConfig(4, 0, 0)`
/// within `32` length tokens (`min_symbol <= 224` => `token <= 255`).
const RESIDUAL_LZ77_MAX_LENGTH: u32 = RESIDUAL_LZ77_MIN_LENGTH + ((1u32 << 20) - 1);

/// Effective residual LZ77 lookback: spans at least `256` full scanlines plus
/// 16 symbols (with a 256 Ki-symbol floor, bounded at Table C.1's `1 << 20`
/// window) so cross-line text/UI and 2D vertical/diagonal matches are reachable.
#[must_use]
fn residual_lz77_lookback(dist_multiplier: u32) -> usize {
    let many_rows = (dist_multiplier as usize)
        .saturating_mul(256)
        .saturating_add(16);
    RESIDUAL_LZ77_LOOKBACK_FLOOR.max(many_rows).min(1 << 18)
}

/// One channel's samples in raster order, as fed to H.3.
pub type Plane = Vec<i32>;

/// Number of reversible colour transforms defined by 18181-1 H.6.3 (`0..42`).
pub const NUM_RCT_TYPES: u32 = 42;

/// `SubtractGreen` (`permutation = 1, kind = 3` -> `(G, B - G, R - G)`).
pub const RCT_TYPE_SUBTRACT_GREEN: u32 = 10;

/// Forward reversible colour transform for any of the 42 `rct_type` values in
/// `0..42` (18181-1 H.6.3).
///
/// H.6.3 specifies the inverse transform from stored `(A, B, C)` into `(D, E, F)`
/// followed by inverse channel permutation `perm = rct_type / 7`. This computes
/// the exact integer inverse of that map so `inverse_pixel(rct_type, a, b, c)`
/// recovers `[v0, v1, v2]` bit-for-bit across the full 16-bit sample range.
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] if `rct_type >= 42`.
pub fn rct_forward_type(rct_type: u32, v0: i32, v1: i32, v2: i32) -> Result<(i32, i32, i32)> {
    if rct_type >= NUM_RCT_TYPES {
        return Err(EncodeError::ValueOutOfRange {
            what: "rct_type",
            value: i64::from(rct_type),
        });
    }
    let perm = (rct_type / 7) as usize;
    let kind = rct_type % 7;
    let half = perm / 3;
    let v = [i64::from(v0), i64::from(v1), i64::from(v2)];
    let d = v.get(perm % 3).copied().unwrap_or(0);
    let e = v.get((perm + 1 + half) % 3).copied().unwrap_or(0);
    let f = v.get((perm + 2 - half) % 3).copied().unwrap_or(0);
    let (a, b, c) = if kind == 6 {
        let b = d - f;
        let tmp = f + (b >> 1);
        let c = e - tmp;
        let a = tmp + (c >> 1);
        (a, b, c)
    } else {
        let a = d;
        let third = kind & 1;
        let second = kind >> 1;
        let b = match second {
            1 => e - d,
            2 => e - ((d + f) >> 1),
            _ => e,
        };
        let c = if third != 0 { f - d } else { f };
        (a, b, c)
    };
    Ok((narrow(a), narrow(b), narrow(c)))
}

/// The forward reversible colour transform matching `rct_type = 6` (18181-1
/// H.6.3), i.e. the YCoCg-R lifting.
#[must_use]
pub fn rct_forward(red: i32, green: i32, blue: i32) -> (i32, i32, i32) {
    let r = i64::from(red);
    let g = i64::from(green);
    let b = i64::from(blue);
    let co = r - b;
    let tmp = b + (co >> 1);
    let cg = g - tmp;
    let y = tmp + (cg >> 1);
    (narrow(y), narrow(co), narrow(cg))
}

/// Saturating i64 -> i32, used only where the value provably fits.
fn narrow(value: i64) -> i32 {
    i32::try_from(value).unwrap_or(if value < 0 { i32::MIN } else { i32::MAX })
}

/// Applies [`rct_forward_type`] across three equally sized planes in place.
///
/// # Errors
///
/// [`EncodeError::SampleCountMismatch`] if the three planes differ in length,
/// or [`EncodeError::ValueOutOfRange`] if `rct_type >= 42`.
pub fn apply_rct_type(planes: &mut [Plane], rct_type: u32) -> Result<()> {
    if rct_type >= NUM_RCT_TYPES {
        return Err(EncodeError::ValueOutOfRange {
            what: "rct_type",
            value: i64::from(rct_type),
        });
    }
    let [first, second, third, ..] = planes else {
        return Err(EncodeError::unsupported(
            "an RCT over fewer than three channels",
            "H.6.3",
        ));
    };
    let n = first.len();
    if second.len() != n || third.len() != n {
        return Err(EncodeError::SampleCountMismatch {
            expected: n as u64,
            found: second.len().min(third.len()) as u64,
        });
    }
    if rct_type == 0 {
        return Ok(());
    }
    for i in 0..n {
        let (v0, v1, v2) = (
            first.get(i).copied().unwrap_or(0),
            second.get(i).copied().unwrap_or(0),
            third.get(i).copied().unwrap_or(0),
        );
        let (a, b, c) = rct_forward_type(rct_type, v0, v1, v2)?;
        if let Some(slot) = first.get_mut(i) {
            *slot = a;
        }
        if let Some(slot) = second.get_mut(i) {
            *slot = b;
        }
        if let Some(slot) = third.get_mut(i) {
            *slot = c;
        }
    }
    Ok(())
}

/// Applies [`rct_forward`] (`rct_type = 6`, YCoCg-R) across three planes.
///
/// # Errors
///
/// [`EncodeError::SampleCountMismatch`] if the three planes differ in length.
pub fn apply_rct(planes: &mut [Plane]) -> Result<()> {
    apply_rct_type(planes, RCT_TYPE_YCOCG)
}

/// A rectangle of the frame, in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left edge.
    pub x0: u32,
    /// Top edge.
    pub y0: u32,
    /// Width; always nonzero for a rectangle this encoder emits.
    pub width: u32,
    /// Height; always nonzero for a rectangle this encoder emits.
    pub height: u32,
}

/// Shared residual plane storage (Phase-1: plan trials Arc-clone, not deep-copy).
pub type SharedPlane = std::sync::Arc<[i32]>;

/// One residual-coded channel after the transform list (may differ in size).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodedChannel {
    /// Channel width in samples.
    pub width: u32,
    /// Channel height in samples.
    pub height: u32,
    /// Horizontal subsample shift (H.1); −1 = unrelated (palette meta).
    pub hshift: i32,
    /// Vertical subsample shift.
    pub vshift: i32,
    /// Raster-order samples, length `width * height` (shared across plan trials).
    pub data: SharedPlane,
}

impl CodedChannel {
    /// Full-resolution colour/data channel from an owned plane (one deep copy into Arc).
    #[must_use]
    pub fn full(width: u32, height: u32, data: Plane) -> Self {
        let bytes = (data.len() as u64).saturating_mul(4);
        crate::lossless::note_plane_clone_bytes(bytes);
        Self::full_shared(width, height, std::sync::Arc::from(data.into_boxed_slice()))
    }

    /// Full-resolution channel wrapping an already-shared plane (cheap Arc clone).
    #[must_use]
    pub fn full_shared(width: u32, height: u32, data: SharedPlane) -> Self {
        Self {
            width,
            height,
            hshift: 0,
            vshift: 0,
            data,
        }
    }

    /// Palette meta-channel (unrelated shifts).
    #[must_use]
    pub fn meta(width: u32, height: u32, data: Plane) -> Self {
        let bytes = (data.len() as u64).saturating_mul(4);
        crate::lossless::note_plane_clone_bytes(bytes);
        Self {
            width,
            height,
            hshift: -1,
            vshift: -1,
            data: std::sync::Arc::from(data.into_boxed_slice()),
        }
    }

    /// Meta channel from shared storage.
    #[must_use]
    pub fn meta_shared(width: u32, height: u32, data: SharedPlane) -> Self {
        Self {
            width,
            height,
            hshift: -1,
            vshift: -1,
            data,
        }
    }
}

/// G.1.3 / G.2.3 / G.4.2 partition of post-transform channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelPartition {
    /// Channel indices residual-coded in `LfGlobal` (full channel geometry).
    pub lf_global: Vec<usize>,
    /// Channel indices residual-coded in each `LfGroup` (LF rect, shifted).
    pub lf_group: Vec<usize>,
    /// Channel indices residual-coded in each pass group (group rect).
    pub pass_group: Vec<usize>,
    /// Leading meta-channel count.
    pub nb_meta: usize,
}

/// Partitions channels the way the decoder's G.1.3 / G.2.3 / G.4.2 walks do.
///
/// `GlobalModular`: first `nb_meta` channels, then consecutive channels with
/// both dimensions `≤ group_dim`, stopping at the first oversized one.
/// Remaining channels with `hshift ≥ 3` and `vshift ≥ 3` go to LF groups;
/// the rest go to pass groups.
#[must_use]
pub fn partition_channels(source: &ModularSource, group_dim: u32) -> ChannelPartition {
    let nb_meta = source.nb_meta_channels.min(source.channels.len());
    let mut lf_global = Vec::new();
    for i in 0..nb_meta {
        lf_global.push(i);
    }
    let mut i = nb_meta;
    while let Some(ch) = source.channels.get(i) {
        if ch.width > group_dim || ch.height > group_dim {
            break;
        }
        lf_global.push(i);
        i += 1;
    }
    let mut lf_group = Vec::new();
    let mut pass_group = Vec::new();
    while i < source.channels.len() {
        match source.channels.get(i) {
            Some(ch) if ch.hshift >= 3 && ch.vshift >= 3 => lf_group.push(i),
            Some(_) => pass_group.push(i),
            None => break,
        }
        i += 1;
    }
    ChannelPartition {
        lf_global,
        lf_group,
        pass_group,
        nb_meta,
    }
}

/// Transform list written in `LfGlobal` (H.2 / Table H.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModularTransform {
    /// `kRCT` over three equal channels at `begin_c` (always 0 here).
    Rct {
        /// Combined permutation/type; we write YCoCg (`6`).
        rct_type: u32,
    },
    /// Exact-colour `kPalette` (wave 1: `nb_deltas = 0`).
    Palette(PaletteParams),
    /// `kSqueeze` with empty on-wire steps → decoder default list (H.6.2.1).
    SqueezeDefault,
}

/// The image the modular layer encodes after the transform list is applied.
#[derive(Debug, Clone)]
pub struct ModularSource {
    /// Frame width (group grid / index-channel geometry).
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// Post-transform channels in decode order (meta first when paletted).
    pub channels: Vec<CodedChannel>,
    /// Leading meta-channel count (H.1 / G.1.3).
    pub nb_meta_channels: usize,
    /// Transforms declared in `LfGlobal` (empty, RCT, or Palette).
    pub transforms: Vec<ModularTransform>,
    /// MA tree over residual samples.
    pub tree: MaTree,
    /// When false, residual streams never enable LZ77 (policy scoring path).
    pub allow_lz77: bool,
    /// When true, leaves with `multiplier > 1` quantize residuals in closed-loop
    /// DPCM (maintaining exact decoder-reconstructed neighbours and `Weighted`
    /// state) instead of requiring exact divisibility.
    pub allow_lossy: bool,
    /// When true (Effort ≤ 1 "fastest" tier), uses fast 256-symbol LZ77
    /// lookback (without 32-special-distance probing or lazy lookahead), skips
    /// dedicated-distance local LZ77 re-encodes, and emits single-leaf MA
    /// trees via `TREE_CODE` directly. Defaults to `false` so Efforts 2–9 and
    /// direct callers keep full density.
    pub fast_lz77: bool,
    /// When true (routed text/UI palette fast path), emits `local_store`
    /// directly without running the second global-tree LZ77/ANS pass.
    /// Standalone lossless encodes leave this `false` and stay bit-identical.
    pub skip_global_store: bool,
    /// When true (`Effort::ADAPTIVE` multi-section mode), skips building
    /// `local_store` and emits only the wave-streamed `global_store` directly
    /// (2 passes with bounded per-section RSS and one shared global ANS table).
    pub global_only_store: bool,
}

impl ModularSource {
    /// Enables or disables closed-loop lossy residual quantization (`multiplier > 1`).
    #[must_use]
    pub const fn with_allow_lossy(mut self, allow_lossy: bool) -> Self {
        self.allow_lossy = allow_lossy;
        self
    }

    /// Enables or disables the Effort-1 fast LZ77 / MA-tree emission tier.
    #[must_use]
    pub const fn with_fast_lz77(mut self, fast_lz77: bool) -> Self {
        self.fast_lz77 = fast_lz77;
        self
    }

    /// Skips the global-tree second pass on multi-section encodes (`palette_fast`).
    #[must_use]
    pub const fn with_skip_global_store(mut self, skip_global_store: bool) -> Self {
        self.skip_global_store = skip_global_store;
        self
    }

    /// Emits only the wave-streamed global-tree store on multi-section encodes,
    /// skipping local per-section ANS serialization (`Effort::ADAPTIVE`).
    #[must_use]
    pub const fn with_global_only_store(mut self, global_only_store: bool) -> Self {
        self.global_only_store = global_only_store;
        self
    }
    /// Direct planes (optional RCT already applied to samples).
    ///
    /// Each plane is copied into an [`SharedPlane`] once. Prefer
    /// [`Self::direct_shared`] when the same planes are scored many times.
    #[must_use]
    pub fn direct(
        width: u32,
        height: u32,
        planes: &[Plane],
        rct: bool,
        tree: MaTree,
        allow_lz77: bool,
    ) -> Self {
        let shared: Vec<SharedPlane> = planes
            .iter()
            .map(|p| {
                let bytes = (p.len() as u64).saturating_mul(4);
                crate::lossless::note_plane_clone_bytes(bytes);
                std::sync::Arc::<[i32]>::from(p.as_slice())
            })
            .collect();
        Self::direct_shared(width, height, &shared, rct, tree, allow_lz77)
    }

    /// Direct planes already held as shared Arcs (Phase-1 plan trials).
    #[must_use]
    pub fn direct_shared(
        width: u32,
        height: u32,
        planes: &[SharedPlane],
        rct: bool,
        tree: MaTree,
        allow_lz77: bool,
    ) -> Self {
        Self::direct_shared_with_rct(
            width,
            height,
            planes,
            rct.then_some(RCT_TYPE_YCOCG),
            tree,
            allow_lz77,
        )
    }

    /// Direct planes with an explicit optional `rct_type` (`0..42`).
    #[must_use]
    pub fn direct_with_rct(
        width: u32,
        height: u32,
        planes: &[Plane],
        rct_type: Option<u32>,
        tree: MaTree,
        allow_lz77: bool,
    ) -> Self {
        let shared: Vec<SharedPlane> = planes
            .iter()
            .map(|p| {
                let bytes = (p.len() as u64).saturating_mul(4);
                crate::lossless::note_plane_clone_bytes(bytes);
                std::sync::Arc::<[i32]>::from(p.as_slice())
            })
            .collect();
        Self::direct_shared_with_rct(width, height, &shared, rct_type, tree, allow_lz77)
    }

    /// Shared planes with an explicit optional `rct_type` (`0..42`).
    #[must_use]
    pub fn direct_shared_with_rct(
        width: u32,
        height: u32,
        planes: &[SharedPlane],
        rct_type: Option<u32>,
        tree: MaTree,
        allow_lz77: bool,
    ) -> Self {
        let channels = planes
            .iter()
            .map(|p| CodedChannel::full_shared(width, height, std::sync::Arc::clone(p)))
            .collect();
        let transforms = match rct_type {
            Some(rt) if rt != 0 => vec![ModularTransform::Rct { rct_type: rt }],
            _ => Vec::new(),
        };
        Self {
            width,
            height,
            channels,
            nb_meta_channels: 0,
            transforms,
            tree,
            allow_lz77,
            allow_lossy: false,
            fast_lz77: false,
            skip_global_store: false,
            global_only_store: false,
        }
    }

    /// Palette meta + index channels.
    #[must_use]
    pub fn from_palette(fwd: PaletteForward, tree: MaTree, allow_lz77: bool) -> Self {
        let meta_w = fwd.params.nb_colours;
        let meta_h = fwd.params.num_c;
        Self {
            width: fwd.width,
            height: fwd.height,
            channels: vec![
                CodedChannel::meta(meta_w, meta_h, fwd.meta),
                CodedChannel::full(fwd.width, fwd.height, fwd.index),
            ],
            nb_meta_channels: 1,
            transforms: vec![ModularTransform::Palette(fwd.params)],
            tree,
            allow_lz77,
            allow_lossy: false,
            fast_lz77: false,
            skip_global_store: false,
            global_only_store: false,
        }
    }

    /// Direct or RCT samples, then default squeeze (empty on-wire step list).
    ///
    /// # Errors
    ///
    /// As [`squeeze::apply_default_to_planes`].
    pub fn with_default_squeeze(
        width: u32,
        height: u32,
        planes: &[Plane],
        rct: bool,
        tree: MaTree,
        allow_lz77: bool,
    ) -> Result<Self> {
        Self::with_default_squeeze_rct(
            width,
            height,
            planes,
            rct.then_some(RCT_TYPE_YCOCG),
            tree,
            allow_lz77,
        )
    }

    /// Direct or explicit-`rct_type` samples followed by default squeeze.
    ///
    /// # Errors
    ///
    /// As [`squeeze::apply_default_to_planes`].
    pub fn with_default_squeeze_rct(
        width: u32,
        height: u32,
        planes: &[Plane],
        rct_type: Option<u32>,
        tree: MaTree,
        allow_lz77: bool,
    ) -> Result<Self> {
        let channels = squeeze::apply_default_to_planes(width, height, planes)?;
        let mut transforms = Vec::new();
        if let Some(rt) = rct_type
            && rt != 0
        {
            transforms.push(ModularTransform::Rct { rct_type: rt });
        }
        transforms.push(ModularTransform::SqueezeDefault);
        Ok(Self {
            width,
            height,
            channels,
            nb_meta_channels: 0,
            transforms,
            tree,
            allow_lz77,
            allow_lossy: false,
            fast_lz77: false,
            skip_global_store: false,
            global_only_store: false,
        })
    }

    /// Checks channel lengths match their geometries.
    fn validate(&self) -> Result<()> {
        for ch in &self.channels {
            let expected = u64::from(ch.width) * u64::from(ch.height);
            let found = u64::try_from(ch.data.len()).unwrap_or(u64::MAX);
            if found != expected {
                return Err(EncodeError::SampleCountMismatch { expected, found });
            }
        }
        Ok(())
    }
}

/// Writes the `LfGlobal` section (18181-1 G.1).
///
/// In the single-section shape this carries every sample of every channel; in
/// the multi-section shape it carries the transform list, the MA tree and the
/// entropy bundle, and no samples at all — G.1.3 stops before the first
/// channel larger than `group_dim`, which in that shape is channel zero.
///
/// Shared residual D bundle for multi-section `use_global_tree` frames (Phase 4C).
///
/// Matches decoder `GLOBAL_TREE_SHARES_DISTRIBUTIONS`: histograms live next to
/// the G.1.3 global MA tree; each modular section only restarts ANS and emits
/// its own tokens. Residual LZ77, when selected, uses one shared Table C.1
/// configuration; match finding stays per-section (no cross-section copies).
pub struct GlobalResidualModel {
    tables: EntropyTables,
}

/// # Errors
///
/// [`EncodeError::SampleCountMismatch`] if a plane is the wrong length,
/// [`EncodeError::ValueOutOfRange`] if a residual exceeds the code's range, or
/// a bit writer error.
pub fn encode_lf_global(source: &ModularSource, geometry: &Geometry) -> Result<Vec<u8>> {
    // Single-section and callers that have not built a global model keep the
    // historical local-tree emission (tree + residual bundle in this section).
    encode_lf_global_local(source, geometry)
}

/// H.4.1 stream index for `ModularLfGroup(lf_index)` given `rect` and `geometry`.
fn lf_group_stream_index(geometry: &Geometry, rect: Rect) -> u32 {
    let lf_dim = geometry.group_dim().saturating_mul(8).max(1);
    let cols = geometry.width().div_ceil(lf_dim).max(1);
    let gx = rect.x0 / lf_dim;
    let gy = rect.y0 / lf_dim;
    let lf_idx = u64::from(gy) * u64::from(cols) + u64::from(gx);
    u32::try_from(1 + geometry.num_lf_groups() + lf_idx).unwrap_or(u32::MAX)
}

/// H.4.1 stream index for `ModularGroup(pass = 0, group_index)` given `rect` and `geometry`.
fn pass_group_stream_index(geometry: &Geometry, rect: Rect) -> u32 {
    let g_dim = geometry.group_dim().max(1);
    let cols = geometry.width().div_ceil(g_dim).max(1);
    let gx = rect.x0 / g_dim;
    let gy = rect.y0 / g_dim;
    let g_idx = u64::from(gy) * u64::from(cols) + u64::from(gx);
    u32::try_from(1 + 3 * geometry.num_lf_groups() + 17 + g_idx).unwrap_or(u32::MAX)
}

/// Local-tree `LfGlobal` (single-section frames and the pre-4C path).
fn encode_lf_global_local(source: &ModularSource, geometry: &Geometry) -> Result<Vec<u8>> {
    source.validate()?;
    let mut w = BitWriter::new();

    // G.1.2: LfChannelDequantization is present whatever the encoding. Modular
    // mode never uses the weights, but the bit is still there.
    w.write_bool(true); // all_default

    // G.1.3: no global MA tree; this sub-bitstream carries its own.
    w.write_bool(false);

    write_modular_header(&mut w, &source.transforms, false, source.tree.wp_header())?;
    write_ma_tree_mode(&mut w, &source.tree, source.fast_lz77)?;

    // G.1.3: residual-code meta + channels that fit in group_dim.
    let part = partition_channels(source, geometry.group_dim());
    if part.lf_global.is_empty() {
        write_empty_residual_stream(&mut w, source.tree.num_contexts())?;
    } else {
        write_residual_payload_indices_stream(&mut w, source, &part.lf_global, None, 0)?;
    }

    w.zero_pad_to_byte();
    Ok(w.into_bytes())
}

/// Multi-section `LfGlobal` with G.1.3 global MA tree + shared residual tables.
///
/// # Errors
///
/// As [`encode_lf_global`].
pub fn encode_lf_global_with_global_tree(
    source: &ModularSource,
    geometry: &Geometry,
    model: &GlobalResidualModel,
) -> Result<Vec<u8>> {
    source.validate()?;
    let mut w = BitWriter::new();

    w.write_bool(true); // LfChannelDequantization all_default
    w.write_bool(true); // G.1.3 have global MA tree
    write_ma_tree_mode(&mut w, &source.tree, source.fast_lz77)?;
    model
        .tables
        .write_bundle(&mut w)
        .map_err(|_| EncodeError::unsupported("global residual D bundle", "C.2.1"))?;

    // GlobalModular sub-bitstream: tree comes from G.1.3.
    write_modular_header(&mut w, &source.transforms, true, source.tree.wp_header())?;
    let part = partition_channels(source, geometry.group_dim());
    let events = if part.lf_global.is_empty() {
        Vec::new()
    } else {
        collect_residuals_indices_stream(source, &part.lf_global, None, 0)?
    };
    let dist_mul = section_dist_multiplier(source, &part.lf_global, None);
    write_residual_stream_with_tables_dist_mode(
        &mut w,
        &model.tables,
        &events,
        dist_mul,
        source.fast_lz77,
    )?;

    w.zero_pad_to_byte();
    Ok(w.into_bytes())
}

/// Writes one LF-group modular section (18181-1 G.2.3).
///
/// # Errors
///
/// As [`encode_lf_global`].
pub fn encode_lf_group(source: &ModularSource, rect: Rect, geometry: &Geometry) -> Result<Vec<u8>> {
    encode_lf_group_local(source, rect, geometry)
}

fn encode_lf_group_local(
    source: &ModularSource,
    rect: Rect,
    geometry: &Geometry,
) -> Result<Vec<u8>> {
    source.validate()?;
    let part = partition_channels(source, geometry.group_dim());
    // 18181-1 H.1: when N == 0 the decoder takes no action and reads zero bits.
    if part.lf_group.is_empty() {
        return Ok(Vec::new());
    }
    let stream_idx = lf_group_stream_index(geometry, rect);
    let mut w = BitWriter::new();
    write_modular_header(&mut w, &[], false, source.tree.wp_header())?;
    write_ma_tree_mode(&mut w, &source.tree, source.fast_lz77)?;
    write_residual_payload_indices_stream(&mut w, source, &part.lf_group, Some(rect), stream_idx)?;
    w.zero_pad_to_byte();
    Ok(w.into_bytes())
}

/// LF-group section under a shared global tree (Phase 4C).
///
/// # Errors
///
/// As [`encode_lf_global`].
pub fn encode_lf_group_with_global_tree(
    source: &ModularSource,
    rect: Rect,
    geometry: &Geometry,
    model: &GlobalResidualModel,
) -> Result<Vec<u8>> {
    source.validate()?;
    let part = partition_channels(source, geometry.group_dim());
    // 18181-1 H.1: when N == 0 the decoder takes no action and reads zero bits.
    if part.lf_group.is_empty() {
        return Ok(Vec::new());
    }
    let stream_idx = lf_group_stream_index(geometry, rect);
    let mut w = BitWriter::new();
    write_modular_header(&mut w, &[], true, source.tree.wp_header())?;
    let events = collect_residuals_indices_stream(source, &part.lf_group, Some(rect), stream_idx)?;
    let dist_mul = section_dist_multiplier(source, &part.lf_group, Some(rect));
    write_residual_stream_with_tables_dist_mode(
        &mut w,
        &model.tables,
        &events,
        dist_mul,
        source.fast_lz77,
    )?;
    w.zero_pad_to_byte();
    Ok(w.into_bytes())
}

/// Writes one pass-group section (18181-1 G.4.2).
///
/// # Errors
///
/// As [`encode_lf_global`].
pub fn encode_group(source: &ModularSource, rect: Rect, geometry: &Geometry) -> Result<Vec<u8>> {
    encode_group_local(source, rect, geometry)
}

fn encode_group_local(source: &ModularSource, rect: Rect, geometry: &Geometry) -> Result<Vec<u8>> {
    source.validate()?;
    let part = partition_channels(source, geometry.group_dim());
    // 18181-1 H.1: when N == 0 the decoder takes no action and reads zero bits.
    if part.pass_group.is_empty() {
        return Ok(Vec::new());
    }
    let stream_idx = pass_group_stream_index(geometry, rect);
    let mut w = BitWriter::new();

    // A group sub-bitstream declares no transforms of its own: the channel
    // list it works on is the one LfGlobal already transformed.
    write_modular_header(&mut w, &[], false, source.tree.wp_header())?;
    write_ma_tree_mode(&mut w, &source.tree, source.fast_lz77)?;
    write_residual_payload_indices_stream(
        &mut w,
        source,
        &part.pass_group,
        Some(rect),
        stream_idx,
    )?;

    w.zero_pad_to_byte();
    Ok(w.into_bytes())
}

/// Computes the GCD of all non-zero sample magnitudes in `samples` (`0` when
/// all samples are `0`).
fn slice_abs_gcd(samples: &[i32]) -> u32 {
    fn gcd(mut a: u32, mut b: u32) -> u32 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }
    let mut g = 0u32;
    for &s in samples {
        let a = s.unsigned_abs();
        if a != 0 {
            g = if g == 0 { a } else { gcd(g, a) };
            if g == 1 {
                return 1;
            }
        }
    }
    g
}

/// Encodes one standalone extra-channel Modular sub-bitstream (18181-1 G.1.3 /
/// G.4.2, `use_global_tree = false`, no trailing byte alignment) into a
/// pre-encoded `(bytes, bit_len)` buffer.
///
/// Exploits constant-tile short-circuit (`Zero` + `offset`), exact lattice GCD
/// multipliers (e.g. `257` on 8→16-bit expanded alpha, `255`/`65535` on binary
/// cutouts, or closed-loop DPCM quantized alpha), sparse `Gradient` + LZ77, and
/// continuous-tone 4-leaf `Weighted` + LZ77.
pub(crate) fn encode_extra_channels_modular_rect(
    channels: &[(&[i32], u32, u32)],
) -> Result<(Vec<u8>, u64)> {
    if channels.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let Some(&(first_samples, width, height)) = channels.first() else {
        return Ok((Vec::new(), 0));
    };
    let expected = (width as usize).saturating_mul(height as usize);
    for &(samples, cw, ch) in channels {
        if cw != width || ch != height || samples.len() != expected {
            return Err(EncodeError::SampleCountMismatch {
                expected: u64::from(width).saturating_mul(u64::from(height)),
                found: u64::try_from(samples.len()).unwrap_or(u64::MAX),
            });
        }
    }

    let (tree, allow_lz77) = if channels.len() == 1 {
        let mut min_v = i32::MAX;
        let mut max_v = i32::MIN;
        for &s in first_samples {
            if s < min_v {
                min_v = s;
            }
            if s > max_v {
                max_v = s;
            }
        }
        if expected == 0 || min_v == max_v {
            let offset = if expected == 0 { 0 } else { min_v };
            (
                MaTree::single_leaf_scaled(Predictor::Zero, offset, 1)?,
                false,
            )
        } else {
            let g = slice_abs_gcd(first_samples);
            if g > 1 && g <= i32::MAX as u32 {
                // Every sample is an exact multiple of `g`, so `Gradient`
                // preserves the lattice step with zero drift (`offset = 0`,
                // `multiplier = g`).
                let base = if expected >= 1024 {
                    let thr = i32::try_from(g.saturating_mul(4)).unwrap_or(i32::MAX);
                    MaTree::binary_split(5, thr, Predictor::Gradient)
                } else {
                    MaTree::single_leaf(Predictor::Gradient)
                };
                (base.with_lattice_multipliers(0, g)?, true)
            } else {
                // Classify sparse/flat alpha masks vs continuous smooth alpha.
                let mut zero_diffs = 0usize;
                let mut total_diffs = 0usize;
                let step = (expected / 8192).max(1);
                let mut idx = 1usize;
                while idx < expected {
                    if first_samples.get(idx) == first_samples.get(idx - 1) {
                        zero_diffs += 1;
                    }
                    total_diffs += 1;
                    idx = idx.saturating_add(step);
                }
                let mostly_flat = total_diffs > 0
                    && zero_diffs.saturating_mul(4) >= total_diffs.saturating_mul(3);
                if mostly_flat || expected < 1024 {
                    let tree = if expected >= 1024 {
                        MaTree::binary_split(5, 4, Predictor::Gradient)
                    } else {
                        MaTree::single_leaf(Predictor::Gradient)
                    };
                    (tree, true)
                } else {
                    // 4-leaf Weighted tree split on H.5.1 `max_error` (prop 15).
                    let tree = MaTree::from_root(MaNode::Decision {
                        property: 15,
                        value: 32,
                        left: Box::new(MaNode::Decision {
                            property: 15,
                            value: 128,
                            left: Box::new(MaNode::Leaf {
                                predictor: Predictor::Weighted,
                                offset: 0,
                                multiplier: 1,
                                ctx_id: 0,
                            }),
                            right: Box::new(MaNode::Leaf {
                                predictor: Predictor::Weighted,
                                offset: 0,
                                multiplier: 1,
                                ctx_id: 0,
                            }),
                        }),
                        right: Box::new(MaNode::Decision {
                            property: 15,
                            value: 8,
                            left: Box::new(MaNode::Leaf {
                                predictor: Predictor::Weighted,
                                offset: 0,
                                multiplier: 1,
                                ctx_id: 0,
                            }),
                            right: Box::new(MaNode::Leaf {
                                predictor: Predictor::Weighted,
                                offset: 0,
                                multiplier: 1,
                                ctx_id: 0,
                            }),
                        }),
                    });
                    (tree, true)
                }
            }
        }
    } else {
        (MaTree::binary_split(5, 4, Predictor::Gradient), true)
    };

    let mut ch_planes = Vec::with_capacity(channels.len());
    for &(samples, _, _) in channels {
        ch_planes.push(samples.to_vec());
    }
    let mut source = ModularSource::direct(width, height, &ch_planes, false, tree, allow_lz77);
    source.fast_lz77 = true;
    let indices: Vec<usize> = (0..source.channels.len()).collect();
    let mut w = BitWriter::new();
    write_modular_header(&mut w, &[], false, source.tree.wp_header())?;
    write_ma_tree_mode(&mut w, &source.tree, true)?;
    write_residual_payload_indices_stream(&mut w, &source, &indices, None, 0)?;
    let bit_len = w.bit_len();
    Ok((w.into_bytes(), bit_len))
}

/// Pass-group section under a shared global tree (Phase 4C).
///
/// # Errors
///
/// As [`encode_lf_global`].
pub fn encode_group_with_global_tree(
    source: &ModularSource,
    rect: Rect,
    geometry: &Geometry,
    model: &GlobalResidualModel,
) -> Result<Vec<u8>> {
    source.validate()?;
    let part = partition_channels(source, geometry.group_dim());
    // 18181-1 H.1: when N == 0 the decoder takes no action and reads zero bits.
    if part.pass_group.is_empty() {
        return Ok(Vec::new());
    }
    let stream_idx = pass_group_stream_index(geometry, rect);
    let mut w = BitWriter::new();
    write_modular_header(&mut w, &[], true, source.tree.wp_header())?;
    let events =
        collect_residuals_indices_stream(source, &part.pass_group, Some(rect), stream_idx)?;
    let dist_mul = section_dist_multiplier(source, &part.pass_group, Some(rect));
    write_residual_stream_with_tables_dist_mode(
        &mut w,
        &model.tables,
        &events,
        dist_mul,
        source.fast_lz77,
    )?;
    w.zero_pad_to_byte();
    Ok(w.into_bytes())
}

/// Single-scan multi-section builder: collects `SectionResiduals` across the
/// frame **once**, then emits the local-tree `SectionStore` and (when
/// competitive) the global-tree `SectionStore` from those cached event streams
/// without re-scanning pixel planes.
///
/// Tracks whether any local section adopted LZ77 (`any_local_lz77`); when zero
/// sections benefit from LZ77 locally (continuous-tone photography), the
/// global residual model skips its redundant LZ77 trial, and when the global
/// model's estimated payload cannot beat `local_store` within a conservative
/// 6.25% + 512 B margin, global-section serialization is skipped altogether.
pub(crate) fn build_multi_section_stores_cached(
    source: &ModularSource,
    geometry: &Geometry,
    resources: crate::EncodeResources,
) -> Result<(
    crate::section::SectionStore,
    Option<crate::section::SectionStore>,
    u64,
)> {
    source.validate()?;
    let part = partition_channels(source, geometry.group_dim());
    let wp = source.tree.wp_header();
    let num_contexts = source.tree.num_contexts();
    let fast_lz77 = source.fast_lz77;
    let n_lf = usize::try_from(geometry.num_lf_groups()).unwrap_or(0);
    let n_pg = usize::try_from(geometry.num_groups()).unwrap_or(0);

    // Wave-streamed local-only fast path (`skip_global_store == true`): never
    // retain frame-wide `SectionResiduals` (`24 B/px`) across sections. Each
    // worker collects one section's residuals, serializes its compact section
    // byte stream (`~1-2 B/px`), and drops the residual events immediately.
    if source.skip_global_store {
        let mut local_store = crate::section::SectionStore::new();
        {
            let mut w = BitWriter::new();
            w.write_bool(true);
            w.write_bool(false);
            write_modular_header(&mut w, &source.transforms, false, wp)?;
            write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
            if part.lf_global.is_empty() {
                write_empty_residual_stream(&mut w, num_contexts)?;
            } else {
                let events = collect_residuals_indices_stream(source, &part.lf_global, None, 0)?;
                let dist_mul = section_dist_multiplier(source, &part.lf_global, None);
                write_ans_stream_mode(
                    &mut w,
                    num_contexts,
                    &events,
                    dist_mul,
                    source.allow_lz77,
                    fast_lz77,
                )?;
            }
            w.zero_pad_to_byte();
            local_store.push(w.into_bytes());
        }
        if part.lf_group.is_empty() {
            for _ in 0..n_lf {
                local_store.push_empty();
            }
        } else {
            let workers = resources.workers_for(n_lf);
            let bodies = crate::resources::ordered_map(n_lf, workers, |index| {
                let (x0, y0, width, height) = geometry
                    .lf_group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                    .ok_or_else(|| {
                        EncodeError::unsupported("an LF group index past the grid", "G.2")
                    })?;
                let rect = Rect {
                    x0,
                    y0,
                    width,
                    height,
                };
                let stream_idx = lf_group_stream_index(geometry, rect);
                let events = collect_residuals_indices_stream(
                    source,
                    &part.lf_group,
                    Some(rect),
                    stream_idx,
                )?;
                let dist_mul = section_dist_multiplier(source, &part.lf_group, Some(rect));
                let mut w = BitWriter::new();
                write_modular_header(&mut w, &[], false, wp)?;
                write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
                write_ans_stream_mode(
                    &mut w,
                    num_contexts,
                    &events,
                    dist_mul,
                    source.allow_lz77,
                    fast_lz77,
                )?;
                w.zero_pad_to_byte();
                Ok::<_, EncodeError>(w.into_bytes())
            })?;
            for b in bodies {
                local_store.push(b);
            }
        }
        local_store.push_empty(); // HfGlobal
        if part.pass_group.is_empty() {
            for _ in 0..n_pg {
                local_store.push_empty();
            }
        } else {
            let workers = resources.workers_for(n_pg);
            let bodies = crate::resources::ordered_map(n_pg, workers, |index| {
                let (x0, y0, width, height) = geometry
                    .group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                    .ok_or_else(|| {
                        EncodeError::unsupported("a group index past the grid", "G.4")
                    })?;
                let rect = Rect {
                    x0,
                    y0,
                    width,
                    height,
                };
                let stream_idx = pass_group_stream_index(geometry, rect);
                let events = collect_residuals_indices_stream(
                    source,
                    &part.pass_group,
                    Some(rect),
                    stream_idx,
                )?;
                let dist_mul = section_dist_multiplier(source, &part.pass_group, Some(rect));
                let mut w = BitWriter::new();
                write_modular_header(&mut w, &[], false, wp)?;
                write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
                write_ans_stream_mode(
                    &mut w,
                    num_contexts,
                    &events,
                    dist_mul,
                    source.allow_lz77,
                    fast_lz77,
                )?;
                w.zero_pad_to_byte();
                Ok::<_, EncodeError>(w.into_bytes())
            })?;
            for b in bodies {
                local_store.push(b);
            }
        }
        return Ok((local_store, None, 0));
    }

    // Wave-streamed 2-pass path for large multi-section frames (`> 262 KP`):
    // avoids holding `24 B/px` of `SectionResiduals` (`~370 MiB` at 15.5 MP)
    // live across the whole frame simultaneously, reducing peak Modular RSS to
    // `O(workers * group_dim^2)` (~6-16 MiB) bit-identically.
    let frame_pixels = u64::from(geometry.width()).saturating_mul(u64::from(geometry.height()));
    if source.global_only_store || frame_pixels > 262_144 {
        return build_multi_section_stores_streamed(source, geometry, &part, resources);
    }

    let lf_global_sec = SectionResiduals {
        events: if part.lf_global.is_empty() {
            Vec::new()
        } else {
            collect_residuals_indices_stream(source, &part.lf_global, None, 0)?
        },
        dist_multiplier: section_dist_multiplier(source, &part.lf_global, None),
    };

    let lf_secs: Vec<SectionResiduals> = if part.lf_group.is_empty() {
        Vec::new()
    } else {
        let workers = resources.workers_for(n_lf);
        crate::resources::ordered_map(n_lf, workers, |index| {
            let (x0, y0, width, height) = geometry
                .lf_group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| {
                    EncodeError::unsupported("an LF group index past the grid", "G.2")
                })?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = lf_group_stream_index(geometry, rect);
            Ok::<_, EncodeError>(SectionResiduals {
                events: collect_residuals_indices_stream(
                    source,
                    &part.lf_group,
                    Some(rect),
                    stream_idx,
                )?,
                dist_multiplier: section_dist_multiplier(source, &part.lf_group, Some(rect)),
            })
        })?
    };

    let pg_secs: Vec<SectionResiduals> = if part.pass_group.is_empty() {
        Vec::new()
    } else {
        let workers = resources.workers_for(n_pg);
        crate::resources::ordered_map(n_pg, workers, |index| {
            let (x0, y0, width, height) = geometry
                .group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4"))?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = pass_group_stream_index(geometry, rect);
            Ok::<_, EncodeError>(SectionResiduals {
                events: collect_residuals_indices_stream(
                    source,
                    &part.pass_group,
                    Some(rect),
                    stream_idx,
                )?,
                dist_multiplier: section_dist_multiplier(source, &part.pass_group, Some(rect)),
            })
        })?
    };

    // 1. Build local-tree SectionStore from cached events (no event clones!),
    //    tracking whether any section adopted LZ77 locally.
    let fast_lz77 = source.fast_lz77;
    let mut any_local_lz77 = false;
    let mut local_store = crate::section::SectionStore::new();
    {
        let mut w = BitWriter::new();
        w.write_bool(true);
        w.write_bool(false);
        write_modular_header(&mut w, &source.transforms, false, wp)?;
        write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
        if part.lf_global.is_empty() {
            write_empty_residual_stream(&mut w, num_contexts)?;
        } else if write_ans_stream_mode(
            &mut w,
            num_contexts,
            &lf_global_sec.events,
            lf_global_sec.dist_multiplier,
            source.allow_lz77,
            fast_lz77,
        )? {
            any_local_lz77 = true;
        }
        w.zero_pad_to_byte();
        local_store.push(w.into_bytes());
    }
    if part.lf_group.is_empty() {
        for _ in 0..n_lf {
            local_store.push_empty();
        }
    } else {
        let workers = resources.workers_for(n_lf);
        let bodies = crate::resources::ordered_map(n_lf, workers, |idx| {
            let sec = lf_secs.get(idx).ok_or_else(|| {
                EncodeError::unsupported("missing cached LF group residuals", "G.2.3")
            })?;
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], false, wp)?;
            write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
            let used_lz = write_ans_stream_mode(
                &mut w,
                num_contexts,
                &sec.events,
                sec.dist_multiplier,
                source.allow_lz77,
                fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>((w.into_bytes(), used_lz))
        })?;
        for (b, used_lz) in bodies {
            any_local_lz77 |= used_lz;
            local_store.push(b);
        }
    }
    local_store.push_empty(); // HfGlobal
    if part.pass_group.is_empty() {
        for _ in 0..n_pg {
            local_store.push_empty();
        }
    } else {
        let workers = resources.workers_for(n_pg);
        let bodies = crate::resources::ordered_map(n_pg, workers, |idx| {
            let sec = pg_secs.get(idx).ok_or_else(|| {
                EncodeError::unsupported("missing cached pass-group residuals", "G.4.2")
            })?;
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], false, wp)?;
            write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
            let used_lz = write_ans_stream_mode(
                &mut w,
                num_contexts,
                &sec.events,
                sec.dist_multiplier,
                source.allow_lz77,
                fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>((w.into_bytes(), used_lz))
        })?;
        for (b, used_lz) in bodies {
            any_local_lz77 |= used_lz;
            local_store.push(b);
        }
    }

    if source.skip_global_store {
        return Ok((local_store, None, 0));
    }

    // 2. Build global model from borrowed references to cached events (zero deep-clone).
    //    Only run the global LZ77 pass when at least one section adopted LZ77 locally.
    let model_started = crate::lossless::plan_diagnostics_enabled().then(std::time::Instant::now);
    let (tables, global_bits) = {
        let empty_sec = SectionResiduals {
            events: Vec::new(),
            dist_multiplier: 0,
        };
        let mut all_secs: Vec<&SectionResiduals> =
            Vec::with_capacity(1 + lf_secs.len() + pg_secs.len());
        if !part.lf_global.is_empty() {
            all_secs.push(&lf_global_sec);
        }
        for s in &lf_secs {
            all_secs.push(s);
        }
        for s in &pg_secs {
            all_secs.push(s);
        }
        if all_secs.is_empty() {
            all_secs.push(&empty_sec);
        }
        let model_workers = resources.workers_for(all_secs.len());
        select_global_residual_tables(
            num_contexts.max(1),
            &all_secs,
            source.allow_lz77 && any_local_lz77,
            fast_lz77,
            model_workers,
        )?
    };
    let model_ns = model_started
        .map(|s| u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0);

    // Early gate: if the global residual model's estimated byte count exceeds
    // the already-built `local_store` by more than 6.25% + 512 B, `global_store`
    // cannot win — skip serializing every global section.
    let local_bytes = u64::try_from(local_store.total_len()).unwrap_or(u64::MAX);
    let global_est_bytes = global_bits / 8;
    if global_est_bytes
        > local_bytes
            .saturating_add(local_bytes / 16)
            .saturating_add(512)
    {
        return Ok((local_store, None, model_ns));
    }

    // 3. Build global-tree SectionStore, dropping each residual buffer as soon as encoded.
    let mut global_store = crate::section::SectionStore::new();
    {
        let mut w = BitWriter::new();
        w.write_bool(true);
        w.write_bool(true);
        write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
        tables
            .write_bundle(&mut w)
            .map_err(|_| EncodeError::unsupported("global residual D bundle", "C.2.1"))?;
        write_modular_header(&mut w, &source.transforms, true, wp)?;
        write_residual_stream_with_tables_dist_mode(
            &mut w,
            &tables,
            &lf_global_sec.events,
            lf_global_sec.dist_multiplier,
            fast_lz77,
        )?;
        w.zero_pad_to_byte();
        global_store.push(w.into_bytes());
    }
    drop(lf_global_sec);
    if part.lf_group.is_empty() {
        for _ in 0..n_lf {
            global_store.push_empty();
        }
    } else {
        let workers = resources.workers_for(n_lf);
        let bodies = crate::resources::ordered_map(n_lf, workers, |idx| {
            let sec = lf_secs.get(idx).ok_or_else(|| {
                EncodeError::unsupported("missing cached LF group residuals", "G.2.3")
            })?;
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], true, wp)?;
            write_residual_stream_with_tables_dist_mode(
                &mut w,
                &tables,
                &sec.events,
                sec.dist_multiplier,
                fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>(w.into_bytes())
        })?;
        for b in bodies {
            global_store.push(b);
        }
    }
    drop(lf_secs);
    global_store.push_empty(); // HfGlobal
    if part.pass_group.is_empty() {
        for _ in 0..n_pg {
            global_store.push_empty();
        }
    } else {
        let workers = resources.workers_for(n_pg);
        let bodies = crate::resources::ordered_map(n_pg, workers, |idx| {
            let sec = pg_secs.get(idx).ok_or_else(|| {
                EncodeError::unsupported("missing cached pass-group residuals", "G.4.2")
            })?;
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], true, wp)?;
            write_residual_stream_with_tables_dist_mode(
                &mut w,
                &tables,
                &sec.events,
                sec.dist_multiplier,
                fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>(w.into_bytes())
        })?;
        for b in bodies {
            global_store.push(b);
        }
    }
    drop(pg_secs);

    Ok((local_store, Some(global_store), model_ns))
}

/// Memory-bounded 2-pass wave-streamed multi-section builder for frames larger
/// than `262 KP`: builds `local_store` and accumulates the frame-wide
/// `TokenCensus` section by section without holding all sections' `events`
/// simultaneously, then runs a streaming Pass 2 for `global_store` only if the
/// global model clears the `6.25% + 512 B` early gate. Bit-identical to
/// [`build_multi_section_stores_cached`].
#[allow(
    clippy::too_many_lines,
    reason = "self-contained wave-streamed mirror of build_multi_section_stores_cached"
)]
fn build_multi_section_stores_streamed(
    source: &ModularSource,
    geometry: &Geometry,
    part: &ChannelPartition,
    resources: crate::EncodeResources,
) -> Result<(
    crate::section::SectionStore,
    Option<crate::section::SectionStore>,
    u64,
)> {
    let wp = source.tree.wp_header();
    let num_contexts = source.tree.num_contexts().max(1);
    let fast_lz77 = source.fast_lz77;
    let n_lf = usize::try_from(geometry.num_lf_groups()).unwrap_or(0);
    let n_pg = usize::try_from(geometry.num_groups()).unwrap_or(0);

    let mut lit_census = TokenCensus::new(num_contexts)?;
    let mut any_lit = false;
    let mut any_local_lz77 = false;
    let mut nonempty_secs = 0usize;
    let mut empty_secs = 0usize;
    let mut local_store = crate::section::SectionStore::new();

    let global_only = source.global_only_store;

    // Pass 1a: lf_global
    if global_only {
        if !part.lf_global.is_empty() {
            let events = collect_residuals_indices_stream(source, &part.lf_global, None, 0)?;
            if events.is_empty() {
                empty_secs += 1;
            } else {
                nonempty_secs += 1;
                any_lit = true;
                for &(ctx, val) in &events {
                    lit_census.record(usize::from(ctx), val)?;
                }
            }
        }
    } else {
        let mut w = BitWriter::new();
        w.write_bool(true);
        w.write_bool(false);
        write_modular_header(&mut w, &source.transforms, false, wp)?;
        write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
        if part.lf_global.is_empty() {
            write_empty_residual_stream(&mut w, source.tree.num_contexts())?;
        } else {
            let events = collect_residuals_indices_stream(source, &part.lf_global, None, 0)?;
            let dist_mul = section_dist_multiplier(source, &part.lf_global, None);
            if events.is_empty() {
                empty_secs += 1;
            } else {
                nonempty_secs += 1;
                any_lit = true;
                for &(ctx, val) in &events {
                    lit_census.record(usize::from(ctx), val)?;
                }
            }
            if write_ans_stream_mode(
                &mut w,
                source.tree.num_contexts(),
                &events,
                dist_mul,
                source.allow_lz77,
                fast_lz77,
            )? {
                any_local_lz77 = true;
            }
        }
        w.zero_pad_to_byte();
        local_store.push(w.into_bytes());
    }

    // Pass 1b: lf_group sections (wave-streamed across workers)
    if part.lf_group.is_empty() {
        if !global_only {
            for _ in 0..n_lf {
                local_store.push_empty();
            }
        }
    } else {
        let workers = resources.workers_for(n_lf);
        let parts = crate::resources::ordered_map(n_lf, workers, |index| {
            let (x0, y0, width, height) = geometry
                .lf_group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| {
                    EncodeError::unsupported("an LF group index past the grid", "G.2")
                })?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = lf_group_stream_index(geometry, rect);
            let events =
                collect_residuals_indices_stream(source, &part.lf_group, Some(rect), stream_idx)?;
            let mut sec_census = TokenCensus::new(num_contexts)?;
            let nonempty = !events.is_empty();
            for &(ctx, val) in &events {
                sec_census.record(usize::from(ctx), val)?;
            }
            if global_only {
                return Ok::<_, EncodeError>((Vec::new(), sec_census, nonempty, false));
            }
            let dist_mul = section_dist_multiplier(source, &part.lf_group, Some(rect));
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], false, wp)?;
            write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
            let used_lz = write_ans_stream_mode(
                &mut w,
                source.tree.num_contexts(),
                &events,
                dist_mul,
                source.allow_lz77,
                fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>((w.into_bytes(), sec_census, nonempty, used_lz))
        })?;
        for (bytes, sec_census, nonempty, used_lz) in parts {
            if !global_only {
                local_store.push(bytes);
            }
            lit_census.merge_from(sec_census)?;
            if nonempty {
                nonempty_secs += 1;
                any_lit = true;
            } else {
                empty_secs += 1;
            }
            any_local_lz77 |= used_lz;
        }
    }

    if !global_only {
        local_store.push_empty(); // HfGlobal
    }

    // Pass 1c: pass_group sections (wave-streamed across workers)
    if part.pass_group.is_empty() {
        if !global_only {
            for _ in 0..n_pg {
                local_store.push_empty();
            }
        }
    } else {
        let workers = resources.workers_for(n_pg);
        let parts = crate::resources::ordered_map(n_pg, workers, |index| {
            let (x0, y0, width, height) = geometry
                .group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4"))?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = pass_group_stream_index(geometry, rect);
            let events =
                collect_residuals_indices_stream(source, &part.pass_group, Some(rect), stream_idx)?;
            let mut sec_census = TokenCensus::new(num_contexts)?;
            let nonempty = !events.is_empty();
            for &(ctx, val) in &events {
                sec_census.record(usize::from(ctx), val)?;
            }
            if global_only {
                return Ok::<_, EncodeError>((Vec::new(), sec_census, nonempty, false));
            }
            let dist_mul = section_dist_multiplier(source, &part.pass_group, Some(rect));
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], false, wp)?;
            write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
            let used_lz = write_ans_stream_mode(
                &mut w,
                source.tree.num_contexts(),
                &events,
                dist_mul,
                source.allow_lz77,
                fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>((w.into_bytes(), sec_census, nonempty, used_lz))
        })?;
        for (bytes, sec_census, nonempty, used_lz) in parts {
            if !global_only {
                local_store.push(bytes);
            }
            lit_census.merge_from(sec_census)?;
            if nonempty {
                nonempty_secs += 1;
                any_lit = true;
            } else {
                empty_secs += 1;
            }
            any_local_lz77 |= used_lz;
        }
    }

    if nonempty_secs == 0 && empty_secs == 0 {
        empty_secs = 1;
    }

    // Pass 1d: select global residual model from merged census (zero live SectionResiduals).
    let model_started = crate::lossless::plan_diagnostics_enabled().then(std::time::Instant::now);
    seed_empty_contexts(&mut lit_census, num_contexts, !any_lit);
    let (plain_tables, plain_bits_opt) = tables_from_plain_census(
        num_contexts,
        &lit_census,
        any_lit,
        nonempty_secs,
        empty_secs,
    )?;
    let plain_bits = plain_bits_opt.unwrap_or_else(|| {
        estimate_model_bits_from_census_sections(
            &plain_tables,
            &lit_census,
            None,
            0,
            nonempty_secs,
            empty_secs,
        )
        .unwrap_or(u64::MAX / 4)
    });

    let (tables, global_bits) = if source.allow_lz77 && (global_only || any_local_lz77) && any_lit {
        if let Ok((lz_tables, lz_bits)) = tables_from_lz77_streamed(
            source,
            geometry,
            part,
            num_contexts,
            &lit_census,
            nonempty_secs,
            empty_secs,
            resources,
            fast_lz77,
        ) && lz_bits < plain_bits
        {
            (lz_tables, lz_bits)
        } else {
            (plain_tables, plain_bits)
        }
    } else {
        (plain_tables, plain_bits)
    };
    let model_ns = model_started
        .map(|s| u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0);

    // Same 6.25% + 512 B early gate as `build_multi_section_stores_cached`
    // (skipped when `global_only_store == true` since `local_store` was not built).
    if !global_only {
        let local_bytes = u64::try_from(local_store.total_len()).unwrap_or(u64::MAX);
        let global_est_bytes = global_bits / 8;
        if global_est_bytes
            > local_bytes
                .saturating_add(local_bytes / 16)
                .saturating_add(512)
        {
            return Ok((local_store, None, model_ns));
        }
    }

    // Pass 2: wave-streamed global-tree SectionStore (each section's events
    // dropped immediately after encoding into `Vec<u8>`).
    let mut global_store = crate::section::SectionStore::new();
    {
        let mut w = BitWriter::new();
        w.write_bool(true);
        w.write_bool(true);
        write_ma_tree_mode(&mut w, &source.tree, fast_lz77)?;
        tables
            .write_bundle(&mut w)
            .map_err(|_| EncodeError::unsupported("global residual D bundle", "C.2.1"))?;
        write_modular_header(&mut w, &source.transforms, true, wp)?;
        if !part.lf_global.is_empty() {
            let events = collect_residuals_indices_stream(source, &part.lf_global, None, 0)?;
            let dist_mul = section_dist_multiplier(source, &part.lf_global, None);
            write_residual_stream_with_tables_dist_mode(
                &mut w, &tables, &events, dist_mul, fast_lz77,
            )?;
        } else {
            write_residual_stream_with_tables_dist_mode(&mut w, &tables, &[], 0, fast_lz77)?;
        }
        w.zero_pad_to_byte();
        global_store.push(w.into_bytes());
    }
    if part.lf_group.is_empty() {
        for _ in 0..n_lf {
            global_store.push_empty();
        }
    } else {
        let workers = resources.workers_for(n_lf);
        let bodies = crate::resources::ordered_map(n_lf, workers, |index| {
            let (x0, y0, width, height) = geometry
                .lf_group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| {
                    EncodeError::unsupported("an LF group index past the grid", "G.2")
                })?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = lf_group_stream_index(geometry, rect);
            let events =
                collect_residuals_indices_stream(source, &part.lf_group, Some(rect), stream_idx)?;
            let dist_mul = section_dist_multiplier(source, &part.lf_group, Some(rect));
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], true, wp)?;
            write_residual_stream_with_tables_dist_mode(
                &mut w, &tables, &events, dist_mul, fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>(w.into_bytes())
        })?;
        for b in bodies {
            global_store.push(b);
        }
    }
    global_store.push_empty(); // HfGlobal
    if part.pass_group.is_empty() {
        for _ in 0..n_pg {
            global_store.push_empty();
        }
    } else {
        let workers = resources.workers_for(n_pg);
        let bodies = crate::resources::ordered_map(n_pg, workers, |index| {
            let (x0, y0, width, height) = geometry
                .group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4"))?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = pass_group_stream_index(geometry, rect);
            let events =
                collect_residuals_indices_stream(source, &part.pass_group, Some(rect), stream_idx)?;
            let dist_mul = section_dist_multiplier(source, &part.pass_group, Some(rect));
            let mut w = BitWriter::new();
            write_modular_header(&mut w, &[], true, wp)?;
            write_residual_stream_with_tables_dist_mode(
                &mut w, &tables, &events, dist_mul, fast_lz77,
            )?;
            w.zero_pad_to_byte();
            Ok::<_, EncodeError>(w.into_bytes())
        })?;
        for b in bodies {
            global_store.push(b);
        }
    }

    if global_only {
        Ok((global_store, None, model_ns))
    } else {
        Ok((local_store, Some(global_store), model_ns))
    }
}

/// Census-only plain global table builder for large frames (`total_events > 4096`),
/// bit-identical to [`tables_from_plain_events`] without holding `SectionResiduals`.
fn tables_from_plain_census(
    num_contexts: usize,
    census: &TokenCensus,
    any: bool,
    nonempty_secs: usize,
    empty_secs: usize,
) -> Result<(EntropyTables, Option<u64>)> {
    let num_contexts = num_contexts.max(1);
    let config = best_hybrid_config(census, num_contexts, None)?;
    let id_plan = EncoderPlan::identity(num_contexts, CodingMode::Ans, config)?;
    let mut best = EntropyTables::build(&id_plan, census)
        .map_err(|_| EncodeError::unsupported("shared plain residual tables", "C.2.1"))?;

    if num_contexts == 1 {
        return Ok((best, None));
    }

    let price_plain = |tables: &EntropyTables| -> u64 {
        estimate_model_bits_from_census_sections(tables, census, None, 0, nonempty_secs, empty_secs)
            .unwrap_or(u64::MAX / 4)
    };
    let mut best_bits = price_plain(&best);

    let (cluster_map, num_clusters) = cluster_residual_contexts(census, num_contexts);
    if let Ok(cmap) = ContextMap::new(cluster_map.clone()) {
        let mut cluster_census = TokenCensus::new(num_clusters)?;
        for ctx in 0..num_contexts {
            let cl = usize::from(cluster_map.get(ctx).copied().unwrap_or(0));
            if let Some(hist) = census.context(ctx) {
                for (val, cnt) in hist.iter() {
                    cluster_census.record_many(cl, val, cnt)?;
                }
            }
        }
        seed_empty_contexts(&mut cluster_census, num_clusters, !any);
        let configs: Vec<HybridUintConfig> = (0..num_clusters)
            .map(|cl| best_hybrid_config_for_ctx(&cluster_census, cl).unwrap_or(config))
            .collect();
        let cl_plan = EncoderPlan {
            mode: CodingMode::Ans,
            context_map: cmap,
            context_map_form: ContextMapForm::Auto,
            configs,
            log_alphabet_size: None,
            lz77: None,
        };
        if let Ok(cl_tables) = EntropyTables::build(&cl_plan, census) {
            let bits = price_plain(&cl_tables);
            if bits < best_bits {
                best_bits = bits;
                best = cl_tables;
            }
        }
    }
    Ok((best, Some(best_bits)))
}

/// Wave-streamed global LZ77 table builder for large frames (`total_events > 4096`):
/// regenerates and immediately drops each section's residuals + LZ77 events inside
/// worker closures, producing bit-identical `EntropyTables` to [`tables_from_lz77_events`].
#[allow(clippy::too_many_arguments)]
fn tables_from_lz77_streamed(
    source: &ModularSource,
    geometry: &Geometry,
    part: &ChannelPartition,
    num_contexts: usize,
    lit_census: &TokenCensus,
    nonempty_secs: usize,
    empty_secs: usize,
    resources: crate::EncodeResources,
    fast_lz77: bool,
) -> Result<(EntropyTables, u64)> {
    let num_contexts = num_contexts.max(1);
    let config = best_hybrid_config(lit_census, num_contexts, None)?;
    let max_lit_token = max_token_in_census(lit_census, num_contexts, &config)?;
    let min_symbol = choose_min_symbol(max_lit_token).ok_or_else(|| {
        EncodeError::unsupported(
            "residual tokens too large for ANS LZ77 min_symbol",
            "Table C.1",
        )
    })?;
    let max_length = RESIDUAL_LZ77_MAX_LENGTH;
    let lz77 = residual_lz77_params(min_symbol)?;
    let dist_ctx = num_contexts;
    let num_dist = num_contexts + 1;

    let mut census = TokenCensus::new(num_dist)?;
    let mut len_tok_counts: Vec<Vec<u64>> = vec![Vec::new(); num_contexts];
    let mut len_extra_bits = 0u64;
    let mut any_copy = false;

    let accum_events = |events: &[(u16, u32)],
                        dist_mul: u32,
                        c: &mut TokenCensus,
                        ltc: &mut [Vec<u64>],
                        lex: &mut u64,
                        ac: &mut bool|
     -> Result<()> {
        if events.is_empty() {
            return Ok(());
        }
        let coded = greedy_lz77_events_mode(
            events,
            RESIDUAL_LZ77_MIN_LENGTH,
            max_length,
            dist_mul,
            fast_lz77,
        );
        for ev in &coded {
            match *ev {
                LzEvent::Lit { ctx, value } => c.record(usize::from(ctx), value)?,
                LzEvent::Copy {
                    ctx,
                    length,
                    raw_distance,
                } => {
                    let ctx = usize::from(ctx);
                    *ac = true;
                    let length_tok = lz77.tokenize_length(length)?;
                    c.record_token(ctx, length_tok.token)?;
                    c.record(dist_ctx, raw_distance)?;
                    if let Some(slot) = ltc.get_mut(ctx) {
                        let tok = length_tok.token as usize;
                        if slot.len() <= tok {
                            slot.resize(tok + 1, 0);
                        }
                        if let Some(entry) = slot.get_mut(tok) {
                            *entry = entry.saturating_add(1);
                        }
                    }
                    *lex = lex.saturating_add(u64::from(length_tok.extra_bits));
                }
            }
        }
        Ok(())
    };

    if !part.lf_global.is_empty() {
        let events = collect_residuals_indices_stream(source, &part.lf_global, None, 0)?;
        let dist_mul = section_dist_multiplier(source, &part.lf_global, None);
        accum_events(
            &events,
            dist_mul,
            &mut census,
            &mut len_tok_counts,
            &mut len_extra_bits,
            &mut any_copy,
        )?;
    }

    let n_lf = usize::try_from(geometry.num_lf_groups()).unwrap_or(0);
    if !part.lf_group.is_empty() {
        let workers = resources.workers_for(n_lf);
        let parts = crate::resources::ordered_map(n_lf, workers, |index| {
            let (x0, y0, width, height) = geometry
                .lf_group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| {
                    EncodeError::unsupported("an LF group index past the grid", "G.2")
                })?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = lf_group_stream_index(geometry, rect);
            let events =
                collect_residuals_indices_stream(source, &part.lf_group, Some(rect), stream_idx)?;
            let dist_mul = section_dist_multiplier(source, &part.lf_group, Some(rect));
            let mut c = TokenCensus::new(num_dist)?;
            let mut ltc = vec![Vec::new(); num_contexts];
            let mut lex = 0u64;
            let mut ac = false;
            accum_events(&events, dist_mul, &mut c, &mut ltc, &mut lex, &mut ac)?;
            Ok::<_, EncodeError>((c, ltc, lex, ac))
        })?;
        for (c, ltc, lex, ac) in parts {
            census.merge_from(c)?;
            for (dst, src) in len_tok_counts.iter_mut().zip(ltc) {
                if dst.len() < src.len() {
                    dst.resize(src.len(), 0);
                }
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = d.saturating_add(s);
                }
            }
            len_extra_bits = len_extra_bits.saturating_add(lex);
            any_copy |= ac;
        }
    }

    let n_pg = usize::try_from(geometry.num_groups()).unwrap_or(0);
    if !part.pass_group.is_empty() {
        let workers = resources.workers_for(n_pg);
        let parts = crate::resources::ordered_map(n_pg, workers, |index| {
            let (x0, y0, width, height) = geometry
                .group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4"))?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = pass_group_stream_index(geometry, rect);
            let events =
                collect_residuals_indices_stream(source, &part.pass_group, Some(rect), stream_idx)?;
            let dist_mul = section_dist_multiplier(source, &part.pass_group, Some(rect));
            let mut c = TokenCensus::new(num_dist)?;
            let mut ltc = vec![Vec::new(); num_contexts];
            let mut lex = 0u64;
            let mut ac = false;
            accum_events(&events, dist_mul, &mut c, &mut ltc, &mut lex, &mut ac)?;
            Ok::<_, EncodeError>((c, ltc, lex, ac))
        })?;
        for (c, ltc, lex, ac) in parts {
            census.merge_from(c)?;
            for (dst, src) in len_tok_counts.iter_mut().zip(ltc) {
                if dst.len() < src.len() {
                    dst.resize(src.len(), 0);
                }
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = d.saturating_add(s);
                }
            }
            len_extra_bits = len_extra_bits.saturating_add(lex);
            any_copy |= ac;
        }
    }

    if !any_copy {
        return Err(EncodeError::unsupported(
            "joint residual LZ77 found no copies",
            "C.3.3",
        ));
    }
    seed_empty_contexts(&mut census, num_dist, false);

    let price_lz = |tables: &EntropyTables| -> u64 {
        estimate_model_bits_from_census_sections(
            tables,
            &census,
            Some(&len_tok_counts),
            len_extra_bits,
            nonempty_secs,
            empty_secs,
        )
        .unwrap_or(u64::MAX / 4)
    };

    let shared_plan = EncoderPlan::identity_with_lz77(num_contexts, CodingMode::Ans, config, lz77)
        .map_err(|_| EncodeError::unsupported("shared LZ77 residual tables", "Table C.1"))?;
    let mut best_tables = EntropyTables::build(&shared_plan, &census)
        .map_err(|_| EncodeError::unsupported("shared LZ77 residual tables build", "C.2.1"))?;
    let mut best_bits = price_lz(&best_tables);

    if !fast_lz77 {
        let dist_config = best_hybrid_config_for_ctx(&census, dist_ctx).unwrap_or(config);
        if let Ok(ded_plan) = EncoderPlan::identity_with_dedicated_lz77(
            num_contexts,
            CodingMode::Ans,
            config,
            dist_config,
            lz77,
        ) && let Ok(ded_tables) = EntropyTables::build(&ded_plan, &census)
        {
            let bits = price_lz(&ded_tables);
            if bits < best_bits {
                best_bits = bits;
                best_tables = ded_tables;
            }
        }
        if num_contexts > 1 {
            let (mut cluster_map, num_lit_clusters) =
                cluster_residual_contexts(&census, num_contexts);
            if num_lit_clusters < 255
                && let Ok(dist_cl) = u8::try_from(num_lit_clusters)
            {
                cluster_map.push(dist_cl);
                let total_clusters = num_lit_clusters + 1;
                if let Ok(cmap) = ContextMap::new(cluster_map.clone()) {
                    let mut cluster_census = TokenCensus::new(total_clusters)?;
                    for ctx in 0..num_dist {
                        let cl = usize::from(cluster_map.get(ctx).copied().unwrap_or(0));
                        if let Some(hist) = census.context(ctx) {
                            for (val, cnt) in hist.iter() {
                                cluster_census.record_many(cl, val, cnt)?;
                            }
                        }
                    }
                    seed_empty_contexts(&mut cluster_census, total_clusters, false);
                    let mut configs: Vec<HybridUintConfig> = (0..num_lit_clusters)
                        .map(|cl| {
                            best_hybrid_config_for_ctx_capped(&cluster_census, cl, min_symbol)
                                .unwrap_or(config)
                        })
                        .collect();
                    configs.push(dist_config);
                    let cl_plan = EncoderPlan {
                        mode: CodingMode::Ans,
                        context_map: cmap,
                        context_map_form: ContextMapForm::Auto,
                        configs,
                        log_alphabet_size: None,
                        lz77: Some(lz77),
                    };
                    if let Ok(cl_tables) = EntropyTables::build(&cl_plan, &census) {
                        let bits = price_lz(&cl_tables);
                        if bits < best_bits {
                            best_bits = bits;
                            best_tables = cl_tables;
                        }
                    }
                }
            }
        }
    }
    Ok((best_tables, best_bits))
}

/// Encodes every section of `source` into the smaller of the local-tree and
/// G.1.3 global-tree [`crate::section::SectionStore`] representations (or the
/// single `lf_global` section on single-section frames).
pub(crate) fn build_best_sections(
    source: &ModularSource,
    geometry: &Geometry,
    resources: crate::EncodeResources,
) -> Result<crate::section::SectionStore> {
    if geometry.is_single_section() {
        let mut store = crate::section::SectionStore::new();
        store.push(encode_lf_global(source, geometry)?);
        return Ok(store);
    }

    let diagnostics = crate::lossless::plan_diagnostics_enabled();
    let started = diagnostics.then(std::time::Instant::now);
    let (local, global_opt, model_ns) =
        build_multi_section_stores_cached(source, geometry, resources)?;
    let total_ns = started
        .map(|s| u64::try_from(s.elapsed().as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    if diagnostics {
        crate::lossless::note_global_model_time(model_ns);
        let global_bytes = global_opt.as_ref().map_or(0, |g| g.total_len());
        let half_ns = if global_opt.is_some() {
            total_ns.saturating_sub(model_ns) / 2
        } else {
            total_ns.saturating_sub(model_ns)
        };
        let global_sec_ns = if global_opt.is_some() {
            model_ns.saturating_add(half_ns)
        } else {
            model_ns
        };
        crate::lossless::note_section_candidates(
            half_ns,
            global_sec_ns,
            local.total_len(),
            global_bytes,
        );
    }
    match global_opt {
        Some(global) if global.total_len() <= local.total_len() => Ok(global),
        _ => Ok(local),
    }
}

/// Exact multi-section residual bit price (`min(local, global_residual_model)`),
/// collecting section residuals **once** so Stage-C finalist ranking matches
/// `build_best_sections`'s global-vs-local adoption gate.
pub(crate) fn exact_multi_section_residual_bits(
    source: &ModularSource,
    geometry: &Geometry,
    workers: usize,
) -> Result<u64> {
    let resources = if workers <= 1 {
        crate::EncodeResources::serial()
    } else {
        crate::EncodeResources::groups(workers)
    };
    let section_events = collect_all_section_residuals(source, geometry, resources)?;
    let section_refs: Vec<&SectionResiduals> = section_events.iter().collect();
    let num_contexts = source.tree.num_contexts().max(1);
    let sec_workers = resources.workers_for(section_refs.len());

    // 1. Local per-section residual streams first so we know whether any
    //    section benefited from LZ77 before pricing the shared global model.
    let tree_bits = ma_tree_bit_cost_mode(&source.tree, source.fast_lz77).unwrap_or(0);
    let local_parts = map_section_chunks(&section_refs, sec_workers, |chunk| {
        let mut sum = 0u64;
        let mut chunk_lz = false;
        for sec in chunk {
            let mut w = BitWriter::counting();
            let used_lz = write_ans_stream_mode(
                &mut w,
                num_contexts,
                &sec.events,
                sec.dist_multiplier,
                source.allow_lz77,
                source.fast_lz77,
            )?;
            chunk_lz |= used_lz;
            sum = sum.saturating_add(w.bit_len());
        }
        Ok((sum, chunk_lz))
    })?;
    let extra_trees = u64::try_from(section_refs.len().saturating_sub(1))
        .unwrap_or(0)
        .saturating_mul(tree_bits);
    let mut any_local_lz77 = false;
    let mut local_bits = extra_trees;
    for (part_bits, part_lz) in local_parts {
        any_local_lz77 |= part_lz;
        local_bits = local_bits.saturating_add(part_bits);
    }

    // 2. Shared global residual D bundle + per-section streams (LZ77 gated by
    //    `any_local_lz77`).
    let (_, global_bits) = select_global_residual_tables(
        num_contexts,
        &section_refs,
        source.allow_lz77 && any_local_lz77,
        source.fast_lz77,
        sec_workers,
    )?;

    Ok(global_bits.min(local_bits))
}

/// Builds residual tables from every modular residual stream in the frame.
///
/// Used only on multi-section emission. Tries plain ANS and joint residual
/// LZ77 (per-section matches, shared Table C.1); keeps the shorter model.
///
/// # Errors
///
/// Residual collection or entropy-table construction failures.
pub fn build_global_residual_model(
    source: &ModularSource,
    geometry: &Geometry,
) -> Result<GlobalResidualModel> {
    build_global_residual_model_with_resources(source, geometry, crate::EncodeResources::serial())
}

/// Builds the shared residual model while collecting independent section
/// events on the request's worker budget. Results remain in section order, so
/// histogram sums, LZ77 section boundaries, tie behavior, and output bytes do
/// not depend on scheduling.
pub(crate) fn build_global_residual_model_with_resources(
    source: &ModularSource,
    geometry: &Geometry,
    resources: crate::EncodeResources,
) -> Result<GlobalResidualModel> {
    source.validate()?;
    let section_events = collect_all_section_residuals(source, geometry, resources)?;
    let section_refs: Vec<&SectionResiduals> = section_events.iter().collect();
    let num_contexts = source.tree.num_contexts().max(1);
    let workers = resources.workers_for(section_refs.len());
    let (tables, _) = select_global_residual_tables(
        num_contexts,
        &section_refs,
        source.allow_lz77,
        source.fast_lz77,
        workers,
    )?;
    Ok(GlobalResidualModel { tables })
}

/// Selects the shorter global residual model (plain vs joint LZ77) with a
/// single literal census and at most one LZ77 pass across `sections`,
/// returning both the chosen [`EntropyTables`] and its bit price.
fn select_global_residual_tables(
    num_contexts: usize,
    sections: &[&SectionResiduals],
    allow_lz77: bool,
    fast_lz77: bool,
    workers: usize,
) -> Result<(EntropyTables, u64)> {
    let num_contexts = num_contexts.max(1);
    let total_events: usize = sections.iter().map(|s| s.events.len()).sum();
    let (mut lit_census, any_lit) = merged_literal_census(num_contexts, sections, workers)?;
    seed_empty_contexts(&mut lit_census, num_contexts, !any_lit);

    let (plain, plain_bits_opt) =
        tables_from_plain_events(num_contexts, sections, &lit_census, any_lit, workers)?;
    let resolve_plain_bits = |opt: Option<u64>| -> u64 {
        opt.unwrap_or_else(|| {
            if total_events <= 4096 {
                residual_model_bits(&plain, sections, false, false, workers)
            } else {
                estimate_model_bits_from_census(&plain, &lit_census, None, 0, sections)
                    .unwrap_or(u64::MAX / 4)
            }
        })
    };

    if allow_lz77
        && let Ok((lz, lz_bits)) = tables_from_lz77_events(
            num_contexts,
            sections,
            &lit_census,
            any_lit,
            workers,
            fast_lz77,
        )
    {
        let plain_bits = resolve_plain_bits(plain_bits_opt);
        if lz_bits < plain_bits {
            return Ok((lz, lz_bits));
        }
        return Ok((plain, plain_bits));
    }

    let plain_bits = resolve_plain_bits(plain_bits_opt);
    Ok((plain, plain_bits))
}

/// Splits `sections` into at most `workers` contiguous chunks, maps each
/// chunk with `f` on the worker pool, and returns the results in chunk
/// order.
///
/// The model-building passes below are per-section and independent; what
/// they reduce to — census counts and bit lengths — are integer sums. Each
/// chunk visits its sections in order and the chunks are reduced in order,
/// so the first error in section order is still the one reported, and the
/// sums (hence the tables and the bytes) cannot depend on the worker count
/// (Contract A).
fn map_section_chunks<T, F>(sections: &[&SectionResiduals], workers: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(&[&SectionResiduals]) -> Result<T> + Sync,
{
    let chunk = sections.len().div_ceil(workers.max(1)).max(1);
    let chunks: Vec<&[&SectionResiduals]> = sections.chunks(chunk).collect();
    crate::resources::ordered_map(chunks.len(), workers, |index| {
        f(chunks.get(index).copied().unwrap_or(&[]))
    })
}

/// One residual stream's `(context, value)` sequence plus its distance multiplier.
/// Contexts are compact `u16` indices (8 B per event instead of 16 B on 64-bit
/// hosts), halving Modular peak residual RSS bit-identically.
struct SectionResiduals {
    events: Vec<(u16, u32)>,
    dist_multiplier: u32,
}

fn collect_all_section_residuals(
    source: &ModularSource,
    geometry: &Geometry,
    resources: crate::EncodeResources,
) -> Result<Vec<SectionResiduals>> {
    let part = partition_channels(source, geometry.group_dim());
    let mut out = Vec::new();

    if !part.lf_global.is_empty() {
        out.push(SectionResiduals {
            events: collect_residuals_indices_stream(source, &part.lf_global, None, 0)?,
            dist_multiplier: section_dist_multiplier(source, &part.lf_global, None),
        });
    }

    if !part.lf_group.is_empty() {
        let n_lf = usize::try_from(geometry.num_lf_groups()).unwrap_or(0);
        let workers = resources.workers_for(n_lf);
        let sections = crate::resources::ordered_map(n_lf, workers, |index| {
            let (x0, y0, width, height) = geometry
                .lf_group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| {
                    EncodeError::unsupported("an LF group index past the grid", "G.2")
                })?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = lf_group_stream_index(geometry, rect);
            Ok::<_, EncodeError>(SectionResiduals {
                events: collect_residuals_indices_stream(
                    source,
                    &part.lf_group,
                    Some(rect),
                    stream_idx,
                )?,
                dist_multiplier: section_dist_multiplier(source, &part.lf_group, Some(rect)),
            })
        })?;
        out.extend(sections);
    }

    if !part.pass_group.is_empty() {
        let n_pg = usize::try_from(geometry.num_groups()).unwrap_or(0);
        let workers = resources.workers_for(n_pg);
        let sections = crate::resources::ordered_map(n_pg, workers, |index| {
            let (x0, y0, width, height) = geometry
                .group_rect(u64::try_from(index).unwrap_or(u64::MAX))
                .ok_or_else(|| EncodeError::unsupported("a group index past the grid", "G.4"))?;
            let rect = Rect {
                x0,
                y0,
                width,
                height,
            };
            let stream_idx = pass_group_stream_index(geometry, rect);
            Ok::<_, EncodeError>(SectionResiduals {
                events: collect_residuals_indices_stream(
                    source,
                    &part.pass_group,
                    Some(rect),
                    stream_idx,
                )?,
                dist_multiplier: section_dist_multiplier(source, &part.pass_group, Some(rect)),
            })
        })?;
        out.extend(sections);
    }

    // Always at least one residual stream (possibly empty) so tables seed.
    if out.is_empty() {
        out.push(SectionResiduals {
            events: Vec::new(),
            dist_multiplier: 0,
        });
    }
    Ok(out)
}

/// One chunk's literal census: every `(ctx, value)` event recorded in
/// section order, plus whether there was any event at all.
fn literal_census(
    num_contexts: usize,
    sections: &[&SectionResiduals],
) -> Result<(TokenCensus, bool)> {
    let mut census = TokenCensus::new(num_contexts)?;
    let mut any = false;
    for sec in sections {
        for &(ctx, value) in &sec.events {
            census.record(usize::from(ctx), value)?;
            any = true;
        }
    }
    Ok((census, any))
}

/// The literal census of every section, built per chunk and merged in order.
fn merged_literal_census(
    num_contexts: usize,
    sections: &[&SectionResiduals],
    workers: usize,
) -> Result<(TokenCensus, bool)> {
    let mut census = TokenCensus::new(num_contexts)?;
    let mut any = false;
    for (part, part_any) in map_section_chunks(sections, workers, |chunk| {
        literal_census(num_contexts, chunk)
    })? {
        census.merge_from(part)?;
        any |= part_any;
    }
    Ok((census, any))
}

/// Deterministic (Contract A) bit-length price for `tables` over a precomputed
/// `TokenCensus` (plus optional per-context LZ77 length-token counts and extra
/// bits), using exact bundle header bits + exact `Histogram::from_counts` (ANS)
/// or `PrefixEncoder::from_counts` (Prefix) symbol costs + exact extra bits.
fn estimate_model_bits_from_census(
    tables: &EntropyTables,
    census: &TokenCensus,
    len_tok_counts: Option<&[Vec<u64>]>,
    len_extra_bits: u64,
    sections: &[&SectionResiduals],
) -> Result<u64> {
    let nonempty_secs = sections.iter().filter(|s| !s.events.is_empty()).count();
    let empty_secs = sections.len().saturating_sub(nonempty_secs);
    estimate_model_bits_from_census_sections(
        tables,
        census,
        len_tok_counts,
        len_extra_bits,
        nonempty_secs,
        empty_secs,
    )
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "census bit pricing sums non-negative counts well inside f64 exact range"
)]
fn estimate_model_bits_from_census_sections(
    tables: &EntropyTables,
    census: &TokenCensus,
    len_tok_counts: Option<&[Vec<u64>]>,
    len_extra_bits: u64,
    nonempty_secs: usize,
    empty_secs: usize,
) -> Result<u64> {
    let bundle_bits = tables_bundle_bit_len(tables);
    let cmap = tables.context_map();
    let num_dist = cmap.num_dist();
    let num_clusters = cmap.num_clusters();

    let mut counts: Vec<Vec<u64>> = vec![Vec::new(); num_clusters];
    let mut val_extra_bits = 0u64;
    for ctx in 0..num_dist {
        let cl = cmap.cluster_of(ctx)?;
        let config = tables
            .config(cl)
            .ok_or_else(|| EncodeError::unsupported("missing cluster hybrid config", "C.2.1"))?;
        let Some(slot) = counts.get_mut(cl) else {
            continue;
        };
        if let Some(hist) = census.context(ctx) {
            for (value, count) in hist.iter() {
                let split = config.tokenize(value)?;
                let tok = split.token as usize;
                if slot.len() <= tok {
                    slot.resize(tok + 1, 0);
                }
                if let Some(entry) = slot.get_mut(tok) {
                    *entry = entry.saturating_add(count);
                }
                val_extra_bits = val_extra_bits
                    .saturating_add(count.saturating_mul(u64::from(split.extra_bits)));
            }
        }
        if let Some(len_counts) = len_tok_counts.and_then(|v| v.get(ctx)) {
            for (tok, &count) in len_counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                if slot.len() <= tok {
                    slot.resize(tok + 1, 0);
                }
                if let Some(entry) = slot.get_mut(tok) {
                    *entry = entry.saturating_add(count);
                }
            }
        }
    }

    if tables.uses_prefix_code() {
        let mut sym_bits = 0u64;
        for cluster_counts in &counts {
            let mut padded = cluster_counts.clone();
            if padded.is_empty() {
                padded.push(0);
            }
            let pref = PrefixEncoder::from_counts(&padded)?;
            for (tok, &c) in padded.iter().enumerate() {
                if c > 0 {
                    let tok_u32 = u32::try_from(tok).unwrap_or(u32::MAX);
                    sym_bits = sym_bits
                        .saturating_add(c.saturating_mul(u64::from(pref.code_length(tok_u32))));
                }
            }
        }
        return Ok(bundle_bits
            .saturating_add(sym_bits)
            .saturating_add(val_extra_bits)
            .saturating_add(len_extra_bits));
    }

    let log_alpha = tables.log_alphabet_size();
    let mut sym_bits_f64 = 0.0f64;
    for cluster_counts in &counts {
        let hist = Histogram::from_counts(cluster_counts, log_alpha)?;
        let probs = hist.probabilities();
        for (tok, &c) in cluster_counts.iter().enumerate() {
            if c > 0 {
                let p = probs.get(tok).copied().unwrap_or(1).max(1);
                sym_bits_f64 += (c as f64) * (12.0 - f64::from(p).log2());
            }
        }
    }
    let sym_bits = if sym_bits_f64.is_finite() {
        sym_bits_f64.max(0.0).ceil() as u64
    } else {
        u64::MAX / 4
    };
    let state_overhead = (nonempty_secs as u64)
        .saturating_mul(20)
        .saturating_add((empty_secs as u64).saturating_mul(32));

    Ok(bundle_bits
        .saturating_add(sym_bits)
        .saturating_add(val_extra_bits)
        .saturating_add(len_extra_bits)
        .saturating_add(state_overhead))
}

fn tables_from_plain_events(
    num_contexts: usize,
    sections: &[&SectionResiduals],
    census: &TokenCensus,
    any: bool,
    workers: usize,
) -> Result<(EntropyTables, Option<u64>)> {
    let num_contexts = num_contexts.max(1);
    let total_events: usize = sections.iter().map(|s| s.events.len()).sum();
    let config = best_hybrid_config(census, num_contexts, None)?;
    let id_plan = EncoderPlan::identity(num_contexts, CodingMode::Ans, config)?;
    let mut best = EntropyTables::build(&id_plan, census)
        .map_err(|_| EncodeError::unsupported("shared plain residual tables", "C.2.1"))?;

    // Single candidate: skip pricing altogether; caller only prices if LZ77 succeeds.
    if num_contexts == 1 && total_events > 4096 {
        return Ok((best, None));
    }

    let price_plain = |tables: &EntropyTables| -> u64 {
        if total_events <= 4096 {
            residual_model_bits(tables, sections, false, false, workers)
        } else {
            estimate_model_bits_from_census(tables, census, None, 0, sections)
                .unwrap_or(u64::MAX / 4)
        }
    };
    let mut best_bits = price_plain(&best);

    if num_contexts > 1 {
        let (cluster_map, num_clusters) = cluster_residual_contexts(census, num_contexts);
        if let Ok(cmap) = ContextMap::new(cluster_map.clone()) {
            let mut cluster_census = TokenCensus::new(num_clusters)?;
            for ctx in 0..num_contexts {
                let cl = usize::from(cluster_map.get(ctx).copied().unwrap_or(0));
                if let Some(hist) = census.context(ctx) {
                    for (val, cnt) in hist.iter() {
                        cluster_census.record_many(cl, val, cnt)?;
                    }
                }
            }
            seed_empty_contexts(&mut cluster_census, num_clusters, !any);
            let configs: Vec<HybridUintConfig> = (0..num_clusters)
                .map(|cl| best_hybrid_config_for_ctx(&cluster_census, cl).unwrap_or(config))
                .collect();
            let cl_plan = EncoderPlan {
                mode: CodingMode::Ans,
                context_map: cmap,
                context_map_form: ContextMapForm::Auto,
                configs,
                log_alphabet_size: None,
                lz77: None,
            };
            if let Ok(cl_tables) = EntropyTables::build(&cl_plan, census) {
                let bits = price_plain(&cl_tables);
                if bits < best_bits {
                    best_bits = bits;
                    best = cl_tables;
                }
            }
        }
    }

    if total_events <= 4096
        && let Ok(pref_plan) = EncoderPlan::identity(num_contexts, CodingMode::Prefix, config)
        && let Ok(pref_tables) = EntropyTables::build(&pref_plan, census)
    {
        let bits = price_plain(&pref_tables);
        if bits < best_bits {
            best_bits = bits;
            best = pref_tables;
        }
    }
    Ok((best, Some(best_bits)))
}

fn tables_from_lz77_events(
    num_contexts: usize,
    sections: &[&SectionResiduals],
    lit_census: &TokenCensus,
    any_lit: bool,
    workers: usize,
    fast_lz77: bool,
) -> Result<(EntropyTables, u64)> {
    let num_contexts = num_contexts.max(1);
    if !any_lit {
        return Err(EncodeError::unsupported(
            "LZ77 with no residual samples across sections",
            "C.3.3",
        ));
    }
    let total_events: usize = sections.iter().map(|s| s.events.len()).sum();
    let config = best_hybrid_config(lit_census, num_contexts, None)?;
    let max_lit_token = max_token_in_census(lit_census, num_contexts, &config)?;
    let min_symbol = choose_min_symbol(max_lit_token).ok_or_else(|| {
        EncodeError::unsupported(
            "residual tokens too large for ANS LZ77 min_symbol",
            "Table C.1",
        )
    })?;
    let max_length = RESIDUAL_LZ77_MAX_LENGTH;
    let lz77 = residual_lz77_params(min_symbol)?;

    let dist_ctx = num_contexts;
    let num_dist = num_contexts + 1;
    // Keep coded event streams only for tiny frames (<= 4096 events) where exact
    // replay is instant and costs < 100 KB; larger frames price directly from the
    // merged census + exact length-token counts with zero extra RSS and a single
    // LZ77 pass across the frame.
    let keep_coded = total_events <= 4096;
    let parts = map_section_chunks(sections, workers, |chunk| {
        let mut census = TokenCensus::new(num_dist)?;
        let mut len_tok_counts: Vec<Vec<u64>> = vec![Vec::new(); num_contexts];
        let mut len_extra_bits = 0u64;
        let mut any_copy = false;
        let mut chunk_coded: Vec<Vec<LzEvent>> = if keep_coded {
            Vec::with_capacity(chunk.len())
        } else {
            Vec::new()
        };
        for sec in chunk {
            if sec.events.is_empty() {
                if keep_coded {
                    chunk_coded.push(Vec::new());
                }
                continue;
            }
            let coded = greedy_lz77_events_mode(
                &sec.events,
                RESIDUAL_LZ77_MIN_LENGTH,
                max_length,
                sec.dist_multiplier,
                fast_lz77,
            );
            for ev in &coded {
                match *ev {
                    LzEvent::Lit { ctx, value } => census.record(usize::from(ctx), value)?,
                    LzEvent::Copy {
                        ctx,
                        length,
                        raw_distance,
                    } => {
                        let ctx = usize::from(ctx);
                        any_copy = true;
                        let length_tok = lz77.tokenize_length(length)?;
                        census.record_token(ctx, length_tok.token)?;
                        census.record(dist_ctx, raw_distance)?;
                        if let Some(slot) = len_tok_counts.get_mut(ctx) {
                            let tok = length_tok.token as usize;
                            if slot.len() <= tok {
                                slot.resize(tok + 1, 0);
                            }
                            if let Some(entry) = slot.get_mut(tok) {
                                *entry = entry.saturating_add(1);
                            }
                        }
                        len_extra_bits =
                            len_extra_bits.saturating_add(u64::from(length_tok.extra_bits));
                    }
                }
            }
            if keep_coded {
                chunk_coded.push(coded);
            }
        }
        Ok((
            census,
            len_tok_counts,
            len_extra_bits,
            any_copy,
            chunk_coded,
        ))
    })?;
    let mut census = TokenCensus::new(num_dist)?;
    let mut len_tok_counts: Vec<Vec<u64>> = vec![Vec::new(); num_contexts];
    let mut len_extra_bits = 0u64;
    let mut any_copy = false;
    let mut all_coded: Vec<Vec<LzEvent>> = if keep_coded {
        Vec::with_capacity(sections.len())
    } else {
        Vec::new()
    };
    for (part, part_len_toks, part_extra, part_any, part_coded) in parts {
        census.merge_from(part)?;
        for (dst, src) in len_tok_counts.iter_mut().zip(part_len_toks) {
            if dst.len() < src.len() {
                dst.resize(src.len(), 0);
            }
            for (d, s) in dst.iter_mut().zip(src) {
                *d = d.saturating_add(s);
            }
        }
        len_extra_bits = len_extra_bits.saturating_add(part_extra);
        any_copy |= part_any;
        if keep_coded {
            all_coded.extend(part_coded);
        }
    }
    if !any_copy {
        return Err(EncodeError::unsupported(
            "joint residual LZ77 found no copies",
            "C.3.3",
        ));
    }
    seed_empty_contexts(&mut census, num_dist, false);

    let price_lz = |tables: &EntropyTables| -> u64 {
        if keep_coded {
            let streams = all_coded.iter().fold(0u64, |acc, coded| {
                acc.saturating_add(stream_bit_len_coded(tables, coded))
            });
            tables_bundle_bit_len(tables).saturating_add(streams)
        } else {
            estimate_model_bits_from_census(
                tables,
                &census,
                Some(&len_tok_counts),
                len_extra_bits,
                sections,
            )
            .unwrap_or(u64::MAX / 4)
        }
    };

    let shared_plan = EncoderPlan::identity_with_lz77(num_contexts, CodingMode::Ans, config, lz77)
        .map_err(|_| EncodeError::unsupported("shared LZ77 residual tables", "Table C.1"))?;
    let mut best_tables = EntropyTables::build(&shared_plan, &census)
        .map_err(|_| EncodeError::unsupported("shared LZ77 residual tables build", "C.2.1"))?;
    let mut best_bits = price_lz(&best_tables);

    if !fast_lz77 {
        let dist_config = best_hybrid_config_for_ctx(&census, dist_ctx).unwrap_or(config);
        if let Ok(ded_plan) = EncoderPlan::identity_with_dedicated_lz77(
            num_contexts,
            CodingMode::Ans,
            config,
            dist_config,
            lz77,
        ) && let Ok(ded_tables) = EntropyTables::build(&ded_plan, &census)
        {
            let bits = price_lz(&ded_tables);
            if bits < best_bits {
                best_bits = bits;
                best_tables = ded_tables;
            }
        }
        if num_contexts > 1 {
            let (mut cluster_map, num_lit_clusters) =
                cluster_residual_contexts(&census, num_contexts);
            if num_lit_clusters < 255
                && let Ok(dist_cl) = u8::try_from(num_lit_clusters)
            {
                cluster_map.push(dist_cl);
                let total_clusters = num_lit_clusters + 1;
                if let Ok(cmap) = ContextMap::new(cluster_map.clone()) {
                    let mut cluster_census = TokenCensus::new(total_clusters)?;
                    for ctx in 0..num_dist {
                        let cl = usize::from(cluster_map.get(ctx).copied().unwrap_or(0));
                        if let Some(hist) = census.context(ctx) {
                            for (val, cnt) in hist.iter() {
                                cluster_census.record_many(cl, val, cnt)?;
                            }
                        }
                    }
                    seed_empty_contexts(&mut cluster_census, total_clusters, false);
                    let mut configs: Vec<HybridUintConfig> = (0..num_lit_clusters)
                        .map(|cl| {
                            best_hybrid_config_for_ctx_capped(&cluster_census, cl, min_symbol)
                                .unwrap_or(config)
                        })
                        .collect();
                    configs.push(dist_config);
                    let cl_plan = EncoderPlan {
                        mode: CodingMode::Ans,
                        context_map: cmap,
                        context_map_form: ContextMapForm::Auto,
                        configs,
                        log_alphabet_size: None,
                        lz77: Some(lz77),
                    };
                    if let Ok(cl_tables) = EntropyTables::build(&cl_plan, &census) {
                        let bits = price_lz(&cl_tables);
                        if bits < best_bits {
                            best_bits = bits;
                            best_tables = cl_tables;
                        }
                    }
                }
            }
        }
    }
    Ok((best_tables, best_bits))
}

fn residual_model_bits(
    tables: &EntropyTables,
    sections: &[&SectionResiduals],
    use_lz77: bool,
    fast_lz77: bool,
    workers: usize,
) -> u64 {
    // Saturating sums of non-negative terms are min(true sum, MAX) in any
    // order, so the chunked total is the serial total.
    let parts = map_section_chunks(sections, workers, |chunk| {
        Ok(chunk.iter().fold(0u64, |acc, sec| {
            acc.saturating_add(stream_bit_len(
                tables,
                &sec.events,
                sec.dist_multiplier,
                use_lz77,
                fast_lz77,
            ))
        }))
    });
    let streams = parts.map_or(u64::MAX / 4, |parts| {
        parts.into_iter().fold(0u64, u64::saturating_add)
    });
    tables_bundle_bit_len(tables).saturating_add(streams)
}

fn tables_bundle_bit_len(tables: &EntropyTables) -> u64 {
    let mut w = BitWriter::counting();
    if tables.write_bundle(&mut w).is_err() {
        return u64::MAX / 4;
    }
    w.bit_len()
}

fn stream_bit_len(
    tables: &EntropyTables,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    use_lz77: bool,
    fast_lz77: bool,
) -> u64 {
    let mut w = BitWriter::counting();
    if write_residual_stream_with_tables_inner(
        &mut w,
        tables,
        events,
        dist_multiplier,
        use_lz77,
        fast_lz77,
    )
    .is_err()
    {
        return u64::MAX / 4;
    }
    w.bit_len()
}

fn stream_bit_len_coded(tables: &EntropyTables, coded: &[LzEvent]) -> u64 {
    let mut w = BitWriter::counting();
    let mut encoder = SymbolEncoder::new(tables);
    for ev in coded {
        let res = match *ev {
            LzEvent::Lit { ctx, value } => encoder.push_uint(usize::from(ctx), value),
            LzEvent::Copy {
                ctx,
                length,
                raw_distance,
            } => encoder.push_copy(usize::from(ctx), length, raw_distance),
        };
        if res.is_err() {
            return u64::MAX / 4;
        }
    }
    if encoder.write_stream(&mut w).is_err() {
        return u64::MAX / 4;
    }
    w.bit_len()
}

/// Writes Table H.5 `WPHeader` (`1` bit when default, `52` bits when custom).
fn write_wp_header(w: &mut BitWriter, wp: &WpHeader) -> Result<()> {
    if *wp == WpHeader::default_wp() {
        w.write_bool(true);
        return Ok(());
    }
    let u5 = |v: i64, what: &'static str| -> Result<u32> {
        if !(0..=31).contains(&v) {
            return Err(EncodeError::ValueOutOfRange { what, value: v });
        }
        Ok(u32::try_from(v).unwrap_or(0))
    };
    let u4 = |v: i64, what: &'static str| -> Result<u32> {
        if !(0..=15).contains(&v) {
            return Err(EncodeError::ValueOutOfRange { what, value: v });
        }
        Ok(u32::try_from(v).unwrap_or(0))
    };
    w.write_bool(false);
    w.write_bits(5, u5(wp.p1, "wp_p1")?)?;
    w.write_bits(5, u5(wp.p2, "wp_p2")?)?;
    for &p in &wp.p3 {
        w.write_bits(5, u5(p, "wp_p3")?)?;
    }
    for &wt in &wp.w {
        w.write_bits(4, u4(wt, "wp_w")?)?;
    }
    Ok(())
}

/// Writes Table H.1 and the transform list (H.2 / Table H.7).
fn write_modular_header(
    w: &mut BitWriter,
    transforms: &[ModularTransform],
    use_global_tree: bool,
    wp_header: &WpHeader,
) -> Result<()> {
    w.write_bool(use_global_tree);
    write_wp_header(w, wp_header)?;
    let n = u32::try_from(transforms.len()).unwrap_or(0);
    w.write_u32(&NB_TRANSFORMS_SPEC, n)?;
    for tr in transforms {
        match *tr {
            ModularTransform::Rct { rct_type } => {
                w.write_bits(2, TRANSFORM_ID_RCT)?;
                w.write_u32(&BEGIN_C_SPEC, 0)?;
                w.write_u32(&RCT_TYPE_SPEC, rct_type)?;
            }
            ModularTransform::Palette(params) => {
                w.write_bits(2, TRANSFORM_ID_PALETTE)?;
                w.write_u32(&BEGIN_C_SPEC, params.begin_c)?;
                w.write_u32(&PALETTE_NUM_C_SPEC, params.num_c)?;
                w.write_u32(&NB_COLOURS_SPEC, params.nb_colours)?;
                w.write_u32(&NB_DELTAS_SPEC, params.nb_deltas)?;
                w.write_bits(4, params.d_pred)?;
            }
            ModularTransform::SqueezeDefault => {
                w.write_bits(2, TRANSFORM_ID_SQUEEZE)?;
                // num_sq = 0 → decoder substitutes H.6.2.1 defaults.
                w.write_u32(&NUM_SQ_SPEC, 0)?;
            }
        }
    }
    Ok(())
}

/// Writes the MA tree of H.4.2 (six-context stream), breadth-first.
///
/// Supports full 32-bit signed decision thresholds (`pack_signed(*value)`) by
/// compiling a self-contained Prefix/ANS entropy stream over the 6 H.4.2
/// contexts (and choosing `TREE_CODE` only when every token fits its 15-bit
/// range and it is strictly shorter).
///
/// # Errors
///
/// Tree-code emission or a bit writer error.
pub fn write_ma_tree(w: &mut BitWriter, tree: &MaTree) -> Result<()> {
    write_ma_tree_mode(w, tree, false)
}

fn write_ma_tree_mode(w: &mut BitWriter, tree: &MaTree, fast: bool) -> Result<()> {
    let mut events: Vec<(usize, u32)> = Vec::new();
    let mut max_val = 0u32;
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(&tree.root);
    while let Some(node) = queue.pop_front() {
        match node {
            MaNode::Decision {
                property,
                value,
                left,
                right,
            } => {
                let p_sym = property.saturating_add(1);
                let v_sym = pack_signed(*value);
                max_val = max_val.max(p_sym).max(v_sym);
                events.push((1, p_sym));
                events.push((0, v_sym));
                queue.push_back(left);
                queue.push_back(right);
            }
            MaNode::Leaf {
                predictor,
                offset,
                multiplier,
                ..
            } => {
                let pred_sym = predictor.index();
                let off_sym = pack_signed(*offset);
                let (mul_log, mul_bits) = check_leaf_multiplier(*multiplier)?;
                max_val = max_val
                    .max(pred_sym)
                    .max(off_sym)
                    .max(mul_log)
                    .max(mul_bits);
                events.push((1, 0));
                events.push((2, pred_sym));
                events.push((3, off_sym));
                events.push((4, mul_log));
                events.push((5, mul_bits));
            }
        }
    }

    let mut best: Option<BitWriter> = None;
    if max_val <= TREE_CODE.max_value() {
        let mut flat_w = BitWriter::new();
        if TREE_CODE
            .write_bundle(&mut flat_w, TREE_NUM_CONTEXTS)
            .is_ok()
        {
            let mut ok = true;
            for &(_, val) in &events {
                if TREE_CODE.write_uint(&mut flat_w, val).is_err() {
                    ok = false;
                    break;
                }
            }
            if ok {
                // At Effort 1 (`fast == true`), single-leaf trees emit
                // `TREE_CODE` directly instead of running 12 `EntropyTables`
                // trial builds per group.
                if fast && tree.num_contexts() == 1 {
                    append_bits(w, &flat_w);
                    return Ok(());
                }
                best = Some(flat_w);
            }
        }
    }

    let mut census = TokenCensus::new(TREE_NUM_CONTEXTS)?;
    for &(ctx, val) in &events {
        census.record(ctx, val)?;
    }
    seed_empty_contexts(&mut census, TREE_NUM_CONTEXTS, events.is_empty());

    let single_map = jpxl_entropy::encode::ContextMap::new(vec![0u8; TREE_NUM_CONTEXTS])?;
    let id_map = jpxl_entropy::encode::ContextMap::identity(TREE_NUM_CONTEXTS)?;
    for cmap in [&single_map, &id_map] {
        for mode in [CodingMode::Prefix, CodingMode::Ans] {
            for &(split, msb, lsb) in &[(4u32, 2u32, 0u32), (2, 0, 0), (0, 0, 0)] {
                let Ok(conf) = HybridUintConfig::new(split, msb, lsb) else {
                    continue;
                };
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
                for &(ctx, val) in &events {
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

    let chosen =
        best.ok_or_else(|| EncodeError::unsupported("MA tree entropy encoding", "H.4.2"))?;
    append_bits(w, &chosen);
    Ok(())
}

/// Bit length of a written MA tree (bundle + nodes).
///
/// # Errors
///
/// As [`write_ma_tree`].
pub fn ma_tree_bit_cost(tree: &MaTree) -> Result<u64> {
    ma_tree_bit_cost_mode(tree, false)
}

fn ma_tree_bit_cost_mode(tree: &MaTree, fast: bool) -> Result<u64> {
    let mut w = BitWriter::counting();
    write_ma_tree_mode(&mut w, tree, fast)?;
    Ok(w.bit_len())
}

/// Shannon-style residual bit estimate (no ANS table emission).
///
/// Collects residuals once, picks a hybrid-uint config by the same census cost
/// as the real encoder, and returns data bits plus a fixed table overhead.
/// Used by the Opt-M tiered planner for intermediate candidate ranking; exact
/// [`write_residual_payload_indices`] remains the finalist gate.
///
/// # Errors
///
/// Residual out of range or census/hybrid-config rejection.
pub fn estimate_residual_bits_indices(
    source: &ModularSource,
    indices: &[usize],
    rect: Option<Rect>,
) -> Result<u64> {
    let events = collect_residuals_indices(source, indices, rect)?;
    // Unsampled: every visited sample is an event, so there is nothing to
    // extrapolate and the scale factor is exactly 1.
    let scanned = u64::try_from(events.len()).unwrap_or(u64::MAX);
    hybrid_estimate_from_events(&events, source.tree.num_contexts(), scanned, scanned)
}

/// Full-frame residual bit estimate (see [`estimate_residual_bits_indices`]).
///
/// # Errors
///
/// As [`estimate_residual_bits_indices`].
pub fn estimate_residual_bits_full(source: &ModularSource) -> Result<u64> {
    estimate_residual_bits_full_with(source, 1)
}

/// [`estimate_residual_bits_full`] with the channels collected on up to
/// `workers` threads.
///
/// The planner's full-frame estimate is otherwise a single-threaded scan,
/// and for a tree with a [`Predictor::Weighted`] leaf it cannot be sampled
/// (H.5.1's state needs every sample in order), so it dominated planning
/// wall time at every effort that can choose Weighted. Each channel's events
/// are a function of that channel's samples and the tree alone, so
/// collecting them separately and concatenating in channel order yields
/// exactly the serial event list, and so the same estimate (Contract A).
///
/// # Errors
///
/// As [`estimate_residual_bits_indices`]; the first error in channel order.
pub(crate) fn estimate_residual_bits_full_with(
    source: &ModularSource,
    workers: usize,
) -> Result<u64> {
    let n = source.channels.len();
    let events = if workers <= 1 || n <= 1 {
        let indices: Vec<usize> = (0..n).collect();
        collect_residuals_indices(source, &indices, None)?
    } else {
        let indices: Vec<usize> = (0..n).collect();
        let parts = crate::resources::ordered_map(n, workers, |i| {
            collect_single_channel_residuals(
                source,
                &indices,
                i,
                i,
                u32::try_from(i).unwrap_or(u32::MAX),
                None,
                0,
            )
        })?;
        let mut events = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for part in parts {
            events.extend(part);
        }
        events
    };
    let scanned = u64::try_from(events.len()).unwrap_or(u64::MAX);
    hybrid_estimate_from_events(&events, source.tree.num_contexts(), scanned, scanned)
}

/// Phase 4B: sampled variant of [`estimate_residual_bits_full`].
///
/// Visits every `row_stride`-th row of each channel (always including the
/// last row) instead of every row, so cost scales with sample count, not
/// pixel count. Predictions and MA-tree context properties still read exact
/// sample values -- lossless encode has ground-truth pixels, not a decode
/// reconstruction, so a sampled subset gives residuals that are exact for
/// the rows it visits; only the population shrinks, not the accuracy.
///
/// Ranking-only, like [`estimate_residual_bits_full`]: the Exact tier
/// re-prices the settled finalist exactly regardless of which tier's search
/// chose it. `row_stride < 1` is treated as 1 (every row, i.e. no sampling).
///
/// Falls back to [`estimate_residual_bits_full`] when `source.tree` contains
/// [`Predictor::Weighted`] anywhere: H.5.1's state cannot tolerate skipped or
/// reordered rows (see [`collect_plane_residuals_weighted`]), so sampling it
/// would silently desync the error state instead of merely losing ranking
/// precision the way sampling a stateless predictor does.
///
/// # Errors
///
/// Residual out of range or census/hybrid-config rejection.
pub fn estimate_residual_bits_sampled(source: &ModularSource, row_stride: u32) -> Result<u64> {
    estimate_residual_bits_sampled_with(source, row_stride, 1)
}

/// [`estimate_residual_bits_sampled`] whose Weighted fallback runs on up to
/// `workers` threads (see [`estimate_residual_bits_full_with`]); the sampled
/// scan itself is unchanged.
///
/// # Errors
///
/// As [`estimate_residual_bits_sampled`].
pub(crate) fn estimate_residual_bits_sampled_with(
    source: &ModularSource,
    row_stride: u32,
    workers: usize,
) -> Result<u64> {
    if source.allow_lossy {
        return estimate_residual_bits_full_with(source, workers);
    }
    if row_stride <= 1 {
        return estimate_residual_bits_full_with(source, workers);
    }
    let num_contexts = source.tree.num_contexts().max(1);
    let mut census = TokenCensus::new(num_contexts)?;
    let mut any = false;
    let indices: Vec<usize> = (0..source.channels.len()).collect();
    for (local_idx, ch) in source.channels.iter().enumerate() {
        if ch.width == 0 || ch.height == 0 {
            continue;
        }
        let local_channel = u32::try_from(local_idx).unwrap_or(u32::MAX);
        let sample_rect = channel_sample_rect(ch, None);
        let prev = gather_prev_channels(source, &indices, local_idx, sample_rect, None);
        collect_plane_residuals_stratified(
            &ch.data,
            ch.width,
            ch.height,
            row_stride,
            &source.tree,
            local_channel,
            &prev,
            &mut census,
            &mut any,
        )?;
    }
    seed_empty_contexts(&mut census, num_contexts, !any);
    let config = best_hybrid_config(&census, num_contexts, None)?;
    let data = hybrid_data_cost(&census, num_contexts, &config);
    const TABLE_OVERHEAD_BITS: f64 = 256.0;
    const PER_LEAF_MDL_BITS: f64 = 96.0;
    #[allow(clippy::cast_precision_loss, reason = "context counts are small")]
    let mdl_overhead =
        TABLE_OVERHEAD_BITS + PER_LEAF_MDL_BITS * (num_contexts.saturating_sub(1) as f64);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "bit estimate for ranking only; floored to non-negative u64"
    )]
    let bits = if data.is_finite() {
        (data + mdl_overhead).max(0.0).ceil() as u64
    } else {
        u64::MAX / 4
    };
    Ok(bits)
}

/// Shared Shannon-hybrid cost tail for both the full and sampled scorers.
///
/// Sums conditional per-context Shannon entropy plus an MDL per-leaf table
/// penalty (`96` bits per additional leaf context) so the cheap ranker does not
/// confuse pooled marginal entropy with multi-context conditional entropy or
/// split small regions for zero net table gain.
fn hybrid_estimate_from_events(
    events: &[(u16, u32)],
    num_contexts: usize,
    scanned: u64,
    total: u64,
) -> Result<u64> {
    let num_contexts = num_contexts.max(1);
    let mut census = TokenCensus::new(num_contexts)?;
    for &(ctx, value) in events {
        census.record(usize::from(ctx), value)?;
    }
    seed_empty_contexts(&mut census, num_contexts, events.is_empty());
    let config = best_hybrid_config(&census, num_contexts, None)?;
    let data = hybrid_data_cost(&census, num_contexts, &config);
    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts stay far inside f64's exact-integer range"
    )]
    let data = if scanned > 0 && total > scanned {
        data * (total as f64 / scanned as f64)
    } else {
        data
    };
    const TABLE_OVERHEAD_BITS: f64 = 256.0;
    const PER_LEAF_MDL_BITS: f64 = 96.0;
    #[allow(clippy::cast_precision_loss, reason = "context counts are small")]
    let mdl_overhead =
        TABLE_OVERHEAD_BITS + PER_LEAF_MDL_BITS * (num_contexts.saturating_sub(1) as f64);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "bit estimate for ranking only; floored to non-negative u64"
    )]
    let bits = if data.is_finite() {
        (data + mdl_overhead).max(0.0).ceil() as u64
    } else {
        u64::MAX / 4
    };
    Ok(bits)
}

/// Residual-codes selected channels; `rect` clips when `Some` (group sections).
///
/// # Errors
///
/// Residual out of range, entropy-layer rejection, or a bit writer error.
pub fn write_residual_payload_indices(
    w: &mut BitWriter,
    source: &ModularSource,
    indices: &[usize],
    rect: Option<Rect>,
) -> Result<()> {
    write_residual_payload_indices_stream(w, source, indices, rect, 0)
}

fn write_residual_payload_indices_stream(
    w: &mut BitWriter,
    source: &ModularSource,
    indices: &[usize],
    rect: Option<Rect>,
    stream_index: u32,
) -> Result<()> {
    let events = collect_residuals_indices_stream(source, indices, rect, stream_index)?;
    let dist_mul = section_dist_multiplier(source, indices, rect);
    let _ = write_ans_stream_mode(
        w,
        source.tree.num_contexts(),
        &events,
        dist_mul,
        source.allow_lz77,
        source.fast_lz77,
    )?;
    Ok(())
}

/// Residual-codes every channel at full geometry.
///
/// # Errors
///
/// As [`write_residual_payload_indices`].
pub fn write_residual_payload_full(w: &mut BitWriter, source: &ModularSource) -> Result<()> {
    let indices: Vec<usize> = (0..source.channels.len()).collect();
    write_residual_payload_indices(w, source, &indices, None)
}

/// Back-compat alias for policy scoring.
///
/// # Errors
///
/// As [`write_residual_payload_full`].
pub fn write_residual_payload(w: &mut BitWriter, source: &ModularSource, rect: Rect) -> Result<()> {
    if rect.x0 == 0 && rect.y0 == 0 && rect.width == source.width && rect.height == source.height {
        return write_residual_payload_full(w, source);
    }
    let indices: Vec<usize> = (0..source.channels.len()).collect();
    write_residual_payload_indices(w, source, &indices, Some(rect))
}

/// A legal residual entropy bundle with no sample symbols (multi-section
/// `LfGlobal`).
fn write_empty_residual_stream(w: &mut BitWriter, num_contexts: usize) -> Result<()> {
    write_ans_stream(w, num_contexts, &[], 0, false)
}

/// Residual stream only (ANS seed + tokens), reusing a shared D bundle.
///
/// Used after G.1.3 global residual tables when `use_global_tree` is true.
fn write_residual_stream_with_tables_dist_mode(
    w: &mut BitWriter,
    tables: &EntropyTables,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    fast_lz77: bool,
) -> Result<()> {
    let use_lz77 = tables.lz77().is_some();
    write_residual_stream_with_tables_inner(w, tables, events, dist_multiplier, use_lz77, fast_lz77)
}

fn write_residual_stream_with_tables_inner(
    w: &mut BitWriter,
    tables: &EntropyTables,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    use_lz77: bool,
    fast_lz77: bool,
) -> Result<()> {
    let mut encoder = SymbolEncoder::new(tables);
    if use_lz77 {
        let lz77 = tables.lz77().ok_or_else(|| {
            EncodeError::unsupported("LZ77 residual stream without Table C.1 params", "Table C.1")
        })?;
        let max_length = RESIDUAL_LZ77_MAX_LENGTH;
        let coded = if events.is_empty() {
            Vec::new()
        } else {
            greedy_lz77_events_mode(
                events,
                lz77.min_length,
                max_length,
                dist_multiplier,
                fast_lz77,
            )
        };
        for ev in coded {
            match ev {
                LzEvent::Lit { ctx, value } => {
                    encoder.push_uint(usize::from(ctx), value).map_err(|_| {
                        EncodeError::unsupported("LZ77 literal under shared tables", "C.3.3")
                    })?
                }
                LzEvent::Copy {
                    ctx,
                    length,
                    raw_distance,
                } => encoder
                    .push_copy(usize::from(ctx), length, raw_distance)
                    .map_err(|_| {
                        EncodeError::unsupported("LZ77 copy under shared tables", "C.3.3")
                    })?,
            }
        }
    } else {
        for &(ctx, value) in events {
            encoder.push_uint(usize::from(ctx), value).map_err(|_| {
                EncodeError::unsupported("residual token under shared tables", "C.3.3")
            })?;
        }
    }
    encoder.write_stream(w).map_err(|_| {
        EncodeError::unsupported("residual ANS stream under shared tables", "C.3.2")
    })?;
    Ok(())
}

/// Builds ANS tables from `(context, value)` events and writes bundle + payload.
///
/// Tries a plain stream and an LZ77 stream (greedy matches); keeps the shorter
/// when `allow_lz77` is true. `dist_multiplier` is H.3's row stride for the
/// C.3.3 distance transform.
fn write_ans_stream(
    w: &mut BitWriter,
    num_contexts: usize,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    allow_lz77: bool,
) -> Result<()> {
    let _ = write_ans_stream_mode(w, num_contexts, events, dist_multiplier, allow_lz77, false)?;
    Ok(())
}

/// Fast deterministic pre-screen for full 64-step LZ77 on large streams
/// (`events.len() > 8192`).
///
/// Always permits full LZ77 on low-entropy streams (`<= 2.5 bits/symbol` in
/// plain ANS) or whenever at least 1.5% of stride-4 sampled positions exhibit
/// an exact 4-symbol match at horizontal/vertical 2D offsets (`1, 2, 3, M,
/// 2M, M-1, M+1`) or within a 4096-entry recent 4-tuple table. Continuous-tone
/// photographic noise fails both checks in < 0.3 ms instead of spending
/// ~150 ms per section on 64-step hash chains + 32 special-distance probes.
fn lz77_worth_trying(events: &[(u16, u32)], dist_multiplier: u32, plain_bits: u64) -> bool {
    let n = events.len();
    if n <= 8192 {
        return true;
    }
    if plain_bits.saturating_mul(2) <= (n as u64).saturating_mul(5) {
        return true;
    }
    let m = usize::try_from(dist_multiplier).unwrap_or(0);
    let mut fixed_dists = [0usize; 7];
    let mut n_fixed = 0usize;
    for d in [
        1usize,
        2,
        3,
        m,
        m.saturating_mul(2),
        m.saturating_sub(1),
        m.saturating_add(1),
    ] {
        if d >= 1
            && d < n
            && !fixed_dists.get(..n_fixed).unwrap_or(&[]).contains(&d)
            && let Some(slot) = fixed_dists.get_mut(n_fixed)
        {
            *slot = d;
            n_fixed += 1;
        }
    }

    const TABLE: usize = 4096;
    const MASK: usize = TABLE - 1;
    let mut last_seen = [u32::MAX; TABLE];
    let mut hits = 0usize;
    let mut probes = 0usize;
    let lookback = residual_lz77_lookback(dist_multiplier);

    let mut i = 0usize;
    while i + 4 <= n {
        let Some(&[(_, v0), (_, v1), (_, v2), (_, v3)]) = events.get(i..i + 4) else {
            break;
        };
        let mut matched = false;
        for &d in fixed_dists.get(..n_fixed).unwrap_or(&[]) {
            if i >= d
                && let Some(&[(_, s0), (_, s1), (_, s2), (_, s3)]) = events.get(i - d..i - d + 4)
                && s0 == v0
                && s1 == v1
                && s2 == v2
                && s3 == v3
            {
                matched = true;
                break;
            }
        }
        let h = ((v0.wrapping_mul(0x9e37_79b1)
            ^ v1.wrapping_mul(0x85eb_ca77)
            ^ v2.wrapping_mul(0xc2b2_ae3d)
            ^ v3.wrapping_mul(0x27d4_eb2f)) as usize)
            & MASK;
        if !matched {
            let prev = last_seen.get(h).copied().unwrap_or(u32::MAX);
            if prev != u32::MAX {
                let p = prev as usize;
                if i.saturating_sub(p) <= lookback
                    && let Some(&[(_, s0), (_, s1), (_, s2), (_, s3)]) = events.get(p..p + 4)
                    && s0 == v0
                    && s1 == v1
                    && s2 == v2
                    && s3 == v3
                {
                    matched = true;
                }
            }
        }
        if let Some(slot) = last_seen.get_mut(h) {
            *slot = u32::try_from(i).unwrap_or(u32::MAX);
        }
        probes += 1;
        if matched {
            hits += 1;
        }
        i += 4;
    }
    hits.saturating_mul(200) >= probes.saturating_mul(3)
}

fn write_ans_stream_mode(
    w: &mut BitWriter,
    num_contexts: usize,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    allow_lz77: bool,
    fast_lz77: bool,
) -> Result<bool> {
    let plain = encode_ans_stream_plain(num_contexts, events)?;
    let (best, used_lz77) = if allow_lz77
        && lz77_worth_trying(events, dist_multiplier, plain.bit_len())
    {
        let bit_cap = Some(plain.bit_len());
        match encode_ans_stream_lz77_mode(num_contexts, events, dist_multiplier, fast_lz77, bit_cap)
        {
            Ok(lz) if lz.bit_len() < plain.bit_len() => (lz, true),
            _ => (plain, false),
        }
    } else {
        (plain, false)
    };
    append_bits(w, &best);
    Ok(used_lz77)
}

/// Literal-only ANS/Prefix residual stream (LZ77 flag false), trying both
/// identity and JS-clustered `ContextMap`s plus `Prefix` codes on short streams.
fn encode_ans_stream_plain(num_contexts: usize, events: &[(u16, u32)]) -> Result<BitWriter> {
    let num_contexts = num_contexts.max(1);
    let mut census = TokenCensus::new(num_contexts)?;
    for &(ctx, value) in events {
        census.record(usize::from(ctx), value)?;
    }
    seed_empty_contexts(&mut census, num_contexts, events.is_empty());
    let config = best_hybrid_config(&census, num_contexts, None)?;
    let emit = |plan: &EncoderPlan| -> Result<BitWriter> {
        let tables = EntropyTables::build(plan, &census)?;
        let mut w = BitWriter::new();
        tables.write_bundle(&mut w)?;
        let mut encoder = SymbolEncoder::new(&tables);
        for &(ctx, value) in events {
            encoder.push_uint(usize::from(ctx), value)?;
        }
        encoder.write_stream(&mut w)?;
        Ok(w)
    };
    let id_plan = EncoderPlan::identity(num_contexts, CodingMode::Ans, config)?;
    let mut best = emit(&id_plan)?;

    if num_contexts > 1 {
        let (cluster_map, num_clusters) = cluster_residual_contexts(&census, num_contexts);
        if let Ok(cmap) = ContextMap::new(cluster_map.clone()) {
            let mut cluster_census = TokenCensus::new(num_clusters)?;
            for ctx in 0..num_contexts {
                let cl = usize::from(cluster_map.get(ctx).copied().unwrap_or(0));
                if let Some(hist) = census.context(ctx) {
                    for (val, cnt) in hist.iter() {
                        cluster_census.record_many(cl, val, cnt)?;
                    }
                }
            }
            seed_empty_contexts(&mut cluster_census, num_clusters, events.is_empty());
            let configs: Vec<HybridUintConfig> = (0..num_clusters)
                .map(|cl| best_hybrid_config_for_ctx(&cluster_census, cl).unwrap_or(config))
                .collect();
            let cl_ans = EncoderPlan {
                mode: CodingMode::Ans,
                context_map: cmap.clone(),
                context_map_form: ContextMapForm::Auto,
                configs: configs.clone(),
                log_alphabet_size: None,
                lz77: None,
            };
            if let Ok(cand) = emit(&cl_ans)
                && cand.bit_len() < best.bit_len()
            {
                best = cand;
            }
            if events.len() <= 4096 {
                let cl_pref = EncoderPlan {
                    mode: CodingMode::Prefix,
                    context_map: cmap,
                    context_map_form: ContextMapForm::Auto,
                    configs,
                    log_alphabet_size: None,
                    lz77: None,
                };
                if let Ok(cand) = emit(&cl_pref)
                    && cand.bit_len() < best.bit_len()
                {
                    best = cand;
                }
            }
        }
    }

    if events.len() <= 4096
        && let Ok(pref_plan) = EncoderPlan::identity(num_contexts, CodingMode::Prefix, config)
        && let Ok(cand) = emit(&pref_plan)
        && cand.bit_len() < best.bit_len()
    {
        best = cand;
    }
    Ok(best)
}

/// ANS residual stream with LZ77, or an error if copies cannot be expressed.
///
/// `dist_multiplier` is H.3's value (largest channel width). Match distances
/// are 1-based positions in the residual sequence; raw wire distances use the
/// C.3.3 transform inverse so the modular decoder recovers them.
#[cfg(test)]
pub(crate) fn encode_ans_stream_lz77(
    num_contexts: usize,
    events: &[(u16, u32)],
    dist_multiplier: u32,
) -> Result<BitWriter> {
    encode_ans_stream_lz77_inner(num_contexts, events, dist_multiplier, false, None, None)
}

/// Like [`encode_ans_stream_lz77`], reusing a pre-built literal census and its
/// chosen [`HybridUintConfig`] so callers that already ran both (such as
/// `modular_out::write_residual_payload`) skip rebuilding the census and
/// re-searching hybrid-uint candidates. Bit-identical to
/// [`encode_ans_stream_lz77`].
pub(crate) fn encode_ans_stream_lz77_with_census(
    num_contexts: usize,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    lit_census: &TokenCensus,
    config: HybridUintConfig,
) -> Result<BitWriter> {
    encode_ans_stream_lz77_inner(
        num_contexts,
        events,
        dist_multiplier,
        false,
        None,
        Some((lit_census, config)),
    )
}

fn encode_ans_stream_lz77_mode(
    num_contexts: usize,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    fast_lz77: bool,
    plain_bit_cap: Option<u64>,
) -> Result<BitWriter> {
    encode_ans_stream_lz77_inner(
        num_contexts,
        events,
        dist_multiplier,
        fast_lz77,
        plain_bit_cap,
        None,
    )
}

fn encode_ans_stream_lz77_inner(
    num_contexts: usize,
    events: &[(u16, u32)],
    dist_multiplier: u32,
    fast_lz77: bool,
    plain_bit_cap: Option<u64>,
    precomputed: Option<(&TokenCensus, HybridUintConfig)>,
) -> Result<BitWriter> {
    if events.is_empty() {
        return Err(EncodeError::unsupported(
            "LZ77 on an empty residual stream",
            "C.3.3",
        ));
    }
    let num_contexts = num_contexts.max(1);

    // Probe hybrid-uint on literals alone so `min_symbol` can sit just above
    // the largest literal token (keeps the ANS alphabet small).
    let (config, max_lit_token) = if let Some((lit_census, config)) = precomputed {
        let max_lit_token = max_token_in_census(lit_census, num_contexts, &config)?;
        (config, max_lit_token)
    } else {
        let mut lit_census = TokenCensus::new(num_contexts)?;
        for &(ctx, value) in events {
            lit_census.record(usize::from(ctx), value)?;
        }
        seed_empty_contexts(&mut lit_census, num_contexts, false);
        let config = best_hybrid_config(&lit_census, num_contexts, None)?;
        let max_lit_token = max_token_in_census(&lit_census, num_contexts, &config)?;
        (config, max_lit_token)
    };
    let min_symbol = choose_min_symbol(max_lit_token).ok_or_else(|| {
        EncodeError::unsupported(
            "residual tokens too large for ANS LZ77 min_symbol",
            "Table C.1",
        )
    })?;
    // length_base ≤ 255 - min_symbol so the length trigger stays in 0..255.
    let max_length = RESIDUAL_LZ77_MAX_LENGTH;
    let lz77 = residual_lz77_params(min_symbol)?;
    let coded = greedy_lz77_events_mode(
        events,
        lz77.min_length,
        max_length,
        dist_multiplier,
        fast_lz77,
    );
    if !coded.iter().any(|e| matches!(e, LzEvent::Copy { .. })) {
        return Err(EncodeError::unsupported(
            "LZ77 with no copies adopted",
            "C.3.3",
        ));
    }

    let dist_ctx = num_contexts;
    let num_dist = num_contexts + 1;
    let mut census = TokenCensus::new(num_dist)?;
    let track_len_counts = plain_bit_cap.is_some() && events.len() > 4096;
    let mut len_tok_counts: Vec<Vec<u64>> = if track_len_counts {
        vec![Vec::new(); num_contexts]
    } else {
        Vec::new()
    };
    let mut len_extra_bits = 0u64;
    for ev in &coded {
        match *ev {
            LzEvent::Lit { ctx, value } => census.record(usize::from(ctx), value)?,
            LzEvent::Copy {
                ctx,
                length,
                raw_distance,
            } => {
                let ctx = usize::from(ctx);
                if track_len_counts {
                    let length_tok = lz77.tokenize_length(length)?;
                    census.record_token(ctx, length_tok.token)?;
                    census.record(dist_ctx, raw_distance)?;
                    if let Some(slot) = len_tok_counts.get_mut(ctx) {
                        let tok = length_tok.token as usize;
                        if slot.len() <= tok {
                            slot.resize(tok + 1, 0);
                        }
                        if let Some(entry) = slot.get_mut(tok) {
                            *entry = entry.saturating_add(1);
                        }
                    }
                    len_extra_bits =
                        len_extra_bits.saturating_add(u64::from(length_tok.extra_bits));
                } else {
                    census.record_copy(ctx, length, raw_distance, dist_ctx, &lz77)?;
                }
            }
        }
    }
    seed_empty_contexts(&mut census, num_dist, false);

    if !literals_below_min_symbol(&census, num_contexts, &config, min_symbol) {
        return Err(EncodeError::unsupported(
            "literal tokens collide with LZ77 min_symbol",
            "C.3.3",
        ));
    }
    let encode_with_tables = |tables: &EntropyTables| -> Result<BitWriter> {
        let mut w = BitWriter::new();
        tables.write_bundle(&mut w)?;
        let mut encoder = SymbolEncoder::new(tables);
        for ev in &coded {
            match *ev {
                LzEvent::Lit { ctx, value } => encoder.push_uint(usize::from(ctx), value)?,
                LzEvent::Copy {
                    ctx,
                    length,
                    raw_distance,
                } => encoder.push_copy(usize::from(ctx), length, raw_distance)?,
            }
        }
        encoder.write_stream(&mut w)?;
        Ok(w)
    };
    let shared_plan = EncoderPlan::identity_with_lz77(num_contexts, CodingMode::Ans, config, lz77)?;
    let shared_tables = EntropyTables::build(&shared_plan, &census)?;
    if track_len_counts
        && let Some(cap) = plain_bit_cap
        && let Ok(est) = estimate_model_bits_from_census_sections(
            &shared_tables,
            &census,
            Some(&len_tok_counts),
            len_extra_bits,
            1,
            0,
        )
    {
        let limit = if fast_lz77 {
            cap.saturating_add(64)
        } else {
            cap.saturating_add(cap / 16).saturating_add(512)
        };
        if est >= limit {
            return Err(EncodeError::unsupported(
                "LZ77 estimated larger than plain stream",
                "C.3.3",
            ));
        }
    }
    let mut best_w = encode_with_tables(&shared_tables)?;
    if fast_lz77 {
        return Ok(best_w);
    }
    let dist_config = best_hybrid_config_for_ctx(&census, dist_ctx).unwrap_or(config);
    if let Ok(ded_plan) = EncoderPlan::identity_with_dedicated_lz77(
        num_contexts,
        CodingMode::Ans,
        config,
        dist_config,
        lz77,
    ) && let Ok(ded_tables) = EntropyTables::build(&ded_plan, &census)
        && let Ok(ded_w) = encode_with_tables(&ded_tables)
        && ded_w.bit_len() < best_w.bit_len()
    {
        best_w = ded_w;
    }
    if num_contexts > 1 {
        let (mut cluster_map, num_lit_clusters) = cluster_residual_contexts(&census, num_contexts);
        if num_lit_clusters < 255
            && let Ok(dist_cl) = u8::try_from(num_lit_clusters)
        {
            cluster_map.push(dist_cl);
            let total_clusters = num_lit_clusters + 1;
            if let Ok(cmap) = ContextMap::new(cluster_map.clone()) {
                let mut cluster_census = TokenCensus::new(total_clusters)?;
                for ctx in 0..num_dist {
                    let cl = usize::from(cluster_map.get(ctx).copied().unwrap_or(0));
                    if let Some(hist) = census.context(ctx) {
                        for (val, cnt) in hist.iter() {
                            cluster_census.record_many(cl, val, cnt)?;
                        }
                    }
                }
                seed_empty_contexts(&mut cluster_census, total_clusters, false);
                let mut configs: Vec<HybridUintConfig> = (0..num_lit_clusters)
                    .map(|cl| {
                        best_hybrid_config_for_ctx_capped(&cluster_census, cl, min_symbol)
                            .unwrap_or(config)
                    })
                    .collect();
                configs.push(dist_config);
                let cl_plan = EncoderPlan {
                    mode: CodingMode::Ans,
                    context_map: cmap,
                    context_map_form: ContextMapForm::Auto,
                    configs,
                    log_alphabet_size: None,
                    lz77: Some(lz77),
                };
                if let Ok(cl_tables) = EntropyTables::build(&cl_plan, &census)
                    && let Ok(cl_w) = encode_with_tables(&cl_tables)
                    && cl_w.bit_len() < best_w.bit_len()
                {
                    best_w = cl_w;
                }
            }
        }
    }
    Ok(best_w)
}

/// Inverse of C.3.3 `resolve_distance` for a desired 1-based window distance.
///
/// Searches Table C.2's 120 2D neighbourhood offsets (`SPECIAL_DISTANCES`) first
/// when `dist_multiplier > 0` so vertical/diagonal matches (`distance == M`,
/// `M ± 1`, `2*M`, etc.) emit compact `0..119` symbols instead of `distance + 119`!
fn encode_raw_distance(distance: u64, dist_multiplier: u32) -> Result<u32> {
    if distance == 0 {
        return Err(EncodeError::unsupported("LZ77 distance of zero", "C.3.3"));
    }
    if dist_multiplier == 0 {
        return u32::try_from(distance - 1)
            .map_err(|_| EncodeError::unsupported("LZ77 distance exceeds u32", "C.3.3"));
    }
    let m = i64::from(dist_multiplier);
    for (raw, &(dx, dy)) in jpxl_entropy::lz77::SPECIAL_DISTANCES.iter().enumerate() {
        let resolved = (i64::from(dx) + m * i64::from(dy)).max(1);
        if u64::try_from(resolved).ok() == Some(distance) {
            return Ok(u32::try_from(raw).unwrap_or(0));
        }
    }
    // distance = raw - 119  ⇒  raw = distance + 119, for raw ≥ 120.
    let raw = distance
        .checked_add(119)
        .ok_or_else(|| EncodeError::unsupported("LZ77 raw distance overflows", "C.3.3"))?;
    u32::try_from(raw)
        .map_err(|_| EncodeError::unsupported("LZ77 raw distance exceeds u32", "C.3.3"))
}

fn residual_lz77_params(min_symbol: u32) -> Result<Lz77EncodeParams> {
    let length_config = HybridUintConfig::new(4, 0, 0)
        .map_err(|_| EncodeError::unsupported("lz_len_conf for residual LZ77", "C.2.3"))?;
    Lz77EncodeParams::new(min_symbol, RESIDUAL_LZ77_MIN_LENGTH, length_config)
        .map_err(|_| EncodeError::unsupported("residual LZ77 Table C.1 params", "Table C.1"))
}

/// Smallest Table C.1-representable `min_symbol` above every literal token,
/// still leaving ANS room for length symbols (`≤ 224`).
fn choose_min_symbol(max_literal_token: u32) -> Option<u32> {
    let need = max_literal_token.saturating_add(1).max(8);
    if need > RESIDUAL_LZ77_MAX_MIN_SYMBOL {
        return None;
    }
    // Every value in 8..=32775 is representable as `8 + u(15)`.
    Some(need)
}

fn max_token_in_census(
    census: &TokenCensus,
    num_contexts: usize,
    config: &HybridUintConfig,
) -> Result<u32> {
    let mut max_token = 0u32;
    for ctx in 0..num_contexts {
        let Some(hist) = census.context(ctx) else {
            continue;
        };
        for (value, _) in hist.iter() {
            let split = config.tokenize(value).map_err(EncodeError::from)?;
            max_token = max_token.max(split.token);
        }
    }
    Ok(max_token)
}

/// One residual-stream event after match finding (`u16` context keeps `LzEvent`
/// compact at 12 B instead of 24 B on 64-bit hosts).
#[derive(Debug, Clone, Copy)]
enum LzEvent {
    Lit {
        ctx: u16,
        value: u32,
    },
    Copy {
        ctx: u16,
        length: u32,
        raw_distance: u32,
    },
}

/// Greedy longest-match LZ77 over a residual value sequence.
///
/// Distance is 1-based in the residual window; `raw_distance` is the C.3.3 wire
/// value for `dist_multiplier`. Search lookback is [`residual_lz77_lookback`]
/// (256 symbols in production; see that helper for the Phase 4D measurement).
///
/// Match finding uses a 3-symbol hash chain over the lookback window (Phase 4D).
/// Ties keep the nearest (smallest distance) match, matching the pre-4D reverse
/// linear scan.
#[cfg(test)]
fn greedy_lz77_events(
    events: &[(u16, u32)],
    min_length: u32,
    max_length: u32,
    dist_multiplier: u32,
) -> Vec<LzEvent> {
    greedy_lz77_events_mode(events, min_length, max_length, dist_multiplier, false)
}

fn greedy_lz77_events_mode(
    events: &[(u16, u32)],
    min_length: u32,
    max_length: u32,
    dist_multiplier: u32,
    fast_lz77: bool,
) -> Vec<LzEvent> {
    if fast_lz77 {
        return greedy_lz77_events_fast(events, min_length, max_length, dist_multiplier);
    }
    let lookback = residual_lz77_lookback(dist_multiplier);
    greedy_lz77_events_lookback(events, min_length, max_length, dist_multiplier, lookback)
}

/// Fast Effort-1 LZ77 matcher: fixed 256-symbol lookback, stack-resident
/// hash/ring table (zero heap allocation for chain links), no 32-special-distance
/// per-pixel probe, and no 1-step lazy lookahead.
fn greedy_lz77_events_fast(
    events: &[(u16, u32)],
    min_length: u32,
    max_length: u32,
    dist_multiplier: u32,
) -> Vec<LzEvent> {
    let n = events.len();
    let min_len = min_length as usize;
    let max_len = max_length as usize;
    if n < min_len {
        return events
            .iter()
            .map(|&(ctx, value)| LzEvent::Lit { ctx, value })
            .collect();
    }
    const FAST_LOOKBACK: usize = 256;
    const RING_MASK: usize = FAST_LOOKBACK - 1;
    const NONE: u32 = u32::MAX;
    const BUCKETS: usize = 1024;
    const BUCKET_MASK: usize = BUCKETS - 1;
    const MAX_CHAIN_STEPS: usize = 16;

    let mut head = [NONE; BUCKETS];
    let mut prev = [NONE; FAST_LOOKBACK];
    let mut out = Vec::with_capacity(n);

    let insert =
        |pos: usize, head_ref: &mut [u32; BUCKETS], prev_ref: &mut [u32; FAST_LOOKBACK]| {
            if pos + 2 >= n {
                return;
            }
            let h = residual_lz77_hash3(events, pos, BUCKET_MASK);
            if let Some(slot) = prev_ref.get_mut(pos & RING_MASK) {
                *slot = head_ref.get(h).copied().unwrap_or(NONE);
            }
            if let Some(slot) = head_ref.get_mut(h) {
                *slot = u32::try_from(pos).unwrap_or(NONE);
            }
        };

    let mut i = 0usize;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let search_start = i.saturating_sub(FAST_LOOKBACK);
        if min_len >= 3 && i + 2 < n {
            let a0 = events.get(i).map(|e| e.1);
            let a1 = events.get(i + 1).map(|e| e.1);
            let a2 = events.get(i + 2).map(|e| e.1);
            let h = residual_lz77_hash3(events, i, BUCKET_MASK);
            let mut pos = head.get(h).copied().unwrap_or(NONE);
            let mut steps = 0usize;
            while pos != NONE && steps < MAX_CHAIN_STEPS {
                let start = pos as usize;
                if start < search_start {
                    break;
                }
                if events.get(start).map(|e| e.1) == a0
                    && events.get(start + 1).map(|e| e.1) == a1
                    && events.get(start + 2).map(|e| e.1) == a2
                {
                    let mut len = 3usize;
                    while len < max_len
                        && i + len < n
                        && events.get(start + len).map(|e| e.1) == events.get(i + len).map(|e| e.1)
                    {
                        len += 1;
                    }
                    if len >= min_len && len > best_len {
                        best_len = len;
                        best_dist = i - start;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
                pos = prev.get(start & RING_MASK).copied().unwrap_or(NONE);
                steps += 1;
            }
        } else {
            for start in (search_start..i).rev() {
                if best_len == max_len {
                    break;
                }
                if events.get(start).map(|e| e.1) != events.get(i).map(|e| e.1) {
                    continue;
                }
                let mut len = 1usize;
                while len < max_len
                    && i + len < n
                    && events.get(start + len).map(|e| e.1) == events.get(i + len).map(|e| e.1)
                {
                    len += 1;
                }
                if len >= min_len && len > best_len {
                    best_len = len;
                    best_dist = i - start;
                }
            }
        }

        let short_zero_run = best_len > 0
            && best_len <= 4
            && (0..best_len).all(|k| events.get(i + k).is_some_and(|e| e.1 == 0));

        if best_len >= min_len && !short_zero_run {
            let ctx = events.get(i).map_or(0, |e| e.0);
            if let Ok(raw_distance) = encode_raw_distance(best_dist as u64, dist_multiplier) {
                out.push(LzEvent::Copy {
                    ctx,
                    length: u32::try_from(best_len).unwrap_or(max_length),
                    raw_distance,
                });
                for k in 0..best_len {
                    insert(i + k, &mut head, &mut prev);
                }
                i += best_len;
                continue;
            }
        }
        let (ctx, value) = events.get(i).copied().unwrap_or((0, 0));
        out.push(LzEvent::Lit { ctx, value });
        insert(i, &mut head, &mut prev);
        i += 1;
    }
    out
}

/// Same as [`greedy_lz77_events`] with an explicit lookback (tests / measurement).
///
/// Combines a bounded 3-symbol hash chain (`MAX_CHAIN_STEPS = 64`) with explicit
/// probing of key 2D `SPECIAL_DISTANCES` (`M`, `M ± 1`, `2M`, `3M`, `4M`) and
/// 1-step lazy match lookahead so long vertical/2D copies are never missed even
/// when constant-zero runs saturate a hash bucket.
fn greedy_lz77_events_lookback(
    events: &[(u16, u32)],
    min_length: u32,
    max_length: u32,
    dist_multiplier: u32,
    lookback: usize,
) -> Vec<LzEvent> {
    let n = events.len();
    let mut out = Vec::with_capacity(n);
    let min_len = min_length as usize;
    let max_len = max_length as usize;
    const NONE: u32 = u32::MAX;
    const MAX_CHAIN_STEPS: usize = 64;
    let buckets = if n > 8192 { 65_536usize } else { 4096usize };
    let bucket_mask = buckets - 1;
    let mut head = vec![NONE; buckets];
    let mut prev = vec![NONE; n];

    // Precompute distinct positive 2D special-distance offsets within `lookback`.
    let mut special_dists: Vec<usize> = Vec::new();
    if dist_multiplier > 0 {
        let m = i64::from(dist_multiplier);
        for &(dx, dy) in jpxl_entropy::lz77::SPECIAL_DISTANCES.iter().take(32) {
            let d = i64::from(dx) + m * i64::from(dy);
            if let Ok(du) = usize::try_from(d)
                && du >= 1
                && du <= lookback
                && !special_dists.contains(&du)
            {
                special_dists.push(du);
            }
        }
    }

    let find_best = |at_idx: usize, head_ref: &[u32], prev_ref: &[u32]| -> (usize, usize) {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let search_start = at_idx.saturating_sub(lookback);
        if min_len >= 3
            && let Some(at_tail) = events.get(at_idx..)
            && let Some(&[(_, a0), (_, a1), (_, a2)]) = at_tail.first_chunk::<3>()
        {
            let h = residual_lz77_hash3(events, at_idx, bucket_mask);
            let mut pos = head_ref.get(h).copied().unwrap_or(NONE);
            let mut steps = 0usize;
            while pos != NONE && steps < MAX_CHAIN_STEPS {
                let start = pos as usize;
                if start < search_start {
                    break;
                }
                if let Some(st_tail) = events.get(start..)
                    && let Some(&[(_, s0), (_, s1), (_, s2)]) = st_tail.first_chunk::<3>()
                    && s0 == a0
                    && s1 == a1
                    && s2 == a2
                {
                    let len = 3usize
                        + st_tail
                            .get(3..)
                            .unwrap_or(&[])
                            .iter()
                            .zip(at_tail.get(3..).unwrap_or(&[]))
                            .take(max_len.saturating_sub(3))
                            .take_while(|(x, y)| x.1 == y.1)
                            .count();
                    if len >= min_len && len > best_len {
                        best_len = len;
                        best_dist = at_idx - start;
                        if best_len == max_len {
                            return (best_len, best_dist);
                        }
                    }
                }
                pos = prev_ref.get(start).copied().unwrap_or(NONE);
                steps += 1;
            }
            for &dist in &special_dists {
                if dist > at_idx || best_len == max_len {
                    continue;
                }
                let start = at_idx - dist;
                if start < search_start {
                    continue;
                }
                if let Some(st_tail) = events.get(start..)
                    && let Some(&[(_, s0), (_, s1), (_, s2)]) = st_tail.first_chunk::<3>()
                    && s0 == a0
                    && s1 == a1
                    && s2 == a2
                {
                    let len = 3usize
                        + st_tail
                            .get(3..)
                            .unwrap_or(&[])
                            .iter()
                            .zip(at_tail.get(3..).unwrap_or(&[]))
                            .take(max_len.saturating_sub(3))
                            .take_while(|(x, y)| x.1 == y.1)
                            .count();
                    if len >= min_len && (len > best_len || (len == best_len && dist < best_dist)) {
                        best_len = len;
                        best_dist = dist;
                    }
                }
            }
        } else {
            for start in (search_start..at_idx).rev() {
                if best_len == max_len {
                    break;
                }
                if events.get(start).map(|e| e.1) != events.get(at_idx).map(|e| e.1) {
                    continue;
                }
                let mut len = 1usize;
                while len < max_len
                    && at_idx + len < n
                    && events.get(start + len).map(|e| e.1) == events.get(at_idx + len).map(|e| e.1)
                {
                    len += 1;
                }
                if len >= min_len && len > best_len {
                    best_len = len;
                    best_dist = at_idx - start;
                }
            }
        }
        (best_len, best_dist)
    };

    let mut i = 0usize;
    while i < n {
        let (best_len, best_dist) = find_best(i, &head, &prev);

        // Short zero-literal runs (`len <= 4` of all `0`s) cost ~2-4 bits as
        // ANS literals vs ~12+ bits as a `(length, distance)` copy pair; gate
        // them out unless the zero run is at least 5 symbols long!
        let short_zero_run = best_len > 0
            && best_len <= 4
            && (0..best_len).all(|k| events.get(i + k).is_some_and(|e| e.1 == 0));

        if best_len >= min_len && !short_zero_run {
            // 1-step lazy match lookahead: if advancing by 1 literal yields a
            // match at `i + 1` strictly longer by >= 2 symbols, emit literal `i`.
            if best_len + 2 <= max_len && i + 1 < n {
                insert_lz77_chain(events, i, &mut head, &mut prev);
                let (next_len, _) = find_best(i + 1, &head, &prev);
                if next_len >= best_len + 2 {
                    let (ctx, value) = events.get(i).copied().unwrap_or((0, 0));
                    out.push(LzEvent::Lit { ctx, value });
                    i += 1;
                    continue;
                }
                // Otherwise keep the match at `i` (note `i` is already in chain!).
                let ctx = events.get(i).map_or(0, |e| e.0);
                if let Ok(raw_distance) = encode_raw_distance(best_dist as u64, dist_multiplier) {
                    out.push(LzEvent::Copy {
                        ctx,
                        length: u32::try_from(best_len).unwrap_or(max_length),
                        raw_distance,
                    });
                    for k in 1..best_len {
                        insert_lz77_chain(events, i + k, &mut head, &mut prev);
                    }
                    i += best_len;
                    continue;
                }
                let (ctx, value) = events.get(i).copied().unwrap_or((0, 0));
                out.push(LzEvent::Lit { ctx, value });
                i += 1;
                continue;
            }

            let ctx = events.get(i).map_or(0, |e| e.0);
            let Ok(raw_distance) = encode_raw_distance(best_dist as u64, dist_multiplier) else {
                let (ctx, value) = events.get(i).copied().unwrap_or((0, 0));
                out.push(LzEvent::Lit { ctx, value });
                insert_lz77_chain(events, i, &mut head, &mut prev);
                i += 1;
                continue;
            };
            out.push(LzEvent::Copy {
                ctx,
                length: u32::try_from(best_len).unwrap_or(max_length),
                raw_distance,
            });
            for k in 0..best_len {
                insert_lz77_chain(events, i + k, &mut head, &mut prev);
            }
            i += best_len;
        } else {
            let (ctx, value) = events.get(i).copied().unwrap_or((0, 0));
            out.push(LzEvent::Lit { ctx, value });
            insert_lz77_chain(events, i, &mut head, &mut prev);
            i += 1;
        }
    }
    out
}

/// 3-symbol residual hash for the LZ77 chain (bucketed by `mask = 2^k - 1`).
fn residual_lz77_hash3(events: &[(u16, u32)], i: usize, mask: usize) -> usize {
    let a = events.get(i).map_or(0, |e| e.1);
    let b = events.get(i + 1).map_or(0, |e| e.1);
    let c = events.get(i + 2).map_or(0, |e| e.1);
    let mut h = a
        .wrapping_mul(0x9e37_79b9)
        .wrapping_add(b.wrapping_mul(0x85eb_ca6b))
        .wrapping_add(c.wrapping_mul(0xc2b2_ae35));
    h ^= h >> 16;
    (h as usize) & mask
}

fn insert_lz77_chain(events: &[(u16, u32)], pos: usize, head: &mut [u32], prev: &mut [u32]) {
    // Sentinel matching `greedy_lz77_events_lookback`'s chain terminator.
    const NONE: u32 = u32::MAX;
    if pos + 2 >= events.len() || head.is_empty() {
        return;
    }
    let h = residual_lz77_hash3(events, pos, head.len() - 1);
    if let Some(slot) = prev.get_mut(pos) {
        *slot = head.get(h).copied().unwrap_or(NONE);
    }
    if let Some(slot) = head.get_mut(h) {
        *slot = u32::try_from(pos).unwrap_or(NONE);
    }
}

pub(crate) fn seed_empty_contexts(census: &mut TokenCensus, num_contexts: usize, force_all: bool) {
    if force_all {
        for ctx in 0..num_contexts {
            let _ = census.record(ctx, 0);
        }
        return;
    }
    for ctx in 0..num_contexts {
        if census
            .context(ctx)
            .is_none_or(|h| h.iter().next().is_none())
        {
            let _ = census.record(ctx, 0);
        }
    }
}

/// Appends every bit of `src` onto `dst` (order-preserving, not byte-aligned).
fn append_bits(dst: &mut BitWriter, src: &BitWriter) {
    // Prefer the bulk path: no clone, no per-bit replay.
    if let Err(err) = dst.append_writer(src) {
        // A well-formed source should never overflow accounting; fall back so
        // an unexpected edge cannot abort emission with a silent skip.
        debug_assert!(false, "append_writer failed: {err:?}");
        let bits = src.bit_len();
        let bytes = src.as_bytes();
        for i in 0..bits {
            let byte_index = usize::try_from(i / 8).unwrap_or(0);
            let bit_index = i % 8;
            let set = bytes
                .get(byte_index)
                .is_some_and(|b| (b >> bit_index) & 1 == 1);
            dst.write_bit(set);
        }
    }
}

/// Picks a hybrid-uint config by estimated token Shannon cost on the census.
///
/// When `max_literal_token` is `Some(m)`, every hybrid-uint token of a *value*
/// (not a direct LZ77 length token) must be `< m` so it cannot collide with
/// length-trigger symbols.
pub(crate) fn best_hybrid_config(
    census: &TokenCensus,
    num_contexts: usize,
    max_literal_token: Option<u32>,
) -> Result<HybridUintConfig> {
    let mut best: Option<(f64, HybridUintConfig)> = None;
    for &(split, msb, lsb) in HYBRID_CANDIDATES {
        let Ok(config) = HybridUintConfig::new(split, msb, lsb) else {
            continue;
        };
        if let Some(cap) = max_literal_token
            && !literals_below_min_symbol(census, num_contexts, &config, cap)
        {
            continue;
        }
        let cost = hybrid_data_cost(census, num_contexts, &config);
        if best.is_none_or(|(c, _)| cost < c) {
            best = Some((cost, config));
        }
    }
    best.map(|(_, c)| c).ok_or_else(|| {
        EncodeError::unsupported("any hybrid-uint configuration for residuals", "C.2.3")
    })
}

/// Picks the best [`HybridUintConfig`] for a single pre-clustered context
/// (used for the dedicated LZ77 distance context).
#[allow(
    clippy::cast_precision_loss,
    reason = "counts fit comfortably inside f64's exact integer range"
)]
pub(crate) fn best_hybrid_config_for_ctx(
    census: &TokenCensus,
    ctx: usize,
) -> Option<HybridUintConfig> {
    best_hybrid_config_for_ctx_capped(census, ctx, u32::MAX)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "counts fit comfortably inside f64's exact integer range"
)]
fn best_hybrid_config_for_ctx_capped(
    census: &TokenCensus,
    ctx: usize,
    max_literal_token: u32,
) -> Option<HybridUintConfig> {
    let hist = census.context(ctx)?;
    let mut best: Option<(f64, HybridUintConfig)> = None;
    for &(split, msb, lsb) in HYBRID_CANDIDATES {
        let Ok(config) = HybridUintConfig::new(split, msb, lsb) else {
            continue;
        };
        let mut token_counts: Vec<u64> = Vec::new();
        let mut extra_bits = 0.0f64;
        let mut ok = true;
        for (value, count) in hist.iter() {
            let Ok(split_tok) = config.tokenize(value) else {
                ok = false;
                break;
            };
            if split_tok.token >= max_literal_token {
                ok = false;
                break;
            }
            let token = usize::try_from(split_tok.token).unwrap_or(usize::MAX);
            if token_counts.len() <= token {
                token_counts.resize(token + 1, 0);
            }
            if let Some(slot) = token_counts.get_mut(token) {
                *slot = slot.saturating_add(count);
            }
            extra_bits += count as f64 * f64::from(split_tok.extra_bits);
        }
        if !ok {
            continue;
        }
        let total: u64 = token_counts.iter().sum();
        let mut data = 0.0f64;
        if total > 0 {
            for &c in &token_counts {
                if c > 0 {
                    let p = c as f64 / total as f64;
                    data += -(c as f64) * p.log2();
                }
            }
        }
        let cost = data + extra_bits;
        if best.is_none_or(|(b, _)| cost < b) {
            best = Some((cost, config));
        }
    }
    best.map(|(_, c)| c)
}

/// Greedy Jensen-Shannon context clustering for multi-leaf Modular residual
/// streams when merging two leaf histograms saves more than an ANS histogram header.
#[allow(clippy::cast_precision_loss, reason = "entropy pricing only")]
fn cluster_residual_contexts(census: &TokenCensus, num_contexts: usize) -> (Vec<u8>, usize) {
    if num_contexts <= 1 || num_contexts > 255 {
        let map: Vec<u8> = (0..num_contexts)
            .map(|i| u8::try_from(i.min(255)).unwrap_or(0))
            .collect();
        let n = map.iter().copied().max().map_or(1, |m| usize::from(m) + 1);
        return (map, n);
    }
    const MERGE_THRESHOLD_BITS: f64 = 112.0;
    let mut hists: Vec<[u64; 32]> = vec![[0u64; 32]; num_contexts];
    let mut totals: Vec<u64> = vec![0u64; num_contexts];
    for ctx in 0..num_contexts {
        if let Some(raw) = census.context(ctx)
            && let (Some(bins), Some(tot)) = (hists.get_mut(ctx), totals.get_mut(ctx))
        {
            for (val, cnt) in raw.iter() {
                let bucket = if val < 16 {
                    val as usize
                } else {
                    (16 + (31 - val.leading_zeros() - 4) as usize).min(31)
                };
                if let Some(b) = bins.get_mut(bucket) {
                    *b = b.saturating_add(cnt);
                }
                *tot = tot.saturating_add(cnt);
            }
        }
    }
    let shannon = |bins: &[u64; 32], total: u64| -> f64 {
        if total == 0 {
            return 0.0;
        }
        let tf = total as f64;
        bins.iter()
            .filter(|&&c| c > 0)
            .map(|&c| -(c as f64) * (c as f64 / tf).log2())
            .sum()
    };
    let mut alive: Vec<bool> = vec![true; num_contexts];
    let mut parent: Vec<usize> = (0..num_contexts).collect();
    loop {
        let mut best_pair: Option<(f64, usize, usize)> = None;
        for i in 0..num_contexts {
            if !alive.get(i).copied().unwrap_or(false) {
                continue;
            }
            let (Some(hi), Some(&ti)) = (hists.get(i), totals.get(i)) else {
                continue;
            };
            let ci = shannon(hi, ti);
            for j in (i + 1)..num_contexts {
                if !alive.get(j).copied().unwrap_or(false) {
                    continue;
                }
                let (Some(hj), Some(&tj)) = (hists.get(j), totals.get(j)) else {
                    continue;
                };
                let cj = shannon(hj, tj);
                let mut merged = [0u64; 32];
                for ((m, &a), &b) in merged.iter_mut().zip(hi.iter()).zip(hj.iter()) {
                    *m = a + b;
                }
                let delta = shannon(&merged, ti + tj) - (ci + cj);
                if delta <= MERGE_THRESHOLD_BITS && best_pair.is_none_or(|(b, _, _)| delta < b) {
                    best_pair = Some((delta, i, j));
                }
            }
        }
        let Some((_, i, j)) = best_pair else {
            break;
        };
        if let (Some(&hj), Some(&tj)) = (hists.get(j), totals.get(j)) {
            if let Some(hi) = hists.get_mut(i) {
                for (a, &b) in hi.iter_mut().zip(hj.iter()) {
                    *a += b;
                }
            }
            if let Some(ti) = totals.get_mut(i) {
                *ti += tj;
            }
        }
        if let Some(aj) = alive.get_mut(j) {
            *aj = false;
        }
        for p in &mut parent {
            if *p == j {
                *p = i;
            }
        }
    }
    let mut dense_id = vec![u8::MAX; num_contexts];
    let mut next = 0u8;
    let mut out = Vec::with_capacity(num_contexts);
    for &root in &parent {
        let id = match dense_id.get(root).copied() {
            Some(existing) if existing != u8::MAX => existing,
            _ => {
                let assigned = next;
                next = next.saturating_add(1);
                if let Some(slot) = dense_id.get_mut(root) {
                    *slot = assigned;
                }
                assigned
            }
        };
        out.push(id);
    }
    (out, usize::from(next).max(1))
}

/// Computes H.3's `dist_multiplier` for a section: the largest width among the
/// section's active channels, clipped to the group rectangle when `rect` is `Some`.
fn section_dist_multiplier(source: &ModularSource, indices: &[usize], rect: Option<Rect>) -> u32 {
    indices
        .iter()
        .filter_map(|&i| {
            let ch = source.channels.get(i)?;
            let sample_rect = channel_sample_rect(ch, rect);
            (sample_rect.width > 0 && sample_rect.height > 0).then_some(sample_rect.width)
        })
        .max()
        .unwrap_or(0)
}

fn channel_sample_rect(ch: &CodedChannel, rect: Option<Rect>) -> Rect {
    match rect {
        None => Rect {
            x0: 0,
            y0: 0,
            width: ch.width,
            height: ch.height,
        },
        Some(r) => {
            let hs = u32::try_from(ch.hshift.clamp(0, 31)).unwrap_or(0);
            let vs = u32::try_from(ch.vshift.clamp(0, 31)).unwrap_or(0);
            let x0 = r.x0 >> hs;
            let y0 = r.y0 >> vs;
            let x1 = (r.x0 + r.width).div_ceil(1u32 << hs);
            let y1 = (r.y0 + r.height).div_ceil(1u32 << vs);
            let width = x1.saturating_sub(x0).min(ch.width.saturating_sub(x0));
            let height = y1.saturating_sub(y0).min(ch.height.saturating_sub(y0));
            Rect {
                x0,
                y0,
                width,
                height,
            }
        }
    }
}

fn literals_below_min_symbol(
    census: &TokenCensus,
    num_contexts: usize,
    config: &HybridUintConfig,
    min_symbol: u32,
) -> bool {
    for ctx in 0..num_contexts {
        let Some(hist) = census.context(ctx) else {
            continue;
        };
        for (value, _) in hist.iter() {
            let Ok(split) = config.tokenize(value) else {
                return false;
            };
            if split.token >= min_symbol {
                return false;
            }
        }
    }
    true
}

#[allow(
    clippy::cast_precision_loss,
    reason = "token counts fit inside f64's exact integer range"
)]
fn hybrid_data_cost(census: &TokenCensus, num_contexts: usize, config: &HybridUintConfig) -> f64 {
    let mut token_counts: Vec<u64> = Vec::new();
    let mut total_cost = 0.0f64;
    for ctx in 0..num_contexts {
        let Some(hist) = census.context(ctx) else {
            continue;
        };
        token_counts.fill(0);
        let mut extra_bits = 0.0f64;
        for (value, count) in hist.iter() {
            let Ok(split) = config.tokenize(value) else {
                return f64::INFINITY;
            };
            let token = split.token as usize;
            if token_counts.len() <= token {
                token_counts.resize(token + 1, 0);
            }
            if let Some(slot) = token_counts.get_mut(token) {
                *slot = slot.saturating_add(count);
            }
            extra_bits += count as f64 * f64::from(split.extra_bits);
        }
        let ctx_total: u64 = token_counts.iter().sum();
        if ctx_total == 0 {
            continue;
        }
        let mut ctx_data = 0.0f64;
        for &c in &token_counts {
            if c != 0 {
                let p = c as f64 / ctx_total as f64;
                ctx_data += -(c as f64) * p.log2();
            }
        }
        total_cost += ctx_data + extra_bits;
    }
    total_cost
}

/// Residuals for selected channels at full geometry or a group rectangle.
fn collect_residuals_indices(
    source: &ModularSource,
    indices: &[usize],
    rect: Option<Rect>,
) -> Result<Vec<(u16, u32)>> {
    collect_residuals_indices_stream(source, indices, rect, 0)
}

fn gather_prev_channels<'a>(
    source: &'a ModularSource,
    indices: &[usize],
    local_pos: usize,
    cur_rect: Rect,
    rect: Option<Rect>,
) -> Vec<PrevChannel<'a>> {
    if !source.tree.uses_previous_channels() || local_pos == 0 {
        return Vec::new();
    }
    let mut prev = Vec::new();
    for &prev_idx in indices.get(..local_pos).unwrap_or(&[]).iter().rev() {
        let Some(other) = source.channels.get(prev_idx) else {
            continue;
        };
        let other_rect = channel_sample_rect(other, rect);
        if other_rect.width == cur_rect.width && other_rect.height == cur_rect.height {
            prev.push(PrevChannel {
                data: &other.data,
                stride: other.width,
                rect: other_rect,
            });
        }
    }
    prev
}

fn collect_single_channel_residuals(
    source: &ModularSource,
    indices: &[usize],
    local_pos: usize,
    channel_idx: usize,
    local_channel: u32,
    rect: Option<Rect>,
    stream_index: u32,
) -> Result<Vec<(u16, u32)>> {
    let mut out = Vec::new();
    let Some(ch) = source.channels.get(channel_idx) else {
        return Ok(out);
    };
    let sample_rect = channel_sample_rect(ch, rect);
    if sample_rect.width == 0 || sample_rect.height == 0 {
        return Ok(out);
    }
    let prev = gather_prev_channels(source, indices, local_pos, sample_rect, rect);
    if source.allow_lossy {
        collect_plane_residuals_lossy(
            &ch.data,
            ch.width,
            sample_rect,
            &source.tree,
            local_channel,
            stream_index,
            &mut out,
        )?;
    } else {
        collect_plane_residuals(
            &ch.data,
            ch.width,
            sample_rect,
            &source.tree,
            local_channel,
            stream_index,
            &prev,
            &mut out,
        )?;
    }
    Ok(out)
}

fn collect_residuals_indices_stream(
    source: &ModularSource,
    indices: &[usize],
    rect: Option<Rect>,
    stream_index: u32,
) -> Result<Vec<(u16, u32)>> {
    let mut out = Vec::new();
    for (local_idx, &i) in indices.iter().enumerate() {
        let local_channel = u32::try_from(local_idx).unwrap_or(u32::MAX);
        out.extend(collect_single_channel_residuals(
            source,
            indices,
            local_idx,
            i,
            local_channel,
            rect,
            stream_index,
        )?);
    }
    Ok(out)
}

/// Stratified `(row, weight)` schedule for sampled residual scoring:
/// - Row `0` (where top-edge boundary substitutions apply) is visited with
///   exact weight `1` so boundary transitions are never extrapolated by `row_stride`.
/// - Interior rows `1..height` are partitioned into bands of height `row_stride`,
///   visiting each band's midpoint row with weight equal to the band's true height
///   (and always visiting `height - 1` when `height <= row_stride + 1`), so total
///   weight across all visited rows equals `height` identically!
fn stratified_row_bands(height: u32, row_stride: u32) -> Vec<(u32, u64)> {
    if height == 0 {
        return Vec::new();
    }
    let s = row_stride.max(1);
    if s == 1 || height <= 2 {
        return (0..height).map(|y| (y, 1u64)).collect();
    }
    let mut bands = Vec::with_capacity((height / s) as usize + 3);
    bands.push((0u32, 1u64));
    let mut b0 = 1u32;
    while b0 < height {
        let b1 = b0.saturating_add(s).min(height);
        let span = b1 - b0;
        let rep = if b1 == height {
            height - 1
        } else {
            b0 + span / 2
        };
        bands.push((rep, u64::from(span)));
        b0 = b1;
    }
    bands
}

/// Rows visited by the sampled scorer (`0, row_stride, 2*row_stride, ...`,
/// always including `height - 1`).
pub(crate) fn sampled_rows(height: u32, row_stride: u32) -> Vec<u32> {
    if height == 0 {
        return Vec::new();
    }
    let stride_u32 = row_stride.max(1);
    let mut rows: Vec<u32> = (0..height).step_by(stride_u32 as usize).collect();
    if rows.last().copied() != Some(height - 1) {
        rows.push(height - 1);
    }
    rows
}

fn pack_scaled_residual(sample: i64, prediction: i64, offset: i32, multiplier: u32) -> Result<u32> {
    let diff = sample - prediction - i64::from(offset);
    let m = i64::from(multiplier.max(1));
    if m > 1 && diff % m != 0 {
        return Err(EncodeError::ValueOutOfRange {
            what: "non-divisible lossless MA leaf residual",
            value: diff,
        });
    }
    let q = if m > 1 { diff / m } else { diff };
    let q_i32 = i32::try_from(q).map_err(|_| EncodeError::ValueOutOfRange {
        what: "modular residual",
        value: q,
    })?;
    Ok(pack_signed(q_i32))
}

#[allow(clippy::too_many_arguments, reason = "internal stratified sampler")]
fn collect_plane_residuals_stratified(
    plane: &[i32],
    width: u32,
    height: u32,
    row_stride: u32,
    tree: &MaTree,
    local_channel: u32,
    prev: &[PrevChannel<'_>],
    census: &mut TokenCensus,
    any: &mut bool,
) -> Result<()> {
    let stride = usize::try_from(width).unwrap_or(usize::MAX);
    let at = |x: u32, y: u32| -> i64 {
        let index = usize::try_from(y)
            .ok()
            .and_then(|row| row.checked_mul(stride))
            .and_then(|row| usize::try_from(x).ok().and_then(|x| row.checked_add(x)));
        index
            .and_then(|i| plane.get(i))
            .map_or(0, |&v| i64::from(v))
    };
    let bands = stratified_row_bands(height, row_stride);
    if tree.uses_weighted_state() {
        use jpxl_core::limits::{AllocGuard, Limits};
        use jpxl_core::modular_weighted::WeightedState;
        let header = tree.wp_header();
        let mut guard = AllocGuard::new(&Limits::relaxed());
        let mut wp_state = WeightedState::new(width, &mut guard)?;
        let mut band_cursor = 0usize;
        for y in 0..height {
            let weight = match bands.get(band_cursor).copied() {
                Some((ry, w)) if ry == y => {
                    band_cursor += 1;
                    w
                }
                _ => 0,
            };
            for x in 0..width {
                let nb = weighted_neighbours(&at, x, y, width);
                let wp = wp_state.predict(header, &nb, x);
                let sample = at(x, y);
                if weight > 0 {
                    let env = PropertyEnv {
                        local_channel,
                        stream_index: 0,
                        width,
                        max_error: wp.max_error,
                    };
                    let (ctx, predictor, offset, multiplier) =
                        tree.leaf_full_at_with_prev(&at, x, y, env, prev);
                    let prediction = if predictor == Predictor::Weighted {
                        (wp.prediction + 3) >> 3
                    } else {
                        predict_from_neighbours(&nb, predictor)
                    };
                    let packed = pack_scaled_residual(sample, prediction, offset, multiplier)?;
                    census.record_many(ctx, packed, weight)?;
                    *any = true;
                }
                let sample_i32 =
                    i32::try_from(sample).map_err(|_| EncodeError::ValueOutOfRange {
                        what: "modular sample",
                        value: sample,
                    })?;
                wp_state.update(x, &wp, sample_i32);
            }
            wp_state.advance_row();
        }
        return Ok(());
    }

    let env = PropertyEnv {
        local_channel,
        stream_index: 0,
        width,
        max_error: 0,
    };
    for (y, weight) in bands {
        for x in 0..width {
            let (ctx, predictor, offset, multiplier) =
                tree.leaf_full_at_with_prev(&at, x, y, env, prev);
            let prediction = predict_at(&at, x, y, width, predictor);
            let packed = pack_scaled_residual(at(x, y), prediction, offset, multiplier)?;
            census.record_many(ctx, packed, weight)?;
            *any = true;
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal modular residual collector"
)]
fn collect_plane_residuals(
    plane: &[i32],
    stride: u32,
    rect: Rect,
    tree: &MaTree,
    local_channel: u32,
    stream_index: u32,
    prev: &[PrevChannel<'_>],
    out: &mut Vec<(u16, u32)>,
) -> Result<()> {
    if tree.uses_weighted_state() {
        return collect_plane_residuals_weighted(
            plane,
            stride,
            rect,
            tree,
            local_channel,
            stream_index,
            prev,
            out,
        );
    }

    let stride = usize::try_from(stride).unwrap_or(usize::MAX);
    let at = |x: u32, y: u32| -> i64 {
        let index = usize::try_from(rect.y0 + y)
            .ok()
            .and_then(|row| row.checked_mul(stride))
            .and_then(|row| {
                usize::try_from(rect.x0 + x)
                    .ok()
                    .and_then(|x| row.checked_add(x))
            });
        index
            .and_then(|i| plane.get(i))
            .map_or(0, |&v| i64::from(v))
    };

    if tree.num_contexts() == 1 && !tree.has_scaled_leaf() {
        let predictor = tree.primary_predictor();
        if predictor == Predictor::Zero {
            for y in 0..rect.height {
                for x in 0..rect.width {
                    let residual =
                        i32::try_from(at(x, y)).map_err(|_| EncodeError::ValueOutOfRange {
                            what: "modular residual",
                            value: at(x, y),
                        })?;
                    out.push((0, pack_signed(residual)));
                }
            }
            return Ok(());
        }
        for y in 0..rect.height {
            for x in 0..rect.width {
                let prediction = predict_at(&at, x, y, rect.width, predictor);
                let residual = at(x, y) - prediction;
                let residual =
                    i32::try_from(residual).map_err(|_| EncodeError::ValueOutOfRange {
                        what: "modular residual",
                        value: residual,
                    })?;
                out.push((0, pack_signed(residual)));
            }
        }
        return Ok(());
    }

    let env = PropertyEnv {
        local_channel,
        stream_index,
        width: rect.width,
        max_error: 0,
    };
    for y in 0..rect.height {
        for x in 0..rect.width {
            let (ctx, predictor, offset, multiplier) =
                tree.leaf_full_at_with_prev(&at, x, y, env, prev);
            let prediction = predict_at(&at, x, y, rect.width, predictor);
            let packed = pack_scaled_residual(at(x, y), prediction, offset, multiplier)?;
            let ctx_u16 = u16::try_from(ctx).map_err(|_| EncodeError::ValueOutOfRange {
                what: "modular context",
                value: i64::try_from(ctx).unwrap_or(i64::MAX),
            })?;
            out.push((ctx_u16, packed));
        }
    }
    Ok(())
}

/// Full sequential collection for a tree using [`Predictor::Weighted`] or
/// Table H.4 property `15` (`max_error`).
#[allow(
    clippy::too_many_arguments,
    reason = "internal modular weighted residual collector"
)]
fn collect_plane_residuals_weighted(
    plane: &[i32],
    stride: u32,
    rect: Rect,
    tree: &MaTree,
    local_channel: u32,
    stream_index: u32,
    prev: &[PrevChannel<'_>],
    out: &mut Vec<(u16, u32)>,
) -> Result<()> {
    use jpxl_core::limits::{AllocGuard, Limits};
    use jpxl_core::modular_weighted::WeightedState;

    let stride_usize = usize::try_from(stride).unwrap_or(usize::MAX);
    let at = |x: u32, y: u32| -> i64 {
        let index = usize::try_from(rect.y0 + y)
            .ok()
            .and_then(|row| row.checked_mul(stride_usize))
            .and_then(|row| {
                usize::try_from(rect.x0 + x)
                    .ok()
                    .and_then(|x| row.checked_add(x))
            });
        index
            .and_then(|i| plane.get(i))
            .map_or(0, |&v| i64::from(v))
    };

    let header = tree.wp_header();
    let mut guard = AllocGuard::new(&Limits::relaxed());
    let mut wp_state = WeightedState::new(rect.width, &mut guard)?;

    for y in 0..rect.height {
        for x in 0..rect.width {
            let nb = weighted_neighbours(&at, x, y, rect.width);
            let wp = wp_state.predict(header, &nb, x);
            let env = PropertyEnv {
                local_channel,
                stream_index,
                width: rect.width,
                max_error: wp.max_error,
            };
            let (ctx, predictor, offset, multiplier) =
                tree.leaf_full_at_with_prev(&at, x, y, env, prev);
            let prediction = if predictor == Predictor::Weighted {
                (wp.prediction + 3) >> 3
            } else {
                predict_from_neighbours(&nb, predictor)
            };
            let sample = at(x, y);
            let packed = pack_scaled_residual(sample, prediction, offset, multiplier)?;
            let sample_i32 = i32::try_from(sample).map_err(|_| EncodeError::ValueOutOfRange {
                what: "modular sample",
                value: sample,
            })?;
            wp_state.update(x, &wp, sample_i32);
            let ctx_u16 = u16::try_from(ctx).map_err(|_| EncodeError::ValueOutOfRange {
                what: "modular context",
                value: i64::try_from(ctx).unwrap_or(i64::MAX),
            })?;
            out.push((ctx_u16, packed));
        }
        wp_state.advance_row();
    }
    Ok(())
}

/// Closed-loop DPCM residual collection for near-lossless / lossy Modular
/// (`source.allow_lossy == true`).
///
/// Maintains a rectangle-scoped buffer of exact decoder-reconstructed samples
/// (`recon = prediction + offset + q * multiplier`) so causal neighbour
/// lookups, MA-tree properties, and `WeightedState::update` match the decoder
/// bit-for-bit without predictor drift.
fn collect_plane_residuals_lossy(
    plane: &[i32],
    stride: u32,
    rect: Rect,
    tree: &MaTree,
    local_channel: u32,
    stream_index: u32,
    out: &mut Vec<(u16, u32)>,
) -> Result<()> {
    use jpxl_core::limits::{AllocGuard, Limits};
    use jpxl_core::modular_weighted::WeightedState;

    let stride_usize = usize::try_from(stride).unwrap_or(usize::MAX);
    let rw = usize::try_from(rect.width).unwrap_or(0);
    let rh = usize::try_from(rect.height).unwrap_or(0);
    let mut recon = vec![0i32; rw.saturating_mul(rh)];
    for y in 0..rh {
        let src_row = (rect.y0 as usize + y).saturating_mul(stride_usize);
        let src_start = src_row.saturating_add(rect.x0 as usize);
        if let (Some(dst), Some(src)) = (
            recon.get_mut(y * rw..(y + 1) * rw),
            plane.get(src_start..src_start + rw),
        ) {
            dst.copy_from_slice(src);
        }
    }

    let uses_wp = tree.uses_weighted_state();
    let header = tree.wp_header();
    let mut guard = AllocGuard::new(&Limits::relaxed());
    let mut wp_state = if uses_wp {
        Some(WeightedState::new(rect.width, &mut guard)?)
    } else {
        None
    };

    for y in 0..rect.height {
        let yu = y as usize;
        for x in 0..rect.width {
            let xu = x as usize;
            let cell = yu * rw + xu;
            let orig_sample = i64::from(recon.get(cell).copied().unwrap_or(0));
            let (ctx, predictor, offset, multiplier, prediction, wp_pred) = {
                let at_recon = |px: u32, py: u32| -> i64 {
                    recon
                        .get((py as usize) * rw + (px as usize))
                        .map_or(0, |&v| i64::from(v))
                };
                if let Some(ref wp_s) = wp_state {
                    let nb = weighted_neighbours(&at_recon, x, y, rect.width);
                    let wp = wp_s.predict(header, &nb, x);
                    let env = PropertyEnv {
                        local_channel,
                        stream_index,
                        width: rect.width,
                        max_error: wp.max_error,
                    };
                    let (ctx, pred, off, mul) = tree.leaf_full_at(&at_recon, x, y, env);
                    let p_val = if pred == Predictor::Weighted {
                        (wp.prediction + 3) >> 3
                    } else {
                        predict_from_neighbours(&nb, pred)
                    };
                    (ctx, pred, off, mul, p_val, Some(wp))
                } else {
                    let env = PropertyEnv {
                        local_channel,
                        stream_index,
                        width: rect.width,
                        max_error: 0,
                    };
                    let (ctx, pred, off, mul) = tree.leaf_full_at(&at_recon, x, y, env);
                    let p_val = predict_at(&at_recon, x, y, rect.width, pred);
                    (ctx, pred, off, mul, p_val, None)
                }
            };
            let _ = predictor;
            let m = i64::from(multiplier.max(1));
            let diff = orig_sample - prediction - i64::from(offset);
            let q = if m <= 1 {
                diff
            } else if diff >= 0 {
                (diff + m / 2) / m
            } else {
                -((-diff + m / 2) / m)
            };
            let q_i32 = i32::try_from(q).map_err(|_| EncodeError::ValueOutOfRange {
                what: "lossy modular residual",
                value: q,
            })?;
            let rec_sample = narrow(prediction + i64::from(offset) + q * m);
            if let Some(slot) = recon.get_mut(cell) {
                *slot = rec_sample;
            }
            if let (Some(wp_s), Some(wp)) = (wp_state.as_mut(), wp_pred.as_ref()) {
                wp_s.update(x, wp, rec_sample);
            }
            let ctx_u16 = u16::try_from(ctx).map_err(|_| EncodeError::ValueOutOfRange {
                what: "modular context",
                value: i64::try_from(ctx).unwrap_or(i64::MAX),
            })?;
            out.push((ctx_u16, pack_signed(q_i32)));
        }
        if let Some(ref mut wp_s) = wp_state {
            wp_s.advance_row();
        }
    }
    Ok(())
}

/// Evaluates any stateless Table H.3 predictor (`0..=5, 7..=13`) from `nb`.
#[must_use]
pub fn predict_from_neighbours(
    nb: &jpxl_core::modular_weighted::SelfCorrectingNeighbours,
    predictor: Predictor,
) -> i64 {
    let (w, n, nw, ne, nn, nee, ww) = (nb.w, nb.n, nb.nw, nb.ne, nb.nn, nb.nee, nb.ww);
    match predictor {
        Predictor::Zero => 0,
        Predictor::West => w,
        Predictor::North => n,
        Predictor::AverageWestNorth => (w + n) / 2,
        Predictor::Select => {
            if (n - nw).abs() < (w - nw).abs() {
                w
            } else {
                n
            }
        }
        Predictor::Gradient => (w + n - nw).clamp(w.min(n), w.max(n)),
        Predictor::Weighted => {
            unreachable!("Weighted is priced via WeightedState, not predict_from_neighbours()")
        }
        Predictor::NorthEast => ne,
        Predictor::NorthWest => nw,
        Predictor::WestWest => ww,
        Predictor::AverageWestNorthWest => (w + nw) / 2,
        Predictor::AverageNorthNorthWest => (n + nw) / 2,
        Predictor::AverageNorthNorthEast => (n + ne) / 2,
        Predictor::AverageAll => (6 * n - 2 * nn + 7 * w + ww + nee + 3 * ne + 8) / 16,
    }
}

/// Table H.3 prediction at rectangle-relative `(x, y)` with rectangle `width`.
#[must_use]
pub fn predict_at(
    at: &impl Fn(u32, u32) -> i64,
    x: u32,
    y: u32,
    width: u32,
    predictor: Predictor,
) -> i64 {
    let nb = weighted_neighbours(at, x, y, width);
    predict_from_neighbours(&nb, predictor)
}

#[cfg(test)]
fn predict(at: &impl Fn(u32, u32) -> i64, x: u32, y: u32, predictor: Predictor) -> i64 {
    predict_at(at, x, y, u32::MAX, predictor)
}

/// Table H.2's full seven-neighbour set, with H.3's edge-substitution
/// cascade, for [`Predictor::Weighted`]'s [`jpxl_core::modular_weighted`]
/// state machine. `width` bounds the `NE`/`NEE` lookahead; `x`, `y` are
/// rect-relative, matching [`neighbours`].
fn weighted_neighbours(
    at: &impl Fn(u32, u32) -> i64,
    x: u32,
    y: u32,
    width: u32,
) -> jpxl_core::modular_weighted::SelfCorrectingNeighbours {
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
    jpxl_core::modular_weighted::SelfCorrectingNeighbours {
        w,
        n,
        nw,
        ne,
        nn,
        nee,
        ww,
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::cast_possible_truncation)]
mod tests {
    use super::*;

    #[test]
    fn gradient_matches_the_clause_at_the_origin_and_the_edges() {
        // A 3x2 image: the first sample has no neighbours at all, so W, N and
        // NW are all zero and the prediction is zero.
        let data = [10i64, 20, 30, 40, 50, 60];
        let at = |x: u32, y: u32| -> i64 {
            let i = usize::try_from(y).unwrap_or(0) * 3 + usize::try_from(x).unwrap_or(0);
            data.get(i).copied().unwrap_or(0)
        };

        assert_eq!(predict(&at, 0, 0, Predictor::Gradient), 0);
        // Row 0, x > 0: N falls back to W, NW to W, so the gradient is W.
        assert_eq!(predict(&at, 1, 0, Predictor::Gradient), 10);
        assert_eq!(predict(&at, 2, 0, Predictor::Gradient), 20);
        // Column 0, y > 0: W falls back to N, so the gradient is N.
        assert_eq!(predict(&at, 0, 1, Predictor::Gradient), 10);
        // Interior: clamp(W + N - NW, min, max) = clamp(40 + 20 - 10, 20, 40).
        assert_eq!(predict(&at, 1, 1, Predictor::Gradient), 40);
    }

    #[test]
    fn select_matches_table_h3() {
        // Decoder unit test: N=20, NW=14, W=10 → abs(N-NW)=6, abs(W-NW)=4
        // 6 < 4 is false → Select yields N = 20.
        let at = |x: u32, y: u32| -> i64 {
            match (x, y) {
                (0, 0) => 14, // NW of (1,1)
                (1, 0) => 20, // N
                (0, 1) => 10, // W
                _ => 0,
            }
        };
        assert_eq!(predict(&at, 1, 1, Predictor::Select), 20);
    }

    #[test]
    fn binary_split_assigns_left_and_right_contexts() {
        let tree = MaTree::binary_split(5, 10, Predictor::Gradient); // abs(W)
        // W = 20 → abs(W)=20 > 10 → left ctx 0
        let high = |x: u32, y: u32| -> i64 { if x == 0 && y == 1 { 20 } else { 0 } };
        assert_eq!(tree.context(&high, 1, 1), 0);
        // W = 3 → abs(W)=3 ≤ 10 → right ctx 1
        let low = |x: u32, y: u32| -> i64 { if x == 0 && y == 1 { 3 } else { 0 } };
        assert_eq!(tree.context(&low, 1, 1), 1);
    }

    #[test]
    fn deeper_tree_assigns_ctx_ids_in_bfs_leaf_order() {
        // Root split, then split the left child → three leaves.
        // BFS decode order: D0, D1, L_right_of_root (ctx0), L_ll (ctx1), L_lr (ctx2).
        let tree = MaTree::binary_split(6, 0, Predictor::West) // N
            .split_leaf(0, 7, 0, Predictor::North, Predictor::Gradient)
            .expect("split left");
        assert_eq!(tree.num_contexts(), 3);
        assert_eq!(tree.depth(), 2);
        let preds = tree.leaf_predictors();
        // ctx0 is the unsplit right leaf of the root (West).
        assert_eq!(preds[0], Predictor::West);
        assert_eq!(preds[1], Predictor::North);
        assert_eq!(preds[2], Predictor::Gradient);
    }

    #[test]
    fn per_leaf_predictors_differ_on_binary_split() {
        let tree = MaTree::binary_split_preds(5, 0, Predictor::West, Predictor::North);
        assert_eq!(
            tree.leaf_predictors(),
            vec![Predictor::West, Predictor::North]
        );
    }

    /// The decoder's inverse RCT, restated from H.6.3 so the forward transform
    /// is checked against the clause rather than against one implementation.
    fn inverse_ycocg(y: i32, co: i32, cg: i32) -> (i32, i32, i32) {
        let (a, b, c) = (i64::from(y), i64::from(co), i64::from(cg));
        let tmp = a - (c >> 1);
        let green = c + tmp;
        let blue = tmp - (b >> 1);
        let red = blue + b;
        (narrow(red), narrow(green), narrow(blue))
    }

    #[test]
    fn the_forward_rct_is_the_exact_inverse_of_the_clause() {
        for r in (0..=65535i32).step_by(2731) {
            for g in (0..=65535i32).step_by(4093) {
                for b in (0..=65535i32).step_by(5051) {
                    let (y, co, cg) = rct_forward(r, g, b);
                    assert_eq!(inverse_ycocg(y, co, cg), (r, g, b), "({r}, {g}, {b})");
                }
            }
        }
        // The 8-bit corners in full, including every extreme triple.
        for r in [0i32, 1, 127, 128, 254, 255] {
            for g in [0i32, 1, 127, 128, 254, 255] {
                for b in [0i32, 1, 127, 128, 254, 255] {
                    let (y, co, cg) = rct_forward(r, g, b);
                    assert_eq!(inverse_ycocg(y, co, cg), (r, g, b), "({r}, {g}, {b})");
                }
            }
        }
    }

    #[test]
    fn the_forward_rct_matches_jpxl_decodes_inverse() {
        // Same check, against the *decoder's* H.6.3 rather than a restatement:
        // if the two disagree the round trip in `roundtrip.rs` would fail for
        // reasons no unit test localises.
        for (r, g, b) in [
            (0i32, 0, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (65535, 0, 32768),
            (12345, 54321, 999),
        ] {
            let (y, co, cg) = rct_forward(r, g, b);
            let v = jpxl_decode::modular::rct::inverse_pixel(
                RCT_TYPE_YCOCG,
                i64::from(y),
                i64::from(co),
                i64::from(cg),
            )
            .expect("rct_type 6 is in range");
            assert_eq!(
                v,
                [i64::from(r), i64::from(g), i64::from(b)],
                "({r},{g},{b})"
            );
        }
    }

    #[test]
    fn all_42_forward_rcts_invert_through_jpxl_decode() {
        let samples = [
            (0i32, 0, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (17, 193, 88),
            (65535, 0, 32768),
            (12345, 54321, 999),
        ];
        for rct_type in 0..NUM_RCT_TYPES {
            for &(r, g, b) in &samples {
                let (a, b_out, c_out) = rct_forward_type(rct_type, r, g, b).expect("valid rct");
                let inv = jpxl_decode::modular::rct::inverse_pixel(
                    rct_type,
                    i64::from(a),
                    i64::from(b_out),
                    i64::from(c_out),
                )
                .expect("decoder inverse");
                assert_eq!(
                    inv,
                    [i64::from(r), i64::from(g), i64::from(b)],
                    "rct_type={rct_type} ({r},{g},{b})"
                );
            }
        }
    }

    #[test]
    fn all_stateless_predictors_match_jpxl_decode_table_h3() {
        use jpxl_decode::modular::channel::{Channel, ChannelSpec};
        use jpxl_decode::modular::predictor::{Neighbours as DecNb, Predictor as DecPred};

        let width = 5u32;
        let height = 4u32;
        let samples: Vec<i32> = (0..(width * height))
            .map(|i| ((i as i32 * 37 - 91) * 13) % 509)
            .collect();
        let ch =
            Channel::from_samples(ChannelSpec::new(width, height), samples.clone()).expect("ch");
        let at = |x: u32, y: u32| -> i64 {
            samples
                .get((y * width + x) as usize)
                .map_or(0, |&v| i64::from(v))
        };
        for pred in Predictor::ALL {
            if pred == Predictor::Weighted {
                continue;
            }
            let dec_pred = DecPred::from_value(pred.index()).expect("valid pred");
            for y in 0..height {
                for x in 0..width {
                    let enc_p = predict_at(&at, x, y, width, pred);
                    let dec_p = DecNb::gather(&ch, x, y).predict(dec_pred, 0);
                    assert_eq!(enc_p, dec_p, "pred={pred:?} ({x},{y})");
                }
            }
        }
    }

    #[test]
    fn a_mismatched_sample_count_is_rejected() {
        let planes = vec![vec![0i32; 15]];
        let source = ModularSource::direct(
            4,
            4,
            &planes,
            false,
            MaTree::single_leaf(Predictor::Gradient),
            true,
        );
        let geometry = Geometry::new(4, 4, 2).expect("valid");
        assert!(matches!(
            encode_lf_global(&source, &geometry),
            Err(EncodeError::SampleCountMismatch {
                expected: 16,
                found: 15
            })
        ));
    }

    #[test]
    fn lf_global_omits_oversized_channels_when_multi_section() {
        let planes = vec![vec![7i32; 300 * 300]];
        let source = ModularSource::direct(
            300,
            300,
            &planes,
            false,
            MaTree::single_leaf(Predictor::Gradient),
            true,
        );
        // group_dim 512: single-section → full residual. group_dim 128: multi
        // → channel exceeds group_dim → empty residual (header-only GlobalModular).
        let with_samples = encode_lf_global(&source, &Geometry::new(300, 300, 2).expect("valid"))
            .expect("encodes");
        let multi = encode_lf_global(&source, &Geometry::new(300, 300, 0).expect("valid"))
            .expect("encodes");
        assert!(
            multi.len() < with_samples.len(),
            "multi-section LfGlobal without meta must omit frame-sized residuals: {} vs {}",
            multi.len(),
            with_samples.len()
        );
    }

    #[test]
    fn partition_puts_palette_meta_in_lf_global() {
        let n = 200 * 200;
        let plane = vec![0i32; n];
        let fwd = try_exact_palette(200, 200, &[plane], 0, 1)
            .expect("ok")
            .expect("palette");
        let source = ModularSource::from_palette(fwd, MaTree::single_leaf(Predictor::Zero), false);
        let part = partition_channels(&source, 128);
        assert_eq!(part.nb_meta, 1);
        assert_eq!(part.lf_global, vec![0]);
        assert_eq!(part.pass_group, vec![1]);
        assert!(part.lf_group.is_empty());
    }

    #[test]
    fn greedy_lz77_collapses_a_long_run() {
        let events: Vec<(u16, u32)> = (0..40).map(|_| (0u16, 0u32)).collect();
        // dist_multiplier 0: raw = distance - 1.
        let coded = greedy_lz77_events(&events, 3, 34, 0);
        assert!(
            coded.iter().any(|e| matches!(e, LzEvent::Copy { .. })),
            "expected at least one copy on a constant residual run"
        );
        let mut expanded = Vec::new();
        for ev in &coded {
            match *ev {
                LzEvent::Lit { value, .. } => expanded.push(value),
                LzEvent::Copy {
                    length,
                    raw_distance,
                    ..
                } => {
                    let dist = raw_distance as usize + 1;
                    for _ in 0..length {
                        let v = expanded[expanded.len() - dist];
                        expanded.push(v);
                    }
                }
            }
        }
        assert_eq!(expanded, vec![0u32; 40]);
    }

    #[test]
    fn residual_lz77_lookback_covers_four_rows_and_4k_floor() {
        assert_eq!(residual_lz77_lookback(0), 262_144);
        assert_eq!(residual_lz77_lookback(128), 262_144);
        assert_eq!(residual_lz77_lookback(512), 262_144);
        assert_eq!(residual_lz77_lookback(2048), 262_144);
    }

    #[test]
    fn greedy_lz77_can_use_explicit_lookback_for_vertical_matches() {
        let width = 400usize;
        let mut events = Vec::with_capacity(width * 2);
        for x in 0..width {
            let mut h = x as u32;
            h ^= h >> 16;
            h = h.wrapping_mul(0x7feb_352d);
            h ^= h >> 15;
            events.push((0u16, h | 1));
        }
        for x in 0..width {
            events.push(events[x]);
        }
        let coded = greedy_lz77_events_lookback(&events, 3, 200, width as u32, width);
        let has_vertical = coded.iter().any(|e| match *e {
            LzEvent::Copy {
                length,
                raw_distance,
                ..
            } => {
                let distance =
                    jpxl_entropy::lz77::resolve_distance(raw_distance, width as u32).expect("res");
                raw_distance == 0 && distance == width as u64 && length >= 3
            }
            LzEvent::Lit { .. } => false,
        });
        assert!(
            has_vertical,
            "explicit lookback=width must find 2D SPECIAL_DISTANCES vertical copy; events={}",
            coded.len()
        );
        let small = greedy_lz77_events_lookback(&events, 3, 200, width as u32, 256);
        let small_vertical = small.iter().any(|e| match *e {
            LzEvent::Copy { raw_distance, .. } => {
                jpxl_entropy::lz77::resolve_distance(raw_distance, width as u32).expect("res")
                    == width as u64
            }
            LzEvent::Lit { .. } => false,
        });
        assert!(
            !small_vertical,
            "lookback 256 must not reach distance {width}"
        );
    }

    #[test]
    fn hash_chain_lz77_expands_losslessly_and_uses_special_distances() {
        let mut events = Vec::new();
        for _ in 0..8 {
            for v in 0..64u32 {
                events.push((0u16, v));
            }
        }
        for _ in 0..100 {
            events.push((0u16, 7));
        }
        let width = 64u32;
        let lookback = residual_lz77_lookback(width);
        let chain = greedy_lz77_events_lookback(&events, 3, 34, width, lookback);
        let mut expanded = Vec::with_capacity(events.len());
        let mut used_special = false;
        for ev in &chain {
            match *ev {
                LzEvent::Lit { value, .. } => expanded.push(value),
                LzEvent::Copy {
                    length,
                    raw_distance,
                    ..
                } => {
                    if raw_distance < 120 {
                        used_special = true;
                    }
                    let dist = jpxl_entropy::lz77::resolve_distance(raw_distance, width)
                        .expect("res") as usize;
                    for _ in 0..length {
                        let v = expanded[expanded.len() - dist];
                        expanded.push(v);
                    }
                }
            }
        }
        let want: Vec<u32> = events.iter().map(|e| e.1).collect();
        assert_eq!(expanded, want, "2D + lazy LZ77 must expand to exact input");
        assert!(
            used_special,
            "period-width match must emit 2D special distance < 120"
        );
    }

    #[test]
    fn encode_raw_distance_inverts_resolve_with_row_stride() {
        use jpxl_entropy::lz77::resolve_distance;
        for dist_multiplier in [0u32, 1, 64, 256] {
            for distance in [1u64, 2, 3, 64, 65, 100, 256] {
                let raw = encode_raw_distance(distance, dist_multiplier).expect("enc");
                let got = resolve_distance(raw, dist_multiplier).expect("dec");
                assert_eq!(
                    got, distance,
                    "M={dist_multiplier} distance={distance} raw={raw}"
                );
            }
        }
    }

    #[test]
    fn residual_lz77_is_not_forced_when_plain_wins() {
        // Single-symbol residual streams are already near-free under ANS; LZ77
        // must not be forced when it is larger (adopt-if-cheaper).
        let events: Vec<(u16, u32)> = vec![(0, 0); 256];
        let plain = encode_ans_stream_plain(1, &events).expect("plain");
        let mut w = BitWriter::new();
        write_ans_stream(&mut w, 1, &events, 16, true).expect("write");
        assert_eq!(
            w.bit_len(),
            plain.bit_len(),
            "constant residuals should keep the plain stream"
        );
    }

    #[test]
    fn residual_lz77_beats_plain_on_a_repeating_multi_value_pattern() {
        // 0..31 repeated 40 times: diverse enough that ANS pays ~5 bits/symbol,
        // repetitive enough that length/distance tokens win.
        let mut events = Vec::with_capacity(32 * 40);
        for _ in 0..40 {
            for v in 0..32u32 {
                events.push((0u16, v));
            }
        }
        let plain = encode_ans_stream_plain(1, &events).expect("plain");
        // dist_multiplier = period width, as H.3 would set for a 32-wide plane.
        let lz = encode_ans_stream_lz77(1, &events, 32).expect("lz77");
        assert!(
            lz.bit_len() < plain.bit_len(),
            "LZ77 must beat plain on a long repeating residual pattern: {} vs {}",
            lz.bit_len(),
            plain.bit_len()
        );
    }

    #[test]
    fn fast_lz77_expands_losslessly_and_respects_256_lookback() {
        let width = 320usize;
        let mut events = Vec::with_capacity(width * 2 + 128);
        for x in 0..width {
            let mut h = x as u32;
            h ^= h >> 16;
            h = h.wrapping_mul(0x7feb_352d);
            h ^= h >> 15;
            events.push((0u16, h | 1));
        }
        // Repeat the 320-wide row (distance 320 > 256 lookback).
        for x in 0..width {
            events.push(events[x]);
        }
        // Plus a near-repeating 16-symbol period (distance 16 <= 256 lookback).
        for _ in 0..8 {
            for v in 1..=16u32 {
                events.push((0u16, v));
            }
        }
        let coded = greedy_lz77_events_fast(&events, 3, 200, width as u32);
        let mut expanded = Vec::with_capacity(events.len());
        let mut max_dist = 0usize;
        let mut any_copy = false;
        for ev in &coded {
            match *ev {
                LzEvent::Lit { value, .. } => expanded.push(value),
                LzEvent::Copy {
                    length,
                    raw_distance,
                    ..
                } => {
                    any_copy = true;
                    let dist = jpxl_entropy::lz77::resolve_distance(raw_distance, width as u32)
                        .expect("res") as usize;
                    max_dist = max_dist.max(dist);
                    for _ in 0..length {
                        let v = expanded[expanded.len() - dist];
                        expanded.push(v);
                    }
                }
            }
        }
        let want: Vec<u32> = events.iter().map(|e| e.1).collect();
        assert_eq!(expanded, want, "fast LZ77 must expand to exact input");
        assert!(
            any_copy,
            "fast LZ77 must find near copies within 256 symbols"
        );
        assert!(
            max_dist <= 256,
            "fast LZ77 must stay within 256-symbol lookback, saw {max_dist}"
        );
    }
}
