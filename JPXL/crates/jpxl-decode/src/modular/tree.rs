//! Meta-adaptive context modelling: properties and the MA tree (18181-1 H.4).
//!
//! # Properties (H.4.1, Table H.4)
//!
//! ```text
//!  0  i (channel index)        8  x > 0 ? W - property9(x-1, y) : W
//!  1  stream index             9  W + N - NW
//!  2  y                       10  W - NW
//!  3  x                       11  NW - N
//!  4  abs(N)                  12  N - NE
//!  5  abs(W)                  13  N - NN
//!  6  N                       14  W - WW
//!  7  W                       15  max_error (H.5.1)
//! ```
//!
//! followed by four "previous channel" properties for each earlier channel
//! whose width, height, `hshift` and `vshift` all match the current one.
//! Any property index the tree asks for that is not defined here reads as
//! zero, which H.4.1 states explicitly.
//!
//! **OCR note.** Rows 4 and 5 are damaged in both transcriptions: `latex`
//! reads `abs(N)` / `abs(i)` and the markdown reads `abs(1)` / `abs(i)`.
//! Rows 6 and 7 are `N` and `W`, so the only reading that makes rows 4–7 the
//! magnitude-then-value pair they obviously are is `abs(N)` / `abs(W)`. That
//! is what is implemented.
//!
//! # The tree (H.4.2)
//!
//! ```text
//! decode_tree() {
//!   ctx_id = 0; nodes_left = 1; tree.clear();
//!   while (nodes_left > 0) {
//!     nodes_left--;
//!     property = DecodeHybridVarLenUint(1) - 1;
//!     if (property >= 0) {
//!       decision_node.property = property;
//!       decision_node.value = UnpackSigned(DecodeHybridVarLenUint(0));
//!       decision_node.left_child  = tree.size() + nodes_left + 1;
//!       decision_node.right_child = tree.size() + nodes_left + 2;
//!       tree.push_back(decision_node); nodes_left += 2;
//!     } else {
//!       leaf_node.ctx = ctx_id++;
//!       leaf_node.predictor = DecodeHybridVarLenUint(2);
//!       leaf_node.offset = UnpackSigned(DecodeHybridVarLenUint(3));
//!       mul_log  = DecodeHybridVarLenUint(4);
//!       mul_bits = DecodeHybridVarLenUint(5);
//!       leaf_node.multiplier = (mul_bits + 1) << mul_log;
//!       tree.push_back(leaf_node);
//!     }
//!   }
//! }
//! ```
//!
//! The index arithmetic makes this a breadth-first queue: `nodes_left` counts
//! slots that have been promised but not yet written, and the node being
//! written always sits at `tree.size()`. Children therefore always have a
//! strictly larger index than their parent, which is what makes a single
//! forward pass enough to validate the shape and compute every depth.
//!
//! # Untrusted input
//!
//! The tree is fully attacker-controlled: node count, depth, property indices,
//! predictors and multipliers all come off the wire. Every one of them is
//! bounded here — node count by [`TreeLimits`] and by the `1 << 26` cap H.4.2
//! states, depth by [`TreeLimits`], predictors by Table H.3, and multipliers by
//! the `mul_log`/`mul_bits` constraints of H.4.2.

use jpxl_bitstream::BitReader;
use jpxl_core::limits::AllocGuard;
use jpxl_entropy::SymbolDecoder;

use super::channel::Channel;
use super::error::{Result, malformed};
use super::predictor::{Neighbours, Predictor};
use super::unpack_signed;
use super::weighted::narrow_to_i32;

/// Number of pre-clustered distributions the tree decoder itself uses (H.4.2).
pub const TREE_NUM_CONTEXTS: usize = 6;

/// H.4.2: `tree.size() <= (1 << 26)` for any conforming stream.
pub const SPEC_MAX_TREE_NODES: usize = 1 << 26;

/// H.4.2: `mul_log` is never strictly larger than 30.
pub const MAX_MUL_LOG: u32 = 30;

/// The number of properties defined by Table H.4 before the per-channel ones.
pub const NUM_STATIC_PROPERTIES: usize = 16;

/// Most leaves [`MaTree::fast`] will compile.
///
/// The compiled form indexes nodes with a `u16` and lives in a fixed array, so
/// the bound keeps it small: 512 leaves is 1023 nodes, still far inside the
/// `u16` index range and enough for the deeper trees real streams use. Bigger
/// trees keep the plain [`MaTree::traverse`].
#[cfg(test)]
const MAX_FAST_LEAVES: usize = 512;

/// Most nodes a tree of [`MAX_FAST_LEAVES`] leaves can have: `2 * leaves - 1`.
#[cfg(test)]
const MAX_FAST_NODES: usize = 2 * MAX_FAST_LEAVES - 1;

/// Bounds on MA tree shape, from the Annex M level table.
///
/// Annex M caps "max_tree depth (H.4.2)" at 64 for level 5 and 2048 for level
/// 10, and the node count at `min(1 << 22, 1024 + fwidth * fheight *
/// nb_channels / 16)` globally or `min(1 << 20, 1024 + nb_local_samples)`
/// locally. Those formulas need frame geometry, which Annex H does not have,
/// so the caller supplies the resolved numbers. The defaults here are the
/// absolute caps H.4.2 itself states, so a caller that forgets is still bounded
/// — and every node is additionally charged to the [`AllocGuard`], which means
/// `Limits::max_alloc_bytes` bounds the tree even at the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeLimits {
    /// Maximum number of nodes (decision and leaf) in the decoded tree.
    pub max_nodes: usize,
    /// Maximum root-to-leaf depth, with the root at depth 0.
    pub max_depth: u32,
}

impl TreeLimits {
    /// The cap H.4.2 itself states: `1 << 26` nodes, and no separate depth
    /// bound (the node count already bounds the depth).
    #[must_use]
    pub const fn spec_maximum() -> Self {
        Self {
            max_nodes: SPEC_MAX_TREE_NODES,
            max_depth: u32::MAX,
        }
    }

    /// The Annex M level-5 bounds: 2^20 local nodes and depth 64.
    #[must_use]
    pub const fn level5() -> Self {
        Self {
            max_nodes: 1 << 20,
            max_depth: 64,
        }
    }
}

impl Default for TreeLimits {
    fn default() -> Self {
        Self::spec_maximum()
    }
}

/// A leaf of the MA tree (H.4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Leaf {
    /// `ln.ctx`: the entropy context this leaf selects, numbered in decode
    /// order starting at zero.
    pub ctx: usize,
    /// `ln.predictor`: the Table H.3 predictor to apply.
    pub predictor: Predictor,
    /// `ln.offset`: added to the residual after multiplication.
    pub offset: i32,
    /// `ln.multiplier`: `(mul_bits + 1) << mul_log`, at least 1.
    pub multiplier: i64,
}

/// A node of the MA tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeNode {
    /// An inner node testing `property[k] > value`; true takes `left`.
    Decision {
        /// Index into the property vector.
        property: u32,
        /// Threshold; the test is strictly greater.
        value: i32,
        /// Node taken when the test is true.
        left: usize,
        /// Node taken when the test is false.
        right: usize,
    },
    /// A terminal node.
    Leaf(Leaf),
}

/// Table H.4 property 8: `W - (W' + N' - NW')`, the gradient error at the
/// west neighbour — the one property that reads another sample's neighbours.
const PROPERTY_WEST_GRADIENT_ERROR: usize = 8;

/// Table H.4 property 15: the H.5.1 self-correcting predictor's `max_error`.
const PROPERTY_MAX_ERROR: usize = 15;

/// What [`MaTree::usage`] found a tree can observe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeUsage {
    /// A leaf predicts with the self-correcting predictor, or a decision tests
    /// its `max_error` (property 15): H.5.1 must run for every sample.
    pub weighted: bool,
    /// A decision tests property 8.
    pub west_gradient_error: bool,
    /// A decision tests a previous-channel property (index 16 and up).
    pub previous_channels: bool,
}

impl Default for TreeUsage {
    /// Nothing observed — the state of an empty scan, not a safe default for
    /// an unknown tree (that is [`TreeUsage::ALL`]).
    fn default() -> Self {
        Self {
            weighted: false,
            west_gradient_error: false,
            previous_channels: false,
        }
    }
}

impl TreeUsage {
    /// Every input observed: the full H.3 computation.
    pub const ALL: Self = Self {
        weighted: true,
        west_gradient_error: true,
        previous_channels: true,
    };
}

/// A decoded MA tree (H.4.2), validated and ready to traverse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaTree {
    nodes: Vec<TreeNode>,
    num_leaves: usize,
    depth: u32,
}

impl MaTree {
    /// A single-leaf tree, the minimum a stream can signal.
    ///
    /// # Errors
    ///
    /// [`ModularError::Malformed`](super::ModularError::Malformed) if
    /// `predictor` has no row in Table H.3.
    pub fn single_leaf(predictor: u32, offset: i32, multiplier: i64) -> Result<Self> {
        Ok(Self {
            nodes: vec![TreeNode::Leaf(Leaf {
                ctx: 0,
                predictor: Predictor::from_value(predictor)?,
                offset,
                multiplier,
            })],
            num_leaves: 1,
            depth: 0,
        })
    }

    /// The nodes, in decode order. `nodes[0]` is the root.
    #[must_use]
    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    /// Number of leaves, which is `(tree.size() + 1) / 2` and also the number
    /// of pre-clustered distributions the data stream needs (H.4.2).
    #[must_use]
    pub const fn num_leaves(&self) -> usize {
        self.num_leaves
    }

    /// Longest root-to-leaf path, with the root at depth 0.
    #[must_use]
    pub const fn depth(&self) -> u32 {
        self.depth
    }

    /// The leaf when the whole tree is a single leaf, which H.4.1 allows and
    /// which makes every decision and every property dead.
    ///
    /// Crate-private: [`decode_channels`](super::decode_channels) uses it to
    /// specialise the per-channel loop without growing the public API.
    #[must_use]
    pub(crate) fn sole_leaf(&self) -> Option<&Leaf> {
        match self.nodes.as_slice() {
            [TreeNode::Leaf(leaf)] => Some(leaf),
            _ => None,
        }
    }

    /// Compiles this tree into the flat branchless form of [`FastTree`], or
    /// `None` when it is too big for the bounded stack scratch.
    ///
    /// Crate-private for the same reason as [`MaTree::sole_leaf`]: the
    /// decoder uses it, the public API does not need it.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn fast(&self) -> Option<FastTree> {
        if self.num_leaves > MAX_FAST_LEAVES || self.nodes.len() > MAX_FAST_NODES {
            return None;
        }
        let mut entries = [FastEntry {
            property: 0,
            value: 0,
            left: 0,
            right: 0,
        }; MAX_FAST_NODES];
        for (index, node) in self.nodes.iter().enumerate() {
            let slot = entries.get_mut(index)?;
            if let TreeNode::Decision {
                property,
                value,
                left,
                right,
            } = node
            {
                *slot = FastEntry {
                    property: *property,
                    value: *value,
                    left: u16::try_from(*left).ok()?,
                    right: u16::try_from(*right).ok()?,
                };
            } else {
                // A leaf: both branches stay at this node.
                let here = u16::try_from(index).ok()?;
                *slot = FastEntry {
                    property: 0,
                    value: 0,
                    left: here,
                    right: here,
                };
            }
        }
        Some(FastTree {
            entries,
            len: self.nodes.len(),
        })
    }

    /// Builds the [`RootIndex`] for a channel, or `None` when the root does not
    /// test one of the three properties the table can resolve.
    ///
    /// `channel_index` and `stream_index` are Table H.4 properties 0 and 1,
    /// narrowed exactly as [`PropertyBuilder::compute`] narrows them.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn root_index(&self, channel_index: i32, stream_index: i32) -> Option<RootIndex> {
        let TreeNode::Decision { property, .. } = self.nodes.first()? else {
            return None;
        };
        let property = *property as usize;
        if property != 0 && property != 1 && property != PROPERTY_MAX_ERROR {
            return None;
        }

        let mut entries = [u32::MAX; ROOT_INDEX_ENTRIES];
        let (low, high) = (ROOT_INDEX_LOW, ROOT_INDEX_HIGH);
        let mut at = 0usize;
        while at < ROOT_INDEX_ENTRIES {
            let start = low.saturating_add(i32::try_from(at).unwrap_or(i32::MAX));
            let mut index = 0usize;
            let mut decisions = 0u32;
            // The contiguous range of starting errors that takes exactly this
            // path. A decision on max_error tightens one end: `> value` takes
            // the left branch, so the left branch needs at least `value + 1`
            // and the right branch at most `value`.
            let (mut lo, mut hi) = (start, high);
            // Where the prefix stops: a leaf, or the first decision the table
            // cannot resolve (another property, or the depth cap).
            let mut stop = u32::MAX;
            loop {
                match self.nodes.get(index) {
                    Some(TreeNode::Leaf(_)) => {
                        stop = u32::try_from(index).unwrap_or(u32::MAX);
                        break;
                    }
                    Some(TreeNode::Decision {
                        property,
                        value,
                        left,
                        right,
                    }) => {
                        let property = *property as usize;
                        let p = match property {
                            PROPERTY_MAX_ERROR => start,
                            0 => channel_index,
                            1 => stream_index,
                            _ => {
                                stop = u32::try_from(index).unwrap_or(u32::MAX);
                                break;
                            }
                        };
                        if decisions >= ROOT_INDEX_MAX_DEPTH {
                            // The fast walk can carry on from this decision.
                            stop = u32::try_from(index).unwrap_or(u32::MAX);
                            break;
                        }
                        if property == PROPERTY_MAX_ERROR {
                            if p > *value {
                                lo = lo.max(value.saturating_add(1));
                            } else {
                                hi = hi.min(*value);
                            }
                            if lo > hi {
                                break;
                            }
                        }
                        index = if p > *value { *left } else { *right };
                        decisions += 1;
                    }
                    None => break,
                }
            }

            let end = hi.max(start).min(high);
            let last = usize::try_from(end - low).unwrap_or(ROOT_INDEX_ENTRIES - 1);
            for entry in entries.iter_mut().take(last + 1).skip(at) {
                *entry = stop;
            }
            at = last + 1;
        }
        // A table that never gets past the root would only cost a lookup per
        // sample.
        if entries.iter().all(|&entry| entry == u32::MAX || entry == 0) {
            return None;
        }
        Some(RootIndex { entries })
    }

    /// The node `index` reaches for `max_error` before anything else has to be
    /// looked at, or `None` for a miss.
    ///
    /// A leaf here lets the caller skip the property vector entirely; a
    /// decision is where [`FastTree::traverse_from`] must start.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn root_index_node(&self, index: &RootIndex, max_error: i32) -> Option<usize> {
        let offset = max_error.checked_sub(ROOT_INDEX_LOW)?;
        let slot = usize::try_from(offset).ok()?;
        let node = *index.entries.get(slot)?;
        if node == u32::MAX {
            return None;
        }
        let node = usize::try_from(node).ok()?;
        self.nodes.get(node)?;
        Some(node)
    }

    /// Which per-sample inputs a traversal of this tree, and its leaves'
    /// predictors, can observe.
    ///
    /// H.3 computes the full property vector and runs the H.5.1 self-
    /// correcting predictor for every sample, but a value no decision node
    /// tests and no leaf predicts from cannot change a decoded sample. The
    /// decoder uses this to skip exactly that unobservable work; the samples
    /// it produces are unchanged.
    #[must_use]
    pub fn usage(&self) -> TreeUsage {
        let mut usage = TreeUsage::default();
        for node in &self.nodes {
            match node {
                TreeNode::Leaf(leaf) => {
                    usage.weighted |= leaf.predictor == Predictor::SelfCorrecting;
                }
                TreeNode::Decision { property, .. } => {
                    let property = *property as usize;
                    usage.weighted |= property == PROPERTY_MAX_ERROR;
                    usage.west_gradient_error |= property == PROPERTY_WEST_GRADIENT_ERROR;
                    usage.previous_channels |= property >= NUM_STATIC_PROPERTIES;
                }
            }
        }
        usage
    }

    /// `MA(properties)`: walks the tree and returns the selected leaf (H.4.1).
    ///
    /// A decision node takes the left branch when
    /// `property[d.property] > d.value`. Property indices past the end of
    /// `properties` read as zero, per H.4.1.
    ///
    /// # Errors
    ///
    /// [`ModularError::Malformed`](super::ModularError::Malformed) if the walk
    /// leaves the node array. Construction rules that out, so this is a
    /// belt-and-braces check rather than an expected path.
    pub fn traverse(&self, properties: &[i32]) -> Result<&Leaf> {
        let mut index = 0usize;
        // Child indices strictly increase, so the walk cannot cycle and cannot
        // take more steps than there are nodes.
        for _ in 0..=self.nodes.len() {
            match self.nodes.get(index) {
                Some(TreeNode::Leaf(leaf)) => return Ok(leaf),
                Some(TreeNode::Decision {
                    property,
                    value,
                    left,
                    right,
                }) => {
                    let p = properties.get(*property as usize).copied().unwrap_or(0);
                    index = if p > *value { *left } else { *right };
                }
                None => {
                    return Err(malformed!(
                        "H.4.1: MA tree traversal reached node {index}, past the {} decoded",
                        self.nodes.len()
                    ));
                }
            }
        }
        Err(malformed!("H.4.1: MA tree traversal did not terminate"))
    }

    /// Decodes an MA tree from an already-opened six-context stream (H.4.2).
    ///
    /// The caller owns the [`SymbolDecoder`] because H.4.2 splits the work:
    /// six pre-clustered distributions are read first (that is the decoder),
    /// then the tree symbols, and only then does the caller read the data
    /// stream's own distributions.
    ///
    /// # Errors
    ///
    /// [`ModularError::Malformed`](super::ModularError::Malformed) for a tree
    /// that breaks any H.4.2 constraint, or
    /// [`ModularError::Core`](super::ModularError::Core) when `limits` or the
    /// guard reject its size.
    pub fn decode(
        reader: &mut BitReader<'_>,
        decoder: &mut SymbolDecoder,
        limits: TreeLimits,
        guard: &mut AllocGuard,
    ) -> Result<Self> {
        let max_nodes = limits.max_nodes.min(SPEC_MAX_TREE_NODES);
        let mut nodes: Vec<TreeNode> = Vec::new();
        let mut ctx_id = 0usize;
        let mut nodes_left = 1usize;

        while nodes_left > 0 {
            nodes_left -= 1;
            if nodes.len() >= max_nodes {
                return Err(malformed!(
                    "H.4.2: MA tree exceeds the {max_nodes}-node limit in force"
                ));
            }
            // Charge before pushing, so `Limits::max_alloc_bytes` bounds the
            // tree independently of `TreeLimits`.
            guard.charge(size_of::<TreeNode>() as u64)?;

            let raw_property = decoder.read_uint(reader, 1)?;
            if raw_property > 0 {
                let property = raw_property - 1;
                let value = unpack_signed(decoder.read_uint(reader, 0)?);
                // `nodes_left` has already been decremented, exactly as H.4.2
                // writes it.
                let left = nodes
                    .len()
                    .checked_add(nodes_left)
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| malformed!("H.4.2: child index overflows"))?;
                let right = left
                    .checked_add(1)
                    .ok_or_else(|| malformed!("H.4.2: child index overflows"))?;
                nodes.push(TreeNode::Decision {
                    property,
                    value,
                    left,
                    right,
                });
                nodes_left = nodes_left
                    .checked_add(2)
                    .ok_or_else(|| malformed!("H.4.2: pending-node count overflows"))?;
            } else {
                let predictor = Predictor::from_value(decoder.read_uint(reader, 2)?)?;
                let offset = unpack_signed(decoder.read_uint(reader, 3)?);
                let mul_log = decoder.read_uint(reader, 4)?;
                let mul_bits = decoder.read_uint(reader, 5)?;
                if mul_log > MAX_MUL_LOG {
                    return Err(malformed!(
                        "H.4.2: mul_log = {mul_log} is larger than {MAX_MUL_LOG}"
                    ));
                }
                let max_bits = (1u32 << (31 - mul_log)) - 2;
                if mul_bits > max_bits {
                    return Err(malformed!(
                        "H.4.2: mul_bits = {mul_bits} exceeds (1 << (31 - {mul_log})) - 2 = \
                         {max_bits}"
                    ));
                }
                let multiplier = i64::from(mul_bits + 1) << mul_log;
                nodes.push(TreeNode::Leaf(Leaf {
                    ctx: ctx_id,
                    predictor,
                    offset,
                    multiplier,
                }));
                ctx_id += 1;
            }
        }

        Self::finish(nodes, ctx_id, limits)
    }

    /// Validates shape and computes depth in one forward pass.
    fn finish(nodes: Vec<TreeNode>, num_leaves: usize, limits: TreeLimits) -> Result<Self> {
        if nodes.is_empty() {
            return Err(malformed!("H.4.2: MA tree has no nodes"));
        }
        if nodes.len().is_multiple_of(2) {
            return Err(malformed!(
                "H.4.2: a full binary tree has an odd node count, got {}",
                nodes.len()
            ));
        }
        if nodes.len().div_ceil(2) != num_leaves {
            return Err(malformed!(
                "H.4.2: {} nodes imply {} leaves but {num_leaves} were decoded",
                nodes.len(),
                nodes.len().div_ceil(2)
            ));
        }

        // Children always have a larger index than their parent, so assigning
        // depths in index order is enough: a node's depth is final before it is
        // read.
        let mut depths = vec![u32::MAX; nodes.len()];
        if let Some(root) = depths.first_mut() {
            *root = 0;
        }
        let mut max_depth = 0u32;
        for (index, node) in nodes.iter().enumerate() {
            let depth = depths.get(index).copied().unwrap_or(u32::MAX);
            if depth == u32::MAX {
                return Err(malformed!("H.4.2: node {index} is unreachable"));
            }
            match node {
                TreeNode::Leaf(_) => max_depth = max_depth.max(depth),
                TreeNode::Decision { left, right, .. } => {
                    let child_depth = depth
                        .checked_add(1)
                        .ok_or_else(|| malformed!("H.4.2: tree depth overflows"))?;
                    if child_depth > limits.max_depth {
                        return Err(malformed!(
                            "H.4.2: MA tree is deeper than the limit of {}",
                            limits.max_depth
                        ));
                    }
                    for child in [*left, *right] {
                        if child <= index {
                            return Err(malformed!(
                                "H.4.2: node {index} points backwards to child {child}"
                            ));
                        }
                        let Some(slot) = depths.get_mut(child) else {
                            return Err(malformed!(
                                "H.4.2: node {index} points to child {child}, past the tree"
                            ));
                        };
                        if *slot != u32::MAX {
                            return Err(malformed!("H.4.2: node {child} has two parents"));
                        }
                        *slot = child_depth;
                    }
                }
            }
        }

        Ok(Self {
            nodes,
            num_leaves,
            depth: max_depth,
        })
    }
}

/// Entries of [`RootIndex`]: one per signed `max_error` in `-512..=511`.
const ROOT_INDEX_ENTRIES: usize = 1024;

/// First signed `max_error` the root index covers.
const ROOT_INDEX_LOW: i32 = -512;

/// Last signed `max_error` the root index covers.
const ROOT_INDEX_HIGH: i32 = 511;

/// Most decisions [`MaTree::root_index`] follows for one entry.
const ROOT_INDEX_MAX_DEPTH: u32 = 16;

/// Root decisions pre-resolved on properties 15, 0 and 1 alone.
///
/// Built by [`MaTree::root_index`] once per channel, on the stack, and consulted
/// per sample by [`MaTree::root_index_node`]. An entry is the index of the node
/// the leading decisions reach: a leaf when they end there, or the first
/// decision they cannot resolve (another property, or the depth cap), where
/// [`FastTree::traverse_from`] takes over. `u32::MAX` means no node was
/// reached at all.
#[cfg(test)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RootIndex {
    entries: [u32; ROOT_INDEX_ENTRIES],
}

/// One node of the compiled tree [`FastTree`] walks.
///
/// A leaf points both branches at itself, so the traversal reads "both
/// branches stay here" as the leaf test and needs no separate tag.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FastEntry {
    property: u32,
    value: i32,
    left: u16,
    right: u16,
}

/// A [`MaTree`] compiled to a flat array for branchless traversal.
///
/// Built by [`MaTree::fast`] for trees of at most [`MAX_FAST_LEAVES`] leaves
/// and carried in a fixed-size array, so it costs no heap at all and can be a
/// local of [`decode_channels`](super::decode_channels) rather than a
/// per-sample allocation.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct FastTree {
    entries: [FastEntry; MAX_FAST_NODES],
    len: usize,
}

#[cfg(test)]
impl FastTree {
    /// `MA(properties)`, returning the leaf's node index.
    ///
    /// Each step reads the property, compares it with the threshold using the
    /// spec's strict signed `>`, and selects the child with a mask instead of
    /// a branch on the comparison, which is the one unpredictable branch per
    /// decision in [`MaTree::traverse`]. Property indices past the end of
    /// `properties` read as zero, exactly as `traverse` does. Construction
    /// guarantees every index is in range and children point forward, so this
    /// terminates in at most `len` steps and cannot fail.
    pub(crate) fn traverse(&self, properties: &[i32]) -> usize {
        self.traverse_from(0, properties)
    }

    /// [`FastTree::traverse`] starting at `start`, a node an earlier prefix
    /// walk already reached.
    pub(crate) fn traverse_from(&self, start: usize, properties: &[i32]) -> usize {
        let mut index = start;
        // Every step moves to a strictly larger index, so starting deeper can
        // only shorten the walk; `len` is a safe bound for any start.
        for _ in 0..self.len {
            let Some(entry) = self.entries.get(index) else {
                return index;
            };
            // A leaf points both children at itself, and a decision bypassed
            // per channel points both at the node it resolved to, so this is
            // the end of the walk and no property needs reading.
            if entry.left == entry.right {
                return entry.left as usize;
            }
            let property = properties
                .get(entry.property as usize)
                .copied()
                .unwrap_or(0);
            // All ones when the test is true, all zeros when it is false.
            let take_left = 0usize.wrapping_sub(usize::from(u8::from(property > entry.value)));
            index = (entry.left as usize & take_left) | (entry.right as usize & !take_left);
        }
        index
    }

    /// Rewrites every decision on property 0 or 1 whose outcome is fixed for
    /// this channel into a direct pointer to the node it resolves to.
    ///
    /// Those two properties are constant over a channel, so such a decision is
    /// pure overhead: it reads a value that never changes and branches the same
    /// way for every sample. Walking in reverse index order means a child is
    /// already resolved when its parent copies it, so whole chains collapse and
    /// the nodes below the bypassed ones are never visited.
    #[cfg(test)]
    pub(crate) fn bypass_constants(&mut self, channel_index: i32, stream_index: i32) {
        for index in (0..self.len).rev() {
            let Some(entry) = self.entries.get(index).copied() else {
                continue;
            };
            if entry.left == entry.right {
                continue;
            }
            let constant = match entry.property {
                0 => channel_index,
                1 => stream_index,
                _ => continue,
            };
            let child = if constant > entry.value {
                entry.left
            } else {
                entry.right
            };
            let Some(target) = self.entries.get(child as usize).copied() else {
                continue;
            };
            if let Some(slot) = self.entries.get_mut(index) {
                *slot = target;
            }
        }
    }
}

/// 16-entry lookup mapping a 4-bit tag back to [`Predictor`] with no branches.
const PREDICTOR_BY_TAG: [Predictor; 16] = [
    Predictor::Zero,
    Predictor::West,
    Predictor::North,
    Predictor::AvgWn,
    Predictor::Select,
    Predictor::Gradient,
    Predictor::SelfCorrecting,
    Predictor::NorthEast,
    Predictor::NorthWest,
    Predictor::WestWest,
    Predictor::AvgWnw,
    Predictor::AvgNnw,
    Predictor::AvgNne,
    Predictor::AvgAll,
    Predictor::Zero,
    Predictor::Zero,
];

/// One node of a channel-specialized, BFS-compacted [`CompactTree`], packed
/// into 8 bytes so shift addressing applies and the pruned tree fits in L1d.
///
/// Every decision node (`prop >= 0`) places its right child immediately after
/// `left` (`right == left + 1`), so a step is `left + usize::from(prop <= value)`.
/// `prop == -1` encodes an inline simple leaf (`multiplier == 1, offset == 0`):
/// `left` holds `ctx as u16`, `value & 0xFF` holds `cluster`, and
/// `(value >> 8) & 0xF` holds `predictor as u8`.
/// `prop < -1` marks a general leaf at `(!prop - 1) as usize` inside `leaves`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
struct CompactNode {
    value: i32,
    left: u16,
    prop: i16,
}

/// A leaf in [`CompactTree`] with its post-clustering index pre-resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompactLeaf {
    pub(crate) leaf: Leaf,
    pub(crate) cluster: u8,
}

impl CompactLeaf {
    #[inline(always)]
    #[expect(
        clippy::indexing_slicing,
        reason = "predictor tag is masked with `& 0xF` into PREDICTOR_BY_TAG[16]"
    )]
    fn from_inline(node: CompactNode) -> Self {
        let v = node.value.cast_unsigned();
        let cluster = (v & 0xFF) as u8;
        let predictor = PREDICTOR_BY_TAG[((v >> 8) & 0xF) as usize];
        Self {
            leaf: Leaf {
                ctx: usize::from(node.left),
                predictor,
                offset: 0,
                multiplier: 1,
            },
            cluster,
        }
    }
}

/// Channel-specialized, BFS-compacted MA tree for one `(channel_index, stream_index)`.
///
/// Built once per channel by pruning all decisions on the channel constants
/// (properties 0 and 1) and out-of-range properties (which H.4.1 defines as 0),
/// packing the reachable subtree into 8-byte nodes padded to a power of two,
/// inlining simple leaves directly in the node, and computing exact per-channel
/// property usage masks.
#[derive(Debug, Clone)]
pub(crate) struct CompactTree {
    /// Power-of-two length node array for zero-bounds-check masked indexing.
    nodes: Vec<CompactNode>,
    /// Power-of-two length side table for general leaves (`multiplier != 1` or
    /// `offset != 0` or `ctx > u16::MAX`).
    leaves: Vec<CompactLeaf>,
    /// Bitmask of static properties `0..16` tested by any reachable decision.
    pub(crate) static_prop_mask: u16,
    /// Bitmask of previous-channel properties `16..32` tested by any reachable decision.
    pub(crate) prev_prop_mask: u16,
    /// True if any reachable leaf uses `SelfCorrecting` or any reachable
    /// decision tests property 15 (`max_error`).
    pub(crate) needs_weighted: bool,
    /// Number of previous channels (starting from `previous[0]`) referenced by
    /// reachable decisions (`0` when no property >= 16 is tested).
    pub(crate) prev_channels_needed: usize,
    /// True when every decision node tests a property `< 32`, allowing
    /// [`Self::traverse_from_fixed32`] to index `&[i32; 32]` without bounds
    /// checks.
    pub(crate) fits_fixed32: bool,
    /// Optional 1024-entry table (2 KiB) pre-resolving leading decisions on
    /// property 15 (`max_error` in `-512..=511`) directly to a node index in
    /// `self.nodes`.
    root_max_err: Option<[u16; ROOT_INDEX_ENTRIES]>,
}

impl CompactTree {
    /// Compiles `tree` for a single channel. Returns `None` only if the pruned
    /// tree exceeds `u16` node indices or `i16` leaf/property indices.
    #[must_use]
    pub(crate) fn compile(
        tree: &MaTree,
        channel_index: i32,
        stream_index: i32,
        num_properties: usize,
        clusters: Option<&[u8]>,
    ) -> Option<Self> {
        let resolve = |mut orig: usize| -> Option<usize> {
            for _ in 0..=tree.nodes.len() {
                match tree.nodes.get(orig)? {
                    TreeNode::Leaf(_) => return Some(orig),
                    TreeNode::Decision {
                        property,
                        value,
                        left,
                        right,
                    } => {
                        let p = *property as usize;
                        let fixed = if p == 0 {
                            Some(channel_index)
                        } else if p == 1 {
                            Some(stream_index)
                        } else if p >= num_properties {
                            Some(0)
                        } else {
                            None
                        };
                        if let Some(v) = fixed {
                            orig = if v > *value { *left } else { *right };
                        } else {
                            return Some(orig);
                        }
                    }
                }
            }
            None
        };

        let root_orig = resolve(0)?;
        let mut nodes: Vec<CompactNode> = Vec::with_capacity(64);
        let mut leaves: Vec<CompactLeaf> = Vec::with_capacity(32);
        let mut queue: Vec<(usize, usize)> = Vec::with_capacity(64);
        let mut static_prop_mask = 0u16;
        let mut prev_prop_mask = 0u16;
        let mut needs_weighted = false;
        let mut prev_channels_needed = 0usize;

        nodes.push(CompactNode {
            value: 0,
            left: 0,
            prop: 0,
        });
        queue.push((root_orig, 0));

        let mut head = 0usize;
        while head < queue.len() {
            let &(orig_idx, out_idx) = queue.get(head)?;
            head += 1;
            match tree.nodes.get(orig_idx)? {
                TreeNode::Leaf(leaf) => {
                    let cluster = match clusters {
                        Some(c) => *c.get(leaf.ctx)?,
                        None => 0,
                    };
                    if leaf.predictor == Predictor::SelfCorrecting {
                        needs_weighted = true;
                    }
                    if leaf.multiplier == 1
                        && leaf.offset == 0
                        && let Ok(ctx_u16) = u16::try_from(leaf.ctx)
                    {
                        let packed = i32::from(cluster) | (i32::from(leaf.predictor as u8) << 8);
                        *nodes.get_mut(out_idx)? = CompactNode {
                            value: packed,
                            left: ctx_u16,
                            prop: -1,
                        };
                    } else {
                        let leaf_idx = i16::try_from(leaves.len()).ok()?;
                        let prop_tag = leaf_idx.checked_add(1).map(|v| !v)?;
                        leaves.push(CompactLeaf {
                            leaf: *leaf,
                            cluster,
                        });
                        *nodes.get_mut(out_idx)? = CompactNode {
                            value: 0,
                            left: 0,
                            prop: prop_tag,
                        };
                    }
                }
                TreeNode::Decision {
                    property,
                    value,
                    left,
                    right,
                } => {
                    let p = *property as usize;
                    let prop_i16 = i16::try_from(p).ok()?;
                    if p < NUM_STATIC_PROPERTIES {
                        static_prop_mask |= 1u16 << p;
                        if p == PROPERTY_MAX_ERROR {
                            needs_weighted = true;
                        }
                    } else {
                        let rel = p - NUM_STATIC_PROPERTIES;
                        if rel < 16 {
                            prev_prop_mask |= 1u16 << rel;
                        }
                        let prev_idx = rel / 4 + 1;
                        prev_channels_needed = prev_channels_needed.max(prev_idx);
                    }
                    let left_orig = resolve(*left)?;
                    let right_orig = resolve(*right)?;
                    let left_out = u16::try_from(nodes.len()).ok()?;
                    let _right_out = u16::try_from(nodes.len().checked_add(1)?).ok()?;
                    nodes.push(CompactNode {
                        value: 0,
                        left: 0,
                        prop: 0,
                    });
                    nodes.push(CompactNode {
                        value: 0,
                        left: 0,
                        prop: 0,
                    });
                    *nodes.get_mut(out_idx)? = CompactNode {
                        value: *value,
                        left: left_out,
                        prop: prop_i16,
                    };
                    queue.push((left_orig, usize::from(left_out)));
                    queue.push((right_orig, usize::from(left_out) + 1));
                }
            }
        }

        // If the pruned root tests `max_error` (property 15), build a compact
        // 2 KiB lookup table for `max_error in -512..=511`.
        const MAX_ERR_PROP: i16 = 15;
        debug_assert_eq!(MAX_ERR_PROP as usize, PROPERTY_MAX_ERROR);
        let root_max_err = if nodes.first().is_some_and(|n| n.prop == MAX_ERR_PROP) {
            let mut tbl = [0u16; ROOT_INDEX_ENTRIES];
            let (low, high) = (ROOT_INDEX_LOW, ROOT_INDEX_HIGH);
            let mut at = 0usize;
            while at < ROOT_INDEX_ENTRIES {
                let start = low + i32::try_from(at).unwrap_or(0);
                let mut cur = 0usize;
                let (mut lo, mut hi) = (start, high);
                let mut steps = 0u32;
                while steps < ROOT_INDEX_MAX_DEPTH {
                    let Some(&node) = nodes.get(cur) else {
                        break;
                    };
                    if node.prop != MAX_ERR_PROP {
                        break;
                    }
                    if start > node.value {
                        lo = lo.max(node.value.saturating_add(1));
                        cur = usize::from(node.left);
                    } else {
                        hi = hi.min(node.value);
                        cur = usize::from(node.left) + 1;
                    }
                    if lo > hi {
                        break;
                    }
                    steps += 1;
                }
                let stop = u16::try_from(cur).unwrap_or(0);
                let end = hi.max(start).min(high);
                let last = usize::try_from(end - low).unwrap_or(ROOT_INDEX_ENTRIES - 1);
                for slot in tbl.iter_mut().take(last + 1).skip(at) {
                    *slot = stop;
                }
                at = last + 1;
            }
            Some(tbl)
        } else {
            None
        };

        let fits_fixed32 = nodes.iter().all(|n| n.prop < 32);

        // Pad `nodes` and `leaves` to powers of two so hot traversal can mask
        // indices with `& (len - 1)` instead of per-level bounds checks.
        let padded_nodes = nodes.len().next_power_of_two();
        nodes.resize(
            padded_nodes,
            CompactNode {
                value: 0,
                left: 0,
                prop: -1,
            },
        );
        let dummy_leaf = CompactLeaf {
            leaf: Leaf {
                ctx: 0,
                predictor: Predictor::Zero,
                offset: 0,
                multiplier: 1,
            },
            cluster: 0,
        };
        let padded_leaves = leaves.len().max(1).next_power_of_two();
        leaves.resize(padded_leaves, dummy_leaf);

        Some(Self {
            nodes,
            leaves,
            static_prop_mask,
            prev_prop_mask,
            needs_weighted,
            prev_channels_needed,
            fits_fixed32,
            root_max_err,
        })
    }

    #[inline(always)]
    fn decode_leaf(&self, node: CompactNode) -> CompactLeaf {
        if node.prop == -1 {
            CompactLeaf::from_inline(node)
        } else {
            let idx = (!node.prop).cast_unsigned() as usize - 1;
            #[expect(
                clippy::indexing_slicing,
                reason = "leaves.len() is a non-zero power of two and idx is masked by len - 1"
            )]
            self.leaves[idx & (self.leaves.len() - 1)]
        }
    }

    /// If constant-pruning collapsed the entire channel to a single leaf,
    /// returns it directly.
    #[inline(always)]
    #[must_use]
    pub(crate) fn sole_leaf(&self) -> Option<CompactLeaf> {
        let root = *self.nodes.first()?;
        if root.prop < 0 {
            Some(self.decode_leaf(root))
        } else {
            None
        }
    }

    /// Resolves leading `max_error` decisions in one L1 load, returning either
    /// an already-resolved leaf (`Ok(leaf)`) or the starting node index for
    /// [`Self::traverse_from`] (`Err(start_node)`).
    #[inline(always)]
    pub(crate) fn lookup_root(&self, max_error: i32) -> core::result::Result<CompactLeaf, usize> {
        let start = if let Some(tbl) = &self.root_max_err {
            let slot = max_error.wrapping_sub(ROOT_INDEX_LOW).cast_unsigned() as usize;
            if let Some(&idx) = tbl.get(slot) {
                usize::from(idx)
            } else {
                0
            }
        } else {
            0
        };
        #[expect(
            clippy::indexing_slicing,
            reason = "nodes.len() is a non-zero power of two and start is masked by len - 1"
        )]
        let node = self.nodes[start & (self.nodes.len() - 1)];
        if node.prop < 0 {
            return Ok(self.decode_leaf(node));
        }
        Err(start)
    }

    /// Branchless 8-byte-node walk from `start` until a leaf is reached.
    #[inline(always)]
    pub(crate) fn traverse_from(&self, start: usize, properties: &[i32]) -> Option<CompactLeaf> {
        let nodes = self.nodes.as_slice();
        let node_mask = nodes.len() - 1;
        let mut idx = start;
        loop {
            #[expect(
                clippy::indexing_slicing,
                reason = "nodes.len() is a non-zero power of two and idx is masked by node_mask"
            )]
            let node = nodes[idx & node_mask];
            if node.prop < 0 {
                return Some(self.decode_leaf(node));
            }
            let p = properties
                .get(node.prop.cast_unsigned() as usize)
                .copied()
                .unwrap_or(0);
            idx = usize::from(node.left) + usize::from(p <= node.value);
        }
    }

    /// Specialized zero-bounds-check walk for `fits_fixed32 == true` trees
    /// reading from a stack `[i32; 32]` property buffer.
    #[inline(always)]
    pub(crate) fn traverse_from_fixed32(
        &self,
        start: usize,
        properties: &[i32; 32],
    ) -> CompactLeaf {
        debug_assert!(self.fits_fixed32);
        let nodes = self.nodes.as_slice();
        let node_mask = nodes.len() - 1;
        let mut idx = start;
        loop {
            #[expect(
                clippy::indexing_slicing,
                reason = "nodes.len() is a non-zero power of two and idx is masked by node_mask"
            )]
            let node = nodes[idx & node_mask];
            if node.prop < 0 {
                return self.decode_leaf(node);
            }
            #[expect(
                clippy::indexing_slicing,
                reason = "index is masked with `& 31` into a 32-element array"
            )]
            let p = properties[(node.prop.cast_unsigned() as usize) & 31];
            idx = usize::from(node.left) + usize::from(p <= node.value);
        }
    }
}

/// Computes the property vector of Table H.4 for one channel.
///
/// The set of "previous channel" properties is fixed for a whole channel, so
/// it is resolved once when the builder is created and reused for every sample.
#[derive(Debug, Clone)]
pub struct PropertyBuilder {
    channel_index: usize,
    stream_index: i32,
    /// Earlier channels with identical dimensions and shifts, in the H.4.1
    /// iteration order (descending index).
    previous: Vec<usize>,
    values: Vec<i32>,
    /// Which optional properties [`PropertyBuilder::compute`] fills; see
    /// [`PropertyBuilder::observing`].
    usage: TreeUsage,
}

impl PropertyBuilder {
    /// Resolves the property layout for `channel_index` within `channels`.
    ///
    /// # Errors
    ///
    /// [`ModularError::Core`](super::ModularError::Core) if the property
    /// vector would exceed the guard's budget.
    pub fn new(
        channels: &[Channel],
        channel_index: usize,
        stream_index: u32,
        guard: &mut AllocGuard,
    ) -> Result<Self> {
        let Some(current) = channels.get(channel_index) else {
            return Err(malformed!(
                "H.4.1: property setup for channel {channel_index}, which does not exist"
            ));
        };
        let mut previous = Vec::new();
        for j in (0..channel_index).rev() {
            let Some(other) = channels.get(j) else {
                continue;
            };
            if other.spec() == current.spec() {
                previous.push(j);
            }
        }
        let len = NUM_STATIC_PROPERTIES + 4 * previous.len();
        guard.charge(len as u64 * 4)?;
        Ok(Self {
            channel_index,
            // `stream index` is property 1; the channel-index property is 0.
            // Both are narrowed like every other property value.
            stream_index: narrow_to_i32(i64::from(stream_index)),
            previous,
            values: vec![0; len],
            usage: TreeUsage::ALL,
        })
    }

    /// Restricts [`PropertyBuilder::compute`] to the properties `usage` says
    /// the tree can observe.
    ///
    /// Property 8 and the previous-channel properties are left at zero when
    /// no decision node tests them. [`MaTree::traverse`] reads only the
    /// properties its decision nodes name, so the leaf it selects — and so
    /// every decoded sample — is the same as with the full vector.
    #[must_use]
    pub const fn observing(mut self, usage: TreeUsage) -> Self {
        self.usage = usage;
        self
    }

    /// Properties 0 and 1 as [`PropertyBuilder::compute`] fills them, for
    /// [`MaTree::root_index`]. Reading them touches no sample.
    #[must_use]
    pub(crate) fn root_key(&self) -> (i32, i32) {
        // The same expression `compute` uses for property 0, so the two cannot
        // disagree.
        (narrow_to_i32(self.channel_index as i64), self.stream_index)
    }

    /// Length of the property vector this builder produces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the property vector is empty. It never is — it always has the
    /// sixteen static properties — but clippy asks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Earlier channels with identical dimensions and shifts, in the H.4.1
    /// iteration order (descending index).
    #[must_use]
    pub(crate) fn previous_channels(&self) -> &[usize] {
        &self.previous
    }

    /// `GetProperties(i, x, y)` of H.4.1, reusing `prev_prop9` (`w + n - nw`
    /// from `(x - 1, y)`) instead of re-gathering the left pixel's neighbours.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors PropertyBuilder::compute plus rolling prev_prop9 and channel cap"
    )]
    pub(crate) fn compute_with_prev_prop9(
        &mut self,
        earlier: &[Channel],
        x: u32,
        y: u32,
        nb: &Neighbours,
        max_error: i32,
        prev_prop9: i64,
        prev_channels_needed: usize,
    ) -> &[i32] {
        let west_gradient_error = if !self.usage.west_gradient_error {
            0
        } else if x > 0 {
            nb.w - prev_prop9
        } else {
            nb.w
        };

        let statics = [
            self.channel_index as i64,
            i64::from(self.stream_index),
            i64::from(y),
            i64::from(x),
            nb.n.abs(),
            nb.w.abs(),
            nb.n,
            nb.w,
            west_gradient_error,
            nb.w + nb.n - nb.nw,
            nb.w - nb.nw,
            nb.nw - nb.n,
            nb.n - nb.ne,
            nb.n - nb.nn,
            nb.w - nb.ww,
            i64::from(max_error),
        ];
        for (slot, value) in self.values.iter_mut().zip(statics.iter()) {
            *slot = narrow_to_i32(*value);
        }

        if prev_channels_needed == 0 || !self.usage.previous_channels {
            return &self.values;
        }
        let mut k = NUM_STATIC_PROPERTIES;
        for &j in self.previous.iter().take(prev_channels_needed) {
            let Some(other) = earlier.get(j) else {
                continue;
            };
            let rc = i64::from(other.get(x, y));
            let rw = if x > 0 {
                i64::from(other.get(x - 1, y))
            } else {
                0
            };
            let rn = if y > 0 {
                i64::from(other.get(x, y - 1))
            } else {
                rw
            };
            let rnw = if x > 0 && y > 0 {
                i64::from(other.get(x - 1, y - 1))
            } else {
                rw
            };
            let rg = Neighbours::gradient(rw, rn, rnw);
            for value in [rc.abs(), rc, (rc - rg).abs(), rc - rg] {
                if let Some(slot) = self.values.get_mut(k) {
                    *slot = narrow_to_i32(value);
                }
                k += 1;
            }
        }

        &self.values
    }

    /// `GetProperties(i, x, y)` of H.4.1.
    ///
    /// `earlier` is the channel list *before* the current channel — exactly
    /// the slice the "previous channel" properties iterate over — and
    /// `current` is the channel being decoded. Splitting them lets the caller
    /// hold a mutable borrow of the channel it is writing into.
    ///
    /// `nb` is the H.3 neighbourhood of the current sample and `max_error`
    /// is the H.5.1 output for it.
    pub fn compute(
        &mut self,
        earlier: &[Channel],
        current: &Channel,
        x: u32,
        y: u32,
        nb: &Neighbours,
        max_error: i32,
    ) -> &[i32] {
        // Property 9 evaluated at (x - 1, y). H.4.1 defines property 8 in terms
        // of it, and it is the only property that looks at another sample's
        // property vector.
        let west_gradient_error = if !self.usage.west_gradient_error {
            0
        } else if x > 0 {
            let left = Neighbours::gather(current, x - 1, y);
            nb.w - (left.w + left.n - left.nw)
        } else {
            nb.w
        };

        let statics = [
            self.channel_index as i64,
            i64::from(self.stream_index),
            i64::from(y),
            i64::from(x),
            nb.n.abs(),
            nb.w.abs(),
            nb.n,
            nb.w,
            west_gradient_error,
            nb.w + nb.n - nb.nw,
            nb.w - nb.nw,
            nb.nw - nb.n,
            nb.n - nb.ne,
            nb.n - nb.nn,
            nb.w - nb.ww,
            i64::from(max_error),
        ];
        for (slot, value) in self.values.iter_mut().zip(statics.iter()) {
            *slot = narrow_to_i32(*value);
        }

        if !self.usage.previous_channels {
            return &self.values;
        }
        let mut k = NUM_STATIC_PROPERTIES;
        for &j in &self.previous {
            let Some(other) = earlier.get(j) else {
                continue;
            };
            // H.4.1's edge rules for the previous-channel neighbours are NOT
            // the H.3 ones: rW is zero at the left edge rather than wrapping to
            // the sample above, and rN/rNW fall back to rW.
            let rc = i64::from(other.get(x, y));
            let rw = if x > 0 {
                i64::from(other.get(x - 1, y))
            } else {
                0
            };
            let rn = if y > 0 {
                i64::from(other.get(x, y - 1))
            } else {
                rw
            };
            let rnw = if x > 0 && y > 0 {
                i64::from(other.get(x - 1, y - 1))
            } else {
                rw
            };
            let rg = Neighbours::gradient(rw, rn, rnw);
            for value in [rc.abs(), rc, (rc - rg).abs(), rc - rg] {
                if let Some(slot) = self.values.get_mut(k) {
                    *slot = narrow_to_i32(value);
                }
                k += 1;
            }
        }

        &self.values
    }
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "hand-written spec vectors read better with direct indexing; a panic \
              in a test is a failing test"
)]
mod tests {
    use jpxl_core::limits::Limits;

    use super::super::channel::ChannelSpec;
    use super::*;

    fn guard() -> AllocGuard {
        AllocGuard::new(&Limits::relaxed())
    }

    fn leaf(ctx: usize) -> TreeNode {
        TreeNode::Leaf(Leaf {
            ctx,
            predictor: Predictor::Zero,
            offset: 0,
            multiplier: 1,
        })
    }

    #[test]
    fn usage_reports_exactly_what_the_tree_can_observe() {
        // Proves the skip conditions decode_channels relies on: the weighted
        // predictor is needed iff a leaf predicts with it or a decision
        // tests property 15; property 8 and the previous-channel properties
        // iff a decision tests them. Anything less would let the decoder skip
        // an observable value.
        let decide = |property: u32| -> MaTree {
            MaTree {
                nodes: vec![
                    TreeNode::Decision {
                        property,
                        value: 0,
                        left: 1,
                        right: 2,
                    },
                    leaf(0),
                    leaf(1),
                ],
                num_leaves: 2,
                depth: 1,
            }
        };
        let none = TreeUsage::default();
        for p in [0, 1, 2, 7, 9, 14] {
            assert_eq!(decide(p).usage(), none, "property {p}");
        }
        assert_eq!(
            decide(8).usage(),
            TreeUsage {
                west_gradient_error: true,
                ..none
            }
        );
        assert_eq!(
            decide(15).usage(),
            TreeUsage {
                weighted: true,
                ..none
            }
        );
        for p in [16, 19, 400] {
            assert_eq!(
                decide(p).usage(),
                TreeUsage {
                    previous_channels: true,
                    ..none
                },
                "property {p}"
            );
        }
        // Every Table H.3 predictor but the self-correcting one leaves the
        // weighted state unobservable.
        for k in 0..14 {
            let tree = MaTree::single_leaf(k, 0, 1).expect("valid predictor");
            let weighted = Predictor::from_value(k).expect("valid") == Predictor::SelfCorrecting;
            assert_eq!(tree.usage().weighted, weighted, "predictor {k}");
        }
        assert!(
            MaTree::single_leaf(6, 0, 1)
                .expect("valid")
                .usage()
                .weighted
        );
    }

    #[test]
    fn single_leaf_tree_selects_itself_for_any_properties() {
        let tree = MaTree::single_leaf(5, -3, 2).expect("gradient leaf");
        assert_eq!(tree.num_leaves(), 1);
        assert_eq!(tree.depth(), 0);
        let l = tree.traverse(&[]).expect("one leaf");
        assert_eq!(l.predictor, Predictor::Gradient);
        assert_eq!(l.offset, -3);
        assert_eq!(l.multiplier, 2);
        assert_eq!(tree.traverse(&[i32::MIN, 7, 9]).expect("same leaf").ctx, 0);
    }

    #[test]
    fn traversal_takes_left_when_the_property_is_strictly_greater() {
        // Root: property[3] > 10 ? node 1 : node 2.
        let tree = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 3,
                    value: 10,
                    left: 1,
                    right: 2,
                },
                leaf(0),
                leaf(1),
            ],
            2,
            TreeLimits::default(),
        )
        .expect("valid three-node tree");

        let mut props = vec![0i32; 4];
        props[3] = 11;
        assert_eq!(tree.traverse(&props).expect("left").ctx, 0);
        props[3] = 10;
        assert_eq!(tree.traverse(&props).expect("not strictly greater").ctx, 1);
        props[3] = 9;
        assert_eq!(tree.traverse(&props).expect("right").ctx, 1);
    }

    #[test]
    fn missing_properties_read_as_zero() {
        // property 99 is never populated; H.4.1 says it reads as zero, so a
        // test of `> -1` is true and `> 0` is false.
        let gt_minus_one = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 99,
                    value: -1,
                    left: 1,
                    right: 2,
                },
                leaf(0),
                leaf(1),
            ],
            2,
            TreeLimits::default(),
        )
        .expect("valid");
        assert_eq!(gt_minus_one.traverse(&[1, 2, 3]).expect("left").ctx, 0);

        let gt_zero = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 99,
                    value: 0,
                    left: 1,
                    right: 2,
                },
                leaf(0),
                leaf(1),
            ],
            2,
            TreeLimits::default(),
        )
        .expect("valid");
        assert_eq!(gt_zero.traverse(&[1, 2, 3]).expect("right").ctx, 1);
    }

    #[test]
    fn depth_is_computed_from_the_breadth_first_indices() {
        //        0
        //      /   \
        //     1     2        (2 is a leaf)
        //    / \
        //   3   4            (both leaves)
        let tree = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 0,
                    value: 0,
                    left: 1,
                    right: 2,
                },
                TreeNode::Decision {
                    property: 1,
                    value: 0,
                    left: 3,
                    right: 4,
                },
                leaf(0),
                leaf(1),
                leaf(2),
            ],
            3,
            TreeLimits::default(),
        )
        .expect("valid five-node tree");
        assert_eq!(tree.depth(), 2);
        assert_eq!(tree.num_leaves(), 3);
    }

    #[test]
    fn shape_violations_are_rejected() {
        // Even node count cannot be a full binary tree.
        assert!(MaTree::finish(vec![leaf(0), leaf(1)], 2, TreeLimits::default()).is_err());
        // Empty.
        assert!(MaTree::finish(vec![], 0, TreeLimits::default()).is_err());
        // Child index past the end.
        assert!(
            MaTree::finish(
                vec![
                    TreeNode::Decision {
                        property: 0,
                        value: 0,
                        left: 1,
                        right: 9,
                    },
                    leaf(0),
                    leaf(1),
                ],
                2,
                TreeLimits::default(),
            )
            .is_err()
        );
        // Two parents for the same child.
        assert!(
            MaTree::finish(
                vec![
                    TreeNode::Decision {
                        property: 0,
                        value: 0,
                        left: 1,
                        right: 1,
                    },
                    leaf(0),
                    leaf(1),
                ],
                2,
                TreeLimits::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn depth_limit_is_enforced() {
        let nodes = vec![
            TreeNode::Decision {
                property: 0,
                value: 0,
                left: 1,
                right: 2,
            },
            leaf(0),
            leaf(1),
        ];
        let limits = TreeLimits {
            max_nodes: 100,
            max_depth: 0,
        };
        let err = MaTree::finish(nodes, 2, limits).expect_err("depth 1 exceeds max_depth 0");
        assert!(err.to_string().contains("deeper than"));
    }

    #[test]
    fn property_layout_counts_matching_previous_channels() {
        let a = Channel::from_samples(ChannelSpec::new(2, 2), vec![0; 4]).expect("2x2");
        let b = Channel::from_samples(ChannelSpec::new(2, 2), vec![0; 4]).expect("2x2");
        // Different shifts, so this one does NOT contribute properties.
        let c = Channel::from_samples(ChannelSpec::with_shifts(2, 2, 1, 0), vec![0; 4])
            .expect("2x2 shifted");
        let d = Channel::from_samples(ChannelSpec::new(2, 2), vec![0; 4]).expect("2x2");
        let channels = vec![a, b, c, d];

        let pb = PropertyBuilder::new(&channels, 3, 0, &mut guard()).expect("layout");
        // Channels 0 and 1 match; channel 2 has a different hshift.
        assert_eq!(pb.previous, vec![1, 0], "descending index order per H.4.1");
        assert_eq!(pb.len(), NUM_STATIC_PROPERTIES + 8);
    }

    #[test]
    fn static_properties_are_the_table_h4_values() {
        // A 4x3 ramp, same as the predictor tests.
        let ch = Channel::from_samples(ChannelSpec::new(4, 3), (0..12).collect()).expect("4x3");
        let channels = vec![ch];
        let mut pb = PropertyBuilder::new(&channels, 0, 7, &mut guard()).expect("layout");

        let x = 2;
        let y = 2;
        let nb = Neighbours::gather(&channels[0], x, y);
        // From the predictor tests: W = 9, N = 6, NW = 5, NE = 7, NN = 2,
        // NEE = 7, WW = 8.
        let props = pb.compute(&[], &channels[0], x, y, &nb, -42);
        assert_eq!(props[0], 0, "channel index");
        assert_eq!(props[1], 7, "stream index");
        assert_eq!(props[2], 2, "y");
        assert_eq!(props[3], 2, "x");
        assert_eq!(props[4], 6, "abs(N)");
        assert_eq!(props[5], 9, "abs(W)");
        assert_eq!(props[6], 6, "N");
        assert_eq!(props[7], 9, "W");
        // Property 9 at (1, 2): W' = c(0,2) = 8, N' = c(1,1) = 5,
        // NW' = c(0,1) = 4, so property 9 there is 8 + 5 - 4 = 9.
        // Property 8 = W - 9 = 9 - 9 = 0.
        assert_eq!(props[8], 0, "W - property9(x-1, y)");
        assert_eq!(props[9], 9 + 6 - 5, "W + N - NW");
        assert_eq!(props[10], 9 - 5, "W - NW");
        assert_eq!(props[11], 5 - 6, "NW - N");
        assert_eq!(props[12], 6 - 7, "N - NE");
        assert_eq!(props[13], 6 - 2, "N - NN");
        assert_eq!(props[14], 9 - 8, "W - WW");
        assert_eq!(props[15], -42, "max_error");
    }

    #[test]
    fn property_eight_falls_back_to_w_in_the_first_column() {
        let ch = Channel::from_samples(ChannelSpec::new(4, 3), (0..12).collect()).expect("4x3");
        let channels = vec![ch];
        let mut pb = PropertyBuilder::new(&channels, 0, 0, &mut guard()).expect("layout");
        let nb = Neighbours::gather(&channels[0], 0, 1);
        let props = pb.compute(&[], &channels[0], 0, 1, &nb, 0);
        assert_eq!(props[8], props[7], "x == 0 -> property 8 is just W");
    }

    #[test]
    fn fast_traversal_agrees_with_traverse() {
        // (property, threshold) pairs with negative and zero thresholds, and a
        // property past the end of the vector so the missing-property rule is
        // covered too.
        let decisions = [(3u32, 10i32), (0, -1), (15, i32::MIN), (99, 0), (7, -100)];
        for (r0, t0) in decisions {
            for (r1, t1) in decisions {
                // A root decision, one decision child, one leaf child: the
                // leaf at depth 1 and the leaves below the decision at depth 2
                // exercise both even and odd depths.
                let tree = MaTree::finish(
                    vec![
                        TreeNode::Decision {
                            property: r0,
                            value: t0,
                            left: 1,
                            right: 2,
                        },
                        TreeNode::Decision {
                            property: r1,
                            value: t1,
                            left: 3,
                            right: 4,
                        },
                        leaf(0),
                        leaf(1),
                        leaf(2),
                    ],
                    3,
                    TreeLimits::default(),
                )
                .expect("valid five-node tree");
                let fast = tree.fast().expect("five nodes fit the fast form");

                for value in [i32::MIN, -101, -100, -1, 0, 1, 9, 10, 11, i32::MAX] {
                    for len in [0usize, 1, 8, 16] {
                        // Property 99 is absent from every one of these, so
                        // the missing-property rule reads it as zero.
                        let props = vec![value; len];
                        let expected = tree.traverse(&props).expect("valid tree").ctx;
                        let index = fast.traverse(&props);
                        let node = tree.nodes().get(index).expect("in range");
                        let TreeNode::Leaf(found) = node else {
                            panic!("fast traversal stopped on a decision at {index}");
                        };
                        assert_eq!(found.ctx, expected, "props {props:?} at ({r0}>{t0})");
                    }
                }
            }
        }
    }

    #[test]
    fn root_index_agrees_with_traverse_on_the_properties_it_resolves() {
        // Root on max_error, then on channel, then on stream, then a leaf; and
        // a root on a property the index cannot resolve.
        let tree = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 15,
                    value: 3,
                    left: 1,
                    right: 2,
                },
                TreeNode::Decision {
                    property: 0,
                    value: 5,
                    left: 3,
                    right: 4,
                },
                TreeNode::Decision {
                    property: 1,
                    value: -1,
                    left: 5,
                    right: 6,
                },
                leaf(0),
                leaf(1),
                leaf(2),
                leaf(3),
            ],
            4,
            TreeLimits::default(),
        )
        .expect("valid");

        let index = tree.root_index(5, 0).expect("root tests max_error");
        let fast = tree.fast().expect("small tree");
        for max_error in [-512i32, -1, 0, 3, 4, 511] {
            let mut props = vec![0i32; NUM_STATIC_PROPERTIES];
            props[0] = 5;
            props[15] = max_error;
            let expected = tree.traverse(&props).expect("valid").ctx;
            // A leaf prefix answers directly; a decision prefix resumes the
            // compiled walk; anything else is a miss.
            let found = tree.root_index_node(&index, max_error).and_then(|node| {
                match tree.nodes().get(node)? {
                    TreeNode::Leaf(leaf) => Some(leaf.ctx),
                    TreeNode::Decision { .. } => {
                        let next = fast.traverse_from(node, &props);
                        match tree.nodes().get(next)? {
                            TreeNode::Leaf(leaf) => Some(leaf.ctx),
                            _ => None,
                        }
                    }
                }
            });
            assert_eq!(found, Some(expected), "max_error {max_error}");
        }
        // Out of the table's range, the index declines to answer.
        assert!(tree.root_index_node(&index, -513).is_none());
        assert!(tree.root_index_node(&index, 512).is_none());

        // A root that tests another property is not eligible.
        let other = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 7,
                    value: 0,
                    left: 1,
                    right: 2,
                },
                leaf(0),
                leaf(1),
            ],
            2,
            TreeLimits::default(),
        )
        .expect("valid");
        assert!(other.root_index(0, 0).is_none());
    }

    #[test]
    fn root_index_stops_on_an_unresolvable_property_and_on_depth() {
        // Root on max_error, then on property 9: the second entry is a miss.
        let tree = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 15,
                    value: 0,
                    left: 1,
                    right: 2,
                },
                TreeNode::Decision {
                    property: 9,
                    value: 0,
                    left: 3,
                    right: 4,
                },
                leaf(0),
                leaf(1),
                leaf(2),
            ],
            3,
            TreeLimits::default(),
        )
        .expect("valid");
        let index = tree.root_index(0, 0).expect("root tests max_error");
        assert_eq!(
            tree.root_index_node(&index, 1),
            Some(1),
            "stopped on property 9's decision"
        );
        assert_eq!(
            tree.root_index_node(&index, 0),
            Some(2),
            "the right branch is a leaf"
        );

        // A chain of 20 decisions on max_error is deeper than the table caps,
        // so entries stop at a decision and the walk must start there.
        let mut nodes = Vec::new();
        for i in 0..20 {
            nodes.push(TreeNode::Decision {
                property: 15,
                value: 0,
                left: 2 * i + 1,
                right: 2 * i + 2,
            });
            nodes.push(leaf(i));
        }
        nodes.push(leaf(20));
        let deep = MaTree::finish(nodes, 21, TreeLimits::default()).expect("valid comb");
        let index = deep.root_index(0, 0).expect("root tests max_error");
        let node = deep
            .root_index_node(&index, -1)
            .expect("the prefix stops at a decision");
        assert!(
            matches!(deep.nodes().get(node), Some(TreeNode::Decision { .. })),
            "the depth cap leaves a decision, not a leaf"
        );
        let fast = deep.fast().expect("small comb");
        let mut props = vec![0i32; NUM_STATIC_PROPERTIES];
        props[15] = -1;
        let expected = deep.traverse(&props).expect("valid").ctx;
        let found = deep
            .nodes()
            .get(fast.traverse_from(node, &props))
            .expect("in range");
        let TreeNode::Leaf(found) = found else {
            panic!("walk from the prefix did not reach a leaf");
        };
        assert_eq!(found.ctx, expected, "resuming from the prefix is exact");
    }

    #[test]
    fn constant_bypass_agrees_with_traverse() {
        // Root on channel, then on stream, then on W: the first two are
        // constant per channel and must collapse to the same leaf the scalar
        // walk picks, for every channel/stream pair and every W.
        let tree = MaTree::finish(
            vec![
                TreeNode::Decision {
                    property: 0,
                    value: 2,
                    left: 1,
                    right: 2,
                },
                TreeNode::Decision {
                    property: 1,
                    value: 0,
                    left: 3,
                    right: 4,
                },
                TreeNode::Decision {
                    property: 1,
                    value: 0,
                    left: 5,
                    right: 6,
                },
                leaf(0),
                leaf(1),
                leaf(2),
                leaf(3),
            ],
            4,
            TreeLimits::default(),
        )
        .expect("valid");

        for channel in [-1i32, 2, 3] {
            for stream in [-1i32, 0, 1] {
                let mut fast = tree.fast().expect("small tree");
                fast.bypass_constants(channel, stream);
                for w in [-1i32, 0, 1] {
                    let mut props = vec![0i32; NUM_STATIC_PROPERTIES];
                    props[0] = channel;
                    props[1] = stream;
                    props[7] = w;
                    let expected = tree.traverse(&props).expect("valid").ctx;
                    let index = fast.traverse(&props);
                    let node = tree.nodes().get(index).expect("in range");
                    let TreeNode::Leaf(found) = node else {
                        panic!("bypassed walk stopped on a decision at {index}");
                    };
                    assert_eq!(
                        found.ctx, expected,
                        "channel {channel} stream {stream} W {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn fast_traversal_is_bounded_by_the_stack_scratch() {
        // A comb: decision 2i goes left to leaf 2i+1 and right to decision
        // 2i+2, which is a valid full binary tree for any leaf count.
        let comb = |leaves: usize| -> MaTree {
            let mut nodes = Vec::new();
            for i in 0..leaves.saturating_sub(1) {
                nodes.push(TreeNode::Decision {
                    property: 0,
                    value: 0,
                    left: 2 * i + 1,
                    right: 2 * i + 2,
                });
                nodes.push(leaf(i));
            }
            nodes.push(leaf(leaves.saturating_sub(1)));
            MaTree::finish(nodes, leaves, TreeLimits::default()).expect("valid comb")
        };
        assert!(
            comb(MAX_FAST_LEAVES).fast().is_some(),
            "the largest compiled"
        );
        assert!(
            comb(MAX_FAST_LEAVES + 1).fast().is_none(),
            "one leaf more keeps the plain traversal"
        );
    }

    #[test]
    fn previous_channel_properties_use_their_own_edge_rules() {
        // Channel 0 holds 1..=4; channel 1 is the one being decoded.
        let prev = Channel::from_samples(ChannelSpec::new(2, 2), vec![1, 2, 3, 4]).expect("2x2");
        let cur = Channel::from_samples(ChannelSpec::new(2, 2), vec![0; 4]).expect("2x2");
        let channels = vec![prev, cur];
        let mut pb = PropertyBuilder::new(&channels, 1, 0, &mut guard()).expect("layout");

        // At (0, 1) in channel 0: rC = 3, rW = 0 (x == 0 gives zero, NOT the
        // sample above as H.3 would), rN = c(0,0) = 1, rNW = rW = 0.
        // rG = clamp(0 + 1 - 0, min(0,1), max(0,1)) = clamp(1, 0, 1) = 1.
        // So the four properties are abs(3)=3, 3, abs(3-1)=2, 3-1=2.
        let nb = Neighbours::gather(&channels[1], 0, 1);
        let (earlier, from_here) = channels.split_at(1);
        let props = pb.compute(earlier, &from_here[0], 0, 1, &nb, 0);
        assert_eq!(
            &props[NUM_STATIC_PROPERTIES..NUM_STATIC_PROPERTIES + 4],
            &[3, 3, 2, 2]
        );
    }
}
