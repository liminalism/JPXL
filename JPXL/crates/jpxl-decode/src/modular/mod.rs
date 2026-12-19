//! Modular mode: the modular image sub-bitstream (18181-1 Annex H).
//!
//! A *modular sub-bitstream* encodes an ordered list of integer channels. It
//! carries all pixel data when `frame_header.encoding == kModular`, and it also
//! carries extra channels and auxiliary images inside `kVarDCT` frames.
//!
//! ```text
//! Table H.1 — ModularHeader bundle
//! condition  type                              name
//!            Bool()                            use_global_tree
//!            WPHeader (H.5.1)                  wp_params
//!            U32(0, 1, 2 + u(4), 18 + u(8))    nb_transforms
//!            TransformInfo (H.6.1)             transform[nb_transforms]
//! ```
//!
//! # Scope
//!
//! This module is the sub-bitstream decoder and nothing else. It takes the
//! initial channel list as a typed parameter ([`ChannelSpec`]) rather than
//! deriving it, because H.1 says the dimensions are "signalled or computed
//! elsewhere" — that elsewhere is the frame layer (G.1.3, G.2.3, G.4.2), which
//! is a later slice. Everything from Table H.1 inwards lives here.
//!
//! # Pipeline
//!
//! 1. [`ModularHeader::read`] parses Table H.1 and replays the forward channel
//!    bookkeeping of H.6 to learn the shape of every channel.
//! 2. The MA tree is decoded (H.4.2) from its own six-context entropy stream,
//!    unless `use_global_tree` says the caller supplies it.
//! 3. [`decode_channels`] decodes samples in raster order per H.3, running the
//!    self-correcting predictor of H.5 for every sample.
//! 4. The inverse transforms of H.6 run from last to first.
//!
//! # Bit-exactness
//!
//! Per `docs/PLAN.md` this whole path is **bit-exact**: modular mode is integer
//! arithmetic by construction, so there is no tolerance regime and any
//! divergence from a reference decoder is a bug.
//!
//! # Untrusted input
//!
//! The MA tree, the transform chain and every channel dimension are
//! attacker-controlled. Channel and tree allocations are charged to an
//! [`AllocGuard`] before they happen, tree size and depth are bounded by
//! [`TreeLimits`], the transformed channel count by
//! [`ModularOptions::max_channels`], and `nb_transforms` by
//! [`ModularOptions::max_transforms`]. Nothing here panics on malformed input.
//!
//! # Error type
//!
//! This module defines its own [`ModularError`] rather than extending
//! `crate::error::DecodeError`, which slice 5 does not own. Wiring
//! `From<ModularError> for DecodeError` is slice 7's job; see
//! [`error`](self::error) for the shape it should take.
//!
//! # Specification ambiguities
//!
//! Recorded here because this implementation decides them and slice 7 must
//! confirm each against real `cjxl` streams.
//!
//! 1. **H.2, the global-tree case.** When `use_global_tree` is true the clause
//!    says the global tree "and its clustered distributions" are used, then
//!    that the decoder "starts an entropy-coded stream (C.1)". Those two
//!    statements pull in opposite directions: reusing the global distributions
//!    means the group reads no bundle of its own, while starting a C.1 stream
//!    means it does. [`TreeSource::Global`] takes the second reading — a fresh
//!    bundle with one context per global-tree leaf — because it is what the
//!    text of H.2 literally instructs and it keeps each group independently
//!    decodable. `TODO(slice 7)`: verify against an oracle-produced multi-group
//!    stream, and if the first reading is right, pass the shared bundle in
//!    instead. [`decode_channels`] is public precisely so that change is local.
//! 2. **H.6.2 inverse, the subsampling shifts.** The inverse squeeze pseudocode
//!    copies `channel[c]` and grows one dimension, never restoring the
//!    `hshift`/`vshift` the forward step incremented. Taken as an omission: the
//!    inverse decrements a positive shift, so a reconstructed full-resolution
//!    channel does not claim to be subsampled. Nothing inside Annex H reads the
//!    shifts after the inverse, so this only affects what slice 7 sees.
//! 3. **H.6.4, implicit palette entries.** The formulas divide by 4 with `/`,
//!    which 4.3 defines as exact real division, in a clause where every value
//!    is an integer sample. Integer division is taken; both operands are
//!    non-negative so the two roundings agree.
//! 4. **H.6.4, `if (index & 1 == 0)`.** Table 1 ranks `==` above `&`, which
//!    would make the condition constant-false and the delta table's sign
//!    structure dead. `(index & 1) == 0` is taken.
//!
//! # OCR corruptions detected
//!
//! * Table H.4 rows 4 and 5 read `abs(N)`/`abs(i)` in the LaTeX and
//!   `abs(1)`/`abs(i)` in the markdown; only `abs(N)`/`abs(W)` is consistent
//!   with rows 6 and 7. See [`tree`].
//! * Table H.3 row 13 renders `WW` as `WH` in the LaTeX. The coefficients
//!   summing to 16 is the check; see [`predictor`].
//! * `kDeltaPalette[4]` is `{0, -12, 9}` in the LaTeX and `{0, -12, 0}` in the
//!   markdown; the markdown is right. See [`palette`].
//! * H.5.2's `weight[i] = error2weight(err_sum[i], wp_wi)` is `wp_w[i]`, and
//!   the markdown drops the weight-normalisation block entirely. See
//!   [`weighted`].

pub mod channel;
pub mod error;
pub mod palette;
pub mod predictor;
pub mod rct;
pub mod squeeze;
pub mod transform;
pub mod tree;
pub mod weighted;

use jpxl_bitstream::{BitReader, U32Dist, U32Spec, read_bool, read_u32, trace_field};
use jpxl_core::limits::{AllocGuard, Limits};
use jpxl_core::modular_weighted::WpWeightTables;
use jpxl_entropy::{PlainAnsStream, SymbolDecoder};

pub use channel::{BYTES_PER_SAMPLE, Channel, ChannelSpec, ModularImage, SHIFT_UNRELATED};
pub use error::{ModularError, Result};
pub use palette::{DELTA_PALETTE, PaletteContext, PaletteParams};
pub use predictor::{Neighbours, Predictor};
pub use squeeze::SqueezeParams;
pub use transform::{ChannelLayout, Transform};
pub use tree::{Leaf, MaTree, PropertyBuilder, TreeLimits, TreeNode, TreeUsage};
pub use weighted::{WeightedPrediction, WeightedState, WpHeader};

use error::malformed;
use predictor::predict_from_rows;
use tree::{CompactLeaf, CompactTree};

/// H.2: `U32(0, 1, 2 + u(4), 18 + u(8))`.
const NB_TRANSFORMS_SPEC: U32Spec = U32Spec::new([
    U32Dist::Val(0),
    U32Dist::Val(1),
    U32Dist::BitsOffset { bits: 4, offset: 2 },
    U32Dist::BitsOffset {
        bits: 8,
        offset: 18,
    },
]);

/// `UnpackSigned(u)` of 18181-1 4.2.
///
/// > equivalent to `u / 2` if `u` is even and `-(u + 1) / 2` if `u` is odd.
///
/// This is the usual zig-zag mapping: `0, 1, 2, 3, 4, ...` becomes
/// `0, -1, 1, -2, 2, ...`. The extremes matter — `u32::MAX` is odd and maps to
/// `-2^31`, exactly `i32::MIN`, so the result always fits in an `i32`.
#[must_use]
pub const fn unpack_signed(u: u32) -> i32 {
    // Computed in i64 so `u == u32::MAX` does not overflow before the halving.
    let u = u as i64;
    let v = if u % 2 == 0 { u / 2 } else { -(u + 1) / 2 };
    weighted::narrow_to_i32(v)
}

/// Where the MA tree for this sub-bitstream comes from (H.2).
#[derive(Debug, Clone, Copy)]
pub enum TreeSource<'a> {
    /// `use_global_tree` must be false; the tree is read from this stream per
    /// H.4.2.
    Local,
    /// `use_global_tree` must be true; the caller supplies the tree and
    /// distributions decoded from the GlobalModular section (G.1.3).
    ///
    /// See [`GLOBAL_TREE_SHARES_DISTRIBUTIONS`] for what this implies about
    /// the data stream's distributions.
    Global {
        /// The tree and its distribution bundle.
        global: &'a GlobalTree,
        /// Whether to re-seed the per-stream entropy state before decoding.
        ///
        /// H.4.2 reads the `D` bundle "as specified in C.1", and C.1's
        /// initialization ends with the ANS seed of C.3.2. That seed therefore
        /// belongs to the sub-bitstream that immediately follows the bundle —
        /// the `GlobalModular` one — which passes `false`. Every later section
        /// starts a new entropy-coded stream over the same distributions and
        /// passes `true`.
        restart: bool,
    },
}

/// Reads the global MA tree of G.1.3: the tree of H.4.2 plus the `D` bundle.
///
/// The caller has already read G.1.3's leading `Bool()` and found it set.
///
/// # Errors
///
/// Any [`ModularError`] the tree decode reports.
pub fn read_global_tree(
    reader: &mut BitReader<'_>,
    options: &ModularOptions,
    guard: &mut AllocGuard,
) -> Result<GlobalTree> {
    let mut tree_decoder = SymbolDecoder::open(reader, tree::TREE_NUM_CONTEXTS, guard)?;
    let tree = MaTree::decode(reader, &mut tree_decoder, options.tree_limits, guard)?;
    tree_decoder.finish()?;
    // The histograms only: H.2 starts the entropy-coded stream after the
    // ModularHeader of whichever sub-bitstream uses this tree.
    let distributions = SymbolDecoder::open_deferred(reader, tree.num_leaves(), guard)?;
    Ok(GlobalTree {
        tree,
        distributions,
    })
}

/// Caller-supplied bounds and context for a modular sub-bitstream.
///
/// Everything here is either an Annex M level limit that Annex H cannot compute
/// on its own, or a value the referencing clause defines.
#[derive(Debug, Clone, Copy)]
pub struct ModularOptions {
    /// Property 1 of Table H.4, defined per referencing clause in H.4.1.
    pub stream_index: u32,
    /// `metadata.bit_depth.bits_per_sample` (D.3.5), used by H.6.4.
    pub bits_per_sample: u32,
    /// Bounds on MA tree shape; see [`TreeLimits`].
    pub tree_limits: TreeLimits,
    /// Annex M "Maximum nb_transforms (H.2)": 8 at level 5, 512 at level 10.
    pub max_transforms: usize,
    /// Annex M `nb_channels_tr`: 256 at level 5, `1 << 16` at level 10.
    pub max_channels: usize,
}

impl ModularOptions {
    /// The Annex M level-10 bounds, with `stream_index` 0 and 8-bit samples.
    #[must_use]
    pub const fn level10() -> Self {
        Self {
            stream_index: 0,
            bits_per_sample: 8,
            tree_limits: TreeLimits::spec_maximum(),
            max_transforms: 512,
            max_channels: 1 << 16,
        }
    }

    /// The Annex M level-5 bounds.
    #[must_use]
    pub const fn level5() -> Self {
        Self {
            stream_index: 0,
            bits_per_sample: 8,
            tree_limits: TreeLimits::level5(),
            max_transforms: 8,
            max_channels: 256,
        }
    }
}

impl Default for ModularOptions {
    fn default() -> Self {
        Self::level10()
    }
}

/// A decoded `ModularHeader` (Table H.1) plus the channel shapes it implies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModularHeader {
    use_global_tree: bool,
    wp_header: WpHeader,
    transforms: Vec<Transform>,
    /// `nb_meta_channels` as it stood *before* each transform, so the inverse
    /// pass can restore it (the Table H.8 updates are not invertible).
    meta_snapshots: Vec<usize>,
    layout: ChannelLayout,
}

impl ModularHeader {
    /// The header of a sub-bitstream with no channels, which H.1 says is not
    /// read at all.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            use_global_tree: false,
            wp_header: WpHeader::default_wp(),
            transforms: Vec::new(),
            meta_snapshots: Vec::new(),
            layout: ChannelLayout::new(Vec::new()),
        }
    }

    /// Reads Table H.1 and derives the transformed channel list.
    ///
    /// # Errors
    ///
    /// [`ModularError::Malformed`](ModularError::Malformed) for a transform
    /// chain that is inconsistent with `initial`, a `TransformId` of 3, or more
    /// than `options.max_transforms` transforms;
    /// [`ModularError::Bitstream`](ModularError::Bitstream) at end of input.
    pub fn read(
        reader: &mut BitReader<'_>,
        initial: &[ChannelSpec],
        options: &ModularOptions,
        guard: &mut AllocGuard,
    ) -> Result<Self> {
        let use_global_tree = trace_field!(reader, "modular.use_global_tree", read_bool(reader))?;
        let wp_header = weighted::read_wp_header(reader)?;
        let nb_transforms = trace_field!(
            reader,
            "modular.nb_transforms",
            read_u32(reader, &NB_TRANSFORMS_SPEC)
        )?;
        if nb_transforms as usize > options.max_transforms {
            return Err(malformed!(
                "Annex M: nb_transforms = {nb_transforms} exceeds the limit of {}",
                options.max_transforms
            ));
        }

        guard.charge(u64::from(nb_transforms) * size_of::<Transform>() as u64)?;
        let mut layout = ChannelLayout::new(initial.to_vec());
        let mut transforms = Vec::with_capacity(nb_transforms as usize);
        let mut meta_snapshots = Vec::with_capacity(nb_transforms as usize);
        for _ in 0..nb_transforms {
            let mut transform = Transform::read(reader, guard)?;
            meta_snapshots.push(layout.nb_meta_channels);
            layout.apply_forward(&mut transform, options.max_channels)?;
            transforms.push(transform);
        }

        Ok(Self {
            use_global_tree,
            wp_header,
            transforms,
            meta_snapshots,
            layout,
        })
    }

    /// Whether the MA tree comes from the GlobalModular section.
    #[must_use]
    pub const fn use_global_tree(&self) -> bool {
        self.use_global_tree
    }

    /// The `wp_params` bundle of Table H.1.
    #[must_use]
    pub const fn wp_header(&self) -> WpHeader {
        self.wp_header
    }

    /// The signalled transforms, in signalled order, with squeeze defaults
    /// already resolved.
    #[must_use]
    pub fn transforms(&self) -> &[Transform] {
        &self.transforms
    }

    /// The channel list after the forward transform chain: exactly the channels
    /// whose samples are coded in this sub-bitstream.
    #[must_use]
    pub const fn layout(&self) -> &ChannelLayout {
        &self.layout
    }

    /// Allocates every channel of the transformed list, zero-filled.
    ///
    /// # Errors
    ///
    /// [`ModularError::Core`](ModularError::Core) if the channels exceed the
    /// guard's budget.
    pub fn allocate_channels(&self, guard: &mut AllocGuard) -> Result<Vec<Channel>> {
        let mut channels = Vec::with_capacity(self.layout.specs.len());
        for spec in &self.layout.specs {
            channels.push(Channel::new(*spec, guard)?);
        }
        Ok(channels)
    }
}

/// The global MA tree of G.1.3 together with the distributions H.4.2 reads
/// after it.
///
/// G.1.3's `GlobalModular` opens with a `Bool()`; when it is set, "an MA tree
/// is decoded as described in H.4.2", and H.4.2's last step is "the decoder
/// reads `(tree.size() + 1) / 2` pre-clustered distributions D". Both halves
/// therefore belong to the global section, which is why they travel together.
#[derive(Debug, Clone)]
pub struct GlobalTree {
    /// The decoded tree.
    pub tree: MaTree,
    /// The `D` bundle read at the end of H.4.2, ready to be
    /// [`restart`](SymbolDecoder::restart)ed for each group.
    pub distributions: SymbolDecoder,
}

/// Whether a `use_global_tree` sub-bitstream reuses the global distributions.
///
/// **Resolved by experiment, slice 7.** H.2 says both that the global tree
/// "and its clustered distributions are used as decoded from the GlobalModular
/// section" and that the decoder then "starts an entropy-coded stream (C.1)".
/// Under `true` (the reading in force) the two are reconciled as: the
/// distribution bundle is shared and only the *per-stream* state of C.1 — the
/// ANS seed and the LZ77 window — is re-initialized, via
/// [`SymbolDecoder::restart`]. Under `false` each sub-bitstream reads a
/// complete fresh bundle.
///
/// Flipping this constant selects the other reading in one place; see the
/// slice-7 report for the evidence.
pub const GLOBAL_TREE_SHARES_DISTRIBUTIONS: bool = true;

/// Which channels a sub-bitstream decodes (18181-1 H.2 and G.1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelStop {
    /// Every channel of the transformed list, as a group sub-bitstream does.
    All,
    /// G.1.3: the first `nb_meta_channels` channels, then any further channel
    /// whose width *and* height are at most `group_dim`, stopping at the first
    /// one that is not.
    GlobalModular {
        /// `group_dim` of the frame.
        group_dim: u32,
    },
}

/// A modular sub-bitstream whose samples are decoded but whose inverse
/// transforms have not run yet.
///
/// G.1.3 needs exactly this shape: the `GlobalModular` section decodes only a
/// prefix of the channels and explicitly applies "no inverse transforms yet",
/// because the remaining channels arrive later from the LF-group and
/// pass-group sections (G.2.3, G.4.2) and only then does H.6 run over the
/// completed image.
#[derive(Debug, Clone)]
pub struct PartialModular {
    header: ModularHeader,
    channels: Vec<Channel>,
    first_undecoded: usize,
}

impl PartialModular {
    /// The parsed header, including the resolved transform chain.
    #[must_use]
    pub const fn header(&self) -> &ModularHeader {
        &self.header
    }

    /// The full transformed channel list. Channels at or after
    /// [`first_undecoded`](Self::first_undecoded) are still zero-filled.
    #[must_use]
    pub fn channels(&self) -> &[Channel] {
        &self.channels
    }

    /// Mutable access, so G.2.3 and G.4.2 can copy group rectangles in.
    pub fn channels_mut(&mut self) -> &mut [Channel] {
        &mut self.channels
    }

    /// Index of the first channel this sub-bitstream did *not* decode.
    #[must_use]
    pub const fn first_undecoded(&self) -> usize {
        self.first_undecoded
    }

    /// Applies the inverse transforms of H.6, last to first.
    ///
    /// # Errors
    ///
    /// Any [`ModularError`] an inverse transform reports.
    pub fn into_image(
        mut self,
        options: &ModularOptions,
        guard: &mut AllocGuard,
    ) -> Result<ModularImage> {
        let ctx = PaletteContext {
            bits_per_sample: options.bits_per_sample,
            wp_header: self.header.wp_header,
        };
        let mut nb_meta_channels = self.header.layout.nb_meta_channels;
        for (index, transform) in self.header.transforms.iter().enumerate().rev() {
            transform::apply_inverse(&mut self.channels, transform, &ctx, guard)?;
            nb_meta_channels = self
                .header
                .meta_snapshots
                .get(index)
                .copied()
                .unwrap_or(nb_meta_channels);
        }
        Ok(ModularImage::new(self.channels, nb_meta_channels))
    }
}

/// Decodes a complete modular sub-bitstream (18181-1 Annex H).
///
/// `reader` must be positioned at the first bit of the `ModularHeader`. On
/// success it is positioned just past the sub-bitstream's entropy-coded data.
///
/// H.1: when `initial` is empty the decoder takes no action at all — not even
/// the header is read — so this returns an empty image without consuming a bit.
///
/// # Errors
///
/// Any [`ModularError`]: a malformed header, a rejected MA tree, an entropy
/// failure, or a limit rejection.
pub fn decode_sub_bitstream(
    reader: &mut BitReader<'_>,
    initial: &[ChannelSpec],
    options: &ModularOptions,
    tree_source: TreeSource<'_>,
    limits: &Limits,
) -> Result<ModularImage> {
    let mut guard = AllocGuard::new(limits);
    decode_sub_bitstream_with(reader, initial, options, tree_source, &mut guard)
}

/// As [`decode_sub_bitstream`], but sharing an existing [`AllocGuard`].
///
/// Slice 7 decodes many sub-bitstreams per frame and needs one cumulative
/// budget across all of them, not one per group.
///
/// # Errors
///
/// As [`decode_sub_bitstream`].
pub fn decode_sub_bitstream_with(
    reader: &mut BitReader<'_>,
    initial: &[ChannelSpec],
    options: &ModularOptions,
    tree_source: TreeSource<'_>,
    guard: &mut AllocGuard,
) -> Result<ModularImage> {
    // H.1: "In the trivial case where N is zero, the decoder takes no action."
    if initial.is_empty() {
        return Ok(ModularImage::new(Vec::new(), 0));
    }
    let partial = decode_sub_bitstream_partial(
        reader,
        initial,
        options,
        tree_source,
        ChannelStop::All,
        guard,
    )?;
    partial.into_image(options, guard)
}

/// Decodes a modular sub-bitstream up to `stop`, without inverse transforms.
///
/// This is the shape G.1.3 needs; [`decode_sub_bitstream_with`] is this plus
/// [`PartialModular::into_image`].
///
/// # Errors
///
/// As [`decode_sub_bitstream`].
pub fn decode_sub_bitstream_partial(
    reader: &mut BitReader<'_>,
    initial: &[ChannelSpec],
    options: &ModularOptions,
    tree_source: TreeSource<'_>,
    stop: ChannelStop,
    guard: &mut AllocGuard,
) -> Result<PartialModular> {
    // H.1: "In the trivial case where N is zero, the decoder takes no action."
    if initial.is_empty() {
        return Ok(PartialModular {
            header: ModularHeader::empty(),
            channels: Vec::new(),
            first_undecoded: 0,
        });
    }
    let header = ModularHeader::read(reader, initial, options, guard)?;

    // H.2 / H.4.2: the tree, and then the data stream's own distributions.
    // When using the global tree with a restarted plain-ANS bundle, borrow both
    // the tree and the distribution tables with zero heap cloning.
    let mut owned_tree: Option<MaTree> = None;
    let mut owned_decoder: Option<SymbolDecoder> = None;
    let mut plain_stream: Option<PlainAnsStream<'_>> = None;

    let tree_ref: &MaTree = match (header.use_global_tree, tree_source) {
        (true, TreeSource::Global { global, restart }) => {
            if GLOBAL_TREE_SHARES_DISTRIBUTIONS {
                if restart && let Some(mut plain) = global.distributions.plain_ans_stream() {
                    plain.restart(reader)?;
                    plain_stream = Some(plain);
                } else {
                    let mut shared = global.distributions.clone();
                    if restart {
                        shared.restart(reader)?;
                    }
                    owned_decoder = Some(shared);
                }
            } else {
                owned_decoder = Some(SymbolDecoder::open(
                    reader,
                    global.tree.num_leaves(),
                    guard,
                )?);
            }
            &global.tree
        }
        (true, TreeSource::Local) => {
            return Err(malformed!(
                "H.2: use_global_tree is set but no global MA tree was supplied"
            ));
        }
        (false, TreeSource::Local) | (false, TreeSource::Global { .. }) => {
            let mut tree_decoder = SymbolDecoder::open(reader, tree::TREE_NUM_CONTEXTS, guard)?;
            let tree = MaTree::decode(reader, &mut tree_decoder, options.tree_limits, guard)?;
            tree_decoder.finish()?;
            let data_decoder = SymbolDecoder::open(reader, tree.num_leaves(), guard)?;
            owned_decoder = Some(data_decoder);
            owned_tree.insert(tree)
        }
    };

    let mut channels = header.allocate_channels(guard)?;
    let first_undecoded = if let Some(mut plain) = plain_stream {
        let mut entropy = ModEntropy::Plain(&mut plain);
        let res = decode_channels_with_entropy(
            reader,
            &mut entropy,
            tree_ref,
            &header,
            options,
            &mut channels,
            stop,
            guard,
        )?;
        plain.finish()?;
        res
    } else if let Some(mut decoder) = owned_decoder {
        let res = decode_channels(
            reader,
            &mut decoder,
            tree_ref,
            &header,
            options,
            &mut channels,
            stop,
            guard,
        )?;
        decoder.finish()?;
        res
    } else {
        return Err(malformed!("H.2: missing modular entropy decoder"));
    };

    Ok(PartialModular {
        header,
        channels,
        first_undecoded,
    })
}

/// Decodes only the `GlobalModular` header and its prefix channels
/// (`0..first_undecoded`), without allocating full-frame channel storage for
/// channels that will be decoded per-group.
pub(crate) fn decode_global_modular_prefix_only(
    reader: &mut BitReader<'_>,
    initial: &[ChannelSpec],
    options: &ModularOptions,
    tree_source: TreeSource<'_>,
    group_dim: u32,
    guard: &mut AllocGuard,
) -> Result<(ModularHeader, Vec<Channel>, usize)> {
    if initial.is_empty() {
        return Ok((ModularHeader::empty(), Vec::new(), 0));
    }
    let header = ModularHeader::read(reader, initial, options, guard)?;

    let mut owned_tree: Option<MaTree> = None;
    let mut owned_decoder: Option<SymbolDecoder> = None;
    let mut plain_stream: Option<PlainAnsStream<'_>> = None;

    let tree_ref: &MaTree = match (header.use_global_tree, tree_source) {
        (true, TreeSource::Global { global, restart }) => {
            if GLOBAL_TREE_SHARES_DISTRIBUTIONS {
                if restart && let Some(mut plain) = global.distributions.plain_ans_stream() {
                    plain.restart(reader)?;
                    plain_stream = Some(plain);
                } else {
                    let mut shared = global.distributions.clone();
                    if restart {
                        shared.restart(reader)?;
                    }
                    owned_decoder = Some(shared);
                }
            } else {
                owned_decoder = Some(SymbolDecoder::open(
                    reader,
                    global.tree.num_leaves(),
                    guard,
                )?);
            }
            &global.tree
        }
        (true, TreeSource::Local) => {
            return Err(malformed!(
                "H.2: use_global_tree is set but no global MA tree was supplied"
            ));
        }
        (false, TreeSource::Local) | (false, TreeSource::Global { .. }) => {
            let mut tree_decoder = SymbolDecoder::open(reader, tree::TREE_NUM_CONTEXTS, guard)?;
            let tree = MaTree::decode(reader, &mut tree_decoder, options.tree_limits, guard)?;
            tree_decoder.finish()?;
            let data_decoder = SymbolDecoder::open(reader, tree.num_leaves(), guard)?;
            owned_decoder = Some(data_decoder);
            owned_tree.insert(tree)
        }
    };

    let meta = header
        .layout
        .nb_meta_channels
        .min(header.layout.specs.len());
    let mut limit = meta;
    while let Some(spec) = header.layout.specs.get(limit) {
        if spec.width > group_dim || spec.height > group_dim {
            break;
        }
        limit += 1;
    }

    let mut prefix_channels = Vec::with_capacity(limit);
    for spec in header.layout.specs.iter().take(limit) {
        prefix_channels.push(Channel::new(*spec, guard)?);
    }

    let decoded = if let Some(mut plain) = plain_stream {
        let mut entropy = ModEntropy::Plain(&mut plain);
        let res = decode_channels_with_entropy(
            reader,
            &mut entropy,
            tree_ref,
            &header,
            options,
            &mut prefix_channels,
            ChannelStop::All,
            guard,
        )?;
        plain.finish()?;
        res
    } else if let Some(mut decoder) = owned_decoder {
        let res = decode_channels(
            reader,
            &mut decoder,
            tree_ref,
            &header,
            options,
            &mut prefix_channels,
            ChannelStop::All,
            guard,
        )?;
        decoder.finish()?;
        res
    } else {
        return Err(malformed!("H.2: missing modular entropy decoder"));
    };

    Ok((header, prefix_channels, decoded))
}

/// Internal entropy handle allowing [`decode_channels_with_entropy`] to run
/// either over a zero-copy borrowed [`PlainAnsStream`] or a full
/// [`SymbolDecoder`] (for LZ77 / prefix codes / direct public callers).
enum ModEntropy<'a, 'b> {
    Plain(&'a mut PlainAnsStream<'b>),
    General(&'a mut SymbolDecoder),
}

impl ModEntropy<'_, '_> {
    #[inline(always)]
    fn set_dist_multiplier(&mut self, dist_multiplier: u32) {
        if let Self::General(d) = self {
            d.set_dist_multiplier(dist_multiplier);
        }
    }

    #[inline(always)]
    fn clusters(&self) -> Option<&[u8]> {
        match self {
            Self::Plain(s) => Some(s.clusters()),
            Self::General(d) => Some(d.clusters().as_slice()),
        }
    }

    #[inline(always)]
    fn read_uint_for_leaf(
        &mut self,
        reader: &mut BitReader<'_>,
        leaf: CompactLeaf,
        has_clusters: bool,
    ) -> Result<u32> {
        Ok(match self {
            Self::Plain(s) => {
                if has_clusters {
                    s.read_uint_for_cluster(reader, usize::from(leaf.cluster))?
                } else {
                    s.read_uint(reader, leaf.leaf.ctx)?
                }
            }
            Self::General(d) => {
                if has_clusters {
                    d.read_uint_for_cluster(reader, usize::from(leaf.cluster))?
                } else {
                    d.read_uint(reader, leaf.leaf.ctx)?
                }
            }
        })
    }

    #[inline(always)]
    fn read_uint(&mut self, reader: &mut BitReader<'_>, ctx: usize) -> Result<u32> {
        Ok(match self {
            Self::Plain(s) => s.read_uint(reader, ctx)?,
            Self::General(d) => d.read_uint(reader, ctx)?,
        })
    }
}

/// Decodes channel samples per H.3, into an already-allocated channel list.
///
/// Returns the index of the first channel that was *not* decoded, which for
/// [`ChannelStop::All`] is `channels.len()`.
///
/// Exposed so slice 7's group wiring can supply its own [`SymbolDecoder`].
///
/// # Errors
///
/// [`ModularError::Entropy`](ModularError::Entropy) if a symbol cannot be
/// decoded, [`ModularError::Malformed`](ModularError::Malformed) if the MA tree
/// selects a context the stream does not have, or
/// [`ModularError::Core`](ModularError::Core) on a limit rejection.
#[expect(
    clippy::too_many_arguments,
    reason = "every argument is a distinct piece of decoder state that H.2 \
              names separately; bundling them would only hide the coupling"
)]
pub fn decode_channels(
    reader: &mut BitReader<'_>,
    decoder: &mut SymbolDecoder,
    tree: &MaTree,
    header: &ModularHeader,
    options: &ModularOptions,
    channels: &mut [Channel],
    stop: ChannelStop,
    guard: &mut AllocGuard,
) -> Result<usize> {
    let mut entropy = ModEntropy::General(decoder);
    decode_channels_with_entropy(
        reader,
        &mut entropy,
        tree,
        header,
        options,
        channels,
        stop,
        guard,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "core H.3 raster loop with interior-row fast path and general fallback"
)]
fn decode_channels_with_entropy(
    reader: &mut BitReader<'_>,
    entropy: &mut ModEntropy<'_, '_>,
    tree: &MaTree,
    header: &ModularHeader,
    options: &ModularOptions,
    channels: &mut [Channel],
    stop: ChannelStop,
    guard: &mut AllocGuard,
) -> Result<usize> {
    let limit = match stop {
        ChannelStop::All => channels.len(),
        ChannelStop::GlobalModular { group_dim } => {
            let meta = header.layout.nb_meta_channels.min(channels.len());
            let mut end = meta;
            while let Some(c) = channels.get(end) {
                if c.width() > group_dim || c.height() > group_dim {
                    break;
                }
                end += 1;
            }
            end
        }
    };

    let dist_multiplier = channels
        .get(..limit)
        .unwrap_or(&[])
        .iter()
        .filter(|c| !c.spec().is_empty())
        .map(Channel::width)
        .max()
        .unwrap_or(0);
    entropy.set_dist_multiplier(dist_multiplier);

    let usage = tree.usage();
    let sole_leaf = tree.sole_leaf().copied();
    let wp_tables = WpWeightTables::for_header(&header.wp_header);

    for i in 0..limit {
        let spec = channels
            .get(i)
            .map(Channel::spec)
            .unwrap_or_else(|| ChannelSpec::new(0, 0));
        if spec.is_empty() {
            continue;
        }
        let mut properties =
            PropertyBuilder::new(channels, i, options.stream_index, guard)?.observing(usage);
        // Allocated (and charged) whether or not it runs, so the guard sees
        // the same charges as the full H.3 computation.
        let mut wp = WeightedState::new(spec.width, guard)?;

        let (channel_index, stream_index) = properties.root_key();
        let clusters_slice = entropy.clusters();
        let compact = if sole_leaf.is_some() {
            None
        } else {
            CompactTree::compile(
                tree,
                channel_index,
                stream_index,
                properties.len(),
                clusters_slice,
            )
        };
        let has_clusters = clusters_slice.is_some();

        let (earlier, from_here) = channels.split_at_mut(i);
        let Some(current) = from_here.first_mut() else {
            return Err(malformed!("H.3: channel {i} vanished during decoding"));
        };

        if let Some(leaf) = sole_leaf.or_else(|| {
            compact
                .as_ref()
                .and_then(|c| c.sole_leaf().map(|cl| cl.leaf))
        }) {
            decode_fixed_leaf_channel_with_entropy(
                reader, entropy, header, &mut wp, leaf, current,
            )?;
            continue;
        }

        if let Some(ref compact) = compact {
            let needs_weighted = compact.needs_weighted;
            let prev_needed = compact
                .prev_channels_needed
                .min(properties.previous_channels().len());
            let static_mask = compact.static_prop_mask;
            let prev_mask = compact.prev_prop_mask;
            let width = spec.width as usize;

            // Helper closure-free inline step for edge columns and fallback rows.
            for y in 0..spec.height {
                let mut prev_prop9 = 0i64;
                let interior_row = y >= 2 && width >= 5 && prev_needed <= 4 && compact.fits_fixed32;

                if !interior_row {
                    for x in 0..spec.width {
                        let nb = Neighbours::gather(current, x, y);
                        let weighted = if needs_weighted {
                            wp.predict(&header.wp_header, &nb.into(), x)
                        } else {
                            WeightedPrediction::default()
                        };
                        let cl = match compact.lookup_root(weighted.max_error) {
                            Ok(cl) => cl,
                            Err(start) => {
                                let props = properties.compute_with_prev_prop9(
                                    earlier,
                                    x,
                                    y,
                                    &nb,
                                    weighted.max_error,
                                    prev_prop9,
                                    prev_needed,
                                );
                                match compact.traverse_from(start, props) {
                                    Some(cl) => cl,
                                    None => CompactLeaf {
                                        leaf: *tree.traverse(props)?,
                                        cluster: 0,
                                    },
                                }
                            }
                        };
                        let diff = decode_residual_fast(reader, entropy, cl, has_clusters)?;
                        let value = weighted::narrow_to_i32(
                            diff.wrapping_add(nb.predict(cl.leaf.predictor, weighted.prediction)),
                        );
                        current.set(x, y, value);
                        if needs_weighted {
                            wp.update(x, &weighted, value);
                        }
                        prev_prop9 = nb.w + nb.n - nb.nw;
                    }
                    if needs_weighted {
                        wp.advance_row_unzeroed();
                    }
                    continue;
                }

                // Columns 0 and 1: general edge-safe path.
                for x in 0..2u32 {
                    let nb = Neighbours::gather(current, x, y);
                    let weighted = if needs_weighted {
                        wp.predict(&header.wp_header, &nb.into(), x)
                    } else {
                        WeightedPrediction::default()
                    };
                    let cl = match compact.lookup_root(weighted.max_error) {
                        Ok(cl) => cl,
                        Err(start) => {
                            let props = properties.compute_with_prev_prop9(
                                earlier,
                                x,
                                y,
                                &nb,
                                weighted.max_error,
                                prev_prop9,
                                prev_needed,
                            );
                            match compact.traverse_from(start, props) {
                                Some(cl) => cl,
                                None => CompactLeaf {
                                    leaf: *tree.traverse(props)?,
                                    cluster: 0,
                                },
                            }
                        }
                    };
                    let diff = decode_residual_fast(reader, entropy, cl, has_clusters)?;
                    let value = weighted::narrow_to_i32(
                        diff.wrapping_add(nb.predict(cl.leaf.predictor, weighted.prediction)),
                    );
                    current.set(x, y, value);
                    if needs_weighted {
                        wp.update(x, &weighted, value);
                    }
                    prev_prop9 = nb.w + nb.n - nb.nw;
                }

                // Interior columns `2..(width - 2)`: direct row slices, rolling
                // neighbours in registers, interior weighted predictor, masked
                // stack properties, 8-byte compact tree.
                let mut prev_rows: [(&[i32], &[i32]); 4] = [(&[], &[]); 4];
                let mut prev_rows_ok = true;
                for (slot, &j) in prev_rows
                    .iter_mut()
                    .zip(properties.previous_channels().iter().take(prev_needed))
                {
                    if let Some(other) = earlier.get(j) {
                        let pa = other.row(y - 1);
                        let pc = other.row(y);
                        if pa.len() < width || pc.len() < width {
                            prev_rows_ok = false;
                        }
                        *slot = (pa, pc);
                    } else {
                        prev_rows_ok = false;
                    }
                }

                let mut props_buf = [0i32; 32];
                props_buf[0] = channel_index;
                props_buf[1] = stream_index;
                props_buf[2] = weighted::narrow_to_i32(i64::from(y));

                let Some((Some(above2), Some(above1), curr)) = current.row_window_3_mut(y) else {
                    return Err(malformed!("H.3: interior row {y} vanished during decoding"));
                };
                if above2.len() < width
                    || above1.len() < width
                    || curr.len() < width
                    || !prev_rows_ok
                {
                    return Err(malformed!(
                        "H.3: interior row slice shorter than channel width"
                    ));
                }
                #[expect(
                    clippy::indexing_slicing,
                    reason = "width >= 5 and above2/above1/curr/prev_rows lengths were verified >= width above"
                )]
                {
                    let mut ww = i64::from(curr[0]);
                    let mut w = i64::from(curr[1]);
                    let mut nw = i64::from(above1[1]);
                    let mut n = i64::from(above1[2]);
                    let mut ne = i64::from(above1[3]);

                    for x in 2..(width - 2) {
                        let nn = i64::from(above2[x]);
                        let nee = i64::from(above1[x + 2]);
                        let nb = Neighbours {
                            w,
                            n,
                            nw,
                            ne,
                            nn,
                            nee,
                            ww,
                        };
                        let weighted = if needs_weighted {
                            wp.predict_interior(
                                &header.wp_header,
                                wp_tables.as_ref(),
                                &nb.into(),
                                x,
                            )
                        } else {
                            WeightedPrediction::default()
                        };
                        let cl = match compact.lookup_root(weighted.max_error) {
                            Ok(cl) => cl,
                            Err(start) => {
                                // Only fill the static properties this channel's
                                // pruned tree can actually test.
                                if (static_mask & (1 << 3)) != 0 {
                                    props_buf[3] = weighted::narrow_to_i32(x as i64);
                                }
                                if (static_mask & (1 << 4)) != 0 {
                                    props_buf[4] = weighted::narrow_to_i32(n.abs());
                                }
                                if (static_mask & (1 << 5)) != 0 {
                                    props_buf[5] = weighted::narrow_to_i32(w.abs());
                                }
                                if (static_mask & (1 << 6)) != 0 {
                                    props_buf[6] = weighted::narrow_to_i32(n);
                                }
                                if (static_mask & (1 << 7)) != 0 {
                                    props_buf[7] = weighted::narrow_to_i32(w);
                                }
                                if (static_mask & (1 << 8)) != 0 {
                                    props_buf[8] = weighted::narrow_to_i32(w - prev_prop9);
                                }
                                if (static_mask & (1 << 9)) != 0 {
                                    props_buf[9] = weighted::narrow_to_i32(w + n - nw);
                                }
                                if (static_mask & (1 << 10)) != 0 {
                                    props_buf[10] = weighted::narrow_to_i32(w - nw);
                                }
                                if (static_mask & (1 << 11)) != 0 {
                                    props_buf[11] = weighted::narrow_to_i32(nw - n);
                                }
                                if (static_mask & (1 << 12)) != 0 {
                                    props_buf[12] = weighted::narrow_to_i32(n - ne);
                                }
                                if (static_mask & (1 << 13)) != 0 {
                                    props_buf[13] = weighted::narrow_to_i32(n - nn);
                                }
                                if (static_mask & (1 << 14)) != 0 {
                                    props_buf[14] = weighted::narrow_to_i32(w - ww);
                                }
                                if (static_mask & (1 << 15)) != 0 {
                                    props_buf[15] = weighted.max_error;
                                }
                                for (p_idx, &(p_above, p_curr)) in
                                    prev_rows.iter().enumerate().take(prev_needed)
                                {
                                    let nibble = (prev_mask >> (p_idx * 4)) & 0xF;
                                    if nibble == 0 {
                                        continue;
                                    }
                                    let base = 16 + p_idx * 4;
                                    let rc = i64::from(p_curr[x]);
                                    if (nibble & 1) != 0 {
                                        props_buf[base] = weighted::narrow_to_i32(rc.abs());
                                    }
                                    if (nibble & 2) != 0 {
                                        props_buf[base + 1] = p_curr[x];
                                    }
                                    if (nibble & 0xC) != 0 {
                                        let rw = i64::from(p_curr[x - 1]);
                                        let rn = i64::from(p_above[x]);
                                        let rnw = i64::from(p_above[x - 1]);
                                        let rg = Neighbours::gradient(rw, rn, rnw);
                                        let diff_g = rc - rg;
                                        if (nibble & 4) != 0 {
                                            props_buf[base + 2] =
                                                weighted::narrow_to_i32(diff_g.abs());
                                        }
                                        if (nibble & 8) != 0 {
                                            props_buf[base + 3] = weighted::narrow_to_i32(diff_g);
                                        }
                                    }
                                }
                                compact.traverse_from_fixed32(start, &props_buf)
                            }
                        };
                        let diff = decode_residual_fast(reader, entropy, cl, has_clusters)?;
                        let value = weighted::narrow_to_i32(
                            diff.wrapping_add(nb.predict(cl.leaf.predictor, weighted.prediction)),
                        );
                        curr[x] = value;
                        if needs_weighted {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "x < width <= u32::MAX"
                            )]
                            wp.update(x as u32, &weighted, value);
                        }
                        prev_prop9 = w + n - nw;
                        ww = w;
                        w = i64::from(value);
                        nw = n;
                        n = ne;
                        ne = nee;
                    }
                }

                // Last 2 columns: general edge-safe path.
                for x in (spec.width - 2)..spec.width {
                    let nb = Neighbours::gather(current, x, y);
                    let weighted = if needs_weighted {
                        wp.predict(&header.wp_header, &nb.into(), x)
                    } else {
                        WeightedPrediction::default()
                    };
                    let cl = match compact.lookup_root(weighted.max_error) {
                        Ok(cl) => cl,
                        Err(start) => {
                            let props = properties.compute_with_prev_prop9(
                                earlier,
                                x,
                                y,
                                &nb,
                                weighted.max_error,
                                prev_prop9,
                                prev_needed,
                            );
                            match compact.traverse_from(start, props) {
                                Some(cl) => cl,
                                None => CompactLeaf {
                                    leaf: *tree.traverse(props)?,
                                    cluster: 0,
                                },
                            }
                        }
                    };
                    let diff = decode_residual_fast(reader, entropy, cl, has_clusters)?;
                    let value = weighted::narrow_to_i32(
                        diff.wrapping_add(nb.predict(cl.leaf.predictor, weighted.prediction)),
                    );
                    current.set(x, y, value);
                    if needs_weighted {
                        wp.update(x, &weighted, value);
                    }
                    prev_prop9 = nb.w + nb.n - nb.nw;
                }
                if needs_weighted {
                    wp.advance_row_unzeroed();
                }
            }
            continue;
        }

        // General fallback for oversized trees that did not fit `CompactTree`.
        for y in 0..spec.height {
            let mut prev_prop9 = 0i64;
            for x in 0..spec.width {
                let nb = Neighbours::gather(current, x, y);
                let weighted = if usage.weighted {
                    wp.predict(&header.wp_header, &nb.into(), x)
                } else {
                    WeightedPrediction::default()
                };
                let props = properties.compute_with_prev_prop9(
                    earlier,
                    x,
                    y,
                    &nb,
                    weighted.max_error,
                    prev_prop9,
                    properties.previous_channels().len(),
                );
                let leaf = *tree.traverse(props)?;
                let diff = decode_residual_entropy(reader, entropy, leaf)?;
                let value = weighted::narrow_to_i32(
                    diff.wrapping_add(nb.predict(leaf.predictor, weighted.prediction)),
                );
                current.set(x, y, value);
                if usage.weighted {
                    wp.update(x, &weighted, value);
                }
                prev_prop9 = nb.w + nb.n - nb.nw;
            }
            if usage.weighted {
                wp.advance_row_unzeroed();
            }
        }
    }
    Ok(limit)
}

#[inline(always)]
fn decode_residual_fast(
    reader: &mut BitReader<'_>,
    entropy: &mut ModEntropy<'_, '_>,
    cl: CompactLeaf,
    has_clusters: bool,
) -> Result<i64> {
    let raw = entropy.read_uint_for_leaf(reader, cl, has_clusters)?;
    let s = i64::from(unpack_signed(raw));
    if cl.leaf.multiplier == 1 && cl.leaf.offset == 0 {
        return Ok(s);
    }
    s.checked_mul(cl.leaf.multiplier)
        .and_then(|v| v.checked_add(i64::from(cl.leaf.offset)))
        .ok_or_else(|| malformed!("H.3: residual * multiplier + offset overflows 64 bits"))
}

#[inline(always)]
fn decode_residual_entropy(
    reader: &mut BitReader<'_>,
    entropy: &mut ModEntropy<'_, '_>,
    leaf: Leaf,
) -> Result<i64> {
    let raw = entropy.read_uint(reader, leaf.ctx)?;
    let s = i64::from(unpack_signed(raw));
    if leaf.multiplier == 1 && leaf.offset == 0 {
        return Ok(s);
    }
    s.checked_mul(leaf.multiplier)
        .and_then(|v| v.checked_add(i64::from(leaf.offset)))
        .ok_or_else(|| malformed!("H.3: residual * multiplier + offset overflows 64 bits"))
}

/// Samples per [`read_fixed_uints`](SymbolDecoder::read_fixed_uints) batch.
///
/// A stack array, so batching costs no heap and no allocation charge.
const RESIDUAL_CHUNK: usize = 512;

/// Whether `leaf` is the plain Gradient the batched path reconstructs:
/// Table H.3 row 5 with `multiplier == 1` and `offset == 0`, so
/// `residual * multiplier + offset` is exactly `UnpackSigned(raw)`.
const fn is_plain_gradient(leaf: Leaf) -> bool {
    matches!(leaf.predictor, Predictor::Gradient) && leaf.multiplier == 1 && leaf.offset == 0
}

/// Reconstructs `residuals.len()` Gradient samples of `row` starting at `x0`.
///
/// `above` is row `y - 1` (absent on the first row), `row` is row `y`, and
/// `(w, nw)` carries `W`/`NW` for the first sample of the chunk from the
/// previous one; they are updated for the next chunk. The walk keeps the H.3
/// edge substitutions exactly:
///
/// * `W` is the previous sample, or `above[x0]` at the left edge, or 0 at the
///   origin.
/// * `N` is `above[x]`, or `W` on the first row.
/// * `NW` is `above[x - 1]`, or `W` at the left edge or on the first row.
///
/// Every sample is `NarrowToI32(gradient + UnpackSigned(raw))`, the same
/// wrapping addition and narrowing as the scalar path.
fn reconstruct_gradient_chunk(
    above: Option<&[i32]>,
    row: &mut [i32],
    x0: usize,
    residuals: &[u32],
    w: &mut i64,
    nw: &mut i64,
) -> Result<()> {
    let end = x0
        .checked_add(residuals.len())
        .ok_or_else(|| malformed!("H.3: gradient chunk index overflows"))?;
    let Some(dest) = row.get_mut(x0..end) else {
        return Err(malformed!(
            "H.3: gradient chunk {x0}..{end} is past the row"
        ));
    };
    let mut source = above.and_then(|a| a.get(x0..end)).map(<[i32]>::iter);
    for (slot, &raw) in dest.iter_mut().zip(residuals) {
        let n = match source.as_mut().and_then(|it| it.next()) {
            Some(&v) => i64::from(v),
            None => *w,
        };
        let predicted = Neighbours::gradient(*w, n, *nw);
        let value = weighted::narrow_to_i32(predicted.wrapping_add(i64::from(unpack_signed(raw))));
        *slot = value;
        // For the next sample NW is above[x] (which is W on the first row),
        // and W is the sample just written.
        *nw = n;
        *w = i64::from(value);
    }
    Ok(())
}

/// Decodes one channel whose MA tree is a single leaf (H.3).
///
/// `wp` is the H.5 state the caller already allocated and charged. When the
/// leaf predicts from rows alone this walks the channel row by row, reading
/// neighbours from the two rows it holds rather than gathering seven
/// coordinates per sample; the self-correcting predictor and `AvgAll` (which
/// reads `NEE` and `NN`, two rows back) keep the general per-sample path.
fn decode_fixed_leaf_channel_with_entropy(
    reader: &mut BitReader<'_>,
    entropy: &mut ModEntropy<'_, '_>,
    header: &ModularHeader,
    wp: &mut WeightedState,
    leaf: Leaf,
    current: &mut Channel,
) -> Result<()> {
    let spec = current.spec();
    // H.5.1 must run for the self-correcting predictor, and a decision on
    // property 15 would need it too, but a single leaf has no decisions.
    let weighted = leaf.predictor == Predictor::SelfCorrecting;

    // The hot case: a plain Gradient leaf, where the residual needs no
    // per-sample multiply/add. The entropy reads are batched into a fixed
    // stack scratch and the row is reconstructed in one pass per chunk.
    if is_plain_gradient(leaf) {
        let mut scratch = [0u32; RESIDUAL_CHUNK];
        let width = spec.width as usize;
        let sample_count = current.samples().len();
        match entropy {
            ModEntropy::Plain(plain) => {
                let mut fixed = plain.fixed_uint_reader(leaf.ctx, sample_count)?;
                for y in 0..spec.height {
                    let Some((above, row)) = current.row_window_mut(y) else {
                        return Err(malformed!("H.3: row {y} vanished during decoding"));
                    };
                    let mut w = above.and_then(|a| a.first()).map_or(0, |&v| i64::from(v));
                    let mut nw = w;
                    let mut x0 = 0usize;
                    while x0 < width {
                        let len = (width - x0).min(RESIDUAL_CHUNK);
                        let Some(chunk) = scratch.get_mut(..len) else {
                            return Err(malformed!(
                                "H.3: residual chunk {len} exceeds the scratch"
                            ));
                        };
                        fixed.read(reader, chunk)?;
                        reconstruct_gradient_chunk(above, row, x0, chunk, &mut w, &mut nw)?;
                        x0 += len;
                    }
                }
            }
            ModEntropy::General(decoder) => {
                let mut fixed = decoder.fixed_uint_reader(leaf.ctx, sample_count)?;
                for y in 0..spec.height {
                    let Some((above, row)) = current.row_window_mut(y) else {
                        return Err(malformed!("H.3: row {y} vanished during decoding"));
                    };
                    let mut w = above.and_then(|a| a.first()).map_or(0, |&v| i64::from(v));
                    let mut nw = w;
                    let mut x0 = 0usize;
                    while x0 < width {
                        let len = (width - x0).min(RESIDUAL_CHUNK);
                        let Some(chunk) = scratch.get_mut(..len) else {
                            return Err(malformed!(
                                "H.3: residual chunk {len} exceeds the scratch"
                            ));
                        };
                        fixed.read(reader, chunk)?;
                        reconstruct_gradient_chunk(above, row, x0, chunk, &mut w, &mut nw)?;
                        x0 += len;
                    }
                }
            }
        }
        return Ok(());
    }

    if !weighted && leaf.predictor.supports_rows() {
        for y in 0..spec.height {
            let Some((above, row)) = current.row_window_mut(y) else {
                return Err(malformed!("H.3: row {y} vanished during decoding"));
            };
            for x in 0..spec.width {
                let predicted = predict_from_rows(leaf.predictor, above, row, x as usize)
                    .ok_or_else(|| malformed!("H.3: predictor is not row-local"))?;
                let value = weighted::narrow_to_i32(
                    decode_residual_entropy(reader, entropy, leaf)?.wrapping_add(predicted),
                );
                if let Some(slot) = row.get_mut(x as usize) {
                    *slot = value;
                }
            }
        }
        return Ok(());
    }

    // Self-correcting (H.5) or AvgAll: both need the full H.3 neighbourhood.
    for y in 0..spec.height {
        for x in 0..spec.width {
            let nb = Neighbours::gather(current, x, y);
            let weighted_prediction = if weighted {
                wp.predict(&header.wp_header, &nb.into(), x)
            } else {
                WeightedPrediction::default()
            };
            let value = weighted::narrow_to_i32(
                decode_residual_entropy(reader, entropy, leaf)?
                    .wrapping_add(nb.predict(leaf.predictor, weighted_prediction.prediction)),
            );
            current.set(x, y, value);
            if weighted {
                wp.update(x, &weighted_prediction, value);
            }
        }
        if weighted {
            wp.advance_row_unzeroed();
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    reason = "hand-written spec vectors read better with direct indexing; a panic \
              in a test is a failing test"
)]
mod tests {
    use super::*;

    #[test]
    fn unpack_signed_is_the_zigzag_of_clause_4_2() {
        // The exact table: even u maps to u/2, odd u to -(u+1)/2.
        let expected = [
            (0u32, 0i32),
            (1, -1),
            (2, 1),
            (3, -2),
            (4, 2),
            (5, -3),
            (6, 3),
            (7, -4),
            (8, 4),
            (9, -5),
            (10, 5),
        ];
        for (u, v) in expected {
            assert_eq!(unpack_signed(u), v, "UnpackSigned({u})");
        }
    }

    #[test]
    fn unpack_signed_is_a_bijection_onto_i32_at_the_extremes() {
        // u32::MAX is odd: -(2^32 - 1 + 1) / 2 = -2^31 = i32::MIN.
        assert_eq!(unpack_signed(u32::MAX), i32::MIN);
        // u32::MAX - 1 is even: (2^32 - 2) / 2 = 2^31 - 1 = i32::MAX.
        assert_eq!(unpack_signed(u32::MAX - 1), i32::MAX);
    }

    #[test]
    fn unpack_signed_round_trips_against_the_forward_mapping() {
        // The inverse packing is `v >= 0 ? 2v : -2v - 1`.
        for v in [-70000i32, -3, -1, 0, 1, 2, 65535, i32::MAX] {
            let u = if v >= 0 {
                (v as i64 * 2) as u32
            } else {
                (-(v as i64) * 2 - 1) as u32
            };
            assert_eq!(unpack_signed(u), v, "round trip for {v}");
        }
    }

    #[test]
    fn an_empty_channel_list_consumes_no_bits() {
        let data = [0xFFu8; 4];
        let mut reader = BitReader::new(&data);
        let image = decode_sub_bitstream(
            &mut reader,
            &[],
            &ModularOptions::default(),
            TreeSource::Local,
            &Limits::relaxed(),
        )
        .expect("H.1: N == 0 means no action");
        assert!(image.channels().is_empty());
        assert_eq!(reader.total_bits_read(), 0);
    }

    #[test]
    fn options_carry_the_annex_m_level_bounds() {
        assert_eq!(ModularOptions::level5().max_transforms, 8);
        assert_eq!(ModularOptions::level5().max_channels, 256);
        assert_eq!(ModularOptions::level5().tree_limits.max_depth, 64);
        assert_eq!(ModularOptions::level10().max_transforms, 512);
        assert_eq!(ModularOptions::level10().max_channels, 1 << 16);
    }

    /// The scalar per-sample reference for a plain Gradient leaf: gather the
    /// H.3 neighbours and predict, exactly as the general path does.
    fn scalar_gradient(channel: &Channel, x: u32, y: u32, raw: u32) -> i32 {
        let predicted = Neighbours::gather(channel, x, y).predict(Predictor::Gradient, 0);
        weighted::narrow_to_i32(predicted.wrapping_add(i64::from(unpack_signed(raw))))
    }

    #[test]
    fn gradient_chunks_match_the_scalar_gather_across_chunk_boundaries() {
        // Widths on both sides of RESIDUAL_CHUNK, a 1-wide channel where every
        // neighbour falls back, and several rows so the first-row rules and
        // the left edge both run.
        for (w, h) in [
            (1u32, 1u32),
            (3, 4),
            (RESIDUAL_CHUNK as u32, 2),
            (RESIDUAL_CHUNK as u32 + 1, 2),
            (RESIDUAL_CHUNK as u32 * 2 + 7, 3),
        ] {
            let samples: Vec<i32> = (0..w * h)
                .map(|v| i32::try_from(v).expect("small") * 5 - 1000)
                .collect();
            let mut channel =
                Channel::from_samples(ChannelSpec::new(w, h), samples).expect("shape");
            let mut reference = channel.clone();

            for y in 0..h {
                // Residuals that zig-zag through the signed range, including
                // both u32 extremes (i32::MIN and i32::MAX after unpacking).
                let residuals: Vec<u32> = (0..w)
                    .map(|x| match x % 4 {
                        0 => u32::MAX,
                        1 => u32::MAX - 1,
                        2 => x.wrapping_mul(2_654_435_761).wrapping_add(y),
                        _ => 0,
                    })
                    .collect();

                {
                    let (above, row) = channel.row_window_mut(y).expect("row exists");
                    let mut w_prev = above.and_then(|a| a.first()).map_or(0, |&v| i64::from(v));
                    let mut nw_prev = w_prev;
                    let mut x0 = 0usize;
                    for chunk in residuals.chunks(RESIDUAL_CHUNK) {
                        reconstruct_gradient_chunk(
                            above,
                            row,
                            x0,
                            chunk,
                            &mut w_prev,
                            &mut nw_prev,
                        )
                        .expect("chunk fits the row");
                        x0 += chunk.len();
                    }
                }

                for (x, &raw) in residuals.iter().enumerate() {
                    let x = u32::try_from(x).expect("fits");
                    let value = scalar_gradient(&reference, x, y, raw);
                    reference.set(x, y, value);
                }
                assert_eq!(channel.row(y), reference.row(y), "{w}x{h} row {y}");
            }
        }
    }

    #[test]
    fn gradient_chunk_rejects_a_chunk_past_the_row() {
        let mut c = Channel::from_samples(ChannelSpec::new(2, 1), vec![0, 0]).expect("2x1");
        let (above, row) = c.row_window_mut(0).expect("row");
        let (mut w, mut nw) = (0i64, 0i64);
        let err = reconstruct_gradient_chunk(above, row, 1, &[0, 0, 0], &mut w, &mut nw)
            .expect_err("3 samples from column 1 do not fit a 2-wide row");
        assert!(err.to_string().contains("H.3"));
    }

    #[test]
    fn plain_gradient_is_only_multiplier_one_offset_zero() {
        let leaf = |multiplier, offset| Leaf {
            ctx: 0,
            predictor: Predictor::Gradient,
            offset,
            multiplier,
        };
        assert!(is_plain_gradient(leaf(1, 0)));
        assert!(!is_plain_gradient(leaf(2, 0)));
        assert!(!is_plain_gradient(leaf(1, 1)));
        assert!(!is_plain_gradient(Leaf {
            predictor: Predictor::Zero,
            ..leaf(1, 0)
        }));
    }
}
