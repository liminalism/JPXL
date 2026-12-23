//! JPEG XL encoder — the lossless modular subset.
//!
//! `docs/PLAN.md` slices 7.5 and 10. This crate produces one shape of file:
//!
//! * a **naked codestream**, or a minimal `jxlc` container behind
//!   [`EncodeOptions::container`];
//! * **greyscale or RGB**, 1..=16-bit integer samples, non-XYB, no extra
//!   channels;
//! * one **`kRegularFrame`**, `is_last`, no crop, no blending, no animation;
//! * **modular** encoding, one pass, one group grid;
//! * greyscale: no transform or optional **palette**; RGB: **`kRCT`** or
//!   exact-colour **palette** (mutually exclusive in wave 1);
//! * learned MA tree + ANS residuals + LZ77 when cheaper;
//! * **restoration filters explicitly disabled**, so the decoded samples are
//!   the encoded samples.
//!
//! Everything outside that is [`EncodeError::Unsupported`] rather than a guess.
//!
//! # What this is for
//!
//! Slice 19 densifies this path (ANS residuals + predictor selection). The
//! acceptance criteria remain: `jpxl-decode` reproduces the input samples
//! exactly, then `djxl` does, then `jxl-oxide` does.
//!
//! # Peer, not a layer
//!
//! Per `AGENTS.md` this crate is a peer of `jpxl-decode` over the neutral
//! `jpxl-bitstream` and `jpxl-core`. It does not depend on the decoder: an
//! encoder bug that the paired decoder happens to accept would prove nothing,
//! so the write side of every clause is derived from the same spec tables
//! rather than from the read side's code. `jpxl-decode` appears only as a
//! `dev-dependency`, in the tests that check the two agree.
//!
//! # Example
//!
//! ```
//! use jpxl_encode::{GreyImage, encode_grey8};
//!
//! let image = GreyImage::new(4, 3, vec![0u8; 12])?;
//! let jxl = encode_grey8(&image)?;
//! assert_eq!(&jxl[..2], &[0xFF, 0x0A], "a naked codestream signature");
//! # Ok::<(), jpxl_encode::EncodeError>(())
//! ```

//! # The policy boundary (slice 11)
//!
//! From slice 11 this crate is the **normative lowering and emission** half of
//! a one-way split (`docs/PLAN.md`, `docs/Encoder-plan1.md`): it defines what a
//! plan is, checks that a plan is structurally legal, and turns a legal plan
//! into bits. It does not search. The search half — block tiling, adaptive
//! quantization, chroma-from-luma, entropy clustering, rate control — is
//! `jpxl-encode-policy`, which depends on this crate and is never depended on
//! by it.
//!
//! * [`vardct`] holds the VarDCT plan IR, its validator and its writer gate.
//! * [`lossless`] holds the modular track's plan, whose (three-line) policy
//!   half moves to `jpxl-encode-policy` in slice 19.

pub mod container;
pub mod entropy;
pub mod error;
pub mod frame;
pub mod headers;
pub mod jpeg_recompress;
pub mod lossless;
pub mod modular;
pub mod resources;
pub mod section;
pub mod vardct;

use jpxl_bitstream::BitWriter;

use frame::Geometry;
use headers::ColourShape;
use lossless::ValidatedLosslessPlan;
use modular::{ModularSource, Plane};
use section::SectionStore;

pub use error::{EncodeError, Result};
pub use headers::ColourSpace;
pub use jpeg_recompress::recompress_jpeg;
pub use lossless::Effort;
pub use resources::{EncodeExecutor, EncodeResources, ParallelAxis};

/// The largest bit depth this encoder writes (18181-1 D.7 carries more; the
/// modular residual range and the CLI's Netpbm I/O both stop at 16).
pub const MAX_BITS_PER_SAMPLE: u32 = 16;

/// An integer image: one plane for greyscale, three for RGB.
///
/// Validated on construction, so an existing `Image` always has nonzero
/// dimensions, a supported channel count and bit depth, and exactly
/// `width * height` samples per plane, each inside `[0, 2^bits)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    width: u32,
    height: u32,
    bits_per_sample: u32,
    planes: Vec<Plane>,
}

impl Image {
    /// Wraps planar `planes` as a `width` x `height` image.
    ///
    /// # Errors
    ///
    /// [`EncodeError::ValueOutOfRange`] for a zero dimension, an unsupported
    /// bit depth or a sample outside `[0, 2^bits)`,
    /// [`EncodeError::Unsupported`] for a channel count other than 1 or 3, and
    /// [`EncodeError::SampleCountMismatch`] for a wrong-length plane.
    pub fn new(width: u32, height: u32, bits_per_sample: u32, planes: Vec<Plane>) -> Result<Self> {
        for (what, value) in [("width", width), ("height", height)] {
            if value == 0 {
                return Err(EncodeError::ValueOutOfRange { what, value: 0 });
            }
        }
        if bits_per_sample == 0 || bits_per_sample > MAX_BITS_PER_SAMPLE {
            return Err(EncodeError::ValueOutOfRange {
                what: "bits_per_sample",
                value: i64::from(bits_per_sample),
            });
        }
        if planes.len() != 1 && planes.len() != 3 && planes.len() != 4 {
            return Err(EncodeError::unsupported(
                "a channel count other than 1 (grey), 3 (RGB), or 4 (RGBA)",
                "G.1.3",
            ));
        }

        let expected = u64::from(width) * u64::from(height);
        let max = i32::try_from((1u64 << bits_per_sample) - 1).unwrap_or(i32::MAX);
        for plane in &planes {
            let found = u64::try_from(plane.len()).unwrap_or(u64::MAX);
            if found != expected {
                return Err(EncodeError::SampleCountMismatch { expected, found });
            }
            if let Some(&bad) = plane.iter().find(|&&s| s < 0 || s > max) {
                return Err(EncodeError::ValueOutOfRange {
                    what: "sample",
                    value: i64::from(bad),
                });
            }
        }

        Ok(Self {
            width,
            height,
            bits_per_sample,
            planes,
        })
    }

    /// Wraps interleaved samples (the Netpbm layout) as an image.
    ///
    /// # Errors
    ///
    /// As [`Image::new`].
    pub fn from_interleaved<S: Copy + Into<i32>>(
        width: u32,
        height: u32,
        channels: usize,
        bits_per_sample: u32,
        samples: &[S],
    ) -> Result<Self> {
        if channels == 0 {
            return Err(EncodeError::unsupported(
                "a channel count other than 1 (grey) or 3 (RGB)",
                "G.1.3",
            ));
        }
        let expected = u64::from(width) * u64::from(height) * channels as u64;
        let found = u64::try_from(samples.len()).unwrap_or(u64::MAX);
        if found != expected {
            return Err(EncodeError::SampleCountMismatch { expected, found });
        }
        let per_plane = samples.len() / channels;
        let planes: Vec<Plane> = (0..channels)
            .map(|c| {
                (0..per_plane)
                    .map(|i| samples.get(i * channels + c).map_or(0, |&s| s.into()))
                    .collect()
            })
            .collect();
        Self::new(width, height, bits_per_sample, planes)
    }

    /// Image width in samples.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Image height in samples.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Bits per sample.
    #[must_use]
    pub const fn bits_per_sample(&self) -> u32 {
        self.bits_per_sample
    }

    /// Number of colour channels: 1 or 3.
    #[must_use]
    pub fn num_channels(&self) -> usize {
        self.planes.len()
    }

    /// The planes, in G.1.3 channel order.
    #[must_use]
    pub fn planes(&self) -> &[Plane] {
        &self.planes
    }

    /// The colour shape written into `ImageMetadata`.
    fn shape(&self) -> ColourShape {
        if self.planes.len() == 1 {
            ColourShape::Grey
        } else {
            ColourShape::Rgb
        }
    }
}

/// Encoder knobs. Every one of them is an encoder-side choice the standard
/// leaves free; none of them changes what a conforming decoder reconstructs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncodeOptions {
    /// Wrap the codestream in a Part 2 container instead of emitting it naked.
    pub container: bool,
    /// Force a `group_size_shift` (18181-1 F.2, `group_dim = 128 << shift`)
    /// instead of [`frame::DEFAULT_GROUP_SIZE_SHIFT`].
    pub group_size_shift: Option<u32>,
    /// Split the codestream across `jxlp` boxes (18181-2 9.10) of at most this
    /// many payload bytes each, instead of one `jxlc` box.
    ///
    /// Implies [`EncodeOptions::container`]: a fragmented codestream has
    /// nowhere to live outside a container.
    pub jxlp_fragment_size: Option<usize>,
    /// Resource policy for coarse section parallelism (Opt-P).
    ///
    /// Default is [`EncodeResources::auto`] (group axis + host parallelism)
    /// when the `parallel` feature is on. Under Contract A the codestream must
    /// not depend on [`EncodeResources::threads`].
    pub resources: EncodeResources,
    /// Lossless-modular search effort (speed/size dial): [`Effort::ADAPTIVE`]
    /// (the default) or fixed levels `1..=9`.
    ///
    /// [`Effort::DEFAULT`] is [`Effort::ADAPTIVE`], which uses cheap content
    /// signals to choose exact/delta palette coding on sparse UI/diagram frames
    /// and single-pass RCT + Weighted/Gradient coding on continuous-tone
    /// frames. Explicit levels `1..=9` select fixed search budgets (`Effort::MIN`
    /// is level 1; level 7 is the full search density anchor). Every level is
    /// exact-lossless, so this changes only the byte count and the encode time,
    /// never the decoded pixels.
    pub effort: Effort,
    /// The colour space the caller's samples are in, signalled declaratively
    /// in the image header (18181-1 E.2). Default: sRGB, the Table E.1
    /// `all_default` bundle.
    ///
    /// The Modular path stores samples untouched, so this changes only how a
    /// colour-managed viewer interprets them — never the decoded values.
    pub colour_space: headers::ColourSpace,
    /// Measurement escape hatch: override individual levers of the search
    /// budget [`EncodeOptions::effort`] would have selected.
    ///
    /// This exists so the effort ladder's *constants* can be swept and chosen
    /// from evidence (`jpxl bench modular --modular-max-depth/--modular-sample-budget`)
    /// instead of guessed. It is deliberately not a quality dial: `None` — the
    /// default — is the shipped behaviour, and nothing in the encoder sets it.
    /// Like [`EncodeOptions::effort`], every setting stays exact-lossless, so
    /// this can change the byte count and the encode time but never the
    /// decoded pixels.
    pub modular_search_overrides: ModularSearchOverrides,
    /// Optional near-lossless per-channel `L_inf` error bound (`0` = exact
    /// lossless default; `> 0` quantizes Modular residuals in closed-loop DPCM
    /// so every reconstructed sample lies within `±modular_max_error`).
    pub modular_max_error: u32,
    /// When encoding 4-channel RGBA, marks the `kAlpha` extra channel as
    /// premultiplied (`alpha_associated = true` in Table D.8).
    pub premultiplied_alpha: bool,
    /// Internal fast path for palette-reduced text/UI Modular candidates: try
    /// exact/delta palette planning first and return immediately when a palette
    /// fits, skipping 3-plane RCT/MA-tree/squeeze search and redundant exact
    /// pricing.
    #[doc(hidden)]
    pub palette_fast: bool,
}

/// Per-lever overrides of the [`Effort`]-selected modular search budget.
///
/// Each `Some` replaces one lever; each `None` keeps what the effort chose.
/// See [`EncodeOptions::modular_search_overrides`] for why this exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModularSearchOverrides {
    /// Cap on MA-tree depth (root = 0).
    pub max_tree_depth: Option<u32>,
    /// Cap on MA-tree leaves / residual contexts.
    pub max_tree_leaves: Option<usize>,
    /// Target samples the cheap ranker may score per candidate, summed across
    /// planes. `u64::MAX` means unbounded.
    pub cheap_sample_budget: Option<u64>,
    /// Frame sample count above which the tree search collapses to one split.
    /// `u64::MAX` retires the collapse.
    pub deep_search_sample_cap: Option<u64>,
}

impl ModularSearchOverrides {
    /// Whether any lever is overridden.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.max_tree_depth.is_none()
            && self.max_tree_leaves.is_none()
            && self.cheap_sample_budget.is_none()
            && self.deep_search_sample_cap.is_none()
    }
}

/// An 8-bit greyscale image in raster order.
///
/// A thin convenience wrapper over [`Image`]; the general path is
/// [`Image::new`] plus [`encode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreyImage {
    inner: Image,
}

impl GreyImage {
    /// Wraps `samples` as a `width` x `height` greyscale image.
    ///
    /// # Errors
    ///
    /// As [`Image::new`].
    pub fn new(width: u32, height: u32, samples: Vec<u8>) -> Result<Self> {
        let plane: Plane = samples.iter().map(|&s| i32::from(s)).collect();
        Ok(Self {
            inner: Image::new(width, height, 8, vec![plane])?,
        })
    }

    /// Image width in samples.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Image height in samples.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.inner.height()
    }

    /// The samples, in raster order.
    #[must_use]
    pub fn samples(&self) -> Vec<u8> {
        self.inner
            .planes
            .first()
            .map(|p| p.iter().map(|&s| u8::try_from(s).unwrap_or(0)).collect())
            .unwrap_or_default()
    }

    /// The general image this wraps.
    #[must_use]
    pub const fn as_image(&self) -> &Image {
        &self.inner
    }
}

/// Encodes an 8-bit greyscale image losslessly as a naked JPEG XL codestream.
///
/// # Errors
///
/// Any error from the layers below.
pub fn encode_grey8(image: &GreyImage) -> Result<Vec<u8>> {
    encode(image.as_image(), &EncodeOptions::default())
}

/// Encodes `image` losslessly.
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] if a residual or a section is outside the
/// range its field can carry, and any error from the layers below.
pub fn encode(image: &Image, options: &EncodeOptions) -> Result<Vec<u8>> {
    let codestream = encode_codestream(image, options)?;
    wrap_codestream_for_options(codestream, image.bits_per_sample(), options)
}

/// Encodes an owned [`Image`] losslessly, releasing its sample planes as soon
/// as planning/emission no longer needs them (avoiding redundant full-frame
/// plane clones on high-megapixel inputs).
///
/// Bit-identical to [`encode`].
///
/// # Errors
///
/// As [`encode`].
pub fn encode_owned(image: Image, options: &EncodeOptions) -> Result<Vec<u8>> {
    let bps = image.bits_per_sample();
    let codestream = encode_codestream_owned(image, options)?;
    wrap_codestream_for_options(codestream, bps, options)
}

fn wrap_codestream_for_options(
    codestream: Vec<u8>,
    bits_per_sample: u32,
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    if !options.container && options.jxlp_fragment_size.is_none() {
        return Ok(codestream);
    }
    // 18181-2 9.3 with Annex M of Part 1: `modular_16bit_buffers` is false
    // for a >14-bit Modular image, which level 5 does not permit.
    let level = if bits_per_sample > headers::MAX_16BIT_BUFFER_BPS {
        container::EXTENDED_LEVEL
    } else {
        container::DEFAULT_LEVEL
    };
    Ok(match options.jxlp_fragment_size {
        Some(size) => container::wrap_fragmented(&codestream, level, size),
        None => container::wrap(&codestream, level),
    })
}

#[derive(Clone, Copy)]
struct ImageHeaderMeta {
    width: u32,
    height: u32,
    bits_per_sample: u32,
    num_channels: usize,
    shape: ColourShape,
}

impl ImageHeaderMeta {
    fn from_image(image: &Image) -> Self {
        Self {
            width: image.width(),
            height: image.height(),
            bits_per_sample: image.bits_per_sample(),
            num_channels: image.num_channels(),
            shape: image.shape(),
        }
    }
}

/// Encodes the naked codestream, whatever [`EncodeOptions::container`] says.
///
/// Two steps, in this order and no other: **choose a plan**, then **emit it**.
/// The choosing is [`lossless::plan_for`] (policy, slice 19); the emitting is
/// [`encode_codestream_with_plan`], which decides nothing.
fn encode_codestream(image: &Image, options: &EncodeOptions) -> Result<Vec<u8>> {
    // Plan over *source* samples without cloning unless RCT must transform them.
    let source_planes = image.planes();
    let want_rct = source_planes.len() >= 3;
    let want_store = options.modular_max_error == 0;
    let (plan, cached_store) = lossless::plan_for_with_store(
        image.width(),
        image.height(),
        source_planes,
        want_rct,
        options,
        want_store,
    )?;

    if let Some(store) = cached_store {
        return encode_codestream_from_store(image, &plan, store, options);
    }

    if let Some(rct_type) = plan.rct_type() {
        let mut transformed = source_planes.to_vec();
        modular::apply_rct_type(&mut transformed, rct_type)?;
        encode_codestream_with_plan_options(image, &transformed, &plan, options)
    } else {
        encode_codestream_with_plan_options(image, source_planes, &plan, options)
    }
}

/// Cheap O(1)-sampled flatness probe (~4096 strided pixels, < 0.03 ms): returns
/// true when >= 45% of sampled pixels match their west neighbor across all
/// channels (flat UI, text, synthetic gradients) or on 4-channel RGBA when the
/// alpha channel alone has >= 50% flat horizontal runs, signalling that LZ77
/// earns its cost on Branch B of `Effort::ADAPTIVE`.
fn has_flat_horizontal_runs(planes: &[Plane], width: u32) -> bool {
    let w = width as usize;
    let Some(first) = planes.first() else {
        return false;
    };
    let n = first.len();
    if w < 2 || n < 2 {
        return false;
    }
    let step = (n / 4096).max(1);
    let mut tot = 0usize;
    let mut same_all = 0usize;
    let mut same_alpha = 0usize;
    let alpha = (planes.len() == 4).then(|| planes.get(3).map_or(&[][..], Vec::as_slice));
    let mut i = 1usize;
    while i < n {
        if !i.is_multiple_of(w) {
            tot += 1;
            if planes.iter().all(|p| p.get(i) == p.get(i - 1)) {
                same_all += 1;
            }
            if let Some(a) = alpha
                && a.get(i) == a.get(i - 1)
            {
                same_alpha += 1;
            }
        }
        i = i.saturating_add(step);
    }
    if tot == 0 {
        return false;
    }
    same_all * 20 >= tot * 9 || (alpha.is_some() && same_alpha * 2 >= tot)
}

fn encode_codestream_owned(image: Image, options: &EncodeOptions) -> Result<Vec<u8>> {
    let meta = ImageHeaderMeta::from_image(&image);
    let mut planes = image.planes;
    let want_rct = planes.len() >= 3;
    let want_store = options.modular_max_error == 0;
    let (plan, cached_store) = lossless::plan_for_with_store(
        meta.width,
        meta.height,
        &planes,
        want_rct,
        options,
        want_store,
    )?;

    let geometry = Geometry::new(meta.width, meta.height, plan.plan().group_size_shift)?;
    if let Some(store) = cached_store {
        drop(planes);
        return encode_codestream_from_meta(meta, &geometry, store, options);
    }

    let rct_type = plan.rct_type();
    let plan_ref = plan.plan();
    if rct_type.is_some() && planes.len() < 3 {
        return Err(EncodeError::unsupported(
            "an RCT lossless plan on fewer than three channels",
            "H.6.3",
        ));
    }
    if let Some(ref palette) = plan_ref.palette
        && (palette.width != meta.width || palette.height != meta.height)
    {
        return Err(EncodeError::SampleCountMismatch {
            expected: u64::from(meta.width) * u64::from(meta.height),
            found: u64::from(palette.width) * u64::from(palette.height),
        });
    }

    let allow_lossy = options.modular_max_error > 0;
    let adaptive = options.effort.is_adaptive() && !allow_lossy;
    let fast_lz77_fixed = !options.effort.is_adaptive()
        && options.effort.level() <= 3
        && (!options.palette_fast || options.effort.level() <= 2);
    let skip_global_palette =
        options.palette_fast && !options.effort.is_adaptive() && options.effort.level() <= 2;

    let source = if let Some(ref palette) = plan_ref.palette {
        // Palette already owns `meta` + `index`; release full source planes now.
        drop(planes);
        ModularSource::from_palette(palette.clone(), plan_ref.tree.clone(), true)
            .with_fast_lz77(if adaptive { false } else { fast_lz77_fixed })
            .with_skip_global_store(skip_global_palette)
            .with_global_only_store(adaptive)
    } else if plan_ref.squeeze {
        if let Some(rt) = rct_type {
            modular::apply_rct_type(&mut planes, rt)?;
        }
        let src = ModularSource::with_default_squeeze_rct(
            meta.width,
            meta.height,
            &planes,
            rct_type,
            plan_ref.tree.clone(),
            true,
        )?
        .with_allow_lossy(allow_lossy)
        .with_fast_lz77(fast_lz77_fixed);
        drop(planes);
        src
    } else {
        let adaptive_flat = adaptive && has_flat_horizontal_runs(&planes, meta.width);
        let frame_pixels = u64::from(meta.width).saturating_mul(u64::from(meta.height));
        let local_only_photo = adaptive
            && ((!adaptive_flat && frame_pixels >= 400_000)
                || (adaptive_flat
                    && frame_pixels >= 800_000
                    && (meta.num_channels == 1 || frame_pixels >= 1_200_000)));
        let adaptive_fast_lz =
            adaptive_flat && (meta.num_channels == 4 || frame_pixels >= 1_200_000);
        if let Some(rt) = rct_type {
            modular::apply_rct_type(&mut planes, rt)?;
        }
        // Convert planes one at a time into `Arc<[i32]>` so peak overhead is
        // at most one channel rather than a full second multi-channel copy.
        let mut shared = Vec::with_capacity(planes.len());
        for p in planes {
            let arc = std::sync::Arc::<[i32]>::from(p.as_slice());
            drop(p);
            shared.push(arc);
        }
        ModularSource::direct_shared_with_rct(
            meta.width,
            meta.height,
            &shared,
            rct_type,
            plan_ref.tree.clone(),
            if adaptive { adaptive_flat } else { true },
        )
        .with_allow_lossy(allow_lossy)
        .with_fast_lz77(if adaptive {
            adaptive_fast_lz
        } else {
            fast_lz77_fixed
        })
        .with_skip_global_store(local_only_photo)
        .with_global_only_store(adaptive && !local_only_photo)
    };

    let store = build_sections(&source, &geometry, options.resources)?;
    drop(source);
    encode_codestream_from_meta(meta, &geometry, store, options)
}

/// Emits the codestream a validated plan describes.
///
/// `planes` are the already-transformed planes the plan was chosen for.
///
/// # Errors
///
/// [`EncodeError::ValueOutOfRange`] if a residual or a section is outside the
/// range its field can carry, and any error from the layers below.
pub fn encode_codestream_with_plan(
    image: &Image,
    planes: &[Plane],
    plan: &ValidatedLosslessPlan,
) -> Result<Vec<u8>> {
    encode_codestream_with_plan_resources(
        image,
        planes,
        plan,
        EncodeResources::serial(),
        ColourSpace::Srgb,
    )
}

/// As [`encode_codestream_with_plan`], with an explicit resource policy and
/// an explicit declarative colour space.
///
/// # Errors
///
/// As [`encode_codestream_with_plan`].
pub fn encode_codestream_with_plan_resources(
    image: &Image,
    planes: &[Plane],
    plan: &ValidatedLosslessPlan,
    resources: EncodeResources,
    colour_space: ColourSpace,
) -> Result<Vec<u8>> {
    let opts = EncodeOptions {
        resources,
        colour_space,
        ..EncodeOptions::default()
    };
    encode_codestream_with_plan_options(image, planes, plan, &opts)
}

/// Encodes `image` + `planes` under `plan` and explicit [`EncodeOptions`]
/// (including `modular_max_error` and `premultiplied_alpha`).
pub fn encode_codestream_with_plan_options(
    image: &Image,
    planes: &[Plane],
    plan: &ValidatedLosslessPlan,
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    let (width, height) = (image.width(), image.height());
    let rct_type = plan.rct_type();
    let plan = plan.plan();
    if rct_type.is_some() && planes.len() < 3 {
        return Err(EncodeError::unsupported(
            "an RCT lossless plan on fewer than three channels",
            "H.6.3",
        ));
    }
    if let Some(ref palette) = plan.palette
        && (palette.width != width || palette.height != height)
    {
        return Err(EncodeError::SampleCountMismatch {
            expected: u64::from(width) * u64::from(height),
            found: u64::from(palette.width) * u64::from(palette.height),
        });
    }
    let geometry = Geometry::new(width, height, plan.group_size_shift)?;
    let allow_lossy = options.modular_max_error > 0;
    let adaptive = options.effort.is_adaptive() && !allow_lossy;
    let fast_lz77_fixed = !options.effort.is_adaptive()
        && options.effort.level() <= 3
        && (!options.palette_fast || options.effort.level() <= 2);
    let skip_global_palette =
        options.palette_fast && !options.effort.is_adaptive() && options.effort.level() <= 2;

    let source = if let Some(ref palette) = plan.palette {
        ModularSource::from_palette(palette.clone(), plan.tree.clone(), true)
            .with_fast_lz77(if adaptive { false } else { fast_lz77_fixed })
            .with_skip_global_store(skip_global_palette)
            .with_global_only_store(adaptive)
    } else if plan.squeeze {
        ModularSource::with_default_squeeze_rct(
            width,
            height,
            planes,
            rct_type,
            plan.tree.clone(),
            true,
        )?
        .with_allow_lossy(allow_lossy)
        .with_fast_lz77(fast_lz77_fixed)
    } else {
        let adaptive_flat = adaptive && has_flat_horizontal_runs(planes, width);
        let frame_pixels = u64::from(width).saturating_mul(u64::from(height));
        let local_only_photo = adaptive
            && ((!adaptive_flat && frame_pixels >= 400_000)
                || (adaptive_flat
                    && frame_pixels >= 800_000
                    && (planes.len() == 1 || frame_pixels >= 1_200_000)));
        let adaptive_fast_lz = adaptive_flat && (planes.len() == 4 || frame_pixels >= 1_200_000);
        ModularSource::direct_with_rct(
            width,
            height,
            planes,
            rct_type,
            plan.tree.clone(),
            if adaptive { adaptive_flat } else { true },
        )
        .with_allow_lossy(allow_lossy)
        .with_fast_lz77(if adaptive {
            adaptive_fast_lz
        } else {
            fast_lz77_fixed
        })
        .with_skip_global_store(local_only_photo)
        .with_global_only_store(adaptive && !local_only_photo)
    };

    let store = build_sections(&source, &geometry, options.resources)?;
    drop(source);
    encode_codestream_from_store_geometry(image, &geometry, store, options)
}

fn encode_codestream_from_store(
    image: &Image,
    plan: &ValidatedLosslessPlan,
    store: SectionStore,
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    let geometry = Geometry::new(image.width(), image.height(), plan.plan().group_size_shift)?;
    encode_codestream_from_store_geometry(image, &geometry, store, options)
}

fn encode_codestream_from_store_geometry(
    image: &Image,
    geometry: &Geometry,
    store: SectionStore,
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    encode_codestream_from_meta(ImageHeaderMeta::from_image(image), geometry, store, options)
}

fn encode_codestream_from_meta(
    meta: ImageHeaderMeta,
    geometry: &Geometry,
    store: SectionStore,
    options: &EncodeOptions,
) -> Result<Vec<u8>> {
    let (width, height) = (meta.width, meta.height);
    let extra_meta: Vec<headers::ExtraChannelMeta> = if meta.num_channels == 4 {
        vec![headers::ExtraChannelMeta {
            bits_per_sample: meta.bits_per_sample,
            alpha_associated: options.premultiplied_alpha,
        }]
    } else {
        Vec::new()
    };

    let mut w = BitWriter::new();
    headers::write_signature(&mut w)?;
    headers::write_size_header(&mut w, width, height)?;
    headers::write_metadata_with_extra(
        &mut w,
        meta.shape,
        meta.bits_per_sample,
        options.colour_space,
        &extra_meta,
    )?;

    // F.1: every frame starts on a byte boundary.
    w.zero_pad_to_byte();
    frame::write_frame_header_with_extra(&mut w, geometry.group_size_shift(), extra_meta.len())?;
    store.write(&mut w)?;

    Ok(w.into_bytes())
}

/// Encodes every section of the frame into a [`SectionStore`], in TOC order.
///
/// Multi-section frames collect section residuals **once** and build both the
/// local-tree candidate and (when competitive) the G.1.3 global-tree candidate
/// from those cached residual streams, keeping the smaller payload while
/// preserving Contract A thread-count bit-identity.
fn build_sections(
    source: &ModularSource,
    geometry: &Geometry,
    resources: EncodeResources,
) -> Result<SectionStore> {
    modular::build_best_sections(source, geometry, resources)
}

#[cfg(test)]
mod tests {
    use super::*;
    use modular::{MaTree, Predictor};

    /// Opt-P Contract A: multi-section modular encode is byte-identical at
    /// serial, fixed-N, and host-auto worker budgets.
    #[test]
    fn multi_section_modular_is_byte_identical_across_thread_counts() {
        let width = 300u32;
        let height = 200u32;
        let plane: Plane = (0..height)
            .flat_map(|y| (0..width).map(move |x| ((x + 3 * y) % 200) as i32))
            .collect();
        let image = Image::new(width, height, 8, vec![plane]).expect("image");
        let base = EncodeOptions {
            group_size_shift: Some(0), // group_dim 128 → multi-section
            ..EncodeOptions::default()
        };
        let mut serial = base;
        serial.resources = EncodeResources::serial();
        let mut parallel = base;
        parallel.resources = EncodeResources::groups(4);
        let auto = base; // default resources = auto

        let a = encode(&image, &serial).expect("serial");
        let b = encode(&image, &parallel).expect("parallel");
        let c = encode(&image, &auto).expect("auto");
        assert_eq!(
            a, b,
            "Contract A: 1-thread and 4-thread modular multi-section must match"
        );
        assert_eq!(
            a, c,
            "Contract A: EncodeResources::auto must match serial emission"
        );
    }

    #[test]
    fn rejects_degenerate_images() {
        assert!(matches!(
            GreyImage::new(0, 4, Vec::new()),
            Err(EncodeError::ValueOutOfRange { .. })
        ));
        assert!(matches!(
            GreyImage::new(4, 4, vec![0; 15]),
            Err(EncodeError::SampleCountMismatch { .. })
        ));
        assert!(matches!(
            Image::new(4, 4, 8, vec![vec![0; 16], vec![0; 16]]),
            Err(EncodeError::Unsupported { .. })
        ));
        assert!(matches!(
            Image::new(4, 4, 8, vec![vec![256; 16]]),
            Err(EncodeError::ValueOutOfRange { .. })
        ));
        assert!(matches!(
            Image::new(4, 4, 17, vec![vec![0; 16]]),
            Err(EncodeError::ValueOutOfRange { .. })
        ));
    }

    #[test]
    fn output_starts_with_the_naked_codestream_signature() {
        let image = GreyImage::new(2, 2, vec![1, 2, 3, 4]).expect("valid image");
        let bytes = encode_grey8(&image).expect("encodes");
        assert_eq!(bytes.get(..2), Some(&[0xFFu8, 0x0A][..]));
    }

    #[test]
    fn a_container_output_starts_with_the_signature_box() {
        let image = GreyImage::new(2, 2, vec![1, 2, 3, 4]).expect("valid image");
        let options = EncodeOptions {
            container: true,
            ..EncodeOptions::default()
        };
        let bytes = encode(image.as_image(), &options).expect("encodes");
        assert_eq!(bytes.get(..4), Some(&[0x00u8, 0x00, 0x00, 0x0C][..]));
        assert_eq!(bytes.get(4..8), Some(&b"JXL "[..]));
    }

    #[test]
    fn interleaving_and_planar_construction_agree() {
        let interleaved: Vec<u16> = (0..24u16).collect();
        let image = Image::from_interleaved(4, 2, 3, 8, &interleaved).expect("valid");
        assert_eq!(image.num_channels(), 3);
        assert_eq!(image.planes().first().map(Vec::len), Some(8));
        assert_eq!(
            image.planes().first().map(|p| p.as_slice()),
            Some(&[0i32, 3, 6, 9, 12, 15, 18, 21][..])
        );
        assert_eq!(
            image.planes().get(2).map(|p| p.as_slice()),
            Some(&[2i32, 5, 8, 11, 14, 17, 20, 23][..])
        );
    }

    #[test]
    fn a_multi_group_image_produces_the_section_count_f31_requires() {
        let planes = vec![vec![0i32; 600 * 520]];
        let image = Image::new(600, 520, 8, planes).expect("valid");
        let geometry = Geometry::new(600, 520, 2).expect("valid");
        let source = ModularSource::direct(
            600,
            520,
            image.planes(),
            false,
            MaTree::single_leaf(Predictor::Gradient),
            true,
        );
        let store =
            build_sections(&source, &geometry, EncodeResources::serial()).expect("sections");
        assert_eq!(store.len() as u64, geometry.num_sections());
        assert_eq!(store.len(), 2 + 1 + 4);
    }
}
