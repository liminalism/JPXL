//! The unified symbol decoder.
//!
//! ISO/IEC 18181-1 C.2.1 (opening a distribution bundle) and C.3.1/C.3.3
//! (reading integers from it). This is the facade the rest of the decoder
//! uses: open a [`SymbolDecoder`] over a [`BitReader`], then pull integers
//! with [`SymbolDecoder::read_uint`].
//!
//! The two coding modes — canonical prefix codes and ANS — differ only in how
//! a token is produced. Everything above that (hybrid-uint reconstruction,
//! LZ77, context clustering) is shared, so [`SymbolDecoder::read_uint`] is
//! written once.
//!
//! Every path here is **bit-exact** (see `docs/PLAN.md`).

use jpxl_bitstream::BitReader;
use jpxl_core::limits::AllocGuard;

use crate::ans::{AnsDistribution, AnsState, PROBABILITY_TOTAL, PackedAliasEntry};
use crate::dist::{ClusterMap, MAX_NESTING_DEPTH, NESTED_LZ77_REJECTS_ENABLED, read_cluster_map};
use crate::error::{Result, malformed};
use crate::hybrid::HybridUintConfig;
use crate::lz77::{Lz77Params, Lz77Window, resolve_distance};
use crate::prefix::{PrefixCode, read_prefix_code};

/// Largest alphabet a prefix-coded distribution may declare (18181-1 C.2.1).
const MAX_PREFIX_ALPHABET: u32 = 1 << 15;

/// `log_alphabet_size` for prefix-coded streams (18181-1 C.2.1).
const PREFIX_LOG_ALPHABET_SIZE: u32 = 15;

/// `log_alphabet_size` used for the LZ77 length configuration (18181-1 C.2.1).
const LZ_LENGTH_LOG_ALPHABET_SIZE: u32 = 8;

/// Smallest run that repays building a [`FixedAnsTable`]: the table costs one
/// 4096-iteration setup, so it is only worth it for long fixed-context runs.
const FIXED_TABLE_MIN_SYMBOLS: usize = 32_768;

/// A direct expansion of the 12-bit alias mapping: `(symbol, frequency,
/// offset)` for every slot, so a decode is one indexed load.
///
/// This is exactly what [`AnsDistribution::alias_mapping`] plus
/// [`AnsDistribution::probability`] compute per slot, precomputed. It is kept
/// private to [`FixedUintReader`]: it is an optimization detail, not API.
///
/// 4096 entries of three `u16`s is 24 KiB, which is why it lives on the stack
/// of the reader and is only built for long runs.
#[derive(Clone, Copy)]
struct FixedAnsTable {
    entries: [(u16, u16, u16); PROBABILITY_TOTAL as usize],
}

impl FixedAnsTable {
    /// Expands `dist` over all 4096 slots.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if the
    /// distribution's mapping is inconsistent, or if any field does not fit in
    /// the 12-bit space the compact table stores.
    #[cfg(test)]
    fn new(dist: &AnsDistribution) -> Result<Self> {
        let mut entries = [(0u16, 0u16, 0u16); PROBABILITY_TOTAL as usize];
        for (x, entry) in entries.iter_mut().enumerate() {
            let x = u32::try_from(x).unwrap_or(u32::MAX);
            let (symbol, offset, probability) = dist.slot(x)?;
            *entry = (
                u16::try_from(symbol)
                    .map_err(|_| malformed!("C.2.6: alias symbol {symbol} out of range"))?,
                u16::try_from(probability)
                    .map_err(|_| malformed!("C.2.6: alias frequency {probability} out of range"))?,
                u16::try_from(offset)
                    .map_err(|_| malformed!("C.2.6: alias offset {offset} out of range"))?,
            );
        }
        Ok(Self { entries })
    }

    fn from_arena_slice(
        cluster_entries: &[PackedAliasEntry],
        log_bucket_size: u32,
        bucket_mask: u32,
    ) -> Result<Self> {
        let mut entries = [(0u16, 0u16, 0u16); PROBABILITY_TOTAL as usize];
        for (x, entry) in entries.iter_mut().enumerate() {
            let x = u32::try_from(x).unwrap_or(u32::MAX);
            let (symbol, offset, probability) = AnsDistribution::slot_from_packed(
                cluster_entries,
                log_bucket_size,
                bucket_mask,
                x,
            )?;
            *entry = (
                u16::try_from(symbol)
                    .map_err(|_| malformed!("C.2.6: alias symbol {symbol} out of range"))?,
                u16::try_from(probability)
                    .map_err(|_| malformed!("C.2.6: alias frequency {probability} out of range"))?,
                u16::try_from(offset)
                    .map_err(|_| malformed!("C.2.6: alias offset {offset} out of range"))?,
            );
        }
        Ok(Self { entries })
    }

    /// `(symbol, frequency, offset)` for `index`, returning `(0, 0, 0)` when
    /// out of range.
    #[cfg(test)]
    #[inline(always)]
    fn get(&self, index: u32) -> (u16, u16, u16) {
        self.entries
            .get(index as usize)
            .copied()
            .unwrap_or((0, 0, 0))
    }

    /// `(symbol, frequency, offset)` for a 12-bit slot (`index & 0xFFF`),
    /// avoiding a bounds check on the hot path.
    #[inline(always)]
    fn get_masked(&self, index: u32) -> (u16, u16, u16) {
        #[expect(
            clippy::indexing_slicing,
            reason = "index & 0xFFF is strictly in 0..4096 == self.entries.len()"
        )]
        self.entries[(index & 0xFFF) as usize]
    }
}

/// Reads a long run of values from one fixed context, optionally through a
/// precomputed direct ANS table (18181-1 C.3.2, C.3.3).
///
/// Created by [`SymbolDecoder::fixed_uint_reader`], which decides whether the
/// table is worth building. The reader holds the decoder mutably for its
/// whole lifetime, so the table can never disagree with the distribution it
/// came from. It owns no heap memory; the table, when present, is a fixed
/// 24 KiB array on the stack.
pub struct FixedUintReader<'a> {
    decoder: &'a mut SymbolDecoder,
    ctx: usize,
    table: Option<FixedAnsTable>,
}

impl FixedUintReader<'_> {
    /// Fills `out` with the values that repeated
    /// [`SymbolDecoder::read_uint`] calls for this reader's context would
    /// return, consuming the same bits.
    ///
    /// With a direct table the loop is just a table index, the C.3.2 state
    /// update and the hybrid-uint reconstruction; otherwise this delegates
    /// to [`SymbolDecoder::read_fixed_uints`].
    ///
    /// # Errors
    ///
    /// As [`SymbolDecoder::read_fixed_uints`]: a malformed stream, a state
    /// update that leaves the 32-bit range, or a bitstream error at end of
    /// input.
    pub fn read(&mut self, reader: &mut BitReader<'_>, out: &mut [u32]) -> Result<()> {
        let Some(table) = &self.table else {
            return self.decoder.read_fixed_uints(reader, self.ctx, out);
        };
        // The table is only built for ANS bundles, but a future change could
        // relax that, so the non-ANS case still falls back rather than
        // panicking.
        let ClusterCodes::Ans { state, .. } = &mut self.decoder.codes else {
            return self.decoder.read_fixed_uints(reader, self.ctx, out);
        };
        let config = *self
            .decoder
            .configs
            .get(self.ctx)
            .ok_or_else(|| malformed!("C.2.1: cluster {} has no configuration", self.ctx))?;
        for slot in out.iter_mut() {
            let (symbol, frequency, offset) = table.get_masked(state.raw());
            state.advance_bounded(u32::from(frequency), u32::from(offset), reader)?;
            *slot = config.read_uint(reader, u32::from(symbol))?;
        }
        Ok(())
    }
}

/// The per-cluster entropy codes of a stream.
#[derive(Debug, Clone)]
enum ClusterCodes {
    /// Canonical prefix codes, one per cluster (18181-1 C.2.4).
    Prefix(Vec<PrefixCode>),
    /// ANS distributions flattened into one power-of-two-padded contiguous
    /// `PackedAliasEntry` arena (`1 << log_alphabet_size` entries per cluster),
    /// plus the shared rANS state.
    Ans {
        log_alphabet_size: u32,
        log_bucket_size: u32,
        bucket_mask: u32,
        arena: Vec<PackedAliasEntry>,
        state: AnsState,
    },
}

/// A decoder for one entropy-coded stream (18181-1 Annex C).
///
/// Holds everything C.1 lists as entropy decoder state except the bit reader
/// itself, which the caller owns and passes to each read so that raw bits and
/// entropy-coded symbols interleave in the one stream, as C.3.1 requires.
#[derive(Debug, Clone)]
pub struct SymbolDecoder {
    lz77: Lz77Params,
    /// Context reserved for LZ77 distances; valid only when `lz77.enabled`.
    lz_dist_ctx: usize,
    lz_len_conf: HybridUintConfig,
    clusters: ClusterMap,
    /// Hybrid-uint configuration per cluster, power-of-two padded for
    /// zero-bounds-check masked lookup (`config_mask = configs.len() - 1`).
    configs: Vec<HybridUintConfig>,
    config_mask: usize,
    codes: ClusterCodes,
    /// Present only when `lz77.enabled`, as the C.1 note permits.
    window: Option<Lz77Window>,
    dist_multiplier: u32,
}

impl SymbolDecoder {
    /// Opens a distribution bundle (18181-1 C.2.1).
    ///
    /// `num_dist` is the number of pre-clustered contexts, supplied by the
    /// referencing clause. All allocations derived from the stream are metered
    /// through `guard` before they are made.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) for a
    /// stream that violates Annex C, or a limit error if the bundle would
    /// allocate more than the guard permits.
    pub fn open(
        reader: &mut BitReader<'_>,
        num_dist: usize,
        guard: &mut AllocGuard,
    ) -> Result<Self> {
        Self::open_nested(reader, num_dist, 0, false, true, guard)
    }

    /// Opens a bundle's *distributions* without starting an entropy-coded
    /// stream (18181-1 C.2 without the final step of C.3.2).
    ///
    /// 18181-1 H.2 separates the two: a modular sub-bitstream reads "a MA tree
    /// and corresponding clustered distributions as described in H.4.2", and
    /// only afterwards "starts an entropy-coded stream (C.1)". When the tree is
    /// global (G.1.3) those two moments are far apart — the distributions are
    /// read in `LfGlobal` before the `ModularHeader`, and the stream starts
    /// after it — so the ANS seed of C.3.2 cannot be read with the histograms.
    /// This opens the histograms; [`restart`](Self::restart) reads the seed.
    ///
    /// A prefix-coded bundle has no per-stream state, so for it this is
    /// identical to [`open`](Self::open) and `restart` is a no-op. That is why
    /// a prefix-coded fixture cannot tell the two readings apart.
    ///
    /// # Errors
    ///
    /// As [`open`](Self::open).
    pub fn open_deferred(
        reader: &mut BitReader<'_>,
        num_dist: usize,
        guard: &mut AllocGuard,
    ) -> Result<Self> {
        Self::open_nested(reader, num_dist, 0, false, false, guard)
    }

    /// Opens a bundle at a given recursion depth.
    ///
    /// `forbid_lz77` carries the C.2.2 rule for a nested decode whose parent
    /// had `num_dist == 2`; see the ambiguity note on that clause in the crate
    /// documentation.
    pub(crate) fn open_nested(
        reader: &mut BitReader<'_>,
        num_dist: usize,
        depth: u32,
        forbid_lz77: bool,
        seed_state: bool,
        guard: &mut AllocGuard,
    ) -> Result<Self> {
        if depth > MAX_NESTING_DEPTH {
            return Err(malformed!(
                "C.2.1: distribution decoding nested deeper than {MAX_NESTING_DEPTH} levels"
            ));
        }

        let mut lz77 = Lz77Params::read(reader)?;
        if forbid_lz77 && lz77.enabled {
            if NESTED_LZ77_REJECTS_ENABLED {
                return Err(malformed!(
                    "C.2.2: the nested distribution decoder of a two-context stream must not \
                     enable LZ77"
                ));
            }
            // Override reading: the bits are already consumed (`min_symbol`,
            // `min_length`), the flag is just not honoured.
            lz77.enabled = false;
        }

        // C.2.1: enabling LZ77 appends one context for the distance symbols.
        let mut num_dist = num_dist;
        let mut lz_dist_ctx = 0;
        let mut lz_len_conf = HybridUintConfig::default();
        if lz77.enabled {
            lz_dist_ctx = num_dist;
            num_dist = num_dist
                .checked_add(1)
                .ok_or_else(|| malformed!("C.2.1: context count overflows"))?;
            lz_len_conf = HybridUintConfig::read(reader, LZ_LENGTH_LOG_ALPHABET_SIZE)?;
        }

        let clusters = read_cluster_map(reader, num_dist, depth, guard)?;
        let num_clusters = clusters.num_clusters();

        let use_prefix_code = reader.read_bool()?;
        let log_alphabet_size = if use_prefix_code {
            PREFIX_LOG_ALPHABET_SIZE
        } else {
            5 + reader.read_bits(2)?
        };

        guard.charge(num_clusters as u64 * 12)?;
        let configs_padded = num_clusters.max(1).next_power_of_two();
        let mut configs = Vec::with_capacity(configs_padded);
        for _ in 0..num_clusters {
            configs.push(HybridUintConfig::read(reader, log_alphabet_size)?);
        }
        configs.resize(configs_padded, HybridUintConfig::default());
        let config_mask = configs_padded - 1;

        let codes = if use_prefix_code {
            // C.2.1: every alphabet size is read first, then every code.
            let mut counts = Vec::with_capacity(num_clusters);
            for _ in 0..num_clusters {
                let count = if reader.read_bool()? {
                    let n = reader.read_bits(4)?;
                    1 + (1u32 << n) + reader.read_bits(n)?
                } else {
                    1
                };
                if count > MAX_PREFIX_ALPHABET {
                    return Err(malformed!(
                        "C.2.1: alphabet size {count} exceeds the maximum of \
                         {MAX_PREFIX_ALPHABET}"
                    ));
                }
                counts.push(count as usize);
            }
            let mut codes = Vec::with_capacity(num_clusters);
            for count in counts {
                codes.push(read_prefix_code(reader, count, guard)?);
            }
            ClusterCodes::Prefix(codes)
        } else {
            let table_size = 1usize << log_alphabet_size;
            let total_entries = num_clusters.checked_mul(table_size).ok_or_else(|| {
                malformed!("C.2.1: ANS arena size overflows for {num_clusters} clusters")
            })?;
            let padded_entries = total_entries.max(1).next_power_of_two();
            let mut arena = Vec::with_capacity(padded_entries);
            for _ in 0..num_clusters {
                let dist = AnsDistribution::read(reader, log_alphabet_size, guard)?;
                arena.extend_from_slice(dist.entries_slice());
            }
            arena.resize(padded_entries, PackedAliasEntry::default());
            let log_bucket_size = 12 - log_alphabet_size;
            let bucket_mask = (1u32 << log_bucket_size) - 1;
            // C.3.2: the shared state is seeded at the start of the
            // entropy-coded stream proper, which is not always where the
            // histograms are — see `open_deferred`.
            let state = if seed_state {
                AnsState::init(reader)?
            } else {
                AnsState::from_raw(0)
            };
            ClusterCodes::Ans {
                log_alphabet_size,
                log_bucket_size,
                bucket_mask,
                arena,
                state,
            }
        };

        let window = if lz77.enabled {
            Some(Lz77Window::new(guard)?)
        } else {
            None
        };

        Ok(Self {
            lz77,
            lz_dist_ctx,
            lz_len_conf,
            clusters,
            configs,
            config_mask,
            codes,
            window,
            dist_multiplier: 0,
        })
    }

    /// Restarts this bundle as a *new* entropy-coded stream (18181-1 C.1).
    ///
    /// A codestream may signal one distribution bundle and then use it for
    /// several independently-addressable entropy-coded streams: 18181-1 H.2
    /// says a modular sub-bitstream with `use_global_tree` uses "the global MA
    /// tree **and its clustered distributions** as decoded from the
    /// GlobalModular section", and then that the decoder "starts an
    /// entropy-coded stream (C.1)". Everything C.1 lists as *per-stream* state
    /// — the ANS state and the LZ77 window and its counters — is re-initialized
    /// here; everything it lists as *distribution* state — the cluster map,
    /// the hybrid-uint configs, the prefix codes or ANS histograms — is kept.
    ///
    /// For a prefix-coded bundle nothing is read: C.2.4 codes carry no stream
    /// state. For an ANS bundle the 32-bit seed of C.3.2 is read from `reader`.
    ///
    /// Resolved by experiment against `cjxl`-produced streams; see
    /// `JPXL/docs/experiments/` and the slice-7 report. The alternative reading
    /// — that each group re-reads a complete bundle — is selected by
    /// `jpxl_decode::modular::GLOBAL_TREE_SHARES_DISTRIBUTIONS`.
    ///
    /// # Errors
    ///
    /// A bitstream error if fewer than 32 bits remain for an ANS seed.
    pub fn restart(&mut self, reader: &mut BitReader<'_>) -> Result<()> {
        if let ClusterCodes::Ans { state, .. } = &mut self.codes {
            *state = AnsState::init(reader)?;
        }
        if let Some(window) = self.window.as_mut() {
            window.reset();
        }
        Ok(())
    }

    /// Sets the row stride used by the two-dimensional distance shorthand of
    /// C.3.3.
    ///
    /// C.3.3 states that `dist_multiplier` is 0 unless the referencing clause
    /// says otherwise, so this starts at 0 and only clauses that define a
    /// stride call this.
    pub const fn set_dist_multiplier(&mut self, dist_multiplier: u32) {
        self.dist_multiplier = dist_multiplier;
    }

    /// The context-to-cluster mapping of this stream.
    #[must_use]
    pub const fn clusters(&self) -> &ClusterMap {
        &self.clusters
    }

    /// The LZ77 settings this bundle was opened with (Table C.1).
    #[must_use]
    pub const fn lz77(&self) -> Lz77Params {
        self.lz77
    }

    /// Whether this stream uses canonical prefix codes rather than ANS.
    #[must_use]
    pub const fn uses_prefix_code(&self) -> bool {
        matches!(self.codes, ClusterCodes::Prefix(_))
    }

    /// Reads one raw entropy-coded token for `ctx` (18181-1 C.3.1).
    ///
    /// This is the token *before* hybrid-uint reconstruction and before the
    /// LZ77 layer. Most callers want [`read_uint`](Self::read_uint) instead.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if `ctx` is
    /// unknown or the stream is inconsistent.
    pub fn read_token(&mut self, reader: &mut BitReader<'_>, ctx: usize) -> Result<u32> {
        let cluster = self.clusters.cluster_of(ctx)?;
        self.read_token_for_cluster(reader, cluster)
    }

    #[inline]
    fn read_token_for_cluster(
        &mut self,
        reader: &mut BitReader<'_>,
        cluster: usize,
    ) -> Result<u32> {
        match &mut self.codes {
            ClusterCodes::Prefix(codes) => codes
                .get(cluster)
                .ok_or_else(|| malformed!("C.2.1: cluster {cluster} has no prefix code"))?
                .decode(reader),
            ClusterCodes::Ans {
                log_alphabet_size,
                log_bucket_size,
                bucket_mask,
                arena,
                state,
            } => state.decode_from_arena_masked(
                reader,
                arena,
                cluster,
                *log_alphabet_size,
                *log_bucket_size,
                *bucket_mask,
            ),
        }
    }

    /// Whether this decoder uses ANS without LZ77, qualifying for
    /// [`read_ans_uint`](Self::read_ans_uint) and [`plain_ans_stream`](Self::plain_ans_stream).
    #[must_use]
    pub const fn is_plain_ans(&self) -> bool {
        !self.lz77.enabled && matches!(self.codes, ClusterCodes::Ans { .. })
    }

    /// Opens a zero-copy borrowed [`PlainAnsStream`] sharing this bundle's
    /// read-only cluster map, ANS distributions, and hybrid-uint configs
    /// without cloning any tables. Returns `None` if LZ77 or prefix codes are
    /// active.
    #[must_use]
    pub fn plain_ans_stream(&self) -> Option<PlainAnsStream<'_>> {
        if self.lz77.enabled {
            return None;
        }
        let ClusterCodes::Ans {
            log_alphabet_size,
            log_bucket_size,
            bucket_mask,
            arena,
            ..
        } = &self.codes
        else {
            return None;
        };
        Some(PlainAnsStream {
            clusters: self.clusters.as_slice(),
            arena: arena.as_slice(),
            configs: self.configs.as_slice(),
            config_mask: self.config_mask,
            log_alphabet_size: *log_alphabet_size,
            log_bucket_size: *log_bucket_size,
            bucket_mask: *bucket_mask,
            state: AnsState::from_raw(0),
        })
    }

    /// Specialized [`read_uint`](Self::read_uint) for non-LZ77 ANS streams,
    /// skipping LZ77 window checks and prefix-code dispatch. Falls back to
    /// [`read_uint`](Self::read_uint) if LZ77 or prefix codes are active.
    #[inline(always)]
    pub fn read_ans_uint(&mut self, reader: &mut BitReader<'_>, ctx: usize) -> Result<u32> {
        if !self.lz77.enabled
            && let ClusterCodes::Ans {
                log_alphabet_size,
                log_bucket_size,
                bucket_mask,
                arena,
                state,
            } = &mut self.codes
        {
            let cluster = self.clusters.cluster_of(ctx)?;
            let token = state.decode_from_arena_masked(
                reader,
                arena,
                cluster,
                *log_alphabet_size,
                *log_bucket_size,
                *bucket_mask,
            )?;
            if token == 0 {
                return Ok(0);
            }
            #[expect(
                clippy::indexing_slicing,
                reason = "configs.len() is a non-zero power of two and masked by config_mask"
            )]
            let config = &self.configs[cluster & self.config_mask];
            return config.read_uint(reader, token);
        }
        self.read_uint(reader, ctx)
    }

    /// Reads one unsigned integer directly for an already-resolved `cluster`,
    /// skipping `self.clusters.cluster_of(ctx)` on hot paths (including LZ77
    /// streams where [`PlainAnsStream`] is unavailable).
    #[inline(always)]
    pub fn read_uint_for_cluster(
        &mut self,
        reader: &mut BitReader<'_>,
        cluster: usize,
    ) -> Result<u32> {
        if let Some(window) = &mut self.window
            && window.copying()
        {
            return window.next_copied();
        }
        let token = self.read_token_for_cluster(reader, cluster)?;
        if self.lz77.enabled && token >= self.lz77.min_symbol {
            return self.read_lz77_copy(reader, token);
        }
        let value = self
            .configs
            .get(cluster)
            .ok_or_else(|| malformed!("C.2.1: cluster {cluster} has no configuration"))?
            .read_uint(reader, token)?;
        if let Some(window) = &mut self.window {
            window.push(value);
        }
        Ok(value)
    }

    /// Reads one unsigned integer (`DecodeHybridVarLenUint`, 18181-1 C.3.3).
    ///
    /// Resolves an in-progress LZ77 copy if there is one; otherwise decodes a
    /// token, and either starts a copy or reconstructs a value from the
    /// token's hybrid-uint configuration plus raw extra bits.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) for a
    /// stream that violates C.3.3, or a bitstream error at end of input.
    #[inline]
    pub fn read_uint(&mut self, reader: &mut BitReader<'_>, ctx: usize) -> Result<u32> {
        // An outstanding copy takes precedence over reading a new token, and
        // consumes no bits. LZ77 is off for the common case, so the window test
        // is kept to one predictable branch ahead of the entropy decode.
        if let Some(window) = &mut self.window
            && window.copying()
        {
            return window.next_copied();
        }

        let cluster = self.clusters.cluster_of(ctx)?;
        let token = self.read_token_for_cluster(reader, cluster)?;

        if self.lz77.enabled && token >= self.lz77.min_symbol {
            return self.read_lz77_copy(reader, token);
        }

        let value = self
            .configs
            .get(cluster)
            .ok_or_else(|| malformed!("C.2.1: cluster {cluster} has no configuration"))?
            .read_uint(reader, token)?;
        if let Some(window) = &mut self.window {
            window.push(value);
        }
        Ok(value)
    }

    /// Fills `out` with the values that repeated [`read_uint`](Self::read_uint)
    /// calls for `ctx` would return (18181-1 C.3.3).
    ///
    /// This is a throughput-oriented form for the common case of a fixed
    /// context read many times: when the bundle is ANS-coded, LZ77 is disabled
    /// and `out` is non-empty, the cluster, its distribution and its hybrid-uint
    /// configuration are resolved once and the loop does nothing but decode a
    /// token and reconstruct a value. Every other case (prefix codes, any LZ77
    /// stream, an empty `out`) falls back to calling
    /// [`read_uint`](Self::read_uint) once per element, so the decoded values
    /// and the bits consumed are identical either way.
    ///
    /// No memory is allocated.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if `ctx` is
    /// unknown or the stream is inconsistent, or a bitstream error at end of
    /// input.
    pub fn read_fixed_uints(
        &mut self,
        reader: &mut BitReader<'_>,
        ctx: usize,
        out: &mut [u32],
    ) -> Result<()> {
        let fast_path =
            !out.is_empty() && !self.lz77.enabled && matches!(self.codes, ClusterCodes::Ans { .. });
        if fast_path {
            let cluster = self.clusters.cluster_of(ctx)?;
            if let ClusterCodes::Ans {
                log_alphabet_size,
                log_bucket_size,
                bucket_mask,
                arena,
                state,
            } = &mut self.codes
            {
                let config = *self
                    .configs
                    .get(cluster)
                    .ok_or_else(|| malformed!("C.2.1: cluster {cluster} has no configuration"))?;
                for slot in out.iter_mut() {
                    let token = state.decode_from_arena_masked(
                        reader,
                        arena,
                        cluster,
                        *log_alphabet_size,
                        *log_bucket_size,
                        *bucket_mask,
                    )?;
                    *slot = config.read_uint(reader, token)?;
                }
            }
            return Ok(());
        }

        for slot in out.iter_mut() {
            *slot = self.read_uint(reader, ctx)?;
        }
        Ok(())
    }

    /// Prepares a direct-table reader for `count` values from the single
    /// context `ctx` (18181-1 C.3.2, C.3.3).
    ///
    /// For a large run (`count > 32_768`) of a non-LZ77, ANS-coded,
    /// single-context stream this expands the 12-bit alias mapping into a
    /// direct 4096-entry table, so each decoded symbol is one indexed load and
    /// the state update no longer waits on a second dependent lookup. In every
    /// other case no table is built and the returned reader simply delegates to
    /// [`read_fixed_uints`](Self::read_fixed_uints).
    ///
    /// The returned reader borrows this decoder mutably, so the table cannot
    /// outlive, or go stale against, the distribution it was built from. It
    /// owns no heap memory: the table is a fixed-size array on the stack.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if `ctx` is
    /// unknown or its cluster has no distribution or configuration.
    pub fn fixed_uint_reader(&mut self, ctx: usize, count: usize) -> Result<FixedUintReader<'_>> {
        // Validate the context up front, whether or not a table is built, so an
        // unknown `ctx` is rejected rather than deferred to the first read.
        let cluster = self.clusters.cluster_of(ctx)?;
        let mut table = None;
        let eligible =
            count > FIXED_TABLE_MIN_SYMBOLS && !self.lz77.enabled && self.clusters.num_dist() == 1;
        if eligible
            && let ClusterCodes::Ans {
                log_alphabet_size,
                log_bucket_size,
                bucket_mask,
                arena,
                ..
            } = &self.codes
        {
            let table_size = 1usize << *log_alphabet_size;
            let start = cluster.saturating_mul(table_size);
            let cluster_entries = arena
                .get(start..start + table_size)
                .ok_or_else(|| malformed!("C.2.1: cluster {cluster} has no distribution"))?;
            table = Some(FixedAnsTable::from_arena_slice(
                cluster_entries,
                *log_bucket_size,
                *bucket_mask,
            )?);
        }
        Ok(FixedUintReader {
            decoder: self,
            ctx,
            table,
        })
    }

    /// The back-reference arm of C.3.3, kept out of line: it runs only for
    /// streams that use LZ77 and only on tokens that start a copy.
    #[cold]
    fn read_lz77_copy(&mut self, reader: &mut BitReader<'_>, token: u32) -> Result<u32> {
        let length = self
            .lz_len_conf
            .read_uint(reader, token - self.lz77.min_symbol)?
            .checked_add(self.lz77.min_length)
            .ok_or_else(|| malformed!("C.3.3: LZ77 copy length overflows"))?;

        let dist_cluster = self.clusters.cluster_of(self.lz_dist_ctx)?;
        let dist_token = self.read_token_for_cluster(reader, dist_cluster)?;
        let raw_distance = self
            .configs
            .get(dist_cluster)
            .ok_or_else(|| malformed!("C.2.1: cluster {dist_cluster} has no configuration"))?
            .read_uint(reader, dist_token)?;
        let distance = resolve_distance(raw_distance, self.dist_multiplier)?;

        let window = self
            .window
            .as_mut()
            .ok_or_else(|| malformed!("C.3.3: LZ77 is enabled but no window was allocated"))?;
        window.start_copy(length, distance);
        // C.3.3 expresses this as a recursive call. `min_length` is at least 3
        // (Table C.1), so the copy counter is always positive here and the
        // recursion can only take the copy branch above — which is why the
        // clause's choice of argument for that call (`clusters[ctx]` rather
        // than `ctx`) cannot affect the result.
        window.next_copied()
    }

    /// Checks the terminal condition of the stream (18181-1 C.3.2).
    ///
    /// An ANS stream must end with the state at
    /// [`FINAL_ANS_STATE`](crate::ans::FINAL_ANS_STATE). Prefix-coded streams
    /// carry no such marker and always succeed.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if the ANS
    /// state does not match, which means the stream was truncated, corrupted,
    /// or read with the wrong context sequence.
    pub fn finish(&self) -> Result<()> {
        match &self.codes {
            ClusterCodes::Prefix(_) => Ok(()),
            ClusterCodes::Ans { state, .. } => {
                if state.is_final() {
                    Ok(())
                } else {
                    Err(malformed!(
                        "C.3.2: ANS stream ended with state {:#x}, expected {:#x}",
                        state.raw(),
                        crate::ans::FINAL_ANS_STATE
                    ))
                }
            }
        }
    }
}

/// Zero-copy borrowed stream handle for a non-LZ77 ANS [`SymbolDecoder`].
///
/// Shares the immutable cluster map, ANS distributions, and hybrid-uint
/// configurations by slice reference while keeping only the 32-bit
/// [`AnsState`] per stream, eliminating table cloning across worker threads
/// and independent groups.
#[derive(Debug, Clone, Copy)]
pub struct PlainAnsStream<'a> {
    clusters: &'a [u8],
    arena: &'a [PackedAliasEntry],
    configs: &'a [HybridUintConfig],
    config_mask: usize,
    log_alphabet_size: u32,
    log_bucket_size: u32,
    bucket_mask: u32,
    state: AnsState,
}

impl<'a> PlainAnsStream<'a> {
    /// Raw context-to-cluster mapping slice (`clusters[ctx]`).
    #[must_use]
    pub const fn clusters(&self) -> &'a [u8] {
        self.clusters
    }

    /// Seeds a new ANS stream from `reader` (18181-1 C.3.2).
    ///
    /// # Errors
    ///
    /// A bitstream error if fewer than 32 bits remain.
    #[inline]
    pub fn restart(&mut self, reader: &mut BitReader<'_>) -> Result<()> {
        self.state = AnsState::init(reader)?;
        Ok(())
    }

    /// Reads one unsigned integer for pre-clustered context `ctx` (C.3.3).
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if `ctx` or
    /// its cluster is out of range, or a bitstream error at end of input.
    #[inline(always)]
    pub fn read_uint(&mut self, reader: &mut BitReader<'_>, ctx: usize) -> Result<u32> {
        let cluster = usize::from(
            *self
                .clusters
                .get(ctx)
                .ok_or_else(|| malformed!("C.2.2: context {ctx} is outside this stream"))?,
        );
        self.read_uint_for_cluster(reader, cluster)
    }

    /// Reads one unsigned integer directly from an already-resolved `cluster`.
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if `cluster`
    /// is out of range, or a bitstream error at end of input.
    #[inline(always)]
    pub fn read_uint_for_cluster(
        &mut self,
        reader: &mut BitReader<'_>,
        cluster: usize,
    ) -> Result<u32> {
        let token = self.state.decode_from_arena_masked(
            reader,
            self.arena,
            cluster,
            self.log_alphabet_size,
            self.log_bucket_size,
            self.bucket_mask,
        )?;
        // `split = 1 << split_exponent >= 1` for every legal C.2.3 config, so
        // token 0 is always literal 0 without touching `configs[cluster]`.
        if token == 0 {
            return Ok(0);
        }
        #[expect(
            clippy::indexing_slicing,
            reason = "configs.len() is a non-zero power of two and masked by config_mask"
        )]
        let config = &self.configs[cluster & self.config_mask];
        config.read_uint(reader, token)
    }

    /// Verifies that the ANS stream reached [`FINAL_ANS_STATE`] (C.3.2).
    ///
    /// # Errors
    ///
    /// [`EntropyError::Malformed`](crate::EntropyError::Malformed) if the final
    /// state does not match.
    #[inline]
    pub fn finish(&self) -> Result<()> {
        if self.state.is_final() {
            Ok(())
        } else {
            Err(malformed!(
                "C.3.2: ANS stream ended with state {:#x}, expected {:#x}",
                self.state.raw(),
                crate::ans::FINAL_ANS_STATE
            ))
        }
    }

    /// Reads `out.len()` values from one fixed `cluster`, optionally using a
    /// precomputed [`FixedAnsTable`] for long single-context runs.
    #[inline]
    pub fn fixed_uint_reader<'s>(
        &'s mut self,
        ctx: usize,
        count: usize,
    ) -> Result<PlainFixedUintReader<'s, 'a>> {
        let cluster = usize::from(
            *self
                .clusters
                .get(ctx)
                .ok_or_else(|| malformed!("C.2.2: context {ctx} is outside this stream"))?,
        );
        let table_size = 1usize << self.log_alphabet_size;
        let start = cluster.saturating_mul(table_size);
        let cluster_entries = self
            .arena
            .get(start..start + table_size)
            .ok_or_else(|| malformed!("C.2.1: cluster {cluster} has no distribution"))?;
        let config = *self
            .configs
            .get(cluster)
            .ok_or_else(|| malformed!("C.2.1: cluster {cluster} has no configuration"))?;
        let table = if count > FIXED_TABLE_MIN_SYMBOLS && self.clusters.len() == 1 {
            Some(FixedAnsTable::from_arena_slice(
                cluster_entries,
                self.log_bucket_size,
                self.bucket_mask,
            )?)
        } else {
            None
        };
        Ok(PlainFixedUintReader {
            stream: self,
            cluster,
            config,
            table,
        })
    }
}

/// Direct-table fixed-context reader borrowing a [`PlainAnsStream`].
pub struct PlainFixedUintReader<'s, 'a> {
    stream: &'s mut PlainAnsStream<'a>,
    cluster: usize,
    config: HybridUintConfig,
    table: Option<FixedAnsTable>,
}

impl PlainFixedUintReader<'_, '_> {
    /// Fills `out` with values from the fixed context.
    ///
    /// # Errors
    ///
    /// A bitstream error on truncation or an entropy error on malformed state.
    pub fn read(&mut self, reader: &mut BitReader<'_>, out: &mut [u32]) -> Result<()> {
        if let Some(table) = &self.table {
            let state = &mut self.stream.state;
            for slot in out.iter_mut() {
                let (symbol, frequency, offset) = table.get_masked(state.raw());
                state.advance_bounded(u32::from(frequency), u32::from(offset), reader)?;
                *slot = self.config.read_uint(reader, u32::from(symbol))?;
            }
            return Ok(());
        }
        let arena = self.stream.arena;
        let log_alpha = self.stream.log_alphabet_size;
        let log_bucket = self.stream.log_bucket_size;
        let bucket_mask = self.stream.bucket_mask;
        let cluster = self.cluster;
        let state = &mut self.stream.state;
        for slot in out.iter_mut() {
            let token = state.decode_from_arena_masked(
                reader,
                arena,
                cluster,
                log_alpha,
                log_bucket,
                bucket_mask,
            )?;
            *slot = self.config.read_uint(reader, token)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(
    clippy::indexing_slicing,
    reason = "test code indexes fixed-size local arrays; a panic is a failing test"
)]
mod tests {
    use super::*;
    use jpxl_core::limits::Limits;

    /// Regression test for `NESTED_LZ77_REJECTS_ENABLED`: pins the constraint
    /// reading of C.2.2 (see the constant's doc comment in `dist`) — a nested
    /// distribution decoder whose parent had `num_dist == 2` must reject a
    /// stream that sets `lz77.enabled`, rather than silently overriding it.
    ///
    /// Bit layout, in read order:
    ///   b0     = 1   lz77.enabled = true                        (Table C.1)
    ///   b1, b2 = 0   min_symbol selector 0 -> Val(224)
    ///   b3, b4 = 0   min_length selector 0 -> Val(3)
    /// `forbid_lz77 = true` (as `num_dist == 2` in the caller would set it)
    /// must fail right here, regardless of what follows.
    #[test]
    fn nested_lz77_rejects_the_flag_when_forbidden() {
        let mut g = AllocGuard::new(&Limits::relaxed());
        let data = [0b0000_0001u8];
        let mut r = BitReader::new(&data);
        let err = SymbolDecoder::open_nested(&mut r, 1, 1, true, true, &mut g)
            .expect_err("a forbidden nested LZ77 flag must be rejected");
        assert!(
            err.to_string().contains("must not enable"),
            "unexpected error: {err}"
        );
    }

    /// A minimal prefix-coded bundle: one context, no LZ77, one cluster whose
    /// alphabet size is 1, so every symbol is 0 and no code bits exist.
    ///
    /// Bit layout, in read order:
    ///   b0      = 0      lz77.enabled = false                 (Table C.1)
    ///   -                num_dist == 1, so C.2.2 reads nothing
    ///   b1      = 1      use_prefix_code                       (C.2.1)
    ///   b2..b5  = 0      HybridUintConfig split_exponent u(4) = 0
    ///                    (log_alphabet_size 15 -> ceil(log2(16)) = 4 bits;
    ///                     0 != 15, so msb/lsb fields follow)
    ///   b6      = 0      msb_in_token u(ceil(log2(1))) = u(0)  -> no bits
    ///                    lsb_in_token u(0)                     -> no bits
    ///                    (so b6 is already the count flag)
    ///   b6      = 0      count flag false -> alphabet size 1   (C.2.1)
    /// Total: 7 bits. byte = b1 = 2.
    #[test]
    fn opens_a_degenerate_prefix_bundle() {
        let mut g = AllocGuard::new(&Limits::relaxed());
        let data = [0b0000_0010u8];
        let mut r = BitReader::new(&data);
        let mut dec = SymbolDecoder::open(&mut r, 1, &mut g).expect("bundle opens");
        assert!(dec.uses_prefix_code());
        assert_eq!(dec.clusters().num_clusters(), 1);
        assert_eq!(r.total_bits_read(), 7);

        // split_exponent 0 means split = 1, so token 0 is literal and every
        // read yields 0 while consuming nothing.
        for _ in 0..4 {
            assert_eq!(dec.read_uint(&mut r, 0).expect("symbol"), 0);
        }
        assert_eq!(r.total_bits_read(), 7, "a 1-symbol alphabet costs no bits");
        dec.finish().expect("prefix streams have no terminal state");
    }

    #[test]
    fn unknown_contexts_are_rejected() {
        let mut g = AllocGuard::new(&Limits::relaxed());
        let data = [0b0000_0010u8];
        let mut r = BitReader::new(&data);
        let mut dec = SymbolDecoder::open(&mut r, 1, &mut g).expect("bundle opens");
        assert!(dec.read_uint(&mut r, 1).is_err());
    }

    /// `read_fixed_uints` must be indistinguishable from repeated `read_uint`:
    /// same values, same bits consumed, same terminal state. Run over the
    /// prefix-coded bundle above (the fallback path) and over an ANS bundle
    /// with a two-symbol distribution (the fused fast path).
    #[test]
    fn read_fixed_uints_matches_repeated_read_uint() {
        // --- fallback: prefix-coded, so `read_fixed_uints` loops on read_uint.
        let prefix = [0b0000_0010u8];
        let mut g = AllocGuard::new(&Limits::relaxed());
        let dec = SymbolDecoder::open(&mut BitReader::new(&prefix), 1, &mut g).expect("opens");
        let mut dec_one = dec.clone();
        let mut dec_many = dec.clone();
        let mut one = BitReader::new(&prefix);
        let mut many = BitReader::new(&prefix);

        let mut out = [0u32; 0];
        dec_many
            .read_fixed_uints(&mut many, 0, &mut out)
            .expect("empty slice decodes nothing");
        assert_eq!(many.total_bits_read(), one.total_bits_read());

        let values: Vec<u32> = (0..5)
            .map(|_| dec_one.read_uint(&mut one, 0).expect("value"))
            .collect();
        let mut out = [0u32; 5];
        dec_many
            .read_fixed_uints(&mut many, 0, &mut out)
            .expect("values");
        assert_eq!(out.to_vec(), values);
        assert_eq!(many.total_bits_read(), one.total_bits_read());
        assert_eq!(dec_many.finish().is_ok(), dec_one.finish().is_ok());

        // --- fast path: ANS, LZ77 disabled, two symbols of mass 1000 and 3096.
        let mut bits = TestBits::new();
        bits.bit(false); // lz77.enabled
        bits.bit(false); // use_prefix_code
        bits.u(0, 2); // log_alphabet_size = 5
        bits.u(5, 3); // split_exponent = 5 -> split = 32, no msb/lsb fields
        bits.bit(true); // two-symbol shortcut
        bits.bit(true);
        bits.u(0, 1); // U8() = 0
        bits.bit(true);
        bits.u(0, 3);
        bits.u(0, 0); // U8() = 1
        bits.u(1000, 12); // D[0] = 1000, D[1] = 3096
        bits.u(0x0005_0000, 32); // initial ANS state
        let mut data = bits.finish();
        // Padding for renormalization reads, which pull 16 fresh bits each.
        data.extend_from_slice(&[0xA5; 64]);

        let mut g = AllocGuard::new(&Limits::relaxed());
        let dec = SymbolDecoder::open(&mut BitReader::new(&data), 1, &mut g).expect("opens");
        let mut dec_one = dec.clone();
        let mut dec_many = dec.clone();
        let mut one = BitReader::new(&data);
        let mut many = BitReader::new(&data);
        // `open` consumed the header from its own reader; start both streams
        // at the same position by skipping the same prefix bits.
        let header_bits = {
            let mut probe = BitReader::new(&data);
            SymbolDecoder::open(&mut probe, 1, &mut AllocGuard::new(&Limits::relaxed()))
                .expect("opens");
            probe.total_bits_read()
        };
        one.skip_bits(header_bits).expect("header present");
        many.skip_bits(header_bits).expect("header present");

        let values: Vec<u32> = (0..16)
            .map(|_| dec_one.read_uint(&mut one, 0).expect("value"))
            .collect();
        let mut out = [0u32; 16];
        dec_many
            .read_fixed_uints(&mut many, 0, &mut out)
            .expect("values");
        assert_eq!(out.to_vec(), values);
        assert_eq!(many.total_bits_read(), one.total_bits_read());
        assert_eq!(dec_many.finish().is_ok(), dec_one.finish().is_ok());
    }

    /// The direct table must agree with `slot` on **every** one of the 4096
    /// entries, including the single-symbol case where offsets span the whole
    /// probability space and the multi-symbol case where they do not.
    #[test]
    fn fixed_ans_table_matches_slot_over_all_slots() {
        let mut shapes: Vec<Vec<u32>> = Vec::new();
        let mut lumpy = vec![0u32; 32];
        lumpy[0] = 1500;
        lumpy[1] = 1200;
        lumpy[2] = 900;
        lumpy[3] = 496;
        shapes.push(lumpy);
        let mut single = vec![0u32; 32];
        single[7] = PROBABILITY_TOTAL;
        shapes.push(single);

        for probs in shapes {
            let dist = AnsDistribution::from_probabilities(probs, 32, 5).expect("ok");
            let table = FixedAnsTable::new(&dist).expect("table");
            for x in 0..PROBABILITY_TOTAL {
                let (symbol, offset, probability) = dist.slot(x).expect("in range");
                assert_eq!(
                    table.get(x),
                    (
                        u16::try_from(symbol).expect("fits"),
                        u16::try_from(probability).expect("fits"),
                        u16::try_from(offset).expect("fits"),
                    ),
                    "slot {x}"
                );
            }
            // Out-of-range slots read as zero rather than panicking.
            assert_eq!(table.get(PROBABILITY_TOTAL), (0, 0, 0));
        }
    }

    /// The direct-table reader must be indistinguishable from repeated
    /// `read_uint`, and its table must only be built for long, non-LZ,
    /// single-context ANS runs.
    #[test]
    fn fixed_uint_reader_matches_repeated_read_uint() {
        // ANS bundle, one context, LZ77 off, two symbols of mass 1000 and 3096.
        let mut bits = TestBits::new();
        bits.bit(false); // lz77.enabled
        bits.bit(false); // use_prefix_code
        bits.u(0, 2); // log_alphabet_size = 5
        bits.u(5, 3); // split_exponent = 5 -> split = 32
        bits.bit(true); // two-symbol shortcut
        bits.bit(true);
        bits.u(0, 1); // U8() = 0
        bits.bit(true);
        bits.u(0, 3);
        bits.u(0, 0); // U8() = 1
        bits.u(1000, 12); // D[0] = 1000, D[1] = 3096
        bits.u(0x0005_0000, 32); // initial ANS state
        let mut data = bits.finish();
        // Renormalization pulls 16 fresh bits per symbol, so pad generously.
        data.extend_from_slice(&[0xA5; 512]);

        let header_bits = {
            let mut probe = BitReader::new(&data);
            SymbolDecoder::open(&mut probe, 1, &mut AllocGuard::new(&Limits::relaxed()))
                .expect("opens");
            probe.total_bits_read()
        };

        // Short run: no table, pure fallback.
        let mut g = AllocGuard::new(&Limits::relaxed());
        let mut dec = SymbolDecoder::open(&mut BitReader::new(&data), 1, &mut g).expect("opens");
        let mut r = BitReader::new(&data);
        r.skip_bits(header_bits).expect("header");
        let mut reader = dec.fixed_uint_reader(0, 8).expect("reader");
        assert!(
            reader.table.is_none(),
            "short runs must not build the table"
        );
        let mut out = [0u32; 8];
        reader.read(&mut r, &mut out).expect("values");

        // Long run: the table is built, and the values and bits consumed must
        // match the fallback path exactly.
        let count = FIXED_TABLE_MIN_SYMBOLS + 1;

        let mut g = AllocGuard::new(&Limits::relaxed());
        let mut dec = SymbolDecoder::open(&mut BitReader::new(&data), 1, &mut g).expect("opens");
        let mut r_fast = BitReader::new(&data);
        r_fast.skip_bits(header_bits).expect("header");
        let mut reader = dec.fixed_uint_reader(0, count).expect("reader");
        assert!(reader.table.is_some(), "long runs build the table");
        let mut fast = [0u32; 64];
        reader.read(&mut r_fast, &mut fast).expect("values");

        let mut g = AllocGuard::new(&Limits::relaxed());
        let mut dec = SymbolDecoder::open(&mut BitReader::new(&data), 1, &mut g).expect("opens");
        let mut r_slow = BitReader::new(&data);
        r_slow.skip_bits(header_bits).expect("header");
        let mut slow = [0u32; 64];
        dec.read_fixed_uints(&mut r_slow, 0, &mut slow)
            .expect("values");

        assert_eq!(fast, slow);
        assert_eq!(r_fast.total_bits_read(), r_slow.total_bits_read());
    }

    /// An unknown context is rejected when the reader is created, not deferred
    /// to the first read.
    #[test]
    fn fixed_uint_reader_rejects_unknown_contexts() {
        let prefix = [0b0000_0010u8];
        let mut g = AllocGuard::new(&Limits::relaxed());
        let mut dec = SymbolDecoder::open(&mut BitReader::new(&prefix), 1, &mut g).expect("opens");
        assert!(dec.fixed_uint_reader(1, 8).is_err());
        assert!(dec.fixed_uint_reader(0, 8).is_ok());
    }

    struct TestBits {
        bytes: Vec<u8>,
        len: usize,
    }

    impl TestBits {
        const fn new() -> Self {
            Self {
                bytes: Vec::new(),
                len: 0,
            }
        }

        fn bit(&mut self, value: bool) {
            let byte = self.len / 8;
            if byte >= self.bytes.len() {
                self.bytes.push(0);
            }
            if value {
                self.bytes[byte] |= 1 << (self.len % 8);
            }
            self.len += 1;
        }

        fn u(&mut self, value: u32, n: u32) {
            for i in 0..n {
                self.bit((value >> i) & 1 != 0);
            }
        }

        fn finish(self) -> Vec<u8> {
            self.bytes
        }
    }

    #[test]
    fn a_tiny_allocation_budget_stops_the_bundle() {
        // The window alone is 4 MiB, so an LZ77 stream cannot open under a
        // small budget. This proves the metering runs before allocation.
        let limits = Limits {
            max_alloc_bytes: 64,
            ..Limits::default()
        };
        let mut g = AllocGuard::new(&limits);
        // b0 = 1 (lz77 enabled), then min_symbol/min_length selectors 0, 0.
        let data = [0b0000_0001u8, 0, 0, 0, 0, 0, 0, 0];
        let mut r = BitReader::new(&data);
        assert!(SymbolDecoder::open(&mut r, 1, &mut g).is_err());
    }
}
