# Exact full-pipeline speedups for verified quality (Passes 1–3c) and short-image scorer root cause

20 December 2026 · P2 exact-optimization series

**Keep all Pass 1–3c exact optimizations.** Across 63 non-routed fitting families on one high-memory Colab host (4 distinct physical cores, CPUs 0–3, 51 GiB RAM, swap 0), mirrored ABBA/BAAB paired Q85 wall time against the frozen P1 binary dropped **29.0% on Fast** (ratio `0.7104`, 95% CI `0.6975–0.7204`, p95 `-7.5%`, 62/63 wins) and **34.0% on Balanced** (ratio `0.6596`, 95% CI `0.6457–0.6671`, p95 `-16.5%`, 63/63 wins), with peak RSS down **234 MiB** on Balanced (`5,337 → 5,103 MiB`). All **756/756** fitting streams across Q50/65/75/85/90/95 and Fast/Balanced matched frozen P1 SHA-256 bit-for-bit, as did all **16/16** 1-thread/4-thread and `JPXL_DISABLE_AVX2=1` checks.

The P2 `cost` target (`>=20%` paired median Q85 wall reduction vs. frozen P1, 95% CI excluding parity, no p95 slowdown, no matched-score byte growth) is exceeded on the fitting panel with zero byte changes. The development screen and 20-family botanical holdout remain sealed. P2 remains open for its `one-shot` and `floor` criteria.

## Cumulative Q85 timing versus frozen P1 (`pass3c` vs `jp`)

From [pass3c_vs_p1_summary.csv](pass3c_vs_p1_summary.csv) and [pass3c_vs_p1_timings.csv](pass3c_vs_p1_timings.csv). Lower ratios favor the trial build. Small means `< 512²` pixels (56 families); large means `>= 512²` pixels (7 families, 0.3–15.5 MP).

| Panel | Families | Ratio | 95% CI | Median wall (ms) | p95 wall (ms) | Peak RSS (KiB) | 3-of-4 wins |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Fast all | 63 | 0.7104 | 0.6975–0.7204 | 84.5 → 60.4 | 1,163.9 → 1,076.9 | 2,838,124 → 2,787,520 | 62/63 |
| Fast small | 56 | 0.7055 | 0.6923–0.7157 | 82.9 → 58.4 | 109.4 → 75.4 | 178,660 → 178,660 | 56/56 |
| Fast large | 7 | 0.9317 | 0.8984–0.9431 | 1,109.4 → 1,013.1 | 8,606.9 → 8,109.9 | 2,838,124 → 2,787,520 | 6/7 |
| Balanced all | 63 | 0.6596 | 0.6457–0.6671 | 186.5 → 121.8 | 2,445.7 → 2,042.1 | 5,336,508 → 5,103,272 | 63/63 |
| Balanced small | 56 | 0.6533 | 0.6444–0.6644 | 178.3 → 118.0 | 256.0 → 160.5 | 178,788 → 178,788 | 56/56 |
| Balanced large | 7 | 0.9252 | 0.8480–0.9507 | 2,371.5 → 2,014.1 | 11,470.4 → 10,429.9 | 5,336,508 → 5,103,272 | 7/7 |

### Large-image breakdown versus frozen P1 (Q85 medians)

| Image | Fast P1 → Pass 3c | Fast ratio | Balanced P1 → Pass 3c | Balanced ratio |
| --- | ---: | ---: | ---: | ---: |
| `diff_noise` (0.3 MP) | 207.0 → 184.9 ms | 0.8931 | 376.8 → 309.1 ms | 0.8202 |
| `edge_arch_1024` (1.0 MP) | 529.2 → 482.0 ms | 0.9109 | 986.9 → 850.0 ms | 0.8612 |
| `diff_girl_road` (1.9 MP) | 913.5 → 862.8 ms | 0.9445 | 1,315.7 → 1,220.6 ms | 0.9277 |
| `nat_cafe` (2.0 MP) | 1,109.4 → 1,013.1 ms | 0.9131 | 2,371.5 → 2,014.1 ms | 0.8493 |
| `nat_crowns` (4.3 MP) | 1,468.4 → 1,403.7 ms | 0.9559 | 2,765.9 → 2,672.9 ms | 0.9664 |
| `diff_tavern` (10.5 MP) | 4,379.6 → 4,377.7 ms | 0.9996 | 7,149.6 → 6,708.2 ms | 0.9383 |
| `nat_arbeiterstadt` (15.5 MP) | 8,586.1 → 8,087.7 ms | 0.9419 | 11,376.3 → 10,428.9 ms | 0.9167 |

## Pass-by-pass progression and lessons

1. **Pass 1** ([pass1_summary.csv](pass1_summary.csv), [pass1_timings.csv](pass1_timings.csv), vs. pre-Pass-1 production):
   - Lazy `OrderTables` borrowing `natural_coeff_order_ref` (`jpxl-encode/src/vardct/walk.rs`), eliminating 9.7 ms eager construction of unused 256×256 orders.
   - Pre-tokenized `CachedTokens` and additive `FingerprintStats` in `jpxl-encode-policy/src/entropy.rs` for Fast/Balanced (`candidates.len() <= 2`), removing ~62K merge allocations per small Balanced encode.
   - `ContextMap::write` (`Auto`) and `write_nested` (`jpxl-entropy/src/encode/cluster.rs`) retain the winning `BitWriter` instead of re-encoding it; dense counts in `write_nested`; fast-path `table[0]` check in `move_to_front`.
   - Direct 8-bit CLI routing (`jpxl-cli/src/main.rs`) avoiding `u16` expansion and 65,536-entry `srgb_to_linear` LUTs; depth-sized LUTs (`1 << bits_per_sample`) in `source.rs` and `evaluator.rs`.
   - Direct `small[i] += other.small[i]` histogram merge (`sink.rs`, `write.rs`) and analytical threshold bracketing in `jpxl-plan-render`.
   - Measured vs. pre-Pass-1 production: Fast all `0.7518 (−24.8%)`, Balanced all `0.8058 (−19.4%)`. Shrinking 8-bit `DepthClassifier` buckets from 65,536 to 32,768 caused a `+1.85%` regression on 15.5 MP Fast and was reverted in Pass 2.

2. **Pass 2** ([pass2_vs_p1_summary.csv](pass2_vs_p1_summary.csv), [pass2_vs_p1_timings.csv](pass2_vs_p1_timings.csv)):
   - Restored 65,536-bucket `DepthClassifier`, added zero-alloc `1×1` / stack `<=64` I.8 LLF path and row-slice varblock scatter + empty-band skip in `jpxl-plan-render/src/lib.rs`.
   - Parallel band `deinterleave_rgb_with` (`evaluator.rs`), in-place `planes_to_positive_xyb_in_place` + 4-lane `reproducible_cbrt_4` (`color.rs`, `reference.rs`), `shaped_in_place` (`bands.rs`, `ssimulacra2.rs`), and `HORIZ_SCRATCH` reuse (`blur.rs`).
   - Split-tail group/tile parallelism in `build_pixel_plan`, reused `lf_tscratch` in `block_cost_bounded_ex`, zero-alloc `score_intra8x8_edge_atom`, and worker scratch pooling in `select_blocks_cached_parallel` (`jpxl-encode-policy/src/lib.rs`).
   - Measured vs. frozen P1: Fast all `0.7170 (−28.3%)`, Balanced all `0.6719 (−32.8%)`, peak RSS `-249 MiB`.

3. **Pass 3c** ([pass3c_vs_pass2_summary.csv](pass3c_vs_pass2_summary.csv), [pass3c_vs_pass2_timings.csv](pass3c_vs_pass2_timings.csv)):
   - Symmetric EPF tap-distance reuse (`|a - b| == |b - a|` across opposite horizontal and vertical taps, skipping `(0, 0)`) cutting distance math by 54% (Step0) and 60% (Step1/Step2), plus stack `tap_rows` and thread-local flat distance scratch in `jpxl-core/src/restoration.rs`.
   - O(1) single-symbol `AnsEncodeTable` + no-op encode and exact multiply-high reciprocal (`shift = 45`) replacing 64-bit integer division in `jpxl-entropy/src/encode/ans.rs`.
   - Shared `TokenTape` reuse across ANS/Prefix trials, precomputed LZ77 literal census/config handoff, and cached Shannon costs in `jpxl-encode/src/vardct/modular_out.rs` and `modular/mod.rs`.
   - **Critical compiler lesson (Pass 3 / 3b negative diagnostics):** Placing `LocalKey::with(|cell| ...)` *inside* a `#[target_feature(enable = "avx2,fma")]` function compiles the closure *without* `avx2,fma`, silently disabling AVX2 in `horizontal_band_avx2` (already present in Pass 2) and forcing `epf_step_rows_fma` onto scalar SSE2 + libm `fmaf()` (+19.4% regression on `fast_large`). Similarly, fusing all three recursive poles of `blur.rs::vertical_row` into one 4-lane loop broke LLVM auto-vectorization (+16% additional regression) and was reverted. Moving both `LocalKey::with` borrows *outside* the `#[target_feature]` dispatchers turned Pass 3c into a conclusive incremental win over Pass 2: Fast all `0.9770` (CI `0.9687–0.9849`), Balanced all `0.9877` (CI `0.9747–0.9973`), Balanced large `0.9789` (CI `0.9641–0.9901`, `nat_arbeiterstadt` `-543 ms`).

## Short-image scorer disagreement root cause

Auditing the 19.43-point external shortfall on the 256×80 painting at Balanced Q85 (`JPXL` internal 85.853, `JPXL` on `djxl` pixels 85.824, `rust-av/ssimulacra2 v0.5.1` 65.566) isolated an indexing bug in `rust-av/ssimulacra2 v0.5.1` (`src/lib.rs:458–468`):

- `rust-av/ssimulacra2` iterates `for c in 0..3 { for scale in &self.scales { ... } }` while incrementing a flat `WEIGHT[i]` cursor (`i += 1`) sequentially.
- Whenever `min(width, height) <= 112` (giving fewer than 6 pyramid scales; 256×80 produces 5 scales), channels 1 (`Y'`) and 2 (`B-Y`) index shifted entries of `WEIGHT` (6 or 12 slots early).
- `jpxl-perceptual/src/ssimulacra2.rs:403–417` uses fixed stride `c * SCALES * 6 + target_scale * 6`, matching the 6-scale table layout even when fewer than 6 scales exist (already pinned by unit test `channel_weights_stay_aligned_when_fewer_than_six_scales_exist`).
- Normal-dimension Q95 differences (0.17–3.1 pts on flat regions) match `JPXL`'s `f64` Gaussian recursion versus `rust-av`'s `f32` recursion ripple plus ~0.106 pt `JPXL`-decode vs. `djxl` rounding. The metric contract remains untouched.

## Release pins

| Build | SHA-256 |
| --- | --- |
| Frozen P1 (`jp`) | `b4e9b5a40d5c716c...` |
| Pass 2 (`pass2`) | `15571260f983b13e...` |
| Pass 3c (`pass3c`) | `874afc92ba99...` |
