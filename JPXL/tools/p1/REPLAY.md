# P1 Balanced replay

Use dedicated Colab high-memory CPU runtimes. Each process starts in /content. Set up the [P0 binaries and manifests](../p0/REPLAY.md) and copy run.py, paired.py, summarize.py and supplement.py from P0 alongside these Python files. Supply the retained P0 lossy.jsonl and trace.jsonl as p0.jsonl and p0trace.jsonl. Use the original 0.4 workspace archive as src.tar.gz and the final policy entropy.rs as token.rs. Keep the jpxl-score.bin, jp, cjxl and djxl pins in run.py. Use GNU time 1.9 as usr/bin/time and jxl-oxide-cli 0.12.6 as ./jxl-oxide.

## Calibration

1. Run `python replay.py`. The log comparison skips only the line containing the temporary output path. Each SHA-256 must also match.
2. Save the stock stage diagnostics as prof.log with the following command. Each case has an untimed warmup. Do not time an instrumented build for promotion.

```bash
for p in edge_highcontrast_1024:3 ui_patches:3 edge_highcontrast_1024:1.5 edge_highcontrast_1024:2 ui_patches:2 nat_cafe:1 nat_cafe:1.5 ui_patches:1.5
do
  echo "$p"
  taskset -c 0-3 ./jp bench vardct-rate --input bench/corpus/canonical/${p%:*}.ppm --iters 1 --threads 4 --diag --lossy-preset balanced --bpp ${p#*:}
done >prof.log 2>&1
```

3. Run `python variants.py` to reconstruct the discarded source alternatives in temporary workspaces. The original experiments used the same replacements in the Colab workspace before restoring the original files. Paths and rebuilds can change ELF hashes. Check the command output and stream hashes in ablation.csv. Run `python compare.py lower cheap` and `python compare.py same losses`. Both use the same development cases that triggered rescue in the original traces.
4. Extract src.tar.gz, copy token.rs to JPXL/crates/jpxl-encode-policy/src/entropy.rs, then run `cargo build --locked --release -p jpxl-cli` inside JPXL. Run `strip --strip-debug -o /content/memo target/release/jpxl`. The measured candidate was built on host B and copied to A. Use that exact executable for the frozen result. Set HASH to its SHA-256. Run `python compare.py final memo`, then `python diagnose.py` after collecting the logs. GNU time wraps only the diagnostic trials. The original replay uses wait4, whose RSS includes the Python launch floor. Treat the small-image RSS as an upper bound.
5. Run `python rescue.py` separately to verify the time inside rescue. This builds two disposable instrumented workspaces from the 0.4 archive and compares the same five cases on one host. The interval begins on entry to the fresh search and ends immediately before returning the selected result. Verify the stream hash against 0.4 for each diagnostic.

## Frozen acceptance

Use the [P0 timing rule](../p0/PROTOCOL.md). Alternate ABBA and BAAB blocks. At 12 pairs per cell, bootstrap the median ratio by block. Extend to 24 then 48 pairs if the 95% interval half-width exceeds 5% of the estimate. Controls run outside those blocks. Each cell checks the 0.4 hash at one and four threads, normal and forced scalar execution for the new binary, plus equivalent integer and bpp caps.

* Host A runs `python timing.py timesA primary` and host B runs `python timing.py timesB secondary`. Use fresh log names on a rerun. The primary shard contains all five slow cases plus all rates on four photographic images. Every pair stays on one host. The two hosts have the same CPU and core layout. No other work runs on a host during its timing panel.
* On host B separately run `python boundaries.py >edges.jsonl` and `python verify.py "$HASH"`. Only start verification after freezing the candidate. Decode through JPXL, djxl and jxl-oxide. The djxl reconstruction goes to the independent P0 scorer. Demand exact equality even for the diagnostic metrics. Verify control streams by SHA-256 against the decoded P0 controls.
* For the extended controls, supply the P0 lossless.jsonl and supplement.jsonl and run `python controls.py`. This checks stream identity against P0 for the remaining lossy modes and Modular efforts. It does not retime or rescore those modes.
* Gather timesA, timesB (both .host and .jsonl), edges.jsonl, verify.jsonl and control.jsonl. Run `python results.py`. For each cell draw its complete paired blocks with replacement 2,000 times using seed 42. Recompute the two per-cell medians, then the sum over five or the linearly interpolated 95th percentile over 63, then the fractional reduction. Only the time samples vary. This interval estimates timing uncertainty for this fixed panel.
* Restore the P0 conformance and handmade fixtures. Include cjxl, djxl, jxlinfo and jxl-oxide in JPXL/tools/oracle-bin. In JPXL run `cargo fmt --all --check`, `cargo build --workspace --locked`, `cargo clippy --workspace --locked --all-targets -- -D warnings` and `cargo test --workspace --release --locked`.

The P0 source archive, image packs, independent scorer and raw result files are retained outside Git. The scripts require those inputs. The measured results and checksums are in the [experiment directory](../../docs/experiments/2026-12-19-encoder-p1/).
