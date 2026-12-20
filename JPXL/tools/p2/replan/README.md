# Balanced replan replay

Use one fresh high-memory CPU Colab runtime for all arms. Follow the [P0 setup](../../p0/REPLAY.md) for the toolchain, executables and corpus. Use the P2 [development inputs](../README.md) in /content. Bring the two archived development traces (fast.jsonl and balanced.jsonl), the P1 executable as p1, capture.py, analyze.py, the P0 Python modules and [train.py](../distortion/train.py). Copy the scripts in this directory into /content. No fitted correction model or pilot overrides are needed. Input traces select cases and pin expected streams. No archived independent score is used.

Start with the pre-change release workspace under JPXL (P1 entropy memoization and the existing renderer cursor). Include the tracked JPXL/tests directory with its handmade fixtures. The P0 source-only archive omits it. Save the updated encoder policy lib.rs as revised.rs outside that workspace. Keep private inputs and raw captures out of source control. Run with no JPXL or P2 environment overrides. Use a local disk target directory on the runtime. instrument.py edits only the disposable runtime copy.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
src=JPXL/crates/jpxl-encode-policy/src/lib.rs
build_arm() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
build_arm cursor
python instrument.py
build_arm phase0
python phases.py phase0
cp revised.rs "$src"
python instrument.py
build_arm phase1
python phases.py phase1
cp revised.rs "$src"
build_arm optimized
(cd JPXL && cargo fmt --all --check && cargo build --workspace --locked)
(cd JPXL && cargo clippy --locked --workspace --all-targets -- -D warnings)
(cd JPXL && cargo test --workspace --release --locked)
python verify_replan.py
python paired_replan.py
python reprice.py
python paired_replan.py --repeat-q85
python summary_replan.py
```

The pinned reference binaries use the previous experiment's release sources. For the original instrumentation hash the test-only additions and rustfmt normalization came after phase1 was built. For end-to-end timing always use the uninstrumented, final source. Do not run another job during measurement. The extra checks intentionally exercise scalar dispatch separately. The archive pins and same-host comparisons must pass before interpreting the output.

## Scope

- phases.py instruments both sides of the five principal planning steps. total_ns includes validation, teardown and diagnostic logging. The named fields exclude the logging call. Phase medians need not add up.
- verify_replan.py compares complete traces for the fields selected in navigation(), internal scores, sizes and stream hashes. It decodes the common stream with JPXL and djxl and scores the djxl reconstruction. It covers the earlier 138 Balanced non-routed screen requests and the 16 December Q95 controls with overlapping requests counted once.
- paired_replan.py runs fresh CLI processes and uses the exact stream hash as a gate for every untraced sample. The cursor comparison isolates the new work. The P1 comparison includes the preceding cursor optimization.
- The separate Q85 repeat gives all 23 images both orderings against the cursor. Keep it separate from the primary series because the larger images have different sampling weights.
- reprice.py alternates instrumented arms by request on the original 56 smaller fitting families. It sums plan nanoseconds and uses the midpoint of the integer millisecond bin for render and metric. The reported share is a measurement for future calibration. No encoder reads a timer to choose what to encode.
- summary_replan.py expects this fixed split. On a different corpus, define a new panel instead of removing its coverage assertions.
