# Replaying the Balanced correction test

This is a disposable diagnostic. Run on one dedicated high-memory CPU Colab host. Use the [P0 replay](../../p0/REPLAY.md) with the private frozen binaries, manifest and development inputs. Keep original paths and source captures private. Verify four distinct physical cores at logical CPUs 0 through 3 and leave JPXL and P2 environment overrides unset.

Start from the [cached planner](../replan/) in /content/JPXL, including the tracked test fixtures, production renderer cursor and P1 entropy changes. Use the pinned Rust toolchain, an on-disk target directory and the P1 binary as p1. Copy the P0 and P2 Python modules from the [selective replay](../selective/) to /content. Include the distortion and postquant harnesses, the selective harness, cases.py, phases.py, instrument.py, verify_replan.py and summary_replan.py from replan and the scripts in this directory.

Use the archived development fast.jsonl and balanced.jsonl. Put the [postquant](../postquant/) fit traces, weights and post.csv in prev/. Put the original selective gate.json and outcomes-balanced.jsonl under old/. The freeze script verifies those input hashes. The prior model and out-of-family calibration outcomes are fixed inputs to the test. No historical scores are used for quality comparisons. The extraction below imports the earlier BD-rate functions without running that experiment's top-level report.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
sed '/^run.check()$/,$d' matched.py > matched_functions.py
src=JPXL/crates/jpxl-encode-policy/src/lib.rs
build_arm() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
build_arm optimized
python freeze_price.py
cp "$src" original9.rs
python instrument.py
build_arm pricing
cp original9.rs "$src"
python check_price.py
python install_post.py
python install_select.py
build_arm pilot9
(cd JPXL && cargo test --locked --release -p jpxl-encode-policy --lib)
python check_gate.py
python time_gate.py
python report_gate.py
python sensitivity.py
python repeat_gate.py
```

Run each encode in its own CLI process. The feature collector is process-global. The runtime copy is patched in place and the repository stays untouched. Run the workspace build, format, lint and release checks on a fresh uninstrumented copy after timing.

## Interpreting the files

- support9.csv counts each direction on fitting families separately for the two image sizes. The script verifies that small-tier safeguards agree with the frozen model. A price of one disables the unsupported large tier and the Fast control.
- price9.csv remeasures the fraction spent replanning across 450 reused probes. The decision always uses 0.128. The local price is diagnostic.
- score9.csv includes a row per unique development case. Only correct is an encoded decision. old_pooled and price_only are decision replays retaining the four previously unsupported large moves. The internal floor applies to every output. Different streams are independently decoded and scored. Unchanged streams use one fresh score after a hash check.
- paired9.csv contains separate ABBA and BAAB blocks. optimized is the production control, disabled is the very same diagnostic binary without its gate enabled, and p1 is the frozen P1 control. The trial always enables the gate. Hash validation encloses every timing sample.
- The matched-rate tables use the existing P0 curve routine. sensitivity9.csv replays stricter prices by switching a measured correction back to its reference. It cannot model a new action. The local replay in report_gate.py requires a local charge at least as restrictive as the requested price on these cases. If a new host would add actions, those require new encodes.
- repeat9.csv repeats the independent scores on both sides of every correction. The script checks both codestream and djxl output hashes.
