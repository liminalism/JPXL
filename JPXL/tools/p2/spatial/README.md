# Native post-filter tiles and high-Q guard replay

Run on one high-memory CPU Colab runtime with four separate physical cores at logical CPUs 0–3. Keep data and raw logs private. Use release builds for measurements, the pinned Rust 1.97.1 toolchain and an empty environment for JPXL and P2 overrides.

## Inputs

1. Recreate the [P0 runtime](../../p0/REPLAY.md) under `/content`, including the pinned JPXL decoder, djxl and independent scoring tools. Restore the production workspace used by [finalist replay](../finalist/README.md) in `JPXL` and a second unmodified copy in `clean13/JPXL`. Include tests. Use only disposable copies. The installer writes experimental Rust into the copies.
2. Copy P0 `run.py`, `summarize.py` and `supplement.py`, P2 `capture.py`, `distortion/train.py`, `replan/cases.py`, `replan/summary_replan.py`, `neighbors/fitting.py`, `neighbors/sweep.py` and `finalist/finalist.py` into `/content`. Use the frozen private development traces `fast.jsonl` and `balanced.jsonl`. Put the [previous experiment's](../../../docs/experiments/2026-12-19-encoder-p2-finalist/) `cases.csv`, `effects.csv` and `replay.csv` in `prior/`. Only fitting labels and stream pins are used. Neither archived independent scores nor archived times enter the comparisons.
3. Copy the files in this directory into `/content`. Use a clean directory for every new run. Check the supplied corpus, original controls and binaries before interpreting results. Run workspace formatting, build, Clippy with warnings denied and release tests on the second unmodified copy before the guard experiment.

## Run sequence

The native pilot augments a copy of the encoder with instrumentation and partial reconstruction. The installer extracts the existing per-block IDCT and restoration code from the same JPXL source snapshot. The sparse second-point plan is never emitted. The unmodified encoder must be built first.

The run commands use the project root within the runtime as the working directory.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
build_arm() {
    (cd "$1" && cargo build --release --locked -p jpxl-cli)
    strip --strip-debug -o "$2" "$1/target/release/jpxl"
    sha256sum "$2"
}
stage() {
    local name=$1
    shift
    "$@" 2>&1 | tee "${name}13.log"
    echo COMPLETE >>"${name}13.log"
}
gates() {
    cd clean13/JPXL
    cargo fmt --all --check
    cargo build --locked --workspace
    cargo clippy --locked --workspace --all-targets -- -D warnings
    cargo test --locked --workspace --release
}
stage gates gates
stage prod build_arm JPXL optimized
python install_tiles.py
build_arm JPXL spatial
pilot_tests() {
    cd JPXL
    cargo test --locked --release -p jpxl-plan-render --test parity tile13
    cargo test --locked --release -p jpxl-perceptual --features evaluator --lib tile13
    cargo test --locked --release -p jpxl-encode-policy --lib
}
stage final pilot_tests
python -c "import run,json; print(json.dumps({k:run.sha(k) for k in ['optimized','spatial']}))" >pins13.json
stage parity python check_tiles.py
stage sweep python spatial.py
python analyze_tiles.py
stage timing python timing.py
python install_guard.py
build_arm clean13/JPXL guard
sha256sum guard >guard.sha
stage guard python guard.py
stage confirm python verify_tiles.py
stage parguard python guard_parity.py
```

For the final receipt checks the original launcher retained `prod13.log`, `gates13.log`, `final13.log`, `parity13.log`, `sweep13.log`, `timing13.log` and `guard13.log`, each ending in COMPLETE after its stage succeeded. Save these stage logs when repeating the run. The executable hashes in the report identify the measured snapshot. The runtime records the current pins and checks their stability, topology, host, memory, free RAM and input hashes. Resume only the same run on the same host with its own checkpoints.

## How to interpret the receipts

- The Q85 parity run enables full-frame cross-checks at both measured rungs. Do not use its elapsed times. The main sweep disables those cross-checks. At every target it regenerates and verifies the production and fixed-zero hashes, then scores both trial streams separately when distinct.
- `m` counts grid origins and `k` counts samples. `selected` and `total` count the second-point support and all varblocks respectively. The support includes the LF cells needed to smooth the entire transform footprint. A zero count means no second point. The one-point prior and unordered second-point fallback both use exponent 0.9.
- The pilot records selection, first tile evaluation, optional second quantization and second scoring in microseconds. Total collection also includes the controller arithmetic. Replacement full-frame planning is outside this internal counter and inside the untraced paired encodes.
- In `timings.csv`, A is production, B is one point and C is two points. The a columns are always production and the b columns denote the named trial. ABCCBA, BCAACB and CABBAC put each arm in every position once. Six production samples are shared across the two contrasts per request.
- `guard.py` is independent of the tile controller. It fits on other fitting families with the same preset. At Q90 and Q95 it re-encodes the evaluated family with the corresponding parameters. The Q50 through Q85 curve points use production rows. `guard_parity.py` checks all 504 lower-target stream hashes with fresh guard-binary encodes. No guard is applied to a short axis of 112 pixels or less.
- `verify_tiles.py` recomputes the summary tables, checks every Q85 order, arm and hash, then re-encodes and independently scores new below-target cases and the worst score per tested preset, target and arm.
