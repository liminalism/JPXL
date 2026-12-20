# Replaying the fixed-cover neighbor experiment

Use a single high-memory CPU Colab host. All builds, encodes, decodes, scoring and comparisons belong to that host. Four distinct physical cores at logical CPUs 0–3, a warm file cache and new four-thread CLI processes match the earlier P2 measurements. Leave JPXL and P2 overrides unset.

Use the [P0 input setup](../../p0/REPLAY.md) and the production workspace from the [replan experiment](../replan/), including JPXL/tests. Copy the P0 run.py module, P2 capture.py, distortion/train.py, replan/summary_replan.py and the private Balanced development trace balanced.jsonl to /content. Copy the scripts in this directory to /content. Use the pinned toolchain and disk targets. The previous production binary pins in fitting.py are for this exact source snapshot. Do not use libjxl source.

Run the clean workspace build, format, Clippy and release tests on a separate unmodified copy. Use a disposable workspace for the pilot. Save the clean result logs privately. The patch below edits only this disposable copy.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
build_arm() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
build_arm optimized
python install_neighbors.py
build_arm neighbors
(cd JPXL && cargo test --locked --release -p jpxl-encode-policy --lib)
python sweep.py
python summarize_neighbors.py
python coverage.py
python repeat_neighbors.py
python time_neighbors.py
python limits.py
```

The pilot uses P2_OFFSET only inside the temporary build. The original plan supplies its cover and chroma factors before any offset is applied. Zero retains that plan. A moved initial rung discards the original pixels before reconstruction, reuses the anchor and enters the normal verified search. All fixed arms permit one fresh structure. Signed integer offsets denote sixteenth-octaves in effective scale. The prev and next options are literal adjacent indices.

## Checks and receipts

- The fitting panel uses the existing family split. Only the fitting side at Q75, Q85 and Q90 is encoded. No screen or holdout scores select candidates.
- Each completed request writes one file in sweep11/ in the runtime. A retry checks host, binary pins and reference hashes before continuing. The old fitting capture is used solely for the request identity, expected production stream and initial rung. A stale score never substitutes for a fresh measurement.
- The traced sweep checks the entire sequence of plan fingerprints against the zero control for each request. The deterministic diagnostic hashes cover the ordered group and block geometry, transform choices and correlation values. Inside a reused plan we also check that its correlation allocation is the captured one. The production executable has no instrumentation.
- Codestream equality within the same request allows sharing the JPXL decode, djxl decode and independent score. Every distinct stream is independently decoded and scored. Traced times are excluded from the timing comparison.
- The candidate chosen for timing must strictly reduce probes against both controls and preserve both their sizes and independent scores. Rank by fewer probes, then smaller final size, higher independent score and fixed offset order. The procedure uses the outcome of each encode. It estimates a hindsight opportunity and is unsuitable for production selection.
- The two timing orders share the candidate samples between controls. In timings.csv the a columns are the named control and the b columns are the candidate. Analyze each control separately. A positive median and a majority of wins are reported separately to expose noise.
- The limits table is a post hoc diagnosis and has no role in selection. For repeats without a one-probe internal hit, all_below, all_above_or_at and spans classify the first scores on the nine fixed starts. For accepted one-probe alternatives, tradeoff_neighbors means consecutive sampled starts where the coarser one protects bytes and the finer one protects independent quality. This does not establish a viable point in between.
- The original launcher saved prod11.log, pilot11.log, gates11.log, sweep11.log and outcome11.log and appended COMPLETE only to successful stages. With those receipts, run python verify_run.py to check the completed matrix, repeated scores and timings, and generate strict.csv. That sensitivity table additionally requires the final internal score to match or exceed both controls.
