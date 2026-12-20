# Candidate distortion experiment

Use a fresh high-memory CPU Colab runtime in /content. Follow the [P2 setup](../README.md) with the production renderer scan on top of P1, the frozen P1 executable, the development captures fast.jsonl and balanced.jsonl, and the pinned P0 tools, binaries and prepared corpus. Copy these scripts, run.py, supplement.py, summarize.py, capture.py and analyze.py to /content. Copy build.py, guard.py, verify.py and tokens.rs from [the earlier route experiment](../route/) and its [route selection table](../../../docs/experiments/2026-12-19-encoder-p2-routing/routes3.csv). Install scripts edit only that disposable workspace.

Use a clean shell without P2 or JPXL overrides. The binaries use experiment-only file I/O, CLI logging, feature collection exits and a partial trace on early route returns. Never ship these binaries. The collector exits after the warm-cache pilot and does not encode. Timing runs perform regular verified encodes. Each process recomputes the candidate features.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
build_arm() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
cp JPXL/crates/jpxl-encode-policy/src/entropy.rs entropy.rs
python install.py
build_arm pilot
(cd JPXL && cargo test --locked --release -p jpxl-encode-policy --lib dc_survives_the_skipped_hf_slot)
python train.py
python screen_dist.py isolated pilot
python build.py
python guard.py
python combine.py
build_arm guarded
mkdir pilot-fit
mv weights-fast weights-balanced fit-*.jsonl pilot-fit/
sed "s/'pilot'/'guarded'/g;s@\./pilot@./guarded@g" train.py > train_guarded.py
python train_guarded.py
python screen_dist.py combined guarded
python report_dist.py isolated combined
python diagnose_dist.py
python pair_dist.py
python verify.py
(cd JPXL && cargo test --locked --profile fast-debug -p jpxl-perceptual --features evaluator --lib)
```

The 20 holdout families never enter feature generation, fitting or scoring. The two calibration files per effort use identical fitting cases. The first uses the full pilot. The second refits on the bounded sample. Route verification runs with the original VarDCT seed on classified graphics, as a separate control. The strip control disables prediction, the new pricing rule, routing and histogram caching. It compares the strip implementation plus the previously landed renderer scan against frozen P1.
