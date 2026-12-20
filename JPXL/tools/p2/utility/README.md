# Evaluating a Balanced first-quantizer change

These scripts patch a disposable Colab copy. They add no production switches. Use one high-memory CPU runtime for the entire experiment, including label generation and measurement. Start in /content with a clean copy of the cached planner, the pinned Rust toolchain, local disk targets and four distinct physical cores at logical CPUs 0–3.

Use the [previous input setup](../reprice/) through the creation of matched_functions.py. Copy the Python and Rust files from this directory alongside the earlier scripts. Keep the prior private model, leave-family-out fitting outcomes and development traces. The original postquant and selective installers mutate the disposable copy. Each CLI process must do one encode because the collector has process-global state.

## Fit without touching screen outcomes

```bash
set -eo pipefail
source "$HOME/.cargo/env"
build_arm() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
build_arm optimized
python freeze_price.py
q=JPXL/crates/jpxl-encode-policy/src/quality.rs
python install_post.py
cp "$q" post.rs
python teacher.py
build_arm teacher
python collect.py
OPENBLAS_NUM_THREADS=1 python utility.py
OPENBLAS_NUM_THREADS=1 python train_gate.py
```

The fitting binary takes the earlier family-excluded estimate from the experiment driver. It can leave collection off (A), collect while keeping the first plan (B), or apply the supported proposal (C). All three actions use the same executable. The B and C runs use the same estimate. A and B must reproduce the reference stream. C must match the recorded verified score, probe count and size. Fresh independent quality labels come from each side on this host.

The first model in utility.py estimates tail risk from the residuals of a continuous margin model. The final model in train_gate.py uses the observed below-target event. Both use the same 101 supported corrections. The 168 feature collection measurements include retained plans. Hold the 22 screen families out of the fit. Never use screen scores, a file identifier, measured run time or the final byte count as inference inputs.

## Freeze and evaluate

The measured model hash in screen.py pins [the frozen parameters](../../../docs/experiments/2026-12-19-encoder-p2-utility/final.json). Timings from a fresh fit will change the model. For exact policy replay, preserve the new fit separately, copy the measured final.json to /content and regenerate its Rust constants before installing. For a new research run, keep the new fit and pin its digest in the disposable screen.py before observing any screen outcome. Treat that run as a separate experiment.

```bash
python -c 'from train_gate import export; import json; export(json.load(open("final.json")))'
sha256sum final.json parameters.rs
cp post.rs "$q"
python install_select.py
python install_utility.py
build_arm pilot10
(cd JPXL && cargo test --release --locked -p jpxl-encode-policy --lib)
python screen.py
python repeat_utility.py
python timing.py
python time_alternatives.py
python analyze_utility.py
```

Run the locked workspace build, formatting, Clippy and release tests in a separate unmodified production copy. Keep timing isolated from every build, score and other workload. The preparation, fitting, inference and result tables belong to the same runtime. Retain training.host and eval.host privately.

The archived launcher also ran verify_run.py on Colab. It checks identities, family separation and the hash of each selected and timed stream. Its last loop reads the original launcher's completion receipts. For that check, use the retained logs for the matching run. A fresh launch can capture each stage's output and append COMPLETE only on success. The stage names in the script refer in order to collection, pilot build and tests, screening, timing, production checks, alternative timing and analysis.

## Reading the outputs

- labels.csv and training_time.csv record the score labels and two mirrored timing blocks per fitting request. The A, B and C columns contain nanoseconds. Both timing passes check output hashes outside the measured interval.
- validation.csv and budget.csv describe the rejected continuous-margin fit. crossfit.csv and targets.csv describe the binary risk fit. The final target check includes the cost of collection on every eligible request, even a veto.
- In screen.csv, the base columns and fresh give the production outcome. The alternative columns give the supported correction outcome, falling back to production if no move is supported. The correct, unbudgeted and price flags choose which outcome each policy uses. Only active_sha is the actual frozen gate's emitted hash. Do not count every alternative as a production change.
- The audit forces the supported alternative solely to measure it. Python checks the Rust predictions and gates before comparing streams and navigation. repeat.csv verifies each alternative and control on the same host.
- paired.csv and wall.csv cover end-to-end runs. alternative_time.csv measures all action choices separately with the same fitting timer. forecasts.csv and accuracy.csv join these measurements to the frozen estimates. Timing replays never supply an input to a gate.
