# Selective correction before the first render

Diagnostic only. Use one disposable high-memory Colab CPU runtime with four distinct physical cores at CPU IDs 0–3. Follow [the selected-plan setup](../postquant/) through copying the source, P1 and P0 binaries, corpus and Python files. Keep the production cursor and P1 entropy file in that tree. Start in /content with no JPXL or P2 overrides. Copy this directory's scripts and selective.rs into /content. Put the preceding experiment's fit-fast.jsonl, fit-balanced.jsonl, weights-fast, weights-balanced and post.csv under prev/. If rebuilding those inputs, run the earlier experiment in a separate runtime first. One CLI encode per process is required by the diagnostic block collector.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
build_arm() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
python install_post.py
build_arm postpilot
OPENBLAS_NUM_THREADS=1 python outcomes.py
python calibrate.py
sha256sum gate.json frozen.rs
python install_select.py
build_arm selectpilot
(cd JPXL && cargo test --locked --release -p jpxl-encode-policy --lib)
python screen_select.py
python report_dist.py select
python report_select.py
python pair_select.py
python december.py
python support.py
# Provide the archived P0 lossy.jsonl alongside the copied inputs.
python rescore.py
python repeat.py
python matched.py
python report_dist.py paired-scores
```

The first installation modifies the copied training script. Both installations patch the disposable Rust workspace. Use a fresh extraction for a new experiment. The fitting captures contain source metadata and must remain private. Keep the frozen table with the exact host records. P1 derives the price estimates from its archived, pinned, traced development run. New timing captures will generate different prices. No live timings feed an encoding decision.

## Fitting and checking

For each effort, outcomes.py aligns 378 archived feature vectors with P1 by family, request and first score. It excludes each source family in turn, fits the existing ridge model on the other 62 and measures the full outcome of that correction. A non-move must reproduce P1. These fitting runs measure canonical quality and bytes. They do not supply independent scores or promotion timings.

calibrate.py uses the paired outcomes to freeze cost, risk and signed errors, without reading the screen rows of post.csv. The operating point is fixed before screen_select.py runs. The selective binary supports only the fitted Fast and Balanced baseline budgets and the six measured quality targets. Both calibration and runtime assume the same preset settings and zero score guard as P1. Leave the diagnostic flags off for the library tests.

screen_select.py checks the Rust decision against a separate Python implementation and verifies the output hash against P1 or the prior corrected stream. Corrections receive fresh JPXL and djxl decodes and external scores. Retained streams use the P1 scores only after an exact hash match. In select.csv, observe counts plans that collect statistics, proposal is the earlier correction before gating and correct is the final action. us is zero for skipped collection and otherwise includes planning. The legacy pilot_us columns in stats-select.csv include these zeros. Use the untraced ABBA measurements for timing.

report_select.py combines verified P1 and previous correction outcomes for counterfactual decisions. The safe row uses only the direction safeguards. no_cost sets the price hurdle to zero. no_uncertainty assumes a certain miss, leaving the price and direction checks in place. Only correct is the newly encoded policy. pair_select.py times it separately against P1 and the prior postpilot, checking hashes for each timed stream. The selective model is compiled in, while postpilot reads weights from disk as in the earlier experiment.

## Same-host scoring

The initial reports mix archived P1 and current scores. Use the matched tables for final independent quality and BD-rate. The rescore step reruns P1 for every screen and December Q95 stream on the selective host. It checks the original hash before accepting any new score. The repeat step reruns the two smallest Fast frames per target to check within-host stability. The matched step joins the archived decoder output hashes, verifies that the reference scores used for development came from the corresponding P0 rows, and recomputes the comparisons. Retained streams share a single same-host score. Corrections use their independent scores from screen_select.py.

The support step counts fitting examples separately inside the two cost tiers. The local_support comparison in matched.py replays a veto on measured corrections lacking support in their own tier. It is exploratory, with no new timing or claims about generalization.
