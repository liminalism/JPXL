# Replaying the fixed-cover finalist experiment

Use a single high-memory CPU Colab session with Rust 1.97.1, disk-backed targets, four separate physical cores at logical CPUs 0–3 and no JPXL or P2 environment overrides. Keep raw paths, captures and input images private. The development screen and holdout are excluded from the panel.

## Setup

1. Recreate the pinned [P0 runtime](../../p0/REPLAY.md) in `/content`, including the reference encoder, JPXL decoder, djxl, external scorer, manifest and inputs. Supply the production workspace from the [replanning experiment](../replan/) with its tests. Use the same toolchain and dependencies for both binaries. Run workspace format, build, Clippy with warnings denied and release tests on an independent clean copy.
2. Copy P0 `run.py`, P2 `capture.py`, `distortion/train.py`, `replan/cases.py`, `replan/summary_replan.py` and private development captures `fast.jsonl` and `balanced.jsonl` into `/content`. Copy the files from [neighbors](../neighbors/) and this directory there as individual files. The file name `neighbors` is reserved for the pilot executable.
3. Use a disposable copy of the workspace for the commands below. The installation script reuses the earlier cover instrumentation and adds absolute starts, a diagnostic alternative to the first-probe cap, a readout after finalist pricing and two post-selection score samples. None of these changes belong in a production build.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
build_arm() {
    (cd JPXL && cargo build --release --locked -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
build_arm optimized
python install_finalist.py
build_arm neighbors
(cd JPXL && cargo test --release --locked -p jpxl-encode-policy --lib)
python -u finalist.py
python -u analyze_finalist.py
python -u band_profile.py
python -u time_finalist.py
python -u repeat_finalist.py
```

The executable pins in `finalist.py` identify this run. A different build requires an explicit new experiment with its own pins. Keep the production codestream checks. The command runner pins the runtime identity, topology, RAM and binaries in `neighbors.host` and verifies the input hashes. Use a clean directory for a new measurement. The request and timing checkpoints in `cells12` and `times12` are for recovery only on the original host with the same inputs and binaries.

## Checks and field definitions

- The four arms are production, the fixed original start (`zero`), replay at the zero winner (`oracle_zero`) and the same replay with only the first-probe cap removed (`oracle_unclamped`). Each moved start pays for the original structural plan and a replacement plan before rendering. Winner and first score must agree exactly. Acquisition of the winner is excluded from replay timing.
- `replay.csv` records every score, byte count, status, starting and winning rung, probe count and stream hash. Only the instrumented arms expose the chosen rung, plan fingerprints and acceptance bands. The two extra zero-arm scores are diagnostics after pricing, excluded from the navigation counters and absent from all timed runs. The pilot plan fingerprint count includes these samples.
- `cases.csv` uses natural log for `delta_ln` and base 2 for `delta_oct`, both winner over prediction. `width_oct` and `wide_oct` divide the corresponding score band by the local central slope in points per octave. Blank means the slope was nonpositive. `sampled_oct` sums adjacent sampled intervals whose endpoints both pass. `bands.csv` estimates the accepted span **within** the measured window via separate linear interpolation on either side of the winner. An edge flag means at least one endpoint is in the band. Neither width estimate measures the entire quantizer ladder.
- `causes.csv` assigns fixed-control repeats to A, B or C before flagging structure drift D. A requires one normal replay probe and the same fixed-control hash. B requires a repeat under normal replay and one probe with the same hash when unclamped. C means both replays repeat. D takes precedence in the exclusive counts. The all_A, all_B and all_C columns retain any overlaps. See `cases.csv` for the classification of individual requests.
- The additional `cap_at_prediction.csv` run starts at the original prediction with the wider band only for first scores in the newly allowed interval. It measures the risk of applying the cap change to the real predictor. It never supplies a start for the main replay.
- `timings.csv` holds paired samples. A is production. At Q85, B is the normal replay and C is zero. On raw B cases, B is the unclamped replay and C is normal replay. Orders ABCCBA, BCAACB and CABBAC put each executable choice in every position once. Each control shares the same six candidate samples. `eligible` requires the internal floor, independent score at least target and both controls, and no more bytes than either. Subsets are fixed from traced outcomes before timing.
- Run `python verify_finalist.py` with the original stage receipts. The launcher saved `prod12.log`, `pilot12.log`, `gates12.log`, `run12.log`, `timing12.log` and `confirm12.log`, ending each with COMPLETE on success. The workspace and policy test outputs are `suite12.log` and `policy12.log`. The final check reconstructs the tables, timing pair coverage and distinct changed-case repeat set from the source rows.
