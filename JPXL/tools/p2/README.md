# P2 development runs

Use an isolated high-memory Colab CPU runtime with the [P0 setup](../p0/) and the [frozen P1 binary](../../docs/experiments/2026-12-19-encoder-p1/). Run from /content with the P0 run, paired and summarize modules, p0.jsonl, source archive src.tar.gz, P0 binaries, corpus, P1 binary named p1, these scripts and metric_control.rs in that directory. Use a disposable P1 source tree at /content/JPXL. The build helpers modify the disposable extraction. They never belong in a normal build. Start a fresh extraction for each build. Use the same locked release recipe throughout.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
build_arm() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
python screen.py build
build_arm probe
cp quality0.rs JPXL/crates/jpxl-encode-policy/src/quality.rs
python narrow.py
build_arm narrow
cp quality0.rs JPXL/crates/jpxl-encode-policy/src/quality.rs
cp window0.rs JPXL/crates/jpxl-encode-policy/src/entropy.rs
python reuse.py
build_arm reuse
cp evaluator0.rs JPXL/crates/jpxl-perceptual/src/evaluator.rs
```

Run each preset serially on its own idle host. Both hosts need the P1 captures for the final cross-effort diagnostics. The small screen is a development subset chosen only by family rank. Use a new output directory on a fresh runtime for a rerun. The raw capture files open exclusively.

```bash
e=fast    # repeat with balanced
scale=1.65
if [ "$e" = balanced ]; then scale=1.45; fi
python capture.py p1 "$e" development "$e"
python analyze.py "base-$e" "$e"
JPXL_SURROGATE_SHADOW=1 python screen.py p1 "shadow-$e" "$e" shadow
(
    export JPXL_P2_ACCEPT=1
    python screen.py probe "accept-$e" "$e" small
    JPXL_P2_SCALE=$scale python screen.py probe "scored-$e" "$e" score
    JPXL_P2_MARGIN=$e python screen.py narrow "narrow-$e" "$e" score
    JPXL_P2_SCALE=$scale python screen.py narrow "window-$e" "$e" small
)
python compare.py "$e" "scored-$e" "$e"
python summarize_p2.py "$e"
python paired_screen.py "$e" lift 2
python paired_screen.py "$e" replan 1
python paired_screen.py "$e" reblur 1
python timing_summary.py "$e"
```

After both efforts finish, collect fast.jsonl, balanced.jsonl, both scored captures, both base CSVs and both shadow JSONL files on a single high-memory runtime. Run the following separately from timed work.

```bash
python diagnose.py
python phases.py
python metric_control.py
python fit.py
python bound.py
python coverage.py
python routing.py
```

The synthetic input generator and the exact external reconstruction used for the small-image check are in metric_control.py. The fit never reads the sealed families. Paired controls verify each timed stream hash against the matching trace run. The lift arm uses the scored capture. Replan drops the retained pixel plan before exact pricing. Reblur retains the source planes without the cached blur moments. Both must reproduce P1. See the [experiment report](../../docs/experiments/2026-12-19-encoder-p2/) for scope and limitations.
