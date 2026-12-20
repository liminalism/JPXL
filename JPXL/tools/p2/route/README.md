# P2 route and first-price development arms

Use only a dedicated high-memory Colab CPU session. Reuse the [P2 setup](../README.md) with run.py, summarize.py and supplement.py from P0, both P1 development trace captures (fast.jsonl and balanced.jsonl), the pinned executables, and the full prepared P0 image manifest. The scripts filter to development images. Place these scripts and tokens.rs in /content. The Rust experiments modify only a disposable P1 extraction under /content/JPXL. Do not use the resulting binaries outside the lab. The early return has a minimal diagnostic trace and no public reporting contract. In the guarded fallback the ladder ran without a byte cap, so its pruned flags cannot identify the winner. Use stream equality against the original P1 winner.

Run the following sequentially in a fresh session. Verify the printed release hashes against the experiment report. The two Python imports of run.py and summarize.py refer to the copied P0 modules.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
python -c 'import run; run.check()'
cp JPXL/crates/jpxl-encode-policy/src/entropy.rs entropy.rs
build_variant() {
    (cd JPXL && cargo build --locked --release -p jpxl-cli)
    strip --strip-debug -o "$1" JPXL/target/release/jpxl
    sha256sum "$1"
}
python build.py
build_variant trial
python measure.py
python report.py cost
python paired.py
python guard.py
build_variant guarded
python verify.py
python verify_summary.py
(cd JPXL && P2_CACHE=1 cargo test --locked -p jpxl-encode-policy --lib --profile fast-debug)
```

P2_ROUTE enables palette-first selection. P2_CACHE enables cached histograms during edge pricing for at most two HybridUint configurations. The baseline and all accepted merge prices use the P1 arithmetic. The scripts record all attempted non-exact palette scores separately from exact shortcuts. A failed early attempt invalidates that experimental comparison. No trial contributes to published P0 results.
