# Non-routed seed and first-render studies

Use a dedicated high-memory Colab CPU runtime. Follow the [P2 setup](../README.md) with the frozen P1 executable and a separate disposable P1 source tree at /content/JPXL. Copy these scripts, fit.py, analyze.py, capture.py, fast.jsonl, balanced.jsonl and the [P0 modules](../../p0/) run.py, summarize.py and supplement.py into /content. Use the prepared P0 binaries and manifest. Run without inherited JPXL or P2_OFFSET overrides.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
python fit.py
python build_seed.py
(cd JPXL && cargo build --locked --release -p jpxl-cli)
strip --strip-debug -o seed JPXL/target/release/jpxl
sha256sum seed
(cd JPXL && cargo test --locked --release -p jpxl-plan-render --lib)
python test_seed.py guide
python test_seed.py 0.14
python test_seed.py 0.28
python seed_summary.py guide 0.14 0.28
```

Start from the original P1 source, before the renderer change. The guide arm leaves the fitted correction switched off and checks every probe rung, full-precision score and output hash against frozen P1. The other two arms run the fitted correction, allow a feasible first hit outside the normal overshoot band, and keep exact verification and fallbacks. The harness excludes routed images before launch. Never use this diagnostic binary as a general-purpose encoder. The screen is development-only.

For the independent identity replay, replace the entire disposable tree with the production workspace containing the guide change only on top of P1. Build with the same locked release command, strip to /content/exact and run `python identity.py`. This replay includes routed development cases, compares all probe and palette decisions and checks output hashes. It skips independent rescoring because the reference measurements are pinned to the same streams.

Run `python wall.py` separately after the identity replay to measure untraced Q85 wall time. It uses the pinned production build and verifies byte identity for both sides of each pair.
