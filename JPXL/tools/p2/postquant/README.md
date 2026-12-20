# Selected-plan distortion screen

Use the [distortion setup](../distortion/) through the initial copy step in a dedicated high-memory Colab CPU session. Start with the frozen P1 sources plus the production cursor scan. Use the archived P1 executable as p1. In /content copy the prior distortion Python files and the files here. Skip the old installation and trial commands. No route or cache patches are needed. Keep one experiment active per runtime because the controller reads weights from a shared file.

```bash
set -eo pipefail
source "$HOME/.cargo/env"
python install_post.py
(cd JPXL && cargo build --locked --release -p jpxl-cli)
strip --strip-debug -o pilot JPXL/target/release/jpxl
sha256sum pilot
python fit_post.py
python screen_dist.py post pilot
python report_dist.py post
python audit_post.py
python pair_post.py
python details.py
(cd JPXL && cargo test --locked --release -p jpxl-encode-policy --lib)
```

Installation modifies only the disposable checkout and the copied training script. Each diagnostic process runs a single CLI encode. The process-global block accumulator is unsuitable for concurrent encodes. Collection exits before rendering and uses archived P1 first scores as labels. Keep all weights and fit captures private. The screen renders and verifies each proposed output normally. Rerunning requires fresh output paths.

The common CSV format uses sigma for the predicted initial score, us for initial planning plus feature collection and pooling, beta for the navigator slope, and step for the requested log-scale correction before ladder rounding. Zero step means the first plan was kept. The drift and risk knobs of the earlier trial are unused. Full counts only rendered probes. Add one discarded plan per nonzero step to obtain a lower bound on pixel plans, excluding any separate finalist rebuilds. The initial rung remains the structure anchor even when the first rendered rung changes.

The model uses actual post-truncation quantized lanes. LF residuals use the selected block's LF samples. HF chroma uses the selected tile's luma multipliers and truncated reconstructed luma. Frequency bands use the sum of normalized row and column indices in eighths. The aggregate includes channel energy, local error moments, contrast normalization, zero counts, transform area and departure from default HF correlation. The model approximates perceptual distortion before spatial filtering. It cannot certify the final score.
