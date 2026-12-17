# jpxl-cli

Command-line front end for [JPXL](https://github.com/liminalism/JPXL) — a clean-room, pure-Rust **JPEG XL (ISO/IEC 18181)** encoder, decoder, and lossless JPEG-1 transcoder. No C dependencies, 100% conformant on the official ISO/IEC 18181-3 test suite (40/40).

## Install

```sh
cargo install jpxl-cli   # installs the `jpxl` binary
```

## Usage

```sh
# Lossless Modular encode (default; preserves 8/16-bit RGB, RGBA, and greyscale)
jpxl encode photo.png                           # -> photo.jxl
jpxl encode --effort 7 screenshot.png out.jxl   # higher lossless density

# Lossy VarDCT to a verified minimum SSIMULACRA2 score (text/UI routing on by default)
jpxl encode --quality photo.jpg                 # Balanced default (85)
jpxl encode --quality 90 photo.jpg out.jxl
jpxl encode --quality --effort fast photo.jpg   # Fast default (70)
jpxl encode --quality 85 --no-text-routing photo.png out.jxl
jpxl encode --quality 85 --perceptual-metric hybrid photo.png out.jxl

# Lossless JPEG-1 recompression & byte-exact reconstruction
jpxl encode --lossless-jpeg photo.jpg photo.jxl
jpxl decode photo.jxl restored.jpg              # auto-reconstructs exact JPEG when `jbrd` is present
jpxl decode --reconstruct-jpeg photo.jxl restored.jpg

# Decode stills, opt-in HDR display tone mapping, animations, previews, and inspect
jpxl decode photo.jxl                           # -> photo.png
jpxl decode --tone-map rec2408 --display-nits 250 hdr.jxl sdr.png
jpxl decode --frame 0 anim.jxl first.png
jpxl decode --all-frames anim.jxl frames/
jpxl decode --preview with_preview.jxl preview.png
jpxl info photo.jxl
```

- **Optional output path:** omitted, `encode` writes `<in>.jxl` and `decode` writes `<in>.png` beside the input, refusing to overwrite an unnamed file. `-` reads stdin or writes stdout (pass `--format` when piping).
- **Quality contract:** `--quality N` (`0..=100`, `100` = lossless) is a minimum verified SSIMULACRA2 score on the reconstructed pixels — not a Butteraugli distance like `cjxl -d`.
- **Transparency:** alpha channels are preserved natively by default on both lossless and lossy paths (`--background '#ffffff'` optionally flattens against a solid colour).
- **Formats:** PNG, JPEG, WebP, TIFF, BMP, GIF, ICO, TGA, QOI, PGM, and PPM (16-bit preserved on PNG, TIFF, and PNM).

Run `jpxl --help` for everyday options and `jpxl --help-advanced` for research, comparison, and calibration controls. See the [repository README](https://github.com/liminalism/JPXL#readme) for benchmarks and conformance details.

## License

MIT.
