# `BlendingInfo.clamp` guard when `num_extra == 0` (Table F.7)

Date: 2026-12-17. Status: frozen.

## 1. Question

When `num_extra == 0` (`extra == false`), which `BlendMode` values (Table F.8)
serialize the `clamp` bit in `BlendingInfo` (18181-1 Table F.7)?

## 2. Preregistered gate

* **Context:** ISO/IEC 18181-1:2024 Table F.7 prints `extra` outside the
  parentheses for all three clamping modes (`kBlend`, `kMulAdd`, `kMul`), while
  F.2 specifies that `kMul` clamps `new_sample` directly without consulting any
  extra channel. GitHub issue #4 reported that `mul_no_extra_channels` (added
  in `libjxl/conformance` PR #48) failed in `jpxl-decode` with
  `bitstream error: out of bounds: 1 bit(s) requested at bit position 0`.
* **Gate:** For each non-`kReplace` mode (`kAdd`, `kBlend`, `kMulAdd`, `kMul`)
  on a 2-frame 8x8 Modular RGB stream with `num_extra == 0`, probe the oracle
  with and without a 1-bit `clamp` field immediately after `mode` (before
  `source = 1` and `is_last = true`). Exactly one bit-layout per mode must
  succeed in `djxl` with exit code 0 while the opposite layout fails.

## 3. Method

* **Oracle binary:** `JPXL/tools/oracle-bin/djxl.exe` — `JPEG XL decoder v0.13.0 196a43d9 [_AVX2_,SSE4,SSE2] {GNU 16.1.0}`
  * SHA-256: `5BD1C808C3ABAC22C47E6FCF40154E116668DE8830143E69E25FE9E670A52678`
* **Base input:** `mul_no_extra_channels/input.jxl` from `libjxl/conformance`
  PR #48 (32 bytes; 8x8 8-bit Modular RGB, 0 extra channels, frame 0 constant
  128 `kReplace` saved to ref 1, frame 1 constant 128 `kMul` from ref 1).
  * `input.jxl` SHA-256: `9C25489B645C9715DE1CF7D9B27360AE982401E350622EF0FE46368B369592EE`
  * `reference_image.npy` SHA-256: `FF062D75FBCBF1D75BC99D13549B08202EF401F3150E3AED7CD015B711BA509B`
* **Probe harness:** `.agent/scratch/probe_blending.py` reconstructed frame 1's
  `FrameHeader` (verified bit-identical to `input.jxl` for `kMul` + `clamp = 0`)
  varying `mode` and the optional fields before `source = 1, is_last = 1`, then
  invoked `djxl.exe <probe.jxl> <probe.ppm>` on each variant.
* **Host:** Windows x86_64.

## 4. Raw results

```text
orig_verify              rc=0 first_rgb=[64, 65, 64]
kMul_with_clamp0         rc=0 first_rgb=[64, 65, 64]
kMul_with_clamp1         rc=0 first_rgb=[64, 65, 64]
kMul_no_clamp            rc=1 stderr=DecompressJxlToPackedPixelFile failed
kAdd_no_clamp            rc=0 first_rgb=[255, 255, 255]
kAdd_with_clamp0         rc=1 stderr=DecompressJxlToPackedPixelFile failed
kBlend_no_clamp          rc=0 first_rgb=[128, 128, 128]
kBlend_with_clamp0       rc=1 stderr=DecompressJxlToPackedPixelFile failed
kBlend_with_clamp1       rc=1 stderr=DecompressJxlToPackedPixelFile failed
kBlend_alpha0_clamp0     rc=1 stderr=DecompressJxlToPackedPixelFile failed
kMulAdd_no_clamp         rc=0 first_rgb=[255, 255, 255]
kMulAdd_with_clamp0      rc=1 stderr=DecompressJxlToPackedPixelFile failed
kMulAdd_with_clamp1      rc=1 stderr=DecompressJxlToPackedPixelFile failed
kMulAdd_alpha0_clamp0    rc=1 stderr=DecompressJxlToPackedPixelFile failed
```

Separately, bit-level trace of `mul_no_extra_channels/input.jxl` (bytes 18..31)
explains the exact error reported in issue #4: skipping the 1-bit `clamp` field
shifted `source` by 1 bit (`0b10` instead of `0b01`), shifted `is_last` onto
the MSB of `source` (`0` instead of `1`), and caused `jpxl-decode` to attempt
to read a nonexistent third frame at byte 32 (EOF), failing with
`out of bounds: 1 bit(s) requested at bit position 0`.

## 5. Conclusion

Against `djxl` v0.13.0 and `libjxl/conformance` PR #48, the wire condition for
`BlendingInfo.clamp` is:

```text
(extra and (mode == kBlend or mode == kMulAdd)) or mode == kMul
```

That is: `clamp` is gated on `extra` only for the alpha-using modes (`kBlend`,
`kMulAdd`), and is always present for `kMul`. This matches F.2's semantics
(`kMul` clamps `new_sample`, which requires no extra channel) and shows that
Table F.7's printed parenthesization (`extra and (mode == kBlend or mode ==
kMulAdd or mode == kMul)`) disagrees with both `djxl` and the official
conformance suite.

Note what this does *not* establish: this probe did not change JPXL's refusal
of `kBlend`/`kMulAdd` during compositing when `num_extra == 0` (the probe
shows `djxl` treats missing alpha as 1.0 there, which is outside issue #4).

## 6. Consequences

* Added `BlendMode::reads_clamp(self, extra: bool) -> bool` in
  `JPXL/crates/jpxl-decode/src/frame/blending.rs` and switched
  `read_blending_info` from `extra && mode.uses_clamp()` to
  `mode.reads_clamp(extra)`.
* Added unit tests in `JPXL/crates/jpxl-decode/src/frame/blending.rs`, a
  clean-room 2-frame end-to-end test in `JPXL/crates/jpxl-decode/src/decode.rs`
  (covering both `clamp = false` and `clamp = true` on `kMul` without extra
  channels), and `corpus_mul_no_extra_channels` in
  `JPXL/crates/jpxl-decode/tests/e2e_alpha.rs`.
* Verified `jpxl decode` succeeds on `mul_no_extra_channels/input.jxl` and
  matches the expected `(128/255)^2 = 0.25196466` (`64/255`) output.
