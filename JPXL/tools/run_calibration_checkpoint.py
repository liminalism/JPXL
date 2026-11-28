#!/usr/bin/env python3
"""Self-contained deterministic calibration checkpoint runner (C1 / C2).

Generates a diverse multi-regime P6 PPM corpus under `.agent/scratch/` using
only the Python standard library, sweeps the current `jpxl` binary across both
fixed-quantizer (`calibrate_initial_rung.py`) and full quality-ladder
(`quality_oracle_labels.py` + `quality_predictor_v2.py`) endpoints, and
regenerates:
  - `crates/jpxl-encode-policy/src/quality_predictor.rs`
  - `crates/jpxl-encode-policy/src/quality_predictor_v2.rs`
  - `crates/jpxl-encode-policy/src/quality_predictor_cases.rs`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

WEIGHTS_MAP = {
    "ln_luma_q10": 1.0,
    "ln_luma_q50": 1.0,
    "ln_luma_q90": 1.0,
    "ln_chroma_q50": 1.5,
    "flat_fraction": 0.5,
    "ln_edge_proxy": 1.0,
    "log2_pixels": 0.5,
    "grayscale": 1.0,
    "chroma_ac_ratio": 0.5,
    "dc_variance_y": 1.0,
    "directional_asymmetry": 0.5,
    "high_low_ratio": 2.0,
    "ln_ac_y_mean": 1.5,
    "ln_ac_y_q50": 1.0,
    "ln_ac_y_q90": 1.0,
    "ln_ac_y_q99": 1.0,
    "near_zero_frac_1e2": 1.0,
    "near_zero_frac_1e3": 1.5,
    "pa_share_chroma_critical": 1.0,
    "pa_share_texture": 1.5,
    "pa_noise_q90": 1.0,
    "pa_ln_noise": 1.0,
}


def clamp_u8(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(v + 0.5)


def prng_step(state: int) -> int:
    return (state * 1664525 + 1013904223) & 0xFFFFFFFF


def write_ppm(path: Path, width: int, height: int, rgb: bytearray) -> str:
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    payload = header + bytes(rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def gen_scene(kind: str, width: int, height: int, seed: int) -> bytearray:
    buf = bytearray(width * height * 3)
    state = (seed * 0x9E3779B9 + 0x1234567) & 0xFFFFFFFF
    idx = 0
    inv_w = 1.0 / max(width - 1, 1)
    inv_h = 1.0 / max(height - 1, 1)

    for y in range(height):
        fy = y * inv_h
        sy1 = math.sin(fy * math.pi * 2.0 + seed * 0.3)
        sy2 = math.cos(fy * math.pi * 7.0 + seed * 0.7)
        for x in range(width):
            fx = x * inv_w
            state = prng_step(state)
            u = ((state >> 8) / 16777216.0) - 0.5

            if kind == "solid_flat":
                base = 96.0 + (seed % 5) * 24.0
                r = g = b = base
                if seed % 2 == 1:
                    r += 18.0
                    b -= 14.0
            elif kind == "smooth_gradient":
                r = 30.0 + 190.0 * fx + u * 0.6
                g = 45.0 + 160.0 * fy + u * 0.6
                b = 180.0 - 110.0 * fx + 50.0 * fy + u * 0.6
            elif kind == "vignette_pastel":
                dx = fx - 0.5
                dy = fy - 0.5
                rad = math.sqrt(dx * dx + dy * dy)
                v = 235.0 - 150.0 * min(rad * 1.4, 1.0)
                r = v + 14.0 * sy1
                g = v - 6.0 * math.cos(fx * 4.0)
                b = v + 18.0 * (1.0 - fy)
            elif kind == "photo_natural":
                low = (
                    0.50
                    + 0.22 * math.sin(fx * 5.0 + sy1)
                    + 0.14 * math.cos(fy * 6.0 - fx * 3.0)
                )
                mid = 0.06 * math.sin(fx * 23.0 + fy * 17.0) + 0.04 * sy2 * math.cos(fx * 31.0)
                # Include flat sky top + structured foreground + mild sensor grain
                if fy < 0.22:
                    tex = u * (2.5 + (seed % 3))
                    r = (0.35 + 0.30 * (1.0 - fy)) * 255.0 + tex
                    g = (0.52 + 0.25 * (1.0 - fy)) * 255.0 + tex
                    b = (0.78 + 0.15 * (1.0 - fy)) * 255.0 + tex
                else:
                    grain = u * (5.0 + 4.0 * (seed % 4))
                    val = (low + mid) * 255.0
                    r = val * (1.06 if (x + seed * 11) % 64 < 32 else 0.94) + grain
                    g = val + grain * 0.9
                    b = val * 0.88 + 18.0 * sy1 + grain * 1.1
            elif kind == "step_edge_flat":
                # Sharp high-contrast silhouettes on flat background
                in_box = (0.22 <= fx <= 0.76 and 0.18 <= fy <= 0.82) or (
                    (fx - 0.35) ** 2 + (fy - 0.45) ** 2 < 0.035
                )
                if in_box:
                    r = 28.0 + 12.0 * fx + u * 1.5
                    g = 34.0 + 15.0 * fy + u * 1.5
                    b = 46.0 + u * 1.5
                else:
                    r = 218.0 + 18.0 * (1.0 - fy)
                    g = 224.0 + 14.0 * (1.0 - fy)
                    b = 236.0
            elif kind == "fine_texture_noise":
                amp = 28.0 + 22.0 * (seed % 3)
                wave = 128.0 + 35.0 * math.sin(fx * 41.0) * math.cos(fy * 37.0)
                state2 = prng_step(state ^ 0xA5A5A5A5)
                u2 = ((state2 >> 8) / 16777216.0) - 0.5
                state3 = prng_step(state2 ^ 0x5A5A5A5A)
                u3 = ((state3 >> 8) / 16777216.0) - 0.5
                r = wave + u * amp * 2.0
                g = wave + u2 * amp * 1.8
                b = wave + u3 * amp * 2.1
            elif kind == "grayscale_photo":
                lum = (
                    118.0
                    + 65.0 * math.sin(fx * 4.2 + seed)
                    + 32.0 * math.cos(fy * 6.5)
                    + (0.0 if fy < 0.18 else 16.0 * math.sin(fx * 29.0 + fy * 21.0))
                    + (u * 1.5 if fy < 0.18 else u * 9.0)
                )
                if 0.45 < fx < 0.55 and 0.25 < fy < 0.75:
                    lum = 32.0 + u * 3.0
                r = g = b = lum
            elif kind == "ui_text_diagram":
                dark = (seed % 2) == 1
                bg = 24.0 if dark else 248.0
                fg = 235.0 if dark else 22.0
                r = g = b = bg
                # Title bar & sidebar
                if y < 28:
                    r, g, b = (42.0, 92.0, 188.0)
                elif x < 48:
                    r = g = b = (36.0 if dark else 232.0)
                # Crisp text-like horizontal glyph strokes
                elif 44 <= y < height - 20 and (y % 18) in (2, 3, 5, 6, 7, 9):
                    col_mod = (x + (y // 18) * 13) % 47
                    if col_mod < 34 and ((x * 7 + y * 3) % 5 != 0):
                        if (y // 18) % 4 == 1:
                            r, g, b = (200.0, 48.0, 48.0)
                        else:
                            r = g = b = fg
            elif kind == "vivid_chroma":
                sector = int((fx * 3.0 + fy * 2.0 + seed * 0.2) * 2.0) % 6
                sat_wave = 0.75 + 0.22 * math.sin(fx * 19.0 + fy * 15.0)
                pal = [
                    (240.0, 35.0, 45.0),
                    (35.0, 215.0, 65.0),
                    (40.0, 85.0, 245.0),
                    (245.0, 210.0, 25.0),
                    (220.0, 40.0, 215.0),
                    (25.0, 220.0, 225.0),
                ][sector]
                r = pal[0] * sat_wave + u * 8.0
                g = pal[1] * sat_wave + u * 8.0
                b = pal[2] * sat_wave + u * 8.0
            else:
                r = g = b = 128.0

            buf[idx] = clamp_u8(r)
            buf[idx + 1] = clamp_u8(g)
            buf[idx + 2] = clamp_u8(b)
            idx += 3
    return buf


CORPUS_SPEC = [
    # (id, family_id, class, split, kind, w, h, seed)
    ("cal_solid_01", "fam_solid_1", "synthetic", "calibration", "solid_flat", 192, 144, 1),
    ("dev_solid_02", "fam_solid_2", "synthetic", "development", "solid_flat", 256, 192, 2),
    ("cal_grad_01", "fam_grad_1", "gradient", "calibration", "smooth_gradient", 256, 192, 3),
    ("dev_grad_02", "fam_grad_2", "gradient", "development", "smooth_gradient", 384, 256, 4),
    ("cal_vig_01", "fam_vig_1", "gradient", "calibration", "vignette_pastel", 320, 240, 5),
    ("dev_vig_02", "fam_vig_2", "gradient", "development", "vignette_pastel", 256, 256, 6),
    ("cal_photo_01", "fam_photo_1", "photo", "calibration", "photo_natural", 320, 240, 10),
    ("cal_photo_02", "fam_photo_2", "photo", "calibration", "photo_natural", 512, 384, 11),
    ("cal_photo_03", "fam_photo_3", "photo", "calibration", "photo_natural", 640, 480, 12),
    ("dev_photo_04", "fam_photo_4", "photo", "development", "photo_natural", 384, 256, 13),
    ("dev_photo_05", "fam_photo_5", "photo", "development", "photo_natural", 640, 480, 14),
    ("dev_photo_06", "fam_photo_6", "photo", "development", "photo_natural", 1024, 768, 15),
    ("cal_edge_01", "fam_edge_1", "edge", "calibration", "step_edge_flat", 256, 192, 20),
    ("cal_edge_02", "fam_edge_2", "edge", "calibration", "step_edge_flat", 384, 256, 21),
    ("dev_edge_03", "fam_edge_3", "edge", "development", "step_edge_flat", 320, 240, 22),
    ("cal_tex_01", "fam_tex_1", "texture", "calibration", "fine_texture_noise", 256, 192, 30),
    ("cal_tex_02", "fam_tex_2", "texture", "calibration", "fine_texture_noise", 384, 256, 31),
    ("dev_tex_03", "fam_tex_3", "texture", "development", "fine_texture_noise", 320, 240, 32),
    ("cal_gray_01", "fam_gray_1", "grayscale", "calibration", "grayscale_photo", 256, 192, 40),
    ("dev_gray_02", "fam_gray_2", "grayscale", "development", "grayscale_photo", 384, 256, 41),
    ("cal_ui_01", "fam_ui_1", "text_ui", "calibration", "ui_text_diagram", 320, 240, 50),
    ("dev_ui_02", "fam_ui_2", "text_ui", "development", "ui_text_diagram", 384, 256, 51),
    ("cal_vivid_01", "fam_vivid_1", "saturated", "calibration", "vivid_chroma", 256, 192, 60),
    ("dev_vivid_02", "fam_vivid_2", "saturated", "development", "vivid_chroma", 384, 256, 61),
    # Blind holdout families
    ("hold_photo_01", "fam_hold_1", "photo", "ext-holdout", "photo_natural", 320, 240, 70),
    ("hold_edge_01", "fam_hold_2", "edge", "ext-holdout", "step_edge_flat", 256, 192, 71),
    ("hold_tex_01", "fam_hold_3", "texture", "ext-holdout", "fine_texture_noise", 256, 192, 72),
    ("hold_ui_01", "fam_hold_4", "text_ui", "ext-holdout", "ui_text_diagram", 320, 240, 73),
]


def run_checked(cmd: list[str], cwd: Path) -> str:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jpxl", required=True, help="Path to compiled jpxl binary")
    ap.add_argument("--work-dir", required=True, help="Scratch directory under .agent/scratch/")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    jpxl_dir = Path(__file__).resolve().parent.parent
    repo_root = jpxl_dir.parent
    work_dir = Path(args.work_dir).resolve()
    images_dir = work_dir / "images"
    raw_sweep_dir = work_dir / "oracle_raw"
    fixed_work_dir = work_dir / "fixed_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    jpxl_bin = str(Path(args.jpxl).resolve())

    manifest_images = []
    transform_map = {}
    for img_id, fam_id, klass, split, kind, w, h, seed in CORPUS_SPEC:
        rel_path = f"images/{img_id}.ppm"
        ppm_path = work_dir / rel_path
        sha = write_ppm(ppm_path, w, h, gen_scene(kind, w, h, seed))
        manifest_images.append(
            {
                "id": img_id,
                "family_id": fam_id,
                "class": klass,
                "split": split,
                "path": rel_path,
                "sha256": sha,
            }
        )
        feat_out = run_checked(
            [jpxl_bin, "features", str(ppm_path), "--json", "--transform-summary"],
            cwd=jpxl_dir,
        )
        parsed = json.loads(feat_out.strip())
        transform_map[img_id] = parsed["transform_features"]

    manifest_path = work_dir / "quality-corpus.json"
    manifest_path.write_text(
        json.dumps({"schema": "jpxl.codec-corpus/1", "images": manifest_images}, indent=2) + "\n",
        encoding="utf-8",
    )
    tf_path = work_dir / "transform_features.json"
    tf_path.write_text(json.dumps(transform_map, indent=2) + "\n", encoding="utf-8")
    weights_path = work_dir / "case_weights.json"
    weights_path.write_text(json.dumps(WEIGHTS_MAP, indent=2) + "\n", encoding="utf-8")

    # 1. Fixed-quantizer initial-rung table (`quality_predictor.rs`)
    fixed_sweep_jsonl = work_dir / "fixed_sweep.jsonl"
    run_checked(
        [
            sys.executable,
            str(jpxl_dir / "tools" / "calibrate_initial_rung.py"),
            "sweep",
            "--manifest",
            str(manifest_path),
            "--testset-root",
            str(work_dir),
            "--jpxl",
            jpxl_bin,
            "--out",
            str(fixed_sweep_jsonl),
            "--workdir",
            str(fixed_work_dir),
            "--split",
            "calibration",
        ],
        cwd=jpxl_dir,
    )
    run_checked(
        [
            sys.executable,
            str(jpxl_dir / "tools" / "calibrate_initial_rung.py"),
            "fit",
            str(fixed_sweep_jsonl),
            "--out",
            str(jpxl_dir / "crates" / "jpxl-encode-policy" / "src" / "quality_predictor.rs"),
            "--report",
            str(work_dir / "initial_rung_report.md"),
        ],
        cwd=jpxl_dir,
    )

    # 2. Full production quality-ladder oracle sweep
    run_checked(
        [
            sys.executable,
            str(jpxl_dir / "tools" / "quality_oracle_labels.py"),
            "sweep",
            "--manifest",
            str(manifest_path),
            "--jpxl",
            jpxl_bin,
            "--out-dir",
            str(raw_sweep_dir),
            "--splits",
            "calibration",
            "development",
            "ext-holdout",
            "--threads",
            str(args.threads),
            "--coarse-ratio",
            "2.2",
            "--refine-points",
            "2",
            "--refine-rounds",
            "1",
            "--force",
        ],
        cwd=jpxl_dir,
    )
    labels_jsonl = work_dir / "oracle_labels.jsonl"
    run_checked(
        [
            sys.executable,
            str(jpxl_dir / "tools" / "quality_oracle_labels.py"),
            "labels",
            "--manifest",
            str(manifest_path),
            "--sweep-dir",
            str(raw_sweep_dir),
            "--output",
            str(labels_jsonl),
        ],
        cwd=jpxl_dir,
    )

    # 3. Train knot predictor (`quality_predictor_v2.rs`)
    run_checked(
        [
            sys.executable,
            str(jpxl_dir / "tools" / "quality_predictor_v2.py"),
            "train",
            "--labels",
            str(labels_jsonl),
            "--repo-root",
            str(repo_root),
            "--feature-sets",
            "source",
            "source+transform",
            "--transform-features",
            str(tf_path),
            "--sweep-dir",
            str(raw_sweep_dir),
            "--blind-split",
            "ext-holdout",
            "--emit-feature-set",
            "source+transform",
            "--rust-out",
            str(jpxl_dir / "crates" / "jpxl-encode-policy" / "src" / "quality_predictor_v2.rs"),
            "--report-out",
            str(work_dir / "qpv2_report.json"),
        ],
        cwd=jpxl_dir,
    )

    # 4. Train kNN case table (`quality_predictor_cases.rs`)
    run_checked(
        [
            sys.executable,
            str(jpxl_dir / "tools" / "quality_predictor_v2.py"),
            "train-cases",
            "--labels",
            str(labels_jsonl),
            "--transform-features",
            str(tf_path),
            "--feature-set",
            "source+transform+preanalysis",
            "--weights",
            str(weights_path),
            "--k",
            "3",
            "--neighbour-ratio",
            "3.0",
            "--spread-fallback",
            "0.9",
            "--blind-split",
            "ext-holdout",
            "--repo-root",
            str(repo_root),
            "--rust-out",
            str(jpxl_dir / "crates" / "jpxl-encode-policy" / "src" / "quality_predictor_cases.rs"),
            "--report-out",
            str(work_dir / "qpv2_cases_report.json"),
        ],
        cwd=jpxl_dir,
    )

    run_checked(["cargo", "fmt", "-p", "jpxl-encode-policy"], cwd=jpxl_dir)
    print("Calibration checkpoint completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
