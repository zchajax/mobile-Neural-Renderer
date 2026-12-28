#!/usr/bin/env python3
"""
Mobile Neural Renderer (MNR) Automated Visual, Temporal Flicker & GPU Budget Regression Runner.

Catches rendering regressions BEFORE interactive review or git commits:
  1. Multi-scene visual matrix (Sponza 2F corridor, Sponza Nave 17.4h & Dawn, Cornell Box, Studio NSS, Materials)
     stitched into a single labeled contact_sheet.png for rapid visual inspection.
  2. Quantitative AO / GI sanity gates:
     - Grazing flat-plane AO self-occlusion check (p75 >= 0.96 -> open floors/walls must stay pure white)
     - Contact crevice contrast check (p02 <= 0.80 -> corners must show crisp occlusion)
     - GTAO on/off differential check (verifies AO modulates indirect GI crevices cleanly)
     - Dynamic range / non-black / non-blown-out frame checks across all views
  3. Multi-frame temporal flicker gate (consecutive frames f10..f13 on Sponza 2F corridor):
     - Catches 60Hz noise boiling, missing history reprojection, and Halton sub-pixel edge shimmer
       across AO (with & without jitter), Indirect GI, and Final Composite views.
  4. Optional 4K (3840x2160 @ 0.50x) GPU per-pass & DirectML (Ext RT) budget check (--full).

Usage:
  python python/verify_renderer.py              # Quick visual + flicker + sanity regression (~12s)
  python python/verify_renderer.py --full       # Full regression including 4K GPU + DirectML benchmark (~25s)
  python python/verify_renderer.py --keep-out   # Keep contact_sheet.png & individual captures in out_dir
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw


SPONZA_2F_CAM = "-4.0,4.6,-4.2,4.5,95.0,6.0"
SPONZA_EAST_CAM = "5.5,1.6,0.2,4.2,-55.0,10.0"
TRACE_TOKEN_RE = re.compile(r'(\w+)=(?:"([^"]*)"|(\S+))')


def parse_exec_traces(stdout: str, feature: Optional[str] = None) -> List[Dict[str, str]]:
    traces: List[Dict[str, str]] = []
    for line in stdout.splitlines():
        pos = line.find("MNR_EXEC_TRACE ")
        if pos < 0:
            continue
        kv: Dict[str, str] = {}
        for m in TRACE_TOKEN_RE.finditer(line[pos + len("MNR_EXEC_TRACE "):]):
            kv[m.group(1)] = m.group(2) if m.group(2) is not None else m.group(3)
        if feature is None or kv.get("feature") == feature:
            traces.append(kv)
    return traces


def last_trace(stdout: str, feature: str) -> Dict[str, str]:
    traces = parse_exec_traces(stdout, feature)
    return traces[-1] if traces else {}


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-10 else float(-10.0 * np.log10(mse))


def run_capture(exe: Path, out_png: Path, extra_args: List[str],
                width: int = 1280, height: int = 720, scale: float = 0.5, frames: int = 12) -> str:
    cmd = [
        str(exe), "--headless",
        "--width", str(width), "--height", str(height),
        "--scale", str(scale), "--frames", str(frames),
        *extra_args,
        "--screenshot", str(out_png),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Capture failed ({out_png.name}):\n{res.stdout}")
    return res.stdout


def load_rgb01(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def build_contact_sheet(tiles: List[Tuple[str, Path]], out_path: Path, cols: int = 4,
                        tile_w: int = 640, tile_h: int = 360) -> None:
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, png_path) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * tile_h
        im = Image.open(png_path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        sheet.paste(im, (x0, y0))
        # High-contrast label badge in top-left corner of each tile
        badge_w = min(tile_w - 8, max(160, len(label) * 7 + 16))
        draw.rectangle([x0 + 4, y0 + 4, x0 + 4 + badge_w, y0 + 24], fill=(12, 16, 22))
        draw.text((x0 + 10, y0 + 8), label, fill=(235, 245, 255))
    sheet.save(out_path)


def check_gate(failures: List[str], name: str, passed: bool, detail: str) -> None:
    tag = "PASS" if passed else "FAIL"
    print(f"  [{tag}] {name:42s} | {detail}")
    if not passed:
        failures.append(f"{name}: {detail}")


def measure_flicker(exe: Path, work_dir: Path, tag: str, extra_args: List[str],
                    frames: Tuple[int, ...] = (10, 11, 12, 13)) -> Tuple[float, float, float, float]:
    imgs = []
    for f in frames:
        p = work_dir / f"flicker_{tag}_f{f}.png"
        run_capture(exe, p, extra_args, frames=f)
        imgs.append(load_rgb01(p))
    means, p99s, maxs, gt03s = [], [], [], []
    for i in range(len(imgs) - 1):
        d = np.abs(imgs[i + 1] - imgs[i])
        means.append(float(d.mean()))
        p99s.append(float(np.percentile(d, 99)))
        maxs.append(float(d.max()))
        gt03s.append(float((d > 0.03).mean() * 100.0))
    return max(means), max(p99s), max(maxs), max(gt03s)


def run_benchmark_4k(exe: Path, out_dir: Path, backend: str, extra_args: List[str]) -> Dict[str, float]:
    cmd = [
        str(exe), "--headless",
        "--width", "3840", "--height", "2160", "--scale", "0.5", "--frames", "30",
        "--scene", "sponza", "--tod-hour", "17.4",
        "--gi-backend", backend, *extra_args,
        "--benchmark", str(out_dir),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    csv_path = out_dir / "benchmark_frames.csv"
    if res.returncode != 0 or not csv_path.exists():
        raise RuntimeError(f"4K benchmark ({backend}) failed:\n{res.stdout}")
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["warmup"] == "0"]
    avg: Dict[str, float] = {}
    for k in rows[0].keys():
        if k in ("frame", "warmup"):
            continue
        vals = [float(r[k]) for r in rows]
        avg[k] = sum(vals) / len(vals)
    return avg


def main() -> int:
    parser = argparse.ArgumentParser(description="MNR automated visual, flicker & mobile GPU regression test.")
    parser.add_argument("--exe", default="build/windows/Release/MobileNeuralRenderer.exe",
                        help="Path to MobileNeuralRenderer executable")
    parser.add_argument("--out-dir", default="",
                        help="Output directory for contact sheet & logs (default: temporary dir)")
    parser.add_argument("--full", action="store_true",
                        help="Also run 4K (3840x2160 @ 0.50x) GPU Fallback & DirectML (Ext RT) benchmarks")
    parser.add_argument("--keep-out", action="store_true",
                        help="Keep output directory after completion (implied when --out-dir is set)")
    args = parser.parse_args()

    exe = Path(args.exe).resolve()
    if not exe.exists():
        print(f"ERROR: Executable not found: {exe}", file=sys.stderr)
        return 2

    cleanup_tmp = False
    if args.out_dir:
        work_dir = Path(args.out_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="mnr_verify_"))
        cleanup_tmp = not args.keep_out

    failures: List[str] = []
    try:
        print("=== 1. Multi-Scene Visual Matrix Capture ===")
        cases: List[Tuple[str, str, List[str]]] = [
            ("Sponza 2F | AO",           "sponza_2f_ao.png",       ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--gi-backend", "gpu", "--view", "ao"]),
            ("Sponza 2F | GI + GTAO",    "sponza_2f_gi.png",       ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--gi-backend", "gpu", "--view", "gi"]),
            ("Sponza 2F | GI No-GTAO",   "sponza_2f_gi_noao.png",  ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--gi-backend", "gpu", "--no-gtao", "--view", "gi"]),
            ("Sponza 2F | Final",        "sponza_2f_final.png",    ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--gi-backend", "gpu", "--view", "final"]),
            ("Sponza 17.4h | AO",        "sponza_nave_ao.png",     ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "gpu", "--view", "ao"]),
            ("Sponza 17.4h | Final",     "sponza_nave_final.png",  ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "gpu", "--view", "final"]),
            ("Sponza 17.4h | GI Split",  "sponza_gi_split.png",    ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "dml", "--gi-split"]),
            ("Sponza 06.5h Dawn | Final","sponza_dawn_final.png",  ["--scene", "sponza", "--tod-hour", "6.5",  "--gi-backend", "gpu", "--view", "final"]),
            ("Sponza 19.5h Night | GI",  "sponza_night_gi.png",    ["--scene", "sponza", "--tod-hour", "19.5", "--gi-backend", "dml", "--view", "gi"]),
            ("Sponza East 16.7h | GI",   "sponza_east_gi.png",     ["--scene", "sponza", "--tod-hour", "16.67", "--cam", SPONZA_EAST_CAM, "--gi-backend", "dml", "--view", "gi"]),
            ("Cornell | AO",             "cornell_ao.png",         ["--scene", "cornell", "--gi-backend", "gpu", "--view", "ao"]),
            ("Cornell | GI + GTAO",      "cornell_gi.png",         ["--scene", "cornell", "--gi-backend", "gpu", "--view", "gi"]),
            ("Cornell | Specular IBL",   "cornell_ibl.png",        ["--scene", "cornell", "--gi-backend", "gpu", "--view", "ibl"]),
            ("Cornell | Final",          "cornell_final.png",      ["--scene", "cornell", "--gi-backend", "gpu", "--view", "final"]),
            ("Studio NSS | AO",          "nss_ao.png",             ["--scene", "nss", "--view", "ao"]),
            ("Studio NSS | Opt-in NSS",  "nss_final.png",          ["--scene", "nss", "--mode", "upscale", "--view", "final"]),
            ("Materials | Specular IBL", "materials_ibl.png",      ["--scene", "materials", "--view", "ibl"]),
            ("Materials | Final",        "materials_final.png",    ["--scene", "materials", "--view", "final"]),
            ("TexLab 12x | Raw PBR",     "texlab_raw.png",         ["--scene", "texlab", "--tex-mode", "raw", "--view", "final"]),
            ("TexLab 12x | ASTC 6x6",    "texlab_astc6x6.png",     ["--scene", "texlab", "--tex-mode", "astc6x6", "--view", "final"]),
            ("TexLab 12x | Mobile NTC",  "texlab_ntc.png",         ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-backend", "gpu", "--view", "final"]),
            ("TexLab 12x | Raw|NTC",     "texlab_ntc_split.png",   ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-backend", "gpu", "--tex-split"]),
            ("TexLab 12x | ASTC Err10x", "texlab_texerr.png",      ["--scene", "texlab", "--tex-mode", "astc6x6", "--view", "texerr"]),
            ("TexLab 12x | NTC Err10x",  "texlab_ntc_err.png",     ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-backend", "gpu", "--view", "texerr"]),
        ]
        tiles: List[Tuple[str, Path]] = []
        imgs: Dict[str, np.ndarray] = {}
        for label, fname, extra in cases:
            out_p = work_dir / fname
            run_capture(exe, out_p, extra, frames=12)
            tiles.append((label, out_p))
            imgs[fname] = load_rgb01(out_p)

        sheet_path = work_dir / "contact_sheet.png"
        build_contact_sheet(tiles, sheet_path, cols=4)
        print(f"  Saved 4x6 visual contact sheet -> {sheet_path}")

        print("\n=== 2. Quantitative Visual & AO/GI Sanity Gates ===")
        for fname, arr in imgs.items():
            mean_v, std_v = float(arr.mean()), float(arr.std())
            min_mean = 0.015 if fname.endswith("_ibl.png") else 0.04
            ok = np.isfinite(arr).all() and (min_mean <= mean_v <= 0.995) and (std_v >= 0.015)
            check_gate(failures, f"Frame sanity ({fname})", ok, f"mean={mean_v:.3f}, std={std_v:.3f}")

        for ao_name in ("sponza_2f_ao.png", "sponza_nave_ao.png", "cornell_ao.png", "nss_ao.png"):
            gray = imgs[ao_name].mean(axis=2)
            p75 = float(np.percentile(gray, 75))
            p01 = float(np.percentile(gray, 1))
            check_gate(failures, f"AO flat-plane white ({ao_name})", p75 >= 0.96, f"p75={p75:.3f} (need >= 0.96)")
            check_gate(failures, f"AO crevice contrast ({ao_name})", p01 <= 0.82, f"p01={p01:.3f} (need <= 0.82)")

        gi_ao = imgs["sponza_2f_gi.png"]
        gi_noao = imgs["sponza_2f_gi_noao.png"]
        ao_delta = gi_noao - gi_ao
        check_gate(
            failures, "GTAO modulates Indirect GI crevices",
            float(ao_delta.mean()) > 0.002 and float(np.percentile(ao_delta, 99)) > 0.03 and float(np.percentile(ao_delta, 1)) > -0.015,
            f"mean_darkening={ao_delta.mean():.4f}, p99={np.percentile(ao_delta, 99):.4f}, p01={np.percentile(ao_delta, 1):.4f}",
        )

        # Verify emissive ceiling light in Cornell Box is exempt from self-AO (stays ~1.0)
        cornell_emit_ao = float(imgs["cornell_ao.png"][52:86, 560:720].mean())
        check_gate(failures, "Emissive ceiling light AO exempt", cornell_emit_ao >= 0.99, f"mean_ao={cornell_emit_ao:.4f} (need >= 0.99)")

        # Verify A/B GI split left half matches true Direct-Only without bright white crevice/silhouette halos
        direct_ref_p = work_dir / "sponza_direct_ref.png"
        run_capture(exe, direct_ref_p, ["--scene", "sponza", "--tod-hour", "17.4", "--gi", "off", "--no-gtao", "--view", "final"], frames=12)
        direct_ref = load_rgb01(direct_ref_p)
        # Compare opaque left architecture band (avoids translucent pane x=450..600 and center divider x=640)
        split_overshoot = imgs["sponza_gi_split.png"][40:680, 20:420] - direct_ref[40:680, 20:420]
        p99_over = float(np.percentile(split_overshoot, 99))
        check_gate(failures, "GI A/B split left has zero crevice halo", p99_over <= 0.045, f"p99_overshoot={p99_over:.4f} (need <= 0.045)")

        # Verify Night 19:30 TOD switches cleanly to warm corridor lantern bounce (R > G > B, no day leak)
        night_gi = imgs["sponza_night_gi.png"]
        nr, ng, nb = float(night_gi[:, :, 0].mean()), float(night_gi[:, :, 1].mean()), float(night_gi[:, :, 2].mean())
        check_gate(failures, "Night 19:30 GI warm lantern bounce", nr > ng > nb and 0.10 <= night_gi.mean() <= 0.45,
                   f"meanRGB=({nr:.3f},{ng:.3f},{nb:.3f})")

        # Verify Mobile Split-Sum IBL toggle adds crisp specular energy on Material Gallery metallic spheres
        mat_noibl_p = work_dir / "materials_noibl.png"
        run_capture(exe, mat_noibl_p, ["--scene", "materials", "--no-ibl", "--view", "final"], frames=12)
        mat_ibl_diff = imgs["materials_final.png"] - load_rgb01(mat_noibl_p)
        check_gate(
            failures, "Mobile IBL enriches Material Gallery PBR",
            float(mat_ibl_diff.mean()) > 0.02 and float(np.percentile(mat_ibl_diff, 99)) > 0.25,
            f"mean_gain={mat_ibl_diff.mean():.4f}, p99={np.percentile(mat_ibl_diff, 99):.4f}",
        )

        # Verify Cornell Box chrome mirror sphere reflects Left Red Wall (R > G) and Right Green Wall (G > R)
        c_ibl = imgs["cornell_ibl.png"]
        sphere_left = c_ibl[360:435, 695:740]
        sphere_right = c_ibl[360:435, 760:805]
        l_rg = float(sphere_left[:, :, 0].mean() - sphere_left[:, :, 1].mean())
        r_gr = float(sphere_right[:, :, 1].mean() - sphere_right[:, :, 0].mean())
        check_gate(
            failures, "Cornell chrome sphere box-IBL orientation",
            l_rg > 0.03 and r_gr > 0.03,
            f"left(R-G)={l_rg:+.4f}, right(G-R)={r_gr:+.4f} (both need > +0.03)",
        )

        # Verify TOD actually changes lighting between 06:30 Dawn and 17:40 Golden Hour
        tod_diff = float(np.abs(imgs["sponza_nave_final.png"] - imgs["sponza_dawn_final.png"]).mean())
        check_gate(failures, "TOD sun/GI dynamic shift (6.5h vs 17.4h)", tod_diff > 0.03, f"mean_abs_diff={tod_diff:.4f}")

        # Verify DirectML (External RT), Vulkan FP16, and Vulkan FP32 backend parity + strict execution evidence (SYS-01)
        gi_dml_p = work_dir / "par_dml_sync.png"
        gi_f16_p = work_dir / "par_gpu_fp16.png"
        gi_f32_p = work_dir / "par_gpu_fp32.png"
        gi_qnn_fb_p = work_dir / "par_qnn_fallback.png"
        out_dml = run_capture(exe, gi_dml_p, ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "dml", "--gi-sync", "--view", "gi"], frames=12)
        out_f16 = run_capture(exe, gi_f16_p, ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "gpu", "--view", "gi"], frames=12)
        out_f32 = run_capture(exe, gi_f32_p, ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "gpu", "--no-fp16", "--view", "gi"], frames=12)
        out_qnn_fb = run_capture(exe, gi_qnn_fb_p, ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "qnn", "--view", "gi"], frames=6)
        a_dml, a_f16, a_f32 = load_rgb01(gi_dml_p), load_rgb01(gi_f16_p), load_rgb01(gi_f32_p)
        psnr_dml = compute_psnr(a_dml, a_f32)
        psnr_f16 = compute_psnr(a_f16, a_f32)
        tr_dml = last_trace(out_dml, "gi")
        tr_f16 = last_trace(out_f16, "gi")
        tr_f32 = last_trace(out_f32, "gi")
        tr_qnn = last_trace(out_qnn_fb, "gi")
        check_gate(failures, "Backend parity: DML vs GPU FP32", psnr_dml >= 55.0, f"PSNR={psnr_dml:.2f} dB (need >= 55)")
        check_gate(failures, "Backend parity: GPU FP16 vs GPU FP32", psnr_f16 >= 55.0, f"PSNR={psnr_f16:.2f} dB (need >= 55)")
        check_gate(
            failures, "SYS-01 Strict GI backend hit (DML/FP16/FP32)",
            tr_dml.get("actual") == "onnx_dml" and tr_dml.get("fell_back") == "0" and tr_dml.get("is_hw_npu") == "0"
            and tr_f16.get("actual") == "vulkan_compute" and tr_f16.get("fp16") == "1" and tr_f16.get("fell_back") == "0"
            and tr_f32.get("actual") == "vulkan_compute" and tr_f32.get("fp16") == "0" and tr_f32.get("fell_back") == "0",
            f"dml=({tr_dml.get('actual')},hwNpu={tr_dml.get('is_hw_npu')},fb={tr_dml.get('fell_back')}) "
            f"f16=({tr_f16.get('actual')},fp16={tr_f16.get('fp16')}) f32=({tr_f32.get('actual')},fp16={tr_f32.get('fp16')})",
        )
        check_gate(
            failures, "SYS-01 Explicit GI fallback test (QNN on PC)",
            tr_qnn.get("requested") == "qnn_htp" and tr_qnn.get("actual") == "vulkan_compute"
            and tr_qnn.get("fell_back") == "1" and bool(tr_qnn.get("fallback_reason")),
            f"req={tr_qnn.get('requested')} -> actual={tr_qnn.get('actual')}, fb={tr_qnn.get('fell_back')}, reason='{tr_qnn.get('fallback_reason', '')}'",
        )

        # GI-01 Same-process post-sunset discrete TOD jump regression (18:00 -> 19:30 & 19:30 -> 18:00)
        # Warms up 3-slot AsyncPipelined DML at 18:00 for 10 frames, jumps at frame 10, and verifies BOTH
        # the immediate jump frame (f11) and async recovery frame (f14) match sync reference with zero stale GI!
        gi_ref_195_p = work_dir / "gi_ref_195_sync.png"
        gi_ref_180_p = work_dir / "gi_ref_180_sync.png"
        gi_jump_f0_p = work_dir / "gi_jump_180_to_195_f0.png"
        gi_jump_f3_p = work_dir / "gi_jump_180_to_195_f3.png"
        gi_jump_rev_p = work_dir / "gi_jump_195_to_180_f0.png"
        run_capture(exe, gi_ref_195_p, ["--scene", "sponza", "--tod-hour", "19.5", "--gi-backend", "dml", "--gi-sync", "--view", "gi"], frames=11)
        run_capture(exe, gi_ref_180_p, ["--scene", "sponza", "--tod-hour", "18.0", "--gi-backend", "dml", "--gi-sync", "--view", "gi"], frames=11)
        out_j0 = run_capture(exe, gi_jump_f0_p, ["--scene", "sponza", "--tod-hour", "18.0", "--tod-jump", "10:19.5", "--gi-backend", "dml", "--view", "gi"], frames=11)
        run_capture(exe, gi_jump_f3_p, ["--scene", "sponza", "--tod-hour", "18.0", "--tod-jump", "10:19.5", "--gi-backend", "dml", "--view", "gi"], frames=14)
        run_capture(exe, gi_jump_rev_p, ["--scene", "sponza", "--tod-hour", "19.5", "--tod-jump", "10:18.0", "--gi-backend", "dml", "--view", "gi"], frames=11)
        ref195, ref180 = load_rgb01(gi_ref_195_p), load_rgb01(gi_ref_180_p)
        jmp_f0, jmp_f3, jmp_rev = load_rgb01(gi_jump_f0_p), load_rgb01(gi_jump_f3_p), load_rgb01(gi_jump_rev_p)
        psnr_j0 = compute_psnr(ref195, jmp_f0)
        psnr_j3 = compute_psnr(ref195, jmp_f3)
        psnr_jrev = compute_psnr(ref180, jmp_rev)
        ver_bumped = "discrete lighting version ->" in out_j0
        check_gate(
            failures, "GI-01 Post-sunset jump 18:00->19:30 (same process)",
            psnr_j0 >= 48.0 and psnr_j3 >= 48.0 and ver_bumped,
            f"f0_jump={psnr_j0:.2f} dB, f3_async={psnr_j3:.2f} dB vs sync 19:30 (need >= 48 dB), verBumped={ver_bumped}",
        )
        check_gate(
            failures, "GI-01 Reverse dusk jump 19:30->18:00 (same process)",
            psnr_jrev >= 48.0,
            f"f0_rev_jump={psnr_jrev:.2f} dB vs sync 18:00 (need >= 48 dB)",
        )

        # GI-01 Sub-0.25hr twilight skyTrust gate (18:00 -> 18:12 / 18.20h):
        # Sun is already clamped at horizon (sunDiff == 0) AND |dh| = 0.20 <= 0.25 (no discrete version bump),
        # directly proving shader channels 30..31 skyTrust rejects stale post-sunset GI via 4x4 coplanar infill!
        gi_ref_182_p = work_dir / "gi_ref_182_sync.png"
        gi_twi_p = work_dir / "gi_jump_180_to_182_f0.png"
        run_capture(exe, gi_ref_182_p, ["--scene", "sponza", "--tod-hour", "18.20", "--gi-backend", "dml", "--gi-sync", "--view", "gi"], frames=11)
        out_twi = run_capture(exe, gi_twi_p, ["--scene", "sponza", "--tod-hour", "18.0", "--tod-jump", "10:18.20", "--gi-backend", "dml", "--view", "gi"], frames=11)
        ref182 = load_rgb01(gi_ref_182_p)
        psnr_twi = compute_psnr(ref182, load_rgb01(gi_twi_p))
        psnr_twi_stale = compute_psnr(ref182, ref180)
        twi_ver_bumped = "discrete lighting version ->" in out_twi
        check_gate(
            failures, "GI-01 Sub-0.25hr twilight skyTrust (18:00->18:12)",
            (not twi_ver_bumped) and psnr_twi >= 42.0 and (psnr_twi - psnr_twi_stale) >= 12.0,
            f"f0_twilight={psnr_twi:.2f} dB vs sync 18:12 (stale18:00={psnr_twi_stale:.2f} dB, gain=+{psnr_twi - psnr_twi_stale:.2f} dB), verBumped={twi_ver_bumped}",
        )

        print("\n=== 3. Multi-Frame Temporal Stability (Flicker) Gates (Interactive Defaults) ===")
        m_ao, p99_ao, max_ao, gt_ao = measure_flicker(
            exe, work_dir, "ao_default",
            ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--gi-backend", "dml", "--view", "ao"],
        )
        check_gate(
            failures, "Flicker: Debug AO (Default StdUpscale+DML)",
            m_ao < 0.0001 and max_ao <= 0.005,
            f"mean={m_ao:.5f}, p99={p99_ao:.4f}, max={max_ao:.4f}, >0.03={gt_ao:.3f}%",
        )

        m_gi, p99_gi, max_gi, gt_gi = measure_flicker(
            exe, work_dir, "gi_default",
            ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--gi-backend", "dml", "--view", "gi"],
        )
        check_gate(
            failures, "Flicker: Debug GI (Default StdUpscale+DML)",
            m_gi < 0.0002 and max_gi <= 0.008,
            f"mean={m_gi:.5f}, p99={p99_gi:.4f}, max={max_gi:.4f}, >0.03={gt_gi:.3f}%",
        )

        m_ibl, p99_ibl, max_ibl, gt_ibl = measure_flicker(
            exe, work_dir, "ibl_default",
            ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "dml", "--view", "ibl"],
        )
        check_gate(
            failures, "Flicker: Debug IBL (Default StdUpscale+DML)",
            m_ibl < 0.0005 and p99_ibl <= 0.005,
            f"mean={m_ibl:.5f}, p99={p99_ibl:.4f}, max={max_ibl:.4f}, >0.03={gt_ibl:.3f}%",
        )

        m_fin, p99_fin, max_fin, gt_fin = measure_flicker(
            exe, work_dir, "final_default",
            ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--gi-backend", "dml", "--view", "final"],
        )
        check_gate(
            failures, "Flicker: Final Composite (Default StdUpscale)",
            m_fin < 0.0025 and p99_fin <= 0.025,
            f"mean={m_fin:.5f}, p99={p99_fin:.4f}, max={max_fin:.4f}, >0.03={gt_fin:.3f}%",
        )

        m_nss, p99_nss, max_nss, gt_nss = measure_flicker(
            exe, work_dir, "final_nss",
            ["--scene", "sponza", "--cam", SPONZA_2F_CAM, "--mode", "upscale", "--gi-backend", "dml", "--view", "final"],
        )
        check_gate(
            failures, "Flicker: Final Composite (Opt-in NSS+DML)",
            m_nss < 0.0025 and p99_nss <= 0.025,
            f"mean={m_nss:.5f}, p99={p99_nss:.4f}, max={max_nss:.4f}, >0.03={gt_nss:.3f}%",
        )

        print("\n=== 4. Red-Team Edge-Case & Stability Gates ===")
        # 4a. --no-ibl --view ibl must clear sceneColor cleanly to black (verifies TRANSFER_DST_BIT & clear path)
        noibl_view_p = work_dir / "edge_noibl_view.png"
        run_capture(exe, noibl_view_p, ["--scene", "materials", "--no-ibl", "--view", "ibl"], frames=6)
        noibl_arr = load_rgb01(noibl_view_p)
        check_gate(
            failures, "Edge: --no-ibl --view ibl clears cleanly to black",
            float(noibl_arr.max()) <= 0.01,
            f"max_rgb={noibl_arr.max():.4f} (need <= 0.01)",
        )

        # 4b. --mode off --taa --dump-dataset must read resolved neuralHistory (non-black & finite)
        taa_dump_dir = work_dir / "edge_taa_dump"
        subprocess.run(
            [str(exe), "--headless", "--width", "640", "--height", "360", "--scene", "materials",
             "--mode", "off", "--taa", "--frames", "6", "--dump-dataset", str(taa_dump_dir)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        taa_dumps = sorted(taa_dump_dir.glob("frame_*/neural_output.png"))
        taa_nonblack = False
        taa_mean = 0.0
        if taa_dumps:
            taa_img = load_rgb01(taa_dumps[-1])
            taa_mean = float(taa_img.mean())
            taa_nonblack = taa_mean > 0.05
        check_gate(
            failures, "Edge: --mode off --taa dataset dump non-black",
            taa_nonblack,
            f"dumps={len(taa_dumps)}, mean_rgb={taa_mean:.4f} (need > 0.05)",
        )

        # 4c. Degenerate --width 0 --height 0 must clamp safely without crashing
        zero_p = work_dir / "edge_zero_dim.png"
        run_capture(exe, zero_p, ["--scene", "nss", "--width", "0", "--height", "0", "--view", "final"], frames=3)
        check_gate(
            failures, "Edge: --width 0 --height 0 clamps safely",
            zero_p.exists() and zero_p.stat().st_size > 0,
            f"file_bytes={zero_p.stat().st_size if zero_p.exists() else 0}",
        )

        # 4d. Texture Compression Lab: Close-up Raw vs ASTC 4x4/6x6/8x8 monotonic quality, Static Lighting, & Error Heatmap
        texlab_cam = "-1.1,1.35,-0.1,3.0,0.0,6.0"
        tl_raw_p = work_dir / "texlab_cu_raw.png"
        tl_a4_p = work_dir / "texlab_cu_a4.png"
        tl_a6_p = work_dir / "texlab_cu_a6.png"
        tl_a8_p = work_dir / "texlab_cu_a8.png"
        tl_err_raw_p = work_dir / "texlab_cu_err_raw.png"
        tl_err_a6_p = work_dir / "texlab_cu_err_a6.png"
        run_capture(exe, tl_raw_p, ["--scene", "texlab", "--tex-mode", "raw", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_a4_p, ["--scene", "texlab", "--tex-mode", "astc4x4", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_a6_p, ["--scene", "texlab", "--tex-mode", "astc6x6", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_a8_p, ["--scene", "texlab", "--tex-mode", "astc8x8", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_err_raw_p, ["--scene", "texlab", "--tex-mode", "raw", "--cam", texlab_cam, "--view", "texerr"], scale=1.0, frames=6)
        run_capture(exe, tl_err_a6_p, ["--scene", "texlab", "--tex-mode", "astc6x6", "--cam", texlab_cam, "--view", "texerr"], scale=1.0, frames=6)
        raw_t, a4_t, a6_t, a8_t = load_rgb01(tl_raw_p), load_rgb01(tl_a4_p), load_rgb01(tl_a6_p), load_rgb01(tl_a8_p)
        psnr_a4 = compute_psnr(raw_t, a4_t)
        psnr_a6 = compute_psnr(raw_t, a6_t)
        psnr_a8 = compute_psnr(raw_t, a8_t)
        check_gate(
            failures, "TexLab: ASTC 4x4 > 6x6 > 8x8 quality order",
            psnr_a4 > psnr_a6 + 2.0 and psnr_a6 > psnr_a8 + 1.5 and psnr_a4 >= 44.0,
            f"4x4={psnr_a4:.2f} dB > 6x6={psnr_a6:.2f} dB > 8x8={psnr_a8:.2f} dB",
        )
        # Verify TexLab lighting is 100% static across frames (zero orbiting light drift!)
        tl_raw_f12_p = work_dir / "texlab_cu_raw_f12.png"
        run_capture(exe, tl_raw_f12_p, ["--scene", "texlab", "--tex-mode", "raw", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=12)
        static_diff = float(np.abs(raw_t - load_rgb01(tl_raw_f12_p)).max())
        check_gate(
            failures, "TexLab: Static studio lighting (zero drift)",
            static_diff <= 0.005,
            f"max_frame_diff(f6 vs f12)={static_diff:.5f} (need <= 0.005)",
        )
        err_raw = load_rgb01(tl_err_raw_p)
        err_a6 = load_rgb01(tl_err_a6_p)
        # ASTC 6x6 error heatmap must light up warmer (higher G+R energy) than zero-error Raw heatmap
        heat_delta = float((err_a6[:, :, 0] + err_a6[:, :, 1]).mean() - (err_raw[:, :, 0] + err_raw[:, :, 1]).mean())
        check_gate(
            failures, "TexLab: ASTC 6x6 error heatmap highlights artifacts",
            heat_delta > 0.08,
            f"warm_delta={heat_delta:+.4f} (need > +0.08)",
        )

        # 4e. Mobile NTC (4.78 bpp Unified .mntc): Quality vs Raw, Backend Parity (NPU DirectML vs GPU FP16 vs GPU FP32),
        #     and Low-End Mip 1 (512px) Direct Decode sanity!
        tl_ntc_gpu_p = work_dir / "texlab_cu_ntc_gpu.png"
        tl_ntc_npu_p = work_dir / "texlab_cu_ntc_npu.png"
        tl_ntc_f32_p = work_dir / "texlab_cu_ntc_f32.png"
        tl_ntc_m1_p = work_dir / "texlab_cu_ntc_mip1.png"
        out_ntc_gpu = run_capture(exe, tl_ntc_gpu_p, ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-backend", "gpu", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_ntc_npu = run_capture(exe, tl_ntc_npu_p, ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-backend", "npu", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_ntc_f32 = run_capture(exe, tl_ntc_f32_p, ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-backend", "gpu32", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_ntc_m1_p, ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-backend", "gpu", "--ntc-mip", "1", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        tr_ntc_gpu = last_trace(out_ntc_gpu, "ntc")
        tr_ntc_npu = last_trace(out_ntc_npu, "ntc")
        tr_ntc_f32 = last_trace(out_ntc_f32, "ntc")
        check_gate(
            failures, "SYS-01 Strict NTC backend hit (DirectML/FP16/FP32)",
            tr_ntc_npu.get("is_ext_rt") == "1" and "DirectML" in tr_ntc_npu.get("actual_backend", "")
            and tr_ntc_npu.get("fell_back") == "0" and tr_ntc_npu.get("loaded_mats") == "12/12"
            and tr_ntc_gpu.get("fp16") == "1" and tr_ntc_gpu.get("fell_back") == "0"
            and tr_ntc_f32.get("fp16") == "0" and tr_ntc_f32.get("fell_back") == "0",
            f"dml=({tr_ntc_npu.get('actual_backend')},ext={tr_ntc_npu.get('is_ext_rt')},mats={tr_ntc_npu.get('loaded_mats')}) "
            f"gpu=(fp16={tr_ntc_gpu.get('fp16')}) f32=(fp16={tr_ntc_f32.get('fp16')})",
        )
        ntc_gpu = load_rgb01(tl_ntc_gpu_p)
        ntc_npu = load_rgb01(tl_ntc_npu_p)
        ntc_f32 = load_rgb01(tl_ntc_f32_p)
        ntc_m1 = load_rgb01(tl_ntc_m1_p)
        psnr_ntc_raw = compute_psnr(raw_t, ntc_gpu)
        psnr_ntc_npu_par = compute_psnr(ntc_npu, ntc_f32)
        psnr_ntc_f16_par = compute_psnr(ntc_gpu, ntc_f32)
        psnr_ntc_m1_raw = compute_psnr(raw_t, ntc_m1)
        check_gate(
            failures, "TexLab: Mobile NTC (4.78 bpp) shaded quality",
            psnr_ntc_raw >= 34.0,
            f"NTC={psnr_ntc_raw:.2f} dB vs Raw (ASTC8x8={psnr_a8:.2f} dB, ASTC6x6={psnr_a6:.2f} dB)",
        )
        check_gate(
            failures, "TexLab: NTC NPU (DirectML) vs GPU FP32 parity",
            psnr_ntc_npu_par >= 48.0,
            f"PSNR={psnr_ntc_npu_par:.2f} dB (need >= 48 dB)",
        )
        check_gate(
            failures, "TexLab: NTC GPU FP16 vs GPU FP32 parity",
            psnr_ntc_f16_par >= 48.0,
            f"PSNR={psnr_ntc_f16_par:.2f} dB (need >= 48 dB)",
        )
        check_gate(
            failures, "TexLab: NTC Low-End Mip1 (512px) direct decode",
            psnr_ntc_m1_raw >= 30.0,
            f"Mip1(512px) vs Raw={psnr_ntc_m1_raw:.2f} dB (need >= 30 dB)",
        )

        # 4f. Route 2 (NTC-Transcode -> HW BC1/BC5 32 MiB / 8 MiB) & Route 1 (NTC-Inline -> Zero-Cache 7.17 MiB)!
        tl_tr_gpu_p = work_dir / "texlab_cu_ntc_transcode.png"
        tl_tr_npu_p = work_dir / "texlab_cu_ntc_transcode_npu.png"
        tl_tr_m1_p = work_dir / "texlab_cu_ntc_transcode_mip1.png"
        tl_in64_p = work_dir / "texlab_cu_ntc_inline64.png"
        tl_in64_f32_p = work_dir / "texlab_cu_ntc_inline64_fp32.png"
        tl_in32_p = work_dir / "texlab_cu_ntc_inline32.png"
        tl_in64_err_p = work_dir / "texlab_cu_ntc_inline64_err.png"
        tl_in64_split_p = work_dir / "texlab_cu_ntc_inline64_split.png"
        out_tr_gpu = run_capture(exe, tl_tr_gpu_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-backend", "gpu", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_tr_npu_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-backend", "npu", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_tr_m1_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-backend", "gpu", "--ntc-mip", "1", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_in64_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_in64_f32_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--no-fp16", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_in32 = run_capture(exe, tl_in32_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--ntc-inline-fast", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_in64_err_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--cam", texlab_cam, "--view", "texerr"], scale=1.0, frames=6)
        run_capture(exe, tl_in64_split_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--tex-split", "--cam", texlab_cam], scale=1.0, frames=6)
        tr_tr_gpu = last_trace(out_tr_gpu, "ntc")
        tr_in32 = last_trace(out_in32, "ntc")
        tr_wall = float(tr_tr_gpu.get("wall_ms", "0"))
        tr_dec = float(tr_tr_gpu.get("dec_ms", "-1"))
        tr_mip = float(tr_tr_gpu.get("mip_ms", "-1"))
        tr_enc = float(tr_tr_gpu.get("enc_ms", "-1"))
        tr_stage_sum = tr_dec + tr_mip + tr_enc
        check_gate(
            failures, "NTC-02 Batched GPU Transcode stage timestamps",
            tr_tr_gpu.get("has_stage_ts") == "1"
            and tr_dec > 0.0 and tr_mip > 0.0 and tr_enc > 0.0
            and tr_wall > 0.0 and tr_stage_sum <= tr_wall * 1.15,
            f"wall={tr_wall:.2f}ms (dec={tr_dec:.2f} + mip={tr_mip:.2f} + enc={tr_enc:.2f} = {tr_stage_sum:.2f}ms)",
        )
        check_gate(
            failures, "SYS-01 Strict NTC-Inline Fast32 path hit",
            tr_in32.get("fast32") == "1" and tr_in32.get("fp16") == "1" and tr_in32.get("fell_back") == "0",
            f"backend='{tr_in32.get('actual_backend')}', fast32={tr_in32.get('fast32')}, fp16={tr_in32.get('fp16')}",
        )

        # NTC-01 Production Budget Mode: zero Raw preload + zero post-bake residual latents in Transcode,
        # and lazy Raw load when Split is enabled!
        tl_tr_bud_p = work_dir / "texlab_cu_tr_budget.png"
        tl_in_bud_p = work_dir / "texlab_cu_in_budget.png"
        tl_in_bud_sp_p = work_dir / "texlab_cu_in_budget_split.png"
        out_tr_bud = run_capture(exe, tl_tr_bud_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-backend", "gpu", "--tex-budget", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_in_bud = run_capture(exe, tl_in_bud_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--ntc-inline-fast", "--tex-budget", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_in_bud_sp = run_capture(exe, tl_in_bud_sp_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--tex-budget", "--tex-split", "--cam", texlab_cam], scale=1.0, frames=6)
        tr_bud = last_trace(out_tr_bud, "ntc")
        in_bud = last_trace(out_in_bud, "ntc")
        in_bud_sp = last_trace(out_in_bud_sp, "ntc")
        psnr_tr_bud_par = compute_psnr(load_rgb01(tl_tr_gpu_p), load_rgb01(tl_tr_bud_p))
        check_gate(
            failures, "NTC-01 Budget Mode Transcode zero-residual VRAM",
            tr_bud.get("budget_mode") == "1" and tr_bud.get("raw_ref_resident") == "0"
            and tr_bud.get("post_bake_released") == "1"
            and float(tr_bud.get("active_latents_mib", "99")) == 0.0
            and float(tr_bud.get("ref_raw_mib", "99")) == 0.0
            and float(tr_bud.get("total_texlab_mib", "999")) <= 32.5
            and psnr_tr_bud_par >= 90.0,
            f"total={tr_bud.get('total_texlab_mib')} MiB (lat={tr_bud.get('active_latents_mib')}, cache={tr_bud.get('cache_vram_mib')}, ref={tr_bud.get('ref_raw_mib')}), parity={psnr_tr_bud_par:.1f} dB",
        )
        check_gate(
            failures, "NTC-01 Budget Mode Inline zero Raw & zero cache",
            in_bud.get("budget_mode") == "1" and in_bud.get("raw_ref_resident") == "0"
            and float(in_bud.get("cache_vram_mib", "99")) == 0.0
            and float(in_bud.get("ref_raw_mib", "99")) == 0.0
            and float(in_bud.get("total_texlab_mib", "999")) <= 7.5,
            f"total={in_bud.get('total_texlab_mib')} MiB (lat={in_bud.get('active_latents_mib')}, cache={in_bud.get('cache_vram_mib')}, ref={in_bud.get('ref_raw_mib')})",
        )
        in_bud_sp_arr = load_rgb01(tl_in_bud_sp_p)
        in_bud_sp_left_psnr = compute_psnr(raw_t[:, :in_bud_sp_arr.shape[1] // 2 - 4], in_bud_sp_arr[:, :in_bud_sp_arr.shape[1] // 2 - 4])
        check_gate(
            failures, "NTC-01 Budget Mode lazy-loads Raw for A/B split",
            in_bud_sp.get("raw_ref_resident") == "1" and float(in_bud_sp.get("ref_raw_mib", "0")) >= 190.0 and in_bud_sp_left_psnr >= 45.0,
            f"raw_ref={in_bud_sp.get('ref_raw_mib')} MiB, left_half PSNR={in_bud_sp_left_psnr:.2f} dB",
        )
        tr_gpu = load_rgb01(tl_tr_gpu_p)
        tr_npu = load_rgb01(tl_tr_npu_p)
        tr_m1 = load_rgb01(tl_tr_m1_p)
        in64 = load_rgb01(tl_in64_p)
        in64_f32 = load_rgb01(tl_in64_f32_p)
        in32 = load_rgb01(tl_in32_p)
        in64_err = load_rgb01(tl_in64_err_p)
        in64_split = load_rgb01(tl_in64_split_p)
        psnr_tr_raw = compute_psnr(raw_t, tr_gpu)
        psnr_tr_vs_stream = compute_psnr(ntc_gpu, tr_gpu)
        psnr_tr_npu_par = compute_psnr(tr_gpu, tr_npu)
        psnr_tr_m1_raw = compute_psnr(raw_t, tr_m1)
        psnr_in64_raw = compute_psnr(raw_t, in64)
        psnr_in64_vs_stream = compute_psnr(ntc_gpu, in64)
        psnr_in64_fp16_par = compute_psnr(in64, in64_f32)
        psnr_in32_raw = compute_psnr(raw_t, in32)
        in64_heat_delta = float((in64_err[:, :, 0] + in64_err[:, :, 1]).mean() - (err_raw[:, :, 0] + err_raw[:, :, 1]).mean())
        w_half = in64_split.shape[1] // 2
        in64_split_left_psnr = compute_psnr(raw_t[:, :w_half - 4], in64_split[:, :w_half - 4])
        check_gate(
            failures, "TexLab: NTC-Transcode (HW BC1/BC5 32MiB) shaded quality",
            psnr_tr_raw >= 33.0 and psnr_tr_vs_stream >= 38.0 and psnr_tr_npu_par >= 48.0,
            f"vs Raw={psnr_tr_raw:.2f} dB, vs Streaming={psnr_tr_vs_stream:.2f} dB, NPUvsGPU={psnr_tr_npu_par:.2f} dB",
        )
        check_gate(
            failures, "TexLab: NTC-Inline A/B split left matches Raw GT",
            in64_split_left_psnr >= 45.0,
            f"left_half PSNR={in64_split_left_psnr:.2f} dB (need >= 45 dB)",
        )
        check_gate(
            failures, "TexLab: NTC-Transcode Mip1 (8MiB HW) quality",
            psnr_tr_m1_raw >= 29.0,
            f"Mip1 HW vs Raw={psnr_tr_m1_raw:.2f} dB (need >= 29 dB)",
        )
        def box3(x: np.ndarray) -> np.ndarray:
            return (
                x[0:-2, 0:-2] + x[0:-2, 1:-1] + x[0:-2, 2:]
                + x[1:-1, 0:-2] + x[1:-1, 1:-1] + x[1:-1, 2:]
                + x[2:, 0:-2] + x[2:, 1:-1] + x[2:, 2:]
            ) / 9.0

        psnr_in64_box_raw = compute_psnr(box3(raw_t), box3(in64))
        psnr_in64_box_st = compute_psnr(box3(ntc_gpu), box3(in64))
        psnr_in32_box_raw = compute_psnr(box3(raw_t), box3(in32))
        psnr_in32_box_st = compute_psnr(box3(ntc_gpu), box3(in32))
        check_gate(
            failures, "TexLab: NTC-Inline 64-Wide (Zero-Cache) quality & parity",
            psnr_in64_raw >= 29.0 and psnr_in64_box_raw >= 35.0 and psnr_in64_fp16_par >= 55.0,
            f"px vs Raw={psnr_in64_raw:.2f} dB, box3 vs Raw={psnr_in64_box_raw:.2f} dB (vs Stream={psnr_in64_box_st:.2f} dB), FP16vsFP32={psnr_in64_fp16_par:.2f} dB",
        )
        check_gate(
            failures, "TexLab: NTC-Inline Fast 32-Wide (4.67x Fewer MACs) quality",
            psnr_in32_raw >= 28.0 and psnr_in32_box_raw >= 33.5,
            f"px vs Raw={psnr_in32_raw:.2f} dB, box3 vs Raw={psnr_in32_box_raw:.2f} dB (vs Stream={psnr_in32_box_st:.2f} dB)",
        )
        check_gate(
            failures, "TexLab: NTC-Inline compression error heatmap active",
            in64_heat_delta > 0.08,
            f"warm_delta={in64_heat_delta:+.4f} (need > +0.08)",
        )

        # 4g. Wave 2 Multi-Tier Bitrate Scaling (High 9.53 bpp INT8 / Medium 4.78 bpp INT4 / Low 2.41 bpp INT8 / Mixed MOBA)
        #     + NPU/DirectML Interleaved Strip Async Overlap verification!
        tl_hi_p = work_dir / "texlab_cu_ntc_high.png"
        tl_lo_p = work_dir / "texlab_cu_ntc_low.png"
        tl_mx_p = work_dir / "texlab_cu_ntc_mixed.png"
        tl_hi_tr_npu_p = work_dir / "texlab_cu_tr_high_npu.png"
        tl_hi_tr_gpu_p = work_dir / "texlab_cu_tr_high_gpu.png"
        tl_in_raw_m0_p = work_dir / "texlab_m0_raw.png"
        tl_in_hi_p = work_dir / "texlab_m0_in64_high.png"
        tl_in_lo_p = work_dir / "texlab_m0_in64_low.png"
        texlab_mip0_cam = "-1.125,1.85,-0.33,1.15,0.0,0.0"
        out_hi = run_capture(exe, tl_hi_p, ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-tier", "high", "--ntc-backend", "gpu", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_lo = run_capture(exe, tl_lo_p, ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-tier", "low", "--ntc-backend", "gpu", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_mx = run_capture(exe, tl_mx_p, ["--scene", "texlab", "--tex-mode", "ntc", "--ntc-tier", "mixed", "--ntc-backend", "gpu", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_tr_hi_npu = run_capture(exe, tl_hi_tr_npu_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-tier", "high", "--ntc-backend", "npu", "--tex-budget", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_hi_tr_gpu_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-tier", "high", "--ntc-backend", "gpu", "--tex-budget", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_in_raw_m0_p, ["--scene", "texlab", "--tex-mode", "raw", "--cam", texlab_mip0_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_in_hi_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--ntc-tier", "high", "--tex-budget", "--cam", texlab_mip0_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_in_lo_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--ntc-tier", "low", "--tex-budget", "--cam", texlab_mip0_cam, "--view", "final"], scale=1.0, frames=6)
        tr_hi = last_trace(out_hi, "ntc")
        tr_lo = last_trace(out_lo, "ntc")
        tr_mx = last_trace(out_mx, "ntc")
        tr_hi_npu = last_trace(out_tr_hi_npu, "ntc")
        psnr_hi_raw = compute_psnr(raw_t, load_rgb01(tl_hi_p))
        psnr_lo_raw = compute_psnr(raw_t, load_rgb01(tl_lo_p))
        psnr_mx_raw = compute_psnr(raw_t, load_rgb01(tl_mx_p))
        psnr_hi_tr_par = compute_psnr(load_rgb01(tl_hi_tr_npu_p), load_rgb01(tl_hi_tr_gpu_p))
        raw_m0 = load_rgb01(tl_in_raw_m0_p)
        psnr_in_hi_box = compute_psnr(box3(raw_m0), box3(load_rgb01(tl_in_hi_p)))
        psnr_in_lo_box = compute_psnr(box3(raw_m0), box3(load_rgb01(tl_in_lo_p)))
        check_gate(
            failures, "Wave2: NTC Bitrate Tiers High > Medium > Low",
            tr_hi.get("tier") == "high" and tr_lo.get("tier") == "low" and tr_mx.get("tier") == "mixed"
            and float(tr_hi.get("disk_mib", "0")) > 13.5
            and float(tr_lo.get("disk_mib", "99")) < 4.0
            and psnr_hi_raw > psnr_ntc_raw + 0.5 and psnr_ntc_raw > psnr_lo_raw + 0.5
            and psnr_lo_raw >= 33.0 and psnr_mx_raw >= 36.0,
            f"High({tr_hi.get('disk_mib')}MiB)={psnr_hi_raw:.2f}dB > Med={psnr_ntc_raw:.2f}dB > Low({tr_lo.get('disk_mib')}MiB)={psnr_lo_raw:.2f}dB | Mixed({tr_mx.get('disk_mib')}MiB)={psnr_mx_raw:.2f}dB",
        )
        tl_hi_tr_m1_npu_p = work_dir / "texlab_cu_tr_mx_m1_npu.png"
        tl_hi_tr_m1_gpu_p = work_dir / "texlab_cu_tr_mx_m1_gpu.png"
        tl_in_mx_f32_p = work_dir / "texlab_m0_in32_mixed.png"
        out_tr_m1_npu = run_capture(exe, tl_hi_tr_m1_npu_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-tier", "mixed", "--ntc-mip", "1", "--ntc-backend", "npu", "--tex-budget", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        run_capture(exe, tl_hi_tr_m1_gpu_p, ["--scene", "texlab", "--tex-mode", "ntc_transcode", "--ntc-tier", "mixed", "--ntc-mip", "1", "--ntc-backend", "gpu", "--tex-budget", "--cam", texlab_cam, "--view", "final"], scale=1.0, frames=6)
        out_in_mx_f32 = run_capture(exe, tl_in_mx_f32_p, ["--scene", "texlab", "--tex-mode", "ntc_inline", "--ntc-tier", "mixed", "--ntc-inline-fast", "--tex-budget", "--cam", texlab_mip0_cam, "--view", "final"], scale=1.0, frames=6)
        tr_m1_npu = last_trace(out_tr_m1_npu, "ntc")
        tr_in_mx_f32 = last_trace(out_in_mx_f32, "ntc")
        psnr_m1_tr_par = compute_psnr(load_rgb01(tl_hi_tr_m1_npu_p), load_rgb01(tl_hi_tr_m1_gpu_p))
        psnr_in_mx_f32_box = compute_psnr(box3(raw_m0), box3(load_rgb01(tl_in_mx_f32_p)))
        check_gate(
            failures, "Wave2: Overlapped NPU+GPU Transcode parity & budget",
            tr_hi_npu.get("overlapped") == "1" and tr_hi_npu.get("tier") == "high"
            and tr_hi_npu.get("post_bake_released") == "1"
            and float(tr_hi_npu.get("total_texlab_mib", "999")) <= 32.5
            and float(tr_hi_npu.get("asset_init_ms", "0")) > 20.0
            and psnr_hi_tr_par >= 48.0
            and tr_m1_npu.get("overlapped") == "1" and tr_m1_npu.get("tier") == "mixed"
            and float(tr_m1_npu.get("total_texlab_mib", "999")) <= 8.5
            and psnr_m1_tr_par >= 48.0,
            f"Mip0 High: total={tr_hi_npu.get('total_texlab_mib')}MiB, init={tr_hi_npu.get('asset_init_ms')}ms, NPUvsGPU={psnr_hi_tr_par:.2f}dB | Mip1 Mixed: total={tr_m1_npu.get('total_texlab_mib')}MiB, NPUvsGPU={psnr_m1_tr_par:.2f}dB",
        )
        check_gate(
            failures, "Wave2: NTC-Inline High (INT8), Low (256px) & Mixed Fast32 shaders",
            psnr_in_hi_box >= 34.0 and psnr_in_lo_box >= 29.0 and psnr_in_hi_box > psnr_in_lo_box + 1.5
            and tr_in_mx_f32.get("fast32") == "1" and tr_in_mx_f32.get("tier") == "mixed" and psnr_in_mx_f32_box >= 29.0,
            f"Mip0 close-up Inline64 box3 High={psnr_in_hi_box:.2f} dB > Low={psnr_in_lo_box:.2f} dB | Mixed Fast32={psnr_in_mx_f32_box:.2f} dB",
        )

        if args.full:
            print("\n=== 5. Moving-Camera Async NPU Parity & 4K GPU Budget Gates ===")
            mv_a_p = work_dir / "mv_async_gi.png"
            mv_s_p = work_dir / "mv_sync_gi.png"
            run_capture(exe, mv_a_p, ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "dml", "--view", "gi", "--benchmark", str(work_dir / "mv_a")], frames=18)
            run_capture(exe, mv_s_p, ["--scene", "sponza", "--tod-hour", "17.4", "--gi-backend", "dml", "--gi-sync", "--view", "gi", "--benchmark", str(work_dir / "mv_s")], frames=18)
            mv_psnr = compute_psnr(load_rgb01(mv_a_p), load_rgb01(mv_s_p))
            check_gate(failures, "Moving-camera Async vs Sync GI parity", mv_psnr >= 45.0, f"PSNR={mv_psnr:.2f} dB (need >= 45)")

            dml = run_benchmark_4k(exe, work_dir / "bench_4k_dml", "dml", ["--gi-sync"])
            gpu = run_benchmark_4k(exe, work_dir / "bench_4k_gpu", "gpu", [])
            for tag, m, bdir, exp_backend in (
                ("4K DirectML (Ext RT)", dml, work_dir / "bench_4k_dml", "onnx_dml"),
                ("4K Vulkan FP16 GPU", gpu, work_dir / "bench_4k_gpu", "vulkan_compute"),
            ):
                gtao_ms = m.get("GtaoPass (Mobile GTAO)", -1.0)
                ibl_ms = m.get("IblPass (Mobile Split-Sum IBL)", -1.0)
                tot_ms = m.get("gpu_total_ms", -1.0)
                npu_ms = m.get("npu_infer_ms", 0.0)
                check_gate(
                    failures, f"{tag} | GtaoPass budget",
                    0.0 < gtao_ms < 0.60,
                    f"GtaoPass={gtao_ms:.3f} ms, IblPass={ibl_ms:.3f} ms, TotalGPU={tot_ms:.3f} ms, ExtRT={npu_ms:.3f} ms",
                )
                check_gate(
                    failures, f"{tag} | IblPass budget",
                    0.0 < ibl_ms < 0.30,
                    f"IblPass={ibl_ms:.3f} ms (limit < 0.30 ms)",
                )
                check_gate(
                    failures, f"{tag} | Total GPU budget",
                    0.0 < tot_ms < 4.50,
                    f"TotalGPU={tot_ms:.3f} ms (limit < 4.50 ms)",
                )
                summary_path = bdir / "benchmark_summary.json"
                ev_ok = False
                ev_detail = f"missing {summary_path.name}"
                if summary_path.exists():
                    sj = json.loads(summary_path.read_text(encoding="utf-8"))
                    gi_ev = sj.get("executionEvidence", {}).get("gi", {})
                    ev_ok = (
                        gi_ev.get("active") is True
                        and gi_ev.get("actualBackend") == exp_backend
                        and gi_ev.get("fellBack") is False
                        and gi_ev.get("isHardwareNpu") is False
                    )
                    ev_detail = (
                        f"active={gi_ev.get('active')}, actual={gi_ev.get('actualBackend')}, "
                        f"fellBack={gi_ev.get('fellBack')}, isHwNpu={gi_ev.get('isHardwareNpu')}"
                    )
                check_gate(failures, f"{tag} | benchmark_summary.json evidence", ev_ok, ev_detail)

        print("\n============================================================")
        if failures:
            print(f"RESULT: FAILED ({len(failures)} gate(s) failed):")
            for f in failures:
                print(f"  - {f}")
            return 1
        print("RESULT: ALL VISUAL, FLICKER & PERFORMANCE GATES PASSED!")
        return 0
    finally:
        if cleanup_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
