"""Calibration & First Review Suite Orchestrator (Manual Sections 6.4 & 7)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageDraw

from .capture_check import check_run
from .evaluate import LUMA_WEIGHTS, linear_to_srgb_fixed_exposure
from .reference import compute_frame_reference
from .state import load_id_u32, load_manifest, load_pfm, load_state, write_json_atomic


def build_four_panel_preview(
    run_dir: Path, frame_idx: int, out_png: Path, exposure: float = 2.0
) -> None:
    """Section 7.2 fixed-exposure 4-panel: D, PT G1, PT G2+, rho*(D+G) — zero per-frame auto-stretch."""
    fdir = run_dir / "frames" / f"{frame_idx:06d}"
    rdir = run_dir / "ref" / f"{frame_idx:06d}"
    state = load_state(fdir / "state.json")
    w, h = int(state["renderExtent"][0]), int(state["renderExtent"][1])
    ids = load_id_u32(fdir / "id.u32", w, h)
    direct = load_pfm(fdir / "direct.pfm")
    g1 = load_pfm(rdir / "g1.pfm")
    g2p = load_pfm(rdir / "g2plus.pfm")
    gtot = load_pfm(rdir / "g_total.pfm")

    alb = np.zeros((h, w, 3), dtype=np.float64)
    for o in state["objects"]:
        alb[ids == int(o["id"])] = o["albedo"]
    final_lit = alb * (direct.astype(np.float64) + gtot.astype(np.float64))

    panels = [
        (f"D (Direct E/pi, exp={exposure:.1f}x)", linear_to_srgb_fixed_exposure(direct, exposure=exposure)),
        (f"PT G1 (1st Bounce, exp={exposure*4:.1f}x)", linear_to_srgb_fixed_exposure(g1, exposure=exposure * 4.0)),
        (f"PT G2+ (Multi-Bounce, exp={exposure*4:.1f}x)", linear_to_srgb_fixed_exposure(g2p, exposure=exposure * 4.0)),
        (f"Final rho*(D+G) (exp={exposure:.1f}x)", linear_to_srgb_fixed_exposure(final_lit, exposure=exposure)),
    ]

    canvas = Image.new("RGB", (w * 2, h * 2), (12, 14, 18))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, arr) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0, y0 = c * w, r * h
        canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, y0))
        draw.rectangle([x0 + 4, y0 + 4, x0 + min(w - 4, 240), y0 + 22], fill=(10, 12, 16))
        draw.text((x0 + 8, y0 + 7), label, fill=(240, 246, 255))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def build_curve_plot_png(rows: List[Dict], out_png: Path) -> None:
    """Renders 210-frame integer-axis curves of P-/P+/Ps D, G_total and doorOpen u(f) with fixed Y scale."""
    W, H = 960, 520
    img = Image.new("RGB", (W, H), (18, 20, 26))
    draw = ImageDraw.Draw(img)

    # Top plot: Direct D & doorOpen u(f); Bottom plot: Indirect Y(G)
    def plot_panel(y_top: int, y_bot: int, title: str, series: List[tuple], y_max: float):
        x_l, x_r = 68, W - 24
        draw.rectangle([x_l, y_top, x_r, y_bot], outline=(70, 78, 92), fill=(24, 27, 34))
        draw.text((x_l + 6, y_top - 16), f"{title} (fixed Y=[0, {y_max:.3f}])", fill=(230, 238, 248))
        for k in range(5):
            yy = y_bot - int((y_bot - y_top) * k / 4.0)
            draw.line([(x_l, yy), (x_r, yy)], fill=(40, 46, 56))
            draw.text((6, yy - 6), f"{y_max * k / 4.0:.3f}", fill=(160, 170, 185))
        for fmark in (0, 30, 60, 90, 120, 150, 180, 209):
            xx = x_l + int((x_r - x_l) * fmark / 209.0)
            draw.line([(xx, y_top), (xx, y_bot)], fill=(38, 44, 54))
            draw.text((xx - 8, y_bot + 4), str(fmark), fill=(160, 170, 185))
        lx = x_l + 10
        for name, vals, col in series:
            pts = []
            for fi, val in enumerate(vals):
                xx = x_l + int((x_r - x_l) * fi / max(len(vals) - 1, 1))
                yy = y_bot - int((y_bot - y_top) * min(max(val / y_max, 0.0), 1.0))
                pts.append((xx, yy))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)
            draw.rectangle([lx, y_top + 6, lx + 10, y_top + 16], fill=col)
            draw.text((lx + 14, y_top + 5), name, fill=(230, 238, 248))
            lx += max(95, len(name) * 7 + 26)

    u_vals  = [r["doorOpen"] * 0.25 for r in rows]
    d_pneg  = [r["P-_D"] for r in rows]
    d_ppos  = [r["P+_D"] for r in rows]
    d_ps    = [r["Ps_D"] for r in rows]
    g_pneg  = [r["P-_Y_G"] for r in rows]
    g_ppos  = [r["P+_Y_G"] for r in rows]
    g_ps    = [r["Ps_Y_G"] for r in rows]

    plot_panel(30, 235, "Door Case (210 frames): Direct D & u(f)*0.25", [
        ("u(f)*0.25", u_vals, (135, 145, 165)),
        ("P- Direct D", d_pneg, (255, 110, 90)),
        ("P+ Direct D", d_ppos, (90, 210, 255)),
        ("Ps Direct D (=0)", d_ps, (120, 230, 120)),
    ], y_max=0.28)
    plot_panel(285, 488, "Door Case (210 frames): Indirect Y(G<=16) PT Reference [ref_B16]", [
        ("P- Y(G<=16)", g_pneg, (255, 110, 90)),
        ("P+ Y(G<=16)", g_ppos, (90, 210, 255)),
        ("Ps Y(G<=16) [GI only]", g_ps, (120, 230, 120)),
    ], y_max=0.07)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def run_calibration_suite(root: Path, device: torch.device) -> int:
    eval_dir = root / "eval"
    prev_dir = eval_dir / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)

    expected_runs = [
        "half_cold", "door", "black", "off-open", "off-closed",
        "pan", "maze", "maze-closed", "power", "door-step",
    ]
    failures: List[str] = []
    run_checks: Dict[str, Dict] = {}

    print(f"=== DynamicGI_Lab Calibration Suite (root={root}, device={device}) ===")
    for name in expected_runs:
        rdir = root / name
        if not (rdir / "manifest.json").exists():
            failures.append(f"Missing run manifest: {name}")
            continue
        rep = check_run(rdir, device)
        run_checks[name] = rep
        print(f"  [{'PASS' if rep['passed'] else 'FAIL'}] capture_check({name:12s}) | frames={rep['frameCount']} img={rep['imageFramesChecked']}")
        if not rep["passed"]:
            for fr in rep["frames"]:
                for fl in fr["failures"]:
                    failures.append(f"{name} f{fr['logicalFrame']}: {fl}")

    def gate(label: str, ok: bool, detail: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label:44s} | {detail}")
        if not ok:
            failures.append(f"{label}: {detail}")

    # ---- Cross-run physical & repeatability invariants (Section 7.1) ----
    # 1. Cold half_cold f60 vs sequential door f60: identical worldKey & bit-identical Direct D!
    st_cold = load_state(root / "half_cold" / "frames" / "000060" / "state.json")
    st_d60  = load_state(root / "door" / "frames" / "000060" / "state.json")
    st_d150 = load_state(root / "door" / "frames" / "000150" / "state.json")
    d_cold  = load_pfm(root / "half_cold" / "frames" / "000060" / "direct.pfm")
    d_60    = load_pfm(root / "door" / "frames" / "000060" / "direct.pfm")
    d_150   = load_pfm(root / "door" / "frames" / "000150" / "direct.pfm")
    diff_cold_seq = float(np.max(np.abs(d_cold - d_60)))
    diff_60_150   = float(np.max(np.abs(d_60 - d_150)))
    gate("Repeatability: cold f60 vs seq f60 vs f150",
         st_cold["worldKey"] == st_d60["worldKey"] == st_d150["worldKey"]
         and st_cold["historyReset"] is True and st_d60["historyReset"] is False
         and diff_cold_seq == 0.0 and diff_60_150 == 0.0,
         f"worldKeyMatch=True coldVsSeq={diff_cold_seq:.2e} f60Vs150={diff_60_150:.2e}")

    # 2. black: all pixels D == 0, indirect == 0, lit == 0
    d_blk = load_pfm(root / "black" / "frames" / "000000" / "direct.pfm")
    l_blk = load_pfm(root / "black" / "frames" / "000000" / "lit_linear.pfm")
    gate("Negative control: black zero energy",
         float(np.max(np.abs(d_blk))) == 0.0 and float(np.max(np.abs(l_blk))) == 0.0,
         f"maxD={float(np.max(np.abs(d_blk))):.2e} maxLit={float(np.max(np.abs(l_blk))):.2e}")

    # 3. door f0 closed: zero interior energy
    d_d0 = load_pfm(root / "door" / "frames" / "000000" / "direct.pfm")
    gate("Negative control: door f0 closed zero D",
         float(np.max(np.abs(d_d0))) == 0.0,
         f"maxD={float(np.max(np.abs(d_d0))):.2e}")

    # 4. off-open vs off-closed: identical G-Buffer / ID / D, distinct Po GI!
    d_oo = load_pfm(root / "off-open" / "frames" / "000000" / "direct.pfm")
    d_oc = load_pfm(root / "off-closed" / "frames" / "000000" / "direct.pfm")
    dep_oo = load_pfm(root / "off-open" / "frames" / "000000" / "depth.pfm")
    dep_oc = load_pfm(root / "off-closed" / "frames" / "000000" / "depth.pfm")
    st_oo = load_state(root / "off-open" / "frames" / "000000" / "state.json")
    st_oc = load_state(root / "off-closed" / "frames" / "000000" / "state.json")
    oo_w, oo_h = int(st_oo["renderExtent"][0]), int(st_oo["renderExtent"][1])
    oc_w, oc_h = int(st_oc["renderExtent"][0]), int(st_oc["renderExtent"][1])
    id_oo  = load_id_u32(root / "off-open" / "frames" / "000000" / "id.u32", oo_w, oo_h)
    id_oc  = load_id_u32(root / "off-closed" / "frames" / "000000" / "id.u32", oc_w, oc_h)
    ref_oo = compute_frame_reference(root / "off-open", 0, device, bounces=16, spp_probes=16384, spp_images=0)
    ref_oc = compute_frame_reference(root / "off-closed", 0, device, bounces=16, spp_probes=16384, spp_images=0)
    po_oo = next(p for p in ref_oo["probes"] if p["name"] == "Po")
    po_oc = next(p for p in ref_oc["probes"] if p["name"] == "Po")
    gate("Off-screen Cout identical G-Buffer, diff Po GI",
         np.array_equal(id_oo, id_oc) and float(np.max(np.abs(dep_oo - dep_oc))) == 0.0
         and float(np.max(np.abs(d_oo))) == 0.0 and float(np.max(np.abs(d_oc))) == 0.0
         and po_oc["Y_cum"]["16"] == 0.0 and po_oo["Y_cum"]["16"] > 0.045,
         f"idEq=True depthDiff=0 D=0 | Po Y16 open={po_oo['Y_cum']['16']:.5f} closed={po_oc['Y_cum']['16']:.5f}")

    # 5. maze & maze-closed (high-SPP 16-bounce Pd convergence check matching Section 6.4 524288x2 SPP!)
    ref_mz = compute_frame_reference(root / "maze", 0, device, bounces=16, spp_probes=524288, spp_images=0)
    ref_mzc = compute_frame_reference(root / "maze-closed", 0, device, bounces=16, spp_probes=16384, spp_images=0)
    pd_mz = next(p for p in ref_mz["probes"] if p["name"] == "Pd")
    pd_mzc = next(p for p in ref_mzc["probes"] if p["name"] == "Pd")
    gate("Maze Pd: D=0, G1=0, G2..16>0; closed=0",
         max(pd_mz["D"]) == 0.0 and pd_mz["Y_cum"]["1"] == 0.0 and pd_mz["Y_cum"]["16"] > 0.0004
         and pd_mzc["Y_cum"]["16"] == 0.0,
         f"Y1={pd_mz['Y_cum']['1']} Y4={pd_mz['Y_cum']['4']:.6f} Y8={pd_mz['Y_cum']['8']:.6f} Y12={pd_mz['Y_cum']['12']:.6f} Y16={pd_mz['Y_cum']['16']:.6f} (conv12->16={pd_mz['conv_12_to_16_pct']}%)")

    # 6. pan worldKey invariance across 210 frames
    pan_man = load_manifest(root / "pan")
    pan_wks = {e["worldKey"] for e in pan_man["frames"]}
    gate("Pan sequence: constant worldKey across 210f",
         len(pan_wks) == 1 and len(pan_man["frames"]) == 210,
         f"uniqueWorldKeys={len(pan_wks)}, frames={len(pan_man['frames'])}")

    # 7. power linear scaling (f30=1x, f60=2x, f90=0x)
    d_p30 = load_pfm(root / "power" / "frames" / "000030" / "direct.pfm")
    d_p60 = load_pfm(root / "power" / "frames" / "000060" / "direct.pfm")
    d_p90 = load_pfm(root / "power" / "frames" / "000090" / "direct.pfm")
    pwr_scale_err = float(np.max(np.abs(d_p60 - 2.0 * d_p30)))
    gate("Power step linearity (1x / 2x / 0x)",
         pwr_scale_err < 1e-5 and float(np.max(np.abs(d_p90))) == 0.0 and float(np.max(d_p30)) > 0.2,
         f"max|D(2x)-2*D(1x)|={pwr_scale_err:.2e}, max|D(0x)|={float(np.max(np.abs(d_p90))):.2e}")

    # 8. door-step (f59=0, f60=1, f120=0)
    d_ds59  = load_pfm(root / "door-step" / "frames" / "000059" / "direct.pfm")
    d_ds60  = load_pfm(root / "door-step" / "frames" / "000060" / "direct.pfm")
    d_ds120 = load_pfm(root / "door-step" / "frames" / "000120" / "direct.pfm")
    gate("Door-step occlusion transitions (f59/60/120)",
         float(np.max(np.abs(d_ds59))) == 0.0 and float(np.max(d_ds60)) > 0.2 and float(np.max(np.abs(d_ds120))) == 0.0,
         f"f59={float(np.max(d_ds59)):.4f} f60={float(np.max(d_ds60)):.4f} f120={float(np.max(d_ds120)):.4f}")

    # ---- Optional bonus runs: half_cold_repeat & actor-red/actor-gray ----
    repeat_ok = None
    if (root / "half_cold_repeat" / "manifest.json").exists():
        rep_files = ("state.json", "probes.json", "depth.pfm", "normal.pfm", "albedo.pfm",
                     "motion.pfm", "id.u32", "direct.pfm", "indirect_raw.pfm", "lit_linear.pfm")
        mismatched = [
            fn for fn in rep_files
            if (root / "half_cold" / "frames" / "000060" / fn).read_bytes()
            != (root / "half_cold_repeat" / "frames" / "000060" / fn).read_bytes()
        ]
        repeat_ok = (len(mismatched) == 0)
        gate("Repeatability: two cold starts bit-identical", repeat_ok, f"files={len(rep_files)} mismatched={mismatched}")

    actor_summary = None
    if (root / "actor-red" / "manifest.json").exists() and (root / "actor-gray" / "manifest.json").exists():
        rep_ar = check_run(root / "actor-red", device)
        rep_ag = check_run(root / "actor-gray", device)
        run_checks["actor-red"] = rep_ar
        run_checks["actor-gray"] = rep_ag
        ref_ar = compute_frame_reference(root / "actor-red", 0, device, bounces=16, spp_probes=32768, spp_images=0)
        ref_ag = compute_frame_reference(root / "actor-gray", 0, device, bounces=16, spp_probes=32768, spp_images=0)
        pa_r = next(p for p in ref_ar["probes"] if p["name"] == "Pa")
        pa_g = next(p for p in ref_ag["probes"] if p["name"] == "Pa")
        d_diff = float(np.max(np.abs(np.asarray(pa_r["D"]) - np.asarray(pa_g["D"]))))
        g_rgb_diff = float(np.linalg.norm(np.asarray(pa_r["G_total"]) - np.asarray(pa_g["G_total"])))
        actor_ok = rep_ar["passed"] and rep_ag["passed"] and d_diff < 1e-6 and g_rgb_diff > 0.10
        gate("Signal: actor-red vs actor-gray Pa color bleed", actor_ok,
             f"D_diff={d_diff:.2e} | G_red={[round(v,4) for v in pa_r['G_total']]} G_gray={[round(v,4) for v in pa_g['G_total']]}")
        actor_summary = {
            "Pa_D": pa_r["D"],
            "Pa_red_G16": pa_r["G_total"],
            "Pa_gray_G16": pa_g["G_total"],
            "Pa_red_Y16": pa_r["Y_cum"]["16"],
            "Pa_gray_Y16": pa_g["Y_cum"]["16"],
            "Pa_rgbL2Diff": round(g_rgb_diff, 6),
        }

    # ---- Converged Keyframe Image References & 210-Frame Door Curves (Section 7.2) ----
    print("\n--- Computing Keyframe 16-Bounce Image References (2048x2 SPP) & 210-Frame ref_B16 Curves ---")
    key_refs = {}
    worldkey_probe_cache: Dict[str, Dict] = {}
    for kf in (0, 60, 90, 150, 180):
        img_spp = 2048 if kf in (60, 90) else 0
        key_refs[kf] = compute_frame_reference(
            root / "door", kf, device, bounces=16, spp_probes=32768, spp_images=img_spp
        )
        worldkey_probe_cache[key_refs[kf]["worldKey"]] = key_refs[kf]
        if img_spp > 0:
            build_four_panel_preview(root / "door", kf, prev_dir / f"door_f{kf:03d}_4panel.png", exposure=2.0)

    # Check Ps GI rises when door opens (f0=0, f60>0.015, f90>0.040)
    ps0  = next(p for p in key_refs[0]["probes"] if p["name"] == "Ps")
    ps60 = next(p for p in key_refs[60]["probes"] if p["name"] == "Ps")
    ps90 = next(p for p in key_refs[90]["probes"] if p["name"] == "Ps")
    gate("Signal: Ps D=0 always, GI rises with door",
         max(ps90["D"]) == 0.0 and ps0["Y_cum"]["16"] == 0.0
         and ps60["Y_cum"]["16"] > 0.015 and ps90["Y_cum"]["16"] > 0.042,
         f"Ps Y16: f0={ps0['Y_cum']['16']:.5f}, f60={ps60['Y_cum']['16']:.5f}, f90={ps90['Y_cum']['16']:.5f}")

    # Full 210-frame probe curves for door — uniform ref_B16 (32768x2 SPP) deduplicated by worldKey!
    curve_rows: List[Dict] = []
    for fi in range(210):
        st = load_state(root / "door" / "frames" / f"{fi:06d}" / "state.json")
        wk = st["worldKey"]
        if wk not in worldkey_probe_cache:
            worldkey_probe_cache[wk] = compute_frame_reference(
                root / "door", fi, device, bounces=16, spp_probes=32768, spp_images=0
            )
        rm = worldkey_probe_cache[wk]
        by_name = {p["name"]: p for p in rm["probes"]}
        curve_rows.append({
            "frame": fi,
            "doorOpen": round(float(st["doorOpen"]), 6),
            "P-_D": by_name["P-"]["D"][0],
            "P+_D": by_name["P+"]["D"][0],
            "Ps_D": by_name["Ps"]["D"][0],
            "P-_Y_G": by_name["P-"]["Y_cum"]["16"],
            "P+_Y_G": by_name["P+"]["Y_cum"]["16"],
            "Ps_Y_G": by_name["Ps"]["Y_cum"]["16"],
            "Po_Y_G": by_name["Po"]["Y_cum"]["16"],
        })

    curves_csv = eval_dir / "curves.csv"
    with open(curves_csv, "w", newline="", encoding="utf-8") as cf:
        wr = csv.DictWriter(cf, fieldnames=list(curve_rows[0].keys()))
        wr.writeheader()
        wr.writerows(curve_rows)
    build_curve_plot_png(curve_rows, prev_dir / "door_210f_curves.png")

    # Save per-frame calibration summary CSV
    pf_csv = eval_dir / "per_frame.csv"
    with open(pf_csv, "w", newline="", encoding="utf-8") as pf:
        fields = ["run", "frame", "passed", "interiorIdMatchPct", "posP99Mm", "normalDotP01", "directRelL2Pct", "leakPx", "motionP95Px"]
        wr = csv.DictWriter(pf, fieldnames=fields)
        wr.writeheader()
        for rname, rep in run_checks.items():
            for fr in rep["frames"]:
                if not fr["hasImages"]:
                    continue
                g = fr.get("geometry", {})
                d = fr.get("direct", {})
                m = fr.get("motion", {})
                wr.writerow({
                    "run": rname,
                    "frame": fr["logicalFrame"],
                    "passed": fr["passed"],
                    "interiorIdMatchPct": g.get("interiorIdMatchPct", ""),
                    "posP99Mm": g.get("posP99Mm", ""),
                    "normalDotP01": g.get("normalDotP01", ""),
                    "directRelL2Pct": d.get("nonShadowEdgeRelL2Pct", ""),
                    "leakPx": d.get("lightLeakPx", ""),
                    "motionP95Px": m.get("p95PxErr", ""),
                })

    summary = {
        "suite": "calibration",
        "solverEvaluated": "none",
        "giAlgorithmRated": False,
        "calibrationPassed": len(failures) == 0,
        "failureCount": len(failures),
        "failures": failures,
        "keyframeConvergence": {
            f"door_f{kf}": {
                p["name"]: {"D": p["D"][0], "Y_cum": p["Y_cum"], "conv12_16_pct": p["conv_12_to_16_pct"], "sigma_rel_pct": p["ab_noise"]["sigma_rel_pct"]}
                for p in key_refs[kf]["probes"] if p["name"] in ("P-", "P+", "Ps", "Po")
            }
            for kf in (0, 60, 90, 150, 180)
        },
        "keyframeImageNoise": {
            f"door_f{kf}": key_refs[kf]["imageSummary"] for kf in (60, 90)
        },
        "mazePd": {
            "D": pd_mz["D"],
            "Y_cum": pd_mz["Y_cum"],
            "conv12_16_pct": pd_mz["conv_12_to_16_pct"],
            "ab_noise": pd_mz["ab_noise"],
        },
        "offscreenPo": {
            "open_Y16": po_oo["Y_cum"]["16"],
            "closed_Y16": po_oc["Y_cum"]["16"],
        },
        "coldStartRepeatBitIdentical": repeat_ok,
        "actorColorBleed": actor_summary,
        "doorCaptureCheckKeyframes": {
            f"f{fr['logicalFrame']}": {
                "geometry": fr["geometry"],
                "direct": fr["direct"],
                "radiometry": fr["radiometry"],
                "motion": fr["motion"],
            }
            for fr in run_checks["door"]["frames"]
            if fr["logicalFrame"] in (0, 60, 90, 150, 180) and fr["hasImages"]
        },
        "previews": [
            str(prev_dir / "door_f060_4panel.png"),
            str(prev_dir / "door_f090_4panel.png"),
            str(prev_dir / "door_210f_curves.png"),
        ],
    }
    write_json_atomic(eval_dir / "summary.json", summary)
    print("\n============================================================")
    if failures:
        print(f"CALIBRATION SUITE FAILED ({len(failures)} failures):")
        for fl in failures:
            print(f"  - {fl}")
        return 1
    print(f"CALIBRATION SUITE PASSED! First-Review artifacts -> {eval_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DynamicGI_Lab Calibration & Evaluation Suite")
    ap.add_argument("--suite", default="calibration", choices=["calibration"])
    ap.add_argument("--root", required=True, help="Root output directory containing run subfolders")
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    return run_calibration_suite(Path(args.root), device)


if __name__ == "__main__":
    raise SystemExit(main())
