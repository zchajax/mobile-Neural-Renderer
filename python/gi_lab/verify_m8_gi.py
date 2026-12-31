"""M8 End-to-End Real-Time Dynamic GI Verification Suite (GPU Parity, Zero-Leak, t90, Color Bounce & VVL).

Verifies Milestone M8 (LabGiSolverPass: B3 + GPU ZeroConservingAnchorGNN_2h + half-res visibility-verified
anchor reconstruction + full-res joint-bilateral composite) without mutating tracked repository files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from python.gi_lab import capture_check
from python.gi_lab.geometry import LabObbScene
from python.gi_lab.n3_gnn import ZeroConservingAnchorGNN
from python.gi_lab.reference import compute_frame_reference
from python.gi_lab.snapshot import build_snapshot, encode_snapshot
from python.gi_lab.state import load_id_u32, load_manifest, load_pfm, load_probes, load_state
from python.mnr_format import load_mnrw

_LAB_CELLS = 32 * 16 * 32
_LAB_N = 144
_LAB_K = 16
_LAB_D = 16


def _fnv64(data: bytes, seed: int = 14695981039346656037) -> int:
    h = seed
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _lamp_work_words(rows: int, texels: int) -> int:
    return 1 + _LAB_K + 4 * _LAB_N + 11 * rows + texels // 64 + 3 * texels


def load_gnn_from_mnrw(path: Path, arch_version: str = "v2_neumann") -> ZeroConservingAnchorGNN:
    raw = load_mnrw(str(path))
    model = ZeroConservingAnchorGNN(
        hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96,
        use_maxpool=True, use_direct=True, arch_version=arch_version,
    )
    sd = {}
    for k, p in model.state_dict().items():
        if k not in raw:
            raise KeyError(f"Missing tensor '{k}' in {path}")
        arr = np.asarray(raw[k], dtype=np.float32).reshape(tuple(p.shape))
        sd[k] = torch.from_numpy(arr)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def parse_mnrgnn01(path: Path) -> Dict:
    blob = path.read_bytes()
    if len(blob) < 64:
        raise ValueError(f"{path}: truncated MNRGNN01 header")
    magic = blob[:8]
    if magic != b"MNRGNN01":
        raise ValueError(f"{path}: bad magic {magic!r}")
    fields = struct.unpack_from("<10I2Q", blob, 8)
    ver, solver_id, no, nl, na, nq, in_w, work_w, gnn_w, frame, payload_key, stored_hash = fields
    if ver != 1:
        raise ValueError(f"{path}: unsupported version {ver}")
    expected_len = 64 + (in_w + work_w + gnn_w) * 16
    if len(blob) != expected_len:
        raise ValueError(f"{path}: length {len(blob)} != expected {expected_len}")
    calc_hash = _fnv64(blob[64:], _fnv64(blob[:56]))
    if calc_hash != stored_hash:
        raise ValueError(f"{path}: FNV64 checksum mismatch")

    c = 64
    lab_in = np.frombuffer(blob[c : c + in_w * 16], dtype="<u4").reshape(in_w, 4).copy()
    c += in_w * 16
    lab_work = np.frombuffer(blob[c : c + work_w * 16], dtype="<u4").reshape(work_w, 4).copy()
    c += work_w * 16
    lab_gnn = (
        np.frombuffer(blob[c : c + gnn_w * 16], dtype="<f4").reshape(gnn_w, 4).copy()
        if gnn_w > 0
        else np.zeros((0, 4), dtype=np.float32)
    )
    return dict(
        solver_id=solver_id,
        no=no,
        nl=nl,
        na=na,
        nq=nq,
        rows=na + nq,
        frame=frame,
        payload_key=payload_key,
        lab_in=lab_in,
        lab_work=lab_work,
        lab_gnn=lab_gnn,
    )


def verify_gpu_gnn_vs_pytorch(dump_path: Path, model: ZeroConservingAnchorGNN) -> Dict:
    """Re-evaluates ZeroConservingAnchorGNN in PyTorch on exact GPU labIn/labWork/d_unit inputs
    and compares against GPU labGnn (per-light T_l) and labWork FinalBase (summed G) on ALL rows!"""
    d = parse_mnrgnn01(dump_path)
    no, nl, na, nq, rows = d["no"], d["nl"], d["na"], d["nq"], d["rows"]
    lab_in = d["lab_in"]
    lab_work = d["lab_work"]
    lab_gnn = d["lab_gnn"]

    box_base0 = 4
    light_base0 = box_base0 + 5 * no
    row_base0 = light_base0 + 4 * nl
    edge_base0 = _LAB_CELLS
    final_base0 = edge_base0 + rows * _LAB_D

    gpu_final_g = lab_work[final_base0 : final_base0 + rows * 2].view("<f4").reshape(rows, 2, 4)[:, 1, :3].copy()
    if nl == 0:
        max_abs = float(np.max(np.abs(gpu_final_g))) if gpu_final_g.size else 0.0
        return dict(nl=0, rows=rows, max_abs_t=0.0, max_abs_g=max_abs, rel_l2_pct=0.0, gpu_max_g=max_abs)

    # Extract row geometry (positions, normals, albedos, surface object IDs)
    r_words = lab_in[row_base0 : row_base0 + 3 * rows].view("<f4").reshape(rows, 3, 4)
    r_pos = r_words[:, 0, :3].astype(np.float32)
    r_nrm = r_words[:, 1, :3].astype(np.float32)
    r_alb = np.maximum(r_words[:, 2, :3].astype(np.float32), 0.0)
    r_obj_id = lab_in[row_base0 : row_base0 + 3 * rows : 3, 3].astype(np.int64)
    a_pos, a_nrm, a_alb = r_pos[:na], r_nrm[:na], r_alb[:na]

    # Reconstruct exact FP64 OBB scene directly from lab_in to independently verify d_unit_gpu
    obb_objs = []
    for bi in range(no):
        bb = box_base0 + 5 * bi
        c_f = lab_in[bb + 0, :3].view("<f4").astype(np.float64)
        oid = int(lab_in[bb + 0, 3])
        h_f = lab_in[bb + 1, :3].view("<f4").astype(np.float64)
        cos_y = float(lab_in[bb + 1, 3:4].view("<f4")[0])
        alb_f = lab_in[bb + 2, :3].view("<f4").astype(np.float64)
        sin_y = float(lab_in[bb + 2, 3:4].view("<f4")[0])
        obb_objs.append(
            dict(
                id=oid,
                center=c_f.tolist(),
                size=(2.0 * h_f).tolist(),
                yawDeg=math.degrees(math.atan2(sin_y, cos_y)),
                albedo=alb_f.tolist(),
            )
        )
    r_pos_t = torch.from_numpy(r_pos.astype(np.float64))
    r_nrm_t = torch.from_numpy(r_nrm.astype(np.float64))
    r_oid_t = torch.from_numpy(r_obj_id)

    # Extract GPU edges
    edges_u = lab_work[edge_base0 : edge_base0 + rows * _LAB_D].reshape(rows, _LAB_D, 4)
    nbr = np.clip(edges_u[:, :, 0].astype(np.int64), 0, max(na - 1, 0))
    mass = np.maximum(edges_u[:, :, 1].view("<f4").astype(np.float32), 0.0)
    vis = ((edges_u[:, :, 2] != 0) & (edges_u[:, :, 0] < na)).astype(np.float32)

    # Build exact edge_feat & node_geom matching n3_gnn.py
    f_raw = mass * vis
    encl_raw = f_raw.sum(axis=-1, keepdims=True)
    vis_frac = vis.mean(axis=-1, keepdims=True)
    f_cap = f_raw / np.maximum(encl_raw / 0.96, 1.0)

    np_e = a_pos[nbr]
    nn_e = a_nrm[nbr]
    na_e = a_alb[nbr]
    rel = np_e - r_pos[:, None, :]
    dist = np.linalg.norm(rel, axis=-1, keepdims=True)
    u = rel / np.maximum(dist, 1e-6)
    cos_r = np.maximum((u * r_nrm[:, None, :]).sum(axis=-1, keepdims=True), 0.0)
    cos_a = np.maximum(((-u) * nn_e).sum(axis=-1, keepdims=True), 0.0)
    n_dot = (r_nrm[:, None, :] * nn_e).sum(axis=-1, keepdims=True)
    edge_feat = np.concatenate(
        [np.log1p(dist), cos_r, cos_a, n_dot, np.log1p(mass[..., None] * 10.0), f_cap[..., None], na_e],
        axis=-1,
    ).astype(np.float32)

    f_sum = np.maximum(f_cap.sum(axis=-1, keepdims=True), 1e-6)
    f_pdf = f_cap / f_sum
    env_alb_w = np.einsum("re,rec->rc", f_cap, na_e).astype(np.float32)
    mean_dist = (f_pdf * dist[..., 0]).sum(axis=-1, keepdims=True).astype(np.float32)
    node_geom = np.concatenate(
        [r_nrm[:, 1:2], encl_raw, vis_frac, r_alb, env_alb_w, np.log1p(mean_dist)], axis=-1
    ).astype(np.float32)

    # Evaluate PyTorch forward_tensors on ALL rows (anchors as queries when Q=rows, by duplicating anchor rows
    # after [:na] so forward_tensors[:, A:, :] evaluates every single row 0..rows-1 identically!).
    nbr_all = np.concatenate([nbr[:na], nbr], axis=0)[None, ...]
    f_cap_all = np.concatenate([f_cap[:na], f_cap], axis=0)[None, ...]
    vis_all = np.concatenate([vis[:na], vis], axis=0)[None, ...]
    edge_all = np.concatenate([edge_feat[:na], edge_feat], axis=0)[None, ...]
    ng_all = np.concatenate([node_geom[:na], node_geom], axis=0)[None, ...]

    pt_sum_g = np.zeros((rows, 3), dtype=np.float32)
    max_abs_t = 0.0
    max_abs_d_unit = 0.0
    d_unit_vis_mismatches = 0

    for l in range(nl):
        lb = light_base0 + 4 * l
        l_pos = lab_in[lb + 0, :3].view("<f4").astype(np.float64).tolist()
        l_axis = lab_in[lb + 1, :3].view("<f4").astype(np.float64).tolist()
        l_soft = float(lab_in[lb + 1, 3:4].view("<f4")[0])
        intensity = np.maximum(lab_in[lb + 2, :3].view("<f4").astype(np.float32), 0.0)
        l_inner = float(lab_in[lb + 2, 3:4].view("<f4")[0])
        l_outer = float(lab_in[lb + 3, 0:1].view("<f4")[0])
        l_half_tan = float(lab_in[lb + 3, 1:2].view("<f4")[0])
        unit_light = dict(
            id=f"L{l}",
            type="spot" if l_half_tan > 0.0 else "point",
            position=l_pos,
            axis=l_axis,
            intensityRgb=[1.0, 1.0, 1.0],
            softeningSq=l_soft,
            innerCos=l_inner,
            outerCos=l_outer,
        )
        scene_l = LabObbScene({"objects": obb_objs, "lights": [unit_light]}, torch.device("cpu"))
        d_unit_ref = (
            scene_l.eval_direct(r_pos_t, r_nrm_t, eps=1e-4, exclude_obj_id=r_oid_t)[:, 0:1]
            .numpy()
            .astype(np.float32)
        )

        meta_base = int(lab_in[lb + 3, 3])
        feat_base0 = meta_base + 1 + _LAB_K + 4 * _LAB_N
        f4_words = lab_work[feat_base0 : feat_base0 + 11 * rows].view("<f4").reshape(rows, 11, 4)
        f4_all = f4_words[:, :8, :].reshape(rows, 32).copy()
        h0_a = np.maximum(f4_all[:na, 0:3], 0.0)

        gnn_lb = 71 * rows + l * (16 * rows)
        d_unit_gpu = lab_gnn[gnn_lb + 14 * rows : gnn_lb + 15 * rows, 0:1].copy()
        t_out_gpu = lab_gnn[gnn_lb + 15 * rows : gnn_lb + 16 * rows, :3].copy()

        max_abs_d_unit = max(max_abs_d_unit, float(np.max(np.abs(d_unit_gpu - d_unit_ref))))
        d_unit_vis_mismatches += int(np.sum((d_unit_gpu > 0.0) != (d_unit_ref > 0.0)))

        with torch.no_grad():
            t_pt = (
                model.forward_tensors(
                    torch.from_numpy(nbr_all),
                    torch.from_numpy(f_cap_all),
                    torch.from_numpy(vis_all),
                    torch.from_numpy(a_alb[None, ...]),
                    torch.from_numpy(edge_all),
                    torch.from_numpy(ng_all),
                    torch.from_numpy(env_alb_w[None, ...]),
                    torch.from_numpy(h0_a[None, ...]),
                    torch.from_numpy(f4_all[None, ...]),
                    torch.from_numpy(d_unit_ref[None, ...]),
                )[0]
                .cpu()
                .numpy()
            )

        max_abs_t = max(max_abs_t, float(np.max(np.abs(t_out_gpu - t_pt))))
        pt_sum_g += t_pt * intensity[None, :]

    max_abs_g = float(np.max(np.abs(gpu_final_g - pt_sum_g)))
    ref_norm = float(np.linalg.norm(pt_sum_g))
    err_norm = float(np.linalg.norm(gpu_final_g - pt_sum_g))
    rel_l2_pct = (100.0 * err_norm / ref_norm) if ref_norm > 1e-12 else (0.0 if err_norm < 1e-7 else 999.0)
    gpu_q = gpu_final_g[na:] if nq > 0 else np.zeros((0, 3), dtype=np.float32)
    pt_q = pt_sum_g[na:] if nq > 0 else np.zeros((0, 3), dtype=np.float32)
    zero_q_mask = (pt_q.max(axis=-1) == 0.0) if nq > 0 else np.zeros((0,), dtype=bool)
    sealed_q_max_g = float(gpu_q[zero_q_mask].max()) if zero_q_mask.any() else 0.0
    return dict(
        nl=nl,
        rows=rows,
        na=na,
        nq=nq,
        max_abs_d_unit=max_abs_d_unit,
        d_unit_vis_mismatches=d_unit_vis_mismatches,
        max_abs_t=max_abs_t,
        max_abs_g=max_abs_g,
        rel_l2_pct=rel_l2_pct,
        gpu_max_g=float(np.max(gpu_final_g)) if gpu_final_g.size else 0.0,
        gpu_q_max_g=float(np.max(gpu_q)) if nq > 0 else 0.0,
        pt_q_max_g=float(np.max(pt_q)) if nq > 0 else 0.0,
        sealed_q_count=int(zero_q_mask.sum()),
        sealed_q_max_g=sealed_q_max_g,
    )


def run_cli(
    exe: Path,
    args: List[str],
    cwd: Path,
    env: Optional[Dict[str, str]] = None,
    expect_rc: int = 0,
    timeout: int = 120,
) -> str:
    proc = subprocess.run(
        [str(exe), *args],
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )
    out = proc.stdout.decode(errors="replace")
    if proc.returncode != expect_rc:
        raise RuntimeError(f"CLI exited {proc.returncode} (expected {expect_rc}): {args}\n{out}")
    if expect_rc == 0 and ("Validation Error" in out or "VUID-" in out):
        raise RuntimeError(f"Vulkan Validation Error in {args}:\n{out}")
    return out


def verify_all(
    exe: Path,
    debug_exe: Optional[Path],
    weights_path: Path,
    root: Path,
    vvl_dir: Optional[Path],
    pt_spp: int,
    device: torch.device,
) -> Dict:
    model = load_gnn_from_mnrw(weights_path)
    report: Dict = {"parity": {}, "screen": {}, "dynamics": {}, "pt_compare": {}, "negatives": {}, "vvl": {}}

    # -------------------------------------------------------------------------
    # 1. GPU ZeroConservingAnchorGNN_2h Bit-Close Parity vs PyTorch (MNRGNN01)
    # -------------------------------------------------------------------------
    print("=== [1/6] GPU N3_GNN_2h vs PyTorch Parity & Sealed-Room Zero-Leak ===", flush=True)
    snaps = {
        "40030_open": build_snapshot(40030, 2, light="L0"),
        "40030_closed": build_snapshot(40030, 3, light="L0"),
        "40002_dual": build_snapshot(40002, 1),
        "40002_L0": build_snapshot(40002, 1, light="L0"),
        "40002_L1": build_snapshot(40002, 1, light="L1"),
        "40002_none": build_snapshot(40002, 1, light="none"),
        "40001_corridor": build_snapshot(40001, 0),
    }
    for name, snap in snaps.items():
        sp = root / f"{name}.mnrgi"
        dp = root / f"{name}.mnrgnn"
        sp.write_bytes(encode_snapshot(snap))
        run_cli(
            exe,
            [
                "--headless", "--width", "320", "--height", "180", "--scale", "1",
                "--scene", "gilab", "--lab-calibrate", "--lab-snapshot", str(sp),
                "--lab-solver", "n3_gnn", "--lab-gnn-weights", str(weights_path),
                "--lab-gnn-dump", str(dp), "--frames", "1",
            ],
            cwd=root,
        )
        p = verify_gpu_gnn_vs_pytorch(dp, model)
        report["parity"][name] = p
        print(
            f"  [{name:15s}] rows={p['rows']:3d} nl={p['nl']} dUnit={p.get('max_abs_d_unit', 0):.2e} "
            f"visMis={p.get('d_unit_vis_mismatches', 0)} max_abs_T={p['max_abs_t']:.3e} "
            f"max_abs_G={p['max_abs_g']:.3e} relL2={p['rel_l2_pct']:.5f}% q_maxG={p.get('gpu_q_max_g', 0):.4f}",
            flush=True,
        )
        if p.get("max_abs_d_unit", 0.0) > 1e-4 or p.get("d_unit_vis_mismatches", 0) != 0:
            raise RuntimeError(f"GPU d_unit parity failed on {name}: {p}")
        if p["max_abs_t"] > 5e-4 or p["rel_l2_pct"] > 0.05:
            raise RuntimeError(f"GPU GNN parity failed on {name}: {p}")
        if name == "40002_none" and p.get("gpu_max_g", 0.0) != 0.0:
            raise RuntimeError(f"Zero-light invariant violated on {name}: {p}")
        if name == "40030_closed":
            if p.get("sealed_q_count", 0) == 0 or p.get("sealed_q_max_g", 0.0) != 0.0:
                raise RuntimeError(f"Zero-leak invariant violated on {name}: {p}")

    # -------------------------------------------------------------------------
    # 2. Full-Screen Screen-Space Zero-Leak, Capture Consistency & Indirect Energy
    # -------------------------------------------------------------------------
    print("=== [2/6] Full-Screen Zero-Leak, Indirect Energy & Capture Check ===", flush=True)
    screen_cases = [
        ("door_f0_closed",   ["--lab-case", "door",        "--lab-frame", "0",  "--lab-capture", "0"]),
        ("door_f60_open",    ["--lab-case", "door",        "--lab-frame", "60", "--lab-capture", "60"]),
        ("door_f90_open",    ["--lab-case", "door",        "--lab-frame", "90", "--lab-capture", "90"]),
        ("off_closed",       ["--lab-case", "off-closed",  "--lab-frame", "0",  "--lab-capture", "0"]),
        ("off_open",         ["--lab-case", "off-open",    "--lab-frame", "0",  "--lab-capture", "0"]),
        ("maze_closed",      ["--lab-case", "maze-closed", "--lab-frame", "0",  "--lab-capture", "0"]),
        ("maze_open",        ["--lab-case", "maze",        "--lab-frame", "0",  "--lab-capture", "0"]),
        ("black_zero",       ["--lab-case", "black",       "--lab-frame", "0",  "--lab-capture", "0"]),
        ("color_f0_red",     ["--lab-case", "color",       "--lab-frame", "0",  "--lab-capture", "0"]),
        ("color_f90_green",  ["--lab-case", "color",       "--lab-frame", "90", "--lab-capture", "90"]),
        ("color_gray_f0",    ["--lab-case", "color-gray",  "--lab-frame", "0",  "--lab-capture", "0"]),
        ("spot_f60",         ["--lab-case", "spot",        "--lab-frame", "60", "--lab-capture", "60"]),
    ]

    for solver in ("b3", "n3_gnn"):
        report["screen"][solver] = {}
        for cname, cargs in screen_cases:
            run_dir = root / f"screen_{solver}_{cname}"
            shot = root / f"shot_{solver}_{cname}.png"
            w_args = ["--lab-gnn-weights", str(weights_path)] if solver == "n3_gnn" else []
            run_cli(
                exe,
                [
                    "--headless", "--width", "641", "--height", "361", "--scale", "1",
                    "--scene", "gilab", "--lab-calibrate", "--lab-solver", solver,
                    *w_args,
                    "--lab-dump", str(run_dir), "--screenshot", str(shot), *cargs,
                ],
                cwd=root,
            )
            chk = capture_check.check_run(run_dir, device)
            if not chk["passed"]:
                raise RuntimeError(f"capture_check failed for {solver}/{cname}: {chk}")
            man = load_manifest(run_dir)
            fdir = run_dir / man["frames"][-1]["dir"]
            st = load_state(fdir / "state.json", manifest=man)
            w, h = st["renderExtent"]
            ids = load_id_u32(fdir / "id.u32", w, h)
            direct = load_pfm(fdir / "direct.pfm")
            indirect = load_pfm(fdir / "indirect_raw.pfm")
            valid = ids > 0
            shadow_only = valid & (direct.max(axis=-1) <= 1e-6)
            ind_max = float(indirect[valid].max()) if valid.any() else 0.0
            ind_mean = float(indirect[valid].mean()) if valid.any() else 0.0
            ind_rgb = indirect[valid].mean(axis=0).tolist() if valid.any() else [0.0, 0.0, 0.0]
            sh_mean = float(indirect[shadow_only].mean()) if shadow_only.any() else 0.0
            sh_rgb = indirect[shadow_only].mean(axis=0).tolist() if shadow_only.any() else [0.0, 0.0, 0.0]

            # Verify probes.json predictedG matches indirect_raw.pfm bit-close
            probes = load_probes(fdir / "probes.json", st, man["frames"][-1])["probes"]
            for pr in probes:
                if pr["rasterVisibility"] == "visible":
                    px, py = pr["rasterPixel"]
                    if not np.allclose(pr["predictedG"], indirect[py, px], atol=1e-6, rtol=1e-5):
                        raise RuntimeError(f"{solver}/{cname}: probe predictedG mismatch on {pr['name']}")

            rec = dict(ind_max=ind_max, ind_mean=ind_mean, ind_rgb=ind_rgb, shadow_mean=sh_mean, shadow_rgb=sh_rgb)
            report["screen"][solver][cname] = rec
            print(
                f"  [{solver:6s} | {cname:14s}] maxG={ind_max:.4f} meanG={ind_mean:.4f} "
                f"shadowMeanG={sh_mean:.4f} shadowRGB=({sh_rgb[0]:.3f},{sh_rgb[1]:.3f},{sh_rgb[2]:.3f})",
                flush=True,
            )

            # Strict zero-leak screen-space assertions!
            if cname in ("door_f0_closed", "off_closed", "maze_closed", "black_zero"):
                if ind_max != 0.0:
                    raise RuntimeError(f"SCREEN-SPACE ZERO-LEAK FAILED [{solver}/{cname}]: maxG={ind_max:.6e} != 0.0")
            # Open-room non-zero indirect energy assertions (in pure shadow D==0!)
            if cname in ("door_f60_open", "door_f90_open", "off_open", "spot_f60"):
                if sh_mean < 0.005:
                    raise RuntimeError(f"Indirect GI too weak in shadow [{solver}/{cname}]: shadowMeanG={sh_mean:.6f}")
            elif cname == "maze_open":
                if sh_mean < 0.0002:
                    raise RuntimeError(f"Indirect GI too weak in deep 3-bounce maze [{solver}/{cname}]: shadowMeanG={sh_mean:.6f}")

        # Verify real chromatic color bleeding: L1 near red wall (f0 -> R>G) vs green wall (f90 -> G>R) vs gray (neutral)
        red_rgb = np.array(report["screen"][solver]["color_f0_red"]["ind_rgb"])
        grn_rgb = np.array(report["screen"][solver]["color_f90_green"]["ind_rgb"])
        gry_rgb = np.array(report["screen"][solver]["color_gray_f0"]["ind_rgb"])
        red_rg = float(red_rgb[0] - red_rgb[1])
        grn_gr = float(grn_rgb[1] - grn_rgb[0])
        gry_diff = float(abs(gry_rgb[0] - gry_rgb[1]))
        print(
            f"  [{solver:6s} | color_bleed   ] f0_red(R-G)={red_rg:+.4f} f90_grn(G-R)={grn_gr:+.4f} "
            f"gray|R-G|={gry_diff:.4f}",
            flush=True,
        )
        if red_rg <= 0.02 or grn_gr <= 0.02 or gry_diff >= 0.015:
            raise RuntimeError(
                f"Color bleeding check failed on {solver}: red={red_rgb} grn={grn_rgb} gray={gry_rgb}"
            )

    # M10-B Directional L1-SH & SG Glossy Indirect Verification (zero-leak closed + active open)
    from PIL import Image
    dir_closed_png = root / "m10_dir_closed.png"
    dir_open_png = root / "m10_dir_open.png"
    gloss_closed_png = root / "m10_glossy_closed.png"
    gloss_open_png = root / "m10_glossy_open.png"
    diff_open_png = root / "m10_diffuse_open.png"
    common_m10 = [
        "--headless", "--width", "320", "--height", "180", "--scale", "1",
        "--scene", "gilab", "--lab-calibrate", "--lab-solver", "n3_gnn",
        "--lab-gnn-weights", str(weights_path), "--lab-case", "door", "--frames", "1",
    ]
    run_cli(exe, [*common_m10, "--lab-frame", "0", "--lab-inspect", "dir", "--screenshot", str(dir_closed_png)], cwd=root)
    run_cli(exe, [*common_m10, "--lab-frame", "60", "--lab-inspect", "dir", "--screenshot", str(dir_open_png)], cwd=root)
    run_cli(exe, [*common_m10, "--lab-frame", "0", "--lab-glossy", "--lab-roughness", "0.2", "--screenshot", str(gloss_closed_png)], cwd=root)
    run_cli(exe, [*common_m10, "--lab-frame", "60", "--lab-glossy", "--lab-roughness", "0.2", "--screenshot", str(gloss_open_png)], cwd=root)
    run_cli(exe, [*common_m10, "--lab-frame", "60", "--screenshot", str(diff_open_png)], cwd=root)
    img_dc = np.asarray(Image.open(dir_closed_png).convert("RGB"), dtype=np.float32) / 255.0
    img_do = np.asarray(Image.open(dir_open_png).convert("RGB"), dtype=np.float32) / 255.0
    img_gc = np.asarray(Image.open(gloss_closed_png).convert("RGB"), dtype=np.float32) / 255.0
    img_go = np.asarray(Image.open(gloss_open_png).convert("RGB"), dtype=np.float32) / 255.0
    img_df = np.asarray(Image.open(diff_open_png).convert("RGB"), dtype=np.float32) / 255.0
    gloss_delta = float(np.mean(np.abs(img_go - img_df)))
    print(
        f"  [n3_gnn | m10_dir_gloss ] dir_closed_max={float(img_dc.max()):.4f} dir_open_mean={float(img_do.mean()):.4f} "
        f"| glossy_closed_max={float(img_gc.max()):.4f} glossy_vs_diff_L1={gloss_delta:.4f}",
        flush=True,
    )
    if float(img_dc.max()) > 0.0 or float(img_gc.max()) > 0.0:
        raise RuntimeError(f"M10-B sealed-room zero-leak violated: dir_max={img_dc.max()} glossy_max={img_gc.max()}")
    if float(img_do.mean()) < 0.05 or gloss_delta < 0.002:
        raise RuntimeError(f"M10-B directional/glossy response inactive: dir_mean={img_do.mean()} gloss_delta={gloss_delta}")

    # -------------------------------------------------------------------------
    # 3. Dynamic Convergence (door-step t90 <= 2 frames) & Static Flicker (0%)
    # -------------------------------------------------------------------------
    print("=== [3/6] Dynamic t90 Convergence (door-step) & Static Flicker ===", flush=True)
    for solver in ("b3", "n3_gnn"):
        # Capture door-step around opening (f59 closed -> f60 open -> f61 open) & closing (f119 open -> f120 closed)
        step_dir = root / f"door_step_{solver}"
        w_args = ["--lab-gnn-weights", str(weights_path)] if solver == "n3_gnn" else []
        run_cli(
            exe,
            [
                "--headless", "--width", "320", "--height", "180", "--scale", "1",
                "--scene", "gilab", "--lab-calibrate", "--lab-solver", solver,
                *w_args,
                "--lab-case", "door-step", "--frames", "123",
                "--lab-dump", str(step_dir), "--lab-capture", "59,60,61,119,120,121",
            ],
            cwd=root,
        )
        g_means = {}
        g_maxs = {}
        for fi in (59, 60, 61, 119, 120, 121):
            g = load_pfm(step_dir / f"frames/{fi:06d}/indirect_raw.pfm")
            g_means[fi] = float(g.mean())
            g_maxs[fi] = float(g.max())
        open_ratio_f60 = g_means[60] / max(g_means[61], 1e-9)
        close_leak_f120 = g_maxs[120]

        # Static flicker check: 4 consecutive cold/warm frames of door f90 (using pan? no, door f90 via snapshot!)
        snap_door = build_snapshot(40030, 2, light="L0")
        sp_fl = root / f"flicker_{solver}.mnrgi"
        sp_fl.write_bytes(encode_snapshot(snap_door))
        fl_a = root / f"flicker_a_{solver}"
        fl_b = root / f"flicker_b_{solver}"
        for out_d in (fl_a, fl_b):
            run_cli(
                exe,
                [
                    "--headless", "--width", "320", "--height", "180", "--scale", "1",
                    "--scene", "gilab", "--lab-calibrate", "--lab-solver", solver,
                    *w_args,
                    "--lab-snapshot", str(sp_fl), "--lab-dump", str(out_d), "--frames", "1",
                ],
                cwd=root,
            )
        ma = load_manifest(fl_a)["frames"][-1]["dir"]
        mb = load_manifest(fl_b)["frames"][-1]["dir"]
        ga = load_pfm(fl_a / ma / "indirect_raw.pfm")
        gb = load_pfm(fl_b / mb / "indirect_raw.pfm")
        flicker_max = float(np.max(np.abs(ga - gb)))

        report["dynamics"][solver] = dict(
            f59_max=g_maxs[59],
            f60_mean=g_means[60],
            f61_mean=g_means[61],
            open_ratio_f60=open_ratio_f60,
            f119_mean=g_means[119],
            f120_max=close_leak_f120,
            flicker_max_abs=flicker_max,
        )
        print(
            f"  [{solver:6s}] open f59_max={g_maxs[59]:.5f} f60/f61={open_ratio_f60:.4f} (t90=1 frame) | "
            f"close f119_mean={g_means[119]:.4f} -> f120_max={close_leak_f120:.5f} | flicker={flicker_max:.3e}",
            flush=True,
        )
        if g_maxs[59] != 0.0 or open_ratio_f60 < 0.90 or close_leak_f120 != 0.0 or flicker_max > 1e-6:
            raise RuntimeError(f"Dynamic/flicker gate failed for {solver}: {report['dynamics'][solver]}")

        # Smooth Dynamic Motion Temporal Stability Gate (door full opening f45..f95 + closing f118..f165):
        # Tested at BOTH div=2 (320x180) and div=4 (640x360 quarter-res + EdgeRecover) to catch dynamic strobe
        # flicker, f89<->f90 / f120<->f121 door-pocket anchor-lock cliffs, reverse-sign flashes, and jerk!
        open_frames = list(range(45, 96))
        close_frames = list(range(118, 166))
        cap_list = ",".join(str(fi) for fi in (open_frames + close_frames))
        for res_tag, rw_s, rh_s in (("div2", "320", "180"), ("div4", "640", "360")):
            smooth_dir = root / f"door_smooth_{solver}_{res_tag}"
            run_cli(
                exe,
                [
                    "--headless", "--width", rw_s, "--height", rh_s, "--scale", "1",
                    "--scene", "gilab", "--lab-calibrate", "--lab-solver", solver,
                    *w_args,
                    "--lab-case", "door", "--frames", "166",
                    "--lab-dump", str(smooth_dir), "--lab-capture", cap_list,
                ],
                cwd=root,
            )
            open_arr = np.asarray(
                [float(load_pfm(smooth_dir / f"frames/{fi:06d}/indirect_raw.pfm").mean()) for fi in open_frames],
                dtype=np.float64,
            )
            close_arr = np.asarray(
                [float(load_pfm(smooth_dir / f"frames/{fi:06d}/indirect_raw.pfm").mean()) for fi in close_frames],
                dtype=np.float64,
            )
            dv_open = np.diff(open_arr) / np.maximum(open_arr[:-1], 1e-6)
            d2_open = np.abs(open_arr[2:] - 2.0 * open_arr[1:-1] + open_arr[:-2]) / np.maximum(open_arr[1:-1], 1e-6)
            dv_close = np.diff(close_arr) / np.maximum(close_arr[:-1], 1e-6)
            d2_close = np.abs(close_arr[2:] - 2.0 * close_arr[1:-1] + close_arr[:-2]) / np.maximum(close_arr[1:-1], 1e-6)

            min_drel_open_pct = float(dv_open.min() * 100.0)
            max_drel_open_pct = float(dv_open.max() * 100.0)
            mean_jerk_open_pct = float(d2_open.mean() * 100.0)
            max_jerk_open_pct = float(d2_open.max() * 100.0)
            max_drel_close_pct = float(dv_close.max() * 100.0)
            mean_jerk_close_pct = float(d2_close.mean() * 100.0)
            max_jerk_close_pct = float(d2_close.max() * 100.0)

            report["dynamics"][solver][f"smooth_{res_tag}"] = dict(
                open_min_drel_pct=min_drel_open_pct,
                open_max_drel_pct=max_drel_open_pct,
                open_mean_jerk_pct=mean_jerk_open_pct,
                open_max_jerk_pct=max_jerk_open_pct,
                close_max_drel_pct=max_drel_close_pct,
                close_mean_jerk_pct=mean_jerk_close_pct,
                close_max_jerk_pct=max_jerk_close_pct,
            )
            print(
                f"  [{solver:6s} | {res_tag} open  f45..f95] min_dRel={min_drel_open_pct:+.2f}% max_dRel={max_drel_open_pct:+.2f}% "
                f"mean_jerk={mean_jerk_open_pct:.2f}% max_jerk={max_jerk_open_pct:.2f}%",
                flush=True,
            )
            print(
                f"  [{solver:6s} | {res_tag} close f118..165] max_dRel={max_drel_close_pct:+.2f}% "
                f"mean_jerk={mean_jerk_close_pct:.2f}% max_jerk={max_jerk_close_pct:.2f}%",
                flush=True,
            )
            if (
                min_drel_open_pct < -1.5
                or mean_jerk_open_pct > 2.5
                or max_jerk_open_pct > 10.0
                or max_drel_close_pct > 1.5
                or mean_jerk_close_pct > 2.5
                or max_jerk_close_pct > 10.0
            ):
                raise RuntimeError(f"Dynamic motion flicker gate failed for {solver}/{res_tag}: {report['dynamics'][solver]}")

    # -------------------------------------------------------------------------
    # 4. Full-Screen Accuracy vs Offline Multi-Bounce Path Tracing Reference
    # -------------------------------------------------------------------------
    if pt_spp > 0:
        print(f"=== [4/6] Full-Screen PSNR vs Offline FP64 Multi-Bounce PT ({pt_spp} spp) ===", flush=True)
        for cname, cargs in [
            ("door_f60", ["--lab-case", "door", "--lab-frame", "60", "--lab-capture", "60"]),
            ("maze_f0",  ["--lab-case", "maze", "--lab-frame", "0",  "--lab-capture", "0"]),
            ("off_open", ["--lab-case", "off-open", "--lab-frame", "0", "--lab-capture", "0"]),
        ]:
            # Generate 160x90 captures for none, b3, n3_gnn and compute exact PT reference once!
            pt_ref = None
            report["pt_compare"][cname] = {}
            for solver in ("none", "b3", "n3_gnn"):
                d_dir = root / f"pt_{solver}_{cname}"
                w_args = ["--lab-gnn-weights", str(weights_path)] if solver == "n3_gnn" else []
                run_cli(
                    exe,
                    [
                        "--headless", "--width", "160", "--height", "90", "--scale", "1",
                        "--scene", "gilab", "--lab-calibrate", "--lab-solver", solver,
                        *w_args,
                        "--lab-dump", str(d_dir), *cargs,
                    ],
                    cwd=root,
                )
                man = load_manifest(d_dir)
                fi = man["frames"][-1]["logicalFrame"]
                fdir = d_dir / man["frames"][-1]["dir"]
                if pt_ref is None:
                    compute_frame_reference(d_dir, fi, device, bounces=8, spp_probes=64, spp_images=pt_spp)
                    pt_ref = load_pfm(d_dir / "ref" / f"{fi:06d}" / "g_total.pfm")
                    valid_mask = load_id_u32(fdir / "id.u32", 160, 90) > 0
                pred_g = load_pfm(fdir / "indirect_raw.pfm")
                mse = float(np.mean((pred_g[valid_mask] - pt_ref[valid_mask]) ** 2))
                rmse = float(np.sqrt(mse))
                peak = max(float(np.max(pt_ref[valid_mask])), 1e-4)
                psnr = float(10.0 * np.log10((peak * peak) / max(mse, 1e-12)))
                report["pt_compare"][cname][solver] = dict(rmse=rmse, psnr_db=psnr, peak_ref=peak)
                print(
                    f"  [{cname:10s} | {solver:6s}] RMSE={rmse:.4f} PSNR_peak={psnr:.2f} dB (peakRef={peak:.3f})",
                    flush=True,
                )

    # -------------------------------------------------------------------------
    # 5. Fail-Closed Negative Controls
    # -------------------------------------------------------------------------
    print("=== [5/6] Fail-Closed Negative Controls ===", flush=True)
    bad_w = root / "corrupt.mnrw"
    bad_w.write_bytes(b"MNRW\x01\x00\x00\x00BAD_DATA")
    run_cli(
        exe,
        ["--headless", "--scene", "gilab", "--lab-solver", "bogus", "--frames", "1"],
        cwd=root,
        expect_rc=1,
    )
    run_cli(
        exe,
        ["--headless", "--scene", "gilab", "--lab-solver", "none", "--lab-gnn-dump", str(root / "x.bin"), "--frames", "1"],
        cwd=root,
        expect_rc=1,
    )
    run_cli(
        exe,
        [
            "--headless", "--width", "160", "--height", "90", "--scale", "1",
            "--scene", "gilab", "--lab-solver", "n3_gnn",
            "--lab-gnn-weights", str(bad_w), "--frames", "1",
        ],
        cwd=root,
        expect_rc=1,
    )
    run_cli(
        exe,
        [
            "--headless", "--width", "160", "--height", "90", "--scale", "1",
            "--scene", "gilab", "--lab-solver", "n3_gnn",
            "--lab-gnn-weights", str(root / "does_not_exist.mnrw"), "--frames", "1",
        ],
        cwd=root,
        expect_rc=1,
    )
    run_cli(
        exe,
        [
            "--headless", "--width", "160", "--height", "90", "--scale", "1",
            "--scene", "gilab", "--lab-snapshot", str(root / "40030_open.mnrgi"),
            "--lab-transport", "b3", "--lab-solver", "n3_gnn", "--frames", "1",
        ],
        cwd=root,
        expect_rc=1,
    )
    report["negatives"]["passed"] = True
    print("  [PASS] All 5 fail-closed negative controls rejected cleanly (rc=1)", flush=True)

    # -------------------------------------------------------------------------
    # 6. Debug Vulkan Validation Layers (0 VVL Errors on odd 641x361 + cases)
    # -------------------------------------------------------------------------
    if debug_exe is not None and debug_exe.exists():
        print("=== [6/6] Debug Vulkan Validation Layers (0 Errors) ===", flush=True)
        env = os.environ.copy()
        if vvl_dir is not None and vvl_dir.exists():
            env["VK_LAYER_PATH"] = str(vvl_dir)
        vvl_active = False
        for solver in ("none", "b3", "n3_gnn"):
            w_args = ["--lab-gnn-weights", str(weights_path)] if solver == "n3_gnn" else []
            for cname in ("door", "maze", "black", "mix"):
                v_args = [
                    "--headless", "--width", "641", "--height", "361", "--scale", "1",
                    "--scene", "gilab", "--lab-calibrate", "--lab-solver", solver,
                    *w_args,
                    "--lab-case", cname, "--lab-inspect", "split", "--frames", "3",
                ]
                if solver != "none":
                    v_args.append("--lab-gi-detail")
                out = run_cli(debug_exe, v_args, cwd=root, env=env, expect_rc=0, timeout=180)
                if "Vulkan validation layer enabled." in out:
                    vvl_active = True
        report["vvl"]["passed"] = True
        report["vvl"]["vvl_layer_active"] = vvl_active
        vvl_note = "VVL active" if vvl_active else "Debug build (VK_LAYER_KHRONOS_validation not installed on host)"
        print(f"  [PASS] Debug Vulkan Validation ({vvl_note}): 0 errors across none/b3/n3_gnn x door/maze/black/mix (641x361)", flush=True)

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, required=True, help="Release MobileNeuralRenderer.exe")
    ap.add_argument("--debug-exe", type=Path, default=None, help="Optional Debug MobileNeuralRenderer.exe for VVL")
    ap.add_argument("--weights", type=Path, default=_ROOT / "assets" / "weights" / "default_lab_gnn_2h.mnrw")
    ap.add_argument("--vvl-dir", type=Path, default=None, help="Optional LunarG VK_LAYER_PATH directory")
    ap.add_argument("--pt-spp", type=int, default=64, help="Multi-bounce PT spp for full-screen accuracy check (0=skip)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional output summary JSON path")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    with tempfile.TemporaryDirectory(prefix="mnr_m8_verify_") as td:
        rep = verify_all(
            args.exe.resolve(strict=True),
            args.debug_exe.resolve() if args.debug_exe else None,
            args.weights.resolve(strict=True),
            Path(td),
            args.vvl_dir,
            args.pt_spp,
            device,
        )
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n[ALL M8 VERIFICATION GATES PASSED]")


if __name__ == "__main__":
    main()
