"""Cross-end geometry, direct-lighting, Lo, and motion-vector consistency check (Manual Sections 6.4 & 7.1)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .geometry import LabObbScene
from .state import (
    generate_primary_rays,
    load_id_u32,
    load_manifest,
    load_pfm,
    load_probes,
    load_state,
    unproject_depth_to_world,
    validate_transition,
    write_json_atomic,
)


def compute_edge_mask(ids: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Marks pixels within 1 pixel of an objectId discontinuity or >2% relative depth step."""
    h, w = ids.shape
    edge = np.zeros((h, w), dtype=bool)
    edge[0, :] = True
    edge[-1, :] = True
    edge[:, 0] = True
    edge[:, -1] = True
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        sh_id = np.roll(np.roll(ids, dy, axis=0), dx, axis=1)
        sh_d  = np.roll(np.roll(depth, dy, axis=0), dx, axis=1)
        id_diff = (ids != sh_id)
        d_diff = np.abs(depth - sh_d) > (0.02 * np.maximum(depth, 1e-4))
        edge |= id_diff | d_diff
    return edge


def compute_shadow_edge_mask(d_ref: np.ndarray) -> np.ndarray:
    """Marks pixels within 1 pixel of a hard direct-shadow boundary in reference D."""
    lit = (d_ref.max(axis=-1) > 1e-5)
    se = np.zeros_like(lit)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        se |= (lit != np.roll(np.roll(lit, dy, axis=0), dx, axis=1))
    return se


def _check_projection(state: Dict, probes: List[Dict], ids=None, direct=None) -> None:
    # GLM's mat4 * vec4 groups products (0+1)+(2+3) in FP32. Schema 1 projected
    # unjittered even when the raster was jittered; v2 uses the actual raster VP.
    field = "viewProjJittered" if state["schemaVersion"] == 2 else "viewProj"
    vp = np.asarray(state["camera"][field], dtype=np.float32)
    extent = np.asarray(state["renderExtent"], dtype=np.float32)
    for pr in probes:
        cols = vp * np.asarray([*pr["position"], 1], dtype=np.float32)
        clip = (cols[:, 0] + cols[:, 1]) + (cols[:, 2] + cols[:, 3])
        uv = np.zeros(2, dtype=np.float32)
        inside = False
        if clip[3] > 1e-5:
            ndc = clip[:3] / clip[3]
            uv = ndc[:2] * .5 + .5
            inside = bool((uv >= 0).all() and (uv < 1).all() and 0 <= ndc[2] <= 1)
        declared = np.asarray(pr["projectedUv"], dtype=np.float32)
        if inside != pr["inFrustum"] or not np.allclose(uv, declared, rtol=4e-6, atol=2e-6):
            raise ValueError(f"f{state['logicalFrame']} {pr['name']}: incorrect probe projection")
        if ids is None:
            continue
        visible = False
        if inside:
            x, y = np.floor(declared * extent).astype(int)
            if not (0 <= x < ids.shape[1] and 0 <= y < ids.shape[0]):
                raise ValueError(f"{pr['name']}: projected pixel outside image")
            visible = ids[y, x] == pr["surfaceObjectId"]
        if visible != (pr["rasterVisibility"] == "visible"):
            raise ValueError(f"{pr['name']}: incorrect rasterVisibility")
        if visible and (pr["rasterPixel"] != [x, y] or
                        not np.array_equal(np.asarray(pr["rasterDirectD"], np.float32), direct[y, x])):
            raise ValueError(f"{pr['name']}: rasterPixel/rasterDirectD differs from image")


def _probe_error(scene: LabObbScene, probes: List[Dict]) -> float:
    p = torch.tensor([pr["position"] for pr in probes], device=scene.device, dtype=torch.float64)
    n = torch.tensor([pr["normal"] for pr in probes], device=scene.device, dtype=torch.float64)
    n = n / n.norm(dim=-1, keepdim=True)
    ids = torch.tensor([pr["surfaceObjectId"] for pr in probes], device=scene.device, dtype=torch.int64)
    py_d = scene.eval_direct(p, n, eps=1e-5, exclude_obj_id=ids).cpu().numpy()
    cpp_d = np.asarray([pr["analyticDirectD"] for pr in probes], dtype=np.float64)
    if not py_d.size or py_d.shape != cpp_d.shape or not np.isfinite(py_d).all():
        raise ValueError("Empty, malformed or non-finite probe reference")

    # A zero-intensity light can still be visible; D alone does not validate this field.
    origin = p + 1e-5 * n
    for i, light in enumerate(scene.lights):
        lp = torch.tensor(light["position"], device=scene.device, dtype=torch.float64)
        delta = lp - p
        distance = delta.norm(dim=-1)
        direction = delta / distance.clamp_min(1e-14)[:, None]
        eligible = (distance > 1e-6) & ((direction * n).sum(dim=-1) > 0)
        if light["type"] == "spot":
            axis = torch.tensor(light["axis"], device=scene.device, dtype=torch.float64)
            eligible &= (-direction * axis).sum(dim=-1) > light["outerCos"]
        visible = scene.segment_visible(origin, lp, eps=1e-5, exclude_obj_id=ids)
        expected = eligible & (visible | ((lp - origin).norm(dim=-1) <= 1e-5))
        if expected.tolist() != [pr["lightVisible"][i] for pr in probes]:
            raise ValueError(f"Incorrect probe visibility for light {light['id']}")
    return float(np.max(np.abs(py_d - cpp_d)))


def check_captured_frame(run_dir: Path, entry: Dict, device: torch.device) -> Dict:
    """Single-frame callers get the same index and previous-frame checks as check_run."""
    manifest = load_manifest(run_dir)
    if entry not in manifest["frames"]:
        raise ValueError("Frame entry not in current manifest")
    index = manifest["frames"].index(entry)
    entry = manifest["frames"][index]
    fdir = run_dir / entry["dir"]
    state = load_state(fdir / "state.json", manifest=manifest)
    if index:
        prev_path = run_dir / manifest["frames"][index-1]["dir"] / "state.json"
        validate_transition(load_state(prev_path, manifest=manifest), state)
    return _check_frame(fdir, entry, state, device)


@np.errstate(invalid="raise", divide="raise", over="raise")
def _check_frame(fdir: Path, entry: Dict, state: Dict, device: torch.device) -> Dict:
    fi = state["logicalFrame"]
    probes = load_probes(fdir / "probes.json", state, entry)["probes"]
    scene = LabObbScene(state, device)
    probe_max_err = _probe_error(scene, probes)
    res: Dict = {
        "logicalFrame": fi,
        "previousLogicalFrame": int(state["previousLogicalFrame"]),
        "historyReset": bool(state["historyReset"]),
        "hasImages": bool(entry.get("hasImages", False)),
        "worldKey": state["worldKey"],
        "viewKey": state["viewKey"],
        "probeCount": len(probes),
        "probeAnalyticMaxAbsErr": probe_max_err,
        "passed": probe_max_err <= 1e-5,
        "failures": [],
    }
    if probe_max_err > 1e-5:
        res["failures"].append(f"probeAnalyticMaxAbsErr={probe_max_err:.3e} > 1e-5")

    if not entry["hasImages"]:
        _check_projection(state, probes)
        return res

    w, h = int(state["renderExtent"][0]), int(state["renderExtent"][1])
    depth = load_pfm(fdir / "depth.pfm")
    nrm = load_pfm(fdir / "normal.pfm")
    alb = load_pfm(fdir / "albedo.pfm")
    motion = load_pfm(fdir / "motion.pfm")
    ids = load_id_u32(fdir / "id.u32", w, h)
    direct = load_pfm(fdir / "direct.pfm")
    indirect = load_pfm(fdir / "indirect_raw.pfm")
    lit_lin = load_pfm(fdir / "lit_linear.pfm")
    _check_projection(state, probes, ids, direct)
    gpu_valid = depth > 0
    if not gpu_valid.any() or depth.min() < 0 or depth.max() > 1 or not np.array_equal(gpu_valid, ids > 0):
        raise ValueError(f"f{fi}: empty or inconsistent reversed-Z depth/id samples")
    if not np.isin(np.unique(ids), [0, *scene.id_to_albedo]).all():
        raise ValueError(f"f{fi}: raster contains unknown object IDs")
    if np.max(np.abs(np.linalg.norm(nrm[gpu_valid], axis=-1) - 1)) > .003:
        raise ValueError(f"f{fi}: non-unit G-buffer normals")
    if direct.min() < 0 or np.any(motion[..., 2] != 0):
        raise ValueError(f"f{fi}: negative direct or invalid motion payload")

    cam_doc = state["camera"]
    use_jit_mat = (cam_doc.get("primaryRayMatrix") == "viewProjJittered" and "invViewProjJittered" in cam_doc)
    inv_vp = np.asarray(cam_doc["invViewProjJittered" if use_jit_mat else "invViewProj"], dtype=np.float64)
    world_p = unproject_depth_to_world(depth, inv_vp)

    # 2. Independent primary rays from pixel centers vs GPU G-Buffer
    o_np, d_np, _, tfar_np = generate_primary_rays(w, h, inv_vp)
    # Bound the [rays, OBBs, 3] FP64 slab scratch for 64-OBB replays.
    chunk = min(65536, 524288 // scene.n_obj)
    pt_id_img = np.empty((h, w), dtype=np.int64)
    pt_p_img = np.empty((h, w, 3), dtype=np.float64)
    pt_n_img = np.empty_like(pt_p_img)
    for start in range(0, h * w, chunk):
        sl = slice(start, start + chunk)
        o_t, d_t, tfar_t = (torch.as_tensor(x[sl], device=device) for x in (o_np, d_np, tfar_np))
        _, _, pt_p, pt_n, _, pt_id = scene.first_hit(o_t, d_t, t_max=tfar_t)
        pt_id_img.reshape(-1)[sl] = pt_id.cpu().numpy()
        pt_p_img.reshape(-1, 3)[sl] = pt_p.cpu().numpy()
        pt_n_img.reshape(-1, 3)[sl] = pt_n.cpu().numpy()
    if not np.isfinite(pt_p_img).all() or not np.isfinite(pt_n_img).all():
        raise ValueError(f"f{fi}: non-finite reference geometry")

    edge_mask = compute_edge_mask(pt_id_img, depth)
    interior_mask = ~edge_mask
    id_match_all = (ids == pt_id_img)
    aligned_int = gpu_valid & id_match_all & interior_mask
    if not aligned_int.any():
        raise ValueError(f"f{fi}: no aligned interior geometry samples")
    id_match_int = id_match_all[interior_mask]
    interior_id_match_pct = 100.0 * float(id_match_int.mean())
    full_id_match_pct = 100.0 * float(id_match_all.mean())

    pos_err = np.linalg.norm(world_p - pt_p_img, axis=-1)
    gpu_n_unit = nrm.astype(np.float64) / np.maximum(np.linalg.norm(nrm.astype(np.float64), axis=-1, keepdims=True), 1e-12)
    n_dot = np.sum(gpu_n_unit * pt_n_img, axis=-1)

    pos_p99_mm = float(np.percentile(pos_err[aligned_int], 99) * 1000.0)
    pos_max_mm = float(np.max(pos_err[aligned_int]) * 1000.0)
    ndot_p01 = float(np.percentile(n_dot[aligned_int], 1))

    # 3. Direct lighting D verification on exact raster (P, N, id) to isolate lighting error
    flat_v = np.flatnonzero(gpu_valid.reshape(-1))
    d_ref_img = np.zeros((h * w, 3), dtype=np.float64)
    for start in range(0, flat_v.size, chunk):
        idx = flat_v[start:start + chunk]
        rp = torch.as_tensor(world_p.reshape(-1, 3)[idx], device=device)
        rn = torch.as_tensor(gpu_n_unit.reshape(-1, 3)[idx], device=device)
        rid = torch.as_tensor(ids.reshape(-1)[idx].astype(np.int64), device=device)
        d_ref_img[idx] = scene.eval_direct(rp, rn, eps=1e-5, exclude_obj_id=rid).cpu().numpy()
    d_ref_img = d_ref_img.reshape((h, w, 3))
    if not np.isfinite(d_ref_img).all():
        raise ValueError(f"f{fi}: non-finite direct reference")

    d_err = np.abs(direct.astype(np.float64) - d_ref_img)
    d_err_max_ch = d_err.max(axis=-1)
    sh_edge = compute_shadow_edge_mask(d_ref_img)
    non_sh_mask = aligned_int & (~sh_edge)
    if not non_sh_mask.any():
        raise ValueError(f"f{fi}: no non-shadow-edge direct samples")
    ref_norm_ns = float(np.linalg.norm(d_ref_img[non_sh_mask]))
    err_norm_ns = float(np.linalg.norm(d_err[non_sh_mask]))
    direct_rel_l2_pct = (100.0 * err_norm_ns / ref_norm_ns) if ref_norm_ns > 1e-12 else (0.0 if err_norm_ns < 1e-6 else 999.0)
    direct_max_abs_ns = float(d_err_max_ch[non_sh_mask].max())
    direct_max_abs_all = float(d_err_max_ch.max())
    shadow_mismatch_px = int(((d_ref_img.max(axis=-1) > 1e-5) != (direct.max(axis=-1) > 1e-5)).sum())
    leak_px = int(((d_ref_img.max(axis=-1) <= 1e-7) & (direct.max(axis=-1) > 1e-4)).sum())
    non_sh_leak_px = int((gpu_valid & (~sh_edge) & (d_ref_img.max(axis=-1) <= 1e-7) & (direct.max(axis=-1) > 1e-4)).sum())
    is_zero_direct_frame = bool(float(d_ref_img.max()) <= 1e-7)

    # Explicit Section 4.4 corner-pixel & general zero-direct check on Cout (at any resolution)
    cout_corner_ok = True
    if state["layoutVersion"] == "room_v1" and state["case"] in ("off-open", "off-closed") and cam_doc["id"] == "Cout":
        if float(d_ref_img.max()) > 1e-6:
            cout_corner_ok = False
            res["failures"].append(f"Cout reference D unexpectedly non-zero: max={float(d_ref_img.max()):.3e}")
        if float(direct.max()) > 1e-6:
            cout_corner_ok = False
            res["failures"].append(f"Cout GPU direct light leak: max={float(direct.max()):.3e} > 1e-6")
        if w == 320 and h == 180:
            for cx, cy in ((280, 94), (273, 161)):
                if float(direct[cy, cx].max()) > 1e-6 or float(d_ref_img[cy, cx].max()) > 1e-6:
                    cout_corner_ok = False
                    res["failures"].append(f"Section 4.4 corner leak at ({cx},{cy}): gpuD={direct[cy, cx].tolist()} ptD={d_ref_img[cy, cx].tolist()}")

    # Top-10 worst direct-error pixels with object IDs & exact occlusion ray diagnosis (Section 7.2)
    obj_roles = {int(o["id"]): str(o.get("role", "")) for o in state["objects"]}
    flat_err = d_err_max_ch.reshape(-1)
    top_idx = np.argsort(flat_err)[::-1][:10]
    top10 = []
    for ti in top_idx:
        if flat_err[ti] <= 1e-7:
            break
        ty, tx = divmod(int(ti), w)
        wp_pt = world_p[ty, tx]
        wn_pt = gpu_n_unit[ty, tx]
        oid_pt = int(ids[ty, tx])
        occ_rays = []
        if scene.lights and gpu_valid[ty, tx]:
            o_t1 = torch.as_tensor(np.asarray(wp_pt + 1e-5 * wn_pt, dtype=np.float64)[None, :], device=device)
            ex_t1 = torch.tensor([oid_pt], device=device, dtype=torch.int64)
            for l in scene.lights:
                lp = torch.tensor(l["position"], device=device, dtype=torch.float64)
                is_occ, blk_id, blk_t = scene.segment_blocker(o_t1, lp, eps=1e-5, exclude_obj_id=ex_t1)
                dist = float(np.linalg.norm(np.asarray(l["position"], dtype=np.float64) - (wp_pt + 1e-5 * wn_pt)))
                bid = int(blk_id[0].item())
                occ_rays.append({
                    "lightId": str(l["id"]),
                    "rayOrigin": [round(float(c), 5) for c in (wp_pt + 1e-5 * wn_pt)],
                    "lightPos": [round(float(c), 5) for c in l["position"]],
                    "rayDist": round(dist, 5),
                    "ptOccluded": bool(is_occ[0].item()),
                    "ptBlockerId": bid,
                    "ptBlockerRole": obj_roles.get(bid, "none"),
                    "ptBlockT": round(float(blk_t[0].item()), 5) if bool(is_occ[0].item()) else None,
                })
        top10.append({
            "xy": [tx, ty],
            "gpuId": oid_pt,
            "gpuRole": obj_roles.get(oid_pt, "none"),
            "ptId": int(pt_id_img[ty, tx]),
            "ptRole": obj_roles.get(int(pt_id_img[ty, tx]), "none"),
            "isEdge": bool(edge_mask[ty, tx]),
            "isShadowEdge": bool(sh_edge[ty, tx]),
            "gpuD": [round(float(v), 6) for v in direct[ty, tx]],
            "ptD": [round(float(v), 6) for v in d_ref_img[ty, tx]],
            "maxAbsErr": round(float(flat_err[ti]), 6),
            "posErrMm": round(float(pos_err[ty, tx] * 1000.0), 4),
            "occlusionRays": occ_rays,
        })

    # Explicit ID mismatch audit (full frame & interior)
    id_mis_ys, id_mis_xs = np.nonzero(~id_match_all)
    id_mismatch_count = int(id_mis_ys.size)
    int_id_mismatch_count = int((~id_match_int).sum())
    id_mismatch_samples = []
    for k in range(min(10, id_mismatch_count)):
        my, mx = int(id_mis_ys[k]), int(id_mis_xs[k])
        id_mismatch_samples.append({
            "xy": [mx, my],
            "gpuId": int(ids[my, mx]),
            "gpuRole": obj_roles.get(int(ids[my, mx]), "none"),
            "ptId": int(pt_id_img[my, mx]),
            "ptRole": obj_roles.get(int(pt_id_img[my, mx]), "none"),
            "isEdge": bool(edge_mask[my, mx]),
            "posErrMm": round(float(pos_err[my, mx] * 1000.0), 4),
        })

    # 4. Lo = rho * (D + G) & solver=none zero indirect check
    id_to_alb = scene.id_to_albedo
    exact_alb_img = np.zeros((h, w, 3), dtype=np.float64)
    for oid, rgb in id_to_alb.items():
        exact_alb_img[ids == oid] = rgb
    quant_err = float(np.max(np.abs(alb[gpu_valid] - exact_alb_img[gpu_valid])))
    if quant_err > 1 / 255 + 1e-6:
        res["failures"].append(f"albedo inconsistent with object ID: max error {quant_err:.6f}")
    rho = exact_alb_img if state["albedoSource"] == "exact_object_id_material" else alb
    expected_lit = rho * (direct.astype(np.float64) + indirect.astype(np.float64))
    lit_max_err = float(np.max(np.abs(lit_lin.astype(np.float64) - expected_lit)))
    ind_max_abs = float(np.max(np.abs(indirect)))

    # 5. Motion vector check (static background & moving objects on sequential frames)
    motion_report: Dict = {"checked": False}
    if state["historyReset"]:
        if np.max(np.abs(motion[aligned_int, :2])) > 1e-5:
            res["failures"].append("nonzero motion after history reset")
    else:
        prev_vp = np.asarray(state["camera"]["prevViewProj"], dtype=np.float64)
        obj_map = {int(o["id"]): o for o in state["objects"]}
        jj, ii = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
        # Motion is unjittered; Camera adds jitter to projection column 2 with clip.w = -z.
        jx, jy = cam_doc["jitterPx"]
        curr_uv = np.stack([(ii + 0.5 + jx) / w, (jj + 0.5 + jy) / h], axis=-1)
        exp_mv = np.zeros((h, w, 2), dtype=np.float64)
        valid_mv_mask = np.zeros((h, w), dtype=bool)
        for oid, o in obj_map.items():
            m_mask = (ids == oid) & interior_mask & gpu_valid
            if not m_mask.any():
                continue
            m_inv = np.linalg.inv(np.asarray(o["model"], dtype=np.float64))
            m_prev = np.asarray(o["prevModel"], dtype=np.float64)
            pts = world_p[m_mask]
            pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=-1)
            prev_w = (pts_h @ m_inv.T) @ m_prev.T
            prev_clip = prev_w @ prev_vp.T
            ok_w = prev_clip[:, 3] > 1e-4
            prev_uv = np.zeros((pts.shape[0], 2), dtype=np.float64)
            prev_uv[ok_w] = (prev_clip[ok_w, :2] / prev_clip[ok_w, 3:4]) * 0.5 + 0.5
            ys, xs = np.nonzero(m_mask)
            ok_ys, ok_xs = ys[ok_w], xs[ok_w]
            exp_mv[ok_ys, ok_xs] = prev_uv[ok_w] - curr_uv[ok_ys, ok_xs]
            valid_mv_mask[ok_ys, ok_xs] = True

        if not valid_mv_mask.any():
            res["failures"].append("no valid motion samples on non-reset frame")
        else:
            mv_px_err = np.linalg.norm((motion[:, :, :2].astype(np.float64) - exp_mv) * np.array([w, h]), axis=-1)
            mv_p95_px = float(np.percentile(mv_px_err[valid_mv_mask], 95))
            mv_max_px = float(np.max(mv_px_err[valid_mv_mask]))
            door_ids = [oid for oid, obj in obj_map.items() if obj.get("role") == "door"]
            door_mask = valid_mv_mask & np.isin(ids, door_ids)
            door_p95_px = float(np.percentile(mv_px_err[door_mask], 95)) if door_mask.any() else 0.0
            per_moving_obj: Dict[str, Dict] = {}
            for oid, o in obj_map.items():
                m_cur = np.asarray(o["model"], dtype=np.float64)
                m_prv = np.asarray(o["prevModel"], dtype=np.float64)
                if float(np.max(np.abs(m_cur - m_prv))) <= 1e-6:
                    continue
                om = valid_mv_mask & (ids == oid)
                if not om.any():
                    continue
                op95 = float(np.percentile(mv_px_err[om], 95))
                per_moving_obj[str(oid)] = {
                    "role": str(o.get("role", "")),
                    "pixels": int(om.sum()),
                    "p95PxErr": round(op95, 4),
                }
                if op95 > 0.5:
                    res["failures"].append(
                        f"moving object id={oid} ({o.get('role', '')}) motion P95 error {op95:.3f}px > 0.5px"
                    )
            motion_report = {
                "checked": True,
                "p95PxErr": round(mv_p95_px, 4),
                "maxPxErr": round(mv_max_px, 4),
                "doorP95PxErr": round(door_p95_px, 4),
                "doorPixels": int(door_mask.sum()),
                "perMovingObject": per_moving_obj,
            }
            if mv_p95_px > 0.5:
                res["failures"].append(f"motion P95 error {mv_p95_px:.3f}px > 0.5px")
            if door_mask.any() and door_p95_px > 0.5:
                res["failures"].append(f"moving door motion P95 error {door_p95_px:.3f}px > 0.5px")

    # Apply Section 7.1 thresholds
    if interior_id_match_pct < 99.9:
        res["failures"].append(f"interiorIdMatch={interior_id_match_pct:.3f}% < 99.9%")
    if pos_p99_mm > 2.0:
        res["failures"].append(f"posP99={pos_p99_mm:.3f}mm > 2.0mm")
    if ndot_p01 < 0.999:
        res["failures"].append(f"normalDotP01={ndot_p01:.6f} < 0.999")
    if direct_rel_l2_pct > 0.5:
        res["failures"].append(f"directNonShadowEdgeRelL2={direct_rel_l2_pct:.4f}% > 0.5%")
    if is_zero_direct_frame and float(direct.max()) > 1e-5:
        res["failures"].append(f"zero-direct frame light leak: max(direct)={float(direct.max()):.3e} > 1e-5 (leakPx={leak_px})")
    elif non_sh_leak_px > 0:
        res["failures"].append(f"non-shadow-edge light leak: {non_sh_leak_px} px (total leakPx={leak_px})")
    if state.get("solver") == "none" and ind_max_abs > 1e-6:
        res["failures"].append(f"solver=none indirect_raw max={ind_max_abs:.3e} > 1e-6")
    if lit_max_err > 1e-4:
        res["failures"].append(f"lit_linear vs rho*(D+G) maxErr={lit_max_err:.3e} > 1e-4")

    res.update({
        "geometry": {
            "fullIdMatchPct": round(full_id_match_pct, 4),
            "interiorIdMatchPct": round(interior_id_match_pct, 4),
            "fullIdMismatchPx": id_mismatch_count,
            "interiorIdMismatchPx": int_id_mismatch_count,
            "idMismatchSamples": id_mismatch_samples,
            "edgePixels": int(edge_mask.sum()),
            "alignedInteriorPixels": int(aligned_int.sum()),
            "posP99Mm": round(pos_p99_mm, 4),
            "posMaxMm": round(pos_max_mm, 4),
            "normalDotP01": round(ndot_p01, 6),
        },
        "direct": {
            "nonShadowEdgePixels": int(non_sh_mask.sum()),
            "nonShadowEdgeRelL2Pct": round(direct_rel_l2_pct, 5),
            "nonShadowEdgeMaxAbs": round(direct_max_abs_ns, 6),
            "fullMaxAbs": round(direct_max_abs_all, 6),
            "shadowEdgeMismatchPx": shadow_mismatch_px,
            "lightLeakPx": leak_px,
            "nonShadowEdgeLeakPx": non_sh_leak_px,
            "coutCornerOk": cout_corner_ok,
            "top10Errors": top10,
        },
        "radiometry": {
            "litVsRhoDGMaxErr": round(lit_max_err, 7),
            "indirectMaxAbs": round(ind_max_abs, 7),
            "gbufferAlbedoMaxQuantDiff": round(quant_err, 6),
            "nanInfCount": 0,
        },
        "motion": motion_report,
        "passed": len(res["failures"]) == 0,
    })
    return res


def check_run(run_dir: Path, device: torch.device, allow_probes_only: bool = False) -> Dict:
    output = run_dir / "eval" / "capture_check.json"
    if output.exists():
        # Never leave a previous PASS behind if this attempt aborts on malformed input.
        write_json_atomic(output, {"runDir": str(run_dir), "passed": False, "runFailures": ["check incomplete"]})
    manifest = load_manifest(run_dir)
    frame_reports = []
    all_pass = True
    run_failures: List[str] = []
    previous = None
    for entry in manifest["frames"]:
        fdir = run_dir / entry["dir"]
        state = load_state(fdir / "state.json", manifest=manifest)
        if previous is not None:
            validate_transition(previous, state)
        fr = _check_frame(fdir, entry, state, device)
        previous = state
        frame_reports.append(fr)
        if not fr["passed"]:
            all_pass = False

    img_frames = sum(1 for r in frame_reports if r["hasImages"])
    if img_frames == 0 and not allow_probes_only:
        all_pass = False
        run_failures.append("No captured image frames (imageFramesChecked == 0); pass --allow-probes-only if intended")

    summary = {
        "runDir": str(run_dir),
        "case": manifest["case"],
        "solver": manifest["solver"],
        "frameCount": len(frame_reports),
        "imageFramesChecked": img_frames,
        "passed": all_pass,
        "runFailures": run_failures,
        "frames": frame_reports,
    }
    if load_manifest(run_dir) != manifest:
        raise ValueError(f"{run_dir}: manifest changed during capture_check")
    write_json_atomic(output, summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="DynamicGI_Lab Cross-End Capture Consistency Checker")
    ap.add_argument("--run", required=True, help="Path to C++ --lab-dump run directory")
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    ap.add_argument("--allow-probes-only", action="store_true", help="Allow runs with zero captured image frames")
    args = ap.parse_args()

    device = torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
    try:
        rep = check_run(Path(args.run), device, allow_probes_only=args.allow_probes_only)
    except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(f"[capture_check] FAIL: {exc}")
        return 1
    print(f"[capture_check] case={rep['case']} frames={rep['frameCount']} imgFrames={rep['imageFramesChecked']} -> {'PASS' if rep['passed'] else 'FAIL'}")
    for rf in rep.get("runFailures", []):
        print(f"  [FAIL] RUN FAILURE: {rf}")
    for fr in rep["frames"]:
        if fr["hasImages"] or not fr["passed"]:
            tag = "PASS" if fr["passed"] else "FAIL"
            g = fr.get("geometry", {})
            d = fr.get("direct", {})
            m = fr.get("motion", {})
            print(f"  [{tag}] f={fr['logicalFrame']:03d} | intID={g.get('interiorIdMatchPct', 0):.3f}% posP99={g.get('posP99Mm', 0):.3f}mm nDotP01={g.get('normalDotP01', 0):.5f} | D_relL2={d.get('nonShadowEdgeRelL2Pct', 0):.4f}% leak={d.get('lightLeakPx', 0)} | mvP95={m.get('p95PxErr', 'n/a')}px")
            for fail in fr["failures"]:
                print(f"         FAILURE: {fail}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
