"""M5.5 E6: resample the analytical E4 pipeline, including the N3 proxy graph."""

import numpy as np
import torch

from . import baselines, dataset, models, observations
from .geometry import LabObbScene
from .worlds import _make_point_light, _transform_world_rigid


# Static room probes Po, Ps, P-, P+, P0, Pd, Pr, Pg, Pa (no actor). Only Po is on a wall.
_P = np.array([[1.6, 1.2, 4], [1.6, 0, 2.4], [1.6, 0, -.8], [1.6, 0, .8], [1.6, 0, 0],
               [5, 0, -2.4], [2, 0, -3.2], [2, 0, 3.2], [.45, 0, 0]])
_N = np.array([[0., 0., -1.]] + [[0., 1., 0.]] * 8)
_IDS = np.array([14] + [10] * 8, dtype=np.int64)
_SHIFT = np.array([4.75, 1.25, -3.5])
_RGB = np.array([[0., 12., 36.], [15., 0., 2.]])
_TOL = 1e-6


def _cases():
    cam = dict(id="Cout", eye=[1.6, 1.6, 1.6], target=[1.6, 1.2, 4.])
    st = dict(dataset._make_canonical_room_v1(1.), camera=cam, viewKey="Cout", logicalFrame=0,
              stateIndex=1, stateTag="S1", worldIndex=0, worldSeed=123, worldKey="room", worldTrans=[0.] * 3)
    st["lights"].append(_make_point_light("L1", (4.2, 1.8, -1.75), (12., 18., 8.)))
    lights = st["lights"]
    power = np.array([l["intensityRgb"] for l in lights])

    def relight(rgb):
        return dict(st, lights=[dict(l, intensityRgb=v.tolist()) for l, v in zip(lights, rgb)])

    objects, moved = _transform_world_rigid(st["objects"], lights, 0., _SHIFT)
    moved_cam = dict(cam, **{k: (cam[k] + _SHIFT).tolist() for k in ("eye", "target")})
    cases = {
        "sum": st, "scale_2p5": relight(2.5 * power), "rgb": relight(_RGB),
        "L0_off": relight(power * [[0], [1]]), "off": relight(power * 0), "empty": dict(st, lights=[]),
        "order": dict(st, lights=lights[::-1]), "frame": dict(st, logicalFrame=137),
        "state": dict(st, stateIndex=3, stateTag="S3"),
        "camera": dict(st, viewKey="Cin", camera=dict(id="Cin", eye=[5.8, 1.6, 0.], target=[1.6, 1.2, 1.8])),
        "world": dict(st, worldIndex=7, worldSeed=987, worldKey="other"),
        "translation": dict(st, objects=objects, lights=moved, camera=moved_cam, worldTrans=_SHIFT.tolist()),
    }
    white = {l["id"]: dict(st, lights=[dict(l, intensityRgb=[1.] * 3)]) for l in lights}
    closed = dict(white["L0"], objects=dataset._make_canonical_room_v1(0.)["objects"])
    return cases, white, closed, power


def _sample(st, checkpoints, device, anchor_count, neighbors):
    scene = LabObbScene(st, device)
    pos = _P + st["worldTrans"]
    feats, graph, _ = dataset.observe_state(st, scene, pos, _N, _IDS, configs=("E4",),
                                           anchor_count=anchor_count, neighbors=neighbors, diagnostics=False)
    b3 = dataset.pack_graphs([graph])
    p1 = baselines.propagate_b3_per_light(b3, "E4", "vis_proxy", hops=1).astype(np.float32)
    rgb = np.array([l["intensityRgb"] for l in st["lights"]], dtype=np.float32).reshape(-1, 3)
    d = dict(feat_E4=feats["E4"], l_intensity=rgb.repeat(len(pos), axis=0),
             l_q_row_idx=np.tile(np.arange(len(pos)), len(rgb)), q_Gtot_A=np.zeros_like(pos),  # shape only
             q_pos=pos.astype(np.float32), q_world_seed=np.full(len(pos), st["worldSeed"], np.int32))
    # Vary the dataset IDs seen by inference too, without adding them to E4.
    for key in ("state", "world"):
        d[f"q_{key}_idx"] = np.full(len(pos), st[key + "Index"], np.int32)
        d[f"l_{key}_idx"] = d[f"q_{key}_idx"][d["l_q_row_idx"]]
    p, n, ids = (torch.as_tensor(a, device=device) for a in (pos, _N, _IDS))
    out = dict(E4=feats["E4"], P1=p1, direct=scene.eval_direct(p, n, exclude_obj_id=ids).cpu().numpy())
    for name, extra in (("N1", None), ("N3", p1)):
        out[name], out["T_" + name] = models.predict_n1_model(checkpoints[name], d, "E4", device, extra_feat=extra)
    return out


def _cluster_ablation(st, device):
    """Replay actual VPL strata. Importance sampling cancels mean B; ranking it selects roundoff."""
    scene = LabObbScene(st, device)
    cfg = dataset.OBS_CONFIGS["E4"]
    stats = dict(vpls=0, clusters=0, mean_B_relative_span=0., fp32_members_changed=0,
                 fp32_reps_changed=0, ulp_reps_changed=0, flux_fp32_reps_changed=0, flux_ulp_reps_changed=0)
    for light in st["lights"]:
        v = observations.acquire_light_vpls(scene, light, cfg["N"])
        pos, normal, b = v["pos"], v["normal"], v["B_unit"]
        if not len(pos):
            continue  # Missing light signal already fails the acquisition gate.
        cluster = observations.cluster_vpls_deterministic
        cid, rep = cluster(pos, normal, cfg["K"])
        c32, r32 = cluster(pos.float(), normal.float(), cfg["K"])
        # Alternate +/- one FP32 ULP by stratum, with the same IDs and normals.
        toward = torch.full((len(pos),), torch.inf, dtype=torch.float32, device=device)
        toward[1::2] = -torch.inf
        _, r_ulp = cluster(torch.nextafter(pos.float(), toward[:, None]), normal.float(), cfg["K"])
        # Counterfactual: choose maximum mean flux within the *same* FP64 clusters.
        outside = cid[None] != torch.arange(len(rep), device=device)[:, None]

        def winners(score):
            return score.masked_fill(outside, -torch.inf).argmax(1)

        s, s32 = b.mean(1), b.float().mean(1)
        stats["vpls"] += len(pos)
        stats["clusters"] += len(rep)
        stats["mean_B_relative_span"] = max(stats["mean_B_relative_span"], float((s.max() - s.min()) / s.mean()))
        stats["fp32_members_changed"] += int((cid != c32).sum())
        stats["fp32_reps_changed"] += int((rep != r32).sum())
        stats["ulp_reps_changed"] += int((r32 != r_ulp).sum())
        stats["flux_fp32_reps_changed"] += int((winners(s) != winners(s32)).sum())
        stats["flux_ulp_reps_changed"] += int((winners(s32) != winners(torch.nextafter(s32, toward))).sum())
    return stats


def _peak(x):
    return float(np.abs(x).max())


@torch.no_grad()
def run_e6(checkpoints, device, anchor_count=128, neighbors=16) -> dict:
    """Absolute linear RGB errors. Only the FP32/ULP ablation is diagnostic."""
    if any(checkpoints.get(k, {}).get("in_dim") != d for k, d in (("N1", 32), ("N3", 35))):
        raise ValueError("E6 needs N1 (32) and N3 (35) checkpoints")
    cases, white, closed, power = _cases()
    rows = {}
    for tag, st in (cases | white | {"closed": closed}).items():
        rows[tag] = _sample(st, checkpoints, device, anchor_count, neighbors)
        for field, x in rows[tag].items():
            if not np.isfinite(x).all():
                return {"pass": False, "error": f"non-finite {tag}/{field}"}

    def drift(field):
        # Match freshly acquired rows to independent white-light runs by stable ID, not slot.
        return max(_peak(rows[tag][field] - np.concatenate([rows[l["id"]][field] for l in st["lights"]]))
                   for tag, st in cases.items() if st["lights"])

    def door_delta(field):
        # L0 alone; Po/Ps see zero direct in both poses.
        return _peak((rows["L0"][field][:2, :3] - rows["closed"][field][:2, :3]) * power[0])

    base = rows["sum"]
    acq = dict(E4_max_abs=drift("E4"), P1_max_abs=drift("P1"), P1_peak=_peak(base["P1"]),
               H0_min_lamp_peak=min(_peak(rows[k]["E4"][:, :3] * i) for k, i in zip(white, power)),
               direct_translation_max_abs=_peak(base["direct"] - rows["translation"]["direct"]),
               door_direct_peak=max(_peak(rows[k]["direct"][:2]) for k in ("L0", "closed")),
               door_H0_delta=door_delta("E4"))
    acq["pass"] = (max(acq["E4_max_abs"], acq["P1_max_abs"]) <= _TOL and acq["P1_peak"] > 0
                   and acq["direct_translation_max_abs"] <= 1e-12 and acq["door_direct_peak"] == 0
                   and min(acq["door_H0_delta"], acq["H0_min_lamp_peak"]) > _TOL)
    result = dict(scene="canonical_room_v1", queries=len(_P), anchors=int(anchor_count), neighbors=int(neighbors),
                  base_rgb=power.tolist(), test_rgb=_RGB.tolist(), shift=_SHIFT.tolist(), atol=_TOL,
                  acquisition=acq, cluster_ablation=_cluster_ablation(cases["sum"], device))
    for name in ("N1", "N3"):
        t = "T_" + name
        unit = np.stack([rows[k][t] for k in white])
        single = unit * power[:, None, :]
        expected = {"sum": single.sum(0), "scale_2p5": 2.5 * base[name], "rgb": (unit * _RGB[:, None, :]).sum(0),
                    "L0_off": single[1], "off": 0., "empty": 0.}
        errors = {k: _peak(rows[k][name] - expected.get(k, base[name])) for k in cases}
        errors["unit"] = max(drift(t), *(_peak(rows[k][name] - rows[k][t]) for k in white))
        peaks = [_peak(lamp) for lamp in single]
        delta = door_delta(name)
        ok = (max(errors.values()) <= _TOL and errors["off"] == errors["empty"] == 0
              and min(*peaks, delta) > _TOL)
        result[name] = {"pass": ok, "lamp_peaks": peaks, "door_delta": delta, "max_abs": errors}
    result["pass"] = all(result[k]["pass"] for k in ("acquisition", "N1", "N3"))
    return result
