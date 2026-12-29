"""DynamicGI_Lab procedural worlds and by-world splitting (Manual Section 8.1).

Use train/val for fitting and selection. The legacy test_* splits are diagnostics;
holdout_id and holdout_ood are reserved for frozen evaluation. Layout descriptors
and leak pairs are world-level metadata, never observation features.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .state import build_box_model_matrix_np


# Exclusive upper bounds prevent rejection sampling from entering another split.
_SEED_RANGES = {
    "dryrun": (9000, 10000),
    "train": (10000, 20000),
    "val": (20000, 30000),
    "test_id": (30000, 40000),
    "test_ood": (40000, 50000),
    "holdout_id": (50000, 60000),
    "holdout_ood": (60000, 70000),
}
_DIAGNOSTIC_OOD = (
    "ood_double_aperture",
    "ood_l_corridor",
    "ood_pillar_colonnade",
    "ood_clerestory_window",
    "ood_doorless_courtyard",
)
_HOLDOUT_OOD = ("ood_staggered_dogleg", "ood_divided_t")
_LAYOUT_TOLERANCE_M = 0.10


# Curated neutral & chromatic linear diffuse albedos (strictly in [0.06, 0.78])
PALETTE_NEUTRAL = [
    (0.55, 0.55, 0.55),
    (0.48, 0.50, 0.52),
    (0.60, 0.58, 0.55),
    (0.42, 0.42, 0.44),
    (0.64, 0.62, 0.60),
]

PALETTE_COLOR = [
    (0.72, 0.09, 0.07),  # crimson
    (0.09, 0.64, 0.12),  # emerald
    (0.11, 0.24, 0.68),  # cobalt
    (0.70, 0.48, 0.10),  # ochre
    (0.58, 0.14, 0.54),  # plum
    (0.10, 0.56, 0.58),  # teal
    (0.68, 0.24, 0.10),  # terracotta
    (0.32, 0.58, 0.14),  # olive
]

PALETTE_LIGHT_RGB = [
    (1.00, 1.00, 1.00),
    (1.00, 0.86, 0.66),
    (0.74, 0.88, 1.00),
    (1.00, 0.76, 0.52),
    (0.84, 1.00, 0.84),
]


def _rot_y_vec(v: np.ndarray, yaw_deg: float) -> np.ndarray:
    r = math.radians(yaw_deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]], dtype=np.float64)


def _make_obb(
    oid: int,
    name: str,
    role: str,
    lo: Tuple[float, float, float],
    hi: Tuple[float, float, float],
    albedo: Tuple[float, float, float],
    yaw_deg: float = 0.0,
) -> Dict:
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    center = 0.5 * (lo_a + hi_a)
    size = hi_a - lo_a
    assert (size > 1e-4).all(), f"Non-positive OBB size for {name}: {size}"
    return {
        "id": int(oid),
        "name": name,
        "type": "obb",
        "role": role,
        "yawDeg": float(yaw_deg),
        "center": center.tolist(),
        "size": size.tolist(),
        "albedo": [float(albedo[0]), float(albedo[1]), float(albedo[2])],
    }


def _make_obb_cs(
    oid: int,
    name: str,
    role: str,
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    albedo: Tuple[float, float, float],
    yaw_deg: float = 0.0,
) -> Dict:
    c = np.asarray(center, dtype=np.float64)
    s = np.asarray(size, dtype=np.float64)
    assert (s > 1e-4).all(), f"Non-positive OBB size for {name}: {s}"
    return {
        "id": int(oid),
        "name": name,
        "type": "obb",
        "role": role,
        "yawDeg": float(yaw_deg),
        "center": c.tolist(),
        "size": s.tolist(),
        "albedo": [float(albedo[0]), float(albedo[1]), float(albedo[2])],
    }


def _make_point_light(lid: str, pos: Tuple[float, float, float], intensity_rgb: Tuple[float, float, float]) -> Dict:
    return {
        "id": lid,
        "type": "point",
        "position": [float(pos[0]), float(pos[1]), float(pos[2])],
        "axis": [0.0, -1.0, 0.0],
        "intensityRgb": [float(intensity_rgb[0]), float(intensity_rgb[1]), float(intensity_rgb[2])],
        "softeningSq": 0.04,
        "innerAngleDeg": 180.0,
        "outerAngleDeg": 180.0,
        "innerCos": -1.0,
        "outerCos": -1.0,
    }


def _make_spot_light(
    lid: str,
    pos: Tuple[float, float, float],
    target: Tuple[float, float, float],
    intensity_rgb: Tuple[float, float, float],
    inner_deg: float = 18.0,
    outer_deg: float = 30.0,
) -> Dict:
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    d = t - p
    axis = d / max(float(np.linalg.norm(d)), 1e-9)
    return {
        "id": lid,
        "type": "spot",
        "position": p.tolist(),
        "axis": axis.tolist(),
        "intensityRgb": [float(intensity_rgb[0]), float(intensity_rgb[1]), float(intensity_rgb[2])],
        "softeningSq": 0.04,
        "innerAngleDeg": float(inner_deg),
        "outerAngleDeg": float(outer_deg),
        "innerCos": math.cos(math.radians(inner_deg)),
        "outerCos": math.cos(math.radians(outer_deg)),
    }


def point_signed_dist_obb(pos: np.ndarray, obj: Dict) -> float:
    """Exact Euclidean signed distance from point `pos` to Y-rotated OBB `obj` (<0 inside, 0 on face, >0 outside)."""
    rel = pos - np.asarray(obj["center"], dtype=np.float64)
    loc = _rot_y_vec(rel, -float(obj["yawDeg"]))
    half = 0.5 * np.asarray(obj["size"], dtype=np.float64)
    q = np.abs(loc) - half
    outside = float(np.linalg.norm(np.maximum(q, 0.0)))
    inside = float(min(max(q[0], max(q[1], q[2])), 0.0))
    return outside + inside


def obb_sat_overlap_depth(o1: Dict, o2: Dict) -> float:
    """Exact 3D SAT overlap depth between two Y-rotated OBBs (>0 strictly interpenetrating, <=0 separated/touching)."""
    c1, c2 = np.asarray(o1["center"], dtype=np.float64), np.asarray(o2["center"], dtype=np.float64)
    h1, h2 = 0.5 * np.asarray(o1["size"], dtype=np.float64), 0.5 * np.asarray(o2["size"], dtype=np.float64)
    # Y-axis check first (both OBBs share world Y axis)
    dy = (h1[1] + h2[1]) - abs(c1[1] - c2[1])
    if dy <= 1e-6:
        return 0.0
    # 2D XZ SAT over the 4 face normals of both Y-rotated rectangles
    min_ov = dy
    d_xz = np.array([c2[0] - c1[0], c2[2] - c1[2]], dtype=np.float64)
    def _axes_2d(yaw_deg: float) -> Tuple[np.ndarray, np.ndarray]:
        r = math.radians(float(yaw_deg))
        co, si = math.cos(r), math.sin(r)
        return np.array([co, -si], dtype=np.float64), np.array([si, co], dtype=np.float64)
    a1x, a1z = _axes_2d(o1["yawDeg"])
    a2x, a2z = _axes_2d(o2["yawDeg"])
    for ax in (a1x, a1z, a2x, a2z):
        r1 = h1[0] * abs(float(np.dot(a1x, ax))) + h1[2] * abs(float(np.dot(a1z, ax)))
        r2 = h2[0] * abs(float(np.dot(a2x, ax))) + h2[2] * abs(float(np.dot(a2z, ax)))
        ov = (r1 + r2) - abs(float(np.dot(d_xz, ax)))
        if ov <= 1e-6:
            return 0.0
        min_ov = min(min_ov, ov)
    return min_ov


def validate_world_integrity(world: Dict, min_light_clearance: float = 0.20, max_obb_overlap: float = 1e-4) -> None:
    """Hard integrity gate enforced on EVERY generated world:
      1. Identical object IDs and light IDs across all paired states S0..S3.
      2. Every light has Euclidean signed distance >= min_light_clearance from every OBB.
      3. Every OBB pair has 3D SAT overlap depth <= max_obb_overlap (zero interpenetration).
      4. Declared leak pairs change only shutters, with identical lights and an exterior source."""
    states = world["states"]
    assert len(states) == 4
    ref_oids = [int(o["id"]) for o in states[0]["objects"]]
    ref_lids = [str(l["id"]) for l in states[0]["lights"]]
    assert 0 < len(ref_oids) == len(set(ref_oids)) <= 64
    assert len(ref_lids) == len(set(ref_lids))
    for si, st in enumerate(states):
        oids = [int(o["id"]) for o in st["objects"]]
        lids = [str(l["id"]) for l in st["lights"]]
        assert oids == ref_oids, f"World {world['worldSeed']} S{si}: object IDs changed {oids} != {ref_oids}"
        assert lids == ref_lids, f"World {world['worldSeed']} S{si}: light IDs changed {lids} != {ref_lids}"
        objs = st["objects"]
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                ov = obb_sat_overlap_depth(objs[i], objs[j])
                assert ov <= max_obb_overlap, (
                    f"World {world['worldSeed']} ({world['topologyFamily']}) S{si}: "
                    f"OBB overlap {ov:.4f}m between {objs[i]['name']} and {objs[j]['name']}"
                )
        for l in st["lights"]:
            lp = np.asarray(l["position"], dtype=np.float64)
            for o in objs:
                sd = point_signed_dist_obb(lp, o)
                assert sd >= min_light_clearance - 1e-6, (
                    f"World {world['worldSeed']} ({world['topologyFamily']}) S{si}: "
                    f"light {l['id']} clearance {sd:.4f}m < {min_light_clearance}m against {o['name']}"
                )

    for closed, opened, lid in world.get("leakPairs", ()):
        assert 0 <= closed < 4 and 0 <= opened < 4 and f"L{lid}" in ref_lids
        a, b = states[closed], states[opened]
        assert a["lights"] == b["lights"], "Leak pair changed lighting"
        source = a["lights"][ref_lids.index(f"L{lid}")]
        local = _rot_y_vec(np.asarray(source["position"]) - a["worldTrans"], -a["worldYawDeg"])
        assert local[0] < -0.25, "Leak source must be outside the local x=0 facade"
        changes = [(x, y) for x, y in zip(a["objects"], b["objects"]) if x != y]
        assert changes and all(x["role"] == y["role"] == "door" for x, y in changes)


def point_inside_any_obb(pos: np.ndarray, objects: List[Dict], margin: float = 0.03) -> bool:
    for o in objects:
        rel = pos - np.asarray(o["center"], dtype=np.float64)
        loc = _rot_y_vec(rel, -float(o["yawDeg"]))
        half = 0.5 * np.asarray(o["size"], dtype=np.float64) + margin
        if abs(loc[0]) <= half[0] and abs(loc[1]) <= half[1] and abs(loc[2]) <= half[2]:
            return True
    return False


def _transform_world_rigid(
    objects: List[Dict],
    lights: List[Dict],
    yaw_deg: float,
    trans: np.ndarray,
) -> Tuple[List[Dict], List[Dict]]:
    """Applies rigid whole-world transform T(trans) * Ry(yaw_deg) so model never memorizes x=0."""
    out_objs = []
    for o in objects:
        c_new = _rot_y_vec(np.asarray(o["center"], dtype=np.float64), yaw_deg) + trans
        new_yaw = float(o["yawDeg"]) + yaw_deg
        m = build_box_model_matrix_np(c_new.tolist(), o["size"], new_yaw)
        oo = dict(o)
        oo["center"] = c_new.tolist()
        oo["yawDeg"] = new_yaw
        oo["model"] = m.tolist()
        oo["prevModel"] = m.tolist()
        out_objs.append(oo)

    out_lights = []
    for l in lights:
        ll = dict(l)
        p_new = _rot_y_vec(np.asarray(l["position"], dtype=np.float64), yaw_deg) + trans
        ll["position"] = p_new.tolist()
        if l["type"] == "spot":
            a_new = _rot_y_vec(np.asarray(l["axis"], dtype=np.float64), yaw_deg)
            a_new = a_new / max(float(np.linalg.norm(a_new)), 1e-9)
            ll["axis"] = a_new.tolist()
        out_lights.append(ll)
    return out_objs, out_lights


def _finish_world(states: List[Dict], dims: List[float], leak_pairs: List[Tuple[int, int, int]]) -> Dict:
    """Fingerprint the local, static shell only, independent of pose, materials and lighting."""
    first = states[0]
    family = first["topologyFamily"]
    sig = family + "|" + "|".join(f"{v:.2f}" for v in dims)
    world = {
        "worldSeed": first["worldSeed"],
        "split": first["split"],
        "topologyFamily": family,
        "layoutDescriptor": {"family": family, "dims": dims},
        "layoutSignature": hashlib.sha1(sig.encode()).hexdigest()[:12],
        "leakPairs": leak_pairs,
        "states": states,
    }
    validate_world_integrity(world)
    return world


def _build_id_room_world(world_seed: int, split: str) -> Dict:
    """In-distribution randomized room family (Manual Section 8.1 item 1)."""
    rng = np.random.default_rng(world_seed)
    depth = float(rng.uniform(4.8, 8.0))
    half_w = float(rng.uniform(3.6, 5.2))
    height = float(rng.uniform(2.8, 3.8))
    wall_t = 0.15
    half_t = 0.5 * wall_t

    # Valid door width & center ensuring pocket [c + w/2, c + 1.5*w] fits inside [-half_w, half_w]
    for _ in range(32):
        door_w = float(rng.uniform(1.1, 2.2))
        door_h = float(rng.uniform(1.9, min(2.5, height - 0.35)))
        c_min = max(-0.6, -half_w + 0.35 + 0.5 * door_w)
        c_max = min(0.6, half_w - 0.35 - 1.5 * door_w)
        if c_max > c_min:
            door_c = float(rng.uniform(c_min, c_max))
            break
    else:
        door_w, door_h, door_c = 1.4, 2.2, -0.3

    c_floor = PALETTE_NEUTRAL[int(rng.integers(len(PALETTE_NEUTRAL)))]
    c_ceil = PALETTE_NEUTRAL[int(rng.integers(len(PALETTE_NEUTRAL)))]
    c_back = PALETTE_NEUTRAL[int(rng.integers(len(PALETTE_NEUTRAL)))]
    c_door = tuple(float(rng.uniform(0.24, 0.45)) for _ in range(3))
    c_idx1, c_idx2 = rng.choice(len(PALETTE_COLOR), size=2, replace=False)
    c_wall_neg = PALETTE_COLOR[int(c_idx1)]
    c_wall_pos = PALETTE_COLOR[int(c_idx2)]
    if rng.random() < 0.25:
        c_wall_neg = PALETTE_NEUTRAL[int(rng.integers(len(PALETTE_NEUTRAL)))]

    has_baffle = bool(rng.random() < 0.65)
    baffle_x = float(rng.uniform(1.2, min(2.4, depth - 1.6)))
    baffle_z = float(rng.uniform(-half_w * 0.35, half_w * 0.35))
    baffle_w = float(rng.uniform(1.1, 1.8))
    baffle_h = float(rng.uniform(1.8, min(2.5, height - 0.3)))
    baffle_col = PALETTE_COLOR[int(rng.integers(len(PALETTE_COLOR)))] if rng.random() < 0.5 else c_door

    has_actor = bool(rng.random() < 0.55)
    actor_x = float(rng.uniform(max(1.2, depth * 0.35), depth - 1.2))
    actor_col = PALETTE_COLOR[int(rng.integers(len(PALETTE_COLOR)))]

    has_indoor_light = bool(rng.random() < 0.60)
    has_spot = bool(rng.random() < 0.40)

    world_yaw = float(rng.uniform(0.0, 360.0))
    world_trans = np.array([float(rng.uniform(-12.0, 12.0)), 0.0, float(rng.uniform(-12.0, 12.0))], dtype=np.float64)

    l1_c1 = PALETTE_LIGHT_RGB[int(rng.integers(len(PALETTE_LIGHT_RGB)))]
    l1_c2 = PALETTE_LIGHT_RGB[int(rng.integers(len(PALETTE_LIGHT_RGB)))]
    u_mid = float(rng.choice([0.125, 0.35, 0.5, 0.75, 0.875]))
    b_yaw1 = float(rng.uniform(0.0, 90.0))
    b_yaw2 = float((b_yaw1 + rng.uniform(35.0, 85.0)) % 180.0)
    az1 = float(rng.uniform(-half_w * 0.45, half_w * 0.45))
    az2 = float(np.clip(-az1, -half_w * 0.55, half_w * 0.55))

    # Pre-validate actor, L1, and L2 across ALL 4 state configurations upfront (P1-3 fix: consistent IDs across S0..S3!)
    state_specs = [
        (u_mid, b_yaw1, az1, 1.0, -0.5, l1_c1, -0.5, "S0_mid",         (0.0, 0.0)),
        (1.0,   b_yaw1, az1, 1.0, -0.5, l1_c1, -0.5, "S1_door_open",   (0.0, 0.0)),
        (1.0,   b_yaw2, az2, 1.0, +0.5, l1_c2, +0.5, "S2_dyn_shift",   (0.2, 0.4)),
        (0.0,   b_yaw2, az2, 1.0, +0.5, l1_c2, +0.5, "S3_door_closed", (0.2, 0.4)),
    ]

    def _build_base_objs(door_u: float, baffle_yaw: float) -> List[Dict]:
        z_neg_end = door_c - 0.5 * door_w
        z_pos_start = door_c + 0.5 * door_w
        z_pocket_end = door_c + 1.5 * door_w
        door_t = 0.08
        objs = [
            _make_obb(10, "floor_terrace", "floor", (-4.0, -0.20, -half_w - wall_t), (depth + wall_t, 0.0, half_w + wall_t), c_floor),
            _make_obb(11, "ceiling", "ceiling", (-half_t, height, -half_w - wall_t), (depth + wall_t, height + wall_t, half_w + wall_t), c_ceil),
            _make_obb(12, "back_wall", "wall", (depth, 0.0, -half_w - wall_t), (depth + wall_t, height, half_w + wall_t), c_back),
            _make_obb(13, "neg_z_wall", "wall", (-half_t, 0.0, -half_w - wall_t), (depth, height, -half_w), c_wall_neg),
            _make_obb(14, "pos_z_wall", "wall", (-half_t, 0.0, half_w), (depth, height, half_w + wall_t), c_wall_pos),
            _make_obb(15, "door_wall_neg", "wall", (-half_t, 0.0, -half_w), (half_t, door_h, z_neg_end), c_back),
            _make_obb(16, "door_lintel", "wall", (-half_t, door_h, -half_w), (half_t, height, half_w), c_back),
            _make_obb(17, "pocket_outer", "wall", (-half_t, 0.0, z_pos_start), (-0.5 * door_t, door_h, z_pocket_end), c_back),
            _make_obb(18, "pocket_inner", "wall", (0.5 * door_t, 0.0, z_pos_start), (half_t, door_h, z_pocket_end), c_back),
            _make_obb(19, "door_wall_pos", "wall", (-half_t, 0.0, z_pocket_end), (half_t, door_h, half_w), c_back),
            _make_obb_cs(20, "sliding_door", "door", (0.0, 0.5 * door_h, door_c + door_w * door_u), (door_t, door_h, door_w), c_door),
        ]
        if has_baffle:
            objs.append(_make_obb_cs(22, "rotating_panel", "panel", (baffle_x, 0.5 * baffle_h, baffle_z), (0.08, baffle_h, baffle_w), baffle_col, yaw_deg=baffle_yaw))
        return objs

    # Check baffle itself does not overlap any wall/door across all 4 states
    if has_baffle:
        for door_u, b_yaw, *_ in state_specs:
            bo = _build_base_objs(door_u, b_yaw)
            b_obj = bo[-1]
            if any(obb_sat_overlap_depth(b_obj, o) > 1e-4 for o in bo[:-1]):
                has_baffle = False
                break

    # Check actor clearance across ALL 4 states upfront
    if has_actor:
        for door_u, b_yaw, az_raw, *_ in state_specs:
            bo = _build_base_objs(door_u, b_yaw)
            az = float(np.clip(az_raw, -half_w + 0.7, half_w - 0.7))
            torso = _make_obb_cs(24, "actor_torso", "actor_torso", (actor_x, 0.70, az), (0.42, 1.40, 0.54), actor_col)
            head = _make_obb_cs(25, "actor_head", "actor_head", (actor_x, 1.60, az), (0.34, 0.38, 0.34), c_ceil)
            if any(obb_sat_overlap_depth(torso, o) > 1e-4 or obb_sat_overlap_depth(head, o) > 1e-4 for o in bo):
                has_actor = False
                break

    # Check L1 & L2 clearance (>= 0.25m from every OBB) across ALL 4 states upfront
    def _objs_for(door_u: float, b_yaw: float, az_raw: float) -> List[Dict]:
        objs = _build_base_objs(door_u, b_yaw)
        if has_actor:
            az = float(np.clip(az_raw, -half_w + 0.7, half_w - 0.7))
            objs.append(_make_obb_cs(24, "actor_torso", "actor_torso", (actor_x, 0.70, az), (0.42, 1.40, 0.54), actor_col))
            objs.append(_make_obb_cs(25, "actor_head", "actor_head", (actor_x, 1.60, az), (0.34, 0.38, 0.34), c_ceil))
        return objs

    if has_indoor_light:
        for door_u, b_yaw, az_raw, _, l1_zf, *_ in state_specs:
            objs = _objs_for(door_u, b_yaw, az_raw)
            lz = float(np.clip(l1_zf * (half_w - 0.9), -half_w + 0.9, half_w - 0.9))
            lx = float(np.clip(depth * 0.55, 1.4, depth - 1.0))
            ly = float(min(height - 0.6, 1.8))
            lp = np.array([lx, ly, lz], dtype=np.float64)
            if any(point_signed_dist_obb(lp, o) < 0.25 for o in objs):
                has_indoor_light = False
                break

    if has_spot:
        for door_u, b_yaw, az_raw, *_ in state_specs:
            objs = _objs_for(door_u, b_yaw, az_raw)
            sx = float(np.clip(depth * 0.45, 1.5, depth - 1.1))
            sy = float(height - 0.35)
            sp = np.array([sx, sy, 0.0], dtype=np.float64)
            if any(point_signed_dist_obb(sp, o) < 0.25 for o in objs):
                has_spot = False
                break

    states = []
    for door_u, b_yaw, az_raw, l0_sc, l1_zf, l1_rgb, spot_zf, stag, l0_sh in state_specs:
        objs = _objs_for(door_u, b_yaw, az_raw)
        lights = []
        l0_pos = (-1.60 + l0_sh[0], min(height - 0.5, 1.65), door_c + l0_sh[1])
        lights.append(_make_point_light("L0", l0_pos, (24.0 * l0_sc, 24.0 * l0_sc, 24.0 * l0_sc)))
        if has_indoor_light:
            lz = float(np.clip(l1_zf * (half_w - 0.9), -half_w + 0.9, half_w - 0.9))
            lx = float(np.clip(depth * 0.55, 1.4, depth - 1.0))
            ly = float(min(height - 0.6, 1.8))
            lights.append(_make_point_light("L1", (lx, ly, lz), (16.0 * l1_rgb[0], 16.0 * l1_rgb[1], 16.0 * l1_rgb[2])))
        if has_spot:
            sx = float(np.clip(depth * 0.45, 1.5, depth - 1.1))
            sy = float(height - 0.35)
            tz = float(np.clip(spot_zf * (half_w - 0.8), -half_w + 0.8, half_w - 0.8))
            lights.append(_make_spot_light("L2", (sx, sy, 0.0), (depth * 0.35, 0.0, tz), (32.0, 29.0, 23.0)))

        t_objs, t_lights = _transform_world_rigid(objs, lights, world_yaw, world_trans)
        states.append({
            "worldSeed": world_seed,
            "split": split,
            "topologyFamily": "id_room_v1",
            "stateTag": stag,
            "doorOpen": float(door_u),
            "interiorBoundsLocal": {"x": (0.15, depth - 0.15), "y": (0.0, height), "z": (-half_w + 0.15, half_w - 0.15)},
            "worldYawDeg": world_yaw,
            "worldTrans": world_trans.tolist(),
            "objects": t_objs,
            "lights": t_lights,
        })

    # S2/S3 share the shifted L0, indoor lights and props. Isolate L0 even if L1/L2 are on.
    return _finish_world(states, [depth, half_w, height, door_w, door_h, door_c], [(3, 2, 0)])


def _build_ood_world(world_seed: int, split: str) -> Dict:
    """Five diagnostic OOD families and two geometrically distinct reserved families."""
    rng = np.random.default_rng(world_seed)
    fam_names = _HOLDOUT_OOD if split == "holdout_ood" else _DIAGNOSTIC_OOD
    fam = fam_names[world_seed % len(fam_names)]

    c_floor = PALETTE_NEUTRAL[int(rng.integers(len(PALETTE_NEUTRAL)))]
    c_ceil = PALETTE_NEUTRAL[int(rng.integers(len(PALETTE_NEUTRAL)))]
    c_wall = PALETTE_NEUTRAL[int(rng.integers(len(PALETTE_NEUTRAL)))]
    ci1, ci2 = rng.choice(len(PALETTE_COLOR), size=2, replace=False)
    c_col1, c_col2 = PALETTE_COLOR[int(ci1)], PALETTE_COLOR[int(ci2)]
    c_dyn = PALETTE_COLOR[int(rng.integers(len(PALETTE_COLOR)))]

    world_yaw = float(rng.uniform(0.0, 360.0))
    world_trans = np.array([float(rng.uniform(-15.0, 15.0)), 0.0, float(rng.uniform(-15.0, 15.0))], dtype=np.float64)
    wall_t = 0.16

    def wrap(objs: List[Dict], lights: List[Dict], tag: str, door_open: float = 0.5) -> Dict:
        t_objs, t_lights = _transform_world_rigid(objs, lights, world_yaw, world_trans)
        return {
            "worldSeed": world_seed,
            "split": split,
            "topologyFamily": fam,
            "stateTag": tag,
            "doorOpen": door_open,
            "worldYawDeg": world_yaw,
            "worldTrans": world_trans.tolist(),
            "objects": t_objs,
            "lights": t_lights,
        }

    states: List[Dict] = []
    leak_pairs = []
    if fam in _HOLDOUT_OOD:
        D = float(rng.uniform(6.6, 8.4))
        HW = float(rng.uniform(3.6, 4.7))
        H = float(rng.uniform(2.9, 3.8))
        door_w = float(rng.uniform(1.3, 1.9))
        door_h = float(rng.uniform(2.0, 2.5))
        gap = float(rng.uniform(1.25, 1.85))
        dims = [D, HW, H, door_w, door_h, gap]
        t = wall_t
        shell = [
            _make_obb(10, "floor", "floor", (-3.2, -0.2, -HW - t), (D + t, 0.0, HW + t), c_floor),
            _make_obb(11, "ceil", "ceiling", (-t, H, -HW - t), (D + t, H + t, HW + t), c_ceil),
            _make_obb(12, "back", "wall", (D, 0.0, -HW - t), (D + t, H, HW + t), c_wall),
            _make_obb(13, "neg_w", "wall", (-t, 0.0, -HW - t), (D, H, -HW), c_col1),
            _make_obb(14, "pos_w", "wall", (-t, 0.0, HW), (D, H, HW + t), c_col2),
            _make_obb(15, "front_neg", "wall", (-t, 0.0, -HW), (0.0, door_h, -door_w / 2), c_wall),
            _make_obb(16, "front_pos", "wall", (-t, 0.0, door_w / 2), (0.0, door_h, HW), c_wall),
            _make_obb(17, "lintel", "wall", (-t, door_h, -HW), (0.0, H, HW), c_wall),
        ]
        if fam == "ood_staggered_dogleg":
            # Successive full-height walls leave passages on opposite sides.
            near, far = D / 3, 2 * D / 3
            partitions = [
                _make_obb(22, "near_turn", "partition", (near, 0.0, -HW), (near + t, H, HW - gap), c_col2),
                _make_obb(23, "far_turn", "partition", (far, 0.0, -HW + gap), (far + t, H, HW), c_col1),
            ]
        else:
            # Two solid shoulders form the T stem. A rear spur separates the wings.
            partitions = [
                _make_obb(22, "neg_shoulder", "partition", (0.0, 0.0, -HW), (D / 2, H, -gap), c_col2),
                _make_obb(23, "pos_shoulder", "partition", (0.0, 0.0, gap), (D / 2, H, HW), c_col1),
                _make_obb(24, "spur", "partition", (D / 2 + 1.6, 0.0, -t / 2), (D, H, t / 2), c_wall),
            ]

        # A flush exterior shutter overlaps both jambs and lintel when closed.
        sw, sh = door_w + 0.16, door_h + 0.08
        for i, u in enumerate((0.35, 1.0, 1.0, 0.0)):
            door = _make_obb_cs(20, "shutter", "door", (-t - 0.04, sh / 2, sw * u), (0.08, sh, sw), c_dyn)
            lights = [
                _make_point_light("L0", (-1.8, 1.6, 0.0), (26.0, 24.0, 22.0)),
                _make_point_light("L1", (D - 0.9, 1.9, HW * (-0.6 if i < 2 else 0.6)), (13.0, 16.0, 19.0)),
            ]
            states.append(wrap(shell + [door] + partitions, lights, f"S{i}", u))
        leak_pairs = [(3, 2, 0)]

    elif fam == "ood_double_aperture":
        # Two staggered doorways + central dividing wall with non-overlapping outward-sliding outer shutters (P1-1 fix!)
        H = float(rng.uniform(2.9, 3.7))
        D = float(rng.uniform(6.0, 7.8))
        HW = float(rng.uniform(4.3, 4.9))
        mid_frac = float(rng.uniform(0.46, 0.58))
        has_l1 = bool(rng.random() < 0.65)
        dims = [D, HW, H, D * mid_frac]
        leak_pairs = [(3, 2, 0)]  # Both shutters close together, with everything else fixed.
        for st_i, (u1, u2, l_shift) in enumerate([(0.0, 1.0, -1.4), (1.0, 0.0, +1.4), (1.0, 1.0, 0.3), (0.0, 0.0, 0.3)]):
            objs = [
                _make_obb(10, "floor", "floor", (-3.5, -0.2, -HW - wall_t), (D + wall_t, 0.0, HW + wall_t), c_floor),
                _make_obb(11, "ceil", "ceiling", (-0.1, H, -HW - wall_t), (D + wall_t, H + wall_t, HW + wall_t), c_ceil),
                _make_obb(12, "back", "wall", (D, 0.0, -HW - wall_t), (D + wall_t, H, HW + wall_t), c_wall),
                _make_obb(13, "neg_w", "wall", (-0.1, 0.0, -HW - wall_t), (D, H, -HW), c_col1),
                _make_obb(14, "pos_w", "wall", (-0.1, 0.0, HW), (D, H, HW + wall_t), c_col2),
                # Front wall with two 1.4m openings at z=-2.0 and z=+2.0 (x in [-0.10, +0.06])
                _make_obb(15, "f_neg", "wall", (-0.10, 0.0, -HW), (0.06, 2.3, -2.7), c_wall),
                _make_obb(16, "f_mid", "wall", (-0.10, 0.0, -1.3), (0.06, 2.3, 1.3), c_wall),
                _make_obb(17, "f_pos", "wall", (-0.10, 0.0, 2.7), (0.06, 2.3, HW), c_wall),
                _make_obb(18, "f_top", "wall", (-0.10, 2.3, -HW), (0.06, H, HW), c_wall),
                # Flush outer sliding shutters: y in [0.0, 2.34] (0 floor overlap!), sliding OUTWARD to +-3.46 (0 collision!)
                _make_obb_cs(20, "door_a", "door", (-0.14, 1.17, -2.0 - 1.46 * u1), (0.08, 2.34, 1.46), (0.35, 0.35, 0.35)),
                _make_obb_cs(21, "door_b", "door", (-0.14, 1.17, +2.0 + 1.46 * u2), (0.08, 2.34, 1.46), (0.35, 0.35, 0.35)),
                # Staggered interior baffle
                _make_obb(22, "mid_wall", "partition", (D * mid_frac, 0.0, -HW + 1.4), (D * mid_frac + wall_t, H, HW - 1.4), c_wall),
            ]
            lights = [_make_point_light("L0", (-1.8, 1.7, l_shift), (28.0, 26.0, 24.0))]
            if has_l1:
                lights.append(_make_spot_light("L1", (D * 0.78, H - 0.35, -HW * 0.5), (D * 0.3, 0.0, HW * 0.4), (24.0, 28.0, 32.0)))
            states.append(wrap(objs, lights, f"S{st_i}"))

    elif fam == "ood_l_corridor":
        # L-shaped corridor forcing multi-bounce around a 90-degree corner (strictly non-overlapping OBBs)
        H = float(rng.uniform(2.8, 3.6))
        arm_x = float(rng.uniform(5.8, 7.0))
        cor_w = float(rng.uniform(2.2, 2.8))
        dims = [arm_x, cor_w, H]
        for st_i, (lx, lz, bx) in enumerate([(1.2, -2.4, cor_w + 0.4), (1.2, +0.4, cor_w + 0.4), (2.2, +1.8, cor_w + 1.6), (arm_x - 1.4, +1.8, cor_w + 0.2)]):
            objs = [
                _make_obb(10, "floor", "floor", (-0.2, -0.2, -4.2), (arm_x + 0.2, 0.0, 3.2), c_floor),
                _make_obb(11, "ceil", "ceiling", (-0.2, H, -4.2), (arm_x + 0.2, H + wall_t, 3.2), c_ceil),
                _make_obb(12, "w_left", "wall", (-0.2, 0.0, -4.2), (0.0, H, 3.2), c_col1),
                _make_obb(13, "w_top", "wall", (0.0, 0.0, 3.0), (arm_x + 0.2, H, 3.2), c_col2),
                _make_obb(14, "w_right", "wall", (arm_x, 0.0, 0.6), (arm_x + 0.2, H, 3.0), c_wall),
                _make_obb(15, "w_bot_a", "wall", (0.0, 0.0, -4.2), (cor_w, H, -4.0), c_wall),
                # Inner corner solid block shaping the L-turn (cleanly meets w_bot_a at x=cor_w and w_right at z=0.6)
                _make_obb(16, "inner_corner", "partition", (cor_w, 0.0, -4.2), (arm_x + 0.2, H, 0.6), c_wall),
                # Moving crate/baffle in the corridor
                _make_obb_cs(23, "crate", "box", (bx, 0.55, 1.8), (0.75, 1.1, 0.75), c_dyn, yaw_deg=25.0 * st_i),
            ]
            lights = [_make_point_light("L0", (lx, 1.75, lz), (22.0, 21.0, 19.0))]
            states.append(wrap(objs, lights, f"S{st_i}"))

    elif fam == "ood_pillar_colonnade":
        # Wide hall with 4 structural columns + moving panel + moving point & spot lights (P0-1 fix: L0 clear of pillars & panel!)
        H = float(rng.uniform(3.1, 4.0))
        L = float(rng.uniform(6.6, 8.0))
        HW = float(rng.uniform(3.8, 4.6))
        pz = float(rng.uniform(1.4, 2.0))
        dims = [L, HW, H, pz]
        # Every L0 sits at y=2.45 (>=0.45m above panel y<=2.0, >=0.65m below ceiling H>=3.1) and >=0.75m clear of all 4 pillars!
        l0_positions = [
            (L * 0.14, -HW * 0.55, -1.5, 0.0),
            (L * 0.50,  0.0,        0.0, 45.0),
            (L * 0.86, +HW * 0.55, +1.5, 90.0),
            (L * 0.14, +HW * 0.55, -0.7, 30.0),
        ]
        for st_i, (lx, lz, az, yaw_p) in enumerate(l0_positions):
            objs = [
                _make_obb(10, "floor", "floor", (-wall_t, -0.2, -HW - wall_t), (L + wall_t, 0.0, HW + wall_t), c_floor),
                _make_obb(11, "ceil", "ceiling", (-wall_t, H, -HW - wall_t), (L + wall_t, H + wall_t, HW + wall_t), c_ceil),
                _make_obb(12, "w0", "wall", (-wall_t, 0.0, -HW - wall_t), (0.0, H, HW + wall_t), c_col1),
                _make_obb(13, "w1", "wall", (L, 0.0, -HW - wall_t), (L + wall_t, H, HW + wall_t), c_col2),
                _make_obb(14, "w2", "wall", (0.0, 0.0, -HW - wall_t), (L, H, -HW), c_wall),
                _make_obb(15, "w3", "wall", (0.0, 0.0, HW), (L, H, HW + wall_t), c_wall),
                # 4 interior pillars
                _make_obb_cs(16, "pil_0", "pillar", (L * 0.30, 0.5 * H, -pz), (0.55, H, 0.55), c_wall),
                _make_obb_cs(17, "pil_1", "pillar", (L * 0.30, 0.5 * H, +pz), (0.55, H, 0.55), c_wall),
                _make_obb_cs(18, "pil_2", "pillar", (L * 0.70, 0.5 * H, -pz), (0.55, H, 0.55), c_wall),
                _make_obb_cs(19, "pil_3", "pillar", (L * 0.70, 0.5 * H, +pz), (0.55, H, 0.55), c_wall),
                # Moving dynamic reflector panel
                _make_obb_cs(22, "panel", "panel", (L * 0.50, 1.0, az), (0.10, 2.0, 1.4), c_dyn, yaw_deg=yaw_p),
            ]
            lights = [
                _make_point_light("L0", (lx, 2.45, lz), (20.0, 19.0, 18.0)),
                _make_spot_light("L1", (L * 0.50, H - 0.35, -HW + 0.8), (L * 0.50, 0.0, HW * 0.5), (30.0, 24.0, 18.0)),
            ]
            states.append(wrap(objs, lights, f"S{st_i}"))

    elif fam == "ood_clerestory_window":
        # High clerestory opening near ceiling (y in [2.1, 3.1]) instead of a floor-level doorway
        H = float(rng.uniform(3.4, 3.9))
        D = float(rng.uniform(5.6, 6.8))
        HW = float(rng.uniform(3.5, 4.3))
        win_hw = float(rng.uniform(1.6, 2.4))
        dims = [D, HW, H, win_hw]
        leak_pairs = [(0, 1, 0), (3, 2, 0)]
        for st_i, (shutter_y, l_h, box_x) in enumerate([(2.6, 3.0, 2.2), (3.65, 3.0, 2.2), (3.65, 2.3, D * 0.65), (2.6, 2.3, D * 0.65)]):
            objs = [
                _make_obb(10, "floor", "floor", (-3.2, -0.2, -HW - wall_t), (D + wall_t, 0.0, HW + wall_t), c_floor),
                _make_obb(11, "ceil", "ceiling", (-0.15, H, -HW - wall_t), (D + wall_t, H + wall_t, HW + wall_t), c_ceil),
                _make_obb(12, "back", "wall", (D, 0.0, -HW - wall_t), (D + wall_t, H, HW + wall_t), c_col1),
                _make_obb(13, "neg_w", "wall", (-0.15, 0.0, -HW - wall_t), (D, H, -HW), c_col2),
                _make_obb(14, "pos_w", "wall", (-0.15, 0.0, HW), (D, H, HW + wall_t), c_wall),
                # Solid lower front wall up to y=2.1, clerestory window above y=2.1..3.1 for |z|<=win_hw
                _make_obb(15, "front_low", "wall", (-0.15, 0.0, -HW), (0.0, 2.1, HW), c_wall),
                _make_obb(16, "front_neg", "wall", (-0.15, 2.1, -HW), (0.0, H, -win_hw), c_wall),
                _make_obb(17, "front_pos", "wall", (-0.15, 2.1, win_hw), (0.0, H, HW), c_wall),
                _make_obb(18, "front_top", "wall", (-0.15, 3.1, -win_hw), (0.0, H, win_hw), c_wall),
                # Flush outer vertical shutter (x in [-0.23, -0.15]) touching front wall at x=-0.15 -> 0 gap when closed!
                _make_obb_cs(20, "shutter", "door", (-0.19, shutter_y, 0.0), (0.08, 1.10, 2.0 * win_hw + 0.16), (0.35, 0.35, 0.35)),
                _make_obb_cs(23, "table", "box", (box_x, 0.45, 0.0), (1.2, 0.9, 1.8), c_dyn),
            ]
            lights = [_make_point_light("L0", (-2.0, l_h, 0.0), (30.0, 28.0, 24.0))]
            states.append(wrap(objs, lights, f"S{st_i}"))

    else:  # ood_doorless_courtyard (CRITICAL Manual §8.1: NO doors, ONLY moving reflectors & local lights!)
        CW = float(rng.uniform(4.5, 5.6))
        kw_h = float(rng.uniform(1.3, 1.9))
        r_x = float(rng.uniform(1.7, 2.4))
        dims = [CW, kw_h, r_x]
        for st_i, (r1_z, r2_yaw, lx, lz, col_swap) in enumerate([
            (-1.6, 15.0, -1.1, -1.5, False),
            (+1.6, 75.0, -1.1, -1.5, False),
            (+1.6, 75.0, +1.3, +1.5, False),
            (-1.6, 15.0, -1.1, -1.5, True),
        ]):
            rc1 = (0.45, 0.45, 0.45) if col_swap else c_col1
            rc2 = (0.45, 0.45, 0.45) if col_swap else c_col2
            objs = [
                _make_obb(10, "courtyard_floor", "floor", (-CW, -0.2, -CW), (CW, 0.0, CW), c_floor),
                # Low perimeter knee-walls (open sky, NO roof, NO doorway!)
                _make_obb(12, "low_w0", "wall", (-CW, 0.0, -CW), (-CW + 0.2, kw_h, CW), c_wall),
                _make_obb(13, "low_w1", "wall", (CW - 0.2, 0.0, -CW), (CW, kw_h, CW), c_wall),
                # Two large moving colored reflector screens + dynamic actor
                _make_obb_cs(22, "refl_a", "panel", (-r_x, 1.25, r1_z), (0.14, 2.5, 2.2), rc1, yaw_deg=20.0),
                _make_obb_cs(23, "refl_b", "panel", (+r_x, 1.25, 0.2), (0.14, 2.5, 2.2), rc2, yaw_deg=r2_yaw),
                _make_obb_cs(24, "actor_torso", "actor_torso", (0.0, 0.70, -r1_z * 0.5), (0.45, 1.40, 0.55), c_dyn),
                _make_obb_cs(25, "actor_head", "actor_head", (0.0, 1.60, -r1_z * 0.5), (0.35, 0.40, 0.35), c_ceil),
            ]
            lights = [
                _make_point_light("L0", (lx, 1.85, lz), (22.0, 22.0, 22.0)),
                _make_spot_light("L1", (0.0, 3.2, -3.4), (0.0, 0.5, 1.2), (28.0, 24.0, 20.0)),
            ]
            states.append(wrap(objs, lights, f"S{st_i}"))

    return _finish_world(states, dims, leak_pairs)


def generate_world_split(split: str, count: int, *, exclude_layouts: Sequence[Dict] = ()) -> List[Dict]:
    """Replay a split or reject prior same-family shells within 10 cm in every dimension.

    Pass the previous splits' JSON ``layoutDescriptor`` values, not their hashes.
    ID dims in metres: depth, half-width, height, door width, door height, door centre Z.
    ``leakPairs`` entries are (closed state, open state, numeric exterior light ID).
    """
    if split not in _SEED_RANGES:
        raise ValueError(f"Unknown world split: {split!r}")
    start, stop = _SEED_RANGES[split]
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 0 < count <= stop - start:
        raise ValueError(f"{split} count must be an integer in [1, {stop - start}]")

    prior = {}
    for desc in exclude_layouts:
        family = desc.get("family") if isinstance(desc, dict) else None
        if family not in ("id_room_v1", *_DIAGNOSTIC_OOD, *_HOLDOUT_OOD) or not isinstance(desc.get("dims"), list):
            raise ValueError("Expected layoutDescriptor with a known family and dims")
        prior.setdefault(family, []).append(desc["dims"])
    excluded = {family: np.asarray(rows, dtype=np.float64) for family, rows in prior.items()}
    if any(rows.ndim != 2 or not np.isfinite(rows).all() for rows in excluded.values()):
        raise ValueError("Invalid layout dimensions")

    build = _build_ood_world if split in ("test_ood", "holdout_ood") else _build_id_room_world
    worlds: List[Dict] = []
    seen_sigs = set()
    for wseed in range(start, stop):
        if stop - wseed < count - len(worlds):
            break
        w = build(wseed, split)
        if w["layoutSignature"] in seen_sigs:
            continue
        rows = excluded.get(w["topologyFamily"])
        if rows is not None:
            dims = w["layoutDescriptor"]["dims"]
            if rows.shape[1] != len(dims):
                raise ValueError(f"Wrong dimension count for {w['topologyFamily']}")
            if np.any(np.max(np.abs(rows - dims), axis=1) <= _LAYOUT_TOLERANCE_M + 1e-12):
                continue
        seen_sigs.add(w["layoutSignature"])
        worlds.append(w)
        if len(worlds) == count:
            return worlds
    raise RuntimeError(f"Seed range exhausted for {split}: cannot select {count} distinct worlds")
