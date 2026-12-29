"""M4 Stratified Query Sampler, Per-Light FP64 A/B Path-Tracing Dataset Generator & §8.3 Input Sufficiency Audit.

Responsibilities:
  1. Topology-agnostic stratified surface query sampling across all OBB faces (floor/walls/ceiling/dynamic props),
     preserving exact local (obj_id, local_pos, local_normal) coordinates across paired states S0..S3 so
     differential Δerror is exact on both static and moving surfaces.
  2. Strict sample hygiene (Manual §8.2): rejects exterior outer skins, buried/interpenetrating points in ANY
     state, face edges, and points inside/near light bulbs.
  3. Per-light unit-white FP64 2-batch A/B multi-bounce path tracing (single shared ray walk evaluating all lights
     at every bounce vertex -> exact superposition Σ_l I_l * T_l == G_total to FP64 precision!).
  4. Frozen multi-configuration observation extraction (E0..E5 + B3 anchor-to-anchor visibility & form factors +
     N2 per-VPL visibility metadata) stored cleanly in %TEMP% (never polluting git repo!).
  5. Manual §8.3 3-part Input Sufficiency Audit + Nearest-Neighbor feature collision audit + standalone
     CoarseVoxelProxy error quantification.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .evaluate import LUMA_WEIGHTS, ab_noise_stats
from .geometry import LabObbScene
from .observations import (
    CoarseVoxelProxy,
    acquire_light_vpls,
    cluster_vpls_deterministic,
    exact_segments,
    extract_per_light_features,
    measure_proxy_vs_exact_visibility,
)
from .reference import cosine_hemisphere
from .worlds import _make_obb, _make_obb_cs, _make_point_light, _rot_y_vec, generate_world_split


BUCKET_NAMES = ("normal", "boundary", "dark", "dynamic")
DYNAMIC_ROLES = {"door", "panel", "actor_torso", "actor_head", "box"}

# Experiment configurations matching Manual §9.4 (E0..E5)
OBS_CONFIGS = {
    "E0": {"N": 16,  "K": 16,  "vis": "exact"},
    "E1": {"N": 144, "K": 0,   "vis": "exact"},
    "E2": {"N": 144, "K": 16,  "vis": "exact"},
    "E3": {"N": 144, "K": 144, "vis": "exact"},
    "E4": {"N": 144, "K": 16,  "vis": "proxy"},
    "E5_K24": {"N": 144, "K": 24, "vis": "proxy"},
    "E5_K32": {"N": 144, "K": 32, "vis": "proxy"},
    "E5_K48": {"N": 144, "K": 48, "vis": "proxy"},
}


# ---------------------------------------------------------------------------
# 1. Stratified Valid Surface Query Sampler (Local-Space Paired Across States)
# ---------------------------------------------------------------------------
def _obj_by_id(state: Dict) -> Dict[int, Dict]:
    return {int(o["id"]): o for o in state["objects"]}


def _local_to_world(obj: Dict, loc_p: np.ndarray, loc_n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = np.asarray(obj["center"], dtype=np.float64)
    yaw = float(obj["yawDeg"])
    wp = c + _rot_y_vec(loc_p, yaw)
    wn = _rot_y_vec(loc_n, yaw)
    wn = wn / max(float(np.linalg.norm(wn)), 1e-12)
    return wp, wn


def _sampling_rng(count: int, seed: int) -> np.random.Generator:
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
        raise ValueError("Sample count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Sample seed must be a non-negative integer")
    return np.random.default_rng(seed)


class _SurfaceOBBs:
    """Current pose only. Sorted IDs give an invariant face order, independent of scene serialization."""

    def __init__(self, state: Dict):
        self.objects = sorted(state.get("objects", ()), key=lambda o: int(o["id"]))
        self.ids = np.asarray([o["id"] for o in self.objects], dtype=np.int64)
        if not self.ids.size or self.ids[0] <= 0 or np.any(np.diff(self.ids) <= 0):
            raise ValueError("Expected nonempty OBBs with unique positive IDs")

        def field(name, shape):
            values = np.asarray([o[name] for o in self.objects], dtype=np.float64)
            if values.shape != (self.ids.size, *shape) or not np.isfinite(values).all():
                raise ValueError(f"Invalid OBB {name}")
            return values

        self.center = field("center", (3,))
        self.half = 0.5 * field("size", (3,))
        self.albedo = field("albedo", (3,))
        yaw = np.deg2rad(field("yawDeg", ()))
        if (self.half <= 0).any() or (self.albedo < 0).any() or (self.albedo > 1).any():
            raise ValueError("Expected positive OBB dimensions and albedo in [0, 1]")
        self.c, self.s = np.cos(yaw), np.sin(yaw)

    def world(self, ids, local_pos, local_normal):
        row = self.ids.searchsorted(ids)
        c, s = self.c[row], self.s[row]

        def rotate(v):
            x, y, z = v.T
            return np.column_stack((c * x + s * z, y, c * z - s * x))

        return self.center[row] + rotate(local_pos), rotate(local_normal)

    def clear(self, pos, ids, margin):
        """Batched Ry(-yaw) containment, excluding the owning surface but including contacts."""
        x, y, z = pos.T
        cx, cy, cz = self.center.T
        dx, dz = x[:, None] - cx, z[:, None] - cz
        hx, hy, hz = (self.half + margin).T
        inside = (np.abs(y[:, None] - cy) <= hy) & (ids[:, None] != self.ids)
        inside &= np.abs(self.c * dx - self.s * dz) <= hx
        inside &= np.abs(self.s * dx + self.c * dz) <= hz
        return ~inside.any(axis=1)


# Faces are -X, +X, -Y, +Y, -Z, +Z; indices below select each face's two tangents.
_FACE_UV = (np.arange(6)[:, None] // 2 + (1, 2)) % 3
_FACE_NORMAL = np.eye(3)[np.arange(6) // 2] * np.array([-1., 1.] * 3)[:, None]


def _area_counts(area, count, phase):
    """Systematic area sampling: one random shift, exactly count draws, <1 draw rounding per face."""
    cdf = area.cumsum()
    if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
        raise ValueError("No finite positive surface area to sample")
    # Clamp the endpoint: count + phase can round to count + 1 in FP64.
    edges = np.minimum(count, (cdf / cdf[-1]) * count + phase).astype(np.int64)
    return np.diff(edges, prepend=0)


def _face_pool(boxes, extent, draws, shift):
    """Progressive 2D R2 sequence per face. Changing another face's budget never moves these UVs."""
    face = np.repeat(np.arange(draws.size), draws)
    rank = np.arange(face.size) - (draws.cumsum() - draws)[face]
    uv = (shift[face] + rank[:, None] * (0.7548776662466927, 0.5698402909980532)) % 1.0
    normal = _FACE_NORMAL[face % 6]
    pos = normal * boxes.half[face // 6]
    pos[np.arange(face.size)[:, None], _FACE_UV[face % 6]] = (2.0 * uv - 1.0) * extent[face]
    return face, pos, normal


def sample_surface_anchors(state: Dict, count: int, seed: int) -> Dict[str, np.ndarray]:
    """Sample propagation anchors on all exposed faces, including exterior reflectors.

    Only the current OBBs are used. Each anchor represents one equal-area cell (m²)
    of the estimated exposed surface; partially covered faces use a geometric pilot.
    """
    rng = _sampling_rng(count, seed)
    boxes = _SurfaceOBBs(state)
    extent = boxes.half[:, _FACE_UV].reshape(-1, 2)
    area = 4.0 * extent.prod(axis=1)
    total = area.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid OBB surface area")
    # Key the sequence by owner, not pose, list index, material, or frame.
    shift = np.concatenate([np.random.default_rng([seed, int(i)]).random((6, 2)) for i in boxes.ids])
    phase = rng.random()
    budget = max(1024, 2 * count)
    for _ in range(5):
        draws = np.maximum(16, np.ceil(budget * (area / total)).astype(np.int64))
        face, lp, ln = _face_pool(boxes, extent, draws, shift)
        ids = boxes.ids[face // 6]
        pos, normal = boxes.world(ids, lp, ln)
        valid = np.flatnonzero(boxes.clear(pos, ids, margin=1e-5))
        if not valid.size:
            raise RuntimeError("No exposed OBB surfaces for propagation anchors")
        available = np.bincount(face[valid], minlength=area.size)
        exposed = area * (available / draws)
        take = _area_counts(exposed, count, phase)
        if np.all(take <= available):
            break
        budget *= 2  # Large buried objects: extend each sequence instead of duplicating points.
    else:
        raise RuntimeError(f"Insufficient exposed surface samples for {count} anchors")

    # Keep the first valid prefix of each face; skip the unused tail of previous faces.
    unused = available - take
    pick = valid[np.arange(count) + np.repeat(unused.cumsum() - unused, take)]
    return {
        "pos": pos[pick], "normal": normal[pick], "albedo": boxes.albedo[face[pick] // 6],
        "obj_id": ids[pick], "area": np.full(count, exposed.sum() / count, dtype=np.float64),
        "local_pos": lp[pick], "local_normal": ln[pick],
    }


@torch.no_grad()
def _filter_interior_facing_candidates(
    scene: LabObbScene,
    w_pos: np.ndarray,
    w_nrm: np.ndarray,
    obj_ids: np.ndarray,
    roles: np.ndarray,
    is_open_sky: bool,
) -> np.ndarray:
    """Evaluation only: reject exterior skins with seven object-relative hemisphere probes."""
    n_c = w_pos.shape[0]
    if n_c == 0:
        return np.zeros((0,), dtype=bool)
    p = torch.as_tensor(w_pos, device=scene.device)
    n = torch.as_tensor(w_nrm, device=scene.device)
    ids = torch.as_tensor(obj_ids, device=scene.device)
    # The scene is ID-sorted. On horizontal faces use local +X so the probe fan
    # also rotates under a whole-world transform.
    row = torch.searchsorted(scene.ids, ids)
    x = torch.stack((scene.cos_pos[row], torch.zeros_like(n[:, 0]), -scene.sin_pos[row]), dim=1)
    up = torch.where(n[:, 1:2].abs() > 0.95, x, scene.axes[1:2])
    t = torch.linalg.cross(up, n)
    b = torch.linalg.cross(n, t)

    hit_counts = torch.zeros((n_c,), device=scene.device, dtype=torch.int32)
    o = p + 1e-3 * n
    other = ids[:, None] != scene.ids
    for k in range(7):
        ang = k * (math.pi / 3.0)
        d = n if k == 6 else 0.42 * n + 0.9075 * (math.cos(ang) * t + math.sin(ang) * b)
        enter, _, _, _, valid = scene._slabs(o, d)
        hit_counts += (valid & (enter > 0) & other).any(dim=1)

    dynamic = np.isin(roles, tuple(DYNAMIC_ROLES))
    required = np.where(dynamic | (roles == "floor"), 1, 2) if is_open_sky else np.where(dynamic, 3, 5)
    return hit_counts.cpu().numpy() >= required


def _query_faces(boxes):
    """Only rigid, paired surfaces contribute to the evaluation proposal; all objects still occlude."""
    base = boxes[0]
    common = base.ids
    for scene in boxes[1:]:
        common = np.intersect1d(common, scene.ids, assume_unique=True)
    if not common.size:
        raise ValueError("No common OBBs across paired states")
    half = base.half[base.ids.searchsorted(common)]
    for scene in boxes[1:]:
        if not np.allclose(half, scene.half[scene.ids.searchsorted(common)], rtol=1e-12, atol=1e-12):
            raise ValueError("Paired OBBs must have the same local dimensions")

    roles = np.asarray([str(o.get("role", "")) for o in base.objects])
    face = np.arange(6)[None, :]
    eligible = np.broadcast_to(np.isin(base.ids, common)[:, None], (base.ids.size, 6)).copy()
    eligible &= (roles[:, None] != "floor") | (face == 3)
    eligible &= (roles[:, None] != "ceiling") | (face == 2)
    vertical = np.isin(roles, ("wall", "partition", "pillar", "door", "panel"))
    eligible &= ~vertical[:, None] | (face // 2 != 1)
    eligible &= ~np.isin(roles, ("actor_torso", "actor_head", "box"))[:, None] | (face != 2)

    extent = base.half[:, _FACE_UV].reshape(-1, 2)
    extent -= np.minimum(0.06, 0.2 * extent.min(axis=1, keepdims=True))
    # Draw in proportion to the area *after* removing the per-face edge band.
    area = 4.0 * extent.prod(axis=1)
    area[~eligible.ravel() | (extent.min(axis=1) <= 1e-3)] = 0.0
    return roles, extent, area


def _stratified_indices(labels, count, rng):
    """§8.2 quotas, without replacement. Each stratum retains its valid-pool area mass."""
    groups = labels
    if np.count_nonzero(np.bincount(labels)) > count:
        # Too few slots for every label: sample static/dynamic, or uniformly at N=1.
        # Keep the original labels for reporting, and weight the actual sampling groups.
        groups = np.where((labels == 3) & (count > 1), 3, 0)
    population = np.bincount(groups, minlength=len(BUCKET_NAMES))
    quotas = np.rint(np.array([0.50, 0.20, 0.15, 0.15]) * count).astype(np.int64)
    take = np.minimum(population, np.maximum(1, quotas))
    take[0] = min(population[0], count - take[1:].sum())
    remaining = count - take.sum()
    if remaining:
        # Fill shortfalls from other static strata first, preserving their labels.
        spare = population - take
        spare[3] = max(0, remaining - spare[:3].sum())
        take += _area_counts(spare, remaining, rng.random())
    selected = np.concatenate([
        rng.choice(np.flatnonzero(groups == i), size=take[i], replace=False)
        for i in (3, 2, 1, 0) if take[i]
    ])
    g = groups[selected]
    weights = (population[g] / len(labels)) / (take[g] / count)
    return selected, weights


@torch.no_grad()
def sample_world_queries(
    world: Dict,
    n_queries: int,
    device: torch.device,
    seed: int,
) -> Tuple[List[Dict], Dict[str, int]]:
    """Paired local queries with mutually exclusive labels and mean-one valid-area weights."""
    rng = _sampling_rng(n_queries, seed)
    states = world.get("states", ())
    if not states:
        raise ValueError("Expected at least one world state")
    boxes = [_SurfaceOBBs(st) for st in states]
    roles, extent, area = _query_faces(boxes)
    ref = min(1, len(states) - 1)
    scenes = [LabObbScene({"objects": box.objects, "lights": st.get("lights", [])}, device)
              for box, st in zip(boxes[:2], states[:2])]
    open_sky = world.get("topologyFamily") == "ood_doorless_courtyard"
    # One area-uniform proposal, no role boost. Extend the same face sequences if
    # paired clearance/interior rejection leaves too few points for a small scene.
    shift = rng.random((area.size, 2))
    phase = rng.random()
    for attempt in range(3):
        draws = _area_counts(area, max(1024, 32 * n_queries) * 2**attempt, phase)
        face, lp, ln = _face_pool(boxes[0], extent, draws, shift)
        ids = boxes[0].ids[face // 6]
        clear = np.ones(ids.size, dtype=bool)
        for box, st in zip(boxes, states):
            wp, wn = box.world(ids, lp, ln)
            clear &= box.clear(wp + 0.015 * wn, ids, margin=0.035)
            for light in st.get("lights", ()):
                delta = wp - np.asarray(light["position"], dtype=np.float64)
                clear &= np.sum(delta * delta, axis=1) >= 0.18 ** 2
        idx = np.flatnonzero(clear)
        rejected_overlap = int(ids.size - idx.size)
        wp, wn = boxes[ref].world(ids[idx], lp[idx], ln[idx])
        keep = _filter_interior_facing_candidates(scenes[ref], wp, wn, ids[idx], roles[face[idx] // 6], open_sky)
        rejected_exterior = int(idx.size - keep.sum())
        idx = idx[keep]
        if idx.size >= n_queries:
            break
    else:
        raise RuntimeError(f"Only {idx.size} valid interior queries for {n_queries} requested")

    ids, lp, ln = ids[idx], lp[idx], ln[idx]
    roles = roles[face[idx] // 6]
    ids_t = torch.as_tensor(ids, device=device)

    def direct_y(scene, p, n):
        direct = scene.eval_direct(torch.as_tensor(p, device=device), torch.as_tensor(n, device=device),
                                   exclude_obj_id=ids_t)
        return direct.cpu().numpy() @ LUMA_WEIGHTS

    # Analytical direct light only, never PT labels. First matching condition wins:
    # dynamic > unlit static > changed/nearby lit static > remaining lit static.
    wp, wn = wp[keep], wn[keep]
    y1 = direct_y(scenes[ref], wp, wn)
    y0 = direct_y(scenes[0], *boxes[0].world(ids, lp, ln)) if ref else y1
    boundary = np.abs(y1 - y0) > 1e-4
    for obj in boxes[ref].objects:
        if obj.get("role") in DYNAMIC_ROLES:
            boundary |= np.sum((wp - obj["center"]) ** 2, axis=1) < 1.5 ** 2
    labels = np.select([np.isin(roles, tuple(DYNAMIC_ROLES)), y1 < 1e-6, boundary], [3, 2, 1], default=0)
    chosen, weights = _stratified_indices(labels, n_queries, rng)
    specs = [{
        "obj_id": int(ids[i]), "role": str(roles[i]), "bucket": BUCKET_NAMES[labels[i]],
        "local_pos": lp[i].tolist(), "local_nrm": ln[i].tolist(), "area_weight": float(weight),
    } for i, weight in zip(chosen, weights)]
    stats = {"n_queries": len(specs), "rejected_overlap": rejected_overlap, "rejected_exterior": rejected_exterior}
    counts = np.bincount(labels[chosen], minlength=len(BUCKET_NAMES))
    stats.update({f"bucket_{name}": int(count) for name, count in zip(BUCKET_NAMES, counts)})
    return specs, stats


# ---------------------------------------------------------------------------
# 2. Shared-Walk Per-Light Unit-White FP64 2-Batch A/B Path Tracer
# ---------------------------------------------------------------------------
@torch.no_grad()
def _eval_direct_per_light_unit(
    scene: LabObbScene,
    p: torch.Tensor,
    n: torch.Tensor,
    eps: float = 1e-5,
    exclude_obj_id: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Evaluates scalar unit-white direct radiance D_l(p, n) [R, L] for all L lights in `scene`."""
    n_l = len(scene.lights)
    out = torch.zeros((p.shape[0], n_l), device=scene.device, dtype=scene.dtype)
    if n_l == 0 or p.shape[0] == 0:
        return out
    o_ray = p + eps * n
    for li, l in enumerate(scene.lights):
        l_pos = torch.tensor(l["position"], device=scene.device, dtype=scene.dtype)
        soft = float(l["softeningSq"])
        v = l_pos[None, :] - p
        d2 = (v * v).sum(dim=-1)
        d = d2.sqrt().clamp_min(1e-14)
        l_dir = v / d[:, None]
        cos_theta = (n * l_dir).sum(dim=-1).clamp_min(0.0)
        if l["type"] == "spot":
            l_axis = torch.tensor(l["axis"], device=scene.device, dtype=scene.dtype)
            cos_spot = (-l_dir * l_axis[None, :]).sum(dim=-1)
            ic, oc = float(l["innerCos"]), float(l["outerCos"])
            t = ((cos_spot - oc) / max(ic - oc, 1e-12)).clamp(0.0, 1.0)
            spot_f = t * t * (3.0 - 2.0 * t)
        else:
            spot_f = 1.0
        vis = scene.segment_visible(o_ray, l_pos, eps=eps, exclude_obj_id=exclude_obj_id).to(scene.dtype)
        out[:, li] = vis * cos_theta * spot_f / (math.pi * (d2 + soft))
    return out


@torch.no_grad()
def trace_per_light_unit_gt(
    scene: LabObbScene,
    positions: np.ndarray,
    normals: np.ndarray,
    obj_ids: np.ndarray,
    bounces: int,
    spp_per_batch: int,
    seeds: Tuple[int, int],
    eps: float = 1e-5,
    max_rays_per_chunk: int = 131072,
) -> Dict[str, np.ndarray]:
    """Traces exact FP64 2-batch A/B unit-white transfer T_l(x) for every light l in one shared path walk!
    Guarantees Σ_l I_l * T_l == G_total identically to FP64 precision.
    Returns dict of float64 numpy arrays:
      D_unit [Q, L], T_A [Q, L, B, 3], T_B [Q, L, B, 3]."""
    device = scene.device
    dtype = scene.dtype
    n_pts = int(positions.shape[0])
    n_l = len(scene.lights)

    p_all = torch.from_numpy(positions.copy()).to(device=device, dtype=dtype)
    n_all = torch.from_numpy(normals.copy()).to(device=device, dtype=dtype)
    n_all = n_all / n_all.norm(dim=-1, keepdim=True).clamp_min(1e-14)
    id_all = torch.from_numpy(obj_ids.copy()).to(device=device, dtype=torch.int64)

    d_unit = _eval_direct_per_light_unit(scene, p_all, n_all, eps=eps, exclude_obj_id=id_all)
    if n_l == 0 or bounces <= 0 or spp_per_batch <= 0:
        z = np.zeros((n_pts, n_l, bounces, 3), dtype=np.float64)
        return {"D_unit": d_unit.cpu().numpy(), "T_A": z, "T_B": z.copy()}

    batches = []
    for seed in seeds:
        torch.manual_seed(int(seed))
        t_sum = torch.zeros((n_pts, n_l, bounces, 3), device=device, dtype=dtype)
        pts_per_tile = max(1, min(n_pts, max(1, max_rays_per_chunk // max(1, min(spp_per_batch, 256)))))
        spp_per_step = max(1, min(spp_per_batch, max_rays_per_chunk // pts_per_tile))

        for p0 in range(0, n_pts, pts_per_tile):
            p1 = min(n_pts, p0 + pts_per_tile)
            np_tile = p1 - p0
            p_tile = p_all[p0:p1]
            n_tile = n_all[p0:p1]
            id_tile = id_all[p0:p1]

            for sp0 in range(0, spp_per_batch, spp_per_step):
                m = min(spp_per_step, spp_per_batch - sp0)
                x = p_tile.repeat_interleave(m, dim=0)
                n = n_tile.repeat_interleave(m, dim=0)
                cur_id = id_tile.repeat_interleave(m, dim=0)
                wt = torch.ones_like(x)
                alive = torch.ones((x.shape[0],), device=device, dtype=torch.bool)

                for b in range(bounces):
                    wi = cosine_hemisphere(n, scene.axes)
                    hit, _, x_hit, n_hit, rho, hit_id = scene.first_hit(
                        x + eps * n, wi, exclude_obj_id=cur_id
                    )
                    alive = alive & hit
                    if not alive.any():
                        break
                    wt = wt * rho * alive[:, None].to(dtype)
                    x = x_hit
                    n = n_hit
                    cur_id = hit_id
                    d_hit_l = _eval_direct_per_light_unit(scene, x, n, eps=eps, exclude_obj_id=cur_id)  # [R, L]
                    # contrib: [R, L, 3] = wt[:, None, :] * d_hit_l[:, :, None]
                    contrib = wt[:, None, :] * d_hit_l[:, :, None]
                    t_sum[p0:p1, :, b, :] += contrib.view(np_tile, m, n_l, 3).sum(dim=1)

        t_sum /= float(spp_per_batch)
        batches.append(t_sum.cpu().numpy())

    return {
        "D_unit": d_unit.cpu().numpy(),
        "T_A": batches[0],
        "T_B": batches[1],
    }


# ---------------------------------------------------------------------------
# 3. Anchor-to-Anchor Visibility & Geometric Kernel for B3 Sparse Propagation
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_anchor_coupling(
    scene: LabObbScene,
    voxel_proxy: CoarseVoxelProxy,
    q_pos: torch.Tensor,
    q_nrm: torch.Tensor,
    q_ids: torch.Tensor,
    anchors: Dict[str, np.ndarray],
    neighbors: int,
) -> Dict[str, np.ndarray]:
    """Receiver rows [A anchors, Q evaluation points] gather from A sources only.

    Candidate scoring is still O((A+Q)A); only visibility and message passing
    are sparse. Sample the unoccluded form-factor CDF *before* looking up any
    visibility. Each stratum carries its share of the entire row, so doubling
    anchor density does not double energy. D=0 selects a dense diagnostic.
    """
    a = len(anchors["pos"])
    if not 0 <= neighbors <= a or a == 0:
        raise ValueError("Expected 0 (dense) or 1..A neighbors")
    pos, nrm, ids = q_pos[:a], q_nrm[:a], q_ids[:a]
    area = torch.as_tensor(anchors["area"], device=scene.device)
    delta = pos[None] - q_pos[:, None]
    r2 = delta.square().sum(-1)
    unit = delta / r2.clamp_min(1e-12).sqrt()[..., None]
    c0 = (q_nrm[:, None] * unit).sum(-1).clamp_min(0.)
    c1 = (-nrm * unit).sum(-1).clamp_min(0.)
    # Fixed 0.5 m near-field radius; no fitted area, no label-dependent sampling.
    mass = torch.where(r2 > .05**2, area * c0 * c1 / (math.pi * (r2 + .25)), 0.)
    if neighbors:
        cdf = mass.cumsum(1)
        row = cdf[:, -1:]
        u = (torch.arange(neighbors, device=scene.device, dtype=mass.dtype) + .5) / neighbors
        j = torch.searchsorted(cdf, row * u).clamp_max_(a - 1)
        mass = (row / neighbors).expand_as(j)
    else:
        j = torch.arange(a, device=scene.device).expand_as(mass)
    source = j.flatten()
    d = j.shape[1]
    o, t = q_pos.repeat_interleave(d, 0), pos[source]
    n0, n1 = q_nrm.repeat_interleave(d, 0), nrm[source]
    exact = exact_segments(scene, o, t, n0, n1).view_as(j) & (mass > 0)
    proxy = voxel_proxy.segment_visible(o, t, n0, n1, q_ids.repeat_interleave(d),
                                        ids[source]).view_as(j) & (mass > 0)
    return {
        "neighbor": j.cpu().numpy().astype(np.int32),
        "mass": mass.cpu().numpy().astype(np.float32),
        "vis_exact": exact.cpu().numpy(), "vis_proxy": proxy.cpu().numpy(),
        **{f"anchor_{k}": anchors[k].astype(np.float32 if k != "obj_id" else np.int32)
           for k in ("pos", "normal", "albedo", "area", "obj_id")},
    }


@torch.no_grad()
def observe_state(st, scene, wp, wn, obj_ids, configs, *, anchor_count=128, neighbors=16,
                  rsm_res=32, voxel_dims=(32, 16, 32), n2=None, diagnostics=True):
    """Shared acquisition for dataset generation, full resampling checks and GPU replay."""
    device = scene.device
    proxy = CoarseVoxelProxy(st, device, voxel_dims)
    anchors = sample_surface_anchors(st, anchor_count, seed=0xA511)
    p, n, ids = (torch.as_tensor(np.concatenate([anchors[k], x]), device=device)
                 for k, x in (("pos", wp), ("normal", wn), ("obj_id", obj_ids)))
    graph = compute_anchor_coupling(scene, proxy, p, n, ids, anchors, neighbors)
    graph["n_lights"] = len(st["lights"])
    stats = Counter()
    feats, sources = {c: [] for c in configs}, {c: [] for c in configs}
    needed = sorted({OBS_CONFIGS[c]["N"] for c in configs})
    q = slice(anchor_count, None)
    for light in st["lights"]:
        pools = {nv: acquire_light_vpls(scene, light, nv, rsm_res) for nv in needed}
        if diagnostics and 144 in pools:
            stats.update(measure_proxy_vs_exact_visibility(scene, proxy, p[q], n[q], pools[144], ids[q]))
        for name in configs:
            cfg = OBS_CONFIGS[name]
            f, _, _ = extract_per_light_features(scene, light, pools[cfg["N"]], p, n, ids,
                                                 cfg["K"], cfg["vis"], proxy)
            rows = f.float().cpu().numpy()
            feats[name].append(rows[q])
            sources[name].append(rows[:anchor_count, :3])
        if n2 is not None and 144 in pools and len(pools[144]["pos"]):
            _append_n2_vpl_vis_samples(scene, proxy, pools[144], p[q], n[q], ids[q], *n2)
    for name in configs:
        graph[f"h0_{name}"] = np.asarray(sources[name], dtype=np.float32).reshape(-1, anchor_count, 3)
        feats[name] = np.asarray(feats[name], dtype=np.float32).reshape(-1, 32)
    return feats, graph, stats


def pack_graphs(records):
    return {k: (np.concatenate if k.startswith("h0_") else np.stack)([r[k] for r in records])
            for k in records[0]}


_ROOM_COUNTS = {"id_room_v1": 1, "ood_double_aperture": 2, "ood_clerestory_window": 1,
                "ood_staggered_dogleg": 3, "ood_divided_t": 3}


def _closure_region(world, state, pos, nrm, ids):
    """Evaluator only. Include the reveal from the inside of a closed shutter
    to the inner facade. The exterior skin outside that opening is not a room.
    """
    dims = world["layoutDescriptor"]["dims"]
    d, hw, h = dims[:3]
    angle = math.radians(state["worldYawDeg"])
    c, s = math.cos(angle), math.sin(angle)
    dx, y, dz = (pos + nrm * 1e-4 - state["worldTrans"]).T
    x, z = c * dx - s * dz, s * dx + c * dz
    doors = [o["id"] for o in state["objects"] if o["role"] == "door"]
    family = world["topologyFamily"]
    if family == "id_room_v1":
        aperture = (np.abs(z - dims[5]) < dims[3]/2) & (y < dims[4])
        front = np.where(aperture, .04, .075)
    elif family == "ood_double_aperture":
        aperture = (np.abs(np.abs(z) - 2.) < .7) & (y < 2.3)
        front = np.where(aperture, -.10, .06)
    elif family == "ood_clerestory_window":
        aperture = (np.abs(z) < dims[3]) & (y > 2.1) & (y < 3.1)
        front = np.where(aperture, -.15, 0.)
    elif family in ("ood_staggered_dogleg", "ood_divided_t"):
        aperture = (np.abs(z) < dims[3]/2) & (y < dims[4])
        front = np.where(aperture, -.16, 0.)
    else:
        raise ValueError(f"Unknown sealed geometry: {family}")
    inside = (x > front) & (x < d) & (y > 0) & (y < h) & (np.abs(z) < hw) & ~np.isin(ids, doors)
    room = np.ones(len(pos), dtype=np.int32)
    # Do not normalize the darker space behind a partition by the entry hall.
    if family == "ood_double_aperture":
        room[x > dims[3] + .08] = 2
    elif family == "ood_staggered_dogleg":
        room += (x > d/3 + .08).astype(np.int32) + (x > 2*d/3 + .08)
    elif family == "ood_divided_t":
        room[x > d/2] = np.where(z[x > d/2] > 0, 2, 3)
    return room * inside


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split_contract(split, worlds, n_queries, bounces, spp_per_batch, device, anchor_count,
                   neighbors, rsm_res=32, voxel_dims=(32, 16, 32), configs=tuple(OBS_CONFIGS),
                   collect_n2_samples=True):
    """Provenance for frozen observations, independent of model/training changes."""
    modules = ("worlds", "geometry", "state", "observations", "dataset", "reference", "evaluate")
    return {
        "schema": 3, "split": split, "queries": n_queries, "bounces": bounces,
        "spp_per_batch": spp_per_batch, "anchors": anchor_count, "neighbors": neighbors,
        "rsm_res": rsm_res, "grid": list(voxel_dims), "collect_n2": collect_n2_samples,
        "configs": {k: OBS_CONFIGS[k] for k in configs},
        "world_seeds": [int(w["worldSeed"]) for w in worlds],
        "layouts": [w["layoutSignature"] for w in worlds],
        "world_digest": hashlib.sha256(json.dumps(worlds, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        "source": {k: file_digest(Path(__file__).with_name(k + ".py")) for k in modules},
        "torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
    }


# ---------------------------------------------------------------------------
# 4. Split Dataset Builder (Frozen Observations + FP64 GT + Proxy Error Stats)
# ---------------------------------------------------------------------------
def build_split_dataset(
    split: str,
    n_worlds: int,
    n_queries: int,
    bounces: int,
    spp_per_batch: int,
    out_dir: Path,
    device: torch.device,
    rsm_res: int = 32,
    voxel_dims: Tuple[int, int, int] = (32, 16, 32),
    configs: Sequence[str] = ("E0", "E1", "E2", "E3", "E4", "E5_K24", "E5_K32", "E5_K48"),
    collect_n2_samples: bool = False,
    anchor_count: int = 128,
    neighbors: int = 16,
    worlds: Optional[Sequence[Dict]] = None,
) -> Dict:
    """Generates a complete world-split dataset with strictly disjoint PT seeds and frozen observations."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if worlds is None:
        worlds = generate_world_split(split, n_worlds)
    if (len(worlds) != n_worlds or any(w["split"] != split for w in worlds)
            or min(n_queries, bounces, spp_per_batch, anchor_count, n_worlds) < 1):
        raise ValueError("Invalid split, counts, or PT budget")
    contract = split_contract(split, worlds, n_queries, bounces, spp_per_batch, device,
                              anchor_count, neighbors, rsm_res, voxel_dims, configs, collect_n2_samples)

    # Strictly disjoint PT seed base per split (ZERO overlap across splits!)
    pt_seed_base = {
        "dryrun":   100000,
        "train":    200000,
        "val":      400000,
        "test_id":  600000,
        "test_ood": 800000,
        "holdout_id": 1000000,
        "holdout_ood": 1200000,
    }[split]

    # Per-query-state arrays (aggregated across worlds & states)
    # Shapes indexed by sample row s = (world_idx, state_idx, q_idx)
    # Per-light arrays indexed by row r = (world_idx, state_idx, light_idx, q_idx)
    q_world_idx: List[int] = []
    q_world_seed: List[int] = []
    q_pair_state, q_pair_light, q_room_id, q_object_id = [], [], [], []
    closures = []
    q_state_idx: List[int] = []
    q_local_qidx: List[int] = []
    q_bucket: List[int] = []
    q_area_w: List[float] = []
    q_albedo: List[np.ndarray] = []
    q_pos_all: List[np.ndarray] = []
    q_nrm_all: List[np.ndarray] = []
    q_D_total: List[np.ndarray] = []
    q_G1_A: List[np.ndarray] = []
    q_G1_B: List[np.ndarray] = []
    q_G2p_A: List[np.ndarray] = []
    q_G2p_B: List[np.ndarray] = []
    q_Gtot_A: List[np.ndarray] = []
    q_Gtot_B: List[np.ndarray] = []
    q_is_zero_energy: List[bool] = []

    # Per-light sample tables (each entry corresponds to 1 query × 1 light!)
    l_q_row_idx: List[np.ndarray] = []  # maps each light-query row -> query row in q_*
    l_world_idx: List[np.ndarray] = []
    l_state_idx: List[np.ndarray] = []
    l_light_idx: List[np.ndarray] = []
    l_intensity: List[np.ndarray] = []
    l_D_unit: List[np.ndarray] = []
    l_G1_A: List[np.ndarray] = []
    l_G1_B: List[np.ndarray] = []
    l_G2p_A: List[np.ndarray] = []
    l_G2p_B: List[np.ndarray] = []
    l_T_A: List[np.ndarray] = []
    l_T_B: List[np.ndarray] = []
    l_feats: Dict[str, List[np.ndarray]] = {c: [] for c in configs}

    # Per-(world, state) anchor coupling for B3 sparse propagation
    b3_records: List[Dict] = []

    # Optional N2 per-VPL visibility dataset (first 32 worlds per split).
    n2_x: List[np.ndarray] = []
    n2_y: List[np.ndarray] = []
    n2_w: List[np.ndarray] = []  # energy weight B_i * h_i * a_i * b_i

    # Diagnostics
    bucket_totals = {b: 0 for b in BUCKET_NAMES}
    rej_overlap_tot = 0
    rej_ext_tot = 0
    proxy_agg = Counter()
    cum_y_bounces = np.zeros((bounces,), dtype=np.float64)
    cum_y_count = 0
    world_sigs: List[str] = []
    world_fams: List[str] = []

    q_cursor = 0
    for wi, world in enumerate(worlds):
        if wi % 16 == 0:
            print(f"  [{split}] {wi}/{n_worlds} worlds, {time.time()-t_start:.1f}s", flush=True)
        wseed = int(world["worldSeed"])
        world_sigs.append(world["layoutSignature"])
        world_fams.append(world["topologyFamily"])
        q_specs, q_stats = sample_world_queries(world, n_queries=n_queries, device=device, seed=wseed * 31 + 7)
        for b in BUCKET_NAMES:
            bucket_totals[b] += q_stats[f"bucket_{b}"]
        rej_overlap_tot += q_stats["rejected_overlap"]
        rej_ext_tot += q_stats["rejected_exterior"]

        apertures = {ci: (oi, lid) for ci, oi, lid in world["leakPairs"]}
        for ci, oi, lid in world["leakPairs"]:
            for room in range(1, _ROOM_COUNTS[world["topologyFamily"]] + 1):
                closures.append((wi, wseed, ci, oi, lid, room))
        for si, st in enumerate(world["states"]):
            scene = LabObbScene(st, device)
            omap = _obj_by_id(st)

            wp = np.zeros((n_queries, 3), dtype=np.float64)
            wn = np.zeros((n_queries, 3), dtype=np.float64)
            w_ids = np.zeros((n_queries,), dtype=np.int64)
            w_alb = np.zeros((n_queries, 3), dtype=np.float64)
            for qi, sp in enumerate(q_specs):
                obj = omap[sp["obj_id"]]
                wp[qi], wn[qi] = _local_to_world(obj, np.asarray(sp["local_pos"]), np.asarray(sp["local_nrm"]))
                w_ids[qi] = sp["obj_id"]
                w_alb[qi] = np.asarray(obj["albedo"], dtype=np.float64)

            # Strictly independent A/B seeds per (split, world, state)
            s_a = pt_seed_base + (wi * 16 + si * 2)
            s_b = pt_seed_base + (wi * 16 + si * 2 + 1)
            gt = trace_per_light_unit_gt(
                scene, wp, wn, w_ids, bounces=bounces, spp_per_batch=spp_per_batch, seeds=(s_a, s_b)
            )
            d_u = gt["D_unit"]  # [Q, L]
            t_A = gt["T_A"]     # [Q, L, B, 3]
            t_B = gt["T_B"]     # [Q, L, B, 3]

            # Combine exact per-light unit transfer with light intensities -> exact total G
            n_l = len(st["lights"])
            intens = np.array([l["intensityRgb"] for l in st["lights"]], dtype=np.float64) if n_l > 0 else np.zeros((0, 3))
            d_tot = np.einsum("ql,lc->qc", d_u, intens) if n_l > 0 else np.zeros((n_queries, 3))
            g_b_A = np.einsum("qlbc,lc->qbc", t_A, intens) if n_l > 0 else np.zeros((n_queries, bounces, 3))
            g_b_B = np.einsum("qlbc,lc->qbc", t_B, intens) if n_l > 0 else np.zeros((n_queries, bounces, 3))

            g1_A = g_b_A[:, 0, :]
            g1_B = g_b_B[:, 0, :]
            g2p_A = g_b_A[:, 1:, :].sum(axis=1)
            g2p_B = g_b_B[:, 1:, :].sum(axis=1)
            gtot_A = g_b_A.sum(axis=1)
            gtot_B = g_b_B.sum(axis=1)

            # Bounce convergence tracking
            g_b_mean = 0.5 * (g_b_A + g_b_B)
            cum_y_bounces += np.cumsum(g_b_mean, axis=1).sum(axis=0) @ LUMA_WEIGHTS
            cum_y_count += n_queries

            # Sampled black is a diagnostic, NOT a proof of an isolated region.
            zero_e = (np.max(np.abs(gtot_A), axis=-1) < 1e-12) & (np.max(np.abs(gtot_B), axis=-1) < 1e-12) & (np.max(np.abs(d_tot), axis=-1) < 1e-12)

            # Append query-level rows
            q_row_ids = np.arange(q_cursor, q_cursor + n_queries, dtype=np.int64)
            q_cursor += n_queries
            oi, lid = apertures.get(si, (-1, -1))
            q_pair_state.extend([oi] * n_queries)
            q_pair_light.extend([lid] * n_queries)
            q_object_id.append(w_ids)
            q_room_id.append(_closure_region(world, st, wp, wn, w_ids) if oi >= 0
                             else np.zeros(n_queries, dtype=np.int32))
            for qi, sp in enumerate(q_specs):
                q_world_idx.append(wi)
                q_world_seed.append(wseed)
                q_state_idx.append(si)
                q_local_qidx.append(qi)
                q_bucket.append(BUCKET_NAMES.index(sp["bucket"]))
                q_area_w.append(sp["area_weight"])
                q_is_zero_energy.append(bool(zero_e[qi]))
            q_albedo.append(w_alb.astype(np.float32))
            q_pos_all.append(wp.astype(np.float32))
            q_nrm_all.append(wn.astype(np.float32))
            q_D_total.append(d_tot.astype(np.float32))
            q_G1_A.append(g1_A.astype(np.float32))
            q_G1_B.append(g1_B.astype(np.float32))
            q_G2p_A.append(g2p_A.astype(np.float32))
            q_G2p_B.append(g2p_B.astype(np.float32))
            q_Gtot_A.append(gtot_A.astype(np.float32))
            q_Gtot_B.append(gtot_B.astype(np.float32))

            obs, graph, stats = observe_state(
                st, scene, wp, wn, w_ids, configs, anchor_count=anchor_count, neighbors=neighbors,
                rsm_res=rsm_res, voxel_dims=voxel_dims,
                n2=(n2_x, n2_y, n2_w) if collect_n2_samples and wi < 32 else None,
            )
            b3_records.append(graph)
            proxy_agg.update(stats)
            for name, rows in obs.items():
                l_feats[name].append(rows)
            for li, light in enumerate(st["lights"]):
                lid_str = str(light["id"])
                if not lid_str.startswith("L") or not lid_str[1:].isdigit():
                    raise ValueError(f"Invalid numeric lamp ID: {lid_str}")
                stable_lid = int(lid_str[1:])
                l_q_row_idx.append(q_row_ids)
                l_world_idx.append(np.full((n_queries,), wi, dtype=np.int32))
                l_state_idx.append(np.full((n_queries,), si, dtype=np.int32))
                l_light_idx.append(np.full((n_queries,), stable_lid, dtype=np.int32))
                l_intensity.append(np.repeat(intens[li : li + 1], n_queries, axis=0).astype(np.float32))
                l_D_unit.append(d_u[:, li].astype(np.float32))
                l_G1_A.append(t_A[:, li, 0, :].astype(np.float32))
                l_G1_B.append(t_B[:, li, 0, :].astype(np.float32))
                l_G2p_A.append(t_A[:, li, 1:, :].sum(axis=1).astype(np.float32))
                l_G2p_B.append(t_B[:, li, 1:, :].sum(axis=1).astype(np.float32))
                l_T_A.append(t_A[:, li].sum(axis=1).astype(np.float32))
                l_T_B.append(t_B[:, li].sum(axis=1).astype(np.float32))

    # Concatenate and verify 0 NaN / 0 Inf across ALL arrays!
    Gtot_A_arr = np.concatenate(q_Gtot_A, axis=0)
    Gtot_B_arr = np.concatenate(q_Gtot_B, axis=0)
    ab_stats = ab_noise_stats(Gtot_A_arr, Gtot_B_arr)

    pack = {
        "closures": np.asarray(closures, dtype=np.int32).reshape(-1, 6),
        "q_world_idx": np.asarray(q_world_idx, dtype=np.int32),
        "q_world_seed": np.asarray(q_world_seed, dtype=np.int32),
        "q_pair_state": np.asarray(q_pair_state, dtype=np.int32),
        "q_pair_light": np.asarray(q_pair_light, dtype=np.int32),
        "q_room_id": np.concatenate(q_room_id),
        "q_object_id": np.concatenate(q_object_id),
        "q_state_idx": np.asarray(q_state_idx, dtype=np.int32),
        "q_local_qidx": np.asarray(q_local_qidx, dtype=np.int32),
        "q_bucket": np.asarray(q_bucket, dtype=np.int32),
        "q_area_w": np.asarray(q_area_w, dtype=np.float32),
        "q_albedo": np.concatenate(q_albedo, axis=0),
        "q_pos": np.concatenate(q_pos_all, axis=0),
        "q_nrm": np.concatenate(q_nrm_all, axis=0),
        "q_D_total": np.concatenate(q_D_total, axis=0),
        "q_G1_A": np.concatenate(q_G1_A, axis=0),
        "q_G1_B": np.concatenate(q_G1_B, axis=0),
        "q_G2p_A": np.concatenate(q_G2p_A, axis=0),
        "q_G2p_B": np.concatenate(q_G2p_B, axis=0),
        "q_Gtot_A": Gtot_A_arr,
        "q_Gtot_B": Gtot_B_arr,
        "q_is_zero_energy": np.asarray(q_is_zero_energy, dtype=np.bool_),
        "l_q_row_idx": np.concatenate(l_q_row_idx, axis=0),
        "l_world_idx": np.concatenate(l_world_idx, axis=0),
        "l_state_idx": np.concatenate(l_state_idx, axis=0),
        "l_light_idx": np.concatenate(l_light_idx, axis=0),
        "l_intensity": np.concatenate(l_intensity, axis=0),
        "l_D_unit": np.concatenate(l_D_unit, axis=0),
        "l_G1_A": np.concatenate(l_G1_A, axis=0),
        "l_G1_B": np.concatenate(l_G1_B, axis=0),
        "l_G2p_A": np.concatenate(l_G2p_A, axis=0),
        "l_G2p_B": np.concatenate(l_G2p_B, axis=0),
        "l_T_A": np.concatenate(l_T_A, axis=0),
        "l_T_B": np.concatenate(l_T_B, axis=0),
    }
    for cname in configs:
        pack[f"feat_{cname}"] = np.concatenate(l_feats[cname], axis=0)
    if collect_n2_samples and n2_x:
        pack["n2_x"] = np.concatenate(n2_x, axis=0)
        pack["n2_y"] = np.concatenate(n2_y, axis=0)
        pack["n2_w"] = np.concatenate(n2_w, axis=0)

    b3_pack = pack_graphs(b3_records)
    for k_arr, arr in {**pack, **b3_pack}.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in {split}/{k_arr}!")

    digests = {}
    for kind, arrays in (("data", pack), ("b3", b3_pack)):
        path = out_dir / f"{split}_{kind}.npz"
        pending = path.with_suffix(".tmp.npz")
        np.savez(pending, **arrays)
        digests[kind] = file_digest(pending)
        pending.replace(path)

    # Compute summary stats
    cum_y_avg = cum_y_bounces / max(cum_y_count, 1)
    conv_12_16 = None
    if bounces >= 16 and cum_y_avg[15] > 1e-12:
        conv_12_16 = float(abs(cum_y_avg[15] - cum_y_avg[11]) / cum_y_avg[15] * 100.0)

    p_tot = max(proxy_agg["n_rays"], 1)
    p_miss = proxy_agg["missed_blk_cnt"] / max(proxy_agg["exact_blk_cnt"], 1)
    p_false = proxy_agg["false_blk_cnt"] / max(proxy_agg["exact_vis_cnt"], 1)
    p_acc = 1.0 - (proxy_agg["missed_blk_cnt"] + proxy_agg["false_blk_cnt"]) / p_tot

    # Check superposition exactness: Σ_l I_l * T_l == G_total
    q_n = Gtot_A_arr.shape[0]
    recon = np.zeros((q_n, 3), dtype=np.float64)
    np.add.at(recon, pack["l_q_row_idx"], pack["l_intensity"].astype(np.float64) * pack["l_T_A"].astype(np.float64))
    superpos_max_err = float(np.max(np.abs(recon - Gtot_A_arr.astype(np.float64))))

    graph_mask = b3_pack["vis_proxy"][:, -n_queries:]
    disconnected = ~graph_mask.any(-1).ravel()
    illuminated = (Gtot_A_arr + Gtot_B_arr).max(1) > 0
    meta = {
        "contract": contract, "digests": digests,
        "split": split,
        "n_worlds": n_worlds,
        "states_per_world": 4,
        "queries_per_state": n_queries,
        "total_queries": int(q_n),
        "total_light_query_rows": int(pack["l_q_row_idx"].shape[0]),
        "zero_energy_queries": int(pack["q_is_zero_energy"].sum()),
        "bounces": bounces,
        "spp_per_batch": spp_per_batch,
        "pt_seed_range": [pt_seed_base, pt_seed_base + n_worlds * 16],
        "rsm_res": rsm_res,
        "voxel_dims": list(voxel_dims),
        "wall_sec": round(time.time() - t_start, 2),
        "buckets": bucket_totals,
        "rejected_overlap": rej_overlap_tot,
        "rejected_exterior": rej_ext_tot,
        "ab_noise_sigma_rel_pct": round(ab_stats["sigma_rel_pct"], 3),
        "meanY_by_bounce": {str(k): round(float(cum_y_avg[k - 1]), 6) for k in (1, 4, 8, 12, 16) if k <= bounces},
        "conv_12_to_16_pct": round(conv_12_16, 4) if conv_12_16 is not None else None,
        "superposition_max_err": superpos_max_err,
        "proxy_standalone": {
            "n_rays": proxy_agg["n_rays"],
            "accuracy_pct": round(p_acc * 100.0, 2),
            "missed_block_rate_pct": round(p_miss * 100.0, 2),
            "false_block_rate_pct": round(p_false * 100.0, 2),
            "endpoint_false_pct_of_visible": 100 * proxy_agg["endpoint_false"] / max(proxy_agg["exact_vis_cnt"], 1),
            "lost_visible_energy_pct": 100 * proxy_agg["lost_energy"] / max(proxy_agg["visible_energy"], 1e-12),
            "mean_candidates": proxy_agg["candidate_tests"] / p_tot,
            "receiver_disconnect_pct": 100 * float(disconnected.mean()),
            "lit_disconnected": int((disconnected & illuminated).sum()),
            "proxy_only_disconnects": int((disconnected & b3_pack["vis_exact"][:, -n_queries:].any(-1).ravel()).sum()),
            "row_cap_pct": 100 * float(((b3_pack["mass"] * b3_pack["vis_proxy"]).sum(-1) > .96).mean()),
        },
        "world_signatures": world_sigs,
        "world_families": world_fams,
    }
    pending = out_dir / f"{split}_meta.tmp"
    pending.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(out_dir / f"{split}_meta.json")
    return meta


@torch.no_grad()
def _append_n2_vpl_vis_samples(
    scene: LabObbScene,
    voxel_proxy: CoarseVoxelProxy,
    vpls: Dict[str, torch.Tensor],
    q_pos: torch.Tensor,
    q_nrm: torch.Tensor,
    q_ids: torch.Tensor,
    out_x: List[np.ndarray],
    out_y: List[np.ndarray],
    out_w: List[np.ndarray],
    k_checks: int = 16,
    eps: float = 1e-4,
) -> None:
    """Builds per-(query, VPL) visibility features for N2 ablation:
    given K=16 checked cluster representatives (using mobile proxy!), predict exact visibility of all N=144 VPLs."""
    q_cnt = q_pos.shape[0]
    y_pos = vpls["pos"]
    y_nrm = vpls["normal"]
    b_unit = vpls["B_unit"]
    area = vpls["area"]
    n_vpl = y_pos.shape[0]
    cid, rep_idx = cluster_vpls_deterministic(y_pos, y_nrm, min(k_checks, n_vpl))
    k_act = rep_idx.shape[0]

    # Proxy visibility for the K checked representatives
    y_rep = y_pos[rep_idx]
    n_rep = y_nrm[rep_idx]
    rep_vis = voxel_proxy.segment_visible(
        q_pos[:, None, :].expand(q_cnt, k_act, 3).reshape(-1, 3),
        y_rep[None, :, :].expand(q_cnt, k_act, 3).reshape(-1, 3),
        origin_normals=q_nrm[:, None, :].expand(q_cnt, k_act, 3).reshape(-1, 3),
        target_normals=n_rep[None, :, :].expand(q_cnt, k_act, 3).reshape(-1, 3),
        origin_ids=q_ids.repeat_interleave(k_act),
        target_ids=vpls["obj_id"][rep_idx].repeat(q_cnt),
    ).view(q_cnt, k_act).to(torch.float64)  # [Q, K]

    # Exact visibility target for all [Q, N] pairs (offline supervision only!)
    y_exact = exact_segments(
        scene, q_pos.repeat_interleave(n_vpl, 0), y_pos.repeat(q_cnt, 1),
        q_nrm.repeat_interleave(n_vpl, 0), y_nrm.repeat(q_cnt, 1), eps,
    ).view(q_cnt, n_vpl).float()

    # Compute cheap pairwise features [Q, N, 10]:
    # [cluster_rep_vis, knn3_rep_vis, mean_rep_vis, dist_to_rep, nrm_dot_rep, log1p(r), a_cos, b_cos, dir_y, is_rep]
    diff = y_pos[None, :, :] - q_pos[:, None, :]
    r2 = (diff * diff).sum(dim=-1)
    r = r2.clamp_min(1e-8).sqrt()
    w_dir = diff / r[:, :, None]
    a_cos = (q_nrm[:, None, :] * w_dir).sum(dim=-1).clamp_min(0.0)
    b_cos = (y_nrm[None, :, :] * (-w_dir)).sum(dim=-1).clamp_min(0.0)
    h_kern = 1.0 / (math.pi * (r2 + area[None, :] / math.pi))
    energy_w = (b_unit.mean(dim=-1)[None, :] * h_kern * a_cos * b_cos)  # [Q, N]

    # Distance from each VPL to all K representatives [N, K]
    d_vk = torch.cdist(y_pos, y_rep, p=2.0)  # [N, K]
    knn_w = torch.softmax(-d_vk * 1.5, dim=-1)  # [N, K]
    knn_vis = rep_vis @ knn_w.T  # [Q, N]
    cl_vis = rep_vis[:, cid]     # [Q, N]
    mean_vis = rep_vis.mean(dim=-1, keepdim=True).expand(q_cnt, n_vpl)
    d_to_rep = (y_pos - y_rep[cid]).norm(dim=-1)[None, :].expand(q_cnt, n_vpl)
    nd_rep = (y_nrm * n_rep[cid]).sum(dim=-1)[None, :].expand(q_cnt, n_vpl)
    is_rep = torch.zeros((n_vpl,), device=q_pos.device, dtype=torch.float64)
    is_rep[rep_idx] = 1.0

    # Keep only active mutually-facing pairs (a_cos > 0 & b_cos > 0) so N2 focuses on energy-bearing VPLs!
    active = (a_cos > 1e-4) & (b_cos > 1e-4) & (r > 0.02)
    if not active.any():
        return
    feats = torch.stack([
        cl_vis,
        knn_vis,
        mean_vis,
        torch.log1p(d_to_rep),
        nd_rep,
        torch.log1p(r),
        a_cos,
        b_cos,
        w_dir[..., 1],
        is_rep[None, :].expand(q_cnt, n_vpl),
    ], dim=-1)  # [Q, N, 10]

    # Subsample up to 1024 active pairs per state-light to keep compact
    ai = torch.nonzero(active.reshape(-1), as_tuple=False).squeeze(-1)
    if ai.numel() > 1024:
        ai = ai[torch.arange(1024, device=ai.device) * ai.numel() // 1024]
    out_x.append(feats.reshape(-1, 10)[ai].cpu().numpy().astype(np.float32))
    out_y.append(y_exact.reshape(-1)[ai].cpu().numpy().astype(np.float32))
    out_w.append(energy_w.reshape(-1)[ai].cpu().numpy().astype(np.float32))


# ---------------------------------------------------------------------------
# 5. Manual §8.3 3-Part Input Sufficiency Audit + NN Feature Collision Audit
# ---------------------------------------------------------------------------
def _make_canonical_room_v1(door_u: float, extra_objs: Sequence[Dict] = (), actor_albedo: Optional[Tuple[float, float, float]] = None) -> Dict:
    red = (0.72, 0.08, 0.06)
    green = (0.08, 0.65, 0.10)
    gray = (0.60, 0.60, 0.60)
    objs = [
        _make_obb(10, "floor", "floor", (-4.0, -0.2, -4.15), (6.55, 0.0, 4.15), (0.50, 0.50, 0.50)),
        _make_obb(11, "ceil", "ceiling", (-0.075, 3.2, -4.15), (6.55, 3.35, 4.15), gray),
        _make_obb(12, "back", "wall", (6.4, 0.0, -4.15), (6.55, 3.2, 4.15), gray),
        _make_obb(13, "neg_z", "wall", (-0.075, 0.0, -4.15), (6.4, 3.2, -4.0), red),
        _make_obb(14, "pos_z", "wall", (-0.075, 0.0, 4.0), (6.4, 3.2, 4.15), green),
        _make_obb(15, "dw_neg", "wall", (-0.075, 0.0, -4.0), (0.075, 2.4, -0.8), gray),
        _make_obb(16, "lintel", "wall", (-0.075, 2.4, -4.0), (0.075, 3.2, 4.0), gray),
        _make_obb(17, "p_out", "wall", (-0.075, 0.0, 0.8), (-0.04, 2.4, 2.4), gray),
        _make_obb(18, "p_in", "wall", (0.04, 0.0, 0.8), (0.075, 2.4, 2.4), gray),
        _make_obb(19, "dw_pos", "wall", (-0.075, 0.0, 2.4), (0.075, 2.4, 4.0), gray),
        _make_obb_cs(20, "door", "door", (0.0, 1.2, 1.6 * door_u), (0.08, 2.4, 1.6), (0.32, 0.32, 0.32)),
    ]
    objs.extend(extra_objs)
    if actor_albedo is not None:
        objs.append(_make_obb_cs(24, "actor_torso", "actor_torso", (1.0, 0.70, 0.0), (0.40, 1.40, 0.56), actor_albedo))
        objs.append(_make_obb_cs(25, "actor_head", "actor_head", (1.0, 1.60, 0.0), (0.36, 0.40, 0.36), gray))
    lights = [_make_point_light("L0", (-1.6, 1.6, 0.0), (24.0, 24.0, 24.0))]
    return {"objects": objs, "lights": lights}


@torch.no_grad()
def run_input_sufficiency_audit(
    audit_source: Path,
    device: torch.device,
    voxel_dims: Tuple[int, int, int] = (32, 16, 32),
) -> Dict:
    """Executes all 4 Manual §8.3 checks. `audit_source` may be a directory containing dryrun_data.npz/val_data.npz or a direct .npz file."""
    results: Dict = {}

    # --- Check 1: Fixed Cout (off-screen door open vs closed) ---
    st_closed = _make_canonical_room_v1(0.0)
    st_open = _make_canonical_room_v1(1.0)
    sc_cl, sc_op = LabObbScene(st_closed, device), LabObbScene(st_open, device)
    vp_cl, vp_op = CoarseVoxelProxy(st_closed, device, voxel_dims), CoarseVoxelProxy(st_open, device, voxel_dims)

    q_po = torch.tensor([[1.6, 1.2, 4.0], [1.6, 0.0, 2.4]], device=device, dtype=torch.float64)
    n_po = torch.tensor([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], device=device, dtype=torch.float64)
    id_po = torch.tensor([14, 10], device=device, dtype=torch.int64)

    # Verify screen-visible D is identical (=0) while light-side RSM features ARE distinct!
    d_cl = sc_cl.eval_direct(q_po, n_po, exclude_obj_id=id_po)
    d_op = sc_op.eval_direct(q_po, n_po, exclude_obj_id=id_po)
    vpls_cl = acquire_light_vpls(sc_cl, st_closed["lights"][0], 144, rsm_res=32, rng_seed=42)
    vpls_op = acquire_light_vpls(sc_op, st_open["lights"][0], 144, rsm_res=32, rng_seed=42)
    f_cl_ex, h0_cl_ex, _ = extract_per_light_features(sc_cl, st_closed["lights"][0], vpls_cl, q_po, n_po, id_po, 16, "exact")
    f_op_ex, h0_op_ex, _ = extract_per_light_features(sc_op, st_open["lights"][0], vpls_op, q_po, n_po, id_po, 16, "exact")
    f_cl_px, h0_cl_px, _ = extract_per_light_features(sc_cl, st_closed["lights"][0], vpls_cl, q_po, n_po, id_po, 16, "proxy", vp_cl)
    f_op_px, h0_op_px, _ = extract_per_light_features(sc_op, st_open["lights"][0], vpls_op, q_po, n_po, id_po, 16, "proxy", vp_op)

    results["check1_offscreen_Cout"] = {
        "direct_Po_Ps_closed_max": float(d_cl.abs().max().item()),
        "direct_Po_Ps_open_max": float(d_op.abs().max().item()),
        "feat_l2_diff_exact": float((f_op_ex - f_cl_ex).norm().item()),
        "feat_l2_diff_proxy": float((f_op_px - f_cl_px).norm().item()),
        "H0_Po_closed_exact": [round(v, 6) for v in h0_cl_ex[0].cpu().tolist()],
        "H0_Po_open_exact": [round(v, 6) for v in h0_op_ex[0].cpu().tolist()],
        "H0_Po_closed_proxy": [round(v, 6) for v in h0_cl_px[0].cpu().tolist()],
        "H0_Po_open_proxy": [round(v, 6) for v in h0_op_px[0].cpu().tolist()],
        "PASS": bool(max(d_cl.abs().max(), d_op.abs().max()) < 1e-9
                     and (f_op_ex - f_cl_ex).norm().item() > 1e-4 and (f_op_px - f_cl_px).norm().item() > 1e-4),
    }

    # --- Check 2: Fixed light + lit floor, moving thin 8cm baffle between lit floor and receiver ---
    baf_out = _make_obb_cs(22, "baffle", "panel", (2.8, 1.1, -2.55), (0.08, 2.2, 2.4), (0.35, 0.35, 0.35))
    baf_in = _make_obb_cs(22, "baffle", "panel", (2.8, 1.1, 0.0), (0.08, 2.2, 2.4), (0.35, 0.35, 0.35))
    st_bo = _make_canonical_room_v1(1.0, [baf_out])
    st_bi = _make_canonical_room_v1(1.0, [baf_in])
    sc_bo, sc_bi = LabObbScene(st_bo, device), LabObbScene(st_bi, device)
    vp_bo, vp_bi = CoarseVoxelProxy(st_bo, device, voxel_dims), CoarseVoxelProxy(st_bi, device, voxel_dims)

    q_rcv = torch.tensor([[6.4, 1.0, 0.0]], device=device, dtype=torch.float64)
    n_rcv = torch.tensor([[-1.0, 0.0, 0.0]], device=device, dtype=torch.float64)
    id_rcv = torch.tensor([12], device=device)
    # Isolate ONLY the second segment. Resampling the whole RSM here would
    # change the emitter distribution and could let a broken K=0 method pass.
    patch = torch.tensor([[1.3 + .2*i, 0., -.3 + .2*j] for i in range(4) for j in range(4)],
                         dtype=torch.float64, device=device)
    up = -n_rcv.roll(1, -1).expand_as(patch)
    floor_ids = torch.full((16,), 10, device=device)

    def lit_patch(scene):
        unit = _eval_direct_per_light_unit(scene, patch, up, exclude_obj_id=floor_ids)
        area = torch.full((16,), .04, device=device, dtype=torch.float64)
        return {"pos": patch, "normal": up, "obj_id": floor_ids, "area": area,
                "B_unit": scene.albedos[0] * area[:, None] * unit}

    vpls_bo, vpls_bi = lit_patch(sc_bo), lit_patch(sc_bi)

    f_bo_k0, h0_bo_k0, _ = extract_per_light_features(sc_bo, st_bo["lights"][0], vpls_bo, q_rcv, n_rcv, id_rcv, 0, "exact")
    f_bi_k0, h0_bi_k0, _ = extract_per_light_features(sc_bi, st_bi["lights"][0], vpls_bi, q_rcv, n_rcv, id_rcv, 0, "exact")
    f_bo_ex, h0_bo_ex, _ = extract_per_light_features(sc_bo, st_bo["lights"][0], vpls_bo, q_rcv, n_rcv, id_rcv, 16, "exact")
    f_bi_ex, h0_bi_ex, _ = extract_per_light_features(sc_bi, st_bi["lights"][0], vpls_bi, q_rcv, n_rcv, id_rcv, 16, "exact")
    f_bo_px, h0_bo_px, _ = extract_per_light_features(sc_bo, st_bo["lights"][0], vpls_bo, q_rcv, n_rcv, id_rcv, 16, "proxy", vp_bo)
    f_bi_px, h0_bi_px, _ = extract_per_light_features(sc_bi, st_bi["lights"][0], vpls_bi, q_rcv, n_rcv, id_rcv, 16, "proxy", vp_bi)

    results["check2_thin_baffle_visibility"] = {
        "H0_diff_K0_no_vis": float((h0_bo_k0 - h0_bi_k0).norm().item()),
        "H0_diff_E2_exact_K16": float((h0_bo_ex - h0_bi_ex).norm().item()),
        "H0_diff_E4_proxy_K16": float((h0_bo_px - h0_bi_px).norm().item()),
        "vis_rate_out_exact": round(float(f_bo_ex[0, 31].item()), 4),
        "vis_rate_in_exact": round(float(f_bi_ex[0, 31].item()), 4),
        "vis_rate_out_proxy": round(float(f_bo_px[0, 31].item()), 4),
        "vis_rate_in_proxy": round(float(f_bi_px[0, 31].item()), 4),
        "PASS": bool(torch.equal(vpls_bo["B_unit"], vpls_bi["B_unit"])
                     and torch.equal(h0_bo_k0, h0_bi_k0) and h0_bo_k0.min() > 1e-7
                     and torch.equal(h0_bo_ex, h0_bo_k0) and torch.equal(h0_bo_px, h0_bo_k0)
                     and h0_bi_ex.max() == 0 and h0_bi_px.max() == 0),
    }

    # --- Check 3: Equiluminant chromatic swap (red actor vs equiluminant gray actor at Pa) ---
    st_red = _make_canonical_room_v1(1.0, actor_albedo=(0.72, 0.08, 0.06))
    gray = float(LUMA_WEIGHTS @ np.array([0.72, 0.08, 0.06]))
    st_gry = _make_canonical_room_v1(1.0, actor_albedo=(gray, gray, gray))
    sc_r, sc_g = LabObbScene(st_red, device), LabObbScene(st_gry, device)
    vp_r, vp_g = CoarseVoxelProxy(st_red, device, voxel_dims), CoarseVoxelProxy(st_gry, device, voxel_dims)

    q_pa = torch.tensor([[0.45, 0.0, 0.0]], device=device, dtype=torch.float64)
    n_pa = torch.tensor([[0.0, 1.0, 0.0]], device=device, dtype=torch.float64)
    id_pa = torch.tensor([10], device=device, dtype=torch.int64)
    vpls_r = acquire_light_vpls(sc_r, st_red["lights"][0], 144, rsm_res=32, rng_seed=42)
    # Keep the red proposal and inverse PDF. Re-sampling from the mean RGB of
    # an equal-Y gray could change the selected texels as well as the color.
    vpls_g = dict(vpls_r)
    actor = vpls_r["obj_id"] == 24
    vpls_g["B_unit"] = vpls_r["B_unit"].clone()
    vpls_g["B_unit"][actor] *= gray / vpls_r["albedo"][actor]
    _, h0_r, _ = extract_per_light_features(sc_r, st_red["lights"][0], vpls_r, q_pa, n_pa, id_pa, 16, "proxy", vp_r)
    _, h0_g, _ = extract_per_light_features(sc_g, st_gry["lights"][0], vpls_g, q_pa, n_pa, id_pa, 16, "proxy", vp_g)
    r_rgb = h0_r[0].cpu().numpy()
    g_rgb = h0_g[0].cpu().numpy()
    chroma_diff = float(np.linalg.norm((r_rgb - g_rgb)))
    r_minus_g_channel = float((r_rgb[0] - r_rgb[1]) - (g_rgb[0] - g_rgb[1]))
    results["check3_equiluminant_chroma"] = {
        "H0_Pa_red": [round(float(v), 6) for v in r_rgb],
        "H0_Pa_gray": [round(float(v), 6) for v in g_rgb],
        "chroma_l2_diff": round(chroma_diff, 6),
        "R_minus_G_shift": round(r_minus_g_channel, 6),
        "PASS": bool(chroma_diff > 1e-4 and r_minus_g_channel > 1e-4 and g_rgb.min() > 0
                     and abs((r_rgb - g_rgb) @ LUMA_WEIGHTS) < 1e-10),
    }

    # --- Check 4: Nearest-Neighbor Feature Collision Audit on dryrun or val E4 (proxy) ---
    if audit_source.is_file():
        npz_path = audit_source
    elif (audit_source / "dryrun_data.npz").exists():
        npz_path = audit_source / "dryrun_data.npz"
    else:
        npz_path = audit_source / "val_data.npz"
    with np.load(npz_path) as d_npz:
        feats = d_npz["feat_E4"].astype(np.float64)
        t_ref = 0.5 * (d_npz["l_T_A"].astype(np.float64) + d_npz["l_T_B"].astype(np.float64))
        w_ids = d_npz["l_world_idx"]
        s_ids = d_npz["l_state_idx"]
    results["check4_nn_feature_collision"] = _feature_collisions(feats, t_ref, w_ids, s_ids, device)
    return results


def _feature_collisions(feats, t_ref, w_ids, s_ids, device):
    mu = feats.mean(axis=0)
    sd = np.maximum(feats.std(axis=0), 1e-4)
    z = (feats - mu) / sd
    # Limit to up to 3,000 rows for exact O(M^2) NN search on GPU
    m = min(z.shape[0], 3000)
    zt = torch.from_numpy(z[:m]).to(device=device, dtype=torch.float64)
    # Direct differences keep duplicate rows at *exactly* zero. The default
    # ||x||² + ||y||² - 2 x·y shortcut can change which ties enter the decile.
    dist_mat = torch.cdist(zt, zt, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    # Exclude exact same (world, state) so we audit true cross-state / cross-world collisions
    ws_key = torch.from_numpy((w_ids[:m] * 16 + s_ids[:m]).astype(np.int64)).to(device=device)
    same_ws = ws_key[:, None] == ws_key[None, :]
    if not m or same_ws.all():
        raise ValueError("Feature collision audit needs at least two distinct world/state groups")
    dist_mat.masked_fill_(same_ws, torch.inf)
    nn_dist, nn_idx = dist_mat.min(dim=-1)
    nn_d = nn_dist.cpu().numpy()
    nn_i = nn_idx.cpu().numpy()

    # Among closest 10% cross-state/cross-world feature neighbors, find top-10 distinct unordered pairs
    close_thresh = float(np.percentile(nn_d, 10))
    close_rows = np.flatnonzero(nn_d <= close_thresh)
    ref_diffs = np.linalg.norm(t_ref[close_rows] - t_ref[nn_i[close_rows]], axis=-1)
    order = np.argsort(-ref_diffs)
    top10 = []
    seen_pairs = set()
    for k in order:
        r0 = int(close_rows[k])
        r1 = int(nn_i[r0])
        pkey = (min(r0, r1), max(r0, r1))
        if pkey in seen_pairs:
            continue
        seen_pairs.add(pkey)
        top10.append({
            "row_a": r0,
            "row_b": r1,
            "world_a": int(w_ids[r0]),
            "world_b": int(w_ids[r1]),
            "state_a": int(s_ids[r0]),
            "state_b": int(s_ids[r1]),
            "feat_z_dist": round(float(nn_d[r0]), 4),
            "ref_T_l2_diff": round(float(ref_diffs[k]), 6),
            "H0_a": round(float(np.linalg.norm(feats[r0, 0:3])), 6),
            "H0_b": round(float(np.linalg.norm(feats[r1, 0:3])), 6),
            "ref_norm_a": round(float(np.linalg.norm(t_ref[r0])), 6),
            "ref_norm_b": round(float(np.linalg.norm(t_ref[r1])), 6),
        })
        if len(top10) >= 10:
            break

    ref_rms = float(np.sqrt(np.mean(t_ref[:m] ** 2)))
    close_rms_diff = float(np.sqrt(np.mean((t_ref[close_rows] - t_ref[nn_i[close_rows]]) ** 2)))
    return {
        "n_evaluated": m,
        "n_close_rows_including_ties": len(close_rows),
        "close_10pct_feat_dist_thresh": round(close_thresh, 4),
        "global_ref_T_rms": round(ref_rms, 6),
        "close_pair_ref_rms_diff": round(close_rms_diff, 6),
        "collision_ratio_rms": round(close_rms_diff / max(ref_rms, 1e-12), 4),
        "top10_worst_collisions": top10,
    }
