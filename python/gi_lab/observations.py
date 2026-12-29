"""M5 Unified Light-Side Observation Layer, Mobile Voxel Proxy & 32-Dim Feature Extractor (Manual §9.2-9.5).

Implements:
  1. Analytical RSM reference (point cubemap or spot frustum, integrated solid angles).
  2. Flux-importance stratified selection of N shared VPL surface samples per light (N=16/64/144),
     with inverse-probability weighting (unbiased RGB flux, not exact per draw).
  3. Two visibility backends:
       - 'exact' : exact FP64 OBB segment visibility (upper-bound diagnostic E0/E2/E3)
       - 'proxy' : voxel candidate masks and quantized local collision boxes, not PT visibility.
  4. Spatial+normal K-cluster representative visibility checking (K = 0, 4, 8, 16, 24, 32, N).
  5. Exact Manual §9.5 32-dim per-light unit-white feature vector (H0..H7 [24d] + 8 scalar descriptors).
"""

from __future__ import annotations

import math
import zlib
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .geometry import LabObbScene


# ---------------------------------------------------------------------------
# 1. Realistic Mobile Coarse 3D Occupancy Voxel Proxy (E4/E5)
# ---------------------------------------------------------------------------
def light_stream_seed(light: Dict) -> int:
    """The same physical light has the same strata across frames, views and list permutations."""
    key = str(light["id"])
    if not key:
        raise ValueError("A stable light ID is required")
    return zlib.crc32(key.encode("utf-8"))


def stratum_jitter(seed: int, count: int) -> np.ndarray:
    """Index-addressable PCG RXS-M-XS; same top 24 bits on CPU, Vulkan and Metal."""
    x = np.arange(count, dtype=np.uint32) + np.uint32(seed & 0xffffffff)
    x = x * np.uint32(747796405) + np.uint32(2891336453)
    x = (x ^ (x >> ((x >> 28) + 4))) * np.uint32(277803737)
    return (((x >> 22) ^ x) >> 8).astype(np.float64) / 16777216.0


def exact_segments(scene, origins, targets, n0, n1, eps=1e-4):
    """Offline labels only. Do not skip an adjacent blocker containing the offset origin."""
    o = origins + eps * n0
    seg = targets + eps * n1 - o
    dist = seg.norm(dim=1).clamp_min(1e-12)
    vis = torch.empty_like(dist, dtype=torch.bool)
    for start in range(0, dist.numel(), 32768):
        r = slice(start, start + 32768)
        enter, _, _, _, valid = scene._slabs(o[r], seg[r] / dist[r, None])
        vis[r] = ~(valid & (enter < dist[r, None] - 1e-6)).any(dim=1)
    return vis


class CoarseVoxelProxy:
    """A cell is a list of possible blockers, never a visibility verdict.

    One 64-bit mask per cell (two uint32s on GPU), one coarse box per proxy primitive.
    Preserve the pose but round each half-size out to 1/8 cell in its local axes.
    This needs a runtime collision proxy; the Lab uses one proxy per box. No PT rays,
    door metadata, per-pixel surface cache or blanket skipping of endpoint cells.
    """

    STEPS = 32

    def __init__(self, state: Dict, device: torch.device, grid_dims: Tuple[int, int, int] = (32, 16, 32)):
        objects = state["objects"]
        if not 1 <= len(objects) <= 64 or len(grid_dims) != 3 or min(grid_dims) < 1:
            raise ValueError("Expected 1..64 collision proxies and positive XYZ grid dimensions")
        self.device = device
        self.dims = torch.tensor(grid_dims, device=device, dtype=torch.int64)
        nx, ny, nz = grid_dims
        self.ids = torch.tensor([o["id"] for o in objects], device=device, dtype=torch.int64)
        self.center = torch.tensor([o["center"] for o in objects], device=device, dtype=torch.float64)
        half = 0.5 * torch.tensor([o["size"] for o in objects], device=device, dtype=torch.float64)
        angle = torch.tensor([math.radians(o["yawDeg"]) for o in objects], device=device, dtype=torch.float64)
        self.c, self.s = angle.cos(), angle.sin()

        def projected(d):
            x, y, z = d.unbind(-1)
            return torch.stack((self.c.abs()*x + self.s.abs()*z, y.expand_as(self.c),
                                self.s.abs()*x + self.c.abs()*z), -1)

        radius = projected(half)
        self.bmin = (self.center - radius).amin(0) - 0.15
        self.bmax = (self.center + radius).amax(0) + 0.15
        self.extent = self.bmax - self.bmin
        self.voxel_size = self.extent / self.dims.to(torch.float64)
        pitch = projected(self.voxel_size) / 8
        self.half = torch.ceil(half / pitch) * pitch
        # A sampled midpoint is at most half a step from a crossing. Include that
        # displacement as well as half a voxel to cover thin diagonal blockers.
        broad = self.half + projected((self.voxel_size + self.extent / self.STEPS) * 0.5)
        axes = [torch.arange(n, device=device, dtype=torch.float64) for n in grid_dims]
        cells = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        xyz = self.bmin + (cells + 0.5) * self.voxel_size
        inside = (self._local(xyz[:, None] - self.center).abs() <= broad).all(-1)
        self.bits = 1 << torch.arange(len(objects), device=device, dtype=torch.int64)
        self.grid = (inside.long() * self.bits).sum(1).view(nx, ny, nz)
        self.steps = (torch.arange(self.STEPS, device=device, dtype=torch.float64) + .5) / self.STEPS

    def _local(self, v):
        x, y, z = v.unbind(-1)
        return torch.stack((self.c*x - self.s*z, y.expand_as(self.c*x), self.s*x + self.c*z), -1)

    @torch.no_grad()
    def segment_visible(
        self,
        origins: torch.Tensor,
        targets: torch.Tensor,
        origin_normals: Optional[torch.Tensor] = None,
        target_normals: Optional[torch.Tensor] = None,
        origin_ids: Optional[torch.Tensor] = None,
        target_ids: Optional[torch.Tensor] = None,
        diagnostics: Optional[Dict] = None,
    ) -> torch.Tensor:
        """Segment against the quantized boxes in visited cells. Only skip an
        endpoint's own convex primitive when travelling into its outer half-space."""
        d = targets - origins
        o = (origins - self.bmin) / self.voxel_size
        samples = o[:, None] + (d / self.voxel_size)[:, None] * self.steps[None, :, None]
        ijk = torch.minimum(samples.long().clamp_min_(0), self.dims - 1)
        mask = self.grid[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        while mask.shape[1] > 1:
            mask = mask[:, ::2] | mask[:, 1::2]
        # Outside the grid, a ray can be longer than the conservative step bound.
        outside = ((origins < self.bmin) | (origins > self.bmax) |
                   (targets < self.bmin) | (targets > self.bmax)).any(-1)
        candidates = ((mask & self.bits) != 0) | outside[:, None]
        for ids, normals, sign in ((origin_ids, origin_normals, 1), (target_ids, target_normals, -1)):
            if ids is not None and normals is not None:
                outward = sign * (normals * d).sum(-1) >= -1e-9
                candidates &= ~(outward[:, None] & (ids[:, None] == self.ids))

        # Vectorized reference; GPU iterates just the set bits. Test in [0,1],
        # not [first occupied + bias, last occupied - bias].
        p = self._local(origins[:, None] - self.center)
        v = self._local(d[:, None])
        parallel = v.abs() < 1e-12
        inv = torch.where(parallel, 1., v).reciprocal()
        a, b = (-self.half - p) * inv, (self.half - p) * inv
        near = torch.where(parallel, -1e20, torch.minimum(a, b)).amax(-1)
        far = torch.where(parallel, 1e20, torch.maximum(a, b)).amin(-1)
        hit = candidates & ~(parallel & (p.abs() > self.half)).any(-1)
        hit &= (far > 0) & (near < 1) & (near < far - 1e-12)
        if diagnostics is not None:
            diagnostics["endpoint_hit"] = (hit & ((near <= 0) | (far >= 1))).any(1)
            diagnostics["candidates"] = candidates.sum(1)
        return ~hit.any(1)


# ---------------------------------------------------------------------------
# 2. General Light-Centric RSM Acquisition & VPL Sampling (Unit-White Light)
# ---------------------------------------------------------------------------
def _rect_solid_angle(u0: torch.Tensor, v0: torch.Tensor, u1: torch.Tensor, v1: torch.Tensor) -> torch.Tensor:
    """Exact analytical solid angle of perspective rectangle [u0, u1] x [v0, v1] on z=1 plane (machine precision)."""
    def _ae(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.atan2(u * v, torch.sqrt(1.0 + u * u + v * v))
    return _ae(u1, v1) - _ae(u0, v1) - _ae(u1, v0) + _ae(u0, v0)


def _cubemap_directions_and_solid_angles(res: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generates exact 6-face cubemap unit ray directions [6*R*R, 3] and exact analytical per-texel solid angles [6*R*R].
    Sum over all 6 faces == 4*pi to machine precision (~1e-15) for any resolution R."""
    step = 2.0 / float(res)
    edges = torch.linspace(-1.0, 1.0, res + 1, device=device, dtype=torch.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    vv, uu = torch.meshgrid(centers, centers, indexing="ij")  # [R, R]
    v0, u0 = torch.meshgrid(edges[:-1], edges[:-1], indexing="ij")
    v1, u1 = torch.meshgrid(edges[1:], edges[1:], indexing="ij")
    d_omega = _rect_solid_angle(u0, v0, u1, v1)  # [R, R]
    ones = torch.ones_like(uu)

    faces = [
        torch.stack([ones, -vv, -uu], dim=-1),   # +X
        torch.stack([-ones, -vv, uu], dim=-1),   # -X
        torch.stack([uu, ones, vv], dim=-1),     # +Y
        torch.stack([uu, -ones, -vv], dim=-1),   # -Y
        torch.stack([uu, -vv, ones], dim=-1),    # +Z
        torch.stack([-uu, -vv, -ones], dim=-1),  # -Z
    ]
    dirs = torch.cat([f.reshape(-1, 3) for f in faces], dim=0)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    omegas = d_omega.reshape(-1).repeat(6)
    return dirs, omegas


def _spot_directions_and_solid_angles(
    axis: torch.Tensor, outer_angle_deg: float, res: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generates perspective frustum directions [R*R, 3] and exact analytical per-texel solid angles [R*R] for a spotlight."""
    half_tan = math.tan(math.radians(min(outer_angle_deg + 2.0, 82.0)))
    edges = torch.linspace(-half_tan, half_tan, res + 1, device=device, dtype=torch.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    vv, uu = torch.meshgrid(centers, centers, indexing="ij")
    v0, u0 = torch.meshgrid(edges[:-1], edges[:-1], indexing="ij")
    v1, u1 = torch.meshgrid(edges[1:], edges[1:], indexing="ij")
    d_omega = _rect_solid_angle(u0, v0, u1, v1)

    up = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=torch.float64) if abs(float(axis[1].item())) > 0.98 else torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float64)
    right = torch.linalg.cross(axis, up)
    right = right / right.norm().clamp_min(1e-12)
    true_up = torch.linalg.cross(right, axis)

    dirs = axis[None, None, :] + uu[:, :, None] * right[None, None, :] + vv[:, :, None] * true_up[None, None, :]
    dirs = dirs.reshape(-1, 3)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    return dirs, d_omega.reshape(-1)


@torch.no_grad()
def acquire_light_vpls(
    scene: LabObbScene,
    light: Dict,
    n_samples: int,
    rsm_res: int = 32,
    rng_seed: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Acquires N flux-importance-sampled VPLs from a light using UNIT-WHITE intensity I=(1,1,1).
    No door-opening or scene-specific privilege is used!
    Returns dict of tensors on scene.device:
      pos [N,3], normal [N,3], albedo [N,3], obj_id [N], B_unit [N,3], area [N], valid_count (int)."""
    device = scene.device
    dtype = scene.dtype
    l_pos = torch.tensor(light["position"], device=device, dtype=dtype)
    soft = float(light["softeningSq"])

    # P0-1 physical guard: if light position lies inside or flush on any solid OBB, NO rays escape (matches FP64 PT!)
    rel_l = l_pos[None, :] - scene.centers
    lx = scene.cos_neg * rel_l[:, 0] + scene.sin_neg * rel_l[:, 2]
    ly = rel_l[:, 1]
    lz = -scene.sin_neg * rel_l[:, 0] + scene.cos_neg * rel_l[:, 2]
    inside_any = (
        (lx.abs() <= scene.half_sizes[:, 0] + 1e-6)
        & (ly.abs() <= scene.half_sizes[:, 1] + 1e-6)
        & (lz.abs() <= scene.half_sizes[:, 2] + 1e-6)
    ).any()
    if bool(inside_any.item()) or n_samples <= 0:
        z3 = torch.zeros((0, 3), device=device, dtype=dtype)
        z1 = torch.zeros((0,), device=device, dtype=dtype)
        zi = torch.zeros((0,), device=device, dtype=torch.int64)
        return {"pos": z3, "normal": z3, "albedo": z3, "obj_id": zi, "B_unit": z3, "area": z1, "valid_count": 0, "total_flux_rgb": torch.zeros(3, device=device, dtype=dtype)}

    if light["type"] == "spot":
        l_axis = torch.tensor(light["axis"], device=device, dtype=dtype)
        l_axis = l_axis / l_axis.norm().clamp_min(1e-12)
        dirs, d_omega = _spot_directions_and_solid_angles(l_axis, float(light["outerAngleDeg"]), rsm_res, device)
    else:
        dirs, d_omega = _cubemap_directions_and_solid_angles(rsm_res, device)

    o_rays = l_pos[None, :].expand(dirs.shape[0], 3)
    hit, t_hit, p_hit, n_hit, rho_hit, id_hit = scene.first_hit(o_rays, dirs)

    # Light-side irradiance D_unit(y, n_y) = cosLight * spotFactor / (pi * (d^2 + softeningSq))
    # Note: first_hit already guarantees unoccluded direct visibility from l_pos!
    d2 = t_hit * t_hit
    cos_light = (n_hit * (-dirs)).sum(dim=-1).clamp_min(0.0)
    if light["type"] == "spot":
        l_axis = torch.tensor(light["axis"], device=device, dtype=dtype)
        cos_spot = (dirs * l_axis[None, :]).sum(dim=-1)
        ic, oc = float(light["innerCos"]), float(light["outerCos"])
        st = ((cos_spot - oc) / max(ic - oc, 1e-12)).clamp(0.0, 1.0)
        spot_f = st * st * (3.0 - 2.0 * st)
    else:
        spot_f = torch.ones_like(cos_light)

    valid = hit & (cos_light > 1e-3) & (spot_f > 1e-4) & (t_hit > 0.05)
    n_valid = int(valid.sum().item())
    if n_valid == 0 or n_samples <= 0:
        z3 = torch.zeros((0, 3), device=device, dtype=dtype)
        z1 = torch.zeros((0,), device=device, dtype=dtype)
        zi = torch.zeros((0,), device=device, dtype=torch.int64)
        return {"pos": z3, "normal": z3, "albedo": z3, "obj_id": zi, "B_unit": z3, "area": z1, "valid_count": 0, "total_flux_rgb": torch.zeros(3, device=device, dtype=dtype)}

    p_v = p_hit[valid]
    n_v = n_hit[valid]
    rho_v = rho_hit[valid]
    id_v = id_hit[valid]
    d2_v = d2[valid]
    cos_v = cos_light[valid]
    dom_v = d_omega[valid]
    sf_v = spot_f[valid]

    # Exact differential surface area represented by texel: A_texel = d^2 * dOmega / max(cosLight, 0.15)
    # Note: B_texel = rho * D_unit * A_texel = rho * (cosLight * sf / (pi * (d^2 + soft))) * (d^2 * dOmega / cosLight)
    # Using exact un-clamped cosLight cancellation in flux avoids grazing blowup, while clamping A_texel for near-field reg!
    area_texel = (d2_v * dom_v) / cos_v.clamp_min(0.15)
    # Exact differential bounced flux per texel (energy conserving):
    # rho * (sf / pi) * (d^2 / (d^2 + soft)) * dOmega
    flux_texel = rho_v * ((sf_v * d2_v * dom_v) / (math.pi * (d2_v + soft)))[:, None]
    total_flux_rgb = flux_texel.sum(dim=0)

    # Flux-importance stratified sampling. Its scalar weights cancel; ranking
    # samples by the resulting mean B would rank floating-point rounding error.
    w_imp = flux_texel.mean(dim=-1).clamp_min(1e-12)
    probs = w_imp / w_imp.sum()
    cdf = torch.cumsum(probs, dim=0)
    cdf[-1] = 1.0

    stream = light_stream_seed(light) if rng_seed is None else rng_seed
    jitter = torch.as_tensor(stratum_jitter(stream, n_samples), device=device)
    strata = (torch.arange(n_samples, device=device, dtype=dtype) + jitter) / float(n_samples)
    sel = torch.searchsorted(cdf, strata).clamp(0, n_valid - 1)

    p_sel = probs[sel]
    inv_np = 1.0 / (float(n_samples) * p_sel)
    b_unit = flux_texel[sel] * inv_np[:, None]
    # Effective patch area represented by sample for near-field regularization (clamped to avoid huge grazing disks)
    area_eff = (area_texel[sel] * inv_np).clamp(1e-3, 1.5)

    return {
        "pos": p_v[sel],
        "normal": n_v[sel],
        "albedo": rho_v[sel],
        "obj_id": id_v[sel],
        "B_unit": b_unit,
        "area": area_eff,
        "valid_count": n_valid,
        "total_flux_rgb": total_flux_rgb,
    }


# ---------------------------------------------------------------------------
# 3. Deterministic K-Cluster Representative Assignment & 32-Dim Features (§9.5)
# ---------------------------------------------------------------------------
@torch.no_grad()
def cluster_vpls_deterministic(pos: torch.Tensor, normal: torch.Tensor, k_clusters: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Farthest-first spatial/normal medoids, ties by stable stratum index.

    Flux is intentionally not an argument. Integer binning of relative geometry
    makes identical/equidistant samples independent of cdist kernel selection.
    """
    n = pos.shape[0]
    if n == 0 or k_clusters <= 0:
        empty = torch.zeros((0,), device=pos.device, dtype=torch.int64)
        return torch.zeros((n,), device=pos.device, dtype=torch.int64), empty
    k_eff = min(k_clusters, n)
    if k_eff == n:
        ar = torch.arange(n, device=pos.device, dtype=torch.int64)
        return ar, ar

    # 1/64 m positions and a 1.5 m normal penalty. Distance arithmetic is
    # exact for these small room-scale integers in FP64.
    feat = torch.cat(((pos - pos[:1]) * 64, normal * 96), -1).round().double()
    seeds = torch.zeros(k_eff, device=pos.device, dtype=torch.long)
    min_d2 = (feat - feat[:1]).square().sum(-1)
    for i in range(1, k_eff):
        idx = min_d2.argmax().view(1)
        seeds[i] = idx[0]
        min_d2 = torch.minimum(min_d2, (feat - feat.index_select(0, idx)).square().sum(-1))
    d2 = (feat[:, None] - feat[seeds]).square().sum(-1)
    cid = d2.argmin(dim=1)
    member = cid[:, None] == torch.arange(k_eff, device=pos.device)
    counts = member.sum(0)
    # Nearest member to each centroid, without a division by count or atomic sums.
    sums = member.double().T @ feat
    dist = (feat[:, None] * counts[None, :, None] - sums).square().sum(-1)
    rep = dist.masked_fill(~member, torch.inf).argmin(dim=0)
    return cid, torch.where(counts > 0, rep, seeds)


@torch.no_grad()
def extract_per_light_features(
    scene: LabObbScene,
    light: Dict,
    vpls: Dict[str, torch.Tensor],
    q_pos: torch.Tensor,
    q_nrm: torch.Tensor,
    q_obj_id: torch.Tensor,
    k_checks: int,
    visibility_mode: str = "exact",
    voxel_proxy: Optional[CoarseVoxelProxy] = None,
    area_reg_scale: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Computes exact Manual §9.5 32-dim per-light unit-white features for Q query points.

    Features [Q, 32]:
      0..23 : H0..H7 (each RGB = 3 dims, unit-white light):
              H0 = sum B_i * h_i * a_i * b_i * v_i          (Gbase unit-white)
              H1 = sum B_i * h_i * a_i * b_i                (unoccluded VPL)
              H2 = sum B_i * h_i * a_i * v_i
              H3 = sum B_i * h_i * b_i * v_i
              H4 = sum B_i * h_i * v_i
              H5 = sum B_i * h_i
              H6 = sum B_i * h_i * a_i * b_i * v_i * min(r_i / 4m, 1)
              H7 = sum B_i
      24..26: world normal xyz (unit)
      27    : log1p(dist_to_light / 1m)
      28    : dot(n_x, dir_to_light)
      29    : valid_candidate_ratio (active facing VPLs / N)
      30    : K_eff / N
      31    : checked_sample_visibility_rate (0 if K == 0 or N == 0)

    Returns (features [Q, 32], gbase_unit [Q, 3], diag_stats dict).
    """
    device = scene.device
    dtype = scene.dtype
    q_cnt = q_pos.shape[0]
    n_vpl = vpls["pos"].shape[0]
    feats = torch.zeros((q_cnt, 32), device=device, dtype=dtype)
    gbase = torch.zeros((q_cnt, 3), device=device, dtype=dtype)

    l_pos = torch.tensor(light["position"], device=device, dtype=dtype)
    to_l = l_pos[None, :] - q_pos
    dist_l = to_l.norm(dim=-1).clamp_min(1e-6)
    dir_l = to_l / dist_l[:, None]

    feats[:, 24:27] = q_nrm
    feats[:, 27] = torch.log1p(dist_l)
    feats[:, 28] = (q_nrm * dir_l).sum(dim=-1)

    diag = {"n_vpl": float(n_vpl), "k_eff": 0.0, "pair_evals": float(q_cnt * n_vpl), "vis_checks": 0.0, "proxy_miss_rate": 0.0, "proxy_false_block_rate": 0.0}
    if n_vpl == 0:
        return feats, gbase, diag

    y_pos = vpls["pos"]       # [N, 3]
    y_nrm = vpls["normal"]    # [N, 3]
    y_id = vpls["obj_id"]     # [N]
    b_unit = vpls["B_unit"]   # [N, 3]
    area = vpls["area"]       # [N]

    # Pairwise geometry [Q, N]
    diff = y_pos[None, :, :] - q_pos[:, None, :]  # [Q, N, 3]
    r2 = (diff * diff).sum(dim=-1)                # [Q, N]
    r = r2.clamp_min(1e-8).sqrt()
    w_dir = diff / r[:, :, None]                  # receiver -> VPL

    a_cos = (q_nrm[:, None, :] * w_dir).sum(dim=-1).clamp_min(0.0)
    b_cos = (y_nrm[None, :, :] * (-w_dir)).sum(dim=-1).clamp_min(0.0)
    # Exclude degenerate zero-distance self-patch
    not_self_near = (r > 0.02)
    facing_mask = (a_cos > 1e-4) & (b_cos > 1e-4) & not_self_near

    # Regularized finite-patch geometric coupling kernel h_i = 1 / [pi * (r^2 + area_reg_scale * A_i / pi)]
    h_kern = torch.where(
        not_self_near,
        1.0 / (math.pi * (r2 + area_reg_scale * (area[None, :] / math.pi))),
        torch.zeros_like(r2),
    )

    # Visibility evaluation Vhat [Q, N]
    k_eff = min(int(k_checks), n_vpl)
    diag["k_eff"] = float(k_eff)
    if k_eff == 0:
        v_hat = torch.ones((q_cnt, n_vpl), device=device, dtype=dtype)
        vis_rate = torch.zeros((q_cnt,), device=device, dtype=dtype)
    else:
        cid, rep_idx = cluster_vpls_deterministic(y_pos, y_nrm, k_eff)
        k_actual = rep_idx.shape[0]
        diag["vis_checks"] = float(q_cnt * k_actual)

        o_q = q_pos[:, None, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)
        t_y = y_pos[rep_idx][None, :, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)
        n_q_exp = q_nrm[:, None, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)
        n_y_exp = y_nrm[rep_idx][None, :, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)

        if visibility_mode == "proxy":
            if voxel_proxy is None:
                raise ValueError("visibility_mode='proxy' requires CoarseVoxelProxy")
            rep_vis = voxel_proxy.segment_visible(
                o_q, t_y, n_q_exp, n_y_exp,
                q_obj_id.repeat_interleave(k_actual), y_id[rep_idx].repeat(q_cnt),
            ).view(q_cnt, k_actual)
        elif visibility_mode == "exact":
            rep_vis = exact_segments(scene, o_q, t_y, n_q_exp, n_y_exp, eps).view(q_cnt, k_actual)
        else:
            raise ValueError(f"Unknown visibility mode {visibility_mode}")

        # Propagate each cluster's checked visibility to all N members
        v_hat = rep_vis[:, cid].to(dtype)  # [Q, N]
        vis_rate = rep_vis.to(dtype).mean(dim=-1)  # [Q]

    # Compute H0..H7 [Q, 3]
    bh = b_unit[None, :, :] * h_kern[:, :, None]             # [Q, N, 3]
    ab = (a_cos * b_cos)[:, :, None]
    av = (a_cos * v_hat)[:, :, None]
    bv = (b_cos * v_hat)[:, :, None]
    abv = (a_cos * b_cos * v_hat)[:, :, None]
    r_w = (r / 4.0).clamp_max(1.0)[:, :, None]

    H0 = (bh * abv).sum(dim=1)
    H1 = (bh * ab).sum(dim=1)
    H2 = (bh * av).sum(dim=1)
    H3 = (bh * bv).sum(dim=1)
    H4 = (bh * v_hat[:, :, None]).sum(dim=1)
    H5 = bh.sum(dim=1)
    H6 = (bh * abv * r_w).sum(dim=1)
    H7 = b_unit.sum(dim=0, keepdim=True).expand(q_cnt, 3)

    feats[:, 0:3]   = H0
    feats[:, 3:6]   = H1
    feats[:, 6:9]   = H2
    feats[:, 9:12]  = H3
    feats[:, 12:15] = H4
    feats[:, 15:18] = H5
    feats[:, 18:21] = H6
    feats[:, 21:24] = H7
    feats[:, 29]    = facing_mask.to(dtype).mean(dim=-1)
    feats[:, 30]    = float(k_eff) / float(n_vpl)
    feats[:, 31]    = vis_rate

    gbase = H0
    return feats, gbase, diag


def run_observation_unit_tests(device: torch.device) -> None:
    """Verifies exact cubemap solid-angle sum == 4*pi and Horvitz-Thompson VPL flux conservation."""
    _, omegas = _cubemap_directions_and_solid_angles(32, device)
    sum_omega = float(omegas.sum().item())
    err_omega = abs(sum_omega - 4.0 * math.pi)
    assert err_omega < 1e-12, f"Cubemap solid angle sum {sum_omega} != 4*pi (err={err_omega})"

    # Flux conservation test on a closed room
    from .worlds import generate_world_split
    w = generate_world_split("dryrun", 1)[0]
    st = w["states"][1]  # open door
    sc = LabObbScene(st, device)
    vpls = acquire_light_vpls(sc, st["lights"][0], n_samples=144, rsm_res=32, rng_seed=7)
    assert vpls["valid_count"] > 0
    flux_tot = vpls["total_flux_rgb"].cpu().numpy()
    flux_vpl = vpls["B_unit"].sum(dim=0).cpu().numpy()
    rel_err = float(np.linalg.norm(flux_vpl - flux_tot) / max(np.linalg.norm(flux_tot), 1e-12))
    assert rel_err < 0.08, f"Horvitz-Thompson VPL flux mismatch: {rel_err:.4f}"

    # Radiometric G1 parity check: verify high-N K=N VPL H0 matches FP64 PT G1 (no factor-of-pi bug!)
    from .reference import trace_indirect_batches
    vpls_hi = acquire_light_vpls(sc, st["lights"][0], n_samples=512, rsm_res=48, rng_seed=19)
    # Place a clean floor query inside the room (transform local (2.2, 0.0, 0.0) by world rigid transform)
    wy = math.radians(float(st["worldYawDeg"]))
    wt = np.asarray(st["worldTrans"], dtype=np.float64)
    p_loc = np.array([2.2, 0.0, 0.0], dtype=np.float64)
    p_w = np.array([math.cos(wy) * p_loc[0] + math.sin(wy) * p_loc[2], 0.0, -math.sin(wy) * p_loc[0] + math.cos(wy) * p_loc[2]], dtype=np.float64) + wt
    n_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    q_p = torch.from_numpy(p_w[None, :].copy()).to(device=device, dtype=torch.float64)
    q_n = torch.from_numpy(n_w[None, :].copy()).to(device=device, dtype=torch.float64)
    q_id = torch.tensor([10], device=device, dtype=torch.int64)
    _, gbase_u, _ = extract_per_light_features(sc, st["lights"][0], vpls_hi, q_p, q_n, q_id, k_checks=512, visibility_mode="exact")
    l_int = np.asarray(st["lights"][0]["intensityRgb"], dtype=np.float64)
    g1_vpl = gbase_u[0].cpu().numpy() * l_int
    # Single-light scene for exact G1 comparison
    st_1l = dict(st)
    st_1l["lights"] = [st["lights"][0]]
    sc_1l = LabObbScene(st_1l, device)
    _, gA, gB = trace_indirect_batches(sc_1l, p_w[None, :], n_w[None, :], np.array([10], dtype=np.int64), bounces=1, spp_per_batch=16384, seeds=(9901, 9902))
    g1_pt = 0.5 * (gA[0, 0] + gB[0, 0])
    g1_rel = float(np.linalg.norm(g1_vpl - g1_pt) / max(np.linalg.norm(g1_pt), 1e-6))
    assert g1_rel < 0.25, f"Radiometric G1 mismatch (pi bug?): vpl={g1_vpl}, pt={g1_pt}, rel={g1_rel:.3f}"
    print(f"[PASS] Observation unit tests | cubemap_4pi_err={err_omega:.2e} | vpl_flux_rel_err={rel_err*100:.2f}% | G1_vpl_vs_PT_rel={g1_rel*100:.2f}%")


@torch.no_grad()
def measure_proxy_vs_exact_visibility(
    scene: LabObbScene,
    voxel_proxy: CoarseVoxelProxy,
    q_pos: torch.Tensor,
    q_nrm: torch.Tensor,
    vpls: Dict[str, torch.Tensor],
    q_ids: torch.Tensor,
    k_checks: int = 16,
    eps: float = 1e-4,
) -> Dict[str, float]:
    """Directly compares CoarseVoxelProxy visibility vs exact FP64 OBB visibility on the same K cluster rays."""
    q_cnt = q_pos.shape[0]
    n_vpl = vpls["pos"].shape[0]
    if q_cnt == 0 or n_vpl == 0 or k_checks <= 0:
        return {}
    _, rep_idx = cluster_vpls_deterministic(vpls["pos"], vpls["normal"], min(k_checks, n_vpl))
    k_actual = rep_idx.shape[0]
    y_p = vpls["pos"][rep_idx]
    y_n = vpls["normal"][rep_idx]

    o_q = q_pos[:, None, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)
    t_y = y_p[None, :, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)
    n_q_exp = q_nrm[:, None, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)
    n_y_exp = y_n[None, :, :].expand(q_cnt, k_actual, 3).reshape(-1, 3)

    exact_vis = exact_segments(scene, o_q, t_y, n_q_exp, n_y_exp, eps)
    diag = {}
    proxy_vis = voxel_proxy.segment_visible(
        o_q, t_y, n_q_exp, n_y_exp,
        q_ids.repeat_interleave(k_actual), vpls["obj_id"][rep_idx].repeat(q_cnt), diag,
    )
    # A representative's unoccluded unit-light potential is the energy at risk.
    seg = t_y - o_q
    d2 = seg.square().sum(-1)
    w = seg / d2.clamp_min(1e-12).sqrt()[:, None]
    cos = (n_q_exp*w).sum(-1).clamp_min(0.) * (-n_y_exp*w).sum(-1).clamp_min(0.)
    energy = (cos * vpls["B_unit"][rep_idx].mean(-1).repeat(q_cnt)
              / (math.pi * d2 + vpls["area"][rep_idx].repeat(q_cnt)))
    energy = torch.where(d2 > 0.02**2, energy, 0.)
    exact_blk = ~exact_vis
    missed_blk = exact_blk & proxy_vis
    false_blk = exact_vis & (~proxy_vis)
    return {
        "n_rays": int(exact_vis.numel()),
        "exact_vis_cnt": int(exact_vis.sum().item()),
        "exact_blk_cnt": int(exact_blk.sum().item()),
        "missed_blk_cnt": int(missed_blk.sum().item()),
        "false_blk_cnt": int(false_blk.sum().item()),
        "endpoint_false": int((false_blk & diag["endpoint_hit"]).sum().item()),
        "visible_energy": float(energy[exact_vis].sum().item()),
        "lost_energy": float(energy[false_blk].sum().item()),
        "candidate_tests": int(diag["candidates"].sum().item()),
    }
