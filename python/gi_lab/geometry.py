"""Vectorized FP64 OBB ray intersection and calibrated direct illumination (Manual Sections 4.1 & 4.4)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch


class LabObbScene:
    """FP64 OBB scene constructed strictly from a C++ exported state.json."""

    def __init__(self, state: Dict, device: torch.device):
        self.device = device
        self.dtype = torch.float64
        objs = state["objects"]
        self.n_obj = len(objs)

        centers = []
        half_sizes = []
        yaws_rad = []
        albedos = []
        ids = []
        for o in objs:
            centers.append(o["center"])
            half_sizes.append([0.5 * float(s) for s in o["size"]])
            yaws_rad.append(math.radians(float(o["yawDeg"])))
            albedos.append(o["albedo"])
            ids.append(int(o["id"]))

        self.centers = torch.tensor(centers, device=device, dtype=self.dtype)         # [M, 3]
        self.half_sizes = torch.tensor(half_sizes, device=device, dtype=self.dtype)   # [M, 3]
        self.yaws_rad = torch.tensor(yaws_rad, device=device, dtype=self.dtype)       # [M]
        self.cos_neg = torch.cos(-self.yaws_rad)                                      # [M]
        self.sin_neg = torch.sin(-self.yaws_rad)                                      # [M]
        self.cos_pos = torch.cos(self.yaws_rad)                                       # [M]
        self.sin_pos = torch.sin(self.yaws_rad)                                       # [M]
        self.albedos = torch.tensor(albedos, device=device, dtype=self.dtype)         # [M, 3]
        self.ids = torch.tensor(ids, device=device, dtype=torch.int64)                # [M]
        self.id_to_albedo = {int(o["id"]): [float(c) for c in o["albedo"]] for o in objs}
        self.axes = torch.eye(3, device=device, dtype=self.dtype)

        self.lights: List[Dict] = list(state.get("lights", []))

    def _slabs(self, o_world: torch.Tensor, d_world: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tests rays (o_world [R,3], d_world [R,3] unit) against all M OBBs.
        Returns (t_enter [R,M], t_exit [R,M], hit_axis [R,M], d_loc [R,M,3], valid [R,M])."""
        rel = o_world[:, None, :] - self.centers[None, :, :]  # [R, M, 3]
        cn = self.cos_neg[None, :]
        sn = self.sin_neg[None, :]

        ox = cn * rel[..., 0] + sn * rel[..., 2]
        oy = rel[..., 1]
        oz = -sn * rel[..., 0] + cn * rel[..., 2]
        o_loc = torch.stack([ox, oy, oz], dim=-1)  # [R, M, 3]

        dx = cn * d_world[:, None, 0] + sn * d_world[:, None, 2]
        dy = d_world[:, None, 1].expand_as(dx)
        dz = -sn * d_world[:, None, 0] + cn * d_world[:, None, 2]
        d_loc = torch.stack([dx, dy, dz], dim=-1)  # [R, M, 3]

        lo = -self.half_sizes[None, :, :]
        hi =  self.half_sizes[None, :, :]

        parallel = d_loc.abs() < 1e-14
        safe_d = torch.where(parallel, torch.ones_like(d_loc), d_loc)
        inv_d = safe_d.reciprocal()
        t0 = (lo - o_loc) * inv_d
        t1 = (hi - o_loc) * inv_d
        t_min_axis = torch.where(parallel, torch.full_like(t0, -1e20), torch.minimum(t0, t1))
        t_max_axis = torch.where(parallel, torch.full_like(t1,  1e20), torch.maximum(t0, t1))

        t_enter, hit_axis = t_min_axis.max(dim=-1)  # [R, M]
        t_exit = t_max_axis.amin(dim=-1)            # [R, M]
        outside_par = (parallel & ((o_loc < lo) | (o_loc > hi))).any(dim=-1)
        # Reject zero-measure 1D corner/edge kisses consistently with C++ FP64 slabs
        valid = (~outside_par) & (t_enter < (t_exit - 1e-12)) & (t_exit > 0.0)
        return t_enter, t_exit, hit_axis, d_loc, valid

    @torch.no_grad()
    def first_hit(self, o_world: torch.Tensor, d_world: torch.Tensor,
                  t_max: Optional[torch.Tensor] = None,
                  exclude_obj_id: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Closest outward surface intersection (t_enter > 0 and t_enter <= t_max).
        Returns (hit [R], t [R], p [R,3], n_world [R,3], albedo [R,3], obj_id [R])."""
        t_enter, _, hit_axis, d_loc, valid = self._slabs(o_world, d_world)
        valid = valid & (t_enter > 0.0)
        if t_max is not None:
            valid = valid & (t_enter <= t_max[:, None])
        if exclude_obj_id is not None:
            valid = valid & (self.ids[None, :] != exclude_obj_id[:, None])

        best_t, idx = torch.where(valid, t_enter, torch.full_like(t_enter, 1e20)).min(dim=-1)
        hit = best_t < 1e19

        axis = hit_axis.gather(1, idx[:, None])[:, 0]  # [R]
        d_loc_hit = d_loc[torch.arange(o_world.shape[0], device=self.device), idx, :]  # [R, 3]
        sgn = torch.sign(d_loc_hit)
        sgn = torch.where(sgn == 0.0, torch.ones_like(sgn), sgn)
        n_loc = -self.axes[axis] * sgn  # [R, 3]

        # Rotate local normal back to world via Ry(+yaw): (c*x + s*z, y, -s*x + c*z)
        cp = self.cos_pos[idx]
        sp = self.sin_pos[idx]
        n_world = torch.stack([
            cp * n_loc[:, 0] + sp * n_loc[:, 2],
            n_loc[:, 1],
            -sp * n_loc[:, 0] + cp * n_loc[:, 2],
        ], dim=-1)

        p = o_world + d_world * torch.where(hit, best_t, torch.zeros_like(best_t))[:, None]
        rho = self.albedos[idx]
        obj_id = torch.where(hit, self.ids[idx], torch.zeros_like(idx))
        return hit, best_t, p, n_world, rho, obj_id

    @torch.no_grad()
    def segment_visible(self, o_world: torch.Tensor, target: torch.Tensor,
                        eps: float = 1e-5, exclude_obj_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact Manual Section 4.4 finite-segment visibility (tExit > 0 & tEnter < dSeg - eps; NO tEnter floor!)."""
        seg = target[None, :] - o_world
        d_seg = seg.norm(dim=-1).clamp_min(1e-14)
        d_unit = seg / d_seg[:, None]
        t_enter, _, _, _, valid = self._slabs(o_world, d_unit)
        occ = valid & (t_enter < (d_seg[:, None] - eps))
        if exclude_obj_id is not None:
            occ = occ & (self.ids[None, :] != exclude_obj_id[:, None])
        return ~occ.any(dim=-1)  # [R] bool

    @torch.no_grad()
    def segment_blocker(self, o_world: torch.Tensor, target: torch.Tensor,
                        eps: float = 1e-5, exclude_obj_id: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (occluded [R] bool, closest_blocker_id [R] int64, closest_hit_t [R] float64) for diagnostic tracing."""
        seg = target[None, :] - o_world
        d_seg = seg.norm(dim=-1).clamp_min(1e-14)
        d_unit = seg / d_seg[:, None]
        t_enter, _, _, _, valid = self._slabs(o_world, d_unit)
        occ = valid & (t_enter < (d_seg[:, None] - eps))
        if exclude_obj_id is not None:
            occ = occ & (self.ids[None, :] != exclude_obj_id[:, None])
        t_pos = torch.where(occ, torch.clamp(t_enter, min=0.0), torch.full_like(t_enter, 1e20))
        best_t, idx = t_pos.min(dim=-1)
        is_occ = best_t < 1e19
        blocker_id = torch.where(is_occ, self.ids[idx], torch.zeros_like(idx))
        hit_t = torch.where(is_occ, best_t, torch.full_like(best_t, -1.0))
        return is_occ, blocker_id, hit_t

    @torch.no_grad()
    def eval_direct(self, p: torch.Tensor, n: torch.Tensor, eps: float = 1e-5,
                    exclude_obj_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact FP64 calibrated Lambert direct radiance D = E_direct / pi (before receiver albedo)."""
        out = torch.zeros_like(p)
        if not self.lights:
            return out
        o_ray = p + eps * n
        for l in self.lights:
            l_pos = torch.tensor(l["position"], device=self.device, dtype=self.dtype)
            l_int = torch.tensor(l["intensityRgb"], device=self.device, dtype=self.dtype)
            soft = float(l["softeningSq"])
            v = l_pos[None, :] - p
            d2 = (v * v).sum(dim=-1, keepdim=True)
            d = d2.sqrt().clamp_min(1e-14)
            l_dir = v / d
            cos_theta = (n * l_dir).sum(dim=-1, keepdim=True).clamp_min(0.0)

            if l["type"] == "spot":
                l_axis = torch.tensor(l["axis"], device=self.device, dtype=self.dtype)
                cos_spot = (-l_dir * l_axis[None, :]).sum(dim=-1, keepdim=True)
                ic = float(l["innerCos"])
                oc = float(l["outerCos"])
                t = ((cos_spot - oc) / max(ic - oc, 1e-12)).clamp(0.0, 1.0)
                spot_f = t * t * (3.0 - 2.0 * t)
            else:
                spot_f = 1.0

            vis = self.segment_visible(o_ray, l_pos, eps=eps, exclude_obj_id=exclude_obj_id)[:, None].to(self.dtype)
            denom = math.pi * (d2 + soft)
            out = out + l_int[None, :] * (vis * cos_theta * spot_f / denom)
        return out
