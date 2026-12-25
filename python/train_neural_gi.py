"""GPU Monte Carlo Path Tracer & Hybrid UV2 Lightmap Neural PRT + 3D Volumetric Probe + NPU Conv1x1 TOD Trainer.

Architecture (UE5-Aligned Mobile-First Heterogeneous GPU + NPU):
  1. Static Scene Geometry (UV2 Lightmap Neural PRT):
     - Non-overlapping area-weighted Lightmap UV2 Atlas exported directly from C++ Scene.cpp
       (128x128 for Cornell Box, 256x256 for Sponza Atrium) with 2-texel gutter padding & border dilation.
     - 3x RxR RGBA16F 2D textures (lm0/lm1/lm2 = 12 channels of per-texel Neural PRT) -> ZERO cross-talk!
     - Chart-aware masked surface-space TV + Laplacian smoothness never blurs across wall seams.
  2. Dynamic / Animated Objects (3D Volumetric Probe Fallback):
     - Jointly trained Multi-Scale 64x64 RGBA16F Tri-Plane (tri_xy/xz/yz) sharing the EXACT same decoder.
     - Any pixel with uv2 < 0 (rotating torus, orbiting spheres) seamlessly falls back to 3D Probe!
  3. Shared NPU Inference (default_<scene>_gi.onnx) OR GPU Fallback / Sparse Indirect Infill (FP16 f16vec4):
     - 100% pure Conv2d(1x1) + ReLU + Add Residual MLP (32 -> 64 -> 64 -> 64 -> 3, 42.8 KB, zero Gather!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mnr_format import save_mnrw

TRI_RES = 64

# Exact 1:1 match to MakeBox() in src/scene/Scene.cpp
BOX_NORMALS = (
    (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
)
BOX_TANGENTS = (
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0),
    (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0),
)
BOX_BITANGENTS = (
    (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0),
)


def compute_tod_lighting_torch(hours: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 1:1 vectorized mirror of src/scene/TodLighting.h::ComputeTodLighting()."""
    h = hours.clamp(5.0, 20.0)
    day_frac = (h - 6.0) / 12.0
    phi = day_frac * math.pi
    sin_phi = torch.sin(phi)

    u = day_frac.clamp(0.0, 1.0) * 2.0 - 1.0
    arc_y = 0.46 + 0.54 * torch.cos(u * (math.pi * 0.5))
    raw_dir = torch.stack([-u * 0.68, arc_y, -u * 0.42 + 0.08], dim=-1)
    sun_dir = F.normalize(raw_dir, dim=-1)

    elev = sin_phi.clamp(0.0, 1.0)
    t_mask = (elev / 0.12).clamp(0.0, 1.0)
    sun_mask = t_mask * t_mask * (3.0 - 2.0 * t_mask)

    tint_t = elev.pow(0.55)[:, None]
    horizon_tint = torch.tensor([[1.00, 0.34, 0.10]], device=h.device)
    noon_tint = torch.tensor([[1.00, 0.94, 0.84]], device=h.device)
    sun_tint = horizon_tint * (1.0 - tint_t) + noon_tint * tint_t
    sun_power = sun_mask * (2.65 + (4.20 - 2.65) * elev.pow(0.45))
    sun_rad = sun_tint * sun_power[:, None]

    t_tw = ((sin_phi + 0.28) / 0.42).clamp(0.0, 1.0)
    twilight = t_tw * t_tw * (3.0 - 2.0 * t_tw)
    t_gb = ((sin_phi + 0.16) / 0.18).clamp(0.0, 1.0)
    gb_fade = t_gb * t_gb * (3.0 - 2.0 * t_gb)
    g_dist = (elev - 0.12) / 0.15
    golden_band = torch.exp(-(g_dist * g_dist)) * gb_fade

    night_sky = torch.tensor([[0.014, 0.024, 0.062]], device=h.device)
    day_sky = torch.tensor([[0.20, 0.34, 0.58]], device=h.device)
    golden_sky = torch.tensor([[0.42, 0.20, 0.14]], device=h.device)
    sky_rad = (
        night_sky * (1.0 - twilight[:, None])
        + day_sky * twilight[:, None]
        + golden_sky * (golden_band[:, None] * 0.50)
    )
    return sun_dir, sun_rad, sky_rad


@dataclass
class ChartSpec:
    chart_id: int
    kind: str  # "obb", "cylinder", "sphere"
    prim_idx: int
    face_idx: int
    px0: int
    py0: int
    pw: int
    ph: int
    u0: float
    v0: float
    u1: float
    v1: float


@dataclass
class ObbPrimitive:
    center: Tuple[float, float, float]
    scale: Tuple[float, float, float]
    yaw_deg: float
    albedo: Tuple[float, float, float]
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class CylinderPrimitive:
    center: Tuple[float, float, float]
    radius: float
    height: float
    albedo: Tuple[float, float, float]


@dataclass
class SpherePrimitive:
    center: Tuple[float, float, float]
    radius: float
    albedo: Tuple[float, float, float]
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class VectorizedPathTracer:
    """Pure-PyTorch vectorized GPU Monte Carlo path tracer synced 1:1 with C++ UV2 Lightmap Atlas."""

    def __init__(self, scene_name: str, layout_json_path: str, device: torch.device):
        self.scene_name = scene_name
        self.device = device
        self.obbs: List[ObbPrimitive] = []
        self.cylinders: List[CylinderPrimitive] = []
        self.spheres: List[SpherePrimitive] = []
        self.charts: List[ChartSpec] = []

        if scene_name == "cornell":
            self.aabb_center = (0.0, 2.6, 0.0)
            self.aabb_half = (2.8, 2.7, 2.8)
            self.area_light_center = (0.0, 5.2 - 0.085, -0.1)
            self.area_light_size = (1.7, 1.5)
            self.area_light_radiance = (22.0, 20.8, 18.6)
            self.has_tod_sun = False
            self.sky_miss = (0.035, 0.045, 0.065)
        elif scene_name == "sponza":
            self.aabb_center = (0.0, 4.0, 0.0)
            self.aabb_half = (9.2, 4.2, 5.7)
            self.area_light_center = None
            self.has_tod_sun = True
            self.sky_miss = (0.20, 0.31, 0.48)
        else:
            raise ValueError(f"Unsupported scene: {scene_name}")

        with open(layout_json_path, "r", encoding="utf-8") as f:
            layout = json.load(f)

        self.atlas_res = int(layout["atlas_res"])
        chart_counter = 0

        for p in layout["primitives"]:
            kind = p["kind"]
            c = tuple(float(x) for x in p["center"])
            alb = tuple(float(x) for x in p["albedo"])
            emi = tuple(float(x) for x in p["emissive"])
            if kind == "obb":
                idx = len(self.obbs)
                scl = tuple(float(x) for x in p["scale"])
                self.obbs.append(ObbPrimitive(c, scl, float(p["yaw_deg"]), alb, emi))
                for f_idx, rect in enumerate(p["charts"]):
                    px0, py0, pw, ph, u0, v0, u1, v1 = rect
                    if pw > 0 and ph > 0 and u0 >= 0.0:
                        self.charts.append(ChartSpec(chart_counter, "obb", idx, f_idx,
                                                     int(px0), int(py0), int(pw), int(ph),
                                                     float(u0), float(v0), float(u1), float(v1)))
                        chart_counter += 1
            elif kind == "cylinder":
                idx = len(self.cylinders)
                self.cylinders.append(CylinderPrimitive(c, float(p["radius"]), float(p["height"]), alb))
                rect = p["charts"][0]
                px0, py0, pw, ph, u0, v0, u1, v1 = rect
                if pw > 0 and ph > 0 and u0 >= 0.0:
                    self.charts.append(ChartSpec(chart_counter, "cylinder", idx, 0,
                                                 int(px0), int(py0), int(pw), int(ph),
                                                 float(u0), float(v0), float(u1), float(v1)))
                    chart_counter += 1
            elif kind == "sphere":
                idx = len(self.spheres)
                self.spheres.append(SpherePrimitive(c, float(p["radius"]), alb, emi))
                rect = p["charts"][0]
                px0, py0, pw, ph, u0, v0, u1, v1 = rect
                if pw > 0 and ph > 0 and u0 >= 0.0:
                    self.charts.append(ChartSpec(chart_counter, "sphere", idx, 0,
                                                 int(px0), int(py0), int(pw), int(ph),
                                                 float(u0), float(v0), float(u1), float(v1)))
                    chart_counter += 1

        self._upload_to_device()
        self._build_chart_id_map()
        n_active = int((self.chart_id_map >= 0).sum().item())
        n_vis = int(self.visible_texel_map.sum().item())
        print(f"  Loaded exact C++ UV2 layout '{layout_json_path}': "
              f"{len(self.obbs)} OBBs, {len(self.cylinders)} Cylinders, {len(self.spheres)} Spheres, "
              f"{len(self.charts)} isolated UV2 charts on {self.atlas_res}x{self.atlas_res} atlas "
              f"({n_vis}/{n_active} visible unburied texels; {n_active - n_vis} buried seam barrier texels)")

    def _upload_to_device(self):
        dev = self.device
        n_obb = len(self.obbs)
        centers = np.array([o.center for o in self.obbs], dtype=np.float32)
        halfs = np.array([[s * 0.5 for s in o.scale] for o in self.obbs], dtype=np.float32)
        yaws = np.radians(np.array([o.yaw_deg for o in self.obbs], dtype=np.float32))
        albedos = np.array([o.albedo for o in self.obbs], dtype=np.float32)
        emissives = np.array([o.emissive for o in self.obbs], dtype=np.float32)

        c = np.cos(yaws)
        s = np.sin(yaws)
        R = np.zeros((n_obb, 3, 3), dtype=np.float32)
        R[:, 0, 0] = c
        R[:, 0, 2] = s
        R[:, 1, 1] = 1.0
        R[:, 2, 0] = -s
        R[:, 2, 2] = c

        self.obb_c = torch.tensor(centers, device=dev)
        self.obb_h = torch.tensor(halfs, device=dev)
        self.obb_R = torch.tensor(R, device=dev)
        self.obb_Rt = self.obb_R.transpose(1, 2).contiguous()
        self.obb_alb = torch.tensor(albedos, device=dev)
        self.obb_emit = torch.tensor(emissives, device=dev)

        if self.cylinders:
            self.cyl_c = torch.tensor([cy.center for cy in self.cylinders], dtype=torch.float32, device=dev)
            self.cyl_r = torch.tensor([cy.radius for cy in self.cylinders], dtype=torch.float32, device=dev)
            self.cyl_hh = torch.tensor([cy.height * 0.5 for cy in self.cylinders], dtype=torch.float32, device=dev)
            self.cyl_alb = torch.tensor([cy.albedo for cy in self.cylinders], dtype=torch.float32, device=dev)
        else:
            self.cyl_c = None

        if self.spheres:
            self.sph_c = torch.tensor([sp.center for sp in self.spheres], dtype=torch.float32, device=dev)
            self.sph_r = torch.tensor([sp.radius for sp in self.spheres], dtype=torch.float32, device=dev)
            self.sph_alb = torch.tensor([sp.albedo for sp in self.spheres], dtype=torch.float32, device=dev)
            self.sph_emit = torch.tensor([sp.emissive for sp in self.spheres], dtype=torch.float32, device=dev)
        else:
            self.sph_c = None

    @torch.no_grad()
    def _build_chart_id_map(self):
        R = self.atlas_res
        dev = self.device
        cid = torch.full((R, R), -1, dtype=torch.int32, device=dev)
        vis = torch.zeros((R, R), dtype=torch.bool, device=dev)
        for ch in self.charts:
            cid[ch.py0:ch.py0 + ch.ph, ch.px0:ch.px0 + ch.pw] = ch.chart_id
            # Evaluate texel centers to classify buried-intersection texels as anti-leak barriers!
            ys, xs = torch.meshgrid(
                torch.arange(ch.ph, device=dev, dtype=torch.float32),
                torch.arange(ch.pw, device=dev, dtype=torch.float32),
                indexing="ij",
            )
            lu = (xs.reshape(-1) / max(float(ch.pw - 1), 1.0)).clamp(0.0, 1.0)
            lv = (ys.reshape(-1) / max(float(ch.ph - 1), 1.0)).clamp(0.0, 1.0)
            if ch.kind == "obb":
                f = ch.face_idx
                n_vec = torch.tensor(BOX_NORMALS[f], dtype=torch.float32, device=dev)
                t_vec = torch.tensor(BOX_TANGENTS[f], dtype=torch.float32, device=dev)
                b_vec = torch.tensor(BOX_BITANGENTS[f], dtype=torch.float32, device=dev)
                half = self.obb_h[ch.prim_idx]
                lp = (n_vec[None, :] + t_vec[None, :] * (lu * 2.0 - 1.0)[:, None] +
                      b_vec[None, :] * (lv * 2.0 - 1.0)[:, None]) * half[None, :]
                wp = lp @ self.obb_R[ch.prim_idx].T + self.obb_c[ch.prim_idx][None, :]
                wn = (n_vec @ self.obb_R[ch.prim_idx].T)[None, :].expand(wp.shape[0], 3)
                sk = "obb"
            elif ch.kind == "cylinder":
                ang = lu * (2.0 * math.pi)
                y = (lv - 0.5) * (2.0 * self.cyl_hh[ch.prim_idx])
                wn = torch.stack([torch.cos(ang), torch.zeros_like(ang), torch.sin(ang)], dim=-1)
                wp = self.cyl_c[ch.prim_idx][None, :] + torch.stack(
                    [wn[:, 0] * self.cyl_r[ch.prim_idx], y, wn[:, 2] * self.cyl_r[ch.prim_idx]], dim=-1)
                sk = "cyl"
            else:
                phi = lv * math.pi
                theta = lu * (2.0 * math.pi)
                sp = torch.sin(phi)
                wn = torch.stack([sp * torch.cos(theta), torch.cos(phi), sp * torch.sin(theta)], dim=-1)
                wp = self.sph_c[ch.prim_idx][None, :] + wn * self.sph_r[ch.prim_idx]
                sk = "sph"
            buried = self.is_buried_in_other_solid(wp + wn * 0.004, sk, ch.prim_idx) | \
                     self.is_buried_in_other_solid(wp + wn * 0.025, sk, ch.prim_idx)
            vis[ch.py0:ch.py0 + ch.ph, ch.px0:ch.px0 + ch.pw] = (~buried).view(ch.ph, ch.pw)
        self.chart_id_map = cid
        self.visible_texel_map = vis

    @torch.no_grad()
    def is_buried_in_other_solid(self, pts: torch.Tensor, self_kind: str, self_idx: int) -> torch.Tensor:
        K = pts.shape[0]
        buried = torch.zeros(K, dtype=torch.bool, device=pts.device)

        rel = pts[:, None, :] - self.obb_c[None, :, :]
        pl = torch.einsum("kmj,mij->kmi", rel, self.obb_Rt)
        in_obb = (pl.abs() < (self.obb_h[None, :, :] + 0.008)).all(dim=-1)
        if self_kind == "obb":
            in_obb[:, self_idx] = False
        buried |= in_obb.any(dim=-1)

        if self.cyl_c is not None:
            dx = pts[:, None, 0] - self.cyl_c[None, :, 0]
            dy = (pts[:, None, 1] - self.cyl_c[None, :, 1]).abs()
            dz = pts[:, None, 2] - self.cyl_c[None, :, 2]
            in_cyl = ((dx * dx + dz * dz) < ((self.cyl_r[None, :] + 0.012) ** 2)) & (dy < (self.cyl_hh[None, :] + 0.008))
            if self_kind == "cyl":
                in_cyl[:, self_idx] = False
            buried |= in_cyl.any(dim=-1)

        if self.sph_c is not None:
            d2 = ((pts[:, None, :] - self.sph_c[None, :, :]) ** 2).sum(dim=-1)
            in_sph = d2 < ((self.sph_r[None, :] + 0.008) ** 2)
            if self_kind == "sph":
                in_sph[:, self_idx] = False
            buried |= in_sph.any(dim=-1)

        return buried

    @torch.no_grad()
    def intersect(self, ro: torch.Tensor, rd: torch.Tensor, max_t: float = 1e4):
        B = ro.shape[0]
        INF = 1e6

        rel = ro[:, None, :] - self.obb_c[None, :, :]
        ro_l = torch.einsum("bmj,mij->bmi", rel, self.obb_Rt)
        rd_l = torch.einsum("bj,mij->bmi", rd, self.obb_Rt)
        inv_rd = 1.0 / torch.where(rd_l.abs() > 1e-7, rd_l, torch.full_like(rd_l, 1e-7))

        t1 = (-self.obb_h[None, :, :] - ro_l) * inv_rd
        t2 = (self.obb_h[None, :, :] - ro_l) * inv_rd
        t_enter = torch.minimum(t1, t2).max(dim=-1).values
        t_exit = torch.maximum(t1, t2).min(dim=-1).values

        hit_mask = (t_exit >= t_enter) & (t_enter > 1e-4) & (t_enter < max_t)
        t_obb = torch.where(hit_mask, t_enter, torch.full_like(t_enter, INF))

        best_t, best_m = t_obb.min(dim=-1)
        idx_b = torch.arange(B, device=ro.device)

        hit_p_l = ro_l[idx_b, best_m] + rd_l[idx_b, best_m] * best_t[:, None]
        norm_p = hit_p_l / (self.obb_h[best_m] + 1e-7)
        max_axis = norm_p.abs().argmax(dim=-1)
        n_local = F.one_hot(max_axis, num_classes=3).float() * torch.sign(norm_p)
        best_n = torch.einsum("bij,bj->bi", self.obb_R[best_m], n_local)
        flip = torch.where((best_n * rd).sum(dim=-1, keepdim=True) > 0.0, -1.0, 1.0)
        best_n = F.normalize(best_n * flip, dim=-1)

        best_alb = self.obb_alb[best_m]
        best_emit = self.obb_emit[best_m]

        if self.cyl_c is not None:
            ox = ro[:, None, 0] - self.cyl_c[None, :, 0]
            oy = ro[:, None, 1] - self.cyl_c[None, :, 1]
            oz = ro[:, None, 2] - self.cyl_c[None, :, 2]
            dx = rd[:, None, 0]
            dy = rd[:, None, 1]
            dz = rd[:, None, 2]
            a = dx * dx + dz * dz
            b = ox * dx + oz * dz
            c = ox * ox + oz * oz - (self.cyl_r[None, :] ** 2)
            disc = b * b - a * c
            valid = (disc > 0.0) & (a > 1e-7)
            tc = (-b - torch.sqrt(torch.clamp(disc, min=0.0))) / torch.clamp(a, min=1e-7)
            hy = oy + dy * tc
            valid &= (tc > 1e-4) & (tc < max_t) & (hy.abs() <= self.cyl_hh[None, :])
            tc = torch.where(valid, tc, torch.full_like(tc, INF))
            cyl_t, cyl_i = tc.min(dim=-1)
            closer = cyl_t < best_t
            if closer.any():
                p_c = ro + rd * cyl_t[:, None]
                n_c = torch.stack([p_c[:, 0] - self.cyl_c[cyl_i, 0],
                                   torch.zeros_like(cyl_t),
                                   p_c[:, 2] - self.cyl_c[cyl_i, 2]], dim=-1)
                n_c = F.normalize(n_c, dim=-1)
                best_t = torch.where(closer, cyl_t, best_t)
                best_n = torch.where(closer[:, None], n_c, best_n)
                best_alb = torch.where(closer[:, None], self.cyl_alb[cyl_i], best_alb)
                best_emit = torch.where(closer[:, None], torch.zeros_like(best_emit), best_emit)

        if self.sph_c is not None:
            oc = ro[:, None, :] - self.sph_c[None, :, :]
            b = (oc * rd[:, None, :]).sum(dim=-1)
            c = (oc * oc).sum(dim=-1) - (self.sph_r[None, :] ** 2)
            disc = b * b - c
            ts = -b - torch.sqrt(torch.clamp(disc, min=0.0))
            ts = torch.where((disc > 0.0) & (ts > 1e-4) & (ts < max_t), ts, torch.full_like(ts, INF))
            sph_t, sph_i = ts.min(dim=-1)
            closer = sph_t < best_t
            if closer.any():
                p_s = ro + rd * sph_t[:, None]
                n_s = F.normalize(p_s - self.sph_c[sph_i], dim=-1)
                best_t = torch.where(closer, sph_t, best_t)
                best_n = torch.where(closer[:, None], n_s, best_n)
                best_alb = torch.where(closer[:, None], self.sph_alb[sph_i], best_alb)
                best_emit = torch.where(closer[:, None], self.sph_emit[sph_i], best_emit)

        hit = best_t < (INF * 0.5)
        pos = ro + rd * best_t[:, None]
        return hit, best_t, pos, best_n, best_alb, best_emit

    @staticmethod
    def _cosine_hemisphere_from_u(n: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        r = torch.sqrt(torch.clamp(u1, min=0.0))
        phi = 2.0 * math.pi * u2
        x = r * torch.cos(phi)
        y = r * torch.sin(phi)
        z = torch.sqrt(torch.clamp(1.0 - u1, min=0.0))

        up = torch.where(n[:, 1:2].abs() < 0.99,
                         torch.tensor([[0.0, 1.0, 0.0]], device=n.device),
                         torch.tensor([[1.0, 0.0, 0.0]], device=n.device))
        t = F.normalize(torch.cross(up, n, dim=-1), dim=-1)
        b = torch.cross(n, t, dim=-1)
        return F.normalize(t * x[:, None] + b * y[:, None] + n * z[:, None], dim=-1)

    @torch.no_grad()
    def sample_cosine_hemisphere(self, n: torch.Tensor) -> torch.Tensor:
        B = n.shape[0]
        return self._cosine_hemisphere_from_u(n, torch.rand(B, device=n.device), torch.rand(B, device=n.device))

    @torch.no_grad()
    def sample_cosine_hemisphere_stratified(self, n: torch.Tensor, spp: int) -> torch.Tensor:
        B = n.shape[0]
        dev = n.device
        gx = int(math.isqrt(spp))
        while gx > 1 and (spp % gx) != 0:
            gx -= 1
        gy = spp // gx
        C = B // spp

        idx = torch.arange(spp, device=dev)
        sx = (idx % gx).float().repeat(C)
        sy = (idx // gx).float().repeat(C)
        u1 = (sx + torch.rand(B, device=dev)) / float(gx)
        u2 = (sy + torch.rand(B, device=dev)) / float(gy)
        return self._cosine_hemisphere_from_u(n, u1, u2)

    @torch.no_grad()
    def eval_direct_nee(self, pos: torch.Tensor, n: torch.Tensor,
                        sun_dir: Optional[torch.Tensor] = None,
                        sun_rad: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = pos.shape[0]
        dev = pos.device
        out = torch.zeros((B, 3), device=dev)

        if self.area_light_center is not None:
            area = self.area_light_size[0] * self.area_light_size[1]
            rad = torch.tensor(self.area_light_radiance, device=dev)[None, :]
            for sy in range(2):
                for sx in range(2):
                    u = (sx + torch.rand(B, device=dev)) * 0.5 - 0.5
                    v = (sy + torch.rand(B, device=dev)) * 0.5 - 0.5
                    lx = u * self.area_light_size[0] + self.area_light_center[0]
                    ly = torch.full((B,), self.area_light_center[1], device=dev)
                    lz = v * self.area_light_size[1] + self.area_light_center[2]
                    lp = torch.stack([lx, ly, lz], dim=-1)
                    to_l = lp - pos
                    dist2 = (to_l * to_l).sum(dim=-1).clamp(min=1e-4)
                    dist = torch.sqrt(dist2)
                    L = to_l / dist[:, None]
                    ndotl = (n * L).sum(dim=-1).clamp(min=0.0)
                    light_cos = L[:, 1].clamp(min=0.0)
                    vis_mask = (ndotl > 1e-4) & (light_cos > 1e-4)
                    if vis_mask.any():
                        hit, ht, _, _, _, _ = self.intersect(pos + n * 1e-3, L, max_t=100.0)
                        unoccluded = (~hit) | (ht >= (dist - 0.12))
                        geom = (ndotl * light_cos * area) / (math.pi * (dist2 + 0.35))
                        out += 0.25 * rad * (geom * (vis_mask & unoccluded).float())[:, None]

        if self.has_tod_sun and sun_dir is not None and sun_rad is not None:
            ndotl = (n * sun_dir).sum(dim=-1).clamp(min=0.0)
            has_sun = (sun_rad.sum(dim=-1) > 1e-4) & (ndotl > 1e-4)
            if has_sun.any():
                hit, _, _, _, _, _ = self.intersect(pos + n * 1e-3, sun_dir, max_t=100.0)
                vis = (~hit) & has_sun
                out += (sun_rad * (0.88 / math.pi)) * (ndotl * vis.float())[:, None]

            for lpos in ((-4.0, 1.7, -2.4), (-1.2, 1.7, 2.4), (1.6, 1.7, -2.4), (4.4, 1.7, 2.4)):
                lp = torch.tensor(lpos, device=dev)[None, :]
                to_l = lp - pos
                d2 = (to_l * to_l).sum(dim=-1)
                d = torch.sqrt(d2.clamp(min=1e-4))
                L = to_l / d[:, None]
                nl = (n * L).sum(dim=-1).clamp(min=0.0)
                hit_l, ht_l, _, _, _, _ = self.intersect(pos + n * 1e-3, L, max_t=20.0)
                vis_l = ((~hit_l) | (ht_l >= (d - 0.3))) & (nl > 1e-4)
                lrad = torch.tensor((1.35, 0.72, 0.28), device=dev)[None, :] * (2.6 / (d2 + 0.8))[:, None]
                out += (lrad / math.pi) * (nl * vis_l.float())[:, None]

        return out

    @torch.no_grad()
    def trace_indirect_irradiance(self, pos: torch.Tensor, normal: torch.Tensor,
                                  sun_dir: torch.Tensor, sun_rad: torch.Tensor, sky_rad: torch.Tensor,
                                  spp: int = 64, max_bounces: int = 4, batch_rays: int = 131072) -> torch.Tensor:
        N = pos.shape[0]
        dev = self.device
        accum = torch.zeros((N, 3), device=dev)

        pts_per_chunk = max(128, batch_rays // spp)
        for s in range(0, N, pts_per_chunk):
            e = min(N, s + pts_per_chunk)
            C = e - s
            p0 = pos[s:e].repeat_interleave(spp, dim=0)
            n0 = normal[s:e].repeat_interleave(spp, dim=0)
            sd0 = sun_dir[s:e].repeat_interleave(spp, dim=0)
            sr0 = sun_rad[s:e].repeat_interleave(spp, dim=0)
            sky0 = sky_rad[s:e].repeat_interleave(spp, dim=0)

            ro = p0 + n0 * 3e-3
            rd = self.sample_cosine_hemisphere_stratified(n0, spp)
            throughput = torch.ones((C * spp, 3), device=dev)
            radiance = torch.zeros((C * spp, 3), device=dev)
            alive = torch.ones((C * spp,), dtype=torch.bool, device=dev)

            for _ in range(max_bounces):
                if not alive.any():
                    break
                hit, _, hp, hn, halb, hemit = self.intersect(ro, rd)

                missed = alive & (~hit)
                if missed.any():
                    radiance += torch.where(missed[:, None], throughput * sky0, torch.zeros_like(radiance))

                hit_alive = alive & hit
                is_emitter = hemit.sum(dim=-1) > 1e-3
                surf_hit = hit_alive & (~is_emitter)
                if surf_hit.any():
                    direct_over_pi = self.eval_direct_nee(hp, hn, sd0, sr0)
                    contrib = throughput * halb * direct_over_pi
                    radiance += torch.where(surf_hit[:, None], contrib, torch.zeros_like(radiance))

                    throughput = throughput * halb
                    ro = hp + hn * 3e-3
                    rd = self.sample_cosine_hemisphere(hn)

                alive = surf_hit

            radiance = torch.clamp(radiance, 0.0, 10.0)
            accum[s:e] = radiance.view(C, spp, 3).mean(dim=1)

        return accum

    @torch.no_grad()
    def sample_uv2_charts(self, samples_per_texel: int = 4, random_uniform_count: int = 0,
                          verbose: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 1:1 texel-jittered sampling across EVERY UV2 chart (guarantees 100% chart coverage
        and exact C++ MakeBox/MakeCylinder/MakeSphere UV2 parity!)."""
        dev = self.device
        pts_list: List[torch.Tensor] = []
        nrm_list: List[torch.Tensor] = []
        uv2_list: List[torch.Tensor] = []
        rejected_buried = 0

        # Optional uniform area-weighted mode (for clean validation set)
        if random_uniform_count > 0:
            weights = np.array([ch.pw * ch.ph for ch in self.charts], dtype=np.float64)
            weights /= weights.sum()
            counts = np.random.multinomial(random_uniform_count, weights)
        else:
            counts = None

        for ci, ch in enumerate(self.charts):
            if counts is not None:
                cnt = int(counts[ci])
                if cnt == 0:
                    continue
                lu = torch.rand(cnt, device=dev)
                lv = torch.rand(cnt, device=dev)
            else:
                # Exact per-texel stratified jittered coverage across the entire chart [0..pw-1] x [0..ph-1]
                ys, xs = torch.meshgrid(
                    torch.arange(ch.ph, device=dev, dtype=torch.float32),
                    torch.arange(ch.pw, device=dev, dtype=torch.float32),
                    indexing="ij",
                )
                xs = xs.reshape(-1).repeat(samples_per_texel)
                ys = ys.reshape(-1).repeat(samples_per_texel)
                jx = torch.rand_like(xs) - 0.5
                jy = torch.rand_like(ys) - 0.5
                lu = ((xs + jx) / max(float(ch.pw - 1), 1.0)).clamp(0.0, 1.0)
                lv = ((ys + jy) / max(float(ch.ph - 1), 1.0)).clamp(0.0, 1.0)

            uv2 = torch.stack([
                ch.u0 + lu * (ch.u1 - ch.u0),
                ch.v0 + lv * (ch.v1 - ch.v0),
            ], dim=-1)

            if ch.kind == "obb":
                f = ch.face_idx
                n_vec = torch.tensor(BOX_NORMALS[f], dtype=torch.float32, device=dev)
                t_vec = torch.tensor(BOX_TANGENTS[f], dtype=torch.float32, device=dev)
                b_vec = torch.tensor(BOX_BITANGENTS[f], dtype=torch.float32, device=dev)
                half = self.obb_h[ch.prim_idx]
                cx = lu * 2.0 - 1.0
                cy = lv * 2.0 - 1.0
                lp = (n_vec[None, :] + t_vec[None, :] * cx[:, None] + b_vec[None, :] * cy[:, None]) * half[None, :]
                R = self.obb_R[ch.prim_idx]
                c = self.obb_c[ch.prim_idx]
                wp = lp @ R.T + c[None, :]
                wn = (n_vec @ R.T)[None, :].expand(wp.shape[0], 3)
                self_kind = "obb"
            elif ch.kind == "cylinder":
                ang = lu * (2.0 * math.pi)
                y = (lv - 0.5) * (2.0 * self.cyl_hh[ch.prim_idx])
                wn = torch.stack([torch.cos(ang), torch.zeros_like(ang), torch.sin(ang)], dim=-1)
                c = self.cyl_c[ch.prim_idx]
                r = self.cyl_r[ch.prim_idx]
                wp = c[None, :] + torch.stack([wn[:, 0] * r, y, wn[:, 2] * r], dim=-1)
                self_kind = "cyl"
            else:
                phi = lv * math.pi
                theta = lu * (2.0 * math.pi)
                sp = torch.sin(phi)
                wn = torch.stack([sp * torch.cos(theta), torch.cos(phi), sp * torch.sin(theta)], dim=-1)
                c = self.sph_c[ch.prim_idx]
                r = self.sph_r[ch.prim_idx]
                wp = c[None, :] + wn * r
                self_kind = "sph"

            # Reject points buried strictly inside another intersecting solid
            buried = self.is_buried_in_other_solid(wp + wn * 0.004, self_kind, ch.prim_idx) | \
                     self.is_buried_in_other_solid(wp + wn * 0.025, self_kind, ch.prim_idx)
            rejected_buried += int(buried.sum().item())
            valid = ~buried
            if valid.any():
                pts_list.append(wp[valid])
                nrm_list.append(wn[valid])
                uv2_list.append(uv2[valid])

        if verbose:
            print(f"  Rejected {rejected_buried} buried/intersecting seam points (zero shadow-leak contamination!)")
        return torch.cat(pts_list, dim=0), torch.cat(nrm_list, dim=0), torch.cat(uv2_list, dim=0)


# ==============================================================================
# 2. Shared NPU Conv1x1 Decoder + Hybrid UV2 Lightmap PRT + 3D Volumetric Probe
# ==============================================================================
class NpuConvDecoder(nn.Module):
    """Pure Conv2d(1x1) + ReLU + Add decoder (32->64->64->64->3 = 42.8 KB) exported to .onnx."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(32, 64, kernel_size=1)
        self.c2 = nn.Conv2d(64, 64, kernel_size=1)
        self.c3 = nn.Conv2d(64, 64, kernel_size=1)
        self.c4 = nn.Conv2d(64, 3, kernel_size=1)
        nn.init.constant_(self.c4.bias, 0.10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.c1(x))
        h2 = F.relu(self.c2(h1) + h1)
        h3 = F.relu(self.c3(h2) + h2)
        raw = self.c4(h3)
        if self.training:
            return F.leaky_relu(raw, negative_slope=0.05)
        return F.relu(raw)


class HybridUv2NeuralGi(nn.Module):
    """UE5-aligned Hybrid GI:
    - Primary Static Path: 3x RxR RGBA16F UV2 Lightmap Neural PRT (lm0/lm1/lm2, ZERO cross-talk!)
    - Fallback Dynamic Path: 3x 64x64 RGBA16F Multi-Scale 3D Volumetric Tri-Plane Probe (tri_xy/xz/yz)
    - Shared NPU Decoder: 32 -> 64 -> 64 -> 64 -> 3 Conv1x1 Residual MLP (42.8 KB ONNX)"""

    def __init__(self, lm_res: int, chart_id_map: torch.Tensor, visible_texel_map: torch.Tensor, tri_res: int = TRI_RES):
        super().__init__()
        self.lm_res = lm_res
        self.tri_res = tri_res

        # 3x RxR RGBA16F UV2 Lightmap Neural PRT planes (12 channels per texel!)
        self.lm0 = nn.Parameter(torch.zeros(1, 4, lm_res, lm_res))
        self.lm1 = nn.Parameter(torch.zeros(1, 4, lm_res, lm_res))
        self.lm2 = nn.Parameter(torch.zeros(1, 4, lm_res, lm_res))

        # Joint 3D Volumetric Tri-Plane Probe (multi-scale 8->16->32->64 for dynamic animated objects)
        self.scales = (8, 16, 32, tri_res)
        self.xy_pyr = nn.ParameterList([nn.Parameter(torch.zeros(1, 4, s, s)) for s in self.scales])
        self.xz_pyr = nn.ParameterList([nn.Parameter(torch.zeros(1, 4, s, s)) for s in self.scales])
        self.yz_pyr = nn.ParameterList([nn.Parameter(torch.zeros(1, 4, s, s)) for s in self.scales])
        self.decoder = NpuConvDecoder()

        # Precompute strictly intra-chart AND unburied adjacency masks so smoothness & denoise
        # NEVER cross chart seams OR buried geometric intersections (slabs / plinths / columns)!
        cid = chart_id_map
        vis = visible_texel_map
        self.register_buffer("chart_id_map", cid)
        self.register_buffer("visible_texel_map", vis)
        self.register_buffer("mask_dx", (vis[:, :-1] & vis[:, 1:] & (cid[:, :-1] == cid[:, 1:])).float()[None, None])
        self.register_buffer("mask_dy", (vis[:-1, :] & vis[1:, :] & (cid[:-1, :] == cid[1:, :])).float()[None, None])
        self.register_buffer("mask_lapx", (vis[:, :-2] & vis[:, 1:-1] & vis[:, 2:] & (cid[:, :-2] == cid[:, 1:-1]) & (cid[:, 1:-1] == cid[:, 2:])).float()[None, None])
        self.register_buffer("mask_lapy", (vis[:-2, :] & vis[1:-1, :] & vis[2:, :] & (cid[:-2, :] == cid[1:-1, :]) & (cid[1:-1, :] == cid[2:, :])).float()[None, None])
        self.lm_alpha = 1.0

    def compose_tri_plane(self, pyr: nn.ParameterList) -> torch.Tensor:
        out = F.interpolate(pyr[0], size=(self.tri_res, self.tri_res), mode="bilinear", align_corners=False)
        out = out + F.interpolate(pyr[1], size=(self.tri_res, self.tri_res), mode="bilinear", align_corners=False)
        out = out + F.interpolate(pyr[2], size=(self.tri_res, self.tri_res), mode="bilinear", align_corners=False)
        out = out + pyr[3]
        return out

    def encode_uv2_32(self, p: torch.Tensor, n: torch.Tensor, uv2: torch.Tensor, tod_feat: torch.Tensor,
                      use_fp16: bool = False) -> torch.Tensor:
        pi = math.pi
        s1 = torch.sin(pi * p)
        c1 = torch.cos(pi * p)

        l0, l1, l2 = self.lm0, self.lm1, self.lm2
        if use_fp16:
            l0 = l0.clamp(-6.0, 6.0).half().float()
            l1 = l1.clamp(-6.0, 6.0).half().float()
            l2 = l2.clamp(-6.0, 6.0).half().float()

        grid = (uv2 * 2.0 - 1.0).view(1, 1, -1, 2)
        f0 = F.grid_sample(l0, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T * self.lm_alpha
        f1 = F.grid_sample(l1, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T * self.lm_alpha
        f2 = F.grid_sample(l2, grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T * self.lm_alpha
        return torch.cat([p, n, s1, c1, f0, f1, f2, tod_feat], dim=-1)

    def encode_probe_32(self, p: torch.Tensor, n: torch.Tensor, tod_feat: torch.Tensor,
                        use_fp16: bool = False) -> torch.Tensor:
        pi = math.pi
        s1 = torch.sin(pi * p)
        c1 = torch.cos(pi * p)

        txy = self.compose_tri_plane(self.xy_pyr)
        txz = self.compose_tri_plane(self.xz_pyr)
        tyz = self.compose_tri_plane(self.yz_pyr)
        if use_fp16:
            txy = txy.clamp(-6.0, 6.0).half().float()
            txz = txz.clamp(-6.0, 6.0).half().float()
            tyz = tyz.clamp(-6.0, 6.0).half().float()

        g_xy = torch.stack([p[:, 0], p[:, 1]], dim=-1).view(1, 1, -1, 2)
        g_xz = torch.stack([p[:, 0], p[:, 2]], dim=-1).view(1, 1, -1, 2)
        g_yz = torch.stack([p[:, 1], p[:, 2]], dim=-1).view(1, 1, -1, 2)

        f_xy = F.grid_sample(txy, g_xy, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T
        f_xz = F.grid_sample(txz, g_xz, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T
        f_yz = F.grid_sample(tyz, g_yz, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T
        return torch.cat([p, n, s1, c1, f_xy, f_xz, f_yz, tod_feat], dim=-1)

    def forward_uv2(self, p: torch.Tensor, n: torch.Tensor, uv2: torch.Tensor, tod_feat: torch.Tensor,
                    use_fp16: bool = False) -> torch.Tensor:
        x = self.encode_uv2_32(p, n, uv2, tod_feat, use_fp16=use_fp16)
        return self.decoder(x[:, :, None, None]).squeeze(-1).squeeze(-1)

    def forward_probe(self, p: torch.Tensor, n: torch.Tensor, tod_feat: torch.Tensor,
                      use_fp16: bool = False) -> torch.Tensor:
        x = self.encode_probe_32(p, n, tod_feat, use_fp16=use_fp16)
        return self.decoder(x[:, :, None, None]).squeeze(-1).squeeze(-1)

    def uv2_chart_smoothness_loss(self) -> torch.Tensor:
        """Strictly intra-chart surface-space TV + 2nd-order Laplacian (ZERO bleeding across chart seams!).
        Scaled by active-texel / batch ratio so 256x256 Sponza gets the same per-texel smoothness as 128x128."""
        loss = torch.tensor(0.0, device=self.lm0.device)
        n_dx = self.mask_dx.sum().clamp(min=1.0)
        n_dy = self.mask_dy.sum().clamp(min=1.0)
        n_lx = self.mask_lapx.sum().clamp(min=1.0)
        n_ly = self.mask_lapy.sum().clamp(min=1.0)
        # Scale by (n_dx / 8192) so higher-res atlases don't get diluted smoothness gradients per texel!
        res_scale = (n_dx / 8192.0).clamp(min=1.0)
        for lm in (self.lm0, self.lm1, self.lm2):
            dx = ((lm[:, :, :, 1:] - lm[:, :, :, :-1]).pow(2) * self.mask_dx).sum() / n_dx
            dy = ((lm[:, :, 1:, :] - lm[:, :, :-1, :]).pow(2) * self.mask_dy).sum() / n_dy
            lx = ((lm[:, :, :, 2:] - 2.0 * lm[:, :, :, 1:-1] + lm[:, :, :, :-2]).pow(2) * self.mask_lapx).sum() / n_lx
            ly = ((lm[:, :, 2:, :] - 2.0 * lm[:, :, 1:-1, :] + lm[:, :, :-2, :]).pow(2) * self.mask_lapy).sum() / n_ly
            loss = loss + res_scale * (0.65 * (dx + dy) + 2.40 * (lx + ly))
        return loss

    @torch.no_grad()
    def denoise_lightmap_intrachart(self, radius: int = 2, sigma: float = 1.15):
        """UE GPU Lightmass-style 2D surface-space denoise strictly inside visible unburied regions of
        each UV2 chart (stops cleanly at chart seams AND buried geometry intersections -> ZERO light leaks!)."""
        cid = self.chart_id_map      # [R, R]
        vis = self.visible_texel_map # [R, R]
        R = self.lm_res
        cid_pad = F.pad(cid[None, None].float(), (radius, radius, radius, radius), mode="constant", value=-2.0)[0, 0].long()
        vis_pad = F.pad(vis[None, None].float(), (radius, radius, radius, radius), mode="constant", value=0.0)[0, 0] > 0.5

        for param in (self.lm0, self.lm1, self.lm2):
            src = param.data  # [1, 4, R, R]
            src_pad = F.pad(src, (radius, radius, radius, radius), mode="replicate")
            acc = torch.zeros_like(src)
            wsum = torch.zeros((1, 1, R, R), device=src.device)
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    gw = math.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
                    nbr_cid = cid_pad[radius + dy:radius + dy + R, radius + dx:radius + dx + R]
                    nbr_vis = vis_pad[radius + dy:radius + dy + R, radius + dx:radius + dx + R]
                    same = (nbr_cid == cid) & vis & nbr_vis
                    w = same.float()[None, None] * gw
                    nbr_val = src_pad[:, :, radius + dy:radius + dy + R, radius + dx:radius + dx + R]
                    acc += nbr_val * w
                    wsum += w
            filtered = acc / wsum.clamp(min=1e-6)
            param.data.copy_(torch.where((vis & (wsum[0, 0] > 1e-5))[None, None].expand_as(src), filtered, src))

    def probe_regularization_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.lm0.device)
        level_weights = ((0.03, 0.06, 0.0), (0.08, 0.16, 0.004), (0.20, 0.45, 0.025), (0.50, 1.20, 0.08))
        for pyr in (self.xy_pyr, self.xz_pyr, self.yz_pyr):
            for lvl, tp in enumerate(pyr):
                w_tv, w_lap, w_e = level_weights[lvl]
                dx = (tp[:, :, :, 1:] - tp[:, :, :, :-1]).pow(2).mean()
                dy = (tp[:, :, 1:, :] - tp[:, :, :-1, :]).pow(2).mean()
                lx = (tp[:, :, :, 2:] - 2.0 * tp[:, :, :, 1:-1] + tp[:, :, :, :-2]).pow(2).mean()
                ly = (tp[:, :, 2:, :] - 2.0 * tp[:, :, 1:-1, :] + tp[:, :, :-2, :]).pow(2).mean()
                loss = loss + w_tv * (dx + dy) + w_lap * (lx + ly) + w_e * tp.pow(2).mean()
        return loss

    @torch.no_grad()
    def dilate_lightmap_gutters(self, lm: torch.Tensor, iters: int = 2) -> torch.Tensor:
        """Two-stage clean dilation:
        1) Fill buried intra-chart texels ONLY from adjacent visible texels of the SAME chart (prevents
           black holes or cross-wall leaks under plinths/slabs during bilinear filtering);
        2) Dilate chart borders 2 texels into outer empty gutters for FP16 UV2 edge safety."""
        cid = self.chart_id_map
        R = self.lm_res
        cur = lm.detach().clone()  # [1, 4, R, R]
        valid = self.visible_texel_map.float()[None, None]  # Start strictly from unburied visible texels!
        cur = cur * valid

        # Stage 1: Intra-chart fill of buried texels (4 iterations covers plinth/column footprints cleanly)
        cid_pad = F.pad(cid[None, None].float(), (1, 1, 1, 1), mode="constant", value=-2.0)[0, 0].long()
        in_chart = (cid >= 0)
        for _ in range(4):
            v_bool = valid[0, 0] > 0.5
            need = in_chart & (~v_bool)
            if not need.any():
                break
            src_pad = F.pad(cur, (1, 1, 1, 1), mode="replicate")
            v_pad = F.pad(valid, (1, 1, 1, 1), mode="constant", value=0.0)[0, 0] > 0.5
            acc = torch.zeros_like(cur)
            wsum = torch.zeros((1, 1, R, R), device=cur.device)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nbr_cid = cid_pad[1 + dy:1 + dy + R, 1 + dx:1 + dx + R]
                    nbr_v = v_pad[1 + dy:1 + dy + R, 1 + dx:1 + dx + R]
                    ok = need & nbr_v & (nbr_cid == cid)
                    w = ok.float()[None, None]
                    acc += src_pad[:, :, 1 + dy:1 + dy + R, 1 + dx:1 + dx + R] * w
                    wsum += w
            fill_mask = (wsum > 0.5)
            cur = torch.where(fill_mask.expand_as(cur), acc / wsum.clamp(min=1.0), cur)
            valid = torch.where(fill_mask, torch.ones_like(valid), valid)

        # Stage 2: Outer gutter border dilation (2 texels)
        kernel = torch.ones((1, 1, 3, 3), device=cur.device)
        for _ in range(iters):
            w_sum = F.conv2d(valid, kernel, padding=1)
            val_sum = F.conv2d(cur, kernel.expand(4, 1, 3, 3), padding=1, groups=4)
            need = (valid < 0.5) & (w_sum > 0.5)
            filled = val_sum / w_sum.clamp(min=1.0)
            cur = torch.where(need.expand_as(cur), filled, cur)
            valid = torch.where(need, torch.ones_like(valid), valid)
        return cur

    def export_mnrw(self, path: str) -> int:
        txy = self.compose_tri_plane(self.xy_pyr)
        txz = self.compose_tri_plane(self.xz_pyr)
        tyz = self.compose_tri_plane(self.yz_pyr)

        l0 = self.dilate_lightmap_gutters(self.lm0, iters=2)
        l1 = self.dilate_lightmap_gutters(self.lm1, iters=2)
        l2 = self.dilate_lightmap_gutters(self.lm2, iters=2)

        def pack_plane(tp: torch.Tensor) -> List[float]:
            t16 = tp.detach().clamp(-6.0, 6.0).cpu().to(torch.float16).to(torch.float32)[0]
            return t16.permute(1, 2, 0).contiguous().view(-1).tolist()

        d = self.decoder
        tensors = [
            ("tri_xy", pack_plane(txy)),
            ("tri_xz", pack_plane(txz)),
            ("tri_yz", pack_plane(tyz)),
            ("W1", d.c1.weight.detach().cpu().view(-1).tolist()),
            ("b1", d.c1.bias.detach().cpu().view(-1).tolist()),
            ("W2", d.c2.weight.detach().cpu().view(-1).tolist()),
            ("b2", d.c2.bias.detach().cpu().view(-1).tolist()),
            ("W3", d.c3.weight.detach().cpu().view(-1).tolist()),
            ("b3", d.c3.bias.detach().cpu().view(-1).tolist()),
            ("W4", d.c4.weight.detach().cpu().view(-1).tolist()),
            ("b4", d.c4.bias.detach().cpu().view(-1).tolist()),
            ("lm0", pack_plane(l0)),
            ("lm1", pack_plane(l1)),
            ("lm2", pack_plane(l2)),
        ]
        return save_mnrw(path, tensors)


def normalize_pos_and_normal(pos: torch.Tensor, normal: torch.Tensor,
                             center: Tuple[float, float, float],
                             half_extent: Tuple[float, float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
    c = torch.tensor(center, dtype=torch.float32, device=pos.device)[None, :]
    inv_h = torch.tensor([1.0 / h for h in half_extent], dtype=torch.float32, device=pos.device)[None, :]
    return ((pos - c) * inv_h).clamp(-1.0, 1.0), F.normalize(normal, dim=-1)


def evaluate_quantization_metrics(model: HybridUv2NeuralGi,
                                  val_p: torch.Tensor, val_n: torch.Tensor, val_uv2: torch.Tensor,
                                  val_tod: torch.Tensor, val_y: torch.Tensor):
    model.eval()
    with torch.no_grad():
        # Primary UV2 Lightmap path
        x32 = model.encode_uv2_32(val_p, val_n, val_uv2, val_tod, use_fp16=True)
        pred32 = model.decoder(x32[:, :, None, None]).squeeze(-1).squeeze(-1)
        mse32 = F.mse_loss(pred32, val_y).item()
        mae32 = F.l1_loss(pred32, val_y).item()
        psnr32 = 10.0 * math.log10(1.0 / max(mse32, 1e-8))

        d16 = NpuConvDecoder().to(val_p.device).half()
        d16.load_state_dict({k: v.half() for k, v in model.decoder.state_dict().items()})
        d16.eval()
        pred16 = d16(x32[:, :, None, None].half()).float().squeeze(-1).squeeze(-1)
        psnr16 = 10.0 * math.log10(1.0 / max(F.mse_loss(pred16, val_y).item(), 1e-8))

        d8 = NpuConvDecoder().to(val_p.device)
        sd8 = {}
        for k, v in model.decoder.state_dict().items():
            if "weight" in k:
                scale = v.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6) / 127.0
                sd8[k] = torch.clamp(torch.round(v / scale), -127, 127) * scale
            else:
                sd8[k] = v.clone()
        d8.load_state_dict(sd8)
        d8.eval()
        pred8 = d8(x32[:, :, None, None]).squeeze(-1).squeeze(-1)
        psnr8 = 10.0 * math.log10(1.0 / max(F.mse_loss(pred8, val_y).item(), 1e-8))

        # Joint 3D Volumetric Probe fallback path (for dynamic animated objects)
        pred_probe = model.forward_probe(val_p, val_n, val_tod, use_fp16=True)
        psnr_probe = 10.0 * math.log10(1.0 / max(F.mse_loss(pred_probe, val_y).item(), 1e-8))

    print(f"  [Eval] UV2 Lightmap ({model.lm_res}x{model.lm_res} FP16) + NPU MLP: "
          f"FP32 PSNR={psnr32:.2f} dB (MAE={mae32:.4f}) | FP16 PSNR={psnr16:.2f} dB | INT8-W PSNR={psnr8:.2f} dB")
    print(f"  [Eval] Joint 3D Volumetric Probe (dynamic objects fallback): FP16 PSNR={psnr_probe:.2f} dB")


def export_and_verify_onnx(decoder: NpuConvDecoder, onnx_path: str):
    import onnxruntime as ort

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    dec_cpu = NpuConvDecoder().cpu()
    dec_cpu.load_state_dict({k: v.detach().cpu() for k, v in decoder.state_dict().items()})
    dec_cpu.eval()

    dummy = torch.randn(1, 32, 180, 320, dtype=torch.float32)
    torch.onnx.export(
        dec_cpu, dummy, onnx_path,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        opset_version=17, do_constant_folding=True,
    )

    test_in = np.random.randn(1, 32, 96, 168).astype(np.float32)
    with torch.no_grad():
        ref = dec_cpu(torch.from_numpy(test_in)).numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    got = sess.run(["output"], {"input": test_in})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"  [ONNX] Exported {onnx_path} ({os.path.getsize(onnx_path) / 1024.0:.1f} KB), verified max_abs_err={max_diff:.2e}")


def sample_tod_conditions(pt: VectorizedPathTracer, n_pts: int, device: torch.device):
    if pt.has_tod_sun:
        r = torch.rand(n_pts, device=device)
        hours = 5.0 + torch.rand(n_pts, device=device) * 15.0
        m_def = (r >= 0.70) & (r < 0.85)
        hours[m_def] = 10.2 + (torch.rand(int(m_def.sum().item()), device=device) - 0.5) * 0.5
        m_dawn = (r >= 0.85) & (r < 0.90)
        hours[m_dawn] = 6.0 + torch.rand(int(m_dawn.sum().item()), device=device) * 1.2
        m_sunset = (r >= 0.90) & (r < 0.95)
        hours[m_sunset] = 16.8 + torch.rand(int(m_sunset.sum().item()), device=device) * 1.2
        m_night = (r >= 0.95)
        hours[m_night] = 19.0 + torch.rand(int(m_night.sum().item()), device=device) * 1.0
        sun_dir, sun_rad, sky_rad = compute_tod_lighting_torch(hours)
    else:
        sun_dir = torch.tensor([[0.0, 1.0, 0.0]], device=device).expand(n_pts, 3)
        sun_rad = torch.zeros((n_pts, 3), device=device)
        sky_rad = torch.tensor([pt.sky_miss], dtype=torch.float32, device=device).expand(n_pts, 3)

    tod_feat = torch.cat([sun_dir, sun_rad / 3.5, sky_rad[:, 0:1], sky_rad[:, 2:3]], dim=-1)
    return sun_dir, sun_rad, sky_rad, tod_feat


def ensure_layout_json(scene_name: str, layout_dir: str, exe_path: str) -> str:
    os.makedirs(layout_dir, exist_ok=True)
    path = os.path.join(layout_dir, f"{scene_name}_layout.json")
    stale = (not os.path.exists(path)) or (
        os.path.exists(exe_path) and os.path.getmtime(exe_path) > os.path.getmtime(path)
    )
    if stale:
        print(f"  Exporting exact C++ UV2 Lightmap layout via {exe_path} ...")
        subprocess.run(
            [exe_path, "--headless", "--scene", scene_name, "--export-gi-layout", path],
            check=True,
        )
    return path


def train_scene(scene_name: str, out_dir: str, layout_dir: str, exe_path: str,
                spp: int, epochs: int, pools: int, val_spp: int, device: torch.device):
    print(f"\n================ Training Hybrid UV2 Lightmap PRT + 3D Probe GI: {scene_name} ================")
    t0 = time.time()
    layout_path = ensure_layout_json(scene_name, layout_dir, exe_path)
    pt = VectorizedPathTracer(scene_name, layout_path, device)

    # 1. Clean 2048-SPP stratified validation set (honest Lightmass-grade reference)
    n_val_req = 10000 if pt.has_tod_sun else 8192
    print(f"  Tracing clean validation set ({n_val_req} pts x {val_spp} stratified spp x 4 bounces)...")
    v_pos, v_nrm, val_uv2 = pt.sample_uv2_charts(random_uniform_count=n_val_req, verbose=True)
    v_sd, v_sr, v_sky, v_tod = sample_tod_conditions(pt, v_pos.shape[0], device)
    val_y = pt.trace_indirect_irradiance(v_pos, v_nrm, v_sd, v_sr, v_sky, spp=val_spp, max_bounces=4)
    val_p, val_n = normalize_pos_and_normal(v_pos, v_nrm, pt.aabb_center, pt.aabb_half)
    print(f"  Clean val set ready in {time.time() - t0:.2f}s "
          f"(GI mean={val_y.mean(dim=0).tolist()}, max={val_y.max().item():.2f})")

    # 2. Texel-jittered Noise2Noise online pools covering 100% of every chart texel!
    samples_per_texel = 4 if pt.has_tod_sun else 8
    refresh_every = max(1, epochs // max(1, pools))
    total_pools = (epochs + refresh_every - 1) // refresh_every
    active_texels = int((pt.chart_id_map >= 0).sum().item())
    print(f"  UV2 Noise2Noise schedule: {total_pools} fresh pools x {samples_per_texel}x jittered/texel "
          f"(~{active_texels * samples_per_texel} pts/pool x {spp} stratified spp)")

    model = HybridUv2NeuralGi(lm_res=pt.atlas_res, chart_id_map=pt.chart_id_map,
                              visible_texel_map=pt.visible_texel_map, tri_res=TRI_RES).to(device)
    probe_params = list(model.xy_pyr) + list(model.xz_pyr) + list(model.yz_pyr)
    opt = torch.optim.AdamW([
        {"params": [model.lm0, model.lm1, model.lm2], "lr": 6.0e-3, "weight_decay": 4e-4},
        {"params": probe_params, "lr": 4.0e-3, "weight_decay": 4e-4},
        {"params": model.decoder.parameters(), "lr": 3.0e-3, "weight_decay": 1.5e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)

    batch_size = 4096
    t_train = time.time()
    uv2_smooth_w = 0.085 if scene_name == "cornell" else 0.16
    probe_reg_w = 0.06
    denoise_ep = int(epochs * 0.85)
    tr_p = tr_n = tr_uv2 = tr_tod = tr_y = None
    pool_idx = 0
    trace_sec_total = 0.0

    for ep in range(1, epochs + 1):
        if ep == denoise_ep:
            # Intra-chart surface-space denoise (zero seam bleed!) followed by decoder + lightmap polish
            model.denoise_lightmap_intrachart(radius=2, sigma=1.15)
            print(f"  [Denoise] Applied intra-chart surface-space filter at epoch {ep}/{epochs} (zero seam bleed!)")
        if tr_p is None or ((ep - 1) % refresh_every == 0):
            pool_idx += 1
            t_tr = time.time()
            pos, nrm, tr_uv2 = pt.sample_uv2_charts(samples_per_texel=samples_per_texel, verbose=False)
            sd, sr, sky, tr_tod = sample_tod_conditions(pt, pos.shape[0], device)
            tr_y = pt.trace_indirect_irradiance(pos, nrm, sd, sr, sky, spp=spp, max_bounces=4)
            tr_p, tr_n = normalize_pos_and_normal(pos, nrm, pt.aabb_center, pt.aabb_half)
            trace_sec_total += (time.time() - t_tr)

        # Gentle ramp of UV2 features over first 10% epochs so shared MLP learns global lighting first
        prog = float(ep - 1) / float(max(1, epochs - 1))
        model.lm_alpha = min(1.0, 0.25 + 0.75 * min(1.0, prog / 0.12))

        model.train()
        order = torch.randperm(tr_p.shape[0], device=device)
        loss_sum = 0.0
        steps = 0
        for i in range(0, tr_p.shape[0], batch_size):
            b = order[i:i + batch_size]
            pb, nb, uv2b, todb, yb = tr_p[b], tr_n[b], tr_uv2[b], tr_tod[b], tr_y[b]

            # Primary Static Path: UV2 Lightmap Neural PRT (unbiased Noise2Noise weighted L2)
            pred_uv2 = model.forward_uv2(pb, nb, uv2b, todb, use_fp16=False)
            rel_denom = (pred_uv2.detach().clamp(min=0.0) ** 2 + 0.015)
            loss_uv2 = ((pred_uv2 - yb) ** 2 / rel_denom).mean() + 0.55 * F.mse_loss(pred_uv2, yb)

            # Joint Dynamic Fallback Path: 3D Volumetric Tri-Plane Probe (on 25% slice, shares decoder!)
            k_sub = max(256, pb.shape[0] // 4)
            pred_pr = model.forward_probe(pb[:k_sub], nb[:k_sub], todb[:k_sub], use_fp16=False)
            rel_d_pr = (pred_pr.detach().clamp(min=0.0) ** 2 + 0.015)
            loss_probe = ((pred_pr - yb[:k_sub]) ** 2 / rel_d_pr).mean() + 0.55 * F.mse_loss(pred_pr, yb[:k_sub])

            loss = (
                loss_uv2
                + uv2_smooth_w * model.uv2_chart_smoothness_loss()
                + 0.22 * loss_probe
                + probe_reg_w * model.probe_regularization_loss()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss_uv2.item()
            steps += 1
        sched.step()

        if ep == 1 or ep % max(1, epochs // 6) == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vp = model.forward_uv2(val_p, val_n, val_uv2, v_tod, use_fp16=True)
                v_psnr = 10.0 * math.log10(1.0 / max(F.mse_loss(vp, val_y).item(), 1e-8))
                vpp = model.forward_probe(val_p, val_n, v_tod, use_fp16=True)
                vp_psnr = 10.0 * math.log10(1.0 / max(F.mse_loss(vpp, val_y).item(), 1e-8))
            print(f"  Epoch {ep:3d}/{epochs} (pool {pool_idx:2d}/{total_pools}) "
                  f"| uv2_loss={loss_sum / max(steps, 1):.5f} | UV2_val_PSNR={v_psnr:.2f} dB | Probe_PSNR={vp_psnr:.2f} dB")

    model.lm_alpha = 1.0
    # Final gentle intra-chart micro-polish (sigma=0.75) removes any last-epoch SGD grain while preserving edges
    model.denoise_lightmap_intrachart(radius=1, sigma=0.75)
    print(f"  Training complete in {time.time() - t_train:.2f}s (online path tracing={trace_sec_total:.2f}s)")
    evaluate_quantization_metrics(model, val_p, val_n, val_uv2, v_tod, val_y)

    os.makedirs(out_dir, exist_ok=True)
    mnrw_path = os.path.join(out_dir, f"default_{scene_name}_gi.mnrw")
    onnx_path = os.path.join(out_dir, f"default_{scene_name}_gi.onnx")

    n_floats = model.export_mnrw(mnrw_path)
    print(f"  [MNRW] Exported {mnrw_path} ({n_floats} floats = {os.path.getsize(mnrw_path) / 1024.0:.1f} KB)")
    export_and_verify_onnx(model.decoder, onnx_path)


def main():
    parser = argparse.ArgumentParser(description="Train Hybrid UV2 Lightmap Neural PRT + 3D Probe TOD GI")
    parser.add_argument("--scene", choices=["cornell", "sponza", "all"], default="all")
    parser.add_argument("--out-dir", default="assets/weights")
    parser.add_argument("--layout-dir", default="captures/uv2_layouts")
    parser.add_argument("--exe", default="build/windows/Release/MobileNeuralRenderer.exe")
    parser.add_argument("--spp", type=int, default=64, help="Stratified rays per sample in each Noise2Noise pool")
    parser.add_argument("--pools", type=int, default=16, help="Number of independent online path-traced pools")
    parser.add_argument("--val-spp", type=int, default=2048, help="Stratified SPP for clean validation ground truth")
    parser.add_argument("--epochs", type=int, default=112)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    scenes = ["cornell", "sponza"] if args.scene == "all" else [args.scene]
    for sc in scenes:
        train_scene(sc, args.out_dir, args.layout_dir, args.exe, args.spp, args.epochs, args.pools, args.val_spp, device)


if __name__ == "__main__":
    main()
