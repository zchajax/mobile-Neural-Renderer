"""GPU Monte Carlo Path Tracer & Hybrid GPU Tri-Plane + NPU Conv1x1 Relightable TOD Neural GI Trainer.

Architecture (Mobile-First Heterogeneous GPU + NPU):
  1. GPU Pack (gi_pack.comp): samples 3 compact 64x64 RGBA16F Tri-Plane PRT spatial feature textures
     (96 KB total, hardware bilinear filtered in mobile GPU texture cache!) and concatenates
     [pos(3), normal(3), sin(pi*p)(3), cos(pi*p)(3), triXY(4), triXZ(4), triYZ(4),
      sunDir(3), sunRad/3.5(3), skyRad.r(1), skyRad.b(1)] -> NCHW [1, 32, H, W] (32-ch NPU-aligned!).
  2. NPU Inference (default_<scene>_gi.onnx) OR GPU Fallback (gi_fallback_mlp.comp):
     100% pure Conv2d(1x1) + ReLU + Add Residual MLP (32 -> 64 -> 64 -> 64 -> 3, ~41.5 KB, zero Gather!).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mnr_format import save_mnrw

TRI_RES = 64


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


# ==============================================================================
# 1. Exact Scene Geometry Matching src/scene/Scene.cpp (OBBs + Cylinders + Spheres)
# ==============================================================================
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
    """Pure-PyTorch vectorized GPU Monte Carlo path tracer with NEE & buried-sample rejection."""

    def __init__(self, scene_name: str, device: torch.device):
        self.scene_name = scene_name
        self.device = device
        self.obbs: List[ObbPrimitive] = []
        self.cylinders: List[CylinderPrimitive] = []
        self.spheres: List[SpherePrimitive] = []

        if scene_name == "cornell":
            self._build_cornell_box()
        elif scene_name == "sponza":
            self._build_sponza_atrium()
        else:
            raise ValueError(f"Unsupported scene: {scene_name}")

        self._upload_to_device()

    def _build_cornell_box(self):
        # Exact match with Scene::BuildCornellBoxScene() in src/scene/Scene.cpp
        self.aabb_center = (0.0, 2.6, 0.0)
        self.aabb_half = (2.8, 2.7, 2.8)
        S, H, T = 5.4, 5.2, 0.2
        white = (0.84, 0.83, 0.80)
        red = (0.78, 0.14, 0.12)
        green = (0.14, 0.65, 0.22)
        light_emit = (60.0, 56.5, 50.5)

        self.obbs = [
            ObbPrimitive((0.0, -T * 0.5, 0.0), (S + T * 2, T, S + T), 0.0, white),        # Floor (y=0)
            ObbPrimitive((0.0, H + T * 0.5, 0.0), (S + T * 2, T, S + T), 0.0, white),     # Ceiling (y=5.2)
            ObbPrimitive((0.0, H * 0.5, -S * 0.5), (S + T * 2, H, T), 0.0, white),        # Back wall (z=-2.6)
            ObbPrimitive((-S * 0.5, H * 0.5, 0.0), (T, H, S), 0.0, red),                  # Left red wall (x=-2.6)
            ObbPrimitive((S * 0.5, H * 0.5, 0.0), (T, H, S), 0.0, green),                 # Right green wall (x=+2.6)
            ObbPrimitive((0.0, H - 0.04, -0.1), (1.7, 0.08, 1.5), 0.0, (1.0, 0.95, 0.86), light_emit),
            ObbPrimitive((-0.95, 1.65, -0.85), (1.55, 3.30, 1.55), 19.0, white),          # Tall block
            ObbPrimitive((0.95, 0.82, 0.65), (1.55, 1.64, 1.55), -21.0, white),           # Short block
        ]
        self.cylinders = []
        self.spheres = [
            SpherePrimitive((0.95, 1.64 + 0.58, 0.65), 0.58, (0.75, 0.76, 0.78)),
            SpherePrimitive((-1.25, 0.60, 1.25), 0.60, (0.76, 0.90, 0.95)),
        ]
        self.area_light_center = (0.0, H - 0.085, -0.1)
        self.area_light_size = (1.7, 1.5)
        self.area_light_radiance = light_emit
        self.has_tod_sun = False
        self.sky_miss = (0.035, 0.045, 0.065)

    def _build_sponza_atrium(self):
        # Exact 1:1 geometric match with Scene::BuildSponzaAtriumScene() in src/scene/Scene.cpp
        self.aabb_center = (0.0, 4.0, 0.0)
        self.aabb_half = (9.2, 4.2, 5.7)
        limestone = (0.86, 0.80, 0.71)
        dark_stone = (0.64, 0.59, 0.52)
        trim_stone = (0.94, 0.90, 0.83)
        banner_red = (0.82, 0.22, 0.18)
        banner_blue = (0.20, 0.36, 0.76)
        banner_green = (0.20, 0.58, 0.34)
        lantern_emit = (2.6, 1.4, 0.55)

        self.obbs = [
            ObbPrimitive((0.0, -0.125, 0.0), (18.0, 0.25, 11.0), 0.0, limestone),  # Courtyard floor
            ObbPrimitive((9.0, 4.2, 0.0), (0.5, 8.4, 11.2), 0.0, limestone),       # East wall
            ObbPrimitive((-9.0, 4.2, 0.0), (0.5, 8.4, 11.2), 0.0, limestone),      # West wall
            ObbPrimitive((0.0, 4.2, -5.5), (18.2, 8.4, 0.4), 0.0, dark_stone),     # North aisle wall
            ObbPrimitive((0.0, 4.2, 5.5), (18.2, 8.4, 0.4), 0.0, dark_stone),      # South aisle wall
            ObbPrimitive((6.8, 0.45, 0.0), (1.8, 0.9, 1.8), 0.0, trim_stone),      # Pedestal
        ]
        self.cylinders = []
        for side in (-1, 1):
            col_z = side * 3.1
            aisle_z = side * 4.3
            # 2nd-floor gallery slab, parapet railing, roof overhang
            self.obbs.append(ObbPrimitive((0.0, 3.7, aisle_z), (17.6, 0.42, 2.5), 0.0, limestone))
            self.obbs.append(ObbPrimitive((0.0, 4.35, col_z), (17.4, 0.90, 0.28), 0.0, trim_stone))
            self.obbs.append(ObbPrimitive((0.0, 7.65, aisle_z), (17.8, 0.55, 2.8), 0.0, dark_stone))
            for i in range(6):
                x = -6.5 + i * 2.6
                # Ground plinth + exact ground cylinder + ground capital
                self.obbs.append(ObbPrimitive((x, 0.22, col_z), (0.88, 0.44, 0.88), 0.0, trim_stone))
                self.cylinders.append(CylinderPrimitive((x, 1.95, col_z), 0.34, 3.4, limestone))
                self.obbs.append(ObbPrimitive((x, 3.55, col_z), (0.92, 0.30, 0.92), 0.0, trim_stone))
                # Exact upper cylinder (r=0.34*0.85, h=3.4*0.92) + upper capital
                self.cylinders.append(CylinderPrimitive((x, 5.85, col_z), 0.34 * 0.85, 3.4 * 0.92, limestone))
                self.obbs.append(ObbPrimitive((x, 7.35, col_z), (0.86, 0.28, 0.86), 0.0, trim_stone))
                if i < 5:
                    bx = x + 1.3
                    b_col = banner_red if (i % 3 == 0) else (banner_blue if (i % 3 == 1) else banner_green)
                    self.obbs.append(ObbPrimitive((bx, 2.45, side * 2.88), (1.15, 3.05, 0.05), 0.0, b_col))
                    self.obbs.append(ObbPrimitive((bx, 3.45, col_z), (1.75, 0.45, 0.45), 0.0, trim_stone))

        self.spheres = []
        for i in range(4):
            lx = -4.0 + i * 2.8
            lz = -2.4 if (i % 2 == 0) else 2.4
            self.obbs.append(ObbPrimitive((lx, 0.65, lz), (0.42, 1.3, 0.42), 0.0, dark_stone))
            self.spheres.append(SpherePrimitive((lx, 1.55, lz), 0.21, (1.0, 0.82, 0.42), lantern_emit))

        self.area_light_center = None
        self.has_tod_sun = True
        self.sky_miss = (0.20, 0.31, 0.48)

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
    def is_buried_in_other_solid(self, pts: torch.Tensor, self_kind: str, self_idx: int) -> torch.Tensor:
        """Returns bool mask [K]: True if point lies strictly inside any OTHER solid primitive."""
        K = pts.shape[0]
        buried = torch.zeros(K, dtype=torch.bool, device=pts.device)

        # Check all OBBs (except self)
        rel = pts[:, None, :] - self.obb_c[None, :, :]  # [K, M, 3]
        pl = torch.einsum("kmj,mij->kmi", rel, self.obb_Rt)
        # Slightly inflated margin (0.008m) rejects flush/overlapping seam points cleanly
        in_obb = (pl.abs() < (self.obb_h[None, :, :] + 0.008)).all(dim=-1)  # [K, M]
        if self_kind == "obb":
            in_obb[:, self_idx] = False
        buried |= in_obb.any(dim=-1)

        # Check all Cylinders (except self)
        if self.cyl_c is not None:
            dx = pts[:, None, 0] - self.cyl_c[None, :, 0]
            dy = (pts[:, None, 1] - self.cyl_c[None, :, 1]).abs()
            dz = pts[:, None, 2] - self.cyl_c[None, :, 2]
            in_cyl = ((dx * dx + dz * dz) < ((self.cyl_r[None, :] + 0.012) ** 2)) & (dy < (self.cyl_hh[None, :] + 0.008))
            if self_kind == "cyl":
                in_cyl[:, self_idx] = False
            buried |= in_cyl.any(dim=-1)

        # Check all Spheres (except self)
        if self.sph_c is not None:
            d2 = ((pts[:, None, :] - self.sph_c[None, :, :]) ** 2).sum(dim=-1)
            in_sph = d2 < ((self.sph_r[None, :] + 0.008) ** 2)
            if self_kind == "sph":
                in_sph[:, self_idx] = False
            buried |= in_sph.any(dim=-1)

        return buried

    @torch.no_grad()
    def intersect(self, ro: torch.Tensor, rd: torch.Tensor, max_t: float = 1e4):
        """Exterior-only front-face ray intersection against all OBBs, Cylinders, and Spheres."""
        B = ro.shape[0]
        INF = 1e6

        # 1. OBBs (exterior front-face only: t_enter > 1e-4 prevents dark interior back-face self-hits!)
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

        # 2. Vertical Cylinders (exact exterior hits)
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

        # 3. Spheres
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

    @torch.no_grad()
    def sample_cosine_hemisphere(self, n: torch.Tensor) -> torch.Tensor:
        B = n.shape[0]
        u1 = torch.rand(B, device=n.device)
        u2 = torch.rand(B, device=n.device)
        r = torch.sqrt(u1)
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
    def eval_direct_nee(self, pos: torch.Tensor, n: torch.Tensor,
                        sun_dir: torch.Tensor | None = None,
                        sun_rad: torch.Tensor | None = None) -> torch.Tensor:
        B = pos.shape[0]
        dev = pos.device
        out = torch.zeros((B, 3), device=dev)

        if self.area_light_center is not None:
            # 4-sample stratified area-light NEE cuts Cornell Box MC noise by 4x!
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
                    light_cos = (-L[:, 1]).clamp(min=0.0)
                    vis_mask = (ndotl > 1e-4) & (light_cos > 1e-4)
                    if vis_mask.any():
                        hit, ht, _, _, _, _ = self.intersect(pos + n * 1e-3, L, max_t=100.0)
                        unoccluded = (~hit) | (ht >= (dist - 0.12))
                        geom = (ndotl * light_cos * area) / (math.pi * dist2 + 0.05)
                        out += 0.25 * rad * (geom * (vis_mask & unoccluded).float())[:, None]

        if self.has_tod_sun and sun_dir is not None and sun_rad is not None:
            ndotl = (n * sun_dir).sum(dim=-1).clamp(min=0.0)
            has_sun = (sun_rad.sum(dim=-1) > 1e-4) & (ndotl > 1e-4)
            if has_sun.any():
                hit, _, _, _, _, _ = self.intersect(pos + n * 1e-3, sun_dir, max_t=100.0)
                vis = (~hit) & has_sun
                out += (sun_rad * (0.88 / math.pi)) * (ndotl * vis.float())[:, None]

            # All 4 corridor pedestal lanterns (localized cozy warm pools matched 1:1 with gbuffer_pbr.frag!)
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
                                  spp: int = 256, max_bounces: int = 4, batch_rays: int = 131072) -> torch.Tensor:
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
            rd = self.sample_cosine_hemisphere(n0)
            throughput = torch.ones((C * spp, 3), device=dev)
            radiance = torch.zeros((C * spp, 3), device=dev)
            alive = torch.ones((C * spp,), dtype=torch.bool, device=dev)

            for bounce in range(max_bounces):
                if not alive.any():
                    break
                hit, _, hp, hn, halb, hemit = self.intersect(ro, rd)

                missed = alive & (~hit)
                if missed.any():
                    radiance += torch.where(missed[:, None], throughput * sky0, torch.zeros_like(radiance))

                hit_alive = alive & hit
                is_emitter = hemit.sum(dim=-1) > 1e-3

                if bounce >= 1:
                    em_hit = hit_alive & is_emitter
                    if em_hit.any():
                        radiance += torch.where(em_hit[:, None], throughput * hemit * 0.12, torch.zeros_like(radiance))

                surf_hit = hit_alive & (~is_emitter)
                if surf_hit.any():
                    direct_over_pi = self.eval_direct_nee(hp, hn, sd0, sr0)
                    contrib = throughput * halb * direct_over_pi
                    radiance += torch.where(surf_hit[:, None], contrib, torch.zeros_like(radiance))

                    throughput = throughput * halb
                    ro = hp + hn * 3e-3
                    rd = self.sample_cosine_hemisphere(hn)

                alive = surf_hit

            radiance = torch.clamp(radiance, 0.0, 12.0)
            accum[s:e] = radiance.view(C, spp, 3).mean(dim=1)

        return accum

    @torch.no_grad()
    def sample_scene_surfaces(self, num_points: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Area-weighted exterior surface sampling with strict buried/intersecting point rejection."""
        dev = self.device
        face_areas = []
        face_specs = []
        for idx, o in enumerate(self.obbs):
            if sum(o.emissive) > 1e-3:
                continue
            sx, sy, sz = o.scale
            areas = [sx * sy, sx * sy, sy * sz, sy * sz, sx * sz, sx * sz]
            for f in range(6):
                w = areas[f] * (2.2 if (self.scene_name == "cornell" and idx >= 6) else 1.0)
                face_areas.append(w)
                face_specs.append(("obb", idx, f))
        for idx, cy in enumerate(self.cylinders):
            face_areas.append(2.0 * math.pi * cy.radius * cy.height * 1.4)
            face_specs.append(("cyl", idx, 0))
        for idx, sp in enumerate(self.spheres):
            if sum(sp.emissive) > 1e-3:
                continue
            face_areas.append(4.0 * math.pi * sp.radius * sp.radius * 1.5)
            face_specs.append(("sph", idx, 0))

        probs = np.array(face_areas, dtype=np.float64)
        probs /= probs.sum()
        counts = np.random.multinomial(num_points, probs)

        pts_list = []
        nrm_list = []
        rejected_buried = 0
        face_normals = [
            (0, 0, 1), (0, 0, -1), (1, 0, 0),
            (-1, 0, 0), (0, 1, 0), (0, -1, 0)
        ]

        for spec, cnt in zip(face_specs, counts):
            if cnt == 0:
                continue
            kind, idx, f = spec
            if kind == "obb":
                o = self.obbs[idx]
                u = torch.rand(cnt, device=dev) * 2.0 - 1.0
                v = torch.rand(cnt, device=dev) * 2.0 - 1.0
                hx, hy, hz = o.scale[0] * 0.5, o.scale[1] * 0.5, o.scale[2] * 0.5
                if f == 0:   lp = torch.stack([u * hx, v * hy, torch.full_like(u, hz)], dim=-1)
                elif f == 1: lp = torch.stack([u * hx, v * hy, torch.full_like(u, -hz)], dim=-1)
                elif f == 2: lp = torch.stack([torch.full_like(u, hx), u * hy, v * hz], dim=-1)
                elif f == 3: lp = torch.stack([torch.full_like(u, -hx), u * hy, v * hz], dim=-1)
                elif f == 4: lp = torch.stack([u * hx, torch.full_like(u, hy), v * hz], dim=-1)
                else:        lp = torch.stack([u * hx, torch.full_like(u, -hy), v * hz], dim=-1)

                R = self.obb_R[idx]
                c = self.obb_c[idx]
                wp = lp @ R.T + c[None, :]
                ln = torch.tensor(face_normals[f], dtype=torch.float32, device=dev)
                wn = (ln @ R.T)[None, :].expand(cnt, 3)

                if self.scene_name == "cornell":
                    keep = (wp[:, 0].abs() <= 2.65) & (wp[:, 1] >= -0.02) & (wp[:, 1] <= 5.22) & (wp[:, 2] >= -2.65) & (wp[:, 2] <= 2.75)
                    if idx == 0: keep &= (wn[:, 1] > 0.5)
                    elif idx == 1: keep &= (wn[:, 1] < -0.5)
                    elif idx == 2: keep &= (wn[:, 2] > 0.5)
                    elif idx == 3: keep &= (wn[:, 0] > 0.5)
                    elif idx == 4: keep &= (wn[:, 0] < -0.5)
                    elif idx >= 6: keep &= (wn[:, 1] > -0.5)  # Skip bottom face resting on floor
                    wp, wn = wp[keep], wn[keep]
                elif self.scene_name == "sponza":
                    keep = (wp[:, 0].abs() <= 8.80) & (wp[:, 1] >= -0.02) & (wp[:, 1] <= 8.05) & (wp[:, 2].abs() <= 5.35)
                    if idx == 0: keep &= (wn[:, 1] > 0.5)
                    elif idx == 1: keep &= (wn[:, 0] < -0.5)
                    elif idx == 2: keep &= (wn[:, 0] > 0.5)
                    elif idx == 3: keep &= (wn[:, 2] > 0.5)
                    elif idx == 4: keep &= (wn[:, 2] < -0.5)
                    wp, wn = wp[keep], wn[keep]
            elif kind == "cyl":
                cy = self.cylinders[idx]
                ang = torch.rand(cnt, device=dev) * (2.0 * math.pi)
                y = (torch.rand(cnt, device=dev) * 2.0 - 1.0) * (cy.height * 0.5)
                wn = torch.stack([torch.cos(ang), torch.zeros_like(ang), torch.sin(ang)], dim=-1)
                c = torch.tensor(cy.center, dtype=torch.float32, device=dev)
                wp = c[None, :] + torch.stack([wn[:, 0] * cy.radius, y, wn[:, 2] * cy.radius], dim=-1)
            else:
                sp = self.spheres[idx]
                z = torch.rand(cnt, device=dev) * 2.0 - 1.0
                phi = torch.rand(cnt, device=dev) * (2.0 * math.pi)
                r = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
                wn = torch.stack([r * torch.cos(phi), z, r * torch.sin(phi)], dim=-1)
                c = torch.tensor(sp.center, dtype=torch.float32, device=dev)
                wp = c[None, :] + wn * sp.radius

            if wp.shape[0] == 0:
                continue

            # CRITICAL: Reject any surface point buried inside another intersecting solid
            # (e.g. parapet wall inside upper columns, floor under blocks/plinths)!
            buried = self.is_buried_in_other_solid(wp + wn * 0.004, kind, idx) | \
                     self.is_buried_in_other_solid(wp + wn * 0.025, kind, idx)
            rejected_buried += int(buried.sum().item())
            valid = ~buried
            if valid.any():
                pts_list.append(wp[valid])
                nrm_list.append(wn[valid])

        print(f"  Rejected {rejected_buried} buried/intersecting seam points (zero shadow-leak contamination!)")
        return torch.cat(pts_list, dim=0), torch.cat(nrm_list, dim=0)


# ==============================================================================
# 2. Hybrid GPU Tri-Plane (3x 64x64x4) + NPU Pure Conv1x1 Residual MLP (32->64->64->64->3)
# ==============================================================================
class NpuConvDecoder(nn.Module):
    """Pure Conv2d(1x1) + ReLU + Add decoder (32->64->64->64->3 = 41.5 KB) exported to .onnx."""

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


class TriPlaneNeuralGi(nn.Module):
    """Jointly trains GPU Tri-Plane PRT textures (96 KB FP16) + NPU Conv1x1 TOD MLP (41.5 KB)."""

    def __init__(self, res: int = TRI_RES):
        super().__init__()
        self.res = res
        # Zero init so Tri-Planes start perfectly smooth and only grow where real GI/PRT variation exists
        self.tri_xy = nn.Parameter(torch.zeros(1, 4, res, res))
        self.tri_xz = nn.Parameter(torch.zeros(1, 4, res, res))
        self.tri_yz = nn.Parameter(torch.zeros(1, 4, res, res))
        self.decoder = NpuConvDecoder()

    def encode_32(self, p: torch.Tensor, n: torch.Tensor, tod_feat: torch.Tensor,
                  use_fp16_planes: bool = False) -> torch.Tensor:
        """Exact mathematical match to shaders/gi_pack.comp (32 channels, align_corners=False)."""
        pi = math.pi
        s1 = torch.sin(pi * p)
        c1 = torch.cos(pi * p)

        txy, txz, tyz = self.tri_xy, self.tri_xz, self.tri_yz
        if use_fp16_planes:
            txy = txy.half().float()
            txz = txz.half().float()
            tyz = tyz.half().float()

        # grid_sample expects [1, 1, B, 2] with (u, v) in [-1, 1] -> matches Vulkan texture(p*0.5+0.5)
        g_xy = torch.stack([p[:, 0], p[:, 1]], dim=-1).view(1, 1, -1, 2)
        g_xz = torch.stack([p[:, 0], p[:, 2]], dim=-1).view(1, 1, -1, 2)
        g_yz = torch.stack([p[:, 1], p[:, 2]], dim=-1).view(1, 1, -1, 2)

        f_xy = F.grid_sample(txy, g_xy, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T
        f_xz = F.grid_sample(txz, g_xz, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T
        f_yz = F.grid_sample(tyz, g_yz, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T

        return torch.cat([p, n, s1, c1, f_xy, f_xz, f_yz, tod_feat], dim=-1)

    def forward(self, p: torch.Tensor, n: torch.Tensor, tod_feat: torch.Tensor,
                use_fp16_planes: bool = False) -> torch.Tensor:
        x = self.encode_32(p, n, tod_feat, use_fp16_planes=use_fp16_planes)
        return self.decoder(x[:, :, None, None]).squeeze(-1).squeeze(-1)

    def tv_smoothness_loss(self) -> torch.Tensor:
        """Combined first-order TV + second-order Laplacian smoothness prevents 64x64 MC texel grain!"""
        loss = torch.tensor(0.0, device=self.tri_xy.device)
        for tp in (self.tri_xy, self.tri_xz, self.tri_yz):
            dx = (tp[:, :, :, 1:] - tp[:, :, :, :-1]).pow(2).mean()
            dy = (tp[:, :, 1:, :] - tp[:, :, :-1, :]).pow(2).mean()
            # 2nd-order Laplacian strongly suppresses pixel-to-pixel checkerboard speckle while preserving linear ramps!
            lap_x = (tp[:, :, :, 2:] - 2.0 * tp[:, :, :, 1:-1] + tp[:, :, :, :-2]).pow(2).mean()
            lap_y = (tp[:, :, 2:, :] - 2.0 * tp[:, :, 1:-1, :] + tp[:, :, :-2, :]).pow(2).mean()
            loss = loss + dx + dy + 2.0 * (lap_x + lap_y)
        return loss

    def export_mnrw(self, path: str) -> int:
        # Export FP16-rounded [H, W, 4] Tri-Planes followed by exact MLP weights matching gi_fallback_mlp.comp
        def pack_plane(tp: torch.Tensor) -> List[float]:
            t16 = tp.detach().cpu().to(torch.float16).to(torch.float32)[0]  # [4, H, W]
            return t16.permute(1, 2, 0).contiguous().view(-1).tolist()      # [H, W, 4] RGBA

        d = self.decoder
        tensors = [
            ("tri_xy", pack_plane(self.tri_xy)),
            ("tri_xz", pack_plane(self.tri_xz)),
            ("tri_yz", pack_plane(self.tri_yz)),
            ("W1", d.c1.weight.detach().cpu().view(-1).tolist()),
            ("b1", d.c1.bias.detach().cpu().view(-1).tolist()),
            ("W2", d.c2.weight.detach().cpu().view(-1).tolist()),
            ("b2", d.c2.bias.detach().cpu().view(-1).tolist()),
            ("W3", d.c3.weight.detach().cpu().view(-1).tolist()),
            ("b3", d.c3.bias.detach().cpu().view(-1).tolist()),
            ("W4", d.c4.weight.detach().cpu().view(-1).tolist()),
            ("b4", d.c4.bias.detach().cpu().view(-1).tolist()),
        ]
        return save_mnrw(path, tensors)


def normalize_pos_and_normal(pos: torch.Tensor, normal: torch.Tensor,
                             center: Tuple[float, float, float],
                             half_extent: Tuple[float, float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
    c = torch.tensor(center, dtype=torch.float32, device=pos.device)[None, :]
    inv_h = torch.tensor([1.0 / h for h in half_extent], dtype=torch.float32, device=pos.device)[None, :]
    p = torch.clamp((pos - c) * inv_h, -1.0, 1.0)
    n = F.normalize(normal, dim=-1)
    return p, n


def evaluate_quantization_metrics(model: TriPlaneNeuralGi, val_p: torch.Tensor, val_n: torch.Tensor,
                                  val_tod: torch.Tensor, val_y: torch.Tensor):
    model.eval()
    with torch.no_grad():
        x32 = model.encode_32(val_p, val_n, val_tod, use_fp16_planes=True)  # Reflects actual GPU RGBA16F Tri-Planes!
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

    print(f"  [Eval] FP16-TriPlane + NPU TOD MLP: FP32 PSNR={psnr32:.2f} dB (MAE={mae32:.4f}) | FP16 PSNR={psnr16:.2f} dB | INT8-W PSNR={psnr8:.2f} dB")


def export_and_verify_onnx(decoder: NpuConvDecoder, onnx_path: str):
    import onnxruntime as ort

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    dec_cpu = NpuConvDecoder().cpu()
    dec_cpu.load_state_dict({k: v.detach().cpu() for k, v in decoder.state_dict().items()})
    dec_cpu.eval()

    dummy = torch.randn(1, 32, 180, 320, dtype=torch.float32)
    torch.onnx.export(
        dec_cpu,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "height", 3: "width"}},
        opset_version=17,
        do_constant_folding=True,
    )

    test_in = np.random.randn(1, 32, 96, 168).astype(np.float32)
    with torch.no_grad():
        ref = dec_cpu(torch.from_numpy(test_in)).numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    got = sess.run(["output"], {"input": test_in})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"  [ONNX] Exported {onnx_path} ({os.path.getsize(onnx_path) / 1024.0:.1f} KB), verified max_abs_err={max_diff:.2e}")


def sample_tod_conditions(pt: VectorizedPathTracer, n_pts: int, device: torch.device):
    """Build per-sample (sun_dir, sun_rad, sky_rad, tod_feat[8]) covering full 5:00..20:00 TOD arc."""
    if pt.has_tod_sun:
        # Stratified TOD sampling:
        #   70% uniform continuous [5.0, 20.0]
        #   15% anchored on default static hour 10.2 (+/- 0.25h) so TOD-Off stays razor-sharp
        #   15% focused on rapid-transition Dawn [6.0, 7.2], Sunset [16.8, 18.0], and Night [19.0, 20.0]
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
        # Indoor scene (Cornell Box): constant neutral conditioning channels
        sun_dir = torch.tensor([[0.0, 1.0, 0.0]], device=device).expand(n_pts, 3)
        sun_rad = torch.zeros((n_pts, 3), device=device)
        sky_rad = torch.tensor([pt.sky_miss], dtype=torch.float32, device=device).expand(n_pts, 3)

    tod_feat = torch.cat([sun_dir, sun_rad / 3.5, sky_rad[:, 0:1], sky_rad[:, 2:3]], dim=-1)
    return sun_dir, sun_rad, sky_rad, tod_feat


def train_scene(scene_name: str, out_dir: str, samples: int, spp: int, epochs: int, device: torch.device):
    print(f"\n================ Training Hybrid Tri-Plane + NPU TOD GI: {scene_name} ================")
    t0 = time.time()
    pt = VectorizedPathTracer(scene_name, device)

    scene_samples = int(samples * 1.6) if pt.has_tod_sun else samples
    scene_spp = max(256, int(spp * 0.75)) if pt.has_tod_sun else spp
    print(f"  Sampling {scene_samples} points (buried-point rejection + {'full 5..20h TOD' if pt.has_tod_sun else 'indoor'}) "
          f"& tracing {scene_spp} spp x 4 bounces on {device}...")
    pos, nrm = pt.sample_scene_surfaces(scene_samples)
    sun_dir, sun_rad, sky_rad, tod_feat = sample_tod_conditions(pt, pos.shape[0], device)
    gt_gi = pt.trace_indirect_irradiance(pos, nrm, sun_dir, sun_rad, sky_rad, spp=scene_spp, max_bounces=4)
    print(f"  Path traced {pos.shape[0]} clean exterior samples in {time.time() - t0:.2f}s "
          f"(GI mean={gt_gi.mean(dim=0).tolist()}, max={gt_gi.max().item():.2f})")

    p_norm, n_norm = normalize_pos_and_normal(pos, nrm, pt.aabb_center, pt.aabb_half)

    perm = torch.randperm(p_norm.shape[0], device=device)
    n_val = max(4096, int(p_norm.shape[0] * 0.08))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_p, tr_n, tr_tod, tr_y = p_norm[tr_idx], n_norm[tr_idx], tod_feat[tr_idx], gt_gi[tr_idx]
    val_p, val_n, val_tod, val_y = p_norm[val_idx], n_norm[val_idx], tod_feat[val_idx], gt_gi[val_idx]

    model = TriPlaneNeuralGi(res=TRI_RES).to(device)
    opt = torch.optim.AdamW([
        {"params": [model.tri_xy, model.tri_xz, model.tri_yz], "lr": 5.0e-3, "weight_decay": 4e-4},
        {"params": model.decoder.parameters(), "lr": 3.0e-3, "weight_decay": 1.5e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=6e-5)

    batch_size = 4096
    t_train = time.time()
    tv_weight = 0.22 if scene_name == "cornell" else 0.08
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(tr_p.shape[0], device=device)
        loss_sum = 0.0
        steps = 0
        for i in range(0, tr_p.shape[0], batch_size):
            b = order[i:i + batch_size]
            pred = model(tr_p[b], tr_n[b], tr_tod[b], use_fp16_planes=False)
            yb = tr_y[b]
            # Tighter dark-corridor relative denominator (+0.012) + gamma perceptual L1 suppresses dark color tint!
            rel_denom = (pred.detach().clamp(min=0.0) ** 2 + 0.012)
            rel_l2 = ((pred - yb) ** 2 / rel_denom).mean()
            gamma_l1 = F.l1_loss(torch.sqrt(pred.clamp(min=0.0) + 1e-4), torch.sqrt(yb + 1e-4))
            loss = rel_l2 + 0.45 * F.mse_loss(pred, yb) + 0.18 * gamma_l1 + tv_weight * model.tv_smoothness_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            steps += 1
        sched.step()
        if ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(f"  Epoch {ep:3d}/{epochs} | train_loss={loss_sum / max(steps, 1):.5f}")

    # Clamp Tri-Planes cleanly into safe FP16 range before export
    with torch.no_grad():
        for tp in (model.tri_xy, model.tri_xz, model.tri_yz):
            tp.clamp_(-6.0, 6.0)

    print(f"  Training complete in {time.time() - t_train:.2f}s")
    evaluate_quantization_metrics(model, val_p, val_n, val_tod, val_y)

    os.makedirs(out_dir, exist_ok=True)
    mnrw_path = os.path.join(out_dir, f"default_{scene_name}_gi.mnrw")
    onnx_path = os.path.join(out_dir, f"default_{scene_name}_gi.onnx")

    n_floats = model.export_mnrw(mnrw_path)
    print(f"  [MNRW] Exported {mnrw_path} ({n_floats} floats = {os.path.getsize(mnrw_path) / 1024.0:.1f} KB)")
    export_and_verify_onnx(model.decoder, onnx_path)


def main():
    parser = argparse.ArgumentParser(description="Train Hybrid GPU Tri-Plane + NPU Conv1x1 TOD Neural GI")
    parser.add_argument("--scene", choices=["cornell", "sponza", "all"], default="all")
    parser.add_argument("--out-dir", default="assets/weights")
    parser.add_argument("--samples", type=int, default=200000)
    parser.add_argument("--spp", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=110)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    scenes = ["cornell", "sponza"] if args.scene == "all" else [args.scene]
    for sc in scenes:
        train_scene(sc, args.out_dir, args.samples, args.spp, args.epochs, device)


if __name__ == "__main__":
    main()
