"""M7-A Zero-Conserving Sparse Anchor GNN (E4_N3_GNN) for DynamicGI_Lab.

Design properties verified by construction (zero runtime oracle cheating):
  1. Strict Zero-Energy Conservation: every graph message is multiplied by proxy visibility
     `vis_proxy` and every anchor/query radiance projection is strictly homogeneous (bias-free)
     in observed visible/propagated/direct transport carriers. When a room is geometrically sealed
     for a lamp (H0=H2=H3=H4=H6=P1=P2=D_unit=0), predicted indirect irradiance is identically 0.
  2. Exact Per-Light Unit-White Linearity: T_l(x) is evaluated under unit-white light and
     combined externally as G_hat(x) = sum_l I_l * T_l(x).
  3. Exact SE(2) Yaw-Rotation & Rigid 3D Translation Invariance of the GNN itself: uses only
     surface normal.y, relative anchor distances, local dot products, and unit-white ratios.
  4. R5 ModelBundle Export: exports static-shape ONNX (IR v9) + manifest.json + SHA-256 +
     FP64 golden tensors verifiable via `MobileNeuralRenderer --model-self-test`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import baselines, dataset, invariance
from .geometry import LabObbScene
from .worlds import _transform_world_rigid


# ---------------------------------------------------------------------------
# Runtime-legal graph packing (100% E6 + SE(2) yaw-rotation invariant)
# ---------------------------------------------------------------------------
def _require_finite(arr: np.ndarray, name: str, nonnegative: bool = False) -> np.ndarray:
    a = np.asarray(arr)
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite values in '{name}'")
    if nonnegative and np.any(a < 0):
        raise ValueError(f"Negative values in '{name}'")
    return a


def pack_gnn_graphs(
    d: Dict[str, np.ndarray],
    g: Dict[str, np.ndarray],
    device: torch.device,
    include_targets: bool = True,
    obs_tag: str = "E4",
    normalize_k_ratio_to_e4: bool = False,
) -> Dict:
    """Packs split observations (feat_E4, l_D_unit) and sparse anchor graph (b3)
    into per-(state, light) tensors for end-to-end differentiable AnchorGNN.

    All inputs are strictly runtime-legal observables already present in
    LabDirectPass + LabTransportPass (zero extra rays, zero oracle labels).
    Strictly validates finiteness, non-negativity, anchor bounds, and canonical
    (state, light, local_qidx) row alignment (fail-closed on any mismatch).
    """
    h0_key = f"h0_{obs_tag}"
    feat_key = f"feat_{obs_tag}"
    n_states, rows, k_deg = g["neighbor"].shape
    a_cnt = int(g[h0_key].shape[1])
    q_cnt = int(rows - a_cnt)
    n_sl = int(g[h0_key].shape[0])
    if n_states <= 0 or q_cnt <= 0 or a_cnt <= 0 or k_deg <= 0:
        raise ValueError(f"Invalid graph dimensions: states={n_states}, rows={rows}, a={a_cnt}, k={k_deg}")
    n_lights = np.asarray(g["n_lights"], dtype=np.int64)
    if n_lights.shape != (n_states,) or np.any(n_lights < 0) or int(n_lights.sum()) != n_sl:
        raise ValueError("Graph n_lights shape/sign/sum does not match h0_E4 slices")
    if len(d["l_q_row_idx"]) != n_sl * q_cnt:
        raise ValueError(f"Light row count {len(d['l_q_row_idx'])} != n_sl*q_cnt ({n_sl*q_cnt})")

    q_pos_raw = _require_finite(d["q_pos"], "q_pos")
    q_nrm_raw = _require_finite(d["q_nrm"], "q_nrm")
    q_alb_raw = _require_finite(d["q_albedo"], "q_albedo", nonnegative=True)
    if q_pos_raw.shape != (n_states * q_cnt, 3) or q_nrm_raw.shape != (n_states * q_cnt, 3) or q_alb_raw.shape != (n_states * q_cnt, 3):
        raise ValueError(f"Query geometry shape mismatch: expected ({n_states * q_cnt}, 3)")

    state_of_sl = np.repeat(np.arange(n_states, dtype=np.int64), n_lights)

    # Always map unique (world_idx, state_idx) pairs in encounter order so arbitrary state orders
    # and non-contiguous world IDs never silently permute query geometry out of sync with graph g!
    if "q_world_idx" in d and "q_state_idx" in d and "q_local_qidx" in d:
        w_ids = np.asarray(d["q_world_idx"], dtype=np.int64)
        s_ids = np.asarray(d["q_state_idx"], dtype=np.int64)
        q_loc = np.asarray(d["q_local_qidx"], dtype=np.int64)
        if w_ids.shape != (n_states * q_cnt,) or s_ids.shape != (n_states * q_cnt,) or q_loc.shape != (n_states * q_cnt,):
            raise ValueError("Query ID array length mismatch")
        if np.any(q_loc < 0) or np.any(q_loc >= q_cnt):
            raise ValueError(f"q_local_qidx out of range [0..{q_cnt - 1}]")
        pairs = list(dict.fromkeys(zip(w_ids.tolist(), s_ids.tolist())))
        if len(pairs) != n_states:
            raise ValueError(f"Unique (q_world_idx, q_state_idx) count {len(pairs)} != graph n_states {n_states}")
        pmap = {k: idx for idx, k in enumerate(pairs)}
        q_st_all = np.array([pmap[(int(w), int(s))] for w, s in zip(w_ids, s_ids)], dtype=np.int64)
    else:
        q_st_all = np.repeat(np.arange(n_states, dtype=np.int64), q_cnt)
        q_loc = np.tile(np.arange(q_cnt, dtype=np.int64), n_states)

    # Verify bijection (state_slot, local_qidx) <-> query row index
    q_row_of_state_loc = np.full((n_states, q_cnt), -1, dtype=np.int64)
    q_row_of_state_loc[q_st_all, q_loc] = np.arange(n_states * q_cnt, dtype=np.int64)
    if np.any(q_row_of_state_loc < 0):
        raise ValueError("Duplicate or missing (state, local_qidx) entry in query table")

    # Strictly validate that light rows follow canonical (state_of_sl, local_qidx=0..q_cnt-1) order
    if n_sl > 0:
        expected_l_q = q_row_of_state_loc[state_of_sl].ravel()
        if not np.array_equal(np.asarray(d["l_q_row_idx"], dtype=np.int64), expected_l_q):
            raise ValueError("l_q_row_idx does not match canonical (state, light, local_qidx) graph order")

    q_pos_sq = np.zeros((n_states, q_cnt, 3), dtype=np.float32)
    q_nrm_sq = np.zeros((n_states, q_cnt, 3), dtype=np.float32)
    q_alb_sq = np.zeros((n_states, q_cnt, 3), dtype=np.float32)
    q_pos_sq[q_st_all, q_loc] = q_pos_raw.astype(np.float32)
    q_nrm_sq[q_st_all, q_loc] = q_nrm_raw.astype(np.float32)
    q_alb_sq[q_st_all, q_loc] = q_alb_raw.astype(np.float32)

    a_pos = _require_finite(g["anchor_pos"], "anchor_pos").astype(np.float32)
    a_nrm = _require_finite(g["anchor_normal"], "anchor_normal").astype(np.float32)
    a_alb = _require_finite(g["anchor_albedo"], "anchor_albedo", nonnegative=True).astype(np.float32)

    r_pos = np.concatenate([a_pos, q_pos_sq], axis=1)  # [S, R, 3]
    r_nrm = np.concatenate([a_nrm, q_nrm_sq], axis=1)  # [S, R, 3]
    r_alb = np.concatenate([a_alb, q_alb_sq], axis=1)  # [S, R, 3]

    nbr = np.asarray(g["neighbor"], dtype=np.int64)
    if np.any(nbr < 0) or np.any(nbr >= a_cnt):
        raise ValueError("Graph neighbor index out of anchor range (queries must never be sources)")
    mass = _require_finite(g["mass"], "mass", nonnegative=True).astype(np.float32)
    vis = _require_finite(g["vis_proxy"], "vis_proxy", nonnegative=True).astype(np.float32)

    f_raw = mass * vis
    encl_raw = f_raw.sum(axis=-1, keepdims=True)
    vis_frac = vis.mean(axis=-1, keepdims=True)
    f_cap = f_raw / np.maximum(encl_raw / 0.96, 1.0)

    # Per-edge rigid/yaw-invariant geometry (light-independent)
    s_idx = np.arange(n_states)[:, None, None]
    np_e = a_pos[s_idx, nbr]
    nn_e = a_nrm[s_idx, nbr]
    na_e = a_alb[s_idx, nbr]
    rel = np_e - r_pos[:, :, None, :]
    dist = np.linalg.norm(rel, axis=-1, keepdims=True)
    u = rel / np.maximum(dist, 1e-6)
    cos_r = np.maximum((u * r_nrm[:, :, None, :]).sum(axis=-1, keepdims=True), 0.0)
    cos_a = np.maximum(((-u) * nn_e).sum(axis=-1, keepdims=True), 0.0)
    n_dot = (r_nrm[:, :, None, :] * nn_e).sum(axis=-1, keepdims=True)
    edge_feat = np.concatenate([
        np.log1p(dist), cos_r, cos_a, n_dot,
        np.log1p(mass[..., None] * 10.0), f_cap[..., None], na_e,
    ], axis=-1).astype(np.float32)  # [S, R, K, 9]

    f_sum = np.maximum(f_cap.sum(axis=-1, keepdims=True), 1e-6)
    f_pdf = f_cap / f_sum
    env_alb_w = np.einsum("sre,srec->src", f_cap, na_e).astype(np.float32)
    mean_dist = (f_pdf * dist[..., 0]).sum(axis=-1, keepdims=True).astype(np.float32)
    node_geom = np.concatenate([
        r_nrm[:, :, 1:2], encl_raw, vis_frac, r_alb, env_alb_w, np.log1p(mean_dist),
    ], axis=-1).astype(np.float32)  # [S, R, 10]

    h0_a = _require_finite(g[h0_key], h0_key, nonnegative=True).astype(np.float32)
    f4_q = _require_finite(d[feat_key], feat_key).astype(np.float32).reshape(n_sl, q_cnt, 32).copy()
    if normalize_k_ratio_to_e4 and n_sl > 0:
        # Match live lab_features_spatial.comp.hlsl ABI (constant 16/144 when lit, 0 when empty)
        lit_mask = f4_q[:, :, 30] > 0.0
        f4_q[:, :, 30] = np.where(lit_mask, np.float32(16.0 / 144.0), np.float32(0.0))
    d_q = _require_finite(d["l_D_unit"], "l_D_unit", nonnegative=True).astype(np.float32).reshape(n_sl, q_cnt, 1)

    pack: Dict = dict(
        n_states=n_states, a_cnt=a_cnt, q_cnt=q_cnt, k_deg=int(k_deg), n_sl=n_sl,
        state_of_sl=torch.from_numpy(state_of_sl).to(device),
        nbr=torch.from_numpy(nbr).to(device),
        f_cap=torch.from_numpy(f_cap).to(device),
        vis=torch.from_numpy(vis).to(device),
        a_alb=torch.from_numpy(a_alb).to(device),
        edge_feat=torch.from_numpy(edge_feat).to(device),
        node_geom=torch.from_numpy(node_geom).to(device),
        env_alb_w_q=torch.from_numpy(env_alb_w[:, a_cnt:, :]).to(device),
        h0_a=torch.from_numpy(h0_a).to(device),
        f4_q=torch.from_numpy(f4_q).to(device),
        d_q=torch.from_numpy(d_q).to(device),
    )

    if include_targets and "l_T_A" in d and "l_T_B" in d:
        t_ref = (0.5 * (
            _require_finite(d["l_T_A"], "l_T_A", nonnegative=True).astype(np.float32)
            + _require_finite(d["l_T_B"], "l_T_B", nonnegative=True).astype(np.float32)
        )).reshape(n_sl, q_cnt, 3)
        l_int = _require_finite(d["l_intensity"], "l_intensity", nonnegative=True).astype(np.float32).reshape(n_sl, q_cnt, 3)
        if n_sl > 0:
            w_of_sl = d["q_world_idx"][d["l_q_row_idx"]].reshape(n_sl, q_cnt)[:, 0]
            lid_of_sl = d["l_light_idx"].reshape(n_sl, q_cnt)[:, 0]
            st_idx_of_sl = d["q_state_idx"][d["l_q_row_idx"]].reshape(n_sl, q_cnt)[:, 0]

            sl_map = {(int(w_of_sl[i]), int(st_idx_of_sl[i]), int(lid_of_sl[i])): i for i in range(n_sl)}
            pa, pb = [], []
            for (w, s, l), i0 in sl_map.items():
                if (w, s + 1, l) in sl_map:
                    pa.append(i0)
                    pb.append(sl_map[(w, s + 1, l)])

            # Average ONLY over present world IDs so non-contiguous world_idx never shrinks sl_w!
            uniq_w, inv_w, cnt_w = np.unique(w_of_sl, return_inverse=True, return_counts=True)
            cnt_f = cnt_w.astype(np.float32)
            sl_w = (cnt_f.mean() / cnt_f[inv_w]).astype(np.float32)
        else:
            pa, pb = [], []
            sl_w = np.zeros((0,), dtype=np.float32)

        pack.update(
            t_ref=torch.from_numpy(t_ref).to(device),
            l_int=torch.from_numpy(l_int).to(device),
            sl_w=torch.from_numpy(sl_w).to(device),
            pa=torch.tensor(pa, dtype=torch.long, device=device),
            pb=torch.tensor(pb, dtype=torch.long, device=device),
        )
    return pack


# ---------------------------------------------------------------------------
# Zero-Conserving Multi-Hop Anchor GNN Architecture
# ---------------------------------------------------------------------------
class ZeroConservingAnchorGNN(nn.Module):
    """Physics-conserving sparse anchor graph neural solver for dynamic multi-bounce GI.

    Guarantees T_l(x) == 0 whenever all visibility-verified & direct transport carriers are 0.
    Every parameter participates in forward/backward pass (zero dead parameters).
    """

    def __init__(
        self,
        hops: int = 2,
        lat_ch: int = 16,
        edge_h: int = 32,
        node_h: int = 64,
        read_h: int = 96,
        use_maxpool: bool = True,
        use_direct: bool = True,
        arch_version: str = "v2_neumann",
    ):
        super().__init__()
        if hops < 1 or hops > 4:
            raise ValueError(f"hops must be in [1..4], got {hops}")
        if lat_ch < 6:
            raise ValueError(f"lat_ch must be >= 6, got {lat_ch}")
        if arch_version not in ("v1", "v2_neumann"):
            raise ValueError(f"Unsupported arch_version '{arch_version}' (expected 'v1' or 'v2_neumann')")
        self.hops = int(hops)
        self.lat_ch = int(lat_ch)
        self.edge_h = int(edge_h)
        self.node_h = int(node_h)
        self.read_h = int(read_h)
        self.use_maxpool = bool(use_maxpool)
        self.use_direct = bool(use_direct)
        self.arch_version = str(arch_version)
        self.register_buffer("luma_w", torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32), persistent=False)

        # 1. Light-independent edge form-factor corrector (29 -> edge_h -> lat_ch)
        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(29),
            nn.Linear(29, edge_h),
            nn.SiLU(),
            nn.Linear(edge_h, lat_ch),
        )
        nn.init.zeros_(self.edge_mlp[-1].weight)
        nn.init.zeros_(self.edge_mlp[-1].bias)

        # 2. Strict bias-free linear lift of anchor 1-bounce radiance [H0_a, H0_a * alb_a] -> lat_ch
        self.lift_w = nn.Linear(6, lat_ch, bias=False)
        with torch.no_grad():
            self.lift_w.weight.zero_()
            self.lift_w.weight[0:3, 3:6] = torch.eye(3)
            self.lift_w.weight[3:6, 0:3] = torch.eye(3)
            if lat_ch > 6:
                nn.init.normal_(self.lift_w.weight[6:], mean=0.0, std=0.1)

        # 3. Inter-hop anchor state mixer (bias-free linear) + geometry-conditioned gate (exactly hops - 1 stages!)
        n_inter = max(self.hops - 1, 0)
        self.hop_mix = nn.ModuleList([nn.Linear(lat_ch, lat_ch, bias=False) for _ in range(n_inter)])
        self.hop_gate = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(10 + lat_ch),
                nn.Linear(10 + lat_ch, node_h),
                nn.SiLU(),
                nn.Linear(node_h, lat_ch),
            )
            for _ in range(n_inter)
        ])
        for i in range(n_inter):
            with torch.no_grad():
                self.hop_mix[i].weight.copy_(torch.eye(lat_ch))
            nn.init.zeros_(self.hop_gate[i][-1].weight)
            nn.init.zeros_(self.hop_gate[i][-1].bias)

        # 4. Bias-free latent-to-RGB carrier projections per hop
        self.msg_to_rgb = nn.ModuleList([nn.Linear(lat_ch, 3, bias=False) for _ in range(self.hops)])
        for i in range(self.hops):
            with torch.no_grad():
                self.msg_to_rgb[i].weight.zero_()
                self.msg_to_rgb[i].weight[0:3, 0:3] = torch.eye(3)

        # 5. Query carrier-weight readout MLP
        self.n_carriers = 5 + (3 if use_maxpool else 2) * self.hops + (4 if use_direct else 0) + 1
        q_in_dim = 24 + 15 + 6 + 10 + self.hops * (lat_ch + (4 if use_maxpool else 1)) + (8 if use_direct else 0)
        self.q_in_dim = q_in_dim
        self.read_net = nn.Sequential(
            nn.LayerNorm(q_in_dim),
            nn.Linear(q_in_dim, read_h),
            nn.LayerNorm(read_h),
            nn.SiLU(),
            nn.Linear(read_h, read_h),
            nn.LayerNorm(read_h),
            nn.SiLU(),
            nn.Linear(read_h, self.n_carriers * 3),
        )
        nn.init.normal_(self.read_net[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.read_net[-1].bias)
        with torch.no_grad():
            b = self.read_net[-1].bias.view(self.n_carriers, 3)
            if self.arch_version == "v2_neumann":
                # Residual Neumann-series skip already provides +1.0 * H0; init starts near physical B3
                b[5].fill_(1.50)
                if self.hops >= 2:
                    b[6].fill_(1.50)
            else:
                b[0].fill_(0.95)
                b[5].fill_(2.00)
                if self.hops >= 2:
                    b[6].fill_(2.00)

    def config_dict(self) -> Dict:
        return {
            "hops": self.hops,
            "lat_ch": self.lat_ch,
            "edge_h": self.edge_h,
            "node_h": self.node_h,
            "read_h": self.read_h,
            "use_maxpool": self.use_maxpool,
            "use_direct": self.use_direct,
            "arch_version": self.arch_version,
        }

    def macs_estimate(self, a_cnt: int = 128, q_cnt: int = 64, k_deg: int = 16) -> Dict[str, int]:
        """Exact analytical MAC count for one (state, light) evaluation on GPU."""
        r_cnt = a_cnt + q_cnt
        edge_macs = r_cnt * k_deg * (29 * self.edge_h + self.edge_h * self.lat_ch)
        lift_macs = a_cnt * (6 * self.lat_ch)
        prop_macs = self.hops * (r_cnt * k_deg * (self.lat_ch + 3))
        node_macs = max(self.hops - 1, 0) * a_cnt * (
            self.lat_ch * self.lat_ch + (10 + self.lat_ch) * self.node_h + self.node_h * self.lat_ch
        )
        read_macs_per_q = (
            self.hops * (self.lat_ch * 3)
            + self.q_in_dim * self.read_h
            + self.read_h * self.read_h
            + self.read_h * (self.n_carriers * 3)
            + self.n_carriers * 3
        )
        total_1l = edge_macs + lift_macs + prop_macs + node_macs + q_cnt * read_macs_per_q
        return {
            "edge_macs_per_state": int(edge_macs),
            "prop_macs_per_light": int(lift_macs + prop_macs + node_macs),
            "read_macs_per_query_light": int(read_macs_per_q),
            "total_macs_1light_128a_64q": int(total_1l),
            "effective_macs_per_query_1light": int(round(total_1l / max(q_cnt, 1))),
        }

    def forward_tensors(
        self,
        nbr: torch.Tensor,         # [B, R, K] int64
        f_cap: torch.Tensor,       # [B, R, K] fp32
        vis: torch.Tensor,         # [B, R, K] fp32
        a_alb: torch.Tensor,       # [B, A, 3] fp32
        edge_feat: torch.Tensor,   # [B, R, K, 9] fp32
        node_geom: torch.Tensor,   # [B, R, 10] fp32
        env_alb_q: torch.Tensor,   # [B, Q, 3] fp32
        h0_a: torch.Tensor,        # [B, A, 3] fp32
        f4_q: torch.Tensor,        # [B, Q, 32] fp32
        d_q: torch.Tensor,         # [B, Q, 1] fp32
    ) -> torch.Tensor:
        """Pure tensor forward (ONNX-exportable, zero Python dicts!). Returns unit-white T_l [B, Q, 3]."""
        B, R, K = nbr.shape
        A = h0_a.shape[1]
        Q = f4_q.shape[1]

        flat_nbr = nbr.reshape(B, R * K)

        def gather_anchors(src: torch.Tensor) -> torch.Tensor:
            C = src.shape[-1]
            idx = flat_nbr.unsqueeze(-1).expand(B, R * K, C)
            return torch.gather(src, 1, idx).reshape(B, R, K, C)

        vis_pos = vis.clamp(0.0, 1.0)
        f_cap_pos = f_cap.clamp_min(0.0) * vis_pos
        h0_a_pos = h0_a.clamp_min(0.0)
        a_alb_pos = a_alb.clamp_min(0.0)

        ng_a = node_geom[:, :A, :]
        send_ng = gather_anchors(ng_a)
        recv_ng = node_geom.unsqueeze(2).expand(B, R, K, 10)
        e_in = torch.cat([edge_feat, recv_ng, send_ng], dim=-1)
        e_mod = 1.0 + 1.5 * torch.tanh(self.edge_mlp(e_in))
        eff_w = f_cap_pos.unsqueeze(-1) * e_mod  # Strictly 0 whenever vis == 0!

        b3_cur = h0_a_pos
        lat_cur = self.lift_w(torch.cat([h0_a_pos, h0_a_pos * a_alb_pos], dim=-1))

        q_hop_lat: List[torch.Tensor] = []
        q_hop_rgb: List[torch.Tensor] = []
        q_b3_rgb: List[torch.Tensor] = []
        q_b3_max: List[torch.Tensor] = []

        for hop in range(self.hops):
            msg_all = (eff_w * gather_anchors(lat_cur)).sum(dim=2)
            refl_b3 = gather_anchors(b3_cur * a_alb_pos)
            b3_nxt = (f_cap_pos.unsqueeze(-1) * refl_b3).sum(dim=2)

            msg_q = msg_all[:, A:, :]
            q_hop_lat.append(msg_q)
            q_hop_rgb.append(self.msg_to_rgb[hop](msg_q))
            q_b3_rgb.append(b3_nxt[:, A:, :])
            if self.use_maxpool:
                if self.arch_version == "v2_neumann":
                    # Physics-bounded form-factor-weighted dominant neighbor irradiance (<= b3_rgb)
                    q_b3_max.append((f_cap_pos[:, A:, :].unsqueeze(-1) * refl_b3[:, A:, :, :]).max(dim=2).values)
                else:
                    vq = vis_pos[:, A:, :].unsqueeze(-1)
                    q_b3_max.append((refl_b3[:, A:, :, :] * vq).max(dim=2).values)

            if hop + 1 < self.hops:
                msg_a = msg_all[:, :A, :]
                mix_a = self.hop_mix[hop](msg_a)
                gate_in = torch.cat([ng_a, torch.log1p(msg_a.abs() * 100.0)], dim=-1)
                lat_cur = mix_a * (1.0 + torch.tanh(self.hop_gate[hop](gate_in)))
                b3_cur = b3_nxt[:, :A, :]

        # Clamp non-negative radiometric channels so even negative float jitter never divides by 0
        H0 = f4_q[:, :, 0:3].clamp_min(0.0)
        H1 = f4_q[:, :, 3:6].clamp_min(0.0)
        H2 = f4_q[:, :, 6:9].clamp_min(0.0)
        H3 = f4_q[:, :, 9:12].clamp_min(0.0)
        H4 = f4_q[:, :, 12:15].clamp_min(0.0)
        H5 = f4_q[:, :, 15:18].clamp_min(0.0)
        H6 = f4_q[:, :, 18:21].clamp_min(0.0)
        H7 = f4_q[:, :, 21:24].clamp_min(0.0)
        ny = f4_q[:, :, 25:26]
        scal = f4_q[:, :, 27:32]

        eps = 1e-5
        lhdr = lambda v: torch.log1p(v * 100.0)
        lhdr_s = lambda v: torch.sign(v) * torch.log1p(v.abs() * 100.0)

        ctx_parts: List[torch.Tensor] = [
            lhdr(H0), lhdr(H1), lhdr(H2), lhdr(H3), lhdr(H4), lhdr(H5), lhdr(H6), lhdr(H7),
            (H0 / (H1 + eps)).clamp(0.0, 5.0),
            (H4 / (H5 + eps)).clamp(0.0, 5.0),
            (H6 / (H0 + eps)).clamp(0.0, 5.0),
            (H2 / (H0 + eps)).clamp(0.0, 5.0),
            (H3 / (H0 + eps)).clamp(0.0, 5.0),
            ny, scal, node_geom[:, A:, :],
        ]
        for hop in range(self.hops):
            ctx_parts.append(lhdr_s(q_hop_lat[hop]))
            ctx_parts.append(torch.log1p(q_b3_rgb[hop].clamp_min(0.0).mean(dim=-1, keepdim=True) * 100.0))
            if self.use_maxpool:
                ctx_parts.append(lhdr(q_b3_max[hop].clamp_min(0.0)))

        if self.arch_version == "v2_neumann":
            # Neumann-series + Omega^2 enclosure-bounded carriers:
            # G = ReLU(H0 + sum_c w_c * C_c) with |w_c| <= 4.0 and zero unoccluded VPL leakage.
            encl_cap = f_cap_pos[:, A:, :].sum(dim=-1, keepdim=True)  # [0, 0.96], strictly 0 in open sky
            e2 = encl_cap * encl_cap
            c_h0 = H0 * encl_cap
            c_h2 = H2 * e2
            c_h3 = H3 * e2
            c_h4 = H4 * e2
            c_h6 = H6
            carriers = [c_h0, c_h2, c_h3, c_h4, c_h6] + q_hop_rgb + q_b3_rgb
            if self.use_maxpool:
                carriers = carriers + q_b3_max

            luma_w = self.luma_w.to(device=H0.device, dtype=H0.dtype)
            e_env = ((c_h0 + 0.2 * c_h4) * luma_w).sum(dim=-1, keepdim=True)
            for hop in range(self.hops):
                e_env = e_env + (q_b3_rgb[hop].clamp_min(0.0) * luma_w).sum(dim=-1, keepdim=True)

            if self.use_direct:
                d_pos = d_q.clamp_min(0.0)
                own_alb = node_geom[:, A:, 3:6].clamp_min(0.0)
                env_alb = env_alb_q.clamp_min(0.0)  # already O(encl_cap)
                d_env = d_pos * env_alb * encl_cap  # O(encl_cap^2)
                d_gate = d_pos / (d_pos + 1e-4)
                d_h0_e = d_gate * c_h0 * encl_cap   # O(encl_cap^2)
                d_self2 = d_env * own_alb           # exact 2-bounce self-return O(encl_cap^2)
                d_alb_e = d_pos * own_alb * e2      # O(encl_cap^2)
                ctx_parts.extend([lhdr(d_pos), lhdr(d_env), lhdr(d_h0_e), d_gate])
                carriers.extend([d_env, d_h0_e, d_self2, d_alb_e])
                e_env = e_env + ((d_env + d_self2) * luma_w).sum(dim=-1, keepdim=True)

            carriers.append(e_env.expand(B, Q, 3))
            C_stack = torch.stack(carriers, dim=2)
            ctx = torch.cat(ctx_parts, dim=-1)
            w = 4.0 * torch.tanh(self.read_net(ctx).view(B, Q, self.n_carriers, 3) / 4.0)
            return F.relu(H0 + (w * C_stack).sum(dim=2))

        carriers: List[torch.Tensor] = [H0, H2, H3, H4, H6] + q_hop_rgb + q_b3_rgb
        if self.use_maxpool:
            carriers = carriers + q_b3_max

        luma_w = self.luma_w.to(device=H0.device, dtype=H0.dtype)
        e_env = ((H0 + 0.2 * H4) * luma_w).sum(dim=-1, keepdim=True)
        for hop in range(self.hops):
            e_env = e_env + (q_b3_rgb[hop].clamp_min(0.0) * luma_w).sum(dim=-1, keepdim=True)

        if self.use_direct:
            d_pos = d_q.clamp_min(0.0)
            d_env = d_pos * env_alb_q.clamp_min(0.0)
            d_gate = d_pos / (d_pos + 1e-4)
            d_h1 = d_gate * H1
            d_h5 = d_gate * H5
            d_alb = d_pos * node_geom[:, A:, 3:6].clamp_min(0.0)
            ctx_parts.extend([lhdr(d_pos), lhdr(d_env), lhdr(d_h1), d_gate])
            carriers.extend([d_env, d_h1, d_h5, d_alb])
            e_env = e_env + ((d_env + d_h1) * luma_w).sum(dim=-1, keepdim=True)

        carriers.append(e_env.expand(B, Q, 3))
        C_stack = torch.stack(carriers, dim=2)
        ctx = torch.cat(ctx_parts, dim=-1)
        w = 20.0 * torch.tanh(self.read_net(ctx).view(B, Q, self.n_carriers, 3) / 20.0)
        return F.relu((w * C_stack).sum(dim=2))

    def forward(self, pack: Dict, sl_indices: torch.Tensor) -> torch.Tensor:
        s = pack["state_of_sl"][sl_indices]
        return self.forward_tensors(
            pack["nbr"][s],
            pack["f_cap"][s],
            pack["vis"][s],
            pack["a_alb"][s],
            pack["edge_feat"][s],
            pack["node_geom"][s],
            pack["env_alb_w_q"][s],
            pack["h0_a"][sl_indices],
            pack["f4_q"][sl_indices],
            pack["d_q"][sl_indices],
        )


# ---------------------------------------------------------------------------
# Training, Inference & Serialization
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_gnn_pack(model: ZeroConservingAnchorGNN, pack: Dict, batch_size: int = 64) -> np.ndarray:
    if pack["n_sl"] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    model.eval()
    device = next(model.parameters()).device
    outs = []
    for i in range(0, pack["n_sl"], batch_size):
        idx = torch.arange(i, min(i + batch_size, pack["n_sl"]), device=device)
        outs.append(model(pack, idx).cpu().numpy().astype(np.float64))
    return np.concatenate(outs, axis=0).reshape(-1, 3)


def train_gnn_single_seed(
    tr_pack: Dict,
    va_pack: Dict,
    va_d: Dict[str, np.ndarray],
    seed: int,
    device: torch.device,
    *,
    hops: int = 2,
    lat_ch: int = 16,
    edge_h: int = 32,
    node_h: int = 64,
    read_h: int = 96,
    use_maxpool: bool = True,
    use_direct: bool = True,
    max_steps: int = 8000,
    eval_every: int = 400,
    patience: int = 8,
    batch_graphs: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 3e-4,
    diff_weight: float = 0.30,
    log_weight: float = 0.08,
    alt_tr_pack: Optional[Dict] = None,
    alt_prob: float = 0.0,
    log_scale: float = 50.0,
    rel_weight: float = 0.0,
    rel_eps: float = 0.005,
    arch_version: str = "v2_neumann",
) -> Dict:
    """Trains ONE single seed of ZeroConservingAnchorGNN with strict 'val' world-MSE selection."""
    if tr_pack["n_sl"] == 0:
        raise ValueError("Cannot train ZeroConservingAnchorGNN on empty training split (n_sl == 0)")
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ZeroConservingAnchorGNN(
        hops=hops, lat_ch=lat_ch, edge_h=edge_h, node_h=node_h,
        read_h=read_h, use_maxpool=use_maxpool, use_direct=use_direct,
        arch_version=arch_version,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_steps, eta_min=2e-5)

    norm_scale = float(max(torch.sqrt(torch.mean((tr_pack["t_ref"] * tr_pack["l_int"]) ** 2)).item(), 0.05))
    va_ref_g = 0.5 * (va_d["q_Gtot_A"].astype(np.float64) + va_d["q_Gtot_B"].astype(np.float64))
    va_w_ids = np.asarray(va_d["q_world_idx"], dtype=np.int64)
    va_unique_worlds = np.unique(va_w_ids)
    if va_unique_worlds.size == 0:
        raise ValueError("Empty validation world set")

    n_sl = tr_pack["n_sl"]
    n_pairs = len(tr_pack["pa"])
    best_wmse = float("inf")
    best_state = None
    best_step = 0
    no_improve = 0

    for step in range(1, max_steps + 1):
        model.train()
        use_alt = (alt_tr_pack is not None) and (alt_prob > 0.0) and (np.random.random() < alt_prob)
        cur_pack = alt_tr_pack if use_alt else tr_pack
        idx = torch.randint(0, cur_pack["n_sl"], (batch_graphs,), device=device)
        t_pred = model(cur_pack, idx)
        g_p = t_pred * cur_pack["l_int"][idx]
        g_r = cur_pack["t_ref"][idx] * cur_pack["l_int"][idx]
        err_n = (g_p - g_r) / norm_scale
        w_b = cur_pack["sl_w"][idx][:, None, None]
        loss = (w_b * (err_n ** 2)).mean()
        if log_weight > 0.0:
            loss_log = (w_b * F.huber_loss(
                torch.log1p(g_p * log_scale), torch.log1p(g_r * log_scale), reduction="none", delta=0.25,
            )).mean()
            loss = loss + float(log_weight) * loss_log
        if rel_weight > 0.0:
            # Penalize overestimation on dim deep-shadow multi-bounce regions (e.g. maze_f0)
            rel_err = (g_p - g_r) / (g_r.detach() + float(rel_eps))
            loss = loss + float(rel_weight) * (w_b * F.huber_loss(rel_err, torch.zeros_like(rel_err), reduction="none", delta=1.0)).mean()

        if diff_weight > 0.0 and n_pairs > 0:
            pi = torch.randint(0, len(cur_pack["pa"]), (max(batch_graphs // 2, 1),), device=device)
            ia, ib = cur_pack["pa"][pi], cur_pack["pb"][pi]
            ta = model(cur_pack, ia) * cur_pack["l_int"][ia]
            tb = model(cur_pack, ib) * cur_pack["l_int"][ib]
            ra = cur_pack["t_ref"][ia] * cur_pack["l_int"][ia]
            rb = cur_pack["t_ref"][ib] * cur_pack["l_int"][ib]
            loss = loss + float(diff_weight) * ((((tb - ta) - (rb - ra)) / norm_scale) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == max_steps:
            t_va = eval_gnn_pack(model, va_pack)
            g_va = baselines.aggregate_per_light_to_query(
                t_va, va_d["l_intensity"], va_d["l_q_row_idx"], len(va_ref_g),
            )
            sq = ((g_va - va_ref_g) ** 2).mean(axis=1)
            wmse = float(np.mean([sq[va_w_ids == wi].mean() for wi in va_unique_worlds]))
            if math.isfinite(wmse) and wmse < best_wmse - 1e-10:
                best_wmse = wmse
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if best_state is None:
        raise RuntimeError("ZeroConservingAnchorGNN failed to produce a finite validation checkpoint")
    n_params = int(sum(p.numel() for p in model.parameters()))
    macs = model.macs_estimate(tr_pack["a_cnt"], tr_pack["q_cnt"], tr_pack["k_deg"])
    return {
        "arch": "ZeroConservingAnchorGNN",
        "config": model.config_dict(),
        "state_dict": best_state,
        "seed": int(seed),
        "best_step": int(best_step),
        "steps_run": int(step),
        "max_steps": int(max_steps),
        "eval_every": int(eval_every),
        "patience": int(patience),
        "batch_graphs": int(batch_graphs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "diff_weight": float(diff_weight),
        "log_weight": float(log_weight),
        "norm_scale": float(norm_scale),
        "val_world_mse": float(best_wmse),
        "n_params": n_params,
        "macs": macs,
    }


def instantiate_gnn_from_ckpt(ckpt: Dict, device: torch.device) -> ZeroConservingAnchorGNN:
    cfg = dict(ckpt["config"])
    # Backward compatibility: pre-M10 checkpoints omitted arch_version -> default to "v1"
    if "arch_version" not in cfg:
        cfg["arch_version"] = "v1"
    model = ZeroConservingAnchorGNN(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def save_gnn_checkpoint(ckpt: Dict, path: Path) -> None:
    arrays = {"meta_json": np.array(json.dumps({k: v for k, v in ckpt.items() if k != "state_dict"}))}
    for k, v in ckpt["state_dict"].items():
        arrays["w__" + k] = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    np.savez(path, **arrays)


def load_gnn_checkpoint(path: Path) -> Dict:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        sd = {k[3:]: torch.from_numpy(z[k].copy()) for k in z.files if k.startswith("w__")}
    meta["state_dict"] = sd
    return meta


@torch.no_grad()
def predict_gnn_model(
    ckpt: Dict,
    d: Dict[str, np.ndarray],
    g: Dict[str, np.ndarray],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Runs deterministic single-checkpoint inference. Returns (G_total [Q, 3], T_unit [R_l, 3])."""
    model = instantiate_gnn_from_ckpt(ckpt, device)
    pack = pack_gnn_graphs(d, g, device, include_targets=False)
    t_hat = eval_gnn_pack(model, pack)
    g_hat = baselines.aggregate_per_light_to_query(
        t_hat, d["l_intensity"], d["l_q_row_idx"], len(d["q_pos"]),
    )
    return g_hat, t_hat


# ---------------------------------------------------------------------------
# E6 Full Physical Invariance Suite (matching invariance.py rigor + yaw diagnostic!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_e6_gnn(
    ckpt: Dict,
    device: torch.device,
    anchor_count: int = 128,
    neighbors: int = 16,
    yaw_deg: float = 73.0,
    eval_override=None,
) -> Dict:
    """Verifies E6 radiometric & geometric invariances for ZeroConservingAnchorGNN:
    intensity linearity, RGB scaling, zero/empty lamps == exact 0 (exercising pack/eval
    with n_sl == 0, no bypass), light-order invariance, real view/state/world-ID metadata
    invariance, rigid 3D translation, direct-light translation & door-zero proof,
    open-vs-closed door indirect response, strict 0.0 closed-room interior leak, and
    world-axis-quantized Y-yaw diagnostic.
    """
    cases, white, closed, power = invariance._cases()
    base_st = cases["sum"]
    rot_objs, rot_lights = _transform_world_rigid(base_st["objects"], base_st["lights"], yaw_deg, np.zeros(3))
    rad = math.radians(yaw_deg)
    c_r, s_r = math.cos(rad), math.sin(rad)

    def _rot_y(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        out[:, 0] = c_r * arr[:, 0] + s_r * arr[:, 2]
        out[:, 2] = -s_r * arr[:, 0] + c_r * arr[:, 2]
        return out

    cases["yaw_rot"] = dict(
        base_st, objects=rot_objs, lights=rot_lights, worldYawDeg=yaw_deg, worldTrans=[0.0, 0.0, 0.0],
    )

    model = instantiate_gnn_from_ckpt(ckpt, device)

    def _eval_state(st: Dict, is_rot: bool = False) -> Dict[str, np.ndarray]:
        scene = LabObbScene(st, device)
        pos = _rot_y(invariance._P) if is_rot else (invariance._P + st["worldTrans"])
        nrm = _rot_y(invariance._N) if is_rot else invariance._N.copy()
        feats, graph, _ = dataset.observe_state(
            st, scene, pos, nrm, invariance._IDS,
            configs=("E4",), anchor_count=anchor_count, neighbors=neighbors, diagnostics=False,
        )
        b3 = dataset.pack_graphs([graph])
        rgb = np.array([l["intensityRgb"] for l in st["lights"]], dtype=np.float32).reshape(-1, 3)
        n_q = len(pos)
        n_l = len(rgb)

        p_t = torch.as_tensor(pos, device=device, dtype=torch.float64)
        n_t = torch.as_tensor(nrm, device=device, dtype=torch.float64)
        ids_t = torch.as_tensor(invariance._IDS, device=device, dtype=torch.int64)
        direct_total = scene.eval_direct(p_t, n_t, exclude_obj_id=ids_t).cpu().numpy()

        d_units = []
        for l_cfg in st["lights"]:
            st_1 = dict(st, lights=[dict(l_cfg, intensityRgb=[1.0, 1.0, 1.0])])
            sc_1 = LabObbScene(st_1, device)
            d_rgb = sc_1.eval_direct(p_t, n_t, exclude_obj_id=ids_t).cpu().numpy()
            d_units.append(d_rgb[:, 0].astype(np.float32))
        l_d_unit = np.concatenate(d_units, axis=0) if d_units else np.zeros((0,), dtype=np.float32)

        oid_to_alb = {int(o["id"]): np.asarray(o["albedo"], dtype=np.float32) for o in st["objects"]}
        q_albedo = np.stack([oid_to_alb[int(oid)] for oid in invariance._IDS], axis=0)

        # Pass REAL stateIndex / worldIndex / worldSeed into d_dict (never hardcoded 0!)
        # and exercise pack_gnn_graphs + eval_gnn_pack even when n_l == 0 (no empty-lamp bypass!).
        d_dict = {
            "feat_E4": feats["E4"],
            "l_D_unit": l_d_unit,
            "l_intensity": np.repeat(rgb, n_q, axis=0) if n_l > 0 else np.zeros((0, 3), dtype=np.float32),
            "l_q_row_idx": np.tile(np.arange(n_q, dtype=np.int64), n_l) if n_l > 0 else np.zeros((0,), dtype=np.int64),
            "q_pos": pos.astype(np.float32),
            "q_nrm": nrm.astype(np.float32),
            "q_albedo": q_albedo,
            "q_world_idx": np.full(n_q, int(st["worldIndex"]), dtype=np.int64),
            "q_state_idx": np.full(n_q, int(st["stateIndex"]), dtype=np.int64),
            "q_world_seed": np.full(n_q, int(st["worldSeed"]), dtype=np.int64),
            "q_local_qidx": np.arange(n_q, dtype=np.int64),
        }
        if eval_override is not None:
            g_hat, t_hat = eval_override(model, d_dict, b3, device)
        else:
            pack = pack_gnn_graphs(d_dict, b3, device, include_targets=False)
            t_hat = eval_gnn_pack(model, pack)
            g_hat = baselines.aggregate_per_light_to_query(t_hat, d_dict["l_intensity"], d_dict["l_q_row_idx"], n_q)
        return {"G": g_hat, "T": t_hat, "direct": direct_total, "d_unit": l_d_unit}

    rows = {}
    for tag, st in (cases | white | {"closed": closed}).items():
        rows[tag] = _eval_state(st, is_rot=(tag == "yaw_rot"))
        for field, x in rows[tag].items():
            if not np.isfinite(x).all():
                return {"pass": False, "error": f"non-finite {tag}/{field}"}

    peak = lambda x: float(np.abs(x).max()) if x.size else 0.0
    base = rows["sum"]
    unit = np.stack([rows[k]["T"] for k in white])
    single = unit * power[:, None, :]
    expected = {
        "sum": single.sum(0),
        "scale_2p5": 2.5 * base["G"],
        "rgb": (unit * invariance._RGB[:, None, :]).sum(0),
        "L0_off": single[1],
        "off": 0.0,
        "empty": 0.0,
    }
    # Both CoarseVoxelProxy (32x16x32 world-aligned grid) AND acquire_light_vpls (world-axis-aligned
    # cubemap faces in observations.py:165-188) quantize along world axes, so yaw_rot is tracked as
    # a diagnostic while exact rigid-translation / radiometric / metadata checks enforce atol = 1e-6.
    errors = {k: peak(rows[k]["G"] - expected.get(k, base["G"])) for k in cases if k != "yaw_rot"}
    errors["unit"] = max(
        *(peak(rows[k]["G"] - rows[k]["T"]) for k in white),
        *(peak(rows[tag]["T"] - np.concatenate([rows[l["id"]]["T"] for l in st["lights"]]))
          for tag, st in cases.items() if st["lights"] and tag != "yaw_rot"),
    )
    yaw_rot_diff = peak(rows["yaw_rot"]["G"] - base["G"])
    direct_trans_err = peak(base["direct"] - rows["translation"]["direct"])
    # Verify Po/Ps (indices 0, 1) have strictly zero direct light in BOTH L0 open & closed poses
    door_direct_peak = max(peak(rows["L0"]["direct"][:2]), peak(rows["closed"]["direct"][:2]),
                           peak(rows["L0"]["d_unit"][:2]), peak(rows["closed"]["d_unit"][:2]))
    door_delta = peak((rows["L0"]["T"][:2] - rows["closed"]["T"][:2]) * power[0])
    closed_interior_max = peak(rows["closed"]["T"][:2] * power[0])
    peaks = [peak(lamp) for lamp in single]

    tol = invariance._TOL  # 1e-6, matching M5.5 invariance.py!
    ok = (
        max(errors.values()) <= tol
        and errors["off"] == 0.0
        and errors["empty"] == 0.0
        and direct_trans_err <= 1e-12
        and door_direct_peak == 0.0
        and closed_interior_max == 0.0
        and min(*peaks, door_delta) > 1e-4
    )
    return {
        "pass": bool(ok),
        "atol": tol,
        "max_abs": errors,
        "direct_translation_max_abs": direct_trans_err,
        "door_direct_peak": door_direct_peak,
        "yaw_rot_diag_max_abs": yaw_rot_diff,
        "closed_interior_max": closed_interior_max,
        "door_delta": door_delta,
        "lamp_peaks": peaks,
    }


# ---------------------------------------------------------------------------
# R5 ModelBundle Exporter (ONNX IR v9 + manifest.json + SHA-256 + FP64 golden)
# ---------------------------------------------------------------------------
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class _OnnxExportWrapper(nn.Module):
    """Wraps ZeroConservingAnchorGNN with INT8 anchor indices (0..127 -> int64 inside graph)
    and FP32 tensors compatible with R5 ModelBundle `--model-self-test` (ONNX CPU & DirectML).
    """

    def __init__(self, gnn: ZeroConservingAnchorGNN):
        super().__init__()
        self.gnn = gnn

    def forward(
        self,
        nbr_i8: torch.Tensor,      # [1, R, K] int8 (0..127)
        f_cap: torch.Tensor,       # [1, R, K] fp32
        vis: torch.Tensor,         # [1, R, K] fp32
        a_alb: torch.Tensor,       # [1, A, 3] fp32
        edge_feat: torch.Tensor,   # [1, R, K, 9] fp32
        node_geom: torch.Tensor,   # [1, R, 10] fp32
        env_alb_q: torch.Tensor,   # [1, Q, 3] fp32
        h0_a: torch.Tensor,        # [1, A, 3] fp32
        f4_q: torch.Tensor,        # [1, Q, 32] fp32
        d_q: torch.Tensor,         # [1, Q, 1] fp32
    ) -> torch.Tensor:
        return self.gnn.forward_tensors(
            nbr_i8.to(torch.int64), f_cap, vis, a_alb, edge_feat, node_geom, env_alb_q, h0_a, f4_q, d_q,
        )


@torch.no_grad()
def export_gnn_model_bundle(
    ckpt: Dict,
    d: Dict[str, np.ndarray],
    g: Dict[str, np.ndarray],
    out_dir: Path,
    bundle_id: str = "dyn_gi_n3_gnn",
    sl_index: int = 0,
    max_abs_err: float = 1e-5,
    min_psnr_db: float = 80.0,
) -> Path:
    """Exports a trained ZeroConservingAnchorGNN checkpoint as a self-contained R5 ModelBundle
    (ONNX IR v9 + manifest.json + SHA-256 + FP64 golden tensors) verifiable by `--model-self-test`.
    """
    import onnx

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    model = instantiate_gnn_from_ckpt(ckpt, cpu)
    pack = pack_gnn_graphs(d, g, cpu, include_targets=False)
    if pack["a_cnt"] > 128:
        raise ValueError("INT8 anchor-index ModelBundle export requires a_cnt <= 128")
    if pack["n_sl"] == 0 or sl_index < 0 or sl_index >= pack["n_sl"]:
        raise ValueError(f"Invalid sl_index={sl_index} for n_sl={pack['n_sl']}")

    sl = torch.tensor([int(sl_index)], dtype=torch.long)
    s = pack["state_of_sl"][sl]
    inputs_t = (
        pack["nbr"][s].to(torch.int8),
        pack["f_cap"][s],
        pack["vis"][s],
        pack["a_alb"][s],
        pack["edge_feat"][s],
        pack["node_geom"][s],
        pack["env_alb_w_q"][s],
        pack["h0_a"][sl],
        pack["f4_q"][sl],
        pack["d_q"][sl],
    )
    in_names = ["nbr_i8", "f_cap", "vis", "a_alb", "edge_feat", "node_geom", "env_alb_q", "h0_a", "f4_q", "d_q"]
    in_dtypes = ["int8"] + ["fp32"] * 9

    wrapper = _OnnxExportWrapper(model).eval()
    ref_out = wrapper(*inputs_t)

    onnx_path = out_dir / "model.onnx"
    torch.onnx.export(
        wrapper,
        inputs_t,
        str(onnx_path),
        input_names=in_names,
        output_names=["t_unit"],
        opset_version=13,
        do_constant_folding=True,
    )
    m_onnx = onnx.load(str(onnx_path))
    if m_onnx.ir_version > 9:
        m_onnx.ir_version = 9
        onnx.save(m_onnx, str(onnx_path))

    in_files = []
    in_descs = []
    for name, dt, tens in zip(in_names, in_dtypes, inputs_t):
        arr = tens.numpy()
        fn = f"golden_in_{name}.bin"
        arr.astype(np.float64).tofile(out_dir / fn)
        in_files.append(fn)
        in_descs.append({"name": name, "shape": list(arr.shape), "dtype": dt})

    out_arr = ref_out.numpy()
    out_fn = "golden_out_t_unit.bin"
    out_arr.astype(np.float64).tofile(out_dir / out_fn)

    manifest = {
        "schema_version": 1,
        "id": bundle_id,
        "artifacts": {
            "onnx": "model.onnx",
            "onnx_sha256": _sha256_file(onnx_path),
        },
        "inputs": in_descs,
        "outputs": [{"name": "t_unit", "shape": list(out_arr.shape), "dtype": "fp32"}],
        "golden": {
            "inputs_f64": in_files,
            "outputs_f64": [out_fn],
            "max_abs_err": float(max_abs_err),
            "min_psnr_db": float(min_psnr_db),
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
