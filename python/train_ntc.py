#!/usr/bin/env python3
"""
Mobile Neural Texture Compression (NTC) Unified Multi-Tier Encoder & Single-Graph NPU Exporter.

Architecture (Scheme A: Unified .mntc Asset + ONE Single-Graph Static NPU/GPU Tile Decoder):
  - Compresses all 8 correlated PBR channels jointly per material:
      ch 0..2 : Albedo RGB (perceptual sRGB [0, 1])
      ch 3..4 : Tangent-Space Normal XY ([-1, 1], Z reconstructed analytically)
      ch 5..7 : ORM (AO, Roughness, Metallic in [0, 1])
  - Per-Asset Bitrate Tiering (ALL decoded by the EXACT SAME single frozen NPU graph!):
      * high   (9.50 bpp | 1,216 KB/mat): G0=512x512x4, G1=256x256x2, G2=128x128x4, INT8 (Hero / Lobby HQ)
      * medium (4.75 bpp |   608 KB/mat): G0=512x512x4, G1=256x256x2, G2=128x128x4, INT4 (Balanced Default)
      * low    (2.38 bpp |   304 KB/mat): G0=256x256x4, G1=128x128x2, G2= 64x64x4,  INT8 (Props / Map Ground)
    Each .mntc header stores (g0W, g1W, g2W, quantBits) so mixed-tier scenes decode seamlessly in one pass!
  - Wave 2 ORM & Edge Enhancements:
      * Rebalanced perceptual channel weights boosting AO / Roughness / Metallic (>2.2x ORM focus)
      * 20% edge-importance sampling on Albedo/Normal/ORM gradients (sharpens armor/specular boundaries)
      * Multi-tier joint decoder training (INT4 + INT8 + 512/256 scale mix) so ONE frozen decoder excels
        across High, Medium, Low tiers and brand-new unseen materials without ever retraining the NPU graph!

Usage:
  python python/train_ntc.py --all-tiers              # Train unified decoder + encode Medium, High, Low + Fast32
  python python/train_ntc.py --tier high --reuse-decoder
  python python/train_ntc.py --encode-slot 12_custom --tier high
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from mnr_format import load_mnrw, save_mnrw  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
LAB_DIR = REPO_ROOT / "assets" / "ntc_lab"
NTC_DIR = LAB_DIR / "ntc"

MNTC_MAGIC = b"MNTC"
MNTC_VERSION = 1

G0_CH = 4
G1_CH = 2
G2_CH = 4
TEX_RES = 1024

# Production bitrate tier table (every tier feeds the EXACT SAME 32->64->64->64->8 NPU decoder!)
TIER_PRESETS: Dict[str, dict] = {
    "high": {
        "subdir": "ntc_high",
        "g0_res": 512,
        "g1_res": 256,
        "g2_res": 128,
        "quant_bits": 8,
        "label": "High (9.50 bpp INT8)",
    },
    "medium": {
        "subdir": "ntc",
        "g0_res": 512,
        "g1_res": 256,
        "g2_res": 128,
        "quant_bits": 4,
        "label": "Medium (4.75 bpp INT4)",
    },
    "low": {
        "subdir": "ntc_low",
        "g0_res": 256,
        "g1_res": 128,
        "g2_res": 64,
        "quant_bits": 8,
        "label": "Low (2.38 bpp INT8)",
    },
}

# Rebalanced perceptual channel weights (Wave 2: >2.2x ORM focus for sharp roughness/metallic/AO)
# Remember Normal XY is in [-1, 1] (4x MSE variance vs [0, 1]), so 1.55 ~ 6.2 effective per axis!
WAVE2_W_CH = [4.5, 4.5, 4.5, 1.55, 1.55, 2.8, 3.8, 2.8]


def get_tier_dir(tier: str) -> Path:
    return LAB_DIR / TIER_PRESETS[tier]["subdir"]


def quant_latent(x: torch.Tensor, quant_bits: int = 4, mode: str = "ste") -> torch.Tensor:
    """Uniform INT4 (16 levels) or INT8 (256 levels) quantization in [-1, 1]."""
    xc = torch.clamp(x, -1.0, 1.0)
    levels = float((1 << quant_bits) - 1)  # 15.0 for INT4, 255.0 for INT8
    step = 2.0 / levels
    if mode == "noise":
        noise = (torch.rand_like(xc) - 0.5) * step
        return torch.clamp(xc + noise, -1.0, 1.0)
    q = torch.round((xc + 1.0) * (levels * 0.5)) * step - 1.0
    if mode == "eval":
        return q
    return xc + (q - xc).detach()


def pack_latent_grid(grid_chw: torch.Tensor, quant_bits: int = 4) -> bytes:
    """Pack [C, H, W] float tensor into uint8 bytes (INT4 nibbles or INT8 bytes)."""
    g = torch.clamp(grid_chw.detach().float(), -1.0, 1.0)
    levels = (1 << quant_bits) - 1
    q = torch.round((g + 1.0) * (levels * 0.5)).clamp(0, levels).to(torch.uint8).cpu().numpy()  # [C, H, W]
    c, h, w = q.shape
    q_hwc = np.transpose(q, (1, 2, 0))  # [H, W, C]
    if quant_bits == 8:
        return np.ascontiguousarray(q_hwc, dtype=np.uint8).tobytes()
    assert quant_bits == 4 and (c % 2 == 0)
    lo = q_hwc[:, :, 0::2] & 0x0F
    hi = (q_hwc[:, :, 1::2] & 0x0F) << 4
    return (lo | hi).astype(np.uint8).tobytes()


def _cell_phase(v: torch.Tensor, step: int, mip_level: int) -> torch.Tensor:
    """Bit-exact generalized sub-cell phase matching GLSL CellPhase(v, stepShift, mipLevel)."""
    span = 1 << mip_level
    if span >= step:
        return torch.zeros_like(v, dtype=torch.float32)
    c = (v & (step - 1)).float() + 0.5 * float(span)
    return (c - 0.5 * float(step)) / (0.5 * float(step) - 0.5)


def gather_ntc_features(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    ys: torch.Tensor,
    xs: torch.Tensor,
    mip_level: int = 0,
    qmode: str = "ste",
    quant_bits: int = 4,
) -> torch.Tensor:
    """
    Bit-exact generalized feature gather matching shaders/ntc_pack_tile.comp,
    shaders/ntc_decode_tile*.comp, and shaders/gbuffer_pbr_ntc_inline*.frag
    for ANY power-of-two (g0_res, g1_res, g2_res) and quant_bits in {4, 8}.
    """
    q0 = quant_latent(g0, quant_bits=quant_bits, mode=qmode)
    q1 = quant_latent(g1, quant_bits=quant_bits, mode=qmode)
    q2 = quant_latent(g2, quant_bits=quant_bits, mode=qmode)

    g0_res = int(g0.shape[1])
    g1_res = int(g1.shape[1])
    g2_res = int(g2.shape[1])
    g0_step = TEX_RES // g0_res
    g1_step = TEX_RES // g1_res
    g0_step_shift = int(round(math.log2(g0_step)))
    g1_step_shift = int(round(math.log2(g1_step)))

    out_res = TEX_RES >> mip_level
    vy = ys << mip_level
    vx = xs << mip_level

    # G0 (4ch): 4 corners -> 16 features
    y0 = (vy >> g0_step_shift) & (g0_res - 1)
    x0 = (vx >> g0_step_shift) & (g0_res - 1)
    y0p = (y0 + 1) & (g0_res - 1)
    x0p = (x0 + 1) & (g0_res - 1)
    f0 = torch.cat([q0[:, y0, x0], q0[:, y0, x0p], q0[:, y0p, x0], q0[:, y0p, x0p]], dim=0)

    # G1 (2ch): 4 corners -> 8 features
    y1 = (vy >> g1_step_shift) & (g1_res - 1)
    x1 = (vx >> g1_step_shift) & (g1_res - 1)
    y1p = (y1 + 1) & (g1_res - 1)
    x1p = (x1 + 1) & (g1_res - 1)
    f1 = torch.cat([q1[:, y1, x1], q1[:, y1, x1p], q1[:, y1p, x1], q1[:, y1p, x1p]], dim=0)

    # G2 (4ch): periodic bilinear interpolation -> 4 features
    scale2 = float(g2_res) / float(out_res)
    gy2 = (ys.float() + 0.5) * scale2 - 0.5
    gx2 = (xs.float() + 0.5) * scale2 - 0.5
    iy = torch.floor(gy2).long()
    ix = torch.floor(gx2).long()
    fy = (gy2 - iy.float()).unsqueeze(0)
    fx = (gx2 - ix.float()).unsqueeze(0)
    iy0, iy1 = iy & (g2_res - 1), (iy + 1) & (g2_res - 1)
    ix0, ix1 = ix & (g2_res - 1), (ix + 1) & (g2_res - 1)
    f2 = (
        (1.0 - fy) * (1.0 - fx) * q2[:, iy0, ix0]
        + (1.0 - fy) * fx * q2[:, iy0, ix1]
        + fy * (1.0 - fx) * q2[:, iy1, ix0]
        + fy * fx * q2[:, iy1, ix1]
    )

    # Generalized sub-cell & mip-level phase (4 features in [-1, 1])
    p0x = _cell_phase(vx, g0_step, mip_level)
    p0y = _cell_phase(vy, g0_step, mip_level)
    p1x = _cell_phase(vx, g1_step, mip_level)
    p1y = _cell_phase(vy, g1_step, mip_level)

    ph = torch.stack([p0x, p0y, p1x, p1y], dim=0)
    return torch.cat([f0, f1, f2, ph], dim=0).t()  # [N, 32]


class NtcSharedDecoder(nn.Module):
    """
    Exact 4-layer Residual 1x1 Conv2D / Linear ReLU decoder matching:
      - AndroidNnapiRuntime (Dimensity 9400 NPU 890 Zero-Copy AHB)
      - OnnxRuntimeBackend (PC DirectML / CPU)
      - QualcommQnnRuntime / AppleCoreMlRuntime
      - Vulkan Compute FP16 Fallback (shaders/ntc_decode_tile_fp16.comp)
    """

    def __init__(self, c_in: int = 32, c_hid: int = 64, c_out: int = 8):
        super().__init__()
        self.l1 = nn.Linear(c_in, c_hid)
        self.l2 = nn.Linear(c_hid, c_hid)
        self.l3 = nn.Linear(c_hid, c_hid)
        self.l4 = nn.Linear(c_hid, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.l1(x))
        h2 = F.relu(self.l2(h1) + h1)
        h3 = F.relu(self.l3(h2) + h2)
        return self.l4(h3)

    def load_from_mnrw(self, path: Path, device: torch.device) -> None:
        t_w = load_mnrw(str(path))
        with torch.no_grad():
            self.l1.weight.copy_(torch.tensor(t_w["W1"], dtype=torch.float32, device=device).reshape(64, 32))
            self.l1.bias.copy_(torch.tensor(t_w["b1"], dtype=torch.float32, device=device).reshape(64))
            self.l2.weight.copy_(torch.tensor(t_w["W2"], dtype=torch.float32, device=device).reshape(64, 64))
            self.l2.bias.copy_(torch.tensor(t_w["b2"], dtype=torch.float32, device=device).reshape(64))
            self.l3.weight.copy_(torch.tensor(t_w["W3"], dtype=torch.float32, device=device).reshape(64, 64))
            self.l3.bias.copy_(torch.tensor(t_w["b3"], dtype=torch.float32, device=device).reshape(64))
            self.l4.weight.copy_(torch.tensor(t_w["W4"], dtype=torch.float32, device=device).reshape(8, 64))
            self.l4.bias.copy_(torch.tensor(t_w["b4"], dtype=torch.float32, device=device).reshape(8))

    def to_conv2d_module(self) -> nn.Module:
        class ConvDecoder(nn.Module):
            def __init__(self, src: NtcSharedDecoder):
                super().__init__()
                self.c1 = nn.Conv2d(32, 64, 1, bias=True)
                self.c2 = nn.Conv2d(64, 64, 1, bias=True)
                self.c3 = nn.Conv2d(64, 64, 1, bias=True)
                self.c4 = nn.Conv2d(64, 8, 1, bias=True)
                with torch.no_grad():
                    self.c1.weight.copy_(src.l1.weight.detach().cpu().reshape(64, 32, 1, 1))
                    self.c1.bias.copy_(src.l1.bias.detach().cpu())
                    self.c2.weight.copy_(src.l2.weight.detach().cpu().reshape(64, 64, 1, 1))
                    self.c2.bias.copy_(src.l2.bias.detach().cpu())
                    self.c3.weight.copy_(src.l3.weight.detach().cpu().reshape(64, 64, 1, 1))
                    self.c3.bias.copy_(src.l3.bias.detach().cpu())
                    self.c4.weight.copy_(src.l4.weight.detach().cpu().reshape(8, 64, 1, 1))
                    self.c4.bias.copy_(src.l4.bias.detach().cpu())

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h1 = F.relu(self.c1(x))
                h2 = F.relu(self.c2(h1) + h1)
                h3 = F.relu(self.c3(h2) + h2)
                return self.c4(h3)

        return ConvDecoder(self).eval()


def build_edge_sample_pool(mip0_hwc: torch.Tensor, top_frac: float = 0.25) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute coordinates of the highest-gradient pixels (weighted toward ORM + Normal + Albedo edges)."""
    with torch.no_grad():
        # Per-channel spatial gradient magnitude
        dx = torch.abs(mip0_hwc - torch.roll(mip0_hwc, shifts=1, dims=1))
        dy = torch.abs(mip0_hwc - torch.roll(mip0_hwc, shifts=1, dims=0))
        g = dx + dy  # [H, W, 8]
        # Emphasize ORM (ch 5..7) and Normal (ch 3..4) edges for crisp MOBA specular/armor transitions
        w = torch.tensor([1.0, 1.0, 1.0, 1.2, 1.2, 2.2, 2.8, 2.5], device=mip0_hwc.device)
        score = (g * w).sum(dim=-1).reshape(-1)  # [H*W]
        k = max(1024, int(score.numel() * top_frac))
        _, top_idx = torch.topk(score, k=k, largest=True, sorted=False)
        ey = top_idx // TEX_RES
        ex = top_idx % TEX_RES
    return ey, ex


def sample_mip0_coords(
    n_total: int,
    edge_pool: Optional[Tuple[torch.Tensor, torch.Tensor]],
    edge_ratio: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if edge_pool is None or edge_ratio <= 0.0:
        return (
            torch.randint(0, TEX_RES, (n_total,), device=device),
            torch.randint(0, TEX_RES, (n_total,), device=device),
        )
    n_edge = int(n_total * edge_ratio)
    n_uni = n_total - n_edge
    ey_pool, ex_pool = edge_pool
    pick = torch.randint(0, ey_pool.numel(), (n_edge,), device=device)
    y = torch.cat([torch.randint(0, TEX_RES, (n_uni,), device=device), ey_pool[pick]], dim=0)
    x = torch.cat([torch.randint(0, TEX_RES, (n_uni,), device=device), ex_pool[pick]], dim=0)
    return y, x


def load_material_mips(slot: str, device: torch.device) -> Tuple[List[torch.Tensor], np.ndarray]:
    """Load 1024 (Mip 0), 512 (Mip 1), and 256 (Mip 2) ground-truth 8-channel PBR targets."""
    d = LAB_DIR / "source" / slot
    img_alb = Image.open(d / "albedo.png").convert("RGB")
    img_nor = Image.open(d / "normal.png").convert("RGB")
    img_orm = Image.open(d / "orm.png").convert("RGB")

    mips: List[torch.Tensor] = []
    ref_nor_m0 = None
    for lvl in range(3):
        sz = TEX_RES >> lvl
        a = img_alb if img_alb.size == (sz, sz) else img_alb.resize((sz, sz), Image.Resampling.LANCZOS)
        n = img_nor if img_nor.size == (sz, sz) else img_nor.resize((sz, sz), Image.Resampling.LANCZOS)
        o = img_orm if img_orm.size == (sz, sz) else img_orm.resize((sz, sz), Image.Resampling.LANCZOS)

        alb = np.asarray(a, dtype=np.float32) / 255.0
        nor = np.asarray(n, dtype=np.float32) / 255.0 * 2.0 - 1.0
        nor[:, :, 2] = np.maximum(nor[:, :, 2], 0.05)
        nor /= np.maximum(np.linalg.norm(nor, axis=2, keepdims=True), 1e-6)
        orm = np.asarray(o, dtype=np.float32) / 255.0
        if lvl == 0:
            ref_nor_m0 = nor
        y = np.concatenate([alb, nor[:, :, :2], orm], axis=2)  # [sz, sz, 8]
        mips.append(torch.from_numpy(y).to(device))
    assert ref_nor_m0 is not None
    return mips, ref_nor_m0


def write_mntc_file(
    out_path: Path,
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    quant_bits: int = 4,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s_np = scale.detach().float().cpu().numpy().astype(np.float32)
    b_np = bias.detach().float().cpu().numpy().astype(np.float32)
    g0_res = int(g0.shape[1])
    g1_res = int(g1.shape[1])
    g2_res = int(g2.shape[1])
    p0 = pack_latent_grid(g0, quant_bits=quant_bits)
    p1 = pack_latent_grid(g1, quant_bits=quant_bits)
    p2 = pack_latent_grid(g2, quant_bits=quant_bits)
    header = MNTC_MAGIC + struct.pack(
        "<15I8f8f",
        MNTC_VERSION,
        TEX_RES,
        TEX_RES,
        g0_res,
        g0_res,
        G0_CH,
        g1_res,
        g1_res,
        G1_CH,
        g2_res,
        g2_res,
        G2_CH,
        int(quant_bits),  # 4 = INT4, 8 = INT8
        7,  # flags: bit0=sharedDecoder, bit1=multiMipPhase, bit2=multiTier
        0,  # reserved
        *s_np.tolist(),
        *b_np.tolist(),
    )
    assert len(header) == 128
    payload = header + p0 + p1 + p2
    fd, tmp_path = tempfile.mkstemp(prefix=".mntc_tmp_", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, str(out_path))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return len(payload)


def read_mntc_file(
    path: Path,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Read a quantized INT4 or INT8 .mntc file back into dequantized FP32 grids + affine vectors + quant_bits."""
    blob = path.read_bytes()
    if len(blob) < 128 or blob[:4] != MNTC_MAGIC:
        raise ValueError(f"Invalid MNTC header in {path}")
    hdr = struct.unpack("<15I8f8f", blob[4:128])
    g0_w, g0_h, g0_c = hdr[3], hdr[4], hdr[5]
    g1_w, g1_h, g1_c = hdr[6], hdr[7], hdr[8]
    g2_w, g2_h, g2_c = hdr[9], hdr[10], hdr[11]
    qbits = int(hdr[12])
    if qbits not in (4, 8):
        raise ValueError(f"Unsupported quantBits={qbits} in {path}")
    scale = torch.tensor(hdr[15:23], dtype=torch.float32, device=device)
    bias = torch.tensor(hdr[23:31], dtype=torch.float32, device=device)

    g0_bytes = g0_w * g0_h * g0_c * qbits // 8
    g1_bytes = g1_w * g1_h * g1_c * qbits // 8
    g2_bytes = g2_w * g2_h * g2_c * qbits // 8
    raw = np.frombuffer(blob[128 : 128 + g0_bytes + g1_bytes + g2_bytes], dtype=np.uint8)

    def unpack(arr: np.ndarray, h: int, w: int, ch: int) -> torch.Tensor:
        if qbits == 8:
            vals = (arr.astype(np.float32) / 255.0) * 2.0 - 1.0
            return torch.from_numpy(vals.reshape(h, w, ch).transpose(2, 0, 1).copy()).to(device)
        lo = (arr & 0x0F).astype(np.float32)
        hi = ((arr >> 4) & 0x0F).astype(np.float32)
        q = np.empty(arr.size * 2, dtype=np.float32)
        q[0::2] = lo
        q[1::2] = hi
        vals = (q / 15.0) * 2.0 - 1.0
        return torch.from_numpy(vals.reshape(h, w, ch).transpose(2, 0, 1).copy()).to(device)

    g0 = unpack(raw[:g0_bytes], g0_h, g0_w, g0_c)
    g1 = unpack(raw[g0_bytes : g0_bytes + g1_bytes], g1_h, g1_w, g1_c)
    g2 = unpack(raw[g0_bytes + g1_bytes :], g2_h, g2_w, g2_c)
    return g0, g1, g2, scale, bias, qbits


def evaluate_material(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    mlp: nn.Module,
    mips: List[torch.Tensor],
    ref_nor_m0: np.ndarray,
    scale: torch.Tensor,
    bias: torch.Tensor,
    device: torch.device,
    quant_bits: int = 4,
) -> Tuple[dict, np.ndarray]:
    mlp.eval()
    results = {}
    pred_m0_full = None
    with torch.no_grad():
        for lvl in (0, 1):
            sz = TEX_RES >> lvl
            rows = []
            for r0 in range(0, sz, 64):
                ys, xs = torch.meshgrid(
                    torch.arange(r0, min(r0 + 64, sz), device=device),
                    torch.arange(sz, device=device),
                    indexing="ij",
                )
                feat = gather_ntc_features(
                    g0, g1, g2, ys.reshape(-1), xs.reshape(-1),
                    mip_level=lvl, qmode="eval", quant_bits=quant_bits,
                )
                out = mlp(feat) * scale + bias
                rows.append(out.reshape(-1, sz, 8))
            pred = torch.cat(rows, dim=0).cpu().numpy()
            tgt = mips[lvl].cpu().numpy()

            p_alb = np.clip(pred[:, :, :3], 0.0, 1.0)
            mse_alb = float(np.mean(((p_alb - tgt[:, :, :3]) * 255.0) ** 2))
            psnr_alb = 10.0 * math.log10(255.0**2 / max(mse_alb, 1e-9))

            pxy = np.clip(pred[:, :, 3:5], -1.0, 1.0)
            pz = np.sqrt(np.maximum(1.0 - pxy[:, :, 0] ** 2 - pxy[:, :, 1] ** 2, 0.0025))
            pn = np.stack([pxy[:, :, 0], pxy[:, :, 1], pz], axis=2)
            pn /= np.maximum(np.linalg.norm(pn, axis=2, keepdims=True), 1e-6)

            if lvl == 0:
                rn = ref_nor_m0
                pred_m0_full = pred
            else:
                rxy = tgt[:, :, 3:5]
                rz = np.sqrt(np.maximum(1.0 - rxy[:, :, 0] ** 2 - rxy[:, :, 1] ** 2, 0.0025))
                rn = np.stack([rxy[:, :, 0], rxy[:, :, 1], rz], axis=2)
                rn /= np.maximum(np.linalg.norm(rn, axis=2, keepdims=True), 1e-6)

            ang = float(np.degrees(np.arccos(np.clip(np.sum(pn * rn, axis=2), -1.0, 1.0))).mean())
            pn_u8 = np.clip((pn * 0.5 + 0.5) * 255.0, 0.0, 255.0)
            rn_u8 = np.clip((rn * 0.5 + 0.5) * 255.0, 0.0, 255.0)
            psnr_nor = 10.0 * math.log10(255.0**2 / max(float(np.mean((pn_u8 - rn_u8) ** 2)), 1e-9))

            p_orm = np.clip(pred[:, :, 5:8], 0.0, 1.0)
            mse_orm = float(np.mean(((p_orm - tgt[:, :, 5:8]) * 255.0) ** 2))
            psnr_orm = 10.0 * math.log10(255.0**2 / max(mse_orm, 1e-9))

            ch_psnr = []
            for ci in range(3):
                cm = float(np.mean(((p_orm[:, :, ci] - tgt[:, :, 5 + ci]) * 255.0) ** 2))
                ch_psnr.append(round(10.0 * math.log10(255.0**2 / max(cm, 1e-9)), 2))

            if lvl == 0:
                results["albedo_psnr_db"] = round(psnr_alb, 2)
                results["normal_psnr_db"] = round(psnr_nor, 2)
                results["normal_ang_err_deg"] = round(ang, 3)
                results["orm_psnr_db"] = round(psnr_orm, 2)
                results["ao_psnr_db"] = ch_psnr[0]
                results["roughness_psnr_db"] = ch_psnr[1]
                results["metallic_psnr_db"] = ch_psnr[2]
            else:
                results["mip1_albedo_psnr_db"] = round(psnr_alb, 2)
                results["mip1_normal_ang_err_deg"] = round(ang, 3)
                results["mip1_orm_psnr_db"] = round(psnr_orm, 2)

    assert pred_m0_full is not None
    return results, pred_m0_full


def export_shared_decoder(mlp: NtcSharedDecoder, out_dir: Path = NTC_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = [
        ("W1", mlp.l1.weight.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("b1", mlp.l1.bias.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("W2", mlp.l2.weight.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("b2", mlp.l2.bias.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("W3", mlp.l3.weight.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("b3", mlp.l3.bias.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("W4", mlp.l4.weight.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("b4", mlp.l4.bias.detach().float().cpu().numpy().reshape(-1).tolist()),
    ]
    mnrw_path = out_dir / "ntc_shared_decoder.mnrw"
    save_mnrw(str(mnrw_path), tensors)

    conv_model = mlp.to_conv2d_module()
    onnx_path = out_dir / "ntc_shared_decoder_tile256.onnx"
    dummy = torch.zeros((1, 32, 256, 256), dtype=torch.float32)
    torch.onnx.export(
        conv_model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        do_constant_folding=True,
    )
    print(f"[Export] Shared decoder MNRW ({mnrw_path.stat().st_size/1024:.1f} KB) -> {mnrw_path}")
    print(f"[Export] Shared decoder ONNX ({onnx_path.stat().st_size/1024:.1f} KB) -> {onnx_path}")


class NtcFast32Decoder(nn.Module):
    """Distilled 32-wide Residual MLP (32->32->32->8, 2,304 vs 10,752 = 4.67x fewer MACs/px than 64-wide)
    operating on the EXACT SAME unified .mntc latents for zero-cache mobile NTC-Inline shading."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(32, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.l1(x))
        h2 = F.relu(self.l2(h1) + h1)
        return self.l3(h2)


def distill_fast32_decoder(slots: List[str], device: torch.device, steps: int = 2600) -> Path:
    """Distill the 32-wide mobile inline MLP across all available tiers (medium + high + low if present)."""
    print(f"\n=== Distilling Fast 32-Wide Mobile Inline Decoder ({steps} steps, 4.67x fewer MACs/px) ===")
    w_ch = torch.tensor(WAVE2_W_CH, device=device)
    samples: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, List[torch.Tensor], np.ndarray]] = []
    mips_cache: Dict[str, Tuple[List[torch.Tensor], np.ndarray]] = {}
    for s in slots:
        mips_cache[s] = load_material_mips(s, device)

    for tier in ("medium", "high", "low"):
        tdir = get_tier_dir(tier)
        if all((tdir / f"{s}.mntc").exists() for s in slots):
            for s in slots:
                g0, g1, g2, std_y, mean_y, qbits = read_mntc_file(tdir / f"{s}.mntc", device)
                mips, ref_nor = mips_cache[s]
                samples.append((f"{tier}:{s}", g0, g1, g2, std_y, mean_y, qbits, mips, ref_nor))

    fast = NtcFast32Decoder().to(device)
    opt = torch.optim.Adam(fast.parameters(), lr=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    t0 = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = [samples[(step * 4 + k) % len(samples)] for k in range(4)]
        tot = 0.0
        for _, g0, g1, g2, std_y, mean_y, qbits, mips, _ in batch:
            y0 = torch.randint(0, 1024, (32768,), device=device)
            x0 = torch.randint(0, 1024, (32768,), device=device)
            f0 = gather_ntc_features(g0, g1, g2, y0, x0, mip_level=0, qmode="eval", quant_bits=qbits)
            d0 = (fast(f0) * std_y + mean_y) - mips[0][y0, x0]
            l0 = ((d0 * d0) * w_ch).mean() + 0.04 * (d0.abs() * w_ch).mean()

            y1 = torch.randint(0, 512, (6144,), device=device)
            x1 = torch.randint(0, 512, (6144,), device=device)
            f1 = gather_ntc_features(g0, g1, g2, y1, x1, mip_level=1, qmode="eval", quant_bits=qbits)
            d1 = (fast(f1) * std_y + mean_y) - mips[1][y1, x1]
            l1 = ((d1 * d1) * w_ch).mean() + 0.04 * (d1.abs() * w_ch).mean()

            y2 = torch.randint(0, 256, (1536,), device=device)
            x2 = torch.randint(0, 256, (1536,), device=device)
            f2 = gather_ntc_features(g0, g1, g2, y2, x2, mip_level=2, qmode="eval", quant_bits=qbits)
            d2 = (fast(f2) * std_y + mean_y) - mips[2][y2, x2]
            l2 = ((d2 * d2) * w_ch).mean() + 0.04 * (d2.abs() * w_ch).mean()
            tot = tot + (l0 + 0.25 * l1 + 0.08 * l2)
        (tot / len(batch)).backward()
        opt.step()
        sched.step()
        if (step + 1) % 650 == 0 or step == steps - 1:
            print(f"  fast32 step {step+1:4d}/{steps} | loss={tot.item()/len(batch):.5f} | elapsed={time.time()-t0:.1f}s")

    tensors = [
        ("W1", fast.l1.weight.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("b1", fast.l1.bias.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("W2", fast.l2.weight.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("b2", fast.l2.bias.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("W3", fast.l3.weight.detach().float().cpu().numpy().reshape(-1).tolist()),
        ("b3", fast.l3.bias.detach().float().cpu().numpy().reshape(-1).tolist()),
    ]
    out_path = NTC_DIR / "ntc_shared_decoder_fast32.mnrw"
    save_mnrw(str(out_path), tensors)

    fast.eval()
    albs, nors, orms = [], [], []
    for key, g0, g1, g2, std_y, mean_y, qbits, mips, ref_nor in samples:
        if not key.startswith("medium:"):
            continue
        met, _ = evaluate_material(g0, g1, g2, fast, mips, ref_nor, std_y, mean_y, device, quant_bits=qbits)
        albs.append(met["albedo_psnr_db"])
        nors.append(met["normal_ang_err_deg"])
        orms.append(met["orm_psnr_db"])
    print(f"[Export] Fast32 MNRW ({out_path.stat().st_size/1024:.2f} KB) -> {out_path} | "
          f"Medium Avg Alb={np.mean(albs):.2f} dB, Nor={np.mean(nors):.2f} deg, ORM={np.mean(orms):.2f} dB")
    return out_path


def encode_material_frozen(
    slot: str,
    mlp: NtcSharedDecoder,
    mips: List[torch.Tensor],
    ref_nor: np.ndarray,
    edge_pool: Tuple[torch.Tensor, torch.Tensor],
    tier: str,
    refine_steps: int,
    w_ch: torch.Tensor,
    device: torch.device,
    init_grids: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    out_path: Optional[Path] = None,
) -> Tuple[dict, float, int]:
    """Optimize a single material's latent pyramid for any bitrate tier against a 100% frozen shared decoder."""
    cfg = TIER_PRESETS[tier]
    g0_res, g1_res, g2_res = cfg["g0_res"], cfg["g1_res"], cfg["g2_res"]
    qbits = cfg["quant_bits"]

    mean_y = mips[0].mean(dim=(0, 1))
    std_y = mips[0].std(dim=(0, 1)).clamp(min=0.05)

    if init_grids is not None and int(init_grids[0].shape[1]) == g0_res:
        g0 = nn.Parameter(init_grids[0].detach().clone())
        g1 = nn.Parameter(init_grids[1].detach().clone())
        g2 = nn.Parameter(init_grids[2].detach().clone())
        lr0 = 0.024
    else:
        g0 = nn.Parameter(torch.randn(G0_CH, g0_res, g0_res, device=device) * 0.1)
        g1 = nn.Parameter(torch.randn(G1_CH, g1_res, g1_res, device=device) * 0.1)
        g2 = nn.Parameter(torch.randn(G2_CH, g2_res, g2_res, device=device) * 0.1)
        lr0 = 0.032

    def compute_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return ((diff * diff) * w_ch).mean() + 0.04 * (diff.abs() * w_ch).mean()

    tm = time.time()
    opt_m = torch.optim.Adam([g0, g1, g2], lr=lr0)
    sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=refine_steps, eta_min=6e-4)
    for step in range(refine_steps):
        qm = "noise" if step < int(refine_steps * 0.72) else "ste"
        y0, x0 = sample_mip0_coords(98304, edge_pool, edge_ratio=0.20, device=device)
        f0 = gather_ntc_features(g0, g1, g2, y0, x0, mip_level=0, qmode=qm, quant_bits=qbits)
        l0 = compute_loss(mlp(f0) * std_y + mean_y, mips[0][y0, x0])

        y1 = torch.randint(0, 512, (12288,), device=device)
        x1 = torch.randint(0, 512, (12288,), device=device)
        f1 = gather_ntc_features(g0, g1, g2, y1, x1, mip_level=1, qmode=qm, quant_bits=qbits)
        l1 = compute_loss(mlp(f1) * std_y + mean_y, mips[1][y1, x1])

        y2 = torch.randint(0, 256, (2048,), device=device)
        x2 = torch.randint(0, 256, (2048,), device=device)
        f2 = gather_ntc_features(g0, g1, g2, y2, x2, mip_level=2, qmode=qm, quant_bits=qbits)
        l2 = compute_loss(mlp(f2) * std_y + mean_y, mips[2][y2, x2])

        loss = l0 + 0.25 * l1 + 0.08 * l2
        opt_m.zero_grad(set_to_none=True)
        loss.backward()
        opt_m.step()
        sched_m.step()

    elapsed_s = time.time() - tm
    nbytes = 0
    if out_path is not None:
        nbytes = write_mntc_file(out_path, g0, g1, g2, std_y, mean_y, quant_bits=qbits)
    else:
        nbytes = 128 + (g0_res * g0_res * G0_CH + g1_res * g1_res * G1_CH + g2_res * g2_res * G2_CH) * qbits // 8
    met, _ = evaluate_material(g0, g1, g2, mlp, mips, ref_nor, std_y, mean_y, device, quant_bits=qbits)
    met["bytes"] = int(nbytes)
    met["bpp_total_with_mips"] = round((nbytes * 8.0) / (TEX_RES * TEX_RES), 2)
    met["encode_sec"] = round(elapsed_s, 2)
    return met, elapsed_s, nbytes


def train_shared_decoder(
    train_slots: List[str],
    all_mips: Dict[str, List[torch.Tensor]],
    edge_pools: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    joint_steps: int,
    w_ch: torch.Tensor,
    device: torch.device,
) -> Tuple[NtcSharedDecoder, Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Jointly train ONE universal 64-wide decoder across Medium/High/Low quant & scale distributions."""
    mlp = NtcSharedDecoder(32, 64, 8).to(device)
    grids: Dict[str, Tuple[nn.Parameter, nn.Parameter, nn.Parameter]] = {}
    affines: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    grid_params: List[nn.Parameter] = []

    for s in train_slots:
        mips = all_mips[s]
        mean_y = mips[0].mean(dim=(0, 1))
        std_y = mips[0].std(dim=(0, 1)).clamp(min=0.05)
        affines[s] = (std_y, mean_y)
        g0 = nn.Parameter(torch.randn(G0_CH, 512, 512, device=device) * 0.1)
        g1 = nn.Parameter(torch.randn(G1_CH, 256, 256, device=device) * 0.1)
        g2 = nn.Parameter(torch.randn(G2_CH, 128, 128, device=device) * 0.1)
        grids[s] = (g0, g1, g2)
        grid_params.extend([g0, g1, g2])

    def compute_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return ((diff * diff) * w_ch).mean() + 0.04 * (diff.abs() * w_ch).mean()

    t0 = time.time()
    print(f"\n=== Stage 1: Joint Universal NPU Decoder Training ({joint_steps} steps across {len(train_slots)} materials) ===")
    opt = torch.optim.Adam([
        {"params": grid_params, "lr": 0.04},
        {"params": mlp.parameters(), "lr": 0.006},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=joint_steps, eta_min=4e-4)

    for step in range(joint_steps):
        opt.zero_grad(set_to_none=True)
        batch_n = min(4, len(train_slots))
        batch_slots = [train_slots[(step * batch_n + k) % len(train_slots)] for k in range(batch_n)]
        qm = "noise" if step < int(joint_steps * 0.85) else "ste"
        # Expose the single shared decoder to INT4 (Medium 70%), INT8 (High 20%), and 256/128/64 INT8 (Low 10%)
        mod10 = step % 10
        step_qbits = 8 if mod10 in (7, 8, 9) else 4
        use_low_scale = (mod10 == 9)

        tot_loss = 0.0
        for s in batch_slots:
            g0, g1, g2 = grids[s]
            if use_low_scale:
                g0_u = F.avg_pool2d(g0.unsqueeze(0), 2).squeeze(0)
                g1_u = F.avg_pool2d(g1.unsqueeze(0), 2).squeeze(0)
                g2_u = F.avg_pool2d(g2.unsqueeze(0), 2).squeeze(0)
            else:
                g0_u, g1_u, g2_u = g0, g1, g2
            std_y, mean_y = affines[s]
            mips = all_mips[s]

            y0, x0 = sample_mip0_coords(49152, edge_pools[s], edge_ratio=0.20, device=device)
            f0 = gather_ntc_features(g0_u, g1_u, g2_u, y0, x0, mip_level=0, qmode=qm, quant_bits=step_qbits)
            l0 = compute_loss(mlp(f0) * std_y + mean_y, mips[0][y0, x0])

            y1 = torch.randint(0, 512, (8192,), device=device)
            x1 = torch.randint(0, 512, (8192,), device=device)
            f1 = gather_ntc_features(g0_u, g1_u, g2_u, y1, x1, mip_level=1, qmode=qm, quant_bits=step_qbits)
            l1 = compute_loss(mlp(f1) * std_y + mean_y, mips[1][y1, x1])

            y2 = torch.randint(0, 256, (2048,), device=device)
            x2 = torch.randint(0, 256, (2048,), device=device)
            f2 = gather_ntc_features(g0_u, g1_u, g2_u, y2, x2, mip_level=2, qmode=qm, quant_bits=step_qbits)
            l2 = compute_loss(mlp(f2) * std_y + mean_y, mips[2][y2, x2])
            tot_loss = tot_loss + (l0 + 0.25 * l1 + 0.08 * l2)
        (tot_loss / batch_n).backward()
        opt.step()
        sched.step()
        if (step + 1) % 750 == 0 or step == joint_steps - 1:
            print(f"  step {step+1:4d}/{joint_steps} | loss={tot_loss.item()/batch_n:.5f} | elapsed={time.time()-t0:.1f}s")

    for p in mlp.parameters():
        p.requires_grad_(False)
    detached_grids = {s: (g[0].detach(), g[1].detach(), g[2].detach()) for s, g in grids.items()}
    return mlp, detached_grids


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Unified Multi-Tier Mobile NTC (.mntc) + Single-Graph NPU Decoder.")
    parser.add_argument("--joint-steps", type=int, default=3000, help="Joint shared-decoder training steps (default 3000)")
    parser.add_argument("--refine-steps", type=int, default=1800, help="Per-material frozen-decoder refine steps (default 1800)")
    parser.add_argument("--tier", choices=("medium", "high", "low"), default="medium", help="Target bitrate tier (default medium)")
    parser.add_argument("--all-tiers", action="store_true", help="Encode medium, high, and low tiers against the same frozen decoder")
    parser.add_argument("--reuse-decoder", action="store_true", help="Load frozen ntc_shared_decoder.mnrw instead of retraining")
    parser.add_argument("--encode-slot", type=str, default="", help="Encode a single new material slot against existing frozen decoder")
    parser.add_argument("--distill-fast32", action="store_true", help="Distill 32-wide mobile inline weights from existing .mntc files and exit")
    parser.add_argument("--skip-fast32", action="store_true", help="Skip automatic fast32 mobile inline distillation after full retrain")
    parser.add_argument("--fast32-steps", type=int, default=2600, help="Distillation steps for --distill-fast32 (default 2600)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    print(f"=== Mobile NTC Unified Multi-Tier Encoder (Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")

    manifest_path = LAB_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"materials": [], "summary": {}}
    slots = [m["slot"] for m in manifest.get("materials", [])]
    if not args.encode_slot and not slots:
        raise FileNotFoundError(f"Missing or empty manifest: {manifest_path}")
    if args.distill_fast32:
        distill_fast32_decoder(slots, device, steps=args.fast32_steps)
        return 0

    w_ch = torch.tensor(WAVE2_W_CH, device=device)
    t0 = time.time()

    slots_to_process = [args.encode_slot] if args.encode_slot else slots
    all_mips: Dict[str, List[torch.Tensor]] = {}
    all_nors: Dict[str, np.ndarray] = {}
    edge_pools: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    print(f"Loading {len(slots_to_process)} 1K PBR material(s) (Mip 0/1/2 + edge pools)...")
    for s in slots_to_process:
        mips, ref_nor = load_material_mips(s, device)
        all_mips[s] = mips
        all_nors[s] = ref_nor
        edge_pools[s] = build_edge_sample_pool(mips[0], top_frac=0.25)

    warm_grids: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    if args.encode_slot or args.reuse_decoder:
        mlp = NtcSharedDecoder(32, 64, 8).to(device)
        mlp.load_from_mnrw(NTC_DIR / "ntc_shared_decoder.mnrw", device)
        for p in mlp.parameters():
            p.requires_grad_(False)
        print(f"Loaded frozen universal decoder from {NTC_DIR / 'ntc_shared_decoder.mnrw'}")
    else:
        mlp, warm_grids = train_shared_decoder(slots, all_mips, edge_pools, args.joint_steps, w_ch, device)
        export_shared_decoder(mlp)

    tiers_to_run = ["medium", "high", "low"] if args.all_tiers else [args.tier]
    for tier in tiers_to_run:
        cfg = TIER_PRESETS[tier]
        tdir = get_tier_dir(tier)
        tdir.mkdir(parents=True, exist_ok=True)
        steps_for_tier = max(args.refine_steps, 2200) if (args.encode_slot or args.reuse_decoder or tier != "medium") else args.refine_steps
        print(f"\n=== Stage 2 [{cfg['label']}]: Per-Material Frozen-Decoder Encoding ({steps_for_tier} steps/mat) ===")
        tier_metrics: Dict[str, dict] = {}
        for s in slots_to_process:
            init_g = warm_grids.get(s) if tier in ("medium", "high") else None
            met, elapsed_s, nbytes = encode_material_frozen(
                slot=s,
                mlp=mlp,
                mips=all_mips[s],
                ref_nor=all_nors[s],
                edge_pool=edge_pools[s],
                tier=tier,
                refine_steps=steps_for_tier,
                w_ch=w_ch,
                device=device,
                init_grids=init_g,
                out_path=tdir / f"{s}.mntc",
            )
            tier_metrics[s] = met
            print(
                f"  [{tier.upper():6s}] {s:20s} ({elapsed_s:4.1f}s, {nbytes/1024:6.1f}KB, {met['bpp_total_with_mips']:4.2f}bpp) | "
                f"Alb={met['albedo_psnr_db']:5.2f}dB Nor={met['normal_ang_err_deg']:.3f}deg "
                f"ORM={met['orm_psnr_db']:5.2f}dB (A={met['ao_psnr_db']:.1f} R={met['roughness_psnr_db']:.1f} M={met['metallic_psnr_db']:.1f})"
            )

        if not args.encode_slot:
            vals = list(tier_metrics.values())
            shared_bytes = (NTC_DIR / "ntc_shared_decoder.mnrw").stat().st_size
            tot_bytes = sum(v["bytes"] for v in vals) + shared_bytes
            print(
                f"  >>> {cfg['label']} 12-Mat Avg: {tot_bytes/(1024*1024):.2f} MiB ({(tot_bytes*8)/(TEX_RES*TEX_RES*len(vals)):.2f} bpp) | "
                f"Alb={np.mean([v['albedo_psnr_db'] for v in vals]):.2f} dB, "
                f"Nor={np.mean([v['normal_ang_err_deg'] for v in vals]):.3f} deg, "
                f"ORM={np.mean([v['orm_psnr_db'] for v in vals]):.2f} dB "
                f"(AO={np.mean([v['ao_psnr_db'] for v in vals]):.2f}, Rough={np.mean([v['roughness_psnr_db'] for v in vals]):.2f}, Met={np.mean([v['metallic_psnr_db'] for v in vals]):.2f})"
            )

    if not args.encode_slot and not args.skip_fast32:
        distill_fast32_decoder(slots, device, steps=args.fast32_steps)

    print(f"\nTotal Wave 2 NTC encoding time: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
