#!/usr/bin/env python3
"""
Mobile Neural Texture Compression (NTC) Unified Encoder & Single-Graph NPU Exporter.

Architecture (Scheme A: Unified .mntc Asset + Single-Graph Static NPU/GPU Tile Decoder):
  - Compresses all 8 correlated PBR channels jointly per material:
      ch 0..2 : Albedo RGB (perceptual sRGB [0, 1])
      ch 3..4 : Tangent-Space Normal XY ([-1, 1], Z reconstructed analytically)
      ch 5..7 : ORM (AO, Roughness, Metallic in [0, 1])
  - Compact Multi-Resolution INT4 Quantized Latent Grids per material (608 KB = 4.75 bpp):
      G0 : 512x512 x 4ch INT4 (512 KB, 4-corner fetch -> 16 features)
      G1 : 256x256 x 2ch INT4 ( 64 KB, 4-corner fetch ->  8 features)
      G2 : 128x128 x 4ch INT4 ( 32 KB, bilinear fetch ->  4 features)
      Phase: sub-cell & mip-level phase encoding      ->  4 features  => 32 input channels total
  - ONE Single-Graph Static-Weight NPU Residual Decoder (32 -> 64 -> 64 -> 64 -> 8, 1x1 Conv2D + ReLU):
      * Compiled ONCE at runtime across ALL materials (12 or 1,000+)!
      * Runs natively on Dimensity 9400 NPU 890 (Android NNAPI Zero-Copy AHB),
        Qualcomm QNN HTP, Apple CoreML ANE, PC DirectML NPU, and Vulkan Compute FP16 fallback!
      * Jointly supervised across Mip 0 (1024), Mip 1 (512), and Mip 2 (256) so Low-End mobile
        devices decode Mip 1 (4x faster, 4x less VRAM) directly from the EXACT SAME .mntc file!
  - Adding a new external texture NEVER retrains the shared decoder (--encode-slot <slot> freezes
    the shared decoder and optimizes only the new material's INT4 latent grid in ~15 seconds!).

Usage:
  python python/train_ntc.py                          # Jointly train shared decoder + all 12 CC0 materials
  python python/train_ntc.py --encode-slot 12_custom  # Encode a brand-new external material against frozen decoder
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
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from mnr_format import save_mnrw  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parent
LAB_DIR = REPO_ROOT / "assets" / "ntc_lab"
NTC_DIR = LAB_DIR / "ntc"

MNTC_MAGIC = b"MNTC"
MNTC_VERSION = 1

G0_RES, G0_CH = 512, 4
G1_RES, G1_CH = 256, 2
G2_RES, G2_CH = 128, 4
TEX_RES = 1024


def quant_int4(x: torch.Tensor, mode: str = "ste") -> torch.Tensor:
    """16-level uniform INT4 quantization in [-1, 1] (nibble q in 0..15 -> q * 2/15 - 1)."""
    xc = torch.clamp(x, -1.0, 1.0)
    if mode == "noise":
        noise = (torch.rand_like(xc) - 0.5) * (2.0 / 15.0)
        return torch.clamp(xc + noise, -1.0, 1.0)
    q = torch.round((xc + 1.0) * 7.5) * (2.0 / 15.0) - 1.0
    return xc + (q - xc).detach()


def pack_int4_grid(grid_chw: torch.Tensor) -> bytes:
    """Pack [C, H, W] float tensor into [H, W, C/2] uint8 packed INT4 nibbles."""
    g = torch.clamp(grid_chw.detach().float(), -1.0, 1.0)
    q = torch.round((g + 1.0) * 7.5).clamp(0, 15).to(torch.uint8).cpu().numpy()  # [C, H, W]
    c, h, w = q.shape
    assert c % 2 == 0
    q_hwc = np.transpose(q, (1, 2, 0))  # [H, W, C]
    lo = q_hwc[:, :, 0::2] & 0x0F
    hi = (q_hwc[:, :, 1::2] & 0x0F) << 4
    packed = (lo | hi).astype(np.uint8)
    return packed.tobytes()


def gather_ntc_features(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    ys: torch.Tensor,
    xs: torch.Tensor,
    mip_level: int = 0,
    qmode: str = "ste",
) -> torch.Tensor:
    """
    Bit-exact feature gather matching shaders/ntc_pack_tile.comp and shaders/ntc_decode_tile.comp.
      mip_level=0: output 1024x1024 (Flagship)
      mip_level=1: output  512x512  (Low/Mid-End Mobile 1/4 cost, pre-filtered)
      mip_level=2: output  256x256  (Ultra-Low-End / Instant preview 1/16 cost, pre-filtered)
    """
    q0 = quant_int4(g0, qmode)
    q1 = quant_int4(g1, qmode)
    q2 = quant_int4(g2, qmode)

    out_res = TEX_RES >> mip_level
    vy = ys << mip_level
    vx = xs << mip_level

    # G0 (512x512 x 4ch): 4 corners -> 16 features
    y0 = (vy >> 1) & (G0_RES - 1)
    x0 = (vx >> 1) & (G0_RES - 1)
    y0p = (y0 + 1) & (G0_RES - 1)
    x0p = (x0 + 1) & (G0_RES - 1)
    f0 = torch.cat([q0[:, y0, x0], q0[:, y0, x0p], q0[:, y0p, x0], q0[:, y0p, x0p]], dim=0)

    # G1 (256x256 x 2ch): 4 corners -> 8 features
    y1 = (vy >> 2) & (G1_RES - 1)
    x1 = (vx >> 2) & (G1_RES - 1)
    y1p = (y1 + 1) & (G1_RES - 1)
    x1p = (x1 + 1) & (G1_RES - 1)
    f1 = torch.cat([q1[:, y1, x1], q1[:, y1, x1p], q1[:, y1p, x1], q1[:, y1p, x1p]], dim=0)

    # G2 (128x128 x 4ch): periodic bilinear interpolation -> 4 features
    scale2 = float(G2_RES) / float(out_res)
    gy2 = (ys.float() + 0.5) * scale2 - 0.5
    gx2 = (xs.float() + 0.5) * scale2 - 0.5
    iy = torch.floor(gy2).long()
    ix = torch.floor(gx2).long()
    fy = (gy2 - iy.float()).unsqueeze(0)
    fx = (gx2 - ix.float()).unsqueeze(0)
    iy0, iy1 = iy & (G2_RES - 1), (iy + 1) & (G2_RES - 1)
    ix0, ix1 = ix & (G2_RES - 1), (ix + 1) & (G2_RES - 1)
    f2 = (
        (1.0 - fy) * (1.0 - fx) * q2[:, iy0, ix0]
        + (1.0 - fy) * fx * q2[:, iy0, ix1]
        + fy * (1.0 - fx) * q2[:, iy1, ix0]
        + fy * fx * q2[:, iy1, ix1]
    )

    # Exact sub-cell & mip-level phase (4 features in [-1, 1])
    if mip_level == 0:
        p0x = (xs & 1).float() * 2.0 - 1.0
        p0y = (ys & 1).float() * 2.0 - 1.0
        p1x = (xs & 3).float() * (2.0 / 3.0) - 1.0
        p1y = (ys & 3).float() * (2.0 / 3.0) - 1.0
    elif mip_level == 1:
        p0x = torch.zeros_like(xs, dtype=torch.float32)
        p0y = torch.zeros_like(ys, dtype=torch.float32)
        p1x = (xs & 1).float() * (4.0 / 3.0) - (2.0 / 3.0)
        p1y = (ys & 1).float() * (4.0 / 3.0) - (2.0 / 3.0)
    else:
        z = torch.zeros_like(xs, dtype=torch.float32)
        p0x, p0y, p1x, p1y = z, z, z, z

    ph = torch.stack([p0x, p0y, p1x, p1y], dim=0)
    return torch.cat([f0, f1, f2, ph], dim=0).t()  # [N, 32]


class NtcSharedDecoder(nn.Module):
    """
    Exact 4-layer Residual 1x1 Conv2D / Linear ReLU decoder matching:
      - AndroidNnapiRuntime (Dimensity 9400 NPU 890 Zero-Copy AHB)
      - OnnxRuntimeBackend (PC DirectML NPU / CPU)
      - QualcommQnnRuntime / AppleCoreMlRuntime
      - Vulkan Compute FP16 Fallback (shaders/ntc_decode_tile.comp)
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
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s_np = scale.detach().float().cpu().numpy().astype(np.float32)
    b_np = bias.detach().float().cpu().numpy().astype(np.float32)
    p0 = pack_int4_grid(g0)
    p1 = pack_int4_grid(g1)
    p2 = pack_int4_grid(g2)
    header = MNTC_MAGIC + struct.pack(
        "<15I8f8f",
        MNTC_VERSION,
        TEX_RES,
        TEX_RES,
        G0_RES,
        G0_RES,
        G0_CH,
        G1_RES,
        G1_RES,
        G1_CH,
        G2_RES,
        G2_RES,
        G2_CH,
        4,  # quantBits
        3,  # flags: bit0=sharedDecoder, bit1=multiMipPhase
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


def evaluate_material(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    mlp: NtcSharedDecoder,
    mips: List[torch.Tensor],
    ref_nor_m0: np.ndarray,
    scale: torch.Tensor,
    bias: torch.Tensor,
    device: torch.device,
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
                feat = gather_ntc_features(g0, g1, g2, ys.reshape(-1), xs.reshape(-1), mip_level=lvl, qmode="ste")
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

            if lvl == 0:
                results["albedo_psnr_db"] = round(psnr_alb, 2)
                results["normal_psnr_db"] = round(psnr_nor, 2)
                results["normal_ang_err_deg"] = round(ang, 3)
                results["orm_psnr_db"] = round(psnr_orm, 2)
            else:
                results["mip1_albedo_psnr_db"] = round(psnr_alb, 2)
                results["mip1_normal_ang_err_deg"] = round(ang, 3)

    assert pred_m0_full is not None
    return results, pred_m0_full


def export_shared_decoder(mlp: NtcSharedDecoder) -> None:
    NTC_DIR.mkdir(parents=True, exist_ok=True)
    # 1. MNRW v1 weights (used by Vulkan Compute FP16 AND Android NNAPI Zero-Copy NPU 890!)
    # Store ordered (name, flat_float_list) in [C_out, C_in] layout matching Neural GI .mnrw convention!
    tensors = [
        ("W1", mlp.l1.weight.detach().float().cpu().numpy().reshape(-1).tolist()),  # [64, 32]
        ("b1", mlp.l1.bias.detach().float().cpu().numpy().reshape(-1).tolist()),    # [64]
        ("W2", mlp.l2.weight.detach().float().cpu().numpy().reshape(-1).tolist()),  # [64, 64]
        ("b2", mlp.l2.bias.detach().float().cpu().numpy().reshape(-1).tolist()),    # [64]
        ("W3", mlp.l3.weight.detach().float().cpu().numpy().reshape(-1).tolist()),  # [64, 64]
        ("b3", mlp.l3.bias.detach().float().cpu().numpy().reshape(-1).tolist()),    # [64]
        ("W4", mlp.l4.weight.detach().float().cpu().numpy().reshape(-1).tolist()),  # [8, 64]
        ("b4", mlp.l4.bias.detach().float().cpu().numpy().reshape(-1).tolist()),    # [8]
    ]
    mnrw_path = NTC_DIR / "ntc_shared_decoder.mnrw"
    save_mnrw(str(mnrw_path), tensors)

    # 2. Static-shape ONNX [1, 32, 256, 256] -> [1, 8, 256, 256] (DirectML / QNN / CoreML / CPU!)
    conv_model = mlp.to_conv2d_module()
    onnx_path = NTC_DIR / "ntc_shared_decoder_tile256.onnx"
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


def read_mntc_file(path: Path, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read a quantized INT4 .mntc file back into dequantized FP32 grids + affine vectors."""
    blob = path.read_bytes()
    if len(blob) < 128 or blob[:4] != MNTC_MAGIC:
        raise ValueError(f"Invalid MNTC header in {path}")
    hdr = struct.unpack("<15I8f8f", blob[4:128])
    scale = torch.tensor(hdr[15:23], dtype=torch.float32, device=device)
    bias = torch.tensor(hdr[23:31], dtype=torch.float32, device=device)
    g0_bytes = G0_RES * G0_RES * G0_CH // 2
    g1_bytes = G1_RES * G1_RES * G1_CH // 2
    g2_bytes = G2_RES * G2_RES * G2_CH // 2
    raw = np.frombuffer(blob[128 : 128 + g0_bytes + g1_bytes + g2_bytes], dtype=np.uint8)

    def unpack(arr: np.ndarray, res: int, ch: int) -> torch.Tensor:
        lo = (arr & 0x0F).astype(np.float32)
        hi = ((arr >> 4) & 0x0F).astype(np.float32)
        q = np.empty(arr.size * 2, dtype=np.float32)
        q[0::2] = lo
        q[1::2] = hi
        vals = (q / 15.0) * 2.0 - 1.0
        return torch.from_numpy(vals.reshape(res, res, ch).transpose(2, 0, 1).copy()).to(device)

    g0 = unpack(raw[:g0_bytes], G0_RES, G0_CH)
    g1 = unpack(raw[g0_bytes : g0_bytes + g1_bytes], G1_RES, G1_CH)
    g2 = unpack(raw[g0_bytes + g1_bytes :], G2_RES, G2_CH)
    return g0, g1, g2, scale, bias


class NtcFast32Decoder(nn.Module):
    """Distilled 32-wide Residual MLP (32->32->32->8, 2,304 vs 10,752 = 4.67x fewer MACs/px than 64-wide)
    operating on the EXACT SAME unified .mntc INT4 latents for zero-cache mobile NTC-Inline shading."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(32, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.l1(x))
        h2 = F.relu(self.l2(h1) + h1)
        return self.l3(h2)


def distill_fast32_decoder(slots: List[str], device: torch.device, steps: int = 2400) -> Path:
    """Distill the 32-wide mobile inline MLP directly against existing frozen .mntc latents + ground truth."""
    print(f"\n=== Distilling Fast 32-Wide Mobile Inline Decoder ({steps} steps, 4.67x fewer MACs/px) ===")
    w_ch = torch.tensor([5.0, 5.0, 5.0, 1.5, 1.5, 1.4, 1.8, 1.1], device=device)
    data = {}
    for s in slots:
        g0, g1, g2, std_y, mean_y = read_mntc_file(NTC_DIR / f"{s}.mntc", device)
        mips, ref_nor = load_material_mips(s, device)
        data[s] = (g0, g1, g2, std_y, mean_y, mips, ref_nor)

    fast = NtcFast32Decoder().to(device)
    opt = torch.optim.Adam(fast.parameters(), lr=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    t0 = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = [slots[(step * 4 + k) % len(slots)] for k in range(4)]
        tot = 0.0
        for s in batch:
            g0, g1, g2, std_y, mean_y, mips, _ = data[s]
            y0 = torch.randint(0, 1024, (32768,), device=device)
            x0 = torch.randint(0, 1024, (32768,), device=device)
            f0 = gather_ntc_features(g0, g1, g2, y0, x0, mip_level=0, qmode="eval")
            d0 = (fast(f0) * std_y + mean_y) - mips[0][y0, x0]
            l0 = ((d0 * d0) * w_ch).mean() + 0.04 * (d0.abs() * w_ch).mean()

            y1 = torch.randint(0, 512, (6144,), device=device)
            x1 = torch.randint(0, 512, (6144,), device=device)
            f1 = gather_ntc_features(g0, g1, g2, y1, x1, mip_level=1, qmode="eval")
            d1 = (fast(f1) * std_y + mean_y) - mips[1][y1, x1]
            l1 = ((d1 * d1) * w_ch).mean() + 0.04 * (d1.abs() * w_ch).mean()

            y2 = torch.randint(0, 256, (1536,), device=device)
            x2 = torch.randint(0, 256, (1536,), device=device)
            f2 = gather_ntc_features(g0, g1, g2, y2, x2, mip_level=2, qmode="eval")
            d2 = (fast(f2) * std_y + mean_y) - mips[2][y2, x2]
            l2 = ((d2 * d2) * w_ch).mean() + 0.04 * (d2.abs() * w_ch).mean()
            tot = tot + (l0 + 0.25 * l1 + 0.08 * l2)
        (tot / len(batch)).backward()
        opt.step()
        sched.step()
        if (step + 1) % 600 == 0 or step == steps - 1:
            print(f"  fast32 step {step+1:4d}/{steps} | loss={tot.item()/len(batch):.5f} | elapsed={time.time()-t0:.1f}s")

    tensors = [
        ("W1", fast.l1.weight.detach().float().cpu().numpy().reshape(-1).tolist()),  # [32, 32]
        ("b1", fast.l1.bias.detach().float().cpu().numpy().reshape(-1).tolist()),    # [32]
        ("W2", fast.l2.weight.detach().float().cpu().numpy().reshape(-1).tolist()),  # [32, 32]
        ("b2", fast.l2.bias.detach().float().cpu().numpy().reshape(-1).tolist()),    # [32]
        ("W3", fast.l3.weight.detach().float().cpu().numpy().reshape(-1).tolist()),  # [8, 32]
        ("b3", fast.l3.bias.detach().float().cpu().numpy().reshape(-1).tolist()),    # [8]
    ]
    out_path = NTC_DIR / "ntc_shared_decoder_fast32.mnrw"
    save_mnrw(str(out_path), tensors)

    fast.eval()
    albs, nors, orms = [], [], []
    for s in slots:
        g0, g1, g2, std_y, mean_y, mips, ref_nor = data[s]
        met, _ = evaluate_material(g0, g1, g2, fast, mips, ref_nor, std_y, mean_y, device)
        albs.append(met["albedo_psnr_db"])
        nors.append(met["normal_ang_err_deg"])
        orms.append(met["orm_psnr_db"])
    print(f"[Export] Fast32 MNRW ({out_path.stat().st_size/1024:.2f} KB) -> {out_path} | "
          f"Avg Alb={np.mean(albs):.2f} dB, Nor={np.mean(nors):.2f} deg, ORM={np.mean(orms):.2f} dB")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Unified Mobile NTC (.mntc) + Single-Graph NPU Decoder.")
    parser.add_argument("--joint-steps", type=int, default=2600, help="Joint shared-decoder training steps (default 2600)")
    parser.add_argument("--refine-steps", type=int, default=1600, help="Per-material frozen-decoder INT4 refine steps (default 1600)")
    parser.add_argument("--encode-slot", type=str, default="", help="Encode a single new material slot against existing frozen decoder")
    parser.add_argument("--distill-fast32", action="store_true", help="Distill 32-wide mobile inline weights from existing .mntc files and exit")
    parser.add_argument("--skip-fast32", action="store_true", help="Skip automatic fast32 mobile inline distillation after full retrain")
    parser.add_argument("--fast32-steps", type=int, default=2400, help="Distillation steps for --distill-fast32 (default 2400)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    print(f"=== Mobile NTC Unified Encoder (Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")

    manifest_path = LAB_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"materials": [], "summary": {}}
    slots = [m["slot"] for m in manifest.get("materials", [])]
    if not args.encode_slot and not slots:
        raise FileNotFoundError(f"Missing or empty manifest: {manifest_path}")
    if args.distill_fast32:
        distill_fast32_decoder(slots, device, steps=args.fast32_steps)
        return 0

    # Balanced perceptual channel weights (remember Normal XY is [-1,1] = 2x range -> 4x MSE scale!)
    W_CH = torch.tensor([5.0, 5.0, 5.0, 1.5, 1.5, 1.4, 1.8, 1.1], device=device)

    def compute_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        mse = ((diff * diff) * W_CH).mean()
        l1 = (diff.abs() * W_CH).mean()
        return mse + 0.04 * l1

    mlp = NtcSharedDecoder(32, 64, 8).to(device)

    if args.encode_slot:
        # Fast zero-retrain encoding of a brand-new external material against the frozen shared NPU decoder!
        from mnr_format import load_mnrw
        t_w = load_mnrw(str(NTC_DIR / "ntc_shared_decoder.mnrw"))
        with torch.no_grad():
            mlp.l1.weight.copy_(torch.tensor(t_w["W1"], dtype=torch.float32, device=device).reshape(64, 32))
            mlp.l1.bias.copy_(torch.tensor(t_w["b1"], dtype=torch.float32, device=device).reshape(64))
            mlp.l2.weight.copy_(torch.tensor(t_w["W2"], dtype=torch.float32, device=device).reshape(64, 64))
            mlp.l2.bias.copy_(torch.tensor(t_w["b2"], dtype=torch.float32, device=device).reshape(64))
            mlp.l3.weight.copy_(torch.tensor(t_w["W3"], dtype=torch.float32, device=device).reshape(64, 64))
            mlp.l3.bias.copy_(torch.tensor(t_w["b3"], dtype=torch.float32, device=device).reshape(64))
            mlp.l4.weight.copy_(torch.tensor(t_w["W4"], dtype=torch.float32, device=device).reshape(8, 64))
            mlp.l4.bias.copy_(torch.tensor(t_w["b4"], dtype=torch.float32, device=device).reshape(8))
        for p in mlp.parameters():
            p.requires_grad_(False)
        slots_to_refine = [args.encode_slot]
        grids = {}
        affines = {}
        all_mips = {}
        all_nors = {}
        t0 = time.time()
        mips, ref_nor = load_material_mips(args.encode_slot, device)
        all_mips[args.encode_slot] = mips
        all_nors[args.encode_slot] = ref_nor
        mean_y = mips[0].mean(dim=(0, 1))
        std_y = mips[0].std(dim=(0, 1)).clamp(min=0.05)
        affines[args.encode_slot] = (std_y, mean_y)
        grids[args.encode_slot] = (
            nn.Parameter(torch.randn(G0_CH, G0_RES, G0_RES, device=device) * 0.1),
            nn.Parameter(torch.randn(G1_CH, G1_RES, G1_RES, device=device) * 0.1),
            nn.Parameter(torch.randn(G2_CH, G2_RES, G2_RES, device=device) * 0.1),
        )
        refine_steps = max(args.refine_steps, 2400)
    else:
        t0 = time.time()
        print(f"Loading all {len(slots)} CC0 1K PBR materials (Mip 0/1/2)...")
        all_mips: Dict[str, List[torch.Tensor]] = {}
        all_nors: Dict[str, np.ndarray] = {}
        grids: Dict[str, Tuple[nn.Parameter, nn.Parameter, nn.Parameter]] = {}
        affines: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        grid_params: List[nn.Parameter] = []

        for s in slots:
            mips, ref_nor = load_material_mips(s, device)
            all_mips[s] = mips
            all_nors[s] = ref_nor
            mean_y = mips[0].mean(dim=(0, 1))
            std_y = mips[0].std(dim=(0, 1)).clamp(min=0.05)
            affines[s] = (std_y, mean_y)
            g0 = nn.Parameter(torch.randn(G0_CH, G0_RES, G0_RES, device=device) * 0.1)
            g1 = nn.Parameter(torch.randn(G1_CH, G1_RES, G1_RES, device=device) * 0.1)
            g2 = nn.Parameter(torch.randn(G2_CH, G2_RES, G2_RES, device=device) * 0.1)
            grids[s] = (g0, g1, g2)
            grid_params.extend([g0, g1, g2])

        # Stage 1: Jointly train the Universal Single-Graph Static NPU Decoder + all 12 latent pyramids
        print(f"\n=== Stage 1/2: Joint Universal NPU Decoder Training ({args.joint_steps} steps across 12 materials) ===")
        opt = torch.optim.Adam([
            {"params": grid_params, "lr": 0.04},
            {"params": mlp.parameters(), "lr": 0.006},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.joint_steps, eta_min=5e-4)

        for step in range(args.joint_steps):
            opt.zero_grad(set_to_none=True)
            # Sample 4 materials per step (32768 Mip0 + 8192 Mip1 + 2048 Mip2 pixels each) for fast GPU saturation
            batch_slots = [slots[(step * 4 + k) % len(slots)] for k in range(4)]
            qm = "noise" if step < int(args.joint_steps * 0.85) else "ste"
            tot_loss = 0.0
            for s in batch_slots:
                g0, g1, g2 = grids[s]
                std_y, mean_y = affines[s]
                mips = all_mips[s]
                # Mip 0 (primary 1K detail)
                y0 = torch.randint(0, 1024, (49152,), device=device)
                x0 = torch.randint(0, 1024, (49152,), device=device)
                f0 = gather_ntc_features(g0, g1, g2, y0, x0, mip_level=0, qmode=qm)
                l0 = compute_loss(mlp(f0) * std_y + mean_y, mips[0][y0, x0])
                # Mip 1 (512 low-end direct decode) + Mip 2 (256 preview)
                y1 = torch.randint(0, 512, (8192,), device=device)
                x1 = torch.randint(0, 512, (8192,), device=device)
                f1 = gather_ntc_features(g0, g1, g2, y1, x1, mip_level=1, qmode=qm)
                l1 = compute_loss(mlp(f1) * std_y + mean_y, mips[1][y1, x1])
                y2 = torch.randint(0, 256, (2048,), device=device)
                x2 = torch.randint(0, 256, (2048,), device=device)
                f2 = gather_ntc_features(g0, g1, g2, y2, x2, mip_level=2, qmode=qm)
                l2 = compute_loss(mlp(f2) * std_y + mean_y, mips[2][y2, x2])
                tot_loss = tot_loss + (l0 + 0.25 * l1 + 0.08 * l2)
            (tot_loss / len(batch_slots)).backward()
            opt.step()
            sched.step()
            if (step + 1) % 650 == 0 or step == args.joint_steps - 1:
                print(f"  step {step+1:4d}/{args.joint_steps} | loss={tot_loss.item()/len(batch_slots):.5f} | elapsed={time.time()-t0:.1f}s")

        # Freeze Universal Shared Decoder weights & export MNRW + ONNX once!
        for p in mlp.parameters():
            p.requires_grad_(False)
        export_shared_decoder(mlp)
        slots_to_refine = slots
        refine_steps = args.refine_steps

    # Stage 2: Per-Material Frozen-Decoder INT4 QAT Latent Refinement (fast ~7s/material!)
    print(f"\n=== Stage 2/2: Per-Material INT4 Latent Refinement ({refine_steps} steps/material, frozen NPU decoder) ===")
    ntc_metrics: Dict[str, dict] = {}
    for s in slots_to_refine:
        tm = time.time()
        g0, g1, g2 = grids[s]
        std_y, mean_y = affines[s]
        mips = all_mips[s]
        opt_m = torch.optim.Adam([g0, g1, g2], lr=0.025)
        sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=refine_steps, eta_min=8e-4)
        for step in range(refine_steps):
            qm = "noise" if step < int(refine_steps * 0.70) else "ste"
            y0 = torch.randint(0, 1024, (98304,), device=device)
            x0 = torch.randint(0, 1024, (98304,), device=device)
            f0 = gather_ntc_features(g0, g1, g2, y0, x0, mip_level=0, qmode=qm)
            l0 = compute_loss(mlp(f0) * std_y + mean_y, mips[0][y0, x0])

            y1 = torch.randint(0, 512, (12288,), device=device)
            x1 = torch.randint(0, 512, (12288,), device=device)
            f1 = gather_ntc_features(g0, g1, g2, y1, x1, mip_level=1, qmode=qm)
            l1 = compute_loss(mlp(f1) * std_y + mean_y, mips[1][y1, x1])

            y2 = torch.randint(0, 256, (2048,), device=device)
            x2 = torch.randint(0, 256, (2048,), device=device)
            f2 = gather_ntc_features(g0, g1, g2, y2, x2, mip_level=2, qmode=qm)
            l2 = compute_loss(mlp(f2) * std_y + mean_y, mips[2][y2, x2])

            loss = l0 + 0.25 * l1 + 0.08 * l2
            opt_m.zero_grad(set_to_none=True)
            loss.backward()
            opt_m.step()
            sched_m.step()

        # Write exact .mntc binary and evaluate exact quantized INT4 metrics
        mntc_path = NTC_DIR / f"{s}.mntc"
        nbytes = write_mntc_file(mntc_path, g0, g1, g2, std_y, mean_y)
        met, _ = evaluate_material(g0, g1, g2, mlp, mips, all_nors[s], std_y, mean_y, device)
        met["bytes"] = int(nbytes)
        met["bpp_total_with_mips"] = round((nbytes * 8.0) / (TEX_RES * TEX_RES), 2)
        ntc_metrics[s] = met

        a6_info = next((m["metrics"]["astc6x6"] for m in manifest["materials"] if m["slot"] == s), None)
        a8_info = next((m["metrics"]["astc8x8"] for m in manifest["materials"] if m["slot"] == s), None)
        cmp_str = ""
        if a6_info and a8_info:
            cmp_str = (
                f" | ASTC6x6(14.3): {a6_info['albedo_psnr_db']:.1f}/{a6_info['normal_ang_err_deg']:.2f}deg"
                f" | ASTC8x8(8.0): {a8_info['albedo_psnr_db']:.1f}/{a8_info['normal_ang_err_deg']:.2f}deg"
            )
        print(
            f"  [MNTC] {s:20s} ({time.time()-tm:4.1f}s, {nbytes/1024:5.1f}KB, {met['bpp_total_with_mips']:.2f}bpp) | "
            f"Alb={met['albedo_psnr_db']:5.2f}dB Nor={met['normal_ang_err_deg']:.2f}deg ORM={met['orm_psnr_db']:5.2f}dB "
            f"(Mip1 Alb={met['mip1_albedo_psnr_db']:.1f}dB){cmp_str}"
        )

    if manifest_path.exists() and manifest.get("materials"):
        # Update manifest.json for both full-pack runs and existing-slot re-encodes!
        updated_any = False
        for m in manifest["materials"]:
            if m["slot"] in ntc_metrics:
                m["metrics"]["ntc"] = ntc_metrics[m["slot"]]
                updated_any = True
        if updated_any and all("ntc" in m.get("metrics", {}) for m in manifest["materials"]):
            vals = [m["metrics"]["ntc"] for m in manifest["materials"]]
            shared_bytes = (NTC_DIR / "ntc_shared_decoder.mnrw").stat().st_size
            tot_bytes = sum(v["bytes"] for v in vals) + shared_bytes
            manifest.setdefault("summary", {})["ntc"] = {
                "total_bytes": int(tot_bytes),
                "total_mb": round(tot_bytes / (1024.0 * 1024.0), 2),
                "shared_decoder_bytes": int(shared_bytes),
                "avg_bpp_with_mips": round((tot_bytes * 8.0) / (TEX_RES * TEX_RES * len(vals)), 2),
                "avg_albedo_psnr_db": round(sum(v["albedo_psnr_db"] for v in vals) / len(vals), 2),
                "avg_normal_psnr_db": round(sum(v["normal_psnr_db"] for v in vals) / len(vals), 2),
                "avg_normal_ang_err_deg": round(sum(v["normal_ang_err_deg"] for v in vals) / len(vals), 3),
                "avg_orm_psnr_db": round(sum(v["orm_psnr_db"] for v in vals) / len(vals), 2),
                "avg_mip1_albedo_psnr_db": round(sum(v["mip1_albedo_psnr_db"] for v in vals) / len(vals), 2),
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not args.encode_slot:
        s_raw = manifest["summary"]["uncompressed"]
        s_a4 = manifest["summary"]["astc4x4"]
        s_a6 = manifest["summary"]["astc6x6"]
        s_a8 = manifest["summary"]["astc8x8"]
        s_ntc = manifest["summary"]["ntc"]
        print("\n================ 12 x 1K PBR Compression Summary ================")
        print(f"  Uncompressed (RGBA8 x3): {s_raw['total_mb']:6.2f} MB | {s_raw['avg_bpp_with_mips']:5.1f} bpp | Ground Truth")
        print(f"  ASTC 4x4 (HW Mobile):    {s_a4['total_mb']:6.2f} MB | {s_a4['avg_bpp_with_mips']:5.1f} bpp | "
              f"Alb={s_a4['avg_albedo_psnr_db']:5.2f} dB, Nor={s_a4['avg_normal_ang_err_deg']:.2f} deg, ORM={s_a4['avg_orm_psnr_db']:5.2f} dB")
        print(f"  ASTC 6x6 (HW Mobile):    {s_a6['total_mb']:6.2f} MB | {s_a6['avg_bpp_with_mips']:5.1f} bpp | "
              f"Alb={s_a6['avg_albedo_psnr_db']:5.2f} dB, Nor={s_a6['avg_normal_ang_err_deg']:.2f} deg, ORM={s_a6['avg_orm_psnr_db']:5.2f} dB")
        print(f"  ASTC 8x8 (HW Mobile):    {s_a8['total_mb']:6.2f} MB | {s_a8['avg_bpp_with_mips']:5.1f} bpp | "
              f"Alb={s_a8['avg_albedo_psnr_db']:5.2f} dB, Nor={s_a8['avg_normal_ang_err_deg']:.2f} deg, ORM={s_a8['avg_orm_psnr_db']:5.2f} dB")
        print(f"  Mobile NTC (Unified):    {s_ntc['total_mb']:6.2f} MB | {s_ntc['avg_bpp_with_mips']:5.2f} bpp | "
              f"Alb={s_ntc['avg_albedo_psnr_db']:5.2f} dB, Nor={s_ntc['avg_normal_ang_err_deg']:.2f} deg, ORM={s_ntc['avg_orm_psnr_db']:5.2f} dB "
              f"(Mip1 Alb={s_ntc['avg_mip1_albedo_psnr_db']:.2f} dB)")
        print(f"Total encoding time for 12 materials: {time.time()-t0:.1f}s")
        if not args.skip_fast32:
            distill_fast32_decoder(slots, device, steps=args.fast32_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
