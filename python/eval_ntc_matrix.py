#!/usr/bin/env python3
"""
Evaluate exact per-path offline metrics for all 12 TexLab materials across ALL Wave 2 bitrate tiers:
  - ASTC 6x6 / 8x8 / 10x10 (including per-channel AO / Roughness / Metallic PSNR!)
  - NTC-High   (9.50 bpp INT8, 512/256/128) Mip 0 / 1 / 2
  - NTC-Medium (4.75 bpp INT4, 512/256/128) Mip 0 / 1 / 2 (64-wide & Fast32)
  - NTC-Low    (2.38 bpp INT8, 256/128/64)  Mip 0 / 1 / 2

Writes per-material and summary metrics cleanly into assets/ntc_lab/manifest.json
so the renderer UI and automated tests always display exact path- and tier-indexed quality.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from fetch_ntc_assets import (
    compute_normal_angular_error_deg,
    compute_psnr,
    encode_map_astc,
    ensure_astcenc,
)
from mnr_format import load_mnrw
from train_ntc import (
    LAB_DIR,
    NTC_DIR,
    TEX_RES,
    TIER_PRESETS,
    NtcFast32Decoder,
    NtcSharedDecoder,
    gather_ntc_features,
    get_tier_dir,
    load_material_mips,
    read_mntc_file,
)


def compute_orm_channel_psnr(ref_u8: np.ndarray, dec_u8: np.ndarray) -> Dict[str, float]:
    out = {}
    for idx, key in ((0, "ao_psnr_db"), (1, "roughness_psnr_db"), (2, "metallic_psnr_db")):
        out[key] = round(compute_psnr(ref_u8[:, :, idx], dec_u8[:, :, idx]), 2)
    return out


def eval_decoder_all_mips(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    mlp: torch.nn.Module,
    mips: List[torch.Tensor],
    ref_nor_m0: np.ndarray,
    scale: torch.Tensor,
    bias: torch.Tensor,
    device: torch.device,
    quant_bits: int,
) -> Dict[int, dict]:
    mlp.eval()
    per_mip: Dict[int, dict] = {}
    with torch.no_grad():
        for lvl in (0, 1, 2):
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
            for ch_i in range(3):
                c_mse = float(np.mean(((p_orm[:, :, ch_i] - tgt[:, :, 5 + ch_i]) * 255.0) ** 2))
                ch_psnr.append(round(10.0 * math.log10(255.0**2 / max(c_mse, 1e-9)), 2))

            per_mip[lvl] = {
                "albedo_psnr_db": round(psnr_alb, 2),
                "normal_psnr_db": round(psnr_nor, 2),
                "normal_ang_err_deg": round(ang, 3),
                "orm_psnr_db": round(psnr_orm, 2),
                "ao_psnr_db": ch_psnr[0],
                "roughness_psnr_db": ch_psnr[1],
                "metallic_psnr_db": ch_psnr[2],
            }
    return per_mip


def main() -> int:
    manifest_path = LAB_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    materials = manifest["materials"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Evaluating Full Multi-Tier NTC & ASTC Matrix ({len(materials)} mats, {device}) ===")

    mlp64 = NtcSharedDecoder(32, 64, 8).to(device)
    mlp64.load_from_mnrw(NTC_DIR / "ntc_shared_decoder.mnrw", device)

    fast32_path = NTC_DIR / "ntc_shared_decoder_fast32.mnrw"
    mlp32 = NtcFast32Decoder().to(device)
    w32 = load_mnrw(str(fast32_path))
    with torch.no_grad():
        mlp32.l1.weight.copy_(torch.tensor(w32["W1"], dtype=torch.float32, device=device).reshape(32, 32))
        mlp32.l1.bias.copy_(torch.tensor(w32["b1"], dtype=torch.float32, device=device).reshape(32))
        mlp32.l2.weight.copy_(torch.tensor(w32["W2"], dtype=torch.float32, device=device).reshape(32, 32))
        mlp32.l2.bias.copy_(torch.tensor(w32["b2"], dtype=torch.float32, device=device).reshape(32))
        mlp32.l3.weight.copy_(torch.tensor(w32["W3"], dtype=torch.float32, device=device).reshape(8, 32))
        mlp32.l3.bias.copy_(torch.tensor(w32["b3"], dtype=torch.float32, device=device).reshape(8))

    astcenc = ensure_astcenc()
    w64_bytes = (NTC_DIR / "ntc_shared_decoder.mnrw").stat().st_size
    w32_bytes = fast32_path.stat().st_size

    available_tiers = [t for t in ("high", "medium", "low") if all((get_tier_dir(t) / f"{m['slot']}.mntc").exists() for m in materials)]
    print(f"Detected NTC tiers: {available_tiers}")

    agg: Dict[str, List[dict]] = {"astc6x6": [], "astc8x8": [], "astc10x10": []}
    tier_total_bytes: Dict[str, int] = {t: 0 for t in available_tiers}
    for t in available_tiers:
        for lvl in (0, 1, 2):
            agg[f"ntc_{t}_mip{lvl}"] = []
            agg[f"ntc_{t}_fast32_mip{lvl}"] = []
    total_astc10_bytes = 0

    with tempfile.TemporaryDirectory(prefix="mnr_astc10_") as tmp:
        tmp_dir = Path(tmp)
        for m in materials:
            slot = m["slot"]
            src_dir = LAB_DIR / "source" / slot
            ref_alb = np.asarray(Image.open(src_dir / "albedo.png").convert("RGB"), dtype=np.uint8)
            ref_nor = np.asarray(Image.open(src_dir / "normal.png").convert("RGB"), dtype=np.uint8)
            ref_orm = np.asarray(Image.open(src_dir / "orm.png").convert("RGB"), dtype=np.uint8)

            # Enrich ASTC 6x6 & 8x8 with per-channel AO/Roughness/Metallic PSNR from decoded PNGs
            for akey, dec_dir in (("astc6x6", "astc6x6_decoded"), ("astc8x8", "astc8x8_decoded")):
                p_orm = LAB_DIR / dec_dir / slot / "orm.png"
                if p_orm.exists() and akey in m["metrics"]:
                    dec_orm = np.asarray(Image.open(p_orm).convert("RGB"), dtype=np.uint8)
                    m["metrics"][akey].update(compute_orm_channel_psnr(ref_orm, dec_orm))
                    agg[akey].append(m["metrics"][akey])

            # Near-bitrate ASTC 10x10 control (with per-channel ORM breakdown)
            a10_bytes = 0
            dec10 = {}
            for mname, srgb in (("albedo", True), ("normal", False), ("orm", False)):
                b, arr = encode_map_astc(
                    astcenc,
                    src_dir / f"{mname}.png",
                    tmp_dir / slot / f"{mname}.mnastc",
                    tmp_dir / slot / f"{mname}_dec.png",
                    10,
                    10,
                    srgb,
                )
                a10_bytes += b
                dec10[mname] = arr
            total_astc10_bytes += a10_bytes
            a10_met = {
                "bytes": int(a10_bytes),
                "bpp_total_with_mips": round((a10_bytes * 8.0) / (TEX_RES * TEX_RES), 2),
                "albedo_psnr_db": round(compute_psnr(ref_alb, dec10["albedo"]), 2),
                "normal_psnr_db": round(compute_psnr(ref_nor, dec10["normal"]), 2),
                "normal_ang_err_deg": round(compute_normal_angular_error_deg(ref_nor, dec10["normal"]), 3),
                "orm_psnr_db": round(compute_psnr(ref_orm, dec10["orm"]), 2),
                **compute_orm_channel_psnr(ref_orm, dec10["orm"]),
            }
            m["metrics"]["astc10x10"] = a10_met
            agg["astc10x10"].append(a10_met)

            mips, ref_nor_m0 = load_material_mips(slot, device)
            tier_line = []
            for t in available_tiers:
                mntc_p = get_tier_dir(t) / f"{slot}.mntc"
                mntc_bytes = mntc_p.stat().st_size
                tier_total_bytes[t] += mntc_bytes
                g0, g1, g2, std_y, mean_y, qbits = read_mntc_file(mntc_p, device)
                r64 = eval_decoder_all_mips(g0, g1, g2, mlp64, mips, ref_nor_m0, std_y, mean_y, device, qbits)
                r32 = eval_decoder_all_mips(g0, g1, g2, mlp32, mips, ref_nor_m0, std_y, mean_y, device, qbits)
                bpp_mat = round((mntc_bytes * 8.0) / (TEX_RES * TEX_RES), 2)
                for lvl in (0, 1, 2):
                    e64 = {"bytes": mntc_bytes, "bpp_total_with_mips": bpp_mat, **r64[lvl]}
                    e32 = {"bytes": mntc_bytes, "bpp_total_with_mips": bpp_mat, **r32[lvl]}
                    m["metrics"][f"ntc_{t}_mip{lvl}"] = e64
                    m["metrics"][f"ntc_{t}_fast32_mip{lvl}"] = e32
                    agg[f"ntc_{t}_mip{lvl}"].append(e64)
                    agg[f"ntc_{t}_fast32_mip{lvl}"].append(e32)
                    if t == "medium":
                        # Maintain backward-compatible Wave 1 keys
                        m["metrics"][f"ntc64_mip{lvl}"] = e64
                        m["metrics"][f"ntc_fast32_mip{lvl}"] = e32
                if t == "medium":
                    m["metrics"]["ntc"] = {
                        "bytes": mntc_bytes,
                        "bpp_total_with_mips": bpp_mat,
                        "albedo_psnr_db": r64[0]["albedo_psnr_db"],
                        "normal_psnr_db": r64[0]["normal_psnr_db"],
                        "normal_ang_err_deg": r64[0]["normal_ang_err_deg"],
                        "orm_psnr_db": r64[0]["orm_psnr_db"],
                        "ao_psnr_db": r64[0]["ao_psnr_db"],
                        "roughness_psnr_db": r64[0]["roughness_psnr_db"],
                        "metallic_psnr_db": r64[0]["metallic_psnr_db"],
                        "mip1_albedo_psnr_db": r64[1]["albedo_psnr_db"],
                        "mip1_normal_ang_err_deg": r64[1]["normal_ang_err_deg"],
                        "mip1_orm_psnr_db": r64[1]["orm_psnr_db"],
                    }
                tier_line.append(
                    f"{t[0].upper()}=({r64[0]['albedo_psnr_db']:4.1f}/{r64[0]['normal_ang_err_deg']:.2f}/{r64[0]['orm_psnr_db']:4.1f})"
                )
            print(f"  {slot:20s} | ASTC10=({a10_met['albedo_psnr_db']:4.1f}/{a10_met['normal_ang_err_deg']:.2f}/{a10_met['orm_psnr_db']:4.1f}) | " + " | ".join(tier_line))

    def summarize(items: List[dict], tot_bytes: int, extra: dict = None) -> dict:
        n = len(items)
        out = {
            "total_bytes": int(tot_bytes),
            "total_mb": round(tot_bytes / (1024.0 * 1024.0), 2),
            "avg_bpp_with_mips": round((tot_bytes * 8.0) / (n * TEX_RES * TEX_RES), 2),
            "avg_albedo_psnr_db": round(float(np.mean([x["albedo_psnr_db"] for x in items])), 2),
            "avg_normal_psnr_db": round(float(np.mean([x["normal_psnr_db"] for x in items])), 2),
            "avg_normal_ang_err_deg": round(float(np.mean([x["normal_ang_err_deg"] for x in items])), 3),
            "avg_orm_psnr_db": round(float(np.mean([x["orm_psnr_db"] for x in items])), 2),
        }
        if all("ao_psnr_db" in x for x in items):
            out["avg_ao_psnr_db"] = round(float(np.mean([x["ao_psnr_db"] for x in items])), 2)
            out["avg_roughness_psnr_db"] = round(float(np.mean([x["roughness_psnr_db"] for x in items])), 2)
            out["avg_metallic_psnr_db"] = round(float(np.mean([x["metallic_psnr_db"] for x in items])), 2)
        if extra:
            out.update(extra)
        return out

    for akey in ("astc6x6", "astc8x8"):
        if agg[akey] and akey in manifest.get("summary", {}):
            manifest["summary"][akey]["avg_ao_psnr_db"] = round(float(np.mean([x["ao_psnr_db"] for x in agg[akey]])), 2)
            manifest["summary"][akey]["avg_roughness_psnr_db"] = round(float(np.mean([x["roughness_psnr_db"] for x in agg[akey]])), 2)
            manifest["summary"][akey]["avg_metallic_psnr_db"] = round(float(np.mean([x["metallic_psnr_db"] for x in agg[akey]])), 2)

    manifest["summary"]["astc10x10"] = summarize(agg["astc10x10"], total_astc10_bytes)
    for t in available_tiers:
        for lvl in (0, 1, 2):
            s64 = summarize(agg[f"ntc_{t}_mip{lvl}"], tier_total_bytes[t] + w64_bytes, {"shared_decoder_bytes": w64_bytes})
            s32 = summarize(agg[f"ntc_{t}_fast32_mip{lvl}"], tier_total_bytes[t] + w32_bytes, {"shared_decoder_bytes": w32_bytes})
            manifest["summary"][f"ntc_{t}_mip{lvl}"] = s64
            manifest["summary"][f"ntc_{t}_fast32_mip{lvl}"] = s32
            if t == "medium":
                manifest["summary"][f"ntc64_mip{lvl}"] = s64
                manifest["summary"][f"ntc_fast32_mip{lvl}"] = s32
        if t == "medium":
            manifest["summary"]["ntc"] = {
                **manifest["summary"]["ntc_medium_mip0"],
                "avg_mip1_albedo_psnr_db": manifest["summary"]["ntc_medium_mip1"]["avg_albedo_psnr_db"],
            }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\n=== Updated manifest.json Multi-Tier Summary ===")
    keys = ["astc6x6", "astc8x8", "astc10x10"]
    for t in available_tiers:
        keys.append(f"ntc_{t}_mip0")
    keys.extend(["ntc64_mip1", "ntc64_mip2", "ntc_fast32_mip0"])
    for k in keys:
        if k not in manifest["summary"]:
            continue
        s = manifest["summary"][k]
        ch_s = ""
        if "avg_ao_psnr_db" in s:
            ch_s = f" (AO={s['avg_ao_psnr_db']:.2f} R={s['avg_roughness_psnr_db']:.2f} M={s['avg_metallic_psnr_db']:.2f})"
        print(
            f"  {k:18s}: {s['total_mb']:5.2f} MiB ({s['avg_bpp_with_mips']:5.2f} bpp) | "
            f"Alb={s['avg_albedo_psnr_db']:5.2f} dB | Nor={s['avg_normal_ang_err_deg']:.3f} deg | "
            f"ORM={s['avg_orm_psnr_db']:5.2f} dB{ch_s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
