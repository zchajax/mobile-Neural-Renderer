#!/usr/bin/env python3
"""
Rigorous Zero-Leakage Unseen-Material Generalization Experiment for Mobile NTC.

Proves whether ONE frozen single-graph NPU decoder generalizes to brand-new materials
(e.g., new Honor of Kings hero skins / seasonal map props) WITHOUT ever retraining the decoder:
  1. Holds out 4 diverse material categories:
       - 02_rusty_metal      (Metal / Rust specular contrast)
       - 06_weathered_planks (Organic Wood grain)
       - 08_marble_mosaic    (Stone / Tile sharp seams)
       - 09_floral_jacquard  (High-frequency patterned Fabric)
  2. Trains a fresh 64-wide shared decoder ONLY on the remaining 8 materials (ZERO leakage).
  3. Freezes the 8-material decoder 100% and runs latent-only encoding on the 4 UNSEEN materials
     across ALL 3 production bitrate tiers: High (9.50 bpp INT8), Medium (4.75 bpp INT4), Low (2.38 bpp INT8).
  4. Compares Unseen vs 12-Material Joint vs ASTC 6x6 / 8x8 / 10x10 and saves JSON results.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from train_ntc import (
    LAB_DIR,
    TIER_PRESETS,
    WAVE2_W_CH,
    build_edge_sample_pool,
    encode_material_frozen,
    load_material_mips,
    train_shared_decoder,
)

HELD_OUT_SLOTS = [
    "02_rusty_metal",
    "06_weathered_planks",
    "08_marble_mosaic",
    "09_floral_jacquard",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Leave-4-Out Zero-Leakage Unseen-Material Generalization Test.")
    parser.add_argument("--joint-steps", type=int, default=2600, help="8-material decoder training steps (default 2600)")
    parser.add_argument("--encode-steps", type=int, default=2200, help="Frozen-decoder latent optimization steps per unseen material")
    parser.add_argument("--out-json", type=str, default="docs/benchmarks/wave2_unseen_generalization.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1337)
    print(f"=== Wave 2 Zero-Leakage Unseen-Material Generalization (Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===")

    manifest_path = LAB_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_slots = [m["slot"] for m in manifest["materials"]]
    seen_slots = [s for s in all_slots if s not in HELD_OUT_SLOTS]
    unseen_slots = [s for s in all_slots if s in HELD_OUT_SLOTS]
    assert len(seen_slots) == 8 and len(unseen_slots) == 4

    print(f"Seen training set ({len(seen_slots)}):   {', '.join(seen_slots)}")
    print(f"Held-out UNSEEN ({len(unseen_slots)}):   {', '.join(unseen_slots)}")

    all_mips = {}
    all_nors = {}
    edge_pools = {}
    for s in all_slots:
        mips, ref_nor = load_material_mips(s, device)
        all_mips[s] = mips
        all_nors[s] = ref_nor
        edge_pools[s] = build_edge_sample_pool(mips[0], top_frac=0.25)

    w_ch = torch.tensor(WAVE2_W_CH, device=device)
    t0 = time.time()
    mlp_8seen, _ = train_shared_decoder(seen_slots, all_mips, edge_pools, args.joint_steps, w_ch, device)

    results: Dict[str, dict] = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seen_slots": seen_slots,
        "unseen_slots": unseen_slots,
        "joint_steps": args.joint_steps,
        "encode_steps": args.encode_steps,
        "tiers": {},
    }

    mat_by_slot = {m["slot"]: m for m in manifest["materials"]}
    for tier in ("high", "medium", "low"):
        cfg = TIER_PRESETS[tier]
        print(f"\n--- Encoding 4 UNSEEN materials on frozen 8-seen decoder [{cfg['label']}] ---")
        per_mat: Dict[str, dict] = {}
        for s in unseen_slots:
            met, elapsed_s, _ = encode_material_frozen(
                slot=s,
                mlp=mlp_8seen,
                mips=all_mips[s],
                ref_nor=all_nors[s],
                edge_pool=edge_pools[s],
                tier=tier,
                refine_steps=args.encode_steps,
                w_ch=w_ch,
                device=device,
                init_grids=None,
                out_path=None,  # In-memory evaluation only (never overwrites production .mntc assets!)
            )
            per_mat[s] = met
            ref_m = mat_by_slot[s]["metrics"]
            joint_key = f"ntc_{tier}_mip0" if f"ntc_{tier}_mip0" in ref_m else "ntc64_mip0"
            j_alb = ref_m.get(joint_key, {}).get("albedo_psnr_db", float("nan"))
            j_orm = ref_m.get(joint_key, {}).get("orm_psnr_db", float("nan"))
            a8 = ref_m.get("astc8x8", {})
            print(
                f"  [UNSEEN-{tier.upper():6s}] {s:20s} ({elapsed_s:4.1f}s) | "
                f"Alb={met['albedo_psnr_db']:5.2f}dB (Joint={j_alb:5.2f}, ASTC8={a8.get('albedo_psnr_db', 0):5.2f}) | "
                f"Nor={met['normal_ang_err_deg']:.3f}deg | "
                f"ORM={met['orm_psnr_db']:5.2f}dB (Joint={j_orm:5.2f}, ASTC8={a8.get('orm_psnr_db', 0):5.2f})"
            )

        vals = list(per_mat.values())
        summary = {
            "avg_albedo_psnr_db": round(float(np.mean([v["albedo_psnr_db"] for v in vals])), 2),
            "avg_normal_ang_err_deg": round(float(np.mean([v["normal_ang_err_deg"] for v in vals])), 3),
            "avg_orm_psnr_db": round(float(np.mean([v["orm_psnr_db"] for v in vals])), 2),
            "avg_ao_psnr_db": round(float(np.mean([v["ao_psnr_db"] for v in vals])), 2),
            "avg_roughness_psnr_db": round(float(np.mean([v["roughness_psnr_db"] for v in vals])), 2),
            "avg_metallic_psnr_db": round(float(np.mean([v["metallic_psnr_db"] for v in vals])), 2),
            "avg_encode_sec": round(float(np.mean([v["encode_sec"] for v in vals])), 2),
            "bpp": vals[0]["bpp_total_with_mips"],
        }
        results["tiers"][tier] = {"summary": summary, "per_material": per_mat}
        print(
            f"  >>> UNSEEN {cfg['label']} 4-Mat Avg: Alb={summary['avg_albedo_psnr_db']:.2f} dB, "
            f"Nor={summary['avg_normal_ang_err_deg']:.3f} deg, ORM={summary['avg_orm_psnr_db']:.2f} dB "
            f"({summary['avg_encode_sec']:.1f}s/mat)"
        )

    # Also record reference ASTC & 12-seen joint averages on the EXACT same 4 held-out slots!
    ref_cmp: Dict[str, dict] = {}
    for rk in ("astc6x6", "astc8x8", "astc10x10", "ntc_high_mip0", "ntc64_mip0", "ntc_low_mip0"):
        items = [mat_by_slot[s]["metrics"].get(rk) for s in unseen_slots]
        if all(x is not None for x in items):
            ref_cmp[rk] = {
                "avg_albedo_psnr_db": round(float(np.mean([x["albedo_psnr_db"] for x in items])), 2),
                "avg_normal_ang_err_deg": round(float(np.mean([x["normal_ang_err_deg"] for x in items])), 3),
                "avg_orm_psnr_db": round(float(np.mean([x["orm_psnr_db"] for x in items])), 2),
                "bpp": items[0].get("bpp_total_with_mips", 0.0),
            }
    results["same_4mat_references"] = ref_cmp
    results["total_wall_sec"] = round(time.time() - t0, 1)

    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = LAB_DIR.parent.parent / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved unseen-material generalization report -> {out_path} ({results['total_wall_sec']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
