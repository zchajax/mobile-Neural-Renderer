"""M10-A Training & Evaluation Harness: Neumann-Series Omega^2 ZeroConservingAnchorGNN_2h (v2_neumann).

Trains 3 independent seeds (11, 53, 112) on exact per-VPL visibility E3 (75%) + E4 (25%) with:
  - Exact Neumann-series skip G = ReLU(H0 + sum_c w_c * C_c), |w_c| <= 4.0
  - Form-factor-weighted dominant-neighbor maxpool (eliminates maze_f0 dim-pocket overestimation)
  - Exact Omega^2 solid-angle enclosure bounding on direct self-return & non-cosine VPL carriers
    (eliminates open-sky terrace & courtyard overprediction without touching test_ood or holdout_*)
  - Zero unoccluded VPL (H1/H5) injection into radiance carriers

Selects strictly ONE winner on `val_e3` (never touches `holdout_*`), runs full E6 physical
invariance check, and exports the 28-tensor (29,356-param) FP32 .mnrw weight file.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import baselines, export_lab_gnn_weights, n3_gnn
from .experiment_cache import load_split, write_json

SEEDS = (11, 53, 112)


def _eval_split(model: n3_gnn.ZeroConservingAnchorGNN, d: dict, pack: dict, peak: float, meta: dict | None = None) -> dict:
    t_hat = n3_gnn.eval_gnn_pack(model, pack)
    g_hat = baselines.aggregate_per_light_to_query(
        t_hat, d["l_intensity"], d["l_q_row_idx"], len(d["q_pos"]),
    )
    g_ref = 0.5 * (d["q_Gtot_A"].astype(np.float64) + d["q_Gtot_B"].astype(np.float64))
    w_ids = np.asarray(d["q_world_idx"], dtype=np.int64)
    uniq_w = np.unique(w_ids)
    sq = ((g_hat - g_ref) ** 2).mean(axis=1)
    wmse = float(np.mean([sq[w_ids == wi].mean() for wi in uniq_w]))
    psnr = 20.0 * math.log10(peak) - 10.0 * math.log10(max(wmse, 1e-18))

    ref_y = g_ref.mean(axis=1)
    dim_mask = (ref_y > 2e-4) & (ref_y < 2e-2)
    vdim_mask = (ref_y > 1e-5) & (ref_y < 2e-3)
    dim_rmse = float(np.sqrt(np.mean((g_hat[dim_mask] - g_ref[dim_mask]) ** 2))) if dim_mask.any() else 0.0
    vdim_rmse = float(np.sqrt(np.mean((g_hat[vdim_mask] - g_ref[vdim_mask]) ** 2))) if vdim_mask.any() else 0.0
    dim_bias = float(np.mean(g_hat[dim_mask] - g_ref[dim_mask])) if dim_mask.any() else 0.0

    zero_mask = np.asarray(d["q_is_zero_energy"], dtype=bool)
    max_leak = float(np.max(g_hat[zero_mask])) if zero_mask.any() else 0.0
    out = dict(
        wmse=wmse, psnr_db=psnr, dim_rmse=dim_rmse, vdim_rmse=vdim_rmse,
        dim_bias=dim_bias, max_leak=max_leak,
    )
    if meta and isinstance(meta.get("world_families"), list):
        fams = {int(i): str(f) for i, f in enumerate(meta["world_families"])}
        by_fam: dict[str, list[float]] = {}
        for wi in uniq_w:
            f = fams.get(int(wi), "unknown")
            by_fam.setdefault(f, []).append(float(sq[w_ids == wi].mean()))
        out["families_psnr_db"] = {
            f: round(20.0 * math.log10(peak) - 10.0 * math.log10(max(float(np.mean(v)), 1e-18)), 3)
            for f, v in sorted(by_fam.items())
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--export-mnrw", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=9000)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def _load(split: str):
        meta = json.loads((args.data_dir / f"{split}_meta.json").read_text(encoding="utf-8"))
        d, g = load_split(args.data_dir, meta)
        return meta, d, g

    _, tr_d, tr_g = _load("train")
    _, va_d, va_g = _load("val")
    _, ti_d, ti_g = _load("test_id")
    to_meta, to_d, to_g = _load("test_ood")

    # Official M7-A dev peak (99.5th percentile of train + val reference)
    dev_g = np.concatenate([
        0.5 * (tr_d["q_Gtot_A"].astype(np.float64) + tr_d["q_Gtot_B"].astype(np.float64)),
        0.5 * (va_d["q_Gtot_A"].astype(np.float64) + va_d["q_Gtot_B"].astype(np.float64)),
    ], axis=0)
    peak = float(np.percentile(dev_g, 99.5))

    print(f"[M10-A] Device={device} | peak={peak:.6f} | Packing E3 + E4 splits...", flush=True)
    tr_e3 = n3_gnn.pack_gnn_graphs(tr_d, tr_g, device, True, obs_tag="E3", normalize_k_ratio_to_e4=True)
    tr_e4 = n3_gnn.pack_gnn_graphs(tr_d, tr_g, device, True, obs_tag="E4", normalize_k_ratio_to_e4=False)
    va_e3 = n3_gnn.pack_gnn_graphs(va_d, va_g, device, False, obs_tag="E3", normalize_k_ratio_to_e4=True)
    va_e4 = n3_gnn.pack_gnn_graphs(va_d, va_g, device, False, obs_tag="E4", normalize_k_ratio_to_e4=False)
    ti_e3 = n3_gnn.pack_gnn_graphs(ti_d, ti_g, device, False, obs_tag="E3", normalize_k_ratio_to_e4=True)
    ti_e4 = n3_gnn.pack_gnn_graphs(ti_d, ti_g, device, False, obs_tag="E4", normalize_k_ratio_to_e4=False)
    to_e3 = n3_gnn.pack_gnn_graphs(to_d, to_g, device, False, obs_tag="E3", normalize_k_ratio_to_e4=True)
    to_e4 = n3_gnn.pack_gnn_graphs(to_d, to_g, device, False, obs_tag="E4", normalize_k_ratio_to_e4=False)

    best_seed = None
    best_val_wmse = float("inf")
    best_ckpt_path = None
    best_ckpt_obj = None
    seed_results = {}

    for seed in SEEDS:
        ts = time.time()
        ckpt = n3_gnn.train_gnn_single_seed(
            tr_e3, va_e3, va_d, seed=seed, device=device,
            hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96,
            use_maxpool=True, use_direct=True, arch_version="v2_neumann",
            max_steps=args.max_steps, eval_every=400, patience=12,
            batch_graphs=32, lr=2e-3, weight_decay=3e-4,
            diff_weight=0.30, log_weight=0.14, log_scale=120.0,
            rel_weight=0.06, rel_eps=0.003,
            alt_tr_pack=tr_e4, alt_prob=0.25,
        )
        m = n3_gnn.instantiate_gnn_from_ckpt(ckpt, device)
        sc = {
            "val_e3": _eval_split(m, va_d, va_e3, peak),
            "val_e4": _eval_split(m, va_d, va_e4, peak),
            "id_e3":  _eval_split(m, ti_d, ti_e3, peak),
            "id_e4":  _eval_split(m, ti_d, ti_e4, peak),
            "ood_e3": _eval_split(m, to_d, to_e3, peak, meta=to_meta),
            "ood_e4": _eval_split(m, to_d, to_e4, peak, meta=to_meta),
        }
        ckpt_path = args.out_dir / f"M10_N3_GNN_2h_v2_seed{seed}.npz"
        n3_gnn.save_gnn_checkpoint(ckpt, ckpt_path)
        seed_results[str(seed)] = {
            "best_step": ckpt["best_step"],
            "wall_sec": round(time.time() - ts, 1),
            "scores": sc,
        }
        print(
            f"[Seed {seed:3d} | {time.time()-ts:5.1f}s | step={ckpt['best_step']:4d}] "
            f"Val E3={sc['val_e3']['psnr_db']:.2f} dB (dim={sc['val_e3']['dim_rmse']:.5f}, vdim={sc['val_e3']['vdim_rmse']:.5f}, leak={sc['val_e3']['max_leak']:.1e}) "
            f"| ID E3={sc['id_e3']['psnr_db']:.2f} (vdim={sc['id_e3']['vdim_rmse']:.5f}) "
            f"| OOD E3={sc['ood_e3']['psnr_db']:.2f} (vdim={sc['ood_e3']['vdim_rmse']:.5f})",
            flush=True,
        )
        print(f"   OOD E3 fams: {sc['ood_e3'].get('families_psnr_db', {})}", flush=True)
        if sc["val_e3"]["wmse"] < best_val_wmse:
            best_val_wmse = sc["val_e3"]["wmse"]
            best_seed = seed
            best_ckpt_path = ckpt_path
            best_ckpt_obj = ckpt

    assert best_ckpt_path is not None and best_ckpt_obj is not None
    e6_res = n3_gnn.run_e6_gnn(best_ckpt_obj, torch.device("cpu"))
    print(f"[M10-A] E6 Physical Invariance on winner seed={best_seed}: pass={e6_res['pass']} max_abs={max(e6_res['max_abs'].values()):.2e} closed={e6_res['closed_interior_max']}", flush=True)
    if not e6_res["pass"]:
        raise RuntimeError(f"M10-A E6 invariance failed on winner seed={best_seed}: {e6_res}")

    summary = {
        "arch_version": "v2_neumann",
        "best_val_seed": best_seed,
        "best_ckpt": str(best_ckpt_path),
        "wall_sec": round(time.time() - t0, 1),
        "peak": peak,
        "e6": e6_res,
        "seeds": seed_results,
    }
    write_json(args.out_dir / "m10_train_summary.json", summary)
    print(f"[M10-A] Winner on Val E3: seed={best_seed} ({best_ckpt_path})", flush=True)
    if args.export_mnrw is not None:
        n = export_lab_gnn_weights.export_gnn_2h_mnrw(best_ckpt_path, args.export_mnrw)
        print(f"[M10-A] Exported {n} FP32 params -> {args.export_mnrw}", flush=True)


if __name__ == "__main__":
    main()
