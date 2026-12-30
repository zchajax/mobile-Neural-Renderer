"""M9-A Training & Evaluation Harness: Exact-Visibility E3 + E4 Dual-Curriculum ZeroConservingAnchorGNN_2h.

Trains ZeroConservingAnchorGNN_2h on exact per-VPL visibility (E3, matching M8/M9 live lab_features_spatial)
mixed with 25% E4 (preserving snapshot parity) and deep-shadow relative-error calibration (eliminating
dim-corner overestimation such as maze_f0). Selects strictly on `val` without touching `holdout_*`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import baselines, export_lab_gnn_weights, metrics, n3_gnn
from .experiment_cache import load_split, write_json

SEEDS = (11, 53, 112)


def _eval_split(model: n3_gnn.ZeroConservingAnchorGNN, d: dict, pack: dict, peak: float) -> dict:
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

    # Dim-shadow accuracy (0.0002 < mean(g_ref) < 0.02, e.g. deep multi-bounce maze corners)
    ref_y = g_ref.mean(axis=1)
    dim_mask = (ref_y > 2e-4) & (ref_y < 2e-2)
    dim_rmse = float(np.sqrt(np.mean((g_hat[dim_mask] - g_ref[dim_mask]) ** 2))) if dim_mask.any() else 0.0
    dim_bias = float(np.mean(g_hat[dim_mask] - g_ref[dim_mask])) if dim_mask.any() else 0.0

    # Strict zero-energy sealed-room leak check
    zero_mask = np.asarray(d["q_is_zero_energy"], dtype=bool)
    max_leak = float(np.max(g_hat[zero_mask])) if zero_mask.any() else 0.0
    return dict(wmse=wmse, psnr_db=psnr, dim_rmse=dim_rmse, dim_bias=dim_bias, max_leak=max_leak)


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
        return load_split(args.data_dir, meta)

    tr_d, tr_g = _load("train")
    va_d, va_g = _load("val")
    ti_d, ti_g = _load("test_id")
    to_d, to_g = _load("test_ood")

    # Peak matching M5.5/M7-A protocol (train reference 99.5% or fixed max)
    tr_ref = 0.5 * (tr_d["q_Gtot_A"].astype(np.float64) + tr_d["q_Gtot_B"].astype(np.float64))
    peak = float(np.percentile(tr_ref, 99.9))
    # Also compute exact M7-A peak if m55 results present for apples-to-apples reporting
    m55_res_list = list(args.data_dir.glob("run_*/results.json"))
    if m55_res_list:
        m55_meta = json.loads(m55_res_list[0].read_text())
        if "peak_total" in m55_meta:
            peak = float(m55_meta["peak_total"])

    print(f"[M9-A] Device={device} | peak={peak:.6f} | Packing E3 (exact per-VPL) + E4 splits...", flush=True)
    tr_e3 = n3_gnn.pack_gnn_graphs(tr_d, tr_g, device, True, obs_tag="E3", normalize_k_ratio_to_e4=True)
    tr_e4 = n3_gnn.pack_gnn_graphs(tr_d, tr_g, device, True, obs_tag="E4", normalize_k_ratio_to_e4=False)
    va_e3 = n3_gnn.pack_gnn_graphs(va_d, va_g, device, False, obs_tag="E3", normalize_k_ratio_to_e4=True)
    va_e4 = n3_gnn.pack_gnn_graphs(va_d, va_g, device, False, obs_tag="E4", normalize_k_ratio_to_e4=False)
    ti_e3 = n3_gnn.pack_gnn_graphs(ti_d, ti_g, device, False, obs_tag="E3", normalize_k_ratio_to_e4=True)
    ti_e4 = n3_gnn.pack_gnn_graphs(ti_d, ti_g, device, False, obs_tag="E4", normalize_k_ratio_to_e4=False)
    to_e3 = n3_gnn.pack_gnn_graphs(to_d, to_g, device, False, obs_tag="E3", normalize_k_ratio_to_e4=True)
    to_e4 = n3_gnn.pack_gnn_graphs(to_d, to_g, device, False, obs_tag="E4", normalize_k_ratio_to_e4=False)

    # Evaluate old shipped M8 baseline weights for apples-to-apples comparison!
    from .verify_m8_gi import load_gnn_from_mnrw
    old_mnrw = Path(__file__).resolve().parents[2] / "assets" / "weights" / "default_lab_gnn_2h.mnrw"
    old_model = load_gnn_from_mnrw(old_mnrw).to(device)
    old_scores = {
        "val_e3": _eval_split(old_model, va_d, va_e3, peak),
        "val_e4": _eval_split(old_model, va_d, va_e4, peak),
        "id_e3":  _eval_split(old_model, ti_d, ti_e3, peak),
        "id_e4":  _eval_split(old_model, ti_d, ti_e4, peak),
        "ood_e3": _eval_split(old_model, to_d, to_e3, peak),
        "ood_e4": _eval_split(old_model, to_d, to_e4, peak),
    }
    print(
        f"[M8 Baseline] Val E3={old_scores['val_e3']['psnr_db']:.2f} dB (dimRMSE={old_scores['val_e3']['dim_rmse']:.5f}) "
        f"| ID E3={old_scores['id_e3']['psnr_db']:.2f} dB (E4={old_scores['id_e4']['psnr_db']:.2f}) "
        f"| OOD E3={old_scores['ood_e3']['psnr_db']:.2f} dB (E4={old_scores['ood_e4']['psnr_db']:.2f})",
        flush=True,
    )

    best_seed = None
    best_val_wmse = float("inf")
    best_ckpt = None
    seed_results = {}

    for seed in SEEDS:
        ts = time.time()
        ckpt = n3_gnn.train_gnn_single_seed(
            tr_e3, va_e3, va_d, seed=seed, device=device,
            hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96,
            use_maxpool=True, use_direct=True,
            max_steps=args.max_steps, eval_every=400, patience=10,
            batch_graphs=32, lr=2e-3, weight_decay=3e-4,
            diff_weight=0.30, log_weight=0.14, log_scale=120.0, rel_weight=0.04,
            alt_tr_pack=tr_e4, alt_prob=0.25,
        )
        m = n3_gnn.instantiate_gnn_from_ckpt(ckpt, device)
        sc = {
            "val_e3": _eval_split(m, va_d, va_e3, peak),
            "val_e4": _eval_split(m, va_d, va_e4, peak),
            "id_e3":  _eval_split(m, ti_d, ti_e3, peak),
            "id_e4":  _eval_split(m, ti_d, ti_e4, peak),
            "ood_e3": _eval_split(m, to_d, to_e3, peak),
            "ood_e4": _eval_split(m, to_d, to_e4, peak),
        }
        ckpt_path = args.out_dir / f"M9_N3_GNN_2h_seed{seed}.npz"
        n3_gnn.save_gnn_checkpoint(ckpt, ckpt_path)
        seed_results[str(seed)] = {
            "best_step": ckpt["best_step"],
            "wall_sec": round(time.time() - ts, 1),
            "scores": sc,
        }
        print(
            f"[Seed {seed:3d} | {time.time()-ts:4.1f}s | step={ckpt['best_step']:4d}] "
            f"Val E3={sc['val_e3']['psnr_db']:.2f} dB (dimRMSE={sc['val_e3']['dim_rmse']:.5f}, leak={sc['val_e3']['max_leak']:.1e}) "
            f"| ID E3={sc['id_e3']['psnr_db']:.2f} (E4={sc['id_e4']['psnr_db']:.2f}) "
            f"| OOD E3={sc['ood_e3']['psnr_db']:.2f} (E4={sc['ood_e4']['psnr_db']:.2f})",
            flush=True,
        )
        if sc["val_e3"]["wmse"] < best_val_wmse:
            best_val_wmse = sc["val_e3"]["wmse"]
            best_seed = seed
            best_ckpt = ckpt_path

    assert best_ckpt is not None
    summary = {
        "best_val_seed": best_seed,
        "best_ckpt": str(best_ckpt),
        "wall_sec": round(time.time() - t0, 1),
        "peak": peak,
        "m8_baseline": old_scores,
        "seeds": seed_results,
    }
    write_json(args.out_dir / "m9_train_summary.json", summary)
    print(f"[M9-A] Winner on Val E3: seed={best_seed} ({best_ckpt})", flush=True)
    if args.export_mnrw is not None:
        n = export_lab_gnn_weights.export_gnn_2h_mnrw(best_ckpt, args.export_mnrw)
        print(f"[M9-A] Exported {n} FP32 params -> {args.export_mnrw}", flush=True)


if __name__ == "__main__":
    main()
