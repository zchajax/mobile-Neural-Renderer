"""M10-C One-Shot Sealed Holdout Evaluation (holdout_id + holdout_ood).

Strictly enforces the M5.5 sealed-holdout contract:
  1. Replays the exact dev world generation exclusion chain (train -> val -> test_id -> test_ood)
     and regenerates `holdout_id` (64 worlds) and `holdout_ood` (64 worlds).
  2. Cryptographically verifies that both holdout splits match `reserve.json` (world seeds,
     layout signatures, and exact world-state SHA-256 digests) with ZERO overlap against any
     dev split (seeds, layouts, or PT seed streams).
  3. Builds frozen holdout observations + 1024-spp A/B 16-bounce FP64 PT ground truth under
     `--out-dir` (always in %TEMP%, never tracked in git).
  4. Evaluates strictly frozen pre-committed models (ZERO tuning on holdout!):
       - B1_H0 (raw 1-bounce RSM)
       - B3_P2 (2-hop anchor propagation, nonnegative gains fitted strictly on dev `val`)
       - M8_N3_GNN_2h (frozen .mnrw from git commit 8553b83, arch_version="v1")
       - M9_N3_GNN_2h (frozen .mnrw from git commit a75d3a3, arch_version="v1")
       - M10_N3_GNN_2h (frozen assets/weights/default_lab_gnn_2h.mnrw, arch_version="v2_neumann")
     using the fixed dev P99.5 peak, official world-balanced metrics, paired world-bootstrap
     95% CIs (3,000 draws), paired closed-room leakage, dim/very-dim RMSE, and OOD family PSNR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from python.mnr_format import load_mnrw

from . import baselines, export_lab_gnn_weights, n3_gnn
from .dataset import build_split_dataset, file_digest, split_contract
from .experiment_cache import load_split, verified_meta, write_json
from .leakage import paired_leakage
from .metrics import evaluate_predictions, paired_comparison
from .worlds import generate_world_split

_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_gnn_from_mnrw_path(path: Path, arch_version: str, device: torch.device) -> Tuple[n3_gnn.ZeroConservingAnchorGNN, str]:
    sha = file_digest(path)
    raw = load_mnrw(str(path))
    model = n3_gnn.ZeroConservingAnchorGNN(
        hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96,
        use_maxpool=True, use_direct=True, arch_version=arch_version,
    ).to(device)
    sd = {}
    for name, shape, _ in export_lab_gnn_weights.CANONICAL_GNN_2H_SPEC:
        if name not in raw:
            raise KeyError(f"{path}: missing tensor '{name}'")
        arr = np.asarray(raw[name], dtype=np.float32).reshape(shape)
        if not np.isfinite(arr).all():
            raise ValueError(f"{path}: non-finite values in '{name}'")
        sd[name] = torch.from_numpy(arr.copy()).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, sha


def load_gnn_from_git_commit(commit: str, rel_path: str, arch_version: str, device: torch.device) -> Tuple[n3_gnn.ZeroConservingAnchorGNN, str]:
    blob = subprocess.check_output(
        ["git", "show", f"{commit}:{rel_path}"],
        cwd=str(_REPO_ROOT),
    )
    with tempfile.NamedTemporaryFile(suffix=".mnrw", delete=False) as tf:
        tf.write(blob)
        tmp_path = Path(tf.name)
    try:
        return load_gnn_from_mnrw_path(tmp_path, arch_version=arch_version, device=device)
    finally:
        tmp_path.unlink(missing_ok=True)


def _extra_dim_stats(pred: np.ndarray, d: dict) -> dict:
    ref = 0.5 * (d["q_Gtot_A"].astype(np.float64) + d["q_Gtot_B"].astype(np.float64))
    ref_y = ref.mean(axis=1)
    dim_mask = (ref_y > 2e-4) & (ref_y < 2e-2)
    vdim_mask = (ref_y > 1e-5) & (ref_y < 2e-3)
    zero_mask = np.asarray(d["q_is_zero_energy"], dtype=bool)
    return {
        "dim_count": int(dim_mask.sum()),
        "dim_rmse": float(np.sqrt(np.mean((pred[dim_mask] - ref[dim_mask]) ** 2))) if dim_mask.any() else 0.0,
        "dim_bias": float(np.mean(pred[dim_mask] - ref[dim_mask])) if dim_mask.any() else 0.0,
        "vdim_count": int(vdim_mask.sum()),
        "vdim_rmse": float(np.sqrt(np.mean((pred[vdim_mask] - ref[vdim_mask]) ** 2))) if vdim_mask.any() else 0.0,
        "vdim_bias": float(np.mean(pred[vdim_mask] - ref[vdim_mask])) if vdim_mask.any() else 0.0,
        "zero_energy_max": float(np.max(pred[zero_mask])) if zero_mask.any() else 0.0,
    }


def _verify_and_build_holdouts(
    dev_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    reserve_path = dev_dir / "reserve.json"
    reserve = json.loads(reserve_path.read_text(encoding="utf-8"))

    # Load dev split metadata to verify exact exclusion chain and disjointness
    dev_metas = {}
    excluded: List[dict] = []
    dev_seeds: set[int] = set()
    dev_layouts: set[str] = set()
    dev_pt_ranges: List[Tuple[str, List[int]]] = []
    for sp in ("train", "val", "test_id", "test_ood"):
        meta = json.loads((dev_dir / f"{sp}_meta.json").read_text(encoding="utf-8"))
        dev_metas[sp] = meta
        worlds = generate_world_split(sp, int(meta["n_worlds"]), exclude_layouts=excluded)
        if [int(w["worldSeed"]) for w in worlds] != meta["contract"]["world_seeds"]:
            raise RuntimeError(f"Dev split '{sp}' world seeds mismatch during exclusion replay!")
        if [w["layoutSignature"] for w in worlds] != meta["contract"]["layouts"]:
            raise RuntimeError(f"Dev split '{sp}' layouts mismatch during exclusion replay!")
        excluded.extend(w["layoutDescriptor"] for w in worlds)
        dev_seeds.update(meta["contract"]["world_seeds"])
        dev_layouts.update(meta["contract"]["layouts"])
        dev_pt_ranges.append((sp, meta["pt_seed_range"]))

    # Match exact eval contract from dev val/test splits
    ref_c = dev_metas["val"]["contract"]
    n_queries = int(ref_c["queries"])
    bounces = int(ref_c["bounces"])
    spp_per_batch = int(ref_c["spp_per_batch"])
    anchors = int(ref_c["anchors"])
    neighbors = int(ref_c["neighbors"])
    configs = ("E3", "E4")

    holdout_metas: Dict[str, dict] = {}
    prior_seeds = set(dev_seeds)
    prior_layouts = set(dev_layouts)
    prior_pt_ranges = list(dev_pt_ranges)

    for sp in ("holdout_id", "holdout_ood"):
        res = reserve[sp]
        n_worlds = len(res["seeds"])
        worlds = generate_world_split(sp, n_worlds, exclude_layouts=excluded)
        excluded.extend(w["layoutDescriptor"] for w in worlds)

        seeds = [int(w["worldSeed"]) for w in worlds]
        layouts = [w["layoutSignature"] for w in worlds]
        digest = hashlib.sha256(json.dumps(worlds, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if seeds != res["seeds"] or layouts != res["layouts"] or digest != res["sha256"]:
            raise RuntimeError(
                f"Sealed reserve mismatch for {sp}! expected sha256={res['sha256']}, got {digest}"
            )
        print(f"[reserve] {sp}: VERIFIED {n_worlds} worlds, sha256={digest}", flush=True)

        contract = split_contract(
            sp, worlds, n_queries, bounces, spp_per_batch, device,
            anchors, neighbors, configs=configs, collect_n2_samples=False,
        )
        meta = verified_meta(out_dir, contract)
        if meta is None:
            print(f"[build] Generating sealed {sp} ({n_worlds} worlds, {2*spp_per_batch} spp A+B, {bounces} bounces)...", flush=True)
            build_split_dataset(
                sp, n_worlds, n_queries, bounces, spp_per_batch, out_dir, device,
                configs=configs, collect_n2_samples=False,
                anchor_count=anchors, neighbors=neighbors, worlds=worlds,
            )
            meta = verified_meta(out_dir, contract)
            if meta is None:
                raise RuntimeError(f"Failed to verify freshly built {sp}")
        else:
            print(f"[cache] {sp}: contract & NPZ SHA-256 verified", flush=True)

        # Strict disjointness check against all dev splits AND previous holdout split
        if prior_seeds.intersection(seeds) or prior_layouts.intersection(layouts):
            raise RuntimeError(f"Split overlap detected for {sp}!")
        lo, hi = meta["pt_seed_range"]
        for prev_name, (plo, phi) in prior_pt_ranges:
            if max(lo, plo) < min(hi, phi):
                raise RuntimeError(f"PT seed range overlap between {prev_name} and {sp}!")
        prior_seeds.update(seeds)
        prior_layouts.update(layouts)
        prior_pt_ranges.append((sp, meta["pt_seed_range"]))
        holdout_metas[sp] = meta

    return dev_metas, holdout_metas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-dir", type=Path, required=True, help="Dev dataset dir containing train/val/reserve.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output dir in %TEMP% for holdout NPZs & JSON")
    ap.add_argument("--m10-mnrw", type=Path, default=_REPO_ROOT / "assets/weights/default_lab_gnn_2h.mnrw")
    ap.add_argument("--m9-commit", type=str, default="a75d3a3")
    ap.add_argument("--m8-commit", type=str, default="8553b83")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[M10-C] Sealed Holdout Eval | Device={device}", flush=True)

    dev_metas, holdout_metas = _verify_and_build_holdouts(args.dev_dir, args.out_dir, device)

    # Load dev train+val strictly for: (a) official fixed P99.5 peak, (b) B3_P2 dev-val gains.
    tr_d, _ = load_split(args.dev_dir, dev_metas["train"])
    va_d, va_g = load_split(args.dev_dir, dev_metas["val"])
    dev_g = np.concatenate([
        0.5 * (tr_d["q_Gtot_A"].astype(np.float64) + tr_d["q_Gtot_B"].astype(np.float64)),
        0.5 * (va_d["q_Gtot_A"].astype(np.float64) + va_d["q_Gtot_B"].astype(np.float64)),
    ], axis=0)
    peak = float(np.percentile(dev_g, 99.5))
    print(f"[M10-C] Fixed dev train+val P99.5 peak = {peak:.6f}", flush=True)

    # Fit B3_P2 strictly on dev val (NEVER on holdout!)
    b3_fits = {}
    for obs_tag, vis_key in (("E3", "vis_exact"), ("E4", "vis_proxy")):
        p2_val = baselines.propagate_b3_per_light(va_g, obs_tag, vis_key, 2)
        b3_fits[obs_tag] = baselines.fit_b3_gains(va_d, obs_tag, p2_val)
        print(f"[M10-C] Dev-val fitted {obs_tag}_B3_P2 gains: {b3_fits[obs_tag]}", flush=True)

    # Load frozen GNN weights (M8, M9, M10)
    m8_model, m8_sha = load_gnn_from_git_commit(args.m8_commit, "assets/weights/default_lab_gnn_2h.mnrw", "v1", device)
    m9_model, m9_sha = load_gnn_from_git_commit(args.m9_commit, "assets/weights/default_lab_gnn_2h.mnrw", "v1", device)
    m10_model, m10_sha = load_gnn_from_mnrw_path(args.m10_mnrw, "v2_neumann", device)
    print(f"[M10-C] Loaded frozen .mnrw weights:\n  M8 ({args.m8_commit}): {m8_sha}\n  M9 ({args.m9_commit}): {m9_sha}\n  M10 (working tree): {m10_sha}", flush=True)

    # Independent E6 physical invariance check directly on the loaded M10 .mnrw state_dict
    m10_ckpt_cpu = {
        "config": m10_model.config_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in m10_model.state_dict().items()},
    }
    e6_m10 = n3_gnn.run_e6_gnn(m10_ckpt_cpu, torch.device("cpu"))
    print(f"[M10-C] E6 invariance on frozen M10 .mnrw: pass={e6_m10['pass']} max_abs={max(e6_m10['max_abs'].values()):.2e} closed={e6_m10['closed_interior_max']}", flush=True)

    gnn_models = [
        ("M8_N3_GNN_2h", m8_model),
        ("M9_N3_GNN_2h", m9_model),
        ("M10_N3_GNN_2h", m10_model),
    ]

    results: Dict = {
        "peak": peak,
        "weights_sha256": {"M8": m8_sha, "M9": m9_sha, "M10": m10_sha},
        "b3_dev_val_fits": b3_fits,
        "e6_m10_mnrw": e6_m10,
        "metas": {},
        "scores": {},
        "comparisons": {},
    }

    for sp in ("holdout_id", "holdout_ood"):
        meta = holdout_metas[sp]
        d, g = load_split(args.out_dir, meta)
        families = meta["world_families"]
        results["metas"][sp] = {
            "n_worlds": meta["n_worlds"],
            "total_queries": meta["total_queries"],
            "spp_total": 2 * meta["spp_per_batch"],
            "bounces": meta["bounces"],
            "ab_noise_sigma_rel_pct": meta["ab_noise_sigma_rel_pct"],
            "conv_12_to_16_pct": meta["conv_12_to_16_pct"],
            "superposition_max_err": meta["superposition_max_err"],
            "world_digest": meta["contract"]["world_digest"],
            "proxy_standalone": meta["proxy_standalone"],
            "family_counts": {f: families.count(f) for f in sorted(set(families))},
        }
        sp_scores: Dict[str, dict] = {}
        sp_comps: Dict[str, dict] = {}

        for obs_tag, vis_key, norm_k in (("E3", "vis_exact", True), ("E4", "vis_proxy", False)):
            print(f"\n[eval] {sp} / {obs_tag} ...", flush=True)
            pack = n3_gnn.pack_gnn_graphs(d, g, device, False, obs_tag=obs_tag, normalize_k_ratio_to_e4=norm_k)
            h0 = d[f"feat_{obs_tag}"][:, :3].astype(np.float64)
            p2 = baselines.propagate_b3_per_light(g, obs_tag, vis_key, 2)
            fit_b3 = b3_fits[obs_tag]

            unit_preds: Dict[str, np.ndarray] = {
                f"{obs_tag}_B1_H0": h0,
                f"{obs_tag}_B3_P2": fit_b3["h0_scale"] * h0 + fit_b3["prop_scale"] * p2,
            }
            for mname, model in gnn_models:
                unit_preds[f"{obs_tag}_{mname}"] = n3_gnn.eval_gnn_pack(model, pack)

            for full_name, t_unit in unit_preds.items():
                pred = baselines.aggregate_per_light_to_query(
                    t_unit, d["l_intensity"], d["l_q_row_idx"], len(d["q_pos"]),
                )
                sc = evaluate_predictions(pred, d, families, peak, "total")
                sc["paired"] = paired_leakage(d, t_unit)
                sc["dim"] = _extra_dim_stats(pred, d)
                sc["families_psnr_db"] = {
                    f: (20.0 * math.log10(peak) - 10.0 * math.log10(mse) if mse > 0 else None)
                    for f, mse in sc["families_mse"].items()
                }
                sp_scores[full_name] = sc
                p_leak = sc["paired"]
                print(
                    f"  {full_name:18s} | PSNR={sc['psnr_db']:6.2f} dB | Area={sc['psnr_area_db']:6.2f} "
                    f"| RelL2={sc['rel_l2_mean']*100:5.2f}% | dErr={sc['delta_error']*100:5.2f}% "
                    f"| W10={sc['worst10_psnr_db']:5.2f} | dim={sc['dim']['dim_rmse']:.5f} "
                    f"| vdim={sc['dim']['vdim_rmse']:.5f} | leakP95={p_leak['worst_p95_pct']:.4f}% (pass={p_leak['pass']})",
                    flush=True,
                )

            # Paired world-bootstrap 95% CIs (3,000 draws) for M10 vs B3_P2, M8, and M9
            cand_key = f"{obs_tag}_M10_N3_GNN_2h"
            for ctrl_suffix in ("B1_H0", "B3_P2", "M8_N3_GNN_2h", "M9_N3_GNN_2h"):
                ctrl_key = f"{obs_tag}_{ctrl_suffix}"
                comp = paired_comparison(sp_scores[ctrl_key], sp_scores[cand_key], families)
                sp_comps[f"{cand_key}_vs_{ctrl_key}"] = comp
                gci = comp["gain"]
                print(
                    f"  [CI] {cand_key} vs {ctrl_key}: {gci['point_db']:+.2f} dB "
                    f"[{gci['ci_lo_db']:+.2f}, {gci['ci_hi_db']:+.2f}] (p_better={gci['prob_cand_better']:.4f})",
                    flush=True,
                )

        results["scores"][sp] = sp_scores
        results["comparisons"][sp] = sp_comps

    results["wall_sec"] = round(time.time() - t0, 1)
    out_json = args.out_dir / "holdout_results.json"
    write_json(out_json, results)
    print(f"\n[M10-C] COMPLETE in {results['wall_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
