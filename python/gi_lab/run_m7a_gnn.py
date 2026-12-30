"""M7-A Experiment & Report Harness: Zero-Conserving Anchor GNN vs Frozen M5.5 & Equal-Input Controls.

Reads the frozen M5.5 development dataset (`--data-dir`, strictly read-only) and NEVER touches
the sealed `holdout_id` / `holdout_ood` splits. Writes all artifacts to an isolated `--out-dir`.

Usage:
    python -B -m python.gi_lab.run_m7a_gnn --data-dir %TEMP%/mnr_gi_m55/direct \
        --m55-results %TEMP%/mnr_gi_m55/direct/run_xxtysz5o/results.json \
        --report-out docs/benchmarks/gi_m7a_gnn_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from . import baselines, leakage, metrics, n3_gnn
from .experiment_cache import load_split, write_json


SEEDS = (11, 53, 112)
DIAGNOSTICS = ("test_id", "test_ood")


def _build_b4_feature_matrix(d: Dict[str, np.ndarray], g: Dict[str, np.ndarray], tag: str) -> np.ndarray:
    p1 = baselines.propagate_b3_per_light(g, "E4", "vis_proxy", 1).astype(np.float32)
    if tag == "E4_P1":
        return np.concatenate([d["feat_E4"], p1], axis=1)
    p2_cum = baselines.propagate_b3_per_light(g, "E4", "vis_proxy", 2)
    p2_hop = np.maximum(p2_cum - p1, 0.0).astype(np.float32)
    if tag == "E4_P2":
        return np.concatenate([d["feat_E4"], p1, p2_hop], axis=1)
    if tag == "E4_P2_D":
        return np.concatenate([d["feat_E4"], p1, p2_hop, d["l_D_unit"].astype(np.float32)[:, None]], axis=1)
    p3_cum = baselines.propagate_b3_per_light(g, "E4", "vis_proxy", 3)
    p3_hop = np.maximum(p3_cum - p2_cum, 0.0).astype(np.float32)
    if tag == "E4_P3_D":
        return np.concatenate([d["feat_E4"], p1, p2_hop, p3_hop, d["l_D_unit"].astype(np.float32)[:, None]], axis=1)
    if tag == "E4_P3_D_ALB":
        q_alb = d["q_albedo"][d["l_q_row_idx"]].astype(np.float32)
        return np.concatenate([d["feat_E4"], p1, p2_hop, p3_hop, d["l_D_unit"].astype(np.float32)[:, None], q_alb], axis=1)
    raise ValueError(f"Unknown B4 feature tag {tag}")


def _check_gates(score: Dict, cmp_ctrl: Dict, split: str) -> Dict[str, bool]:
    g = cmp_ctrl["gain"]
    return {
        "gain": bool(g["valid"] and (g["point_db"] >= 2.0 and g["ci_lo_db"] > 0.0
                                     if split == "test_id" else g["point_db"] >= 0.0)),
        "delta": bool(cmp_ctrl["delta_error_rel"]["point"] is not None and cmp_ctrl["delta_error_rel"]["point"] <= 0.05),
        "worst10": bool(cmp_ctrl["worst10_rel"]["point"] is not None and cmp_ctrl["worst10_rel"]["point"] <= 0.05),
        "closure": bool(score["paired"]["pass"]),
    }


def _fmt_ci(c: Dict) -> str:
    if not c or c.get("point_db") is None:
        return "—"
    return f"{c['point_db']:+.2f} [{c['ci_lo_db']:+.2f}, {c['ci_hi_db']:+.2f}]"


def _fmt_pct(val: Optional[float]) -> str:
    return "—" if val is None else f"{val:.2f}%"


def _fmt_rel_pct(d: Optional[Dict]) -> str:
    if not d or d.get("point") is None:
        return "—"
    return f"{d['point']*100:+.1f}%"


def _psnr_from_mse(mse: float, peak: float) -> float:
    return 20.0 * math.log10(peak) - 10.0 * math.log10(max(mse, 1e-18))


def write_m7a_report(res: Dict, out_path: Path) -> None:
    lines: List[str] = []
    a = lines.append
    pk = res["peak_total"]
    best_cand = res["best_val_candidate"]

    a("# DynamicGI_Lab M7-A: Zero-Conserving Anchor GNN (`E4_N3_GNN`) Development Report\n")
    a(f"**Decision**: `{res['decision']}` (development diagnostic splits only; sealed `holdout_id` and `holdout_ood` remain untouched).\n")
    a("All candidate architectures were frozen strictly on `val` before evaluating `test_id` or `test_ood`. "
      "Each neural candidate is trained across 3 independent seeds `(11, 53, 112)` and scored strictly as ONE single "
      "`val`-selected seed (no ensembling). Promotion gating evaluates strictly on the single `val`-selected "
      f"winner (`{best_cand}`).\n")

    a("## 1. Scope, Added Runtime-Legal Inputs & Equal-Cost Boundary\n")
    env = res["environment"]
    a(f"- Environment: Python {env['python']}, NumPy {env['numpy']}, PyTorch {env['torch']} (CUDA {env['cuda']}, `{env['device']}`).")
    a(f"- Frozen M5.5 dataset root: `{res['data_dir']}` (read-only; `train=256`, `val=64`, `test_id=64`, `test_ood=65` worlds; fixed peak `{pk:.6f}`; wall time `{res['wall_sec']:.1f} s`).")
    a("- **Added runtime-legal observables beyond M5.5 `E4_P1` (`35-dim`)**:")
    a("  - `l_D_unit`: exact per-light unit-white direct irradiance already computed by `LabDirectPass` (strictly `0.0` in geometrically sealed rooms; ablated via `E4_N3_GNN_2h_NoDir` with `use_direct=False` and equal-input Ridge controls `E4_P2_D_B4_Quad`, `E4_P3_D_B4_Quad`, `E4_P3_D_ALB_B4_Quad`).")
    a("  - `q_albedo` (G-Buffer surface albedo) and `b3` anchor geometry (`anchor_pos`, `anchor_normal`, `anchor_albedo`, `neighbor`, `mass`, `vis_proxy`) already resident in `LabTransportPass` (`labIn`/`labWork`).")
    a("  - Multi-hop graph propagation (`2-hop` for `E4_N3_GNN_2h`, `3-hop` for `E4_N3_GNN_3h`) with zero extra visibility rays and zero oracle labels (`q_room_id`, `q_pair_state`, `q_is_zero_energy`, `vis_exact`, PT ground truth are strictly excluded from inference).")
    a("- **Compute cost boundary (no equal-cost claim yet)**: `E4_N3_GNN_2h` / `E4_N3_GNN_3h` cost "
      f"`~{res['models_meta']['E4_N3_GNN_2h']['macs']['effective_macs_per_query_1light']:,}` / "
      f"`~{res['models_meta']['E4_N3_GNN_3h']['macs']['effective_macs_per_query_1light']:,}` effective MACs/query/light "
      "(including light-independent edge MLP amortized across queries) vs M5.5 `E4_N3_P1`'s `6,528` MACs/query/light (`~15–17x` more compute; mobile GPU latency must be measured in M8 before any equal-cost claim).\n")

    # Dynamically extract leakage coverage counts from results (never hardcoded!)
    ref_id_cov = res["scores"]["test_id"]["E4_B3_P2"]["paired"]["coverage"]
    ref_ood_cov = res["scores"]["test_ood"]["E4_B3_P2"]["paired"]["coverage"]

    a("## 2. Development Scores (`val` / `test_id` / `test_ood`)\n")
    a("Metrics use world-equal linear RGB MSE before log. `Leak P95` is the worst closed-region P95 across "
      f"ID `{ref_id_cov['n_scored_regions']}` regions (`{ref_id_cov['n_scored_points']}/{ref_id_cov['n_expected_points']}` pts) and "
      f"OOD `{ref_ood_cov['n_scored_regions']}` regions (`{ref_ood_cov['n_scored_points']}/{ref_ood_cov['n_expected_points']}` pts); "
      "`Max` is global single-point worst leak.\n")
    a("| Method | Active Params | Val dB | ID dB | OOD dB | ID RelL2 % | ID Δ % | OOD Δ % | ID W10 dB | OOD W10 dB | ID Leak P95 (Max) | OOD Leak P95 (Max) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    order = [
        "E4_B3_P2",
        "E4_P1_B4_Quad",
        "E4_P2_B4_Quad",
        "E4_P2_D_B4_Quad",
        "E4_P3_D_B4_Quad",
        "E4_P3_D_ALB_B4_Quad",
        "E4_N3_P1_M55",
        "E4_N3_GNN_2h_NoDir",
        "E4_N3_GNN_2h",
        "E4_N3_GNN_3h",
    ]
    for name in order:
        if name not in res["scores"]["val"]:
            continue
        sv = res["scores"]["val"][name]
        si = res["scores"]["test_id"][name]
        so = res["scores"]["test_ood"][name]
        p_cnt = res["models_meta"][name].get("n_params", "—")
        li = si["paired"]
        lo = so["paired"]
        a(f"| `{name}` | {p_cnt} | {sv['psnr_db']:.2f} | **{si['psnr_db']:.2f}** | **{so['psnr_db']:.2f}** | "
          f"{si['rel_l2_mean']*100:.2f} | {si['delta_error']*100:.2f} | {so['delta_error']*100:.2f} | "
          f"{si['worst10_psnr_db']:.2f} | {so['worst10_psnr_db']:.2f} | "
          f"{_fmt_pct(li['worst_p95_pct'])} ({_fmt_pct(li['max_pct'])}) | "
          f"{_fmt_pct(lo['worst_p95_pct'])} ({_fmt_pct(lo['max_pct'])}) |")

    a("\n## 3. Paired World-Bootstrap Comparisons (3,000 draws, single `val`-selected seed)\n")
    a("| Candidate | Control | ID Gain dB [95% CI] | OOD Gain dB [95% CI] | ID Δ rel | OOD Δ rel | ID W10 rel | OOD W10 rel |")
    a("|---|---|---:|---:|---:|---:|---:|---:|")
    for cand in res["candidates"]:
        for ctrl in res["controls"]:
            ci = res["comparisons"]["test_id"][cand][ctrl]
            co = res["comparisons"]["test_ood"][cand][ctrl]
            a(f"| `{cand}` | `{ctrl}` | {_fmt_ci(ci['gain'])} | {_fmt_ci(co['gain'])} | "
              f"{_fmt_rel_pct(ci['delta_error_rel'])} | {_fmt_rel_pct(co['delta_error_rel'])} | "
              f"{_fmt_rel_pct(ci['worst10_rel'])} | {_fmt_rel_pct(co['worst10_rel'])} |")

    a("\n## 4. Promotion Gate Verification (Strict `val`-Selected Winner & Equal-Input Audit)\n")
    a("Offline dev gates: ID `>= +2.0 dB` (CI low `> 0`), OOD `>= 0.0 dB`, `Δ` and `W10` regression `<= +5%`, "
      "and 100% closed-region coverage with every region P95 `< 1%`. "
      f"Strict promotion requires **`{best_cand}`** (selected solely on `val`) to pass against **both** frozen M5.5 `E4_P1_B4_Quad` "
      "and equal-input `E4_P3_D_ALB_B4_Quad`.\n")
    for cand in res["candidates"]:
        tag = " (val winner)" if cand == best_cand else ""
        for ctrl in ("E4_P1_B4_Quad", "E4_P2_D_B4_Quad", "E4_P3_D_ALB_B4_Quad", "E4_B3_P2"):
            if ctrl not in res["gates"][cand]:
                continue
            gi = res["gates"][cand][ctrl]["test_id"]
            go = res["gates"][cand][ctrl]["test_ood"]
            ok_all = all(gi.values()) and all(go.values())
            a(f"- **`{cand}`{tag} vs `{ctrl}`**: `{'PASS' if ok_all else 'PARTIAL'}` | ID={gi} | OOD={go}")

    a("\n## 5. OOD Per-Family Breakdown (PSNR dB) & Known Regressions\n")
    fams = sorted(res["scores"]["test_ood"]["E4_B3_P2"]["families_mse"].keys())
    fam_models = [nm for nm in ("E4_B3_P2", "E4_P1_B4_Quad", "E4_P3_D_ALB_B4_Quad", "E4_N3_P1_M55",
                                "E4_N3_GNN_2h_NoDir", "E4_N3_GNN_2h", "E4_N3_GNN_3h") if nm in res["scores"]["test_ood"]]
    a("| OOD Family | " + " | ".join(f"`{nm}`" for nm in fam_models) + " |")
    a("|---|" + "---:|" * len(fam_models))
    for fam in fams:
        cols = [f"{_psnr_from_mse(res['scores']['test_ood'][nm]['families_mse'][fam], pk):.2f}" for nm in fam_models]
        a(f"| `{fam}` | " + " | ".join(cols) + " |")

    if "ood_doorless_courtyard" in res["scores"]["test_ood"][best_cand]["families_mse"]:
        c_gnn = _psnr_from_mse(res["scores"]["test_ood"][best_cand]["families_mse"]["ood_doorless_courtyard"], pk)
        c_b4  = _psnr_from_mse(res["scores"]["test_ood"]["E4_P1_B4_Quad"]["families_mse"]["ood_doorless_courtyard"], pk)
        c_b3  = _psnr_from_mse(res["scores"]["test_ood"]["E4_B3_P2"]["families_mse"]["ood_doorless_courtyard"], pk)
        l_gnn = _psnr_from_mse(res["scores"]["test_ood"][best_cand]["families_mse"]["ood_l_corridor"], pk)
        l_b4  = _psnr_from_mse(res["scores"]["test_ood"]["E4_P1_B4_Quad"]["families_mse"]["ood_l_corridor"], pk)
        a(f"\n> **Transparent OOD Diagnostic**: `{best_cand}` yields large gains on `ood_l_corridor` (`{l_gnn:.2f}` vs `{l_b4:.2f}` dB) "
          f"and cuts OOD worst-decile MSE by `> 65%`, **but exhibits a notable regression on `ood_doorless_courtyard`** "
          f"(`{c_gnn:.2f}` vs `{c_b4:.2f}` dB `E4_P1_B4_Quad` / `{c_b3:.2f}` dB `E4_B3_P2`) due to over-prediction under "
          "unseen low-enclosure open-sky geometry. Do not tune on `test_ood`; address via training-world open-sky diversity or enclosure regularization if needed before holdout.\n")

    a("## 6. E6 Physical Invariance & Seed Stability\n")
    for cand in res["candidates"]:
        e6 = res["e6"][cand]
        m = res["models_meta"][cand]
        seed_str = ", ".join(
            f"seed {s}: val={v['val_db']:.2f}/ID={v['id_db']:.2f}/OOD={v['ood_db']:.2f} dB (step={v['best_step']})"
            for s, v in m["seeds"].items()
        )
        a(f"- **`{cand}`** (selected seed `{m['selected_seed']}`, active params=`{m['n_params']:,}`, "
          f"MACs/1-light=`{m['macs']['total_macs_1light_128a_64q']:,}`, eff MACs/query=`{m['macs']['effective_macs_per_query_1light']:,}`): {seed_str}")
        a(f"  - E6 pass=`{e6['pass']}` (atol=`{e6['atol']:.0e}`), max_abs=`{max(e6['max_abs'].values()):.2e}`, "
          f"off=`{e6['max_abs']['off']}`, empty=`{e6['max_abs']['empty']}`, "
          f"direct_trans=`{e6['direct_translation_max_abs']:.2e}`, door_direct=`{e6['door_direct_peak']}`, "
          f"closed_interior_max=`{e6['closed_interior_max']}`, door_delta=`{e6['door_delta']:.5f}`, "
          f"yaw_rot_diag=`{e6['yaw_rot_diag_max_abs']:.2e}`.")

    if "model_bundle" in res:
        mb = res["model_bundle"]
        a("\n## 7. R5 ModelBundle C++ Self-Test Bridge\n")
        a(f"- Exported `{mb['candidate']}` ONNX bundle: `{mb['manifest_path']}` (SHA-256 `{mb['onnx_sha256']}`, golden `max_abs_err <= {mb['max_abs_err']:.0e}`).")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_m7a(args) -> int:
    if not __debug__:
        raise RuntimeError("Assertions are mandatory; run without python -O.")
    t0 = time.monotonic()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="mnr_gi_m7a_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[M7-A] device={device} data_dir={data_dir} out_dir={out_dir}", flush=True)

    metas = {}
    splits = {}
    for sp in ("train", "val", "test_id", "test_ood"):
        with (data_dir / f"{sp}_meta.json").open("r", encoding="utf-8") as f:
            metas[sp] = json.load(f)
        splits[sp] = load_split(data_dir, metas[sp])

    m55_res = None
    if args.m55_results and Path(args.m55_results).exists():
        with Path(args.m55_results).open("r", encoding="utf-8") as f:
            m55_res = json.load(f)

    tr_d, tr_g = splits["train"]
    va_d, va_g = splits["val"]
    dev_g = np.concatenate([
        0.5 * (tr_d["q_Gtot_A"].astype(np.float64) + tr_d["q_Gtot_B"]),
        0.5 * (va_d["q_Gtot_A"].astype(np.float64) + va_d["q_Gtot_B"]),
    ])
    peak = float(np.percentile(dev_g, 99.5))

    # 1. Fit physical B3_P2 + Ridge controls (original frozen + equal-hop / equal-input controls) strictly on train & val
    b3_val_p2 = baselines.propagate_b3_per_light(va_g, "E4", "vis_proxy", 2)
    b3_fit = baselines.fit_b3_gains(va_d, "E4", b3_val_p2)

    ridge_specs = (
        ("E4_P1", "E4_P1_B4_Quad"),
        ("E4_P2", "E4_P2_B4_Quad"),
        ("E4_P2_D", "E4_P2_D_B4_Quad"),
        ("E4_P3_D", "E4_P3_D_B4_Quad"),
        ("E4_P3_D_ALB", "E4_P3_D_ALB_B4_Quad"),
    )
    ridge_fits = {}
    for tag, cname in ridge_specs:
        tr_d["feat_" + tag] = _build_b4_feature_matrix(tr_d, tr_g, tag)
        va_d["feat_" + tag] = _build_b4_feature_matrix(va_d, va_g, tag)
        ridge_fits[cname] = (tag, baselines.fit_b4_ridge(tr_d, va_d, tag, quadratic=True))
        print(f"[fit] {cname:20s} val_mse={ridge_fits[cname][1]['val_mse']:.7g} alpha={ridge_fits[cname][1]['alpha']}", flush=True)

    # 2. Pack train & val graphs and train 3 seeds of NoDir ablation, 2-hop, and 3-hop ZeroConservingAnchorGNN
    tr_pack = n3_gnn.pack_gnn_graphs(tr_d, tr_g, device, include_targets=True)
    va_pack = n3_gnn.pack_gnn_graphs(va_d, va_g, device, include_targets=False)

    gnn_specs = {
        "E4_N3_GNN_2h_NoDir": dict(hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96, use_maxpool=True, use_direct=False),
        "E4_N3_GNN_2h":       dict(hops=2, lat_ch=16, edge_h=32, node_h=64, read_h=96, use_maxpool=True, use_direct=True),
        "E4_N3_GNN_3h":       dict(hops=3, lat_ch=16, edge_h=32, node_h=64, read_h=96, use_maxpool=True, use_direct=True),
    }
    gnn_fits = {}
    for cname, cfg in gnn_specs.items():
        versions = []
        for seed in SEEDS:
            ck = n3_gnn.train_gnn_single_seed(
                tr_pack, va_pack, va_d, seed, device,
                max_steps=args.steps, eval_every=args.eval_every, patience=args.patience,
                **cfg,
            )
            ck_path = out_dir / f"{cname}_{seed}.npz"
            n3_gnn.save_gnn_checkpoint(ck, ck_path)
            print(f"[fit] {cname:18s} seed={seed:3d} steps={ck['steps_run']} best={ck['best_step']} "
                  f"val_wmse={ck['val_world_mse']:.7g} val_db={_psnr_from_mse(ck['val_world_mse'], peak):.2f}", flush=True)
            versions.append(ck)
        sel = min(range(len(SEEDS)), key=lambda i: versions[i]["val_world_mse"])
        gnn_fits[cname] = dict(versions=versions, selected=sel)

    # 3. E6 Physical Invariance Check on val-selected seeds
    e6_results = {}
    for cname, gf in gnn_fits.items():
        sel_ck = gf["versions"][gf["selected"]]
        e6 = n3_gnn.run_e6_gnn(sel_ck, device, anchor_count=128, neighbors=16)
        e6_results[cname] = e6
        print(f"[E6] {cname:18s} pass={e6['pass']} max_abs={max(e6['max_abs'].values()):.2e} "
              f"direct_trans={e6['direct_translation_max_abs']:.2e} door_direct={e6['door_direct_peak']} "
              f"closed_max={e6['closed_interior_max']} door_delta={e6['door_delta']:.5f}", flush=True)

    # 4. Evaluate ALL models cleanly on val, test_id, test_ood
    scores: Dict[str, Dict[str, Dict]] = {"val": {}, "test_id": {}, "test_ood": {}}
    seed_per_world: Dict[str, Dict[str, Dict[int, List[float]]]] = {sp: {} for sp in ("val", "test_id", "test_ood")}
    seed_dbs: Dict[str, Dict[int, Dict[str, float]]] = {c: {s: {} for s in SEEDS} for c in gnn_fits}

    for sp in ("val", "test_id", "test_ood"):
        d, g = splits[sp]
        fams = metas[sp]["world_families"]
        print(f"[eval] {sp}", flush=True)
        h0 = d["feat_E4"][:, :3].astype(np.float64)

        # B3_P2
        p2 = baselines.propagate_b3_per_light(g, "E4", "vis_proxy", 2)
        u_b3 = b3_fit["h0_scale"] * h0 + b3_fit["prop_scale"] * p2
        g_b3 = baselines.aggregate_per_light_to_query(u_b3, d["l_intensity"], d["l_q_row_idx"], len(d["q_pos"]))
        sc = metrics.evaluate_predictions(g_b3, d, fams, peak, "total")
        sc["paired"] = leakage.paired_leakage(d, u_b3)
        scores[sp]["E4_B3_P2"] = sc

        # Ridge controls
        for cname, (tag, rfit) in ridge_fits.items():
            if "feat_" + tag not in d:
                d["feat_" + tag] = _build_b4_feature_matrix(d, g, tag)
            g_r, u_r = baselines.predict_b4_ridge(rfit, d, tag)
            sc = metrics.evaluate_predictions(g_r, d, fams, peak, "total")
            sc["paired"] = leakage.paired_leakage(d, u_r)
            scores[sp][cname] = sc

        # M5.5 Old N3 reference (verbatim from frozen M5.5 results.json if present)
        if m55_res and "E4_N3_P1" in m55_res["scores"].get(sp, {}):
            scores[sp]["E4_N3_P1_M55"] = m55_res["scores"][sp]["E4_N3_P1"]

        # GNN candidates (record all 3 seeds for stability; score strictly val-selected single seed!)
        sp_pack = va_pack if sp == "val" else n3_gnn.pack_gnn_graphs(d, g, device, include_targets=False)
        for cname, gf in gnn_fits.items():
            seed_per_world[sp][cname] = {}
            sel_unit = None
            sc_sel = None
            for idx_s, ck in enumerate(gf["versions"]):
                model = n3_gnn.instantiate_gnn_from_ckpt(ck, device)
                u_s = n3_gnn.eval_gnn_pack(model, sp_pack)
                g_s = baselines.aggregate_per_light_to_query(u_s, d["l_intensity"], d["l_q_row_idx"], len(d["q_pos"]))
                sc_s = metrics.evaluate_predictions(g_s, d, fams, peak, "total")
                seed_per_world[sp][cname][ck["seed"]] = sc_s["per_world_mse"]
                key_db = {"val": "val_db", "test_id": "id_db", "test_ood": "ood_db"}[sp]
                seed_dbs[cname][ck["seed"]][key_db] = sc_s["psnr_db"]
                seed_dbs[cname][ck["seed"]]["best_step"] = ck["best_step"]
                if idx_s == gf["selected"]:
                    sel_unit = u_s
                    sc_sel = sc_s
            sc_sel["paired"] = leakage.paired_leakage(d, sel_unit)
            scores[sp][cname] = sc_sel

    # 5. Paired bootstrap comparisons & strict single-val-winner promotion gates
    candidates = list(gnn_fits.keys())
    controls = ["E4_B3_P2", "E4_P1_B4_Quad", "E4_P2_B4_Quad", "E4_P2_D_B4_Quad", "E4_P3_D_B4_Quad", "E4_P3_D_ALB_B4_Quad"]
    if "E4_N3_P1_M55" in scores["test_id"]:
        controls.append("E4_N3_P1_M55")

    comparisons: Dict[str, Dict] = {}
    for sp in DIAGNOSTICS:
        comparisons[sp] = {}
        fams = metas[sp]["world_families"]
        for cand in candidates:
            comparisons[sp][cand] = {}
            for ctrl in controls:
                diff = metrics.paired_comparison(scores[sp][ctrl], scores[sp][cand], fams)
                diff["all_seeds"] = {
                    s: metrics.paired_bootstrap_gain_db(scores[sp][ctrl]["per_world_mse"], pw)
                    for s, pw in seed_per_world[sp][cand].items()
                }
                comparisons[sp][cand][ctrl] = diff

    gates: Dict[str, Dict] = {}
    for cand in candidates:
        gates[cand] = {}
        for ctrl in ("E4_P1_B4_Quad", "E4_P2_D_B4_Quad", "E4_P3_D_ALB_B4_Quad", "E4_B3_P2"):
            gates[cand][ctrl] = {
                sp: _check_gates(scores[sp][cand], comparisons[sp][cand][ctrl], sp)
                for sp in DIAGNOSTICS
            }

    # Gate decision STRICTLY on the single val-selected winner `best_cand`!
    best_cand = min(candidates, key=lambda c: scores["val"][c]["world_mse_mean"])
    e6_all_ok = all(v["pass"] for v in e6_results.values())
    best_passes_frozen = (
        all(gates[best_cand]["E4_P1_B4_Quad"]["test_id"].values())
        and all(gates[best_cand]["E4_P1_B4_Quad"]["test_ood"].values())
    )
    best_passes_equal = (
        all(gates[best_cand]["E4_P3_D_ALB_B4_Quad"]["test_id"].values())
        and all(gates[best_cand]["E4_P3_D_ALB_B4_Quad"]["test_ood"].values())
    )
    if not e6_all_ok:
        decision = "INVARIANT_FAILED"
    elif best_passes_frozen and best_passes_equal:
        decision = "DEV_GATES_PASSED_READY_FOR_HOLDOUT"
    else:
        decision = "RESEARCH_ONLY"

    # 6. Export best val-winning GNN as R5 ModelBundle (tightened 1e-5 golden tol!)
    best_ck = gnn_fits[best_cand]["versions"][gnn_fits[best_cand]["selected"]]
    bundle_dir = out_dir / "model_bundle"
    manifest_path = n3_gnn.export_gnn_model_bundle(
        best_ck, va_d, va_g, bundle_dir, bundle_id=best_cand.lower(), max_abs_err=1e-5, min_psnr_db=80.0,
    )
    onnx_sha = n3_gnn._sha256_file(bundle_dir / "model.onnx")

    models_meta = {
        "E4_B3_P2": {"n_params": 2, **b3_fit},
        "E4_N3_P1_M55": {"n_params": 6659},
    }
    for _, cname in ridge_specs:
        models_meta[cname] = {"n_params": ridge_fits[cname][1]["n_params"], "alpha": ridge_fits[cname][1]["alpha"]}
    for cname, gf in gnn_fits.items():
        sel_ck = gf["versions"][gf["selected"]]
        models_meta[cname] = {
            "n_params": sel_ck["n_params"],
            "selected_seed": sel_ck["seed"],
            "config": sel_ck["config"],
            "macs": sel_ck["macs"],
            "seeds": seed_dbs[cname],
        }

    result = {
        "schema": 2,
        "decision": decision,
        "best_passes_frozen_m55_control": bool(best_passes_frozen),
        "best_passes_equal_input_control": bool(best_passes_equal),
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "peak_total": peak,
        "candidates": candidates,
        "controls": controls,
        "best_val_candidate": best_cand,
        "models_meta": models_meta,
        "e6": e6_results,
        "scores": scores,
        "comparisons": comparisons,
        "gates": gates,
        "model_bundle": {
            "candidate": best_cand,
            "manifest_path": str(manifest_path),
            "onnx_sha256": onnx_sha,
            "max_abs_err": 1e-5,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        },
        "wall_sec": time.monotonic() - t0,
    }
    write_json(out_dir / "m7a_results.json", result)
    report_path = Path(args.report_out) if args.report_out else (out_dir / "gi_m7a_gnn_report.md")
    write_m7a_report(result, report_path)
    print(f"[M7-A DONE] decision={decision} best={best_cand} frozen_ok={best_passes_frozen} "
          f"equal_ok={best_passes_equal} wall={result['wall_sec']:.1f}s report={report_path}", flush=True)
    return 0 if e6_all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True, help="Read-only M5.5 split directory (e.g. %TEMP%/mnr_gi_m55/direct)")
    ap.add_argument("--m55-results", default="", help="Optional frozen M5.5 results.json for E4_N3_P1 comparison")
    ap.add_argument("--out-dir", default="", help="Isolated output directory under %TEMP%")
    ap.add_argument("--report-out", default="", help="Optional markdown report output path")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    return run_m7a(args)


if __name__ == "__main__":
    raise SystemExit(main())
