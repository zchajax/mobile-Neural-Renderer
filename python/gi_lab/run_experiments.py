"""M5.5 development ladder. No blind evaluation or device-cost claims here.

    python -m python.gi_lab.run_experiments [--data-only] [--report-out report.md]
"""

import argparse
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import baselines, models
from .dataset import OBS_CONFIGS, file_digest, run_input_sufficiency_audit
from .experiment_cache import load_split, prepare_inputs, write_json
from .invariance import run_e6
from .leakage import paired_leakage
from .metrics import evaluate_predictions, paired_bootstrap_gain_db, paired_comparison
from .observations import run_observation_unit_tests
from .selection_report import write_report


SEEDS = (11, 53, 112)
DIAGNOSTICS = ("test_id", "test_ood")
CANDIDATES = ("E4_N1_Base", "E4_N1_Diff", "E4_N3_P1")


def inputs(root, meta):
    d, graph = load_split(root, meta)
    p1 = baselines.propagate_b3_per_light(graph, "E4", "vis_proxy", 1).astype(np.float32)
    d["feat_E4_P1"] = np.concatenate((d["feat_E4"], p1), axis=1)
    return d, graph


def propagation(d, graph, cfg, hops):
    if (cfg, hops) == ("E4", 1):
        return d["feat_E4_P1"][:, 32:].astype(np.float64)
    return baselines.propagate_b3_per_light(graph, cfg, "vis_" + OBS_CONFIGS[cfg]["vis"], hops)


def fit_ladder(train, val, graph, args, device, run):
    """Fit every transport model before opening either diagnostic split."""
    fits = {}

    def add_mlp(name, key, diff=0., mode="total"):
        versions = []
        for seed in SEEDS:
            ck = models.train_n1_single_seed(train, val, key, seed, device, diff_weight=diff,
                                             target_mode=mode, max_steps=args.mlp_steps)
            print(f"[fit] {name} seed={seed} steps={ck['steps_run']} best={ck['best_step']} "
                  f"val={ck['val_mse']:.7g}", flush=True)
            np.savez(run / f"{name}_{seed}.npz", mu=ck["mu"], sd=ck["sd"],
                     **{k: v.numpy() for k, v in ck["state_dict"].items()})
            versions.append(ck)
        fits[name] = dict(kind="MLP", key=key, mode=mode, versions=versions,
                          selected=min(range(len(SEEDS)), key=lambda i: versions[i]["val_mse"]))

    def add_ridge(key, quadratic):
        name = f"{key}_B4_" + ("Quad" if quadratic else "Linear")
        fit = baselines.fit_b4_ridge(train, val, key, quadratic)
        np.savez(run / f"{name}.npz", **fit)
        fits[name] = dict(kind="B4", key=key, mode="total", ridge=fit)

    for cfg in OBS_CONFIGS:
        print(f"[fit] {cfg}", flush=True)
        prefix = dict(key=cfg, mode="total")
        fits[f"{cfg}_B1"] = dict(kind="B1", gain=1., **prefix)
        fits[f"{cfg}_B2"] = dict(kind="B2", gain=baselines.fit_b2_scalar_gain(val, cfg), **prefix)
        if cfg not in ("E0", "E1"):
            for hops in (1, 2):
                p = propagation(val, graph, cfg, hops)
                fit = baselines.fit_b3_gains(val, cfg, p)
                fits[f"{cfg}_B3_P{hops}"] = dict(kind="B3", hops=hops, **prefix, **fit)
                if cfg == "E3" and hops == 2:
                    fit = baselines.fit_b3_gains(val, cfg, p, "g2plus")
                    fits["E3_B3_G2"] = dict(kind="B3", hops=hops, key=cfg, mode="g2plus", **fit)
            add_ridge(cfg, True)
        if not cfg.startswith("E5_"):
            add_ridge(cfg, False)
            add_mlp(f"{cfg}_N1_Base", cfg)
        if cfg in ("E2", "E4"):
            add_mlp(f"{cfg}_N1_Diff", cfg, .25)
    add_mlp("E3_N3_G2", "E3", mode="g2plus")
    for quadratic in (False, True):
        add_ridge("E4_P1", quadratic)
    add_mlp("E4_N3_P1", "E4_P1", .25)
    return fits


def fit_info(fit):
    hidden = {"versions", "ridge", "mu", "sd", "weights", "state_dict"}

    def describe(d):
        return {k: v for k, v in d.items() if k not in hidden}

    info = describe(fit)
    if "versions" in fit:
        info["seeds"] = [describe(v) for v in fit["versions"]]
        info["selected_seed"] = SEEDS[fit["selected"]]
    if "ridge" in fit:
        info.update(describe(fit["ridge"]))
    return info


def evaluate_split(train, d, graph, meta, peaks, fits, device, run):
    split, families = meta["split"], meta["world_families"]
    print(f"[eval] {split}", flush=True)
    scores, predictions = {}, {}
    for name, pred in baselines.fit_eval_b0(train, d).items():
        scores[name] = evaluate_predictions(pred, d, families, peaks["total"])
        predictions[name] = pred
    for name, fit in fits.items():
        key, mode = fit["key"], fit["mode"]
        h0 = d[f"feat_{key}"][:, :3].astype(np.float64)
        seeds = {}
        if fit["kind"] == "MLP":
            for i, ck in enumerate(fit["versions"]):
                image, t = models.predict_n1_model(ck, d, key, device)
                predictions[f"{name}_{ck['seed']}_unit"] = t
                seed_scores = evaluate_predictions(image, d, families, peaks[mode], mode)
                seeds[ck["seed"]] = {k: seed_scores[k] for k in
                                      ("psnr_db", "world_mse_mean", "per_world_mse", "delta_error")}
                if i == fit["selected"]:
                    unit = t
        elif fit["kind"] == "B4":
            _, unit = baselines.predict_b4_ridge(fit["ridge"], d, key)
        elif fit["kind"] == "B3":
            p = propagation(d, graph, key, fit["hops"])
            unit = fit["h0_scale"] * h0 + fit["prop_scale"] * p
        else:
            unit = fit["gain"] * h0
        pred = baselines.aggregate_per_light_to_query(unit, d["l_intensity"], d["l_q_row_idx"], len(d["q_pos"]))
        score = evaluate_predictions(pred, d, families, peaks[mode], mode)
        if mode == "total":
            score["paired"] = paired_leakage(d, unit)
        if seeds:
            score["seeds"] = seeds
        scores[name] = score
        predictions[name] = pred
        predictions[name + "_unit"] = unit
    np.savez(run / f"{split}_predictions.npz", **predictions)
    return scores


def freeze_controls(val, fits):
    """One set of controls for both ID and OOD. Never substitute the test winner."""
    eligible = [n for n, f in fits.items() if f["kind"] != "MLP" and n.startswith(("E4_", "E5_"))]

    def best(names):
        return min(names, key=lambda n: (val[n]["world_mse_mean"], n), default=None)

    e4 = [n for n in eligible if n.startswith("E4_")]
    return {
        "physical": best([n for n in e4 if fits[n]["kind"] != "B4"]),
        "e4": best(e4),
        "e4_leak_safe": best([n for n in e4 if val[n]["paired"]["pass"]]),
        "budget_scan": best(eligible),
        "b4_32": best([n for n in e4 if n.startswith("E4_B4_")]),
        "b4_35": best([n for n in e4 if n.startswith("E4_P1_B4_")]),
        "b3_same_graph": "E4_B3_P1",
    }


def comparisons(scores, controls, families):
    result = {}
    for candidate in CANDIDATES:
        m = scores[candidate]
        pairs = {}
        for control in sorted(set(controls.values()) - {None}):
            b = scores[control]
            diff = paired_comparison(b, m, families)
            diff["all_seeds"] = {
                s: paired_bootstrap_gain_db(b["per_world_mse"], v["per_world_mse"])
                for s, v in m["seeds"].items()
            }
            pairs[control] = diff
        result[candidate] = pairs
    return result


def offline_gates(result):
    """Development screens only. Neither equal time nor blind generalization follows."""
    verdict = {}
    for name in CANDIDATES:
        gates = {}
        for split in DIAGNOSTICS:
            score = result["scores"][split][name]
            c = result["comparisons"][split][name][result["controls"]["e4"]]
            gain = c["gain"]
            gates[split] = {
                "gain": gain["valid"] and (gain["point_db"] >= 2. and gain["ci_lo_db"] > 0.
                                          if split == "test_id" else gain["point_db"] >= 0.),
                "delta": c["delta_error_rel"]["point"] is not None and c["delta_error_rel"]["point"] <= .05,
                "worst10": c["worst10_rel"]["point"] is not None and c["worst10_rel"]["point"] <= .05,
                "closure": score["paired"]["pass"],
            }
        verdict[name] = gates
    return verdict


def run_all(args):
    if not __debug__:
        raise RuntimeError("World and radiometric assertions are mandatory. Run without python -O.")
    started = time.monotonic()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    root = Path(args.work_dir)
    print(f"[M5.5] device={device} work_dir={root}")
    run_observation_unit_tests(device)
    metas, reserve = prepare_inputs(args, device)
    audit = run_input_sufficiency_audit(root / "val_data.npz", device)
    if not all(v["PASS"] for k, v in audit.items() if not k.startswith("check4")):
        raise RuntimeError(f"Insufficient inputs: {audit}")
    if args.data_only:
        return 0

    # Per-run directory: never mix new observations with older weights/predictions.
    run = Path(tempfile.mkdtemp(prefix="run_", dir=root))
    print(f"[artifacts] {run}", flush=True)
    train, train_graph = inputs(root, metas["train"])
    del train_graph
    val, graph = inputs(root, metas["val"])
    peaks = {}
    for mode, key in (("total", "q_Gtot"), ("g2plus", "q_G2p")):
        dev = np.concatenate([.5 * (d[key + "_A"].astype(np.float64) + d[key + "_B"]) for d in (train, val)])
        peaks[mode] = float(np.percentile(dev, 99.5))
    fits = fit_ladder(train, val, graph, args, device, run)
    val_scores = evaluate_split(train, val, graph, metas["val"], peaks, fits, device, run)
    controls = freeze_controls(val_scores, fits)
    result = dict(schema=3, args=vars(args), peaks=peaks, metas=metas, reserve=reserve, inputs=audit,
                  controls=controls, fits={k: fit_info(v) for k, v in fits.items()},
                  environment=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                                   cuda=torch.version.cuda, device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu"),
                  sources={p.name: file_digest(p) for p in Path(__file__).parent.glob("*.py")
                           if not p.name.startswith("test_")})
    write_json(run / "frozen_selection.json", result)
    print(f"[frozen on val] {controls}", flush=True)

    checkpoints = {}
    for short, name in (("N1", "E4_N1_Diff"), ("N3", "E4_N3_P1")):
        f = fits[name]
        checkpoints[short] = f["versions"][f["selected"]]
    result["e6"] = run_e6(checkpoints, device, args.anchors, args.neighbors)
    result["scores"], result["comparisons"] = {"val": val_scores}, {}
    n2_data = []
    for split in DIAGNOSTICS:
        d, graph = inputs(root, metas[split])
        scores = evaluate_split(train, d, graph, metas[split], peaks, fits, device, run)
        result["scores"][split] = scores
        result["comparisons"][split] = comparisons(scores, controls, metas[split]["world_families"])
        n2_data.append({k: v for k, v in d.items() if k.startswith("n2_")})
    result["n2"] = models.run_n2_visibility_ablation(train, val, *n2_data, device, artifact_dir=run)
    result["gates"] = offline_gates(result)
    result["decision"] = "RESEARCH_ONLY" if result["e6"]["pass"] else "INVARIANT_FAILED"
    result["wall_sec"] = time.monotonic() - started
    result["artifacts"] = {p.name: file_digest(p) for p in run.glob("*.npz")}
    write_json(run / "results.json", result)
    report = Path(args.report_out) if args.report_out else run / "report.md"
    write_report(result, report)
    print(f"[done] {result['decision']}, {result['wall_sec']:.1f}s, {report}")
    return 0 if result["e6"]["pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", default=str(Path(tempfile.gettempdir()) / "mnr_gi_m55" / "full"))
    ap.add_argument("--report-out", help="Defaults to the unique run directory under --work-dir")
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--n-val", type=int, default=64)
    ap.add_argument("--n-test-id", type=int, default=64)
    ap.add_argument("--n-test-ood", type=int, default=65)
    ap.add_argument("--n-queries", type=int, default=64)
    ap.add_argument("--train-spp", type=int, default=128)
    ap.add_argument("--eval-spp", type=int, default=512)
    ap.add_argument("--anchors", type=int, default=128)
    ap.add_argument("--neighbors", type=int, default=16, help="0 = dense diagnostic")
    ap.add_argument("--mlp-steps", type=int, default=8000)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if (not 0 <= args.neighbors <= args.anchors or
            min(args.n_train, args.n_val, args.n_test_id, args.n_test_ood, args.n_queries,
                args.anchors, args.train_spp, args.eval_spp, args.mlp_steps) < 1):
        ap.error("counts and budgets must be positive; expected 0 <= neighbors <= anchors")
    return run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
