"""Text export for the reproducible GI research checkpoint, not a mobile benchmark."""

from math import log10
from pathlib import Path


def _n(x, scale=1., digits=2):
    return "—" if x is None else f"{x * scale:.{digits}f}"


def _ci(g):
    return f"{_n(g['point_db'])} [{_n(g['ci_lo_db'])}, {_n(g['ci_hi_db'])}]"


def render_report(r):
    args, env, ctrl, scores = (r[k] for k in ("args", "environment", "controls", "scores"))
    primary = ctrl["e4"]
    splits = ("test_id", "test_ood")
    msg = [
        "# DynamicGI_Lab M4–M5.5: sparse transport and neural selection",
        "",
        f"**{r['decision']}**. The original M5 `STOP_KEEP_TRADITIONAL` claim assumed equal cost "
        "and selected different competitors on the tests. It is superseded, not a historical control. "
        "Sampling, proxies, layout exclusion and query support changed. Do not subtract the old scores.",
        "",
        "These are development results on previously inspected families. No mobile equal-cost measurement, "
        "blind score, reconstruction, static flicker or display-frame t90 is supplied by this experiment. "
        "A passing offline check alone cannot select a runtime solver.",
        "",
        "## Reproduction and isolation",
        "",
        "`python -m python.gi_lab.run_experiments "
        + " ".join(f"--{k.replace('_', '-')} {args[k]}" for k in (
            "n_train", "n_val", "n_test_id", "n_test_ood", "n_queries", "train_spp",
            "eval_spp", "anchors", "neighbors", "mlp_steps"))
        + (" --cpu" if args["cpu"] else "") + " --report-out docs/benchmarks/gi_m4m5_selection_report.md`",
        "",
        f"Python {env['python']}, NumPy {env['numpy']}, Torch {env['torch']}, {env['device']}. "
        "Default outputs are under `%TEMP%/mnr_gi_m55/full/`: split contracts and NPZ checksums, "
        "`reserve.json` and a fresh `run_*/` containing `frozen_selection.json`, weights, normalization, "
        "per-light predictions, full-precision CIs and `results.json`. The CLI never scores the reserves.",
        "",
        "Across splits: distinct seeds, PT streams and orientation-independent shells; reject a same-family "
        "shell if every recorded dimension is within 10 cm of a previous split. "
        "Reserved world-state SHA-256 (geometry and lighting only; 64 worlds each):",
    ]
    for name, reserve in r["reserve"].items():
        msg.append(f"- `{name}`: `{reserve['sha256']}`")
    msg += [
        "",
        "## Inputs",
        "",
        "Four paired poses per world. Stratified local evaluation points have disjoint buckets and "
        "valid-pool area weights. Propagation anchors use only current exposed faces including exterior surfaces. "
        "The anchor pilot estimates m². Each sink gathers from anchors, never from other evaluation queries. "
        "Geometry scoring still costs (A+Q)×A; visibility and messages use (A+Q)×D strata with replacement "
        "(D=0 means dense). Cap row sums at 0.96 for stability; this is not a reciprocal radiosity solve.",
        "",
        "The 32×16×32 grid stores 64-bit candidate masks. Test quantized, expanded OBBs after the broad phase. "
        "Only the convex endpoint owner is skipped on an outward ray. Requires runtime proxy poses; not a "
        "measured cost for general meshes. Miss is conditional on blocked rays, false and endpoint on visible "
        "rays. Lost is a fraction of visible representative potential, not total GI. Disconnected refers to "
        "receiver rows, not final black pixels.",
        "",
        "| Split | Worlds | Queries | PT spp A+B / bounces | A/B σ % | 12→16 % | Proxy acc % | Miss % | False % | Endpoint % | Lost % | Disconnected % | Proxy-only count | Cap % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in r["metas"].items():
        p = m["proxy_standalone"]
        msg.append(f"| {name} | {m['n_worlds']} | {m['total_queries']} | {2*m['spp_per_batch']} / "
                   f"{m['bounces']} | {m['ab_noise_sigma_rel_pct']} | {_n(m['conv_12_to_16_pct'], digits=3)} | "
                   f"{p['accuracy_pct']} | {p['missed_block_rate_pct']} | {p['false_block_rate_pct']} | "
                   f"{p['endpoint_false_pct_of_visible']:.2f} | {p['lost_visible_energy_pct']:.2f} | "
                   f"{p['receiver_disconnect_pct']:.2f} | {p['proxy_only_disconnects']} | {p['row_cap_pct']:.2f} |")
    a, e = r["inputs"], r["e6"]
    b = a["check2_thin_baffle_visibility"]
    nn = a["check4_nn_feature_collision"]
    msg += [
        "",
        f"Input checks: off-screen door with D=0: {a['check1_offscreen_Cout']['PASS']}; 8 cm baffle with "
        f"fixed floor VPLs: K=0 Δ={b['H0_diff_K0_no_vis']:.2g}, proxy visibility "
        f"{b['vis_rate_out_proxy']}→{b['vis_rate_in_proxy']}; equal-Y color Δ(R−G)="
        f"{a['check3_equiluminant_chroma']['R_minus_G_shift']:.6f}. Nearest-neighbor collision RMS ratio "
        f"{_n(nn['collision_ratio_rms'], 100)}% on val (closest decile including ties: "
        f"{nn['n_close_rows_including_ties']}/{nn['n_evaluated']} rows, diagnostic).",
        "",
        "## Development scores",
        "",
        "E0 16/16, E1 144/0, E2 144/16 and E3 144/144 are analytical diagnostics (VPLs/checks, exact "
        "segments when checked). E4 144/16 uses the proxy; E5 changes K only, **not** equal time. "
        "B1 = raw H0; B2 = scalar H0; B3 = nonnegative validation gains on H0 and P; B4 = ridge on "
        "32 features or 35 with the same raw P1 as N3. P1/P2 denote one/two propagation steps. "
        "N1 Diff and N3 P1 add a 0.25 paired loss. G2 rows target only higher bounces.",
        "",
        f"Linear train+val P99.5 peaks: total {r['peaks']['total']:.6f}, G2+ {r['peaks']['g2plus']:.6f}. "
        "World-equal MSE before log. Each group below is ID / OOD. Leak = worst regional P95 as % of "
        "open mean PT luminance on the same points, exterior lamp only. Missing coverage blocks promotion. "
        "No paired score for B0 or pure G2+. Δ is same-local-point change error, W10 is worst-decile PSNR.",
        "",
        "| Method | Val dB | dB | Area dB | RelL2 % | Δ % | W10 dB | Worst leak % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, val in scores["val"].items():
        values = [scores[s][name] for s in splits]
        fields = [" / ".join(_n(v[k], scale) for v in values) for k, scale in (
            ("psnr_db", 1), ("psnr_area_db", 1), ("rel_l2_mean", 100), ("delta_error", 100),
            ("worst10_psnr_db", 1))]
        fields.append(" / ".join(_n(v.get("paired", {}).get("worst_p95_pct")) for v in values))
        msg.append(f"| `{name}` | {_n(val['psnr_db'])} | " + " | ".join(fields) + " |")
    msg += ["", "## Frozen comparisons", "",
            "Selected on validation MSE before scoring ID or OOD: "
            + "; ".join(f"{k} = `{v}`" for k, v in ctrl.items()) + ".",
            "", "Gain dB [paired world bootstrap 95% interval, 3,000 draws], one val-selected seed, "
            "no ensembles. Signed noise-corrected differences and all individual seeds are in `results.json`.",
            "", "| Candidate | Control | ID | OOD |", "|---|---|---:|---:|"]
    for name in r["gates"]:
        for control in r["comparisons"]["test_id"][name]:
            cells = [_ci(r["comparisons"][s][name][control]["gain"]) for s in splits]
            msg.append(f"| `{name}` | `{control}` | " + " | ".join(cells) + " |")
    msg += ["", "### Local failures and promotion checks", "",
            f"Against `{primary}`: ID ≥2 dB with lower CI >0, OOD gain ≥0; Δ error and worst-decile "
            "MSE ≤5% worse; every closed-region P95 <1% with complete coverage. Alternative path still "
            "requires measured ≥20% end-to-end saving within 0.2 dB. Both require flicker ≤5% worse and "
            "t90 ≤2 display frames. Visible wall leaks are a veto even if the P95 passes.", ""]
    for name, gates in r["gates"].items():
        failures = [s + "/" + k for s in splits for k, passed in gates[s].items() if not passed]
        msg.append(f"- `{name}` failed offline checks: {', '.join(failures) or 'none'}.")
    for split in splits:
        msg += ["", f"**{split}**"]
        for name in dict.fromkeys(("E4_B3_P1", "E4_B3_P2", ctrl["b4_35"], *r["gates"])):
            leak = scores[split][name]["paired"]
            c, w = leak["coverage"], leak["worst_region"]
            worst = f"{w['world_seed']}/S{w['closed_state']}/L{w['light_id']}/room{w['room_id']}" if w else "—"
            msg.append(f"- `{name}`: {c['n_scored_points']}/{c['n_expected_points']} points, "
                       f"{c['n_scored_regions']}/{leak['n_regions']} regions. Worst P95: {worst}, "
                       f"{_n(leak['worst_p95_pct'])}%; global point max {_n(leak['max_pct'])}%.")
    msg += ["", "### Topology and strata (dB)", ""]
    for s, field in (("test_ood", "families_mse"), ("test_id", "buckets_mse"), ("test_ood", "buckets_mse")):
        for group in scores[s][primary][field]:
            parts = []
            for name in ("E4_B3_P1", ctrl["b4_35"], "E4_N1_Diff", "E4_N3_P1"):
                mse = scores[s][name][field][group]
                parts.append(f"{name} " + (_n(10*log10(r["peaks"]["total"]**2/mse)) if mse else "—"))
            msg.append(f"- {s} `{group}`: " + ", ".join(parts) + ".")
    msg += ["", "## Training record and controls", "",
            "AdamW, batch 512, lr 0.001, cosine to 0.0001, check every 400 steps, patience 6. "
            "Shown: seed: best/actual steps (ID/OOD dB). Checkpoints include the train mean/std "
            "(floor 1e−4). A failed seed stays in the record even if it did not win validation.", ""]
    for name, fit in r["fits"].items():
        if "seeds" in fit:
            def entry(c):
                seed = c["seed"]
                pair = []
                for split in splits:
                    by_seed = scores[split][name]["seeds"]
                    v = by_seed[seed] if seed in by_seed else by_seed[str(seed)]
                    pair.append(_n(v["psnr_db"]))
                return f"{seed}: {c['best_step']}/{c['steps_run']} ({'/'.join(pair)})"

            steps = ", ".join(map(entry, fit["seeds"]))
            msg.append(f"- `{name}` ({fit['seeds'][0]['macs_per_query_light']} MAC/point/light): {steps}; "
                       f"selected {fit['selected_seed']}.")
    n2 = r["n2"]
    if not n2.get("skipped"):
        msg += ["", f"N2 visibility only: {n2['steps_run']} updates, seed {n2['seed']}, "
                f"{n2['macs_per_query_light_N144']} MAC/query/light at 144 pairs, not an end-to-end G1 score. "
                "Energy-weighted visibility MAE / predicted visibility on truly blocked segments, "
                "on subsampled facing pairs (first ≤32 worlds per split; lower is better for both):"]
        for s in splits:
            msg.append(f"- {s}: " + ", ".join(f"{k} {v['ew_mae']:.4f}/{v['ew_leak_on_blocked']:.4f}"
                                              for k, v in n2.get(s, {}).items()))
    msg += ["", f"E6: pass = {e['pass']}. Reacquired observations and P1 for two lamps, changes to energy, "
            "order, view/state IDs, world translation, off and door controls. This is not a camera sequence."]
    if "cluster_ablation" in e:
        c = e["cluster_ablation"]
        msg.append(f"- FP32 representative changes: {c['fp32_reps_changed']}/{c['clusters']} for geometric "
                   f"medoids vs {c['flux_fp32_reps_changed']} for within-cluster flux ranking.")
        for name in ("N1", "N3"):
            msg.append(f"- {name}: max absolute drift {max(e[name]['max_abs'].values()):.3g}, "
                       f"off {e[name]['max_abs']['off']:.3g}, door response {e[name]['door_delta']:.4g}.")
    return "\n".join(msg) + "\n"


def write_report(result, report: Path):
    report.parent.mkdir(parents=True, exist_ok=True)
    pending = report.with_suffix(report.suffix + ".tmp")
    pending.write_text(render_report(result), encoding="utf-8")
    pending.replace(report)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Re-render one saved run without training or re-selection.")
    parser.add_argument("results", type=Path)
    parser.add_argument("--report-out", type=Path, required=True)
    args = parser.parse_args()
    write_report(json.loads(args.results.read_text(encoding="utf-8")), args.report_out)
