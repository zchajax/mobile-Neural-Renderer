# DynamicGI_Lab M7-A: Zero-Conserving Anchor GNN (`E4_N3_GNN`) Development Report

**Decision**: `RESEARCH_ONLY` (development diagnostic splits only; sealed `holdout_id` and `holdout_ood` remain untouched).

All candidate architectures were frozen strictly on `val` before evaluating `test_id` or `test_ood`. Each neural candidate is trained across 3 independent seeds `(11, 53, 112)` and scored strictly as ONE single `val`-selected seed (no ensembling). Promotion gating evaluates strictly on the single `val`-selected winner (`E4_N3_GNN_3h`).

## 1. Scope, Added Runtime-Legal Inputs & Equal-Cost Boundary

- Environment: Python 3.12.6, NumPy 2.5.5, PyTorch 2.6.0+cu124 (CUDA 12.4, `NVIDIA GeForce RTX 4080 SUPER`).
- Frozen M5.5 dataset root: `C:\Users\CHACEZ~1\AppData\Local\Temp\mnr_gi_m55\direct` (read-only; `train=256`, `val=64`, `test_id=64`, `test_ood=65` worlds; fixed peak `0.715292`; wall time `1642.4 s`).
- **Added runtime-legal observables beyond M5.5 `E4_P1` (`35-dim`)**:
  - `l_D_unit`: exact per-light unit-white direct irradiance already computed by `LabDirectPass` (strictly `0.0` in geometrically sealed rooms; ablated via `E4_N3_GNN_2h_NoDir` with `use_direct=False` and equal-input Ridge controls `E4_P2_D_B4_Quad`, `E4_P3_D_B4_Quad`, `E4_P3_D_ALB_B4_Quad`).
  - `q_albedo` (G-Buffer surface albedo) and `b3` anchor geometry (`anchor_pos`, `anchor_normal`, `anchor_albedo`, `neighbor`, `mass`, `vis_proxy`) already resident in `LabTransportPass` (`labIn`/`labWork`).
  - Multi-hop graph propagation (`2-hop` for `E4_N3_GNN_2h`, `3-hop` for `E4_N3_GNN_3h`) with zero extra visibility rays and zero oracle labels (`q_room_id`, `q_pair_state`, `q_is_zero_energy`, `vis_exact`, PT ground truth are strictly excluded from inference).
- **Compute cost boundary (no equal-cost claim yet)**: `E4_N3_GNN_2h` / `E4_N3_GNN_3h` cost `~100,880` / `~110,521` effective MACs/query/light (including light-independent edge MLP amortized across queries) vs M5.5 `E4_N3_P1`'s `6,528` MACs/query/light (`~15–17x` more compute; mobile GPU latency must be measured in M8 before any equal-cost claim).

## 2. Development Scores (`val` / `test_id` / `test_ood`)

Metrics use world-equal linear RGB MSE before log. `Leak P95` is the worst closed-region P95 across ID `64` regions (`4096/4096` pts) and OOD `52` regions (`2468/2468` pts); `Max` is global single-point worst leak.

| Method | Active Params | Val dB | ID dB | OOD dB | ID RelL2 % | ID Δ % | OOD Δ % | ID W10 dB | OOD W10 dB | ID Leak P95 (Max) | OOD Leak P95 (Max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E4_B3_P2` | 2 | 23.47 | **23.55** | **20.37** | 21.22 | 40.55 | 40.73 | 18.20 | 14.88 | 0.00% (0.00%) | 0.00% (0.00%) |
| `E4_P1_B4_Quad` | 1998 | 28.36 | **28.76** | **19.78** | 15.44 | 31.25 | 39.20 | 24.40 | 12.72 | 77.08% (216.28%) | 95.53% (106.99%) |
| `E4_P2_B4_Quad` | 2340 | 28.61 | **29.10** | **19.59** | 14.75 | 30.48 | 41.15 | 24.72 | 12.52 | 76.36% (203.71%) | 94.09% (95.93%) |
| `E4_P2_D_B4_Quad` | 2460 | 28.84 | **29.28** | **19.78** | 14.23 | 29.07 | 42.84 | 24.85 | 12.87 | 70.61% (142.65%) | 92.97% (104.03%) |
| `E4_P3_D_B4_Quad` | 2838 | 28.90 | **29.36** | **19.76** | 14.15 | 28.86 | 43.28 | 25.04 | 12.83 | 72.37% (138.87%) | 99.61% (115.87%) |
| `E4_P3_D_ALB_B4_Quad` | 3243 | 28.91 | **29.37** | **19.57** | 14.21 | 28.67 | 44.44 | 25.08 | 12.66 | 71.03% (146.66%) | 77.98% (94.57%) |
| `E4_N3_P1_M55` | 6659 | 29.49 | **30.00** | **21.30** | 13.12 | 26.86 | 35.65 | 26.04 | 14.60 | 17.88% (42.27%) | 30.76% (63.84%) |
| `E4_N3_GNN_2h_NoDir` | 27408 | 28.02 | **28.50** | **23.36** | 11.87 | 26.77 | 37.26 | 21.07 | 18.10 | 0.00% (0.00%) | 0.00% (0.00%) |
| `E4_N3_GNN_2h` | 29356 | 30.28 | **30.90** | **23.13** | 10.53 | 23.70 | 38.52 | 24.90 | 17.82 | 0.00% (0.00%) | 0.00% (0.00%) |
| `E4_N3_GNN_3h` | 35313 | 30.43 | **30.96** | **23.22** | 10.40 | 23.14 | 37.98 | 24.82 | 18.80 | 0.00% (0.00%) | 0.00% (0.00%) |

## 3. Paired World-Bootstrap Comparisons (3,000 draws, single `val`-selected seed)

| Candidate | Control | ID Gain dB [95% CI] | OOD Gain dB [95% CI] | ID Δ rel | OOD Δ rel | ID W10 rel | OOD W10 rel |
|---|---|---:|---:|---:|---:|---:|---:|
| `E4_N3_GNN_2h_NoDir` | `E4_B3_P2` | +4.95 [+3.67, +6.71] | +2.99 [+2.15, +3.77] | -34.0% | -8.5% | -48.4% | -52.4% |
| `E4_N3_GNN_2h_NoDir` | `E4_P1_B4_Quad` | -0.26 [-2.03, +1.85] | +3.58 [+2.39, +4.51] | -14.3% | -4.9% | +115.1% | -71.0% |
| `E4_N3_GNN_2h_NoDir` | `E4_P2_B4_Quad` | -0.60 [-2.47, +1.56] | +3.77 [+2.57, +4.67] | -12.2% | -9.4% | +131.8% | -72.3% |
| `E4_N3_GNN_2h_NoDir` | `E4_P2_D_B4_Quad` | -0.78 [-2.64, +1.41] | +3.57 [+2.47, +4.45] | -7.9% | -13.0% | +139.0% | -70.0% |
| `E4_N3_GNN_2h_NoDir` | `E4_P3_D_B4_Quad` | -0.86 [-2.75, +1.36] | +3.60 [+2.49, +4.46] | -7.3% | -13.9% | +149.2% | -70.2% |
| `E4_N3_GNN_2h_NoDir` | `E4_P3_D_ALB_B4_Quad` | -0.87 [-2.78, +1.37] | +3.79 [+2.70, +4.65] | -6.7% | -16.1% | +151.6% | -71.4% |
| `E4_N3_GNN_2h_NoDir` | `E4_N3_P1_M55` | -1.50 [-3.48, +0.79] | +2.05 [+0.98, +2.92] | -0.3% | +4.5% | +214.1% | -55.3% |
| `E4_N3_GNN_2h` | `E4_B3_P2` | +7.34 [+6.43, +8.30] | +2.77 [+2.04, +3.42] | -41.6% | -5.4% | -78.6% | -49.2% |
| `E4_N3_GNN_2h` | `E4_P1_B4_Quad` | +2.13 [+0.83, +3.29] | +3.35 [+2.33, +4.07] | -24.2% | -1.7% | -11.0% | -69.1% |
| `E4_N3_GNN_2h` | `E4_P2_B4_Quad` | +1.80 [+0.40, +2.99] | +3.54 [+2.50, +4.26] | -22.3% | -6.4% | -4.1% | -70.5% |
| `E4_N3_GNN_2h` | `E4_P2_D_B4_Quad` | +1.61 [+0.22, +2.79] | +3.35 [+2.39, +4.02] | -18.5% | -10.1% | -1.1% | -68.0% |
| `E4_N3_GNN_2h` | `E4_P3_D_B4_Quad` | +1.53 [+0.11, +2.74] | +3.37 [+2.42, +4.05] | -17.9% | -11.0% | +3.1% | -68.2% |
| `E4_N3_GNN_2h` | `E4_P3_D_ALB_B4_Quad` | +1.53 [+0.09, +2.74] | +3.56 [+2.62, +4.23] | -17.4% | -13.3% | +4.1% | -69.5% |
| `E4_N3_GNN_2h` | `E4_N3_P1_M55` | +0.90 [-0.60, +2.11] | +1.83 [+0.95, +2.41] | -11.8% | +8.0% | +30.0% | -52.3% |
| `E4_N3_GNN_3h` | `E4_B3_P2` | +7.40 [+6.47, +8.39] | +2.85 [+1.97, +3.55] | -42.9% | -6.8% | -78.2% | -59.5% |
| `E4_N3_GNN_3h` | `E4_P1_B4_Quad` | +2.19 [+0.88, +3.38] | +3.44 [+2.07, +4.45] | -25.9% | -3.1% | -9.3% | -75.3% |
| `E4_N3_GNN_3h` | `E4_P2_B4_Quad` | +1.86 [+0.46, +3.07] | +3.63 [+2.23, +4.63] | -24.1% | -7.7% | -2.2% | -76.5% |
| `E4_N3_GNN_3h` | `E4_P2_D_B4_Quad` | +1.67 [+0.27, +2.88] | +3.43 [+2.12, +4.39] | -20.4% | -11.3% | +0.8% | -74.4% |
| `E4_N3_GNN_3h` | `E4_P3_D_B4_Quad` | +1.59 [+0.15, +2.83] | +3.46 [+2.16, +4.40] | -19.8% | -12.3% | +5.1% | -74.7% |
| `E4_N3_GNN_3h` | `E4_P3_D_ALB_B4_Quad` | +1.59 [+0.13, +2.84] | +3.65 [+2.39, +4.59] | -19.3% | -14.5% | +6.2% | -75.7% |
| `E4_N3_GNN_3h` | `E4_N3_P1_M55` | +0.96 [-0.54, +2.22] | +1.91 [+0.71, +2.81] | -13.8% | +6.5% | +32.5% | -61.9% |

## 4. Promotion Gate Verification (Strict `val`-Selected Winner & Equal-Input Audit)

Offline dev gates: ID `>= +2.0 dB` (CI low `> 0`), OOD `>= 0.0 dB`, `Δ` and `W10` regression `<= +5%`, and 100% closed-region coverage with every region P95 `< 1%`. Strict promotion requires **`E4_N3_GNN_3h`** (selected solely on `val`) to pass against **both** frozen M5.5 `E4_P1_B4_Quad` and equal-input `E4_P3_D_ALB_B4_Quad`.

- **`E4_N3_GNN_2h_NoDir` vs `E4_P1_B4_Quad`**: `PARTIAL` | ID={'gain': False, 'delta': True, 'worst10': False, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_2h_NoDir` vs `E4_P2_D_B4_Quad`**: `PARTIAL` | ID={'gain': False, 'delta': True, 'worst10': False, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_2h_NoDir` vs `E4_P3_D_ALB_B4_Quad`**: `PARTIAL` | ID={'gain': False, 'delta': True, 'worst10': False, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_2h_NoDir` vs `E4_B3_P2`**: `PASS` | ID={'gain': True, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_2h` vs `E4_P1_B4_Quad`**: `PASS` | ID={'gain': True, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_2h` vs `E4_P2_D_B4_Quad`**: `PARTIAL` | ID={'gain': False, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_2h` vs `E4_P3_D_ALB_B4_Quad`**: `PARTIAL` | ID={'gain': False, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_2h` vs `E4_B3_P2`**: `PASS` | ID={'gain': True, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_3h` (val winner) vs `E4_P1_B4_Quad`**: `PASS` | ID={'gain': True, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_3h` (val winner) vs `E4_P2_D_B4_Quad`**: `PARTIAL` | ID={'gain': False, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_3h` (val winner) vs `E4_P3_D_ALB_B4_Quad`**: `PARTIAL` | ID={'gain': False, 'delta': True, 'worst10': False, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}
- **`E4_N3_GNN_3h` (val winner) vs `E4_B3_P2`**: `PASS` | ID={'gain': True, 'delta': True, 'worst10': True, 'closure': True} | OOD={'gain': True, 'delta': True, 'worst10': True, 'closure': True}

## 5. OOD Per-Family Breakdown (PSNR dB) & Known Regressions

| OOD Family | `E4_B3_P2` | `E4_P1_B4_Quad` | `E4_P3_D_ALB_B4_Quad` | `E4_N3_P1_M55` | `E4_N3_GNN_2h_NoDir` | `E4_N3_GNN_2h` | `E4_N3_GNN_3h` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ood_clerestory_window` | 39.02 | 38.37 | 37.34 | 38.98 | 38.37 | 40.48 | 41.21 |
| `ood_doorless_courtyard` | 29.82 | 27.51 | 26.90 | 27.96 | 22.32 | 23.16 | 21.91 |
| `ood_double_aperture` | 24.34 | 27.45 | 26.48 | 28.34 | 31.83 | 28.52 | 29.93 |
| `ood_l_corridor` | 15.86 | 13.78 | 13.64 | 15.52 | 19.12 | 18.61 | 19.57 |
| `ood_pillar_colonnade` | 18.20 | 21.54 | 21.21 | 22.36 | 23.80 | 23.74 | 22.79 |

> **Transparent OOD Diagnostic**: `E4_N3_GNN_3h` yields large gains on `ood_l_corridor` (`19.57` vs `13.78` dB) and cuts OOD worst-decile MSE by `> 65%`, **but exhibits a notable regression on `ood_doorless_courtyard`** (`21.91` vs `27.51` dB `E4_P1_B4_Quad` / `29.82` dB `E4_B3_P2`) due to over-prediction under unseen low-enclosure open-sky geometry. Do not tune on `test_ood`; address via training-world open-sky diversity or enclosure regularization if needed before holdout.

## 6. E6 Physical Invariance & Seed Stability

- **`E4_N3_GNN_2h_NoDir`** (selected seed `53`, active params=`27,408`, MACs/1-light=`6,332,672`, eff MACs/query=`98,948`): seed 11: val=28.01/ID=28.46/OOD=24.49 dB (step=6400), seed 53: val=28.02/ID=28.50/OOD=23.36 dB (step=8000), seed 112: val=27.95/ID=28.41/OOD=24.27 dB (step=6000)
  - E6 pass=`True` (atol=`1e-06`), max_abs=`5.59e-08`, off=`0.0`, empty=`0.0`, direct_trans=`4.44e-16`, door_direct=`0.0`, closed_interior_max=`0.0`, door_delta=`0.04853`, yaw_rot_diag=`2.96e-02`.
- **`E4_N3_GNN_2h`** (selected seed `53`, active params=`29,356`, MACs/1-light=`6,456,320`, eff MACs/query=`100,880`): seed 11: val=30.25/ID=30.83/OOD=24.17 dB (step=7600), seed 53: val=30.28/ID=30.90/OOD=23.13 dB (step=8000), seed 112: val=30.21/ID=30.90/OOD=23.94 dB (step=7600)
  - E6 pass=`True` (atol=`1e-06`), max_abs=`8.94e-08`, off=`0.0`, empty=`0.0`, direct_trans=`4.44e-16`, door_direct=`0.0`, closed_interior_max=`0.0`, door_delta=`0.05464`, yaw_rot_diag=`2.62e-02`.
- **`E4_N3_GNN_3h`** (selected seed `11`, active params=`35,313`, MACs/1-light=`7,073,344`, eff MACs/query=`110,521`): seed 11: val=30.43/ID=30.96/OOD=23.22 dB (step=7600), seed 53: val=30.25/ID=30.88/OOD=23.48 dB (step=4800), seed 112: val=30.36/ID=30.92/OOD=22.62 dB (step=8000)
  - E6 pass=`True` (atol=`1e-06`), max_abs=`8.94e-08`, off=`0.0`, empty=`0.0`, direct_trans=`4.44e-16`, door_direct=`0.0`, closed_interior_max=`0.0`, door_delta=`0.05998`, yaw_rot_diag=`2.45e-02`.

## 7. R5 ModelBundle C++ Self-Test Bridge

- Exported `E4_N3_GNN_3h` ONNX bundle: `C:\Users\CHACEZ~1\AppData\Local\Temp\mnr_gi_m7a_run_r2_20261230\model_bundle\manifest.json` (SHA-256 `2616da7eb94f03bd8a24ba81d207e5f8791eb5cc1601e850220071510c16b0c0`, golden `max_abs_err <= 1e-05`).
