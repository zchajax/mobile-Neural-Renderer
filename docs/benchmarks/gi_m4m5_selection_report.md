# DynamicGI_Lab M4–M5.5: sparse transport and neural selection

**RESEARCH_ONLY**. The original M5 `STOP_KEEP_TRADITIONAL` claim assumed equal cost and selected different competitors on the tests. It is superseded, not a historical control. Sampling, proxies, layout exclusion and query support changed. Do not subtract the old scores.

These are development results on previously inspected families. No mobile equal-cost measurement, blind score, reconstruction, static flicker or display-frame t90 is supplied by this experiment. A passing offline check alone cannot select a runtime solver.

## Reproduction and isolation

`python -m python.gi_lab.run_experiments --n-train 256 --n-val 64 --n-test-id 64 --n-test-ood 65 --n-queries 64 --train-spp 128 --eval-spp 512 --anchors 128 --neighbors 16 --mlp-steps 8000 --report-out docs/benchmarks/gi_m4m5_selection_report.md`

Python 3.12.6, NumPy 2.5.5, Torch 2.6.0+cu124, NVIDIA GeForce RTX 4080 SUPER. Default outputs are under `%TEMP%/mnr_gi_m55/full/`: split contracts and NPZ checksums, `reserve.json` and a fresh `run_*/` containing `frozen_selection.json`, weights, normalization, per-light predictions, full-precision CIs and `results.json`. The CLI never scores the reserves.

Across splits: distinct seeds, PT streams and orientation-independent shells; reject a same-family shell if every recorded dimension is within 10 cm of a previous split. Reserved world-state SHA-256 (geometry and lighting only; 64 worlds each):
- `holdout_id`: `f32114247fb2fe560addc31eb465cd1fb6269254a9a920858823441faeeaa236`
- `holdout_ood`: `51c27c11cc45c0ff7c534c95c3ddd2556e702979857669804b62969938499d0d`

## Inputs

Four paired poses per world. Stratified local evaluation points have disjoint buckets and valid-pool area weights. Propagation anchors use only current exposed faces including exterior surfaces. The anchor pilot estimates m². Each sink gathers from anchors, never from other evaluation queries. Geometry scoring still costs (A+Q)×A; visibility and messages use (A+Q)×D strata with replacement (D=0 means dense). Cap row sums at 0.96 for stability; this is not a reciprocal radiosity solve.

The 32×16×32 grid stores 64-bit candidate masks. Test quantized, expanded OBBs after the broad phase. Only the convex endpoint owner is skipped on an outward ray. Requires runtime proxy poses; not a measured cost for general meshes. Miss is conditional on blocked rays, false and endpoint on visible rays. Lost is a fraction of visible representative potential, not total GI. Disconnected refers to receiver rows, not final black pixels.

| Split | Worlds | Queries | PT spp A+B / bounces | A/B σ % | 12→16 % | Proxy acc % | Miss % | False % | Endpoint % | Lost % | Disconnected % | Proxy-only count | Cap % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 256 | 65536 | 256 / 12 | 4.737 | — | 97.95 | 0.0 | 3.65 | 2.00 | 2.49 | 0.42 | 274 | 15.17 |
| val | 64 | 16384 | 1024 / 16 | 2.535 | 0.027 | 97.71 | 0.0 | 4.17 | 2.30 | 2.82 | 0.54 | 87 | 15.30 |
| test_id | 64 | 16384 | 1024 / 16 | 2.423 | 0.043 | 97.96 | 0.0 | 3.58 | 1.96 | 2.37 | 0.40 | 66 | 16.53 |
| test_ood | 65 | 16640 | 1024 / 16 | 2.667 | 0.037 | 98.67 | 0.0 | 2.76 | 0.70 | 1.19 | 0.33 | 37 | 12.80 |

Input checks: off-screen door with D=0: True; 8 cm baffle with fixed floor VPLs: K=0 Δ=0, proxy visibility 1.0→0.0; equal-Y color Δ(R−G)=0.009998. Nearest-neighbor collision RMS ratio 2.95% on val (closest decile including ties: 512/3000 rows, diagnostic).

## Development scores

E0 16/16, E1 144/0, E2 144/16 and E3 144/144 are analytical diagnostics (VPLs/checks, exact segments when checked). E4 144/16 uses the proxy; E5 changes K only, **not** equal time. B1 = raw H0; B2 = scalar H0; B3 = nonnegative validation gains on H0 and P; B4 = ridge on 32 features or 35 with the same raw P1 as N3. P1/P2 denote one/two propagation steps. N1 Diff and N3 P1 add a 0.25 paired loss. G2 rows target only higher bounces.

Linear train+val P99.5 peaks: total 0.715292, G2+ 0.361176. World-equal MSE before log. Each group below is ID / OOD. Leak = worst regional P95 as % of open mean PT luminance on the same points, exterior lamp only. Missing coverage blocks promotion. No paired score for B0 or pure G2+. Δ is same-local-point change error, W10 is worst-decile PSNR.

| Method | Val dB | dB | Area dB | RelL2 % | Δ % | W10 dB | Worst leak % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_Zero` | 9.14 | 8.81 / 6.26 | 8.83 / 6.23 | 100.00 / 100.00 | 100.00 / 100.00 | 4.72 / 0.19 | — / — |
| `B0_Const` | 12.74 | 12.59 / 7.63 | 12.63 / 7.59 | 165.48 / 300.57 | 100.00 / 100.00 | 8.79 / 2.04 | — / — |
| `B0_ScreenOnly` | 14.21 | 14.59 / 9.49 | 14.86 / 9.82 | 128.24 / 253.52 | 88.17 / 113.17 | 10.78 / 4.64 | — / — |
| `E0_B1` | 14.14 | 13.77 / 10.88 | 13.75 / 10.95 | 60.81 / 63.07 | 73.77 / 71.83 | 9.48 / 4.70 | 0.00 / 0.00 |
| `E0_B2` | 18.09 | 17.80 / 14.67 | 17.91 / 15.04 | 50.97 / 63.08 | 103.96 / 87.60 | 13.65 / 8.97 | 0.00 / 0.00 |
| `E0_B4_Linear` | 22.06 | 22.16 / 15.38 | 22.45 / 15.70 | 34.14 / 57.65 | 62.52 / 73.08 | 17.91 / 8.84 | 58.85 / 85.67 |
| `E0_N1_Base` | 25.01 | 25.09 / 16.46 | 25.40 / 16.71 | 20.23 / 42.40 | 37.39 / 54.63 | 20.57 / 9.73 | 63.40 / 315.29 |
| `E1_B1` | 15.46 | 14.79 / 12.03 | 14.80 / 12.09 | 51.72 / 56.71 | 55.47 / 54.61 | 10.41 / 5.64 | 269.15 / 325.96 |
| `E1_B2` | 21.33 | 21.00 / 18.00 | 20.62 / 18.27 | 38.96 / 63.11 | 45.20 / 48.75 | 16.71 / 12.00 | 471.45 / 570.97 |
| `E1_B4_Linear` | 22.52 | 22.71 / 18.32 | 22.69 / 18.63 | 31.69 / 54.38 | 44.58 / 57.11 | 18.40 / 12.61 | 259.68 / 406.86 |
| `E1_N1_Base` | 27.85 | 27.99 / 18.65 | 28.60 / 18.69 | 15.29 / 38.29 | 29.77 / 45.71 | 23.15 / 12.05 | 57.23 / 202.43 |
| `E2_B1` | 14.56 | 14.05 / 11.66 | 14.09 / 11.81 | 56.12 / 53.39 | 53.78 / 53.76 | 9.76 / 5.48 | 0.00 / 0.00 |
| `E2_B2` | 21.66 | 21.36 / 17.98 | 21.67 / 18.37 | 31.76 / 42.63 | 53.55 / 54.98 | 16.93 / 12.50 | 0.00 / 0.00 |
| `E2_B3_P1` | 24.70 | 24.72 / 20.43 | 24.92 / 21.33 | 20.85 / 31.65 | 37.98 / 40.00 | 20.30 / 14.71 | 0.00 / 0.00 |
| `E2_B3_P2` | 25.04 | 25.12 / 20.61 | 25.35 / 21.62 | 19.19 / 30.97 | 36.05 / 39.17 | 20.74 / 14.92 | 0.00 / 0.00 |
| `E2_B4_Quad` | 28.40 | 28.87 / 18.59 | 29.26 / 18.88 | 15.37 / 36.00 | 30.54 / 46.57 | 24.60 / 11.92 | 41.54 / 84.30 |
| `E2_B4_Linear` | 25.68 | 26.12 / 19.90 | 26.67 / 20.44 | 21.45 / 41.53 | 40.37 / 48.34 | 21.54 / 14.00 | 66.27 / 252.98 |
| `E2_N1_Base` | 29.01 | 29.57 / 20.00 | 30.08 / 20.27 | 13.95 / 31.86 | 27.60 / 36.87 | 25.47 / 13.15 | 35.91 / 70.54 |
| `E2_N1_Diff` | 28.96 | 29.60 / 20.27 | 30.10 / 20.53 | 13.50 / 29.73 | 26.84 / 35.44 | 25.53 / 13.46 | 25.77 / 29.60 |
| `E3_B1` | 14.75 | 14.18 / 11.79 | 14.16 / 11.87 | 54.82 / 51.00 | 51.71 / 51.15 | 9.89 / 5.51 | 0.00 / 0.00 |
| `E3_B2` | 22.36 | 21.93 / 18.47 | 22.05 / 18.66 | 29.57 / 39.63 | 47.93 / 50.60 | 17.43 / 12.72 | 0.00 / 0.00 |
| `E3_B3_P1` | 25.24 | 25.10 / 20.85 | 25.17 / 21.51 | 19.52 / 28.79 | 35.39 / 36.63 | 20.69 / 14.83 | 0.00 / 0.00 |
| `E3_B3_P2` | 25.56 | 25.55 / 21.03 | 25.63 / 21.81 | 17.79 / 28.16 | 33.38 / 35.91 | 21.20 / 15.06 | 0.00 / 0.00 |
| `E3_B3_G2` | 22.92 | 22.40 / 18.17 | 22.39 / 18.82 | 24.04 / 42.91 | 52.37 / 58.90 | 17.70 / 12.14 | — / — |
| `E3_B4_Quad` | 28.60 | 29.44 / 19.06 | 29.65 / 19.47 | 14.35 / 37.43 | 27.61 / 46.65 | 25.13 / 12.28 | 33.91 / 87.40 |
| `E3_B4_Linear` | 26.50 | 26.77 / 20.16 | 27.11 / 20.60 | 19.10 / 39.33 | 35.21 / 44.82 | 21.98 / 13.99 | 43.23 / 264.55 |
| `E3_N1_Base` | 29.85 | 30.33 / 19.70 | 30.73 / 19.95 | 12.53 / 30.72 | 24.66 / 35.99 | 26.32 / 12.75 | 27.99 / 66.51 |
| `E4_B1` | 14.37 | 13.89 / 11.61 | 13.95 / 11.77 | 57.13 / 54.87 | 55.42 / 55.04 | 9.55 / 5.46 | 0.00 / 0.00 |
| `E4_B2` | 20.89 | 20.67 / 17.80 | 21.09 / 18.22 | 32.98 / 44.49 | 56.37 / 57.31 | 15.77 / 12.46 | 0.00 / 0.00 |
| `E4_B3_P1` | 23.23 | 23.28 / 20.17 | 23.69 / 21.14 | 22.76 / 33.40 | 42.39 / 41.61 | 17.96 / 14.65 | 0.00 / 0.00 |
| `E4_B3_P2` | 23.47 | 23.55 / 20.37 | 23.99 / 21.45 | 21.22 / 32.70 | 40.55 / 40.73 | 18.20 / 14.88 | 0.00 / 0.00 |
| `E4_B4_Quad` | 27.72 | 28.24 / 18.49 | 28.59 / 18.68 | 16.34 / 37.08 | 32.34 / 46.93 | 23.81 / 11.79 | 85.34 / 101.91 |
| `E4_B4_Linear` | 24.99 | 25.41 / 19.93 | 26.00 / 20.42 | 22.15 / 43.48 | 40.97 / 49.93 | 20.17 / 14.07 | 103.26 / 297.44 |
| `E4_N1_Base` | 28.78 | 29.29 / 20.01 | 29.72 / 20.27 | 14.04 / 31.30 | 28.62 / 36.84 | 25.37 / 13.26 | 27.43 / 27.63 |
| `E4_N1_Diff` | 28.82 | 29.38 / 19.75 | 29.68 / 19.99 | 14.01 / 30.83 | 27.24 / 37.02 | 25.41 / 12.85 | 32.62 / 38.45 |
| `E5_K24_B1` | 14.45 | 13.93 / 11.65 | 13.98 / 11.80 | 56.35 / 54.57 | 54.23 / 54.59 | 9.59 / 5.46 | 0.00 / 0.00 |
| `E5_K24_B2` | 21.15 | 20.90 / 17.98 | 21.27 / 18.37 | 31.67 / 43.42 | 53.34 / 54.95 | 15.96 / 12.53 | 0.00 / 0.00 |
| `E5_K24_B3_P1` | 23.40 | 23.44 / 20.24 | 23.83 / 21.23 | 21.43 / 32.96 | 39.61 / 40.93 | 18.06 / 14.69 | 0.00 / 0.00 |
| `E5_K24_B3_P2` | 23.63 | 23.72 / 20.44 | 24.14 / 21.55 | 19.91 / 32.25 | 37.93 / 40.01 | 18.30 / 14.94 | 0.00 / 0.00 |
| `E5_K24_B4_Quad` | 27.98 | 28.56 / 18.41 | 28.89 / 18.55 | 15.38 / 36.13 | 30.28 / 45.92 | 24.12 / 11.60 | 77.61 / 109.71 |
| `E5_K32_B1` | 14.46 | 13.96 / 11.67 | 13.99 / 11.81 | 56.19 / 53.72 | 53.63 / 53.73 | 9.58 / 5.47 | 0.00 / 0.00 |
| `E5_K32_B2` | 21.33 | 21.05 / 18.13 | 21.39 / 18.46 | 31.15 / 42.40 | 52.34 / 53.48 | 16.03 / 12.58 | 0.00 / 0.00 |
| `E5_K32_B3_P1` | 23.50 | 23.53 / 20.42 | 23.89 / 21.34 | 21.00 / 31.94 | 38.66 / 39.85 | 18.06 / 14.74 | 0.00 / 0.00 |
| `E5_K32_B3_P2` | 23.72 | 23.81 / 20.64 | 24.21 / 21.67 | 19.58 / 31.22 | 37.07 / 38.95 | 18.30 / 14.99 | 0.00 / 0.00 |
| `E5_K32_B4_Quad` | 28.12 | 28.71 / 18.41 | 29.06 / 18.54 | 15.31 / 37.91 | 30.04 / 48.58 | 24.17 / 11.79 | 70.83 / 126.54 |
| `E5_K48_B1` | 14.49 | 13.96 / 11.69 | 13.98 / 11.81 | 56.06 / 53.37 | 53.52 / 53.50 | 9.60 / 5.47 | 0.00 / 0.00 |
| `E5_K48_B2` | 21.43 | 21.10 / 18.22 | 21.41 / 18.49 | 31.11 / 41.48 | 51.51 / 52.63 | 16.10 / 12.64 | 0.00 / 0.00 |
| `E5_K48_B3_P1` | 23.60 | 23.56 / 20.49 | 23.90 / 21.35 | 20.84 / 31.49 | 38.39 / 39.40 | 18.06 / 14.81 | 0.00 / 0.00 |
| `E5_K48_B3_P2` | 23.82 | 23.85 / 20.70 | 24.22 / 21.69 | 19.44 / 30.79 | 36.86 / 38.54 | 18.31 / 15.07 | 0.00 / 0.00 |
| `E5_K48_B4_Quad` | 27.95 | 28.76 / 18.67 | 29.06 / 18.90 | 15.19 / 36.70 | 29.63 / 46.45 | 24.25 / 11.97 | 63.04 / 104.97 |
| `E3_N3_G2` | 27.45 | 27.89 / 17.29 | 28.21 / 17.52 | 16.88 / 77.84 | 33.52 / 66.40 | 23.51 / 10.23 | — / — |
| `E4_P1_B4_Linear` | 26.06 | 26.34 / 22.23 | 26.88 / 23.00 | 18.55 / 32.31 | 36.12 / 38.39 | 20.93 / 16.65 | 99.93 / 314.31 |
| `E4_P1_B4_Quad` | 28.36 | 28.76 / 19.78 | 29.11 / 19.94 | 15.44 / 30.91 | 31.25 / 39.20 | 24.40 / 12.72 | 77.08 / 95.53 |
| `E4_N3_P1` | 29.49 | 30.00 / 21.30 | 30.42 / 21.61 | 13.12 / 28.66 | 26.86 / 35.65 | 26.04 / 14.60 | 17.88 / 30.76 |

## Frozen comparisons

Selected on validation MSE before scoring ID or OOD: physical = `E4_B3_P2`; e4 = `E4_P1_B4_Quad`; e4_leak_safe = `E4_B3_P2`; budget_scan = `E4_P1_B4_Quad`; b4_32 = `E4_B4_Quad`; b4_35 = `E4_P1_B4_Quad`; b3_same_graph = `E4_B3_P1`.

Gain dB [paired world bootstrap 95% interval, 3,000 draws], one val-selected seed, no ensembles. Signed noise-corrected differences and all individual seeds are in `results.json`.

| Candidate | Control | ID | OOD |
|---|---|---:|---:|
| `E4_N1_Base` | `E4_B3_P1` | 6.01 [5.23, 6.83] | -0.16 [-0.86, 0.78] |
| `E4_N1_Base` | `E4_B3_P2` | 5.74 [4.94, 6.57] | -0.36 [-1.07, 0.60] |
| `E4_N1_Base` | `E4_B4_Quad` | 1.05 [0.71, 1.39] | 1.52 [1.17, 1.93] |
| `E4_N1_Base` | `E4_P1_B4_Quad` | 0.53 [0.15, 0.91] | 0.23 [-0.21, 0.67] |
| `E4_N1_Diff` | `E4_B3_P1` | 6.10 [5.32, 6.90] | -0.41 [-1.17, 0.65] |
| `E4_N1_Diff` | `E4_B3_P2` | 5.82 [5.03, 6.64] | -0.61 [-1.38, 0.47] |
| `E4_N1_Diff` | `E4_B4_Quad` | 1.13 [0.81, 1.46] | 1.27 [0.98, 1.62] |
| `E4_N1_Diff` | `E4_P1_B4_Quad` | 0.61 [0.26, 0.98] | -0.02 [-0.49, 0.45] |
| `E4_N3_P1` | `E4_B3_P1` | 6.72 [5.99, 7.46] | 1.13 [0.46, 1.99] |
| `E4_N3_P1` | `E4_B3_P2` | 6.45 [5.69, 7.21] | 0.94 [0.26, 1.80] |
| `E4_N3_P1` | `E4_B4_Quad` | 1.75 [1.45, 2.07] | 2.81 [2.41, 3.23] |
| `E4_N3_P1` | `E4_P1_B4_Quad` | 1.24 [0.91, 1.57] | 1.52 [1.13, 1.88] |

### Local failures and promotion checks

Against `E4_P1_B4_Quad`: ID ≥2 dB with lower CI >0, OOD gain ≥0; Δ error and worst-decile MSE ≤5% worse; every closed-region P95 <1% with complete coverage. Alternative path still requires measured ≥20% end-to-end saving within 0.2 dB. Both require flicker ≤5% worse and t90 ≤2 display frames. Visible wall leaks are a veto even if the P95 passes.

- `E4_N1_Base` failed offline checks: test_id/gain, test_id/closure, test_ood/closure.
- `E4_N1_Diff` failed offline checks: test_id/gain, test_id/closure, test_ood/gain, test_ood/closure.
- `E4_N3_P1` failed offline checks: test_id/gain, test_id/closure, test_ood/closure.

**test_id**
- `E4_B3_P1`: 4096/4096 points, 64/64 regions. Worst P95: 30000/S3/L0/room1, 0.00%; global point max 0.00%.
- `E4_B3_P2`: 4096/4096 points, 64/64 regions. Worst P95: 30000/S3/L0/room1, 0.00%; global point max 0.00%.
- `E4_P1_B4_Quad`: 4096/4096 points, 64/64 regions. Worst P95: 30054/S3/L0/room1, 77.08%; global point max 216.28%.
- `E4_N1_Base`: 4096/4096 points, 64/64 regions. Worst P95: 30029/S3/L0/room1, 27.43%; global point max 73.98%.
- `E4_N1_Diff`: 4096/4096 points, 64/64 regions. Worst P95: 30024/S3/L0/room1, 32.62%; global point max 76.10%.
- `E4_N3_P1`: 4096/4096 points, 64/64 regions. Worst P95: 30023/S3/L0/room1, 17.88%; global point max 42.27%.

**test_ood**
- `E4_B3_P1`: 2468/2468 points, 52/52 regions. Worst P95: 40038/S3/L0/room1, 0.00%; global point max 0.00%.
- `E4_B3_P2`: 2468/2468 points, 52/52 regions. Worst P95: 40038/S3/L0/room1, 0.00%; global point max 0.00%.
- `E4_P1_B4_Quad`: 2468/2468 points, 52/52 regions. Worst P95: 40020/S3/L0/room2, 95.53%; global point max 106.99%.
- `E4_N1_Base`: 2468/2468 points, 52/52 regions. Worst P95: 40033/S0/L0/room1, 27.63%; global point max 64.26%.
- `E4_N1_Diff`: 2468/2468 points, 52/52 regions. Worst P95: 40050/S3/L0/room2, 38.45%; global point max 48.51%.
- `E4_N3_P1`: 2468/2468 points, 52/52 regions. Worst P95: 40033/S0/L0/room1, 30.76%; global point max 63.84%.

### Topology and strata (dB)

- test_ood `ood_clerestory_window`: E4_B3_P1 38.74, E4_P1_B4_Quad 38.37, E4_N1_Diff 38.95, E4_N3_P1 38.98.
- test_ood `ood_doorless_courtyard`: E4_B3_P1 29.35, E4_P1_B4_Quad 27.51, E4_N1_Diff 26.23, E4_N3_P1 27.96.
- test_ood `ood_double_aperture`: E4_B3_P1 24.36, E4_P1_B4_Quad 27.45, E4_N1_Diff 28.89, E4_N3_P1 28.34.
- test_ood `ood_l_corridor`: E4_B3_P1 15.62, E4_P1_B4_Quad 13.78, E4_N1_Diff 13.70, E4_N3_P1 15.52.
- test_ood `ood_pillar_colonnade`: E4_B3_P1 18.03, E4_P1_B4_Quad 21.54, E4_N1_Diff 21.89, E4_N3_P1 22.36.
- test_id `normal`: E4_B3_P1 23.95, E4_P1_B4_Quad 29.38, E4_N1_Diff 29.86, E4_N3_P1 30.54.
- test_id `boundary`: E4_B3_P1 23.62, E4_P1_B4_Quad 28.78, E4_N1_Diff 29.42, E4_N3_P1 30.32.
- test_id `dark`: E4_B3_P1 21.35, E4_P1_B4_Quad 27.95, E4_N1_Diff 29.56, E4_N3_P1 29.97.
- test_id `dynamic`: E4_B3_P1 22.57, E4_P1_B4_Quad 27.28, E4_N1_Diff 27.50, E4_N3_P1 27.87.
- test_ood `normal`: E4_B3_P1 20.81, E4_P1_B4_Quad 25.63, E4_N1_Diff 25.34, E4_N3_P1 26.28.
- test_ood `boundary`: E4_B3_P1 21.53, E4_P1_B4_Quad 20.40, E4_N1_Diff 20.27, E4_N3_P1 21.92.
- test_ood `dark`: E4_B3_P1 20.18, E4_P1_B4_Quad 18.29, E4_N1_Diff 18.86, E4_N3_P1 20.46.
- test_ood `dynamic`: E4_B3_P1 14.55, E4_P1_B4_Quad 16.96, E4_N1_Diff 17.03, E4_N3_P1 17.56.

## Training record and controls

AdamW, batch 512, lr 0.001, cosine to 0.0001, check every 400 steps, patience 6. Shown: seed: best/actual steps (ID/OOD dB). Checkpoints include the train mean/std (floor 1e−4). A failed seed stays in the record even if it did not win validation.

- `E0_N1_Base` (6336 MAC/point/light): 11: 5600/8000 (25.09/16.46), 53: 5200/7600 (25.04/16.20), 112: 5600/8000 (25.12/16.26); selected 11.
- `E1_N1_Base` (6336 MAC/point/light): 11: 3600/6000 (27.82/19.31), 53: 7200/8000 (27.99/19.17), 112: 8000/8000 (27.99/18.65); selected 112.
- `E2_N1_Base` (6336 MAC/point/light): 11: 8000/8000 (29.58/19.92), 53: 7200/8000 (29.55/19.83), 112: 6800/8000 (29.57/20.00); selected 112.
- `E2_N1_Diff` (6336 MAC/point/light): 11: 6800/8000 (29.60/20.27), 53: 7600/8000 (29.47/19.77), 112: 5200/7600 (29.44/19.65); selected 11.
- `E3_N1_Base` (6336 MAC/point/light): 11: 8000/8000 (30.37/19.67), 53: 7200/8000 (30.33/19.70), 112: 6800/8000 (30.27/20.03); selected 53.
- `E4_N1_Base` (6336 MAC/point/light): 11: 8000/8000 (29.31/19.61), 53: 7200/8000 (29.29/20.01), 112: 8000/8000 (29.32/19.71); selected 53.
- `E4_N1_Diff` (6336 MAC/point/light): 11: 4400/6800 (29.38/19.75), 53: 7200/8000 (29.31/19.69), 112: 5600/8000 (29.27/19.51); selected 11.
- `E3_N3_G2` (6336 MAC/point/light): 11: 6400/8000 (27.80/17.78), 53: 7600/8000 (27.89/17.29), 112: 400/2800 (9.00/6.85); selected 53.
- `E4_N3_P1` (6528 MAC/point/light): 11: 7200/8000 (30.00/21.30), 53: 7200/8000 (29.94/20.68), 112: 7600/8000 (29.90/20.55); selected 11.

N2 visibility only: 2500 updates, seed 11, 198144 MAC/query/light at 144 pairs, not an end-to-end G1 score. Energy-weighted visibility MAE / predicted visibility on truly blocked segments, on subsampled facing pairs (first ≤32 worlds per split; lower is better for both):
- test_id: B2_cluster_rep_proxy 0.0741/0.1139, B2_knn_smooth_proxy 0.0978/0.1145, N2_VisNet 0.0664/0.2046
- test_ood: B2_cluster_rep_proxy 0.0722/0.1374, B2_knn_smooth_proxy 0.1032/0.1522, N2_VisNet 0.0665/0.2817

E6: pass = True. Reacquired observations and P1 for two lamps, changes to energy, order, view/state IDs, world translation, off and door controls. This is not a camera sequence.
- FP32 representative changes: 0/32 for geometric medoids vs 17 for within-cluster flux ranking.
- N1: max absolute drift 5.59e-08, off 0, door response 0.04792.
- N3: max absolute drift 1.12e-07, off 0, door response 0.05221.
