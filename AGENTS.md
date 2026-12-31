# Mobile Neural Renderer (MNR) — Engineering & Audit Rules

## 1. Mandatory Independent Two-Track Red-Team Audit
Every substantial change (RHI, RenderGraph, HLSL shaders, GI/NTC algorithms, binary formats, or Android/iOS build scripts) **must** pass an independent Red-Team subagent audit following [docs/REDTEAM_AUDIT_PLAYBOOK.md](docs/REDTEAM_AUDIT_PLAYBOOK.md) before committing:
- **Never modify tracked repository files** during the audit (`git status` must stay identical); isolate all probe outputs and fault-injection runs under `%TEMP%`.
- **Track A (Static Contract & Cross-Backend)**: Inspect full `git diff` and new files for Vulkan 1.1 & Metal 2.4 parity (barriers, render-pass compatibility, resource lifetimes/ARC, failure-path state invalidation, mobile `<= 128 B` push constants, `<= 16` fragment samplers, FP16/NaN guards). For any new shader/geometric formula, explicitly check the **4-Point Singularity Checklist**: (1) near-zero denominator / sign-flip under `±1e-5 m` depth-unprojection jitter (`v.a -> 0±`), (2) flush coplanar non-owner neighbor geometry, (3) hard `if/continue` cutoff steps lacking $C^0$ blending, and (4) low-res (`0.50x`) grid phase & sparse edge-recovery triggers.
- **Track B (Active Non-Mutating Probing)**: Verify compiled SPIR-V/MSL reflection & capabilities, run Debug Vulkan Validation on new/edge scenarios, execute at least one fault-injection / negative-control test (corrupted/missing assets, `0x0`/odd sizes, zero-energy baseline, invalid CLI args), and when geometry, shaders, or GI/neural math changed, run **all four** stability/quality probes:
  1. **Smooth dynamic-motion temporal stability**: consecutive animated frames (monotonicity / reverse-sign flash + temporal second-difference jerk, never relying solely on frozen-frame static flicker or single-frame step tests).
  2. **Moving Free-Cam temporal stability (world-point tracking)**: sweep small continuous camera steps (`0.2°–0.5°` yaw/pitch + translation) across interactive default scale (`0.50x`) and `1.00x`, tracking fixed 3D world points to catch depth-jitter sign-flips invisible under a fixed camera, plus offline `±1e-5 m` perturbation Lipschitz checks.
  3. **Local spatial continuity & coplanar-seam scan (never rely on global PSNR alone)**: measure per-surface interior spatial gradients/outliers and cross-seam `max_dG` between adjacent coplanar `objId`s, **plus direct visual inspection of `GI Only` screenshots** at `0.50x` interactive default across key surfaces (ceiling, wall seams, floor thresholds, rotated panels, intermediate frames).
  4. **Per-stage GPU timing & queue budget**: compare per-stage GI timings (`Reconstruct`, `Composite`, `EdgeRecover`) and `uEdgeQueue` utilization at 1080p & 4K (and live mobile when unlocked) so hot-loop changes do not regress mobile throttled budgets.
- Every finding must cite an **Evidence Tier** (`[Runtime-Reproduced]`, `[Offline-Recomputed]`, or `[Static-Code-Path]`). Fix all P0/P1 (and actionable P2) findings, rebuild, and re-verify before commit. Verdict must be explicit `SHIP` or `FIX_REQUIRED`.

## 2. Build & Verification Gates
1. **Windows Release + Debug** (runs build-time `python/validate_shaders.py` gate automatically):
   ```powershell
   .\scripts\build_windows.ps1 -Config Release
   .\scripts\build_windows.ps1 -Config Debug
   ```
2. **Shader Gate**: `SPV == MSL` parity with `CAP_FAILS=0 SPV_VAL_FAILS=0 REFLECT_FAILS=0 MSL_ABI_ISSUES=0 WORKGROUP_MISMATCHES=0`.
3. **Full Visual, Flicker, Parity & 4K Budget Suite**:
   ```powershell
   .\.venv\Scripts\python.exe python\verify_renderer.py --full
   ```
4. **Android `arm64-v8a` APK** (and live ADB smoke test when a device is attached):
   ```powershell
   .\scripts\build_and_run_android.ps1 -Config Release -NoLaunch
   ```

## 3. Repository Hygiene
- Do not commit `build/`, `.tools/`, `.venv/`, or generated `assets/ntc_lab/` binaries (use `scripts/setup_tools.ps1` and `python/fetch_ntc_assets.py` for reproducibility).
- Never mutate system-global `JAVA_HOME` / `ANDROID_HOME`; keep portable tools isolated under `.tools/`.
- Do not auto-commit or push without explicit user confirmation.
