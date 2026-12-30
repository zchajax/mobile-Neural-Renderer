# Mobile Neural Renderer (MNR) — Engineering & Audit Rules

## 1. Mandatory Independent Two-Track Red-Team Audit
Every substantial change (RHI, RenderGraph, HLSL shaders, GI/NTC algorithms, binary formats, or Android/iOS build scripts) **must** pass an independent Red-Team subagent audit following [docs/REDTEAM_AUDIT_PLAYBOOK.md](docs/REDTEAM_AUDIT_PLAYBOOK.md) before committing:
- **Never modify tracked repository files** during the audit (`git status` must stay identical); isolate all probe outputs and fault-injection runs under `%TEMP%`.
- **Track A (Static Contract & Cross-Backend)**: Inspect full `git diff` and new files for Vulkan 1.1 & Metal 2.4 parity (barriers, render-pass compatibility, resource lifetimes/ARC, failure-path state invalidation, mobile `<= 128 B` push constants, `<= 16` fragment samplers, FP16/NaN guards).
- **Track B (Active Non-Mutating Probing)**: Verify compiled SPIR-V/MSL reflection & capabilities, run Debug Vulkan Validation on new/edge scenarios, execute at least one fault-injection / negative-control test (corrupted/missing assets, `0x0`/odd sizes, zero-energy baseline, invalid CLI args), and run targeted numerical/seam/parity **and smooth dynamic-motion temporal stability** probes (consecutive animated frames: monotonicity / reverse-sign flash + temporal second-difference jerk, never relying solely on frozen-frame static flicker or single-frame step tests) when geometry, shaders, or GI/neural math changed.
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
