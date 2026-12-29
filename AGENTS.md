# Mobile Neural Renderer (MNR) — Engineering & Audit Rules

## 1. Mandatory Independent Red-Team Audit
Every substantial change (RHI, RenderGraph, HLSL shaders, neural binary formats, or Android/iOS build scripts) **must** pass an independent read-only Red-Team subagent audit before committing:
- Inspect `git diff` and new files strictly read-only.
- Audit Vulkan 1.1 & Metal 2.4 parity (barriers, render-pass compatibility, resource lifetimes/ARC, semaphore/fence balance, mobile `<= 128 B` push constants, `<= 16` fragment samplers, FP16/NaN guards).
- Fix all P0/P1 findings and re-verify before commit.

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
