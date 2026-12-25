# Mobile Neural Renderer (MNR) — Engineering & Red-Team Audit Rules

## 1. Mandatory Independent Red-Team Adversarial Audit Gate
**Rule**: Every substantial change (multi-file feature, Vulkan RHI / barrier / descriptor / UBO change, GLSL shader change, neural binary format `.mnrw`/`.onnx` change, or Android/iOS platform/Gradle/CMake change) **MUST** pass an **independent, read-only Red-Team Adversarial Audit** via a fresh subagent **BEFORE** presenting as ready to ship or committing.

The Red-Team Auditor MUST:
1. Inspect the full `git diff HEAD` and all newly added files strictly read-only.
2. Audit Vulkan 1.1 mobile compliance (`maxPerStageDescriptorSamplers <= 16`, layout transitions, RAW/WAR/WAW barriers, std140 UBO alignment, FP16 precision/overflow/NaN guards, and descriptor cleanup).
3. Audit mobile platform safety (Android AGP 7.x `.cxx/Debug` & `.cxx/RelWithDebInfo` asset sync, NDK system library linking without stub `.so` bundling, non-blocking `ALooper_pollOnce` / `CADisplayLink` pacing, iOS static MoltenVK without `volk.c` symbol collisions).
4. Audit binary/serialization safety (`uint64_t` overflow bounds, `std::isfinite` validation on quantized headers, atomic file writes).
5. Run live adversarial headless CLI fuzz tests (odd resolutions, degenerate `0x0`, mixed mode/view/quality combinations) and verify **0 NaN / 0 Inf** in dumped PFM float buffers, cleaning up any temporary output directory afterward.
6. Return an explicit `SHIP` or `FIX_REQUIRED` verdict. Any `P0`/`P1` finding MUST be fixed, rebuilt, and re-verified to `SHIP`.

## 2. Mandatory Multi-Target Build & Regression Gates
Before finalizing any feature or fix:
- **Windows Release**: `.\.tools\cmake-3.30.5-windows-x86_64\bin\cmake.exe --build build/windows --config Release -j` (0 errors, 0 warnings).
- **Android `arm64-v8a`**: `.\.tools\cmake-3.30.5-windows-x86_64\bin\cmake.exe --build build/android-arm64 -j` and/or `.\scripts\build_and_run_android.ps1 -NoLaunch` (0 errors, 0 Gradle implicit-dep warnings).
- **PC Automated Visual, Flicker, Edge-Case & 4K GPU Budget Suite**:
  `.venv\Scripts\python.exe python\verify_renderer.py --full` — ALL gates must PASS.
- **Real-Device Mobile Verification (when connected via ADB)**:
  `.\scripts\build_and_run_android.ps1` to verify live rendering, touch UI, and `MNR_PERF` per-pass GPU timings on target hardware (e.g. MediaTek Dimensity 9400 / Qualcomm Snapdragon).

## 3. Workflow Constraints
- Do NOT auto-commit after edits unless the user explicitly asks to commit; let the user verify on PC / mobile hardware first.
- Keep all rendering and training algorithms general (never overfit algorithms to a single test scene).
- Keep the isolated Android toolchain in `.tools/` (`jdk-17`, `gradle-7.6.4`, `cmake-3.30.5`, `ninja`) and NEVER mutate system global `JAVA_HOME` / `ANDROID_HOME`.
