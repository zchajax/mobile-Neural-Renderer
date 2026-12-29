# Mobile Neural Renderer (MNR)

Cross-platform **mobile graphics & neural rendering testbed** designed for prototyping Neural GI, Neural Texture Compression (NTC), and NPU-offloaded rendering passes before porting to Unreal Engine 5 (RDG / NNE) or Unity.

- **Graphics RHI**: Backend-agnostic `rhi::IRhiDevice` / `ICommandList` with native **Vulkan 1.1** (Windows / Android) and native **Metal 2.4** (iOS, Tier-2 Argument Buffers, zero MoltenVK).
- **Single-Source HLSL**: All shaders live in `shaders_hlsl/` (`DXC` -> SPIR-V 1.1 -> `SPIRV-Cross` -> MSL 2.4) with automatic FP32/FP16 permutations and a build-time capability, reflection & ABI validation gate (`python/validate_shaders.py`).
- **Mobile PBR RenderGraph**: Reversed-Z G-Buffer, D16 PCF Shadows, Half/Full-Res GTAO, Resolution-Decoupled Neural GI, Split-Sum IBL, Forward Translucency, Bloom, and Composite (ACES/Neutral/Reinhard, A/B Split, 4x Loupe, Error Heatmap).
- **Heterogeneous Neural Offload**: Pluggable `INeuralRuntime` (Android NNAPI + `AHardwareBuffer` Zero-Copy, Qualcomm QNN HTP, MediaTek NeuroPilot, iOS CoreML + `IOSurface`, Windows ONNX Runtime DirectML/CPU, and universal GPU Compute FP16/FP32 fallback) with structured `MNR_EXEC_TRACE` telemetry.
- **Mobile NTC Lab (`TextureCompressionLab`)**: Unified `.mntc` multi-tier assets (`High` / `Medium` / `Low` / `Mixed`) running across `NTC-Streaming`, `NTC-Transcode` (online GPU `ETC2/EAC` or `BC1/BC5` with `--tex-budget` zero-residual VRAM), and zero-cache `NTC-Inline` (`64w` / `Fast32`).

---

## Quick Start

### 1. Windows Desktop (MSVC + Vulkan)

**Prerequisites**: Visual Studio 2019/2022 (C++ Desktop workload) and a Vulkan 1.1+ GPU driver.

```powershell
# 1. Clone and build (auto-bootstraps portable CMake, DXC & SPIRV-Cross into .tools/)
git clone https://github.com/zchajax/mobile-Neural-Renderer.git
cd mobile-Neural-Renderer
.\scripts\build_windows.ps1 -Config Release
# Optional: pass -WithDirectML to also fetch ONNX Runtime + DirectML for PC neural preview

# 2. Launch interactive viewport (default assets & GI/upscaler weights are included in repo)
.\build\windows\Release\MobileNeuralRenderer.exe

# 3. Built-in research scenes
.\build\windows\Release\MobileNeuralRenderer.exe --scene sponza --gi neural --tod-hour 17.4 --gi-backend gpu
.\build\windows\Release\MobileNeuralRenderer.exe --scene cornell --gi neural --gi-split
```

**Viewport Controls (UE5-style)**: Right/Left drag to look, `WASD` + `QE` to fly (`Shift` fast, Right-drag + Wheel speed), `Alt + Left/Right` orbit/zoom, Middle-drag pan, `F` reset camera, `1-5` switch scenes, `V` A/B split, `Z` 4x loupe, `H` toggle UI, `ESC` quit.

### 2. Python Regression Suite, Training & NTC Lab Assets

```powershell
# Create Python environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r python\requirements.txt

# Run automated visual, flicker, parity & 4K GPU budget regression
.\.venv\Scripts\python.exe python\verify_renderer.py --full

# Optional: fetch CC0 PBR textures & train Mobile NTC assets (~300 MB, ignored by git)
.\scripts\setup_tools.ps1 -WithAstcenc
.\.venv\Scripts\python.exe python\fetch_ntc_assets.py
.\.venv\Scripts\python.exe python\train_ntc.py --all-tiers

# Run TexLab after generating NTC assets
.\build\windows\Release\MobileNeuralRenderer.exe --scene texlab --scale 1.0 --tex-mode ntc_transcode --tex-budget --tex-split
.\build\windows\Release\MobileNeuralRenderer.exe --scene texlab --scale 1.0 --tex-mode ntc_inline --ntc-inline-fast --tex-budget

# Optional: re-train Neural GI models from exported UV2 layout
.\.venv\Scripts\python.exe python\train_neural_gi.py --scene all --pools 24 --spp 512 --epochs 120
```

### 3. Android (`arm64-v8a` — Snapdragon / Dimensity)

**Prerequisites**: Android SDK + NDK installed at `%LOCALAPPDATA%\Android\Sdk`.

```powershell
# 1. Fetch isolated JDK 17 + Gradle 7.6.4 into .tools/ (never modifies global JAVA_HOME)
.\scripts\setup_tools.ps1 -WithAndroidTools

# 2. Build Release APK (omit -NoLaunch to install & stream MNR_PERF logs via ADB)
.\scripts\build_and_run_android.ps1 -Config Release -NoLaunch

# Optional: launch TexLab directly via Intent extras
adb shell am start -S -n com.mnr.renderer/android.app.NativeActivity `
  --es scene texlab --es tex_mode ntc_transcode --es ntc_tier medium --es ntc_backend npu --es tex_budget 1
```

Benchmark logs from MediaTek Dimensity 9400 live in [docs/benchmarks/wave2_ntc_d9400.md](docs/benchmarks/wave2_ntc_d9400.md).

### 4. iOS (Native Metal 2.4 + CoreML, iOS 15+ / A11+)

**Prerequisites on macOS**: Xcode 15+, `cmake`, `dxc`, and `spirv-cross` (e.g. via Homebrew or Vulkan SDK).

```bash
./scripts/build_ios.sh
# Open build/ios/MNRiOSApp.xcodeproj in Xcode, set your Team ID, and deploy.
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `src/rhi/` | Cross-platform RHI (`IRhiDevice`, `ICommandList`, `ResourcePool<T>`, `VulkanRhi`, `MetalRhi`) |
| `src/passes/` | RenderGraph passes (`GBufferPbrPass`, `GtaoPass`, `NeuralGiPass`, `IblPass`, `CompositePass`, etc.) |
| `src/neural/` | `INeuralRuntime` backends (NNAPI, QNN, CoreML, DirectML), `NeuralJobScheduler`, `NtcDecoder` |
| `shaders_hlsl/` | Single-source HLSL shaders (`common/rhi_compat.hlsli`, `common/scene_common.hlsli`) |
| `python/` | Build-time `validate_shaders.py`, `verify_renderer.py`, PyTorch GI/NTC training & eval scripts |
| `scripts/` | `setup_tools.ps1`, `build_windows.ps1`, `build_and_run_android.ps1`, `build_ios.sh` |
| `assets/weights/` | Pre-trained default GI & upscaler weights (`.mnrw` / `.onnx`, tracked in git) |
| `docs/` | [ARCHITECTURE.md](docs/ARCHITECTURE.md) and mobile hardware benchmark records |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for pipeline details, NPU offload contracts, and UE5 RDG/NNE porting notes.
