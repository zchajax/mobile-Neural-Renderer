# Mobile Neural Renderer (MNR)

面向**移动端游戏图形与神经渲染（Neural Rendering）研究**的跨平台 Vulkan 1.1 实验底座（Desktop Windows/Linux/macOS + Android Qualcomm/MediaTek + iOS MoltenVK）。

设计目标：**先把实验性渲染与神经渲染特性在轻量透明的底座上跑通、完成 PyTorch 训练与真机性能验证，再以最小摩擦移植进 Unreal Engine 5（RDG/NNE）或 Unity 真实游戏项目。**

---

## 核心特性

1. **跨主流平台统一 Vulkan 1.1 基线**
   - **Windows / Linux Desktop**：GLFW + ImGui 实时调试面板，支持 RenderDoc / NVIDIA Nsight 调试标记（`VK_EXT_debug_utils`）。
   - **Android（高通 Adreno + 联发科 Mali/Immortalis）**：`arm64-v8a` NativeActivity 工程，严格遵守移动端 128B Push Constant、16-Sampler 片元基线与无动态非一致纹理索引规则。
   - **iOS（Apple GPU via MoltenVK）**：自动启用 `VK_KHR_portability_enumeration` / `VK_KHR_portability_subset`，附带 `CAMetalLayer` / `CoreML ANE + IOSurface` 宿主与 Xcode CMake 工程。
2. **完整移动端 PBR 渲染管线 + 类 UE5 RDG Render Graph**
   - 内置 `ShadowMapPass (D16 PCF)`、`GBufferPbrPass`（Reversed-Z + 无抖动 Motion Vectors + UV2）、`GtaoPass`（支持半分辨率 LDS 联合双边上采样）、`NeuralGiPass`、`IblPass`（Split-Sum 镜面 IBL + 盒式反射探针）、`TranslucentPass`、`BloomPass` 与 `CompositePass`（ACES/Neutral/Reinhard、A/B 分屏、4× 同像素放大镜、误差热力图）。
   - 默认关闭神经超分（走标准硬件上采样，以尊重旗舰机原生 MetalFX / GSR / ASR），同时保留 `--mode upscale`（NSS）与 `--mode mlp` 供研究对比。
3. **NPU 神经执行底座 + 混合 UV2 Neural GI（`NeuralFeaturePass` + `NeuralGiPass`）**
   - **空间表示**：静态结构采用无串色 **UV2 Lightmap Atlas**（Sponza `3×256²` / Cornell `3×128²`，支持 FP16 或 `--gi-int8` 减半显存），动态物体回退至 **3D Tri-Plane Probe**（`3×64² FP16 = 96 KiB`），共用 32 通道对齐的 `32 → 64 → 64 → 64 → 3` Residual `Conv1x1` 解码器（约 `20.8 KiB` FP16 净参数）。
   - **分辨率解耦管线**：低分辨率网格推理（High `320w` / Medium `224w` / Low `160w`）→ `GridToTex`（含太阳+天空 R/B 联合 `todTrust` 校验与离散跳时版本号）→ 封顶 `≤ 960×540` 的 `2×2` L2 双边解析 + `4×4` LDS 共面簇稀疏补洞 → 全分辨率轻量上采样合成。
   - **多端异构运行时**：Android `NNAPI + AHardwareBuffer Zero-Copy`（天玑 NPU 890 已实测）、高通 `QNN HTP` / 联发科 `NeuroPilot` / iOS `CoreML ANE + IOSurface` 插件槽位、Windows `ONNX Runtime DirectML / CPU` 预览，以及全平台 `Vulkan Compute (FP16/FP32)` 自动回退；输出结构化 `MNR_EXEC_TRACE` 取证日志（明确区分物理硬件 NPU、外部运行时与回退次数）。
4. **统一资产移动端神经纹理压缩实验室（`TextureCompressionLab` — Mobile NTC vs ASTC）**
   - 12 套 1K CC0 多材质 PBR 资产（金属、塑料、木纹、红砖、大理石、织物、皮革），单图静态共享解码器（`43.1 KiB`）同时支持 **4 档按资产码率分级（`--ntc-tier high|medium|low|mixed`）**：`High`（`512` INT8, `14.29 MiB / 9.53 bpp`）、`Medium`（`512` INT4, `7.17 MiB / 4.78 bpp`, 比 ASTC 8×8 小 40.3%）、`Low`（`256` INT8, `3.61 MiB / 2.40 bpp`）与 `Mixed MOBA`（英雄 High + 场景 Medium + 远景 Low 同批次单图 NPU 解码，`8.36 MiB`），同一资产支持三种运行路径：
     - **`NTC-Streaming`**：NPU / GPU 预解码至未压缩 `2D_ARRAY` 缓存（Mip0 `160 MiB` / Mip1 `40 MiB` / Mip2 `10 MiB`）。
     - **`NTC-Transcode`（移动端推荐）**：双乒乓 `1-Layer` 临时图 + **NPU/GPU 15 步条带异步重叠流水线**，在线块压缩为原生硬件格式（移动端 `ETC2_SRGB + EAC_R11G11`，PC 端 `BC1_SRGB + BC5_RG`；Mip0 **`32 MiB`** / Mip1 **`8 MiB`** / Mip2 **`2 MiB`**），内置按需懒编译 Compute Pipeline 与 Android APK `noCompress` + `AAsset_getBuffer` mmap 零拷贝读取。
     - **`NTC-Inline`（零缓存片元内联）**：无解码贴图缓存、无预解码阶段（约 `7.17 MiB` 活动 Latent + 权重），支持 64 宽（`10,752 MACs/px`）与 **Fast 32 宽**（`2,304 MACs/px`，**`4.67×` 更低 MAC**）。
   - 支持 **生产预算模式（`--tex-budget` / `tex_budget=1`）**：不预载 `192 MiB` Raw 参考图（开分屏/热力图/放大镜时按需懒加载、关闭即释），并在 `NTC-Transcode` 烘焙后自动释放 `.mntc`/权重/NPU 临时资源，实现真正的零残留显存测量。

---

## 快速开始

### 1. Windows 桌面端编译与运行

```powershell
# 一键编译（自动使用系统或 .tools/ 便携版 CMake + Visual Studio MSVC）
.\scripts\build_windows.ps1 -Config Release

# 交互模式运行（按 1-5 切换 5 个内置测试场）
.\build\windows\Release\MobileNeuralRenderer.exe

# 体验 Sponza 动态 TOD Neural GI（支持 DirectML 预览 / GPU FP16 / 同步对照）
.\build\windows\Release\MobileNeuralRenderer.exe --scene sponza --gi neural --tod-hour 17.4 --gi-backend dml
.\build\windows\Release\MobileNeuralRenderer.exe --scene cornell --gi neural --gi-split

# 体验 Texture Compression Lab（ASTC vs NTC-Streaming / NTC-Transcode / NTC-Inline 及多档位码率）
.\build\windows\Release\MobileNeuralRenderer.exe --scene texlab --scale 1.0 --tex-mode ntc_transcode --tex-split
.\build\windows\Release\MobileNeuralRenderer.exe --scene texlab --scale 1.0 --tex-mode ntc_transcode --ntc-tier mixed --tex-budget
.\build\windows\Release\MobileNeuralRenderer.exe --scene texlab --scale 1.0 --tex-mode ntc_inline --ntc-inline-fast --tex-budget

# 自动化回归测试（画质、闪烁、GI-01 同进程跳时、SYS-01 后端命中/回退、NTC-01/02 预算与时间戳 + 4K 预算）
.\.venv\Scripts\python.exe python\verify_renderer.py --full
```

交互快捷键（UE5 Viewport 风格）：鼠标右键/左键拖拽原地旋转、`WASD`+`QE` 3D 飞行（`Shift` 加速）、**右键+滚轮**调飞行速度、`Alt+左键` 绕焦点公转、`Alt+右键` 缩放、中键平移、**`F` 重置视角**、**`1-5` 切换内置场景**、**`V` A/B 分屏**、**`Z` 4× 对比放大镜**、**`H` 隐藏/显示面板**、`ESC` 退出。

### 2. PyTorch 训练、离线评测与资产导出

```powershell
# Neural GI：从当前渲染器导出精确 UV2 布局 -> 4 弹射路径追踪采样 -> 训练并导出 .onnx / .mnrw
.\.venv\Scripts\python.exe python\train_neural_gi.py --scene all --pools 24 --spp 512 --val-spp 512 --epochs 120

# Mobile NTC：下载/编码 CC0 PBR 与 ASTC 基线 -> 训练统一 .mntc + 64 宽解码器 + 自动蒸馏 Fast32
.\.venv\Scripts\python.exe python\fetch_ntc_assets.py
.\.venv\Scripts\python.exe python\train_ntc.py --all-tiers

# 仅评估全路径离线指标矩阵（ASTC 10x10 + 3 档 NTC-64/Fast32 Mip0/1/2）与零泄露未见材质泛化实验
.\.venv\Scripts\python.exe python\eval_ntc_matrix.py
.\.venv\Scripts\python.exe python\eval_ntc_unseen.py
```

### 3. Android 真机编译与测试（天玑 / 骁龙）

```powershell
# 构建 arm64-v8a Debug APK（使用隔离工具链，不修改全局环境变量）
.\scripts\build_and_run_android.ps1 -NoLaunch

# 通过 Intent 参数直启 TexLab 生产预算模式（NTC-Transcode NPU 890 -> HW ETC2/EAC，支持 medium/high/low/mixed）
adb shell am start -S -n com.mnr.renderer/android.app.NativeActivity `
  --es scene texlab --es tex_mode ntc_transcode --es ntc_tier medium --es ntc_backend npu --es ntc_mip 0 `
  --es tex_budget 1 --es scale 1.0 --es show_ui 0 --es view final
```

天玑 9400 实测记录见 [docs/benchmarks/wave2_ntc_d9400.md](docs/benchmarks/wave2_ntc_d9400.md) 与历史基线 [docs/benchmarks/d9400_ntc_fbeb8bb.md](docs/benchmarks/d9400_ntc_fbeb8bb.md)。

### 4. iOS 真机编译（Apple GPU via MoltenVK + CoreML ANE）

```bash
MOLTENVK_XCFRAMEWORK=/path/to/MoltenVK.xcframework ./scripts/build_ios.sh
```

---

## 扩展新 Pass（面向 UE5 RDG / NNE 移植）

1. 在 `src/passes/` 下继承 `mnr::IRenderPass`（或 `mnr::NeuralFeaturePass` 接入多端 NPU 底座）。
2. 在 `shaders/` 下编写 `.comp` / `.vert` / `.frag`，CMake 自动编译并校验 SPIR-V 1.1。
3. 在 `RendererApp::Initialize()` 注册 `mGraph.AddPass<MyPass>()` 即可自动接入 RenderDoc 标记与 GPU Timestamp 计时，详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
