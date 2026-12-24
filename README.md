# Mobile Neural Renderer (MNR)

面向**移动端游戏图形与神经渲染（Neural Rendering）研究**的跨平台 Vulkan 1.1 实验底座（Desktop Windows/Linux/macOS + Android Qualcomm/MediaTek + iOS MoltenVK）。

设计目标：**先把实验性渲染与神经渲染特性在轻量透明的底座上跑通、完成 PyTorch 训练与真机性能验证，再以最小摩擦移植进 Unreal Engine 5（RDG）或 Unity 真实游戏项目。**

---

## 核心特性

1. **跨主流平台统一 Vulkan 1.1 基线**
   - **Windows / Linux Desktop**：GLFW + ImGui 实时调试面板，支持 RenderDoc / NVIDIA Nsight 调试标记（`VK_EXT_debug_utils`）。
   - **Android（高通 Adreno + 联发科 Mali/Immortalis）**：`arm64-v8a` NativeActivity 工程，严格遵守移动端 128B Push Constant 约束与无动态非一致纹理索引规则。
   - **iOS（Apple GPU via MoltenVK）**：自动启用 `VK_KHR_portability_enumeration` / `VK_KHR_portability_subset`，附带 `CAMetalLayer` Objective-C++ 宿主与 Xcode CMake 工程。
2. **开机硬件与神经扩展能力探测（`HardwareCapabilities`）**
   - 自动识别 GPU 架构（TBDR 标志）、`FP16/INT8`、`16BitStorage`、`Subgroup`、`VK_KHR_cooperative_matrix`、`VK_NV/KHR_cooperative_vector`、`VK_ARM_tensors`、`VK_ARM_data_graph`（兼容桌面端 Arm ML Emulation Layer `VK_LAYER_ARM_NG`），并导出 `hardware_caps.json`。
3. **类 UE5 RDG 的可插拔 Render Graph + 每 Pass GPU 计时**
   - 所有特性实现为独立 `IRenderPass`，内置 `VkQueryPool` GPU Timestamp 逐 Pass 毫秒级 profiling。
   - 默认管线直接匹配 UE5 约定：**Reversed-Z 深度**、**Halton(2,3) 亚像素抖动**、**无抖动精确屏幕空间 Motion Vectors**、**可变内部渲染倍率（Render Scale 0.33x~1.0x）**。
4. **非侵入式 NPU 神经执行底座 + 自动回退（`INeuralRuntime` + `NeuralFeaturePass`）与内置神经特性**
   - **`NeuralGiPass`（NPU 加速动态 TOD 混合三平面神经全局光照 + GPU 自动回退）**：采用 **GPU 硬件双线性 PRT 三平面（3×64×64 FP16 = 96 KB）+ NPU 32 通道对齐的 `32 -> 64 -> 64 -> 64 -> 3` Residual `Conv1x1` 解码网络（42.8 KB）**，单套权重支持 **05:00~20:00 连续 TOD 太阳动态重光照**（日出→正午→黄昏→夜晚灯笼火光），支持 **3-Slot 异步零气泡并行模式**（3D 共面双边重投影 + 解遮挡/TOD 跳时按需精确补全）和 **0-Frame 同步调试模式**；无 NPU 机型自动无感降级到 `VulkanComputeFallback`（同源 `.mnrw` 权重，`MAE < 0.05/255` 对齐）。
   - **可扩展多端后端链**：Android 高通 `QNN HTP` / 联发科 `NeuroPilot` / iOS `CoreML ANE` 插件槽位 + Windows PC 端 **ONNX Runtime DirectML / CPU** 实时预览 + 全平台 `VulkanComputeFallback`。
   - **`NeuralUpscalePass (NSS)`** 与 **`NeuralMaterialMlpPass`**：极轻量时域超分 MLP 与逐像素内联 MLP 模板，支持 UI 一键热重载 `.onnx` / `.mnrw`。
   - 配套 `python/train_neural_gi.py`（PyTorch CUDA 向量化 4 弹射路径追踪器 + 训练 + FP32/FP16/INT8 量化评估 + 双格式 `.onnx`/`.mnrw` 导出）。
5. **研究专用工具链**
   - 实时 **A/B 分屏滑块**、G-Buffer 各通道可视化（Albedo / Normal / Roughness / Motion Vectors / Reversed-Z Depth）与 **误差热力图**。
   - 一键 **Dump PyTorch 训练数据集**（无损 Float32 `.pfm` HDR Color/Normal/Motion/Depth + `.png` 预览 + `meta.json`）。
   - **无头（Headless）确定性相机 Benchmark 模式**：同一条相机与动画轨迹可在 RTX、骁龙、天玑、iPhone 上公平复现并导出 `benchmark_frames.csv` 与 `benchmark_summary.json`。

---

## 快速开始

### 1. Windows 桌面端编译与运行

```powershell
# 一键编译（自动使用系统或 .tools/ 便携版 CMake + Visual Studio MSVC）
.\scripts\build_windows.ps1 -Config Release

# 交互模式运行（内置 4 套经典图形学测试场，可按 1-4 键或面板下拉切换）
.\build\windows\Release\MobileNeuralRenderer.exe

# 指定经典测试场运行（nss / cornell / sponza / materials）并体验 TOD 动态 NPU Neural GI
.\build\windows\Release\MobileNeuralRenderer.exe --scene sponza --gi neural --tod
.\build\windows\Release\MobileNeuralRenderer.exe --scene sponza --gi neural --tod-hour 17.4 --gi-backend dml
.\build\windows\Release\MobileNeuralRenderer.exe --scene cornell --gi neural --gi-split

# 加载自定义 glTF 2.0 / .glb 场景（如 Khronos Sponza / Bistro / DamagedHelmet）
.\build\windows\Release\MobileNeuralRenderer.exe --gltf path\to\Sponza.glb --scale 0.5

# 无头确定性基准测试 + 对比 ONNX DirectML (NPU预览) vs Vulkan Compute (GPU回退)
.\build\windows\Release\MobileNeuralRenderer.exe --headless --width 1280 --height 720 --scale 0.5 `
    --scene cornell --gi neural --gi-backend dml --gi-split --frames 12 --screenshot outputs\cornell_gi_split.png
```

交互快捷键（UE5 Viewport 风格）：鼠标右键/左键拖拽原地旋转视角、`WASD`+`QE` 3D 飞行（`Shift` 加速）、**右键+滚轮**调飞行速度、`Alt+左键` 绕焦点公转、`Alt+右键` 平滑缩放、中键平移、**`F` 聚焦重置视角**、**`1-4` 切换经典测试场景**、**`V` 开关 A/B 分屏**、**`Z` 开关 4× 对比放大镜**、**`H` 隐藏/显示面板**、`ESC` 退出。

### 2. PyTorch CUDA 路径追踪真值 → 导出 `.onnx` + `.mnrw` → 实时推理闭环

```powershell
# 使用 RTX GPU 4 弹射路径追踪采样本 + 训练 Neural GI + 量化评测 + 同源导出 .onnx / .mnrw
.\.venv\Scripts\python.exe python\train_neural_gi.py --scene all --samples 160000 --spp 512 --epochs 100

# 启动渲染器（自动加载 assets/weights/default_*_gi.onnx 与 .mnrw），或在 Neural 面板一键热重载
.\build\windows\Release\MobileNeuralRenderer.exe --scene cornell --gi neural
```

### 3. Android 真机编译（高通 Adreno / 联发科 Mali）

1. 用 **Android Studio** 打开 `android/` 目录（要求 Android SDK 31+、NDK r21+、CMake 3.20+）。
2. 连接骁龙或天玑真机，点击 **Run** 即可自动编译 `arm64-v8a` 并打包 SPIR-V 着色器到 APK。
3. 可通过 `.\scripts\build_android.ps1 -PushWeights assets\weights\upscaler.mnrw` 推送新训练权重到手机热加载。

### 4. iOS 真机编译（Apple GPU via MoltenVK）

在 macOS 上安装 Xcode 与 LunarG Vulkan SDK（含 `MoltenVK.xcframework`）：

```bash
MOLTENVK_XCFRAMEWORK=/path/to/MoltenVK.xcframework ./scripts/build_ios.sh
# 打开生成的 build/ios/MNRiOSApp.xcodeproj，配置签名后部署到 iPhone
```

---

## 如何扩展一个新的实验性 Pass（面向后续移植到 UE5 RDG）

1. 在 `src/passes/` 下新建类继承 `mnr::IRenderPass`（参考 `NeuralMaterialMlpPass.h/.cpp`）。
2. 在 `shaders/` 下编写对应的 `.comp` / `.vert` / `.frag`，CMake 会自动编译为 SPIR-V 并打包到桌面/Android/iOS。
3. 在 `RendererApp::Initialize()` 中调用 `mGraph.AddPass<MyExperimentalPass>()` 注册即可自动接入 RenderDoc 标记与 GPU Timestamp 计时。
4. 详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 中的 **UE5 RDG 移植对照表**。
