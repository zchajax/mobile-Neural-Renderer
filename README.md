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
4. **内置两个真实可运行的 GPU 神经渲染 Compute Pass + `.mnrw` 权重闭环**
   - **`NeuralUpscalePass (NSS)`**：`12 -> 16 (ReLU) -> 4` 极轻量时域残差超分 MLP（276 floats = 1.1KB，常驻移动端 GPU L1 Cache），融合 3x3 方差裁剪、最近深度膨胀速度场、Catmull-Rom 历史重投影与神经网络自适应残差/混合权重。
   - **`NeuralMaterialMlpPass`**：`12 -> 16 -> 16 -> 3` 逐像素内联 3 层 MLP（531 floats = 2.1KB），作为 **NTC（神经纹理压缩）/ 神经材质 / 神经 GI（NRC）** 的现成代码模板。
   - 配套 `python/` PyTorch 训练与 `.mnrw` 二进制权重导出脚本，支持在 UI 中一键 **Hot-Reload `.mnrw`**。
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

# 指定经典测试场运行（nss / cornell / sponza / materials）
.\build\windows\Release\MobileNeuralRenderer.exe --scene cornell --mode mlp
.\build\windows\Release\MobileNeuralRenderer.exe --scene sponza --scale 0.5
.\build\windows\Release\MobileNeuralRenderer.exe --scene materials --scale 0.5

# 加载自定义 glTF 2.0 / .glb 场景（如 Khronos Sponza / Bistro / DamagedHelmet）
.\build\windows\Release\MobileNeuralRenderer.exe --gltf path\to\Sponza.glb --scale 0.5

# 无头确定性基准测试 + 导出 G-Buffer 数据集 + 截图
.\build\windows\Release\MobileNeuralRenderer.exe --headless --width 1280 --height 720 --scale 0.33 `
    --scene nss --mode upscale --view split --loupe --frames 30 `
    --benchmark benchmarks\win_rtx --dump-dataset dumps\sample --screenshot outputs\preview_split.png
```

交互快捷键：鼠标左键拖拽旋转视角、右键平移、滚轮缩放、`WASD`/`QE` 移动、**`1-4` 切换经典测试场景**、**`V` 开关 A/B 分屏**、**`Z` 开关 4× 对比放大镜**、**`H` 隐藏/显示面板**、`ESC` 退出。

### 2. PyTorch 训练 → 导出 `.mnrw` → Vulkan 实时推理闭环

```powershell
# 1) 在渲染器中点击 "Dump G-Buffer Dataset" 或命令行加 --dump-dataset dumps
# 2) 使用 PyTorch 训练微型超分网络并导出 .mnrw 权重
python python\train_neural_upscaler.py --dataset dumps --out assets\weights\upscaler.mnrw --steps 500

# 3) 启动渲染器（自动加载 assets/weights/upscaler.mnrw）或在运行中点击 "Hot-Reload .mnrw Weights"
.\build\windows\Release\MobileNeuralRenderer.exe --weights-upscaler assets\weights\upscaler.mnrw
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
