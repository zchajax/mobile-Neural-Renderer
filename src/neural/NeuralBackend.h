#pragma once

#include "rhi/VulkanResources.h"

#include <array>
#include <cstdint>
#include <string>

namespace mnr {

// Pluggable execution backend abstraction spanning Mobile NPUs, Desktop preview, and GPU Fallback
enum class NeuralBackendKind : uint32_t {
    Auto = 0,                  // Automatically select best available NPU -> ONNX -> Vulkan GPU fallback
    VulkanComputeFallback = 1, // Universal baseline (Windows, Qualcomm, MTK, iOS MoltenVK)
    OnnxRuntimeDirectML = 2,   // Windows PC preview via DirectML (GPU / Windows NPU)
    OnnxRuntimeCpu = 3,        // Windows PC CPU reference via ONNX Runtime
    QualcommQnnHtp = 4,        // Android Qualcomm Hexagon NPU (QNN HTP + AHardwareBuffer zero-copy)
    MediaTekNeuroPilot = 5,    // Android MediaTek APU (NeuroPilot / Neuron + AHardwareBuffer)
    AppleCoreMlAne = 6,        // iOS Apple Neural Engine (CoreML + IOSurface zero-copy)
    VulkanCooperativeVector = 7,
    ArmVulkanDataGraph = 8,
    AndroidNnapiNpu = 9        // Universal Android Hardware NPU via NNAPI (Dimensity NPU 890 / QTI HTP)
};

enum class NeuralExecMode : int {
    AsyncPipelined = 0, // Zero-bubble GPU/NPU parallel execution (3-slot ping-pong, ideal for mobile GI)
    SyncZeroFrame = 1   // 0-frame deterministic host sync (ideal for A/B precision checks & headless capture)
};

enum class NeuralDType : uint32_t {
    Float32 = 0,
    Float16 = 1,
    Int8 = 2
};

enum class NeuralTensorLayout : uint32_t {
    NCHW = 0,
    NHWC = 1
};

// Preferred hardware tensor format & zero-copy transport negotiated with active INeuralRuntime
struct NeuralTensorSpec {
    NeuralDType dtype = NeuralDType::Float32;
    NeuralTensorLayout layout = NeuralTensorLayout::NCHW;
    bool prefersZeroCopyHandle = false;

    bool operator==(const NeuralTensorSpec& o) const {
        return dtype == o.dtype && layout == o.layout && prefersZeroCopyHandle == o.prefersZeroCopyHandle;
    }
    bool operator!=(const NeuralTensorSpec& o) const { return !(*this == o); }
};

inline const char* NeuralBackendName(NeuralBackendKind kind) {
    switch (kind) {
        case NeuralBackendKind::Auto: return "Auto (NPU -> GPU Fallback)";
        case NeuralBackendKind::VulkanComputeFallback: return "Vulkan Compute (GPU Fallback)";
        case NeuralBackendKind::OnnxRuntimeDirectML: return "ONNX Runtime (DirectML NPU/GPU)";
        case NeuralBackendKind::OnnxRuntimeCpu: return "ONNX Runtime (CPU Preview)";
        case NeuralBackendKind::QualcommQnnHtp: return "Qualcomm QNN HTP (NPU)";
        case NeuralBackendKind::MediaTekNeuroPilot: return "MediaTek NeuroPilot (APU)";
        case NeuralBackendKind::AppleCoreMlAne: return "Apple CoreML (ANE)";
        case NeuralBackendKind::VulkanCooperativeVector: return "Vulkan Cooperative Vectors";
        case NeuralBackendKind::ArmVulkanDataGraph: return "Arm Vulkan Data Graph (VGF)";
        case NeuralBackendKind::AndroidNnapiNpu: return "Android NNAPI (Hardware NPU)";
        default: return "Unknown";
    }
}

inline const char* NeuralBackendId(NeuralBackendKind kind) {
    switch (kind) {
        case NeuralBackendKind::Auto: return "auto";
        case NeuralBackendKind::VulkanComputeFallback: return "vulkan_compute";
        case NeuralBackendKind::OnnxRuntimeDirectML: return "onnx_dml";
        case NeuralBackendKind::OnnxRuntimeCpu: return "onnx_cpu";
        case NeuralBackendKind::QualcommQnnHtp: return "qnn_htp";
        case NeuralBackendKind::MediaTekNeuroPilot: return "mtk_neuropilot";
        case NeuralBackendKind::AppleCoreMlAne: return "coreml_ane";
        case NeuralBackendKind::VulkanCooperativeVector: return "vulkan_coopvec";
        case NeuralBackendKind::ArmVulkanDataGraph: return "arm_datagraph";
        case NeuralBackendKind::AndroidNnapiNpu: return "android_nnapi";
        default: return "unknown";
    }
}

// True ONLY for dedicated mobile hardware NPU/APU/ANE backends (excludes DirectML GPU/CPU & ONNX CPU).
inline bool IsDedicatedHardwareNpuKind(NeuralBackendKind kind) {
    return kind == NeuralBackendKind::QualcommQnnHtp ||
           kind == NeuralBackendKind::MediaTekNeuroPilot ||
           kind == NeuralBackendKind::AppleCoreMlAne ||
           kind == NeuralBackendKind::AndroidNnapiNpu;
}

// True for any external INeuralRuntime execution path (dedicated NPU, DirectML, or ONNX CPU).
inline bool IsExternalNeuralRuntimeKind(NeuralBackendKind kind) {
    return IsDedicatedHardwareNpuKind(kind) ||
           kind == NeuralBackendKind::OnnxRuntimeDirectML ||
           kind == NeuralBackendKind::OnnxRuntimeCpu;
}

inline bool IsHardwareNpuKind(NeuralBackendKind kind) {
    return IsDedicatedHardwareNpuKind(kind);
}

// Single source of truth mapping UI/CLI giBackendPref index -> NeuralBackendKind
inline NeuralBackendKind BackendPrefIndexToKind(int pref) {
    switch (pref) {
        case 1: return NeuralBackendKind::VulkanComputeFallback;
        case 2: return NeuralBackendKind::OnnxRuntimeDirectML;
        case 3: return NeuralBackendKind::OnnxRuntimeCpu;
        case 4: return NeuralBackendKind::QualcommQnnHtp;
        case 5: return NeuralBackendKind::MediaTekNeuroPilot;
        case 6: return NeuralBackendKind::AppleCoreMlAne;
        case 7: return NeuralBackendKind::AndroidNnapiNpu;
        default: return NeuralBackendKind::Auto;
    }
}

struct NeuralTensorDesc {
    std::string name;
    std::array<int64_t, 4> shape{1, 1, 1, 1}; // Logical NCHW dimensions: [N, C, H, W]
    NeuralDType dtype = NeuralDType::Float32;
    NeuralTensorLayout layout = NeuralTensorLayout::NCHW;

    size_t ElementCount() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d > 0 ? d : 1);
        return n;
    }

    size_t ElementBytes() const {
        if (dtype == NeuralDType::Float16) return 2;
        if (dtype == NeuralDType::Int8) return 1;
        return 4;
    }

    size_t ByteSize() const { return ElementCount() * ElementBytes(); }

    // Shader-side encoding passed via UBO (0 = FP32 NCHW, 1 = FP16 NHWC, 2 = FP16 NCHW)
    uint32_t ShaderFormatCode() const {
        if (dtype == NeuralDType::Float16) {
            return (layout == NeuralTensorLayout::NHWC) ? 1u : 2u;
        }
        return 0u;
    }
};

// Cross-accelerator tensor buffer abstraction:
// - Desktop: persistently mapped Vulkan SSBO (host-visible VMA buffer)
// - Android: AHardwareBuffer <-> VK_ANDROID_external_memory_android_hardware_buffer (zero-copy DMA-BUF)
// - iOS:     IOSurface <-> MoltenVK VK_EXT_external_memory_host / unified MTLStorageModeShared
struct NeuralTensorBuffer {
    NeuralTensorDesc desc;
    GpuBuffer gpuBuffer;
    void* nativeSharedHandle = nullptr; // AHardwareBuffer* on Android, IOSurfaceRef on iOS
    bool isZeroCopyHandle = false;

    bool IsValid() const { return gpuBuffer.IsValid(); }
    void* RawHostPtr() const { return gpuBuffer.mapped; }
    float* HostPtr() const { return static_cast<float*>(gpuBuffer.mapped); }
};

// Multi-backend model package (same PyTorch training run exports all artifacts in lockstep)
struct NeuralModelPackage {
    std::string featureId;   // e.g. "neural_gi_cornell"
    std::string onnxPath;    // Used by PC ONNX Runtime & offline NPU converters
    std::string mnrwPath;    // Used by universal Vulkan Compute fallback
    std::string qnnBinPath;  // Qualcomm QNN HTP serialized context binary (.bin)
    std::string mtkPath;     // MediaTek NeuroPilot compiled model (.dla / .tflite)
    std::string coreMlPath;  // Apple CoreML compiled package (.mlmodelc)
    NeuralTensorDesc inputDesc;
    NeuralTensorDesc outputDesc;
};

struct NeuralFeatureStats {
    std::string featureName;
    NeuralBackendKind requestedBackend = NeuralBackendKind::Auto;
    NeuralBackendKind activeBackend = NeuralBackendKind::VulkanComputeFallback;
    NeuralExecMode execMode = NeuralExecMode::AsyncPipelined;
    bool usingExternalRuntime = false; // Any external INeuralRuntime (NNAPI/QNN/CoreML/DirectML/CPU)
    bool usingHardwareNpu = false;     // Strictly dedicated hardware NPU/APU/ANE (excludes DirectML/CPU)
    bool usingFp16Compute = false;     // Vulkan Compute fallback precision (true=f16vec4, false=fp32)
    bool usingZeroCopy = false;
    bool fellBackFromRequest = false;  // True when activeBackend != requestedBackend (for non-Auto requests) or runtime fell back
    uint32_t fallbackCount = 0;
    uint64_t lightingVersion = 0;
    uint32_t staleVersionRejects = 0;
    uint32_t gridWidth = 0;
    uint32_t gridHeight = 0;
    float lastInferMs = 0.0f;
    float avgInferMs = 0.0f;
    std::string modelSource = "None";
    std::string activeDeviceDetail;
    std::string tensorDtypeLayout;
    std::string tensorMemoryPath;
    std::string fallbackReason;
};

} // namespace mnr
