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

inline bool IsHardwareNpuKind(NeuralBackendKind kind) {
    return kind == NeuralBackendKind::QualcommQnnHtp ||
           kind == NeuralBackendKind::MediaTekNeuroPilot ||
           kind == NeuralBackendKind::AppleCoreMlAne ||
           kind == NeuralBackendKind::AndroidNnapiNpu ||
           kind == NeuralBackendKind::OnnxRuntimeDirectML ||
           kind == NeuralBackendKind::OnnxRuntimeCpu;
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
    std::array<int64_t, 4> shape{1, 1, 1, 1}; // Standard NCHW: [N, C, H, W]
    NeuralDType dtype = NeuralDType::Float32;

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
};

// Cross-accelerator tensor buffer abstraction:
// - Desktop: persistently mapped Vulkan SSBO (host-visible staging / external win32 handle)
// - Android: ready for AHardwareBuffer <-> VK_ANDROID_external_memory_android_hardware_buffer
// - iOS:     ready for IOSurface / CVPixelBuffer <-> MoltenVK shared memory
struct NeuralTensorBuffer {
    NeuralTensorDesc desc;
    GpuBuffer gpuBuffer;
    void* nativeSharedHandle = nullptr; // AHardwareBuffer* on Android, IOSurfaceRef on iOS

    bool IsValid() const { return gpuBuffer.IsValid(); }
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
    bool usingNpuPath = false;
    uint32_t gridWidth = 0;
    uint32_t gridHeight = 0;
    float lastInferMs = 0.0f;
    float avgInferMs = 0.0f;
    std::string modelSource = "None";
    std::string activeDeviceDetail;
    std::string fallbackReason;
};

} // namespace mnr
