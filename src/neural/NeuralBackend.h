#pragma once

#include "rhi/RhiTypes.h"

#include <array>
#include <cstdint>
#include <string>

namespace mnr {

// Pluggable execution backend abstraction spanning Mobile NPUs, Desktop preview, and GPU Fallback
enum class NeuralBackendKind : uint32_t {
    Auto = 0,                  // Automatically select best available NPU -> ONNX -> Vulkan GPU fallback
    VulkanComputeFallback = 1, // Universal GPU compute baseline (Windows, Android, iOS Metal)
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
    Int8 = 2,
    Int4 = 3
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

// Orthogonal execution dimensions (prevents conflating graphics API, neural runtime, and confirmed hardware)
enum class NeuralExecutorKind : uint8_t {
    GpuCompute = 0,
    CoreML,
    Nnapi,
    Qnn,
    NeuroPilot,
    DirectML,
    OnnxCpu,
    Unknown
};

enum class NeuralActualHardware : uint8_t {
    Gpu = 0,
    Npu,
    Cpu,
    Unknown
};

inline const char* NeuralExecutorName(NeuralExecutorKind e) {
    switch (e) {
        case NeuralExecutorKind::GpuCompute: return "GPU Compute";
        case NeuralExecutorKind::CoreML:     return "CoreML";
        case NeuralExecutorKind::Nnapi:      return "NNAPI";
        case NeuralExecutorKind::Qnn:        return "QNN";
        case NeuralExecutorKind::NeuroPilot: return "NeuroPilot";
        case NeuralExecutorKind::DirectML:   return "DirectML";
        case NeuralExecutorKind::OnnxCpu:    return "ONNX CPU";
        default:                             return "Unknown";
    }
}

inline const char* NeuralExecutorId(NeuralExecutorKind e) {
    switch (e) {
        case NeuralExecutorKind::GpuCompute: return "gpu_compute";
        case NeuralExecutorKind::CoreML:     return "coreml";
        case NeuralExecutorKind::Nnapi:      return "nnapi";
        case NeuralExecutorKind::Qnn:        return "qnn";
        case NeuralExecutorKind::NeuroPilot: return "neuropilot";
        case NeuralExecutorKind::DirectML:   return "directml";
        case NeuralExecutorKind::OnnxCpu:    return "onnx_cpu";
        default:                             return "unknown";
    }
}

inline const char* NeuralActualHardwareName(NeuralActualHardware hw) {
    switch (hw) {
        case NeuralActualHardware::Gpu: return "GPU";
        case NeuralActualHardware::Npu: return "NPU";
        case NeuralActualHardware::Cpu: return "CPU";
        default:                        return "Unknown";
    }
}

inline NeuralExecutorKind BackendKindToExecutor(NeuralBackendKind kind) {
    switch (kind) {
        case NeuralBackendKind::VulkanComputeFallback:
        case NeuralBackendKind::VulkanCooperativeVector:
        case NeuralBackendKind::ArmVulkanDataGraph:
            return NeuralExecutorKind::GpuCompute;
        case NeuralBackendKind::AppleCoreMlAne:       return NeuralExecutorKind::CoreML;
        case NeuralBackendKind::AndroidNnapiNpu:      return NeuralExecutorKind::Nnapi;
        case NeuralBackendKind::QualcommQnnHtp:       return NeuralExecutorKind::Qnn;
        case NeuralBackendKind::MediaTekNeuroPilot:   return NeuralExecutorKind::NeuroPilot;
        case NeuralBackendKind::OnnxRuntimeDirectML:  return NeuralExecutorKind::DirectML;
        case NeuralBackendKind::OnnxRuntimeCpu:       return NeuralExecutorKind::OnnxCpu;
        default:                                      return NeuralExecutorKind::Unknown;
    }
}

inline const char* NeuralBackendName(NeuralBackendKind kind) {
    switch (kind) {
        case NeuralBackendKind::Auto: return "Auto (NPU -> GPU Fallback)";
        case NeuralBackendKind::VulkanComputeFallback: return "GPU Compute (Universal Fallback)";
        case NeuralBackendKind::OnnxRuntimeDirectML: return "ONNX Runtime (DirectML)";
        case NeuralBackendKind::OnnxRuntimeCpu: return "ONNX Runtime (CPU Preview)";
        case NeuralBackendKind::QualcommQnnHtp: return "Qualcomm QNN HTP (NPU)";
        case NeuralBackendKind::MediaTekNeuroPilot: return "MediaTek NeuroPilot (APU)";
        case NeuralBackendKind::AppleCoreMlAne: return "Apple CoreML (ANE/GPU/CPU Auto)";
        case NeuralBackendKind::VulkanCooperativeVector: return "Vulkan Cooperative Vectors";
        case NeuralBackendKind::ArmVulkanDataGraph: return "Arm Vulkan Data Graph (VGF)";
        case NeuralBackendKind::AndroidNnapiNpu: return "Android NNAPI (Hardware NPU)";
        default: return "Unknown";
    }
}

inline const char* NeuralBackendNameForGraphics(NeuralBackendKind kind, rhi::BackendType gfxBackend) {
    if (kind == NeuralBackendKind::VulkanComputeFallback) {
        return (gfxBackend == rhi::BackendType::Metal)
                   ? "Metal Compute (GPU Fallback)"
                   : "Vulkan Compute (GPU Fallback)";
    }
    return NeuralBackendName(kind);
}

inline const char* NeuralBackendId(NeuralBackendKind kind) {
    switch (kind) {
        case NeuralBackendKind::Auto: return "auto";
        case NeuralBackendKind::VulkanComputeFallback: return "vulkan_compute";
        case NeuralBackendKind::OnnxRuntimeDirectML: return "onnx_dml";
        case NeuralBackendKind::OnnxRuntimeCpu: return "onnx_cpu";
        case NeuralBackendKind::QualcommQnnHtp: return "qnn_htp";
        case NeuralBackendKind::MediaTekNeuroPilot: return "mtk_neuropilot";
        case NeuralBackendKind::AppleCoreMlAne: return "coreml";
        case NeuralBackendKind::VulkanCooperativeVector: return "vulkan_coopvec";
        case NeuralBackendKind::ArmVulkanDataGraph: return "arm_datagraph";
        case NeuralBackendKind::AndroidNnapiNpu: return "android_nnapi";
        default: return "unknown";
    }
}

inline const char* NeuralBackendIdForGraphics(NeuralBackendKind kind, rhi::BackendType gfxBackend) {
    if (kind == NeuralBackendKind::VulkanComputeFallback) {
        return (gfxBackend == rhi::BackendType::Metal) ? "metal_compute" : "vulkan_compute";
    }
    return NeuralBackendId(kind);
}

// True for mobile-class neural runtimes eligible for Auto selection (includes CoreML on iOS)
inline bool IsMobileNeuralRuntimeKind(NeuralBackendKind kind) {
    return kind == NeuralBackendKind::QualcommQnnHtp ||
           kind == NeuralBackendKind::MediaTekNeuroPilot ||
           kind == NeuralBackendKind::AppleCoreMlAne ||
           kind == NeuralBackendKind::AndroidNnapiNpu;
}

// True ONLY for backends that deterministically target dedicated hardware NPU/APU (excludes CoreML MLComputeUnitsAll, DirectML, CPU).
inline bool IsDedicatedHardwareNpuKind(NeuralBackendKind kind) {
    return kind == NeuralBackendKind::QualcommQnnHtp ||
           kind == NeuralBackendKind::MediaTekNeuroPilot ||
           kind == NeuralBackendKind::AndroidNnapiNpu;
}

inline NeuralActualHardware DefaultActualHardwareForKind(NeuralBackendKind kind) {
    switch (kind) {
        case NeuralBackendKind::QualcommQnnHtp:
        case NeuralBackendKind::MediaTekNeuroPilot:
        case NeuralBackendKind::AndroidNnapiNpu:
            return NeuralActualHardware::Npu;
        case NeuralBackendKind::VulkanComputeFallback:
        case NeuralBackendKind::VulkanCooperativeVector:
        case NeuralBackendKind::ArmVulkanDataGraph:
            return NeuralActualHardware::Gpu;
        case NeuralBackendKind::OnnxRuntimeCpu:
            return NeuralActualHardware::Cpu;
        case NeuralBackendKind::AppleCoreMlAne:
        case NeuralBackendKind::OnnxRuntimeDirectML:
        default:
            return NeuralActualHardware::Unknown;
    }
}

// True for any external INeuralRuntime execution path (dedicated NPU, CoreML, DirectML, or ONNX CPU).
inline bool IsExternalNeuralRuntimeKind(NeuralBackendKind kind) {
    return IsMobileNeuralRuntimeKind(kind) ||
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
    std::array<int64_t, 4> shape{1, 1, 1, 1}; // Logical dimensions: rank 1..4 (e.g., [N, C, H, W] or [R, F])
    NeuralDType dtype = NeuralDType::Float32;
    NeuralTensorLayout layout = NeuralTensorLayout::NCHW;
    uint32_t rank = 4;                        // Active dimension count in [1..4] (kept last for legacy aggregate init)

    static NeuralTensorDesc Make1D(std::string n, int64_t d0, NeuralDType dt = NeuralDType::Float32) {
        return {std::move(n), {d0, 1, 1, 1}, dt, NeuralTensorLayout::NCHW, 1u};
    }
    static NeuralTensorDesc Make2D(std::string n, int64_t d0, int64_t d1, NeuralDType dt = NeuralDType::Float32) {
        return {std::move(n), {d0, d1, 1, 1}, dt, NeuralTensorLayout::NCHW, 2u};
    }
    static NeuralTensorDesc Make3D(std::string n, int64_t d0, int64_t d1, int64_t d2, NeuralDType dt = NeuralDType::Float32) {
        return {std::move(n), {d0, d1, d2, 1}, dt, NeuralTensorLayout::NCHW, 3u};
    }
    static NeuralTensorDesc Make4D(std::string n, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                                   NeuralDType dt = NeuralDType::Float32,
                                   NeuralTensorLayout lay = NeuralTensorLayout::NCHW) {
        return {std::move(n), {d0, d1, d2, d3}, dt, lay, 4u};
    }

    uint32_t EffectiveRank() const {
        return (rank >= 1u && rank <= 4u) ? rank : 4u;
    }

    bool HasValidShape() const {
        if (rank < 1u || rank > 4u) return false;
        size_t prod = 1;
        for (uint32_t i = 0; i < rank; ++i) {
            if (shape[i] <= 0) return false;
            const size_t dim = static_cast<size_t>(shape[i]);
            if (dim > SIZE_MAX / prod) return false;
            prod *= dim;
        }
        return true;
    }

    size_t ElementCount() const {
        const uint32_t r = EffectiveRank();
        size_t n = 1;
        for (uint32_t i = 0; i < r; ++i) {
            const int64_t d = shape[i];
            const size_t dim = static_cast<size_t>(d > 0 ? d : 1);
            if (dim > SIZE_MAX / n) return 0;
            n *= dim;
        }
        return n;
    }

    size_t ElementBytes() const {
        if (dtype == NeuralDType::Float16) return 2;
        if (dtype == NeuralDType::Int8 || dtype == NeuralDType::Int4) return 1;
        return 4;
    }

    size_t ByteSize() const {
        const size_t elems = ElementCount();
        if (elems == 0) return 0;
        if (dtype == NeuralDType::Int4) {
            return (elems / 2u) + (elems & 1u); // Packed 2 INT4 nibbles per byte (overflow-safe at SIZE_MAX)
        }
        const size_t eb = ElementBytes();
        if (elems > SIZE_MAX / eb) return 0;
        return elems * eb;
    }

    // Shader-side encoding passed via UBO (0 = FP32 NCHW, 1 = FP16 NHWC, 2 = FP16 NCHW)
    uint32_t ShaderFormatCode() const {
        if (dtype == NeuralDType::Float16) {
            return (layout == NeuralTensorLayout::NHWC) ? 1u : 2u;
        }
        return 0u;
    }
};

// Cross-accelerator tensor buffer abstraction:
// - Desktop: persistently mapped RHI SSBO (host-visible buffer)
// - Android: AHardwareBuffer <-> Vulkan external memory (zero-copy DMA-BUF)
// - iOS:     IOSurface <-> native Metal MTLBuffer / unified MTLStorageModeShared
struct NeuralTensorBuffer {
    NeuralTensorDesc desc;
    rhi::BufferHandle gpuBuffer;
    void* mappedPtr = nullptr;
    uint64_t byteSize = 0;
    void* nativeSharedHandle = nullptr; // AHardwareBuffer* on Android, IOSurfaceRef on iOS
    bool isZeroCopyHandle = false;
    bool usesForeignQueue = false;

    bool IsValid() const { return gpuBuffer.IsValid(); }
    void* RawHostPtr() const { return mappedPtr; }
    float* HostPtr() const { return static_cast<float*>(mappedPtr); }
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
    rhi::BackendType graphicsBackend = rhi::BackendType::Vulkan;
    NeuralBackendKind requestedBackend = NeuralBackendKind::Auto;
    NeuralBackendKind activeBackend = NeuralBackendKind::VulkanComputeFallback;
    NeuralExecutorKind executor = NeuralExecutorKind::GpuCompute;
    NeuralActualHardware actualHardware = NeuralActualHardware::Gpu;
    NeuralExecMode execMode = NeuralExecMode::AsyncPipelined;
    bool usingExternalRuntime = false; // Any external INeuralRuntime (NNAPI/QNN/CoreML/DirectML/CPU)
    bool usingHardwareNpu = false;     // Strictly confirmed dedicated hardware NPU/APU (excludes CoreML-Auto/DirectML/CPU)
    bool usingFp16Compute = false;     // GPU Compute fallback precision (true=f16vec4, false=fp32)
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
