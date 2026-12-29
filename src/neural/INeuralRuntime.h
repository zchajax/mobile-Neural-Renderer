#pragma once

#include "neural/NeuralBackend.h"

#include <memory>
#include <string>
#include <vector>

namespace mnr {

// Lightweight non-owning view of a ping-pong tensor slot passed to INeuralRuntime
struct NeuralBufferView {
    void* hostPtr = nullptr;      // Persistently mapped CPU pointer (fallback / host backends)
    void* nativeHandle = nullptr; // AHardwareBuffer* (Android) or IOSurfaceRef (iOS) for zero-copy NPU
    size_t byteSize = 0;
    uint32_t slotIndex = 0;
    NeuralTensorDesc desc;
};

// Minimal pluggable inference backend interface.
// Every vendor NPU SDK (QNN, NeuroPilot, CoreML) and PC preview runtime (ONNX Runtime)
// implements this isolated contract so rendering passes never touch vendor SDK headers.
class INeuralRuntime {
public:
    virtual ~INeuralRuntime() = default;

    virtual NeuralBackendKind GetKind() const = 0;
    virtual NeuralExecutorKind GetExecutorKind() const { return BackendKindToExecutor(GetKind()); }
    virtual NeuralActualHardware GetActualHardware() const { return DefaultActualHardwareForKind(GetKind()); }
    virtual const char* GetName() const = 0;
    virtual bool IsAvailable() const = 0;
    virtual std::string GetUnavailableReason() const { return {}; }
    virtual std::string GetAvailableDetail() const { return "Ready"; }
    virtual std::string GetActiveDeviceDetail() const { return {}; }

    // Load a model artifact from the package; return false to trigger automatic fallback
    virtual bool LoadModel(const NeuralModelPackage& pkg, std::string& outError) = 0;
    virtual bool IsModelLoaded() const = 0;
    // Static-shape mobile NPU runtimes (QNN/NeuroPilot/CoreML) return false so grid-scale changes reload cleanly
    virtual bool SupportsDynamicShapes() const { return false; }

    // Zero-copy tensor format & hardware handle negotiation (default: FP32 NCHW host staging)
    virtual NeuralTensorSpec GetPreferredInputSpec() const { return {}; }
    virtual NeuralTensorSpec GetPreferredOutputSpec() const { return {}; }
    virtual bool SupportsZeroCopyHandles() const { return false; }

    // Optional pre-binding of the 3 ping-pong zero-copy handles (AHardwareBuffer / IOSurface)
    // so runtimes wrap memory handles and create reusable executions ONCE instead of per frame.
    virtual bool BindZeroCopySlots(const std::vector<NeuralBufferView>& /*inSlots*/,
                                   const std::vector<NeuralBufferView>& /*outSlots*/,
                                   std::string& outError) {
        outError = "Runtime does not support zero-copy slot pre-binding";
        return false;
    }
    virtual void UnbindZeroCopySlots() {}

    // Primary buffer-oriented execution entry point: zero-copy runtimes read/write nativeHandle directly
    // (or pre-bound slotIndex), while legacy host runtimes transparently fall through to InferSync().
    virtual float InferBuffersSync(const NeuralBufferView& input,
                                   NeuralBufferView& output,
                                   std::string& outError) {
        if (input.desc.dtype != NeuralDType::Float32 || output.desc.dtype != NeuralDType::Float32 ||
            input.desc.layout != NeuralTensorLayout::NCHW || output.desc.layout != NeuralTensorLayout::NCHW) {
            outError = "Backend requires FP32 NCHW host tensor buffers";
            return -1.0f;
        }
        return InferSync(static_cast<const float*>(input.hostPtr), input.desc,
                         static_cast<float*>(output.hostPtr), output.desc, outError);
    }

    // Execute synchronous tensor inference on host FP32 NCHW pointers.
    // Returns inference wall-clock time in ms, or < 0 on failure.
    virtual float InferSync(const float* inputData,
                            const NeuralTensorDesc& inputDesc,
                            float* outputData,
                            const NeuralTensorDesc& outputDesc,
                            std::string& outError) = 0;

    virtual void Unload() = 0;
};

struct RuntimeProbeEntry {
    NeuralBackendKind kind = NeuralBackendKind::VulkanComputeFallback;
    std::string name;
    bool available = false;
    std::string detail;
};

// Centralized factory & capability registry for NPU + preview + fallback runtimes
class NeuralRuntimeManager {
public:
    void Initialize();
    void Shutdown();

    // Probe all compiled/runtime backends on this machine
    const std::vector<RuntimeProbeEntry>& GetProbeReport() const { return mProbes; }

    // Create a runtime instance following priority order:
    // Auto -> Mobile NPU (QNN / NeuroPilot / CoreML) -> Desktop ONNX (DirectML -> CPU) -> nullptr (GPU Fallback)
    std::unique_ptr<INeuralRuntime> CreateRuntimeForPackage(
        const NeuralModelPackage& pkg,
        NeuralBackendKind preference,
        std::string& outFallbackReason) const;

    bool HasAnyHostNpuRuntime() const;

private:
    std::unique_ptr<INeuralRuntime> TryInstantiate(NeuralBackendKind kind) const;
    std::vector<RuntimeProbeEntry> mProbes;
    bool mInitialized = false;
};

} // namespace mnr
