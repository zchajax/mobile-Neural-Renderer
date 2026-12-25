#pragma once

#include "neural/NeuralBackend.h"

#include <memory>
#include <string>
#include <vector>

namespace mnr {

// Minimal pluggable inference backend interface.
// Every vendor NPU SDK (QNN, NeuroPilot, CoreML) and PC preview runtime (ONNX Runtime)
// implements this isolated contract so rendering passes never touch vendor SDK headers.
class INeuralRuntime {
public:
    virtual ~INeuralRuntime() = default;

    virtual NeuralBackendKind GetKind() const = 0;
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

    // Execute synchronous tensor inference (called on worker thread in AsyncPipelined mode,
    // or inline in SyncZeroFrame mode). Returns inference wall-clock time in ms, or < 0 on failure.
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
