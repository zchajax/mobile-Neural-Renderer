#pragma once

#include "neural/INeuralRuntime.h"

#include <memory>

namespace mnr {

// Universal Android Hardware NPU Runtime backed by Android NNAPI (libneuralnetworks.so via dlopen).
// Explicitly targets hardware ANEURALNETWORKS_DEVICE_ACCELERATOR devices ONLY (e.g. MediaTek
// Dimensity NPU 890 mtk-neuron_shim / mtk-mdla_shim, Qualcomm Snapdragon qti-htp / qti-dsp,
// Google EdgeTPU) — never falls back to NNAPI CPU/GPU emulation (Vulkan Compute fallback is faster).
// Uses ASharedMemory + ANeuralNetworksBurst FMQ + optional reusable execution for minimal dispatch latency.
class AndroidNnapiRuntime final : public INeuralRuntime {
public:
    AndroidNnapiRuntime();
    ~AndroidNnapiRuntime() override;

    NeuralBackendKind GetKind() const override { return NeuralBackendKind::AndroidNnapiNpu; }
    const char* GetName() const override { return "Android NNAPI (Hardware NPU)"; }
    bool IsAvailable() const override;
    std::string GetUnavailableReason() const override;
    std::string GetAvailableDetail() const override;
    std::string GetActiveDeviceDetail() const override;

    bool LoadModel(const NeuralModelPackage& pkg, std::string& outError) override;
    bool IsModelLoaded() const override;
    bool SupportsDynamicShapes() const override { return false; }

    NeuralTensorSpec GetPreferredInputSpec() const override;
    NeuralTensorSpec GetPreferredOutputSpec() const override;
    bool SupportsZeroCopyHandles() const override;
    bool BindZeroCopySlots(const std::vector<NeuralBufferView>& inSlots,
                           const std::vector<NeuralBufferView>& outSlots,
                           std::string& outError) override;
    void UnbindZeroCopySlots() override;

    float InferBuffersSync(const NeuralBufferView& input,
                           NeuralBufferView& output,
                           std::string& outError) override;

    float InferSync(const float* inputData,
                    const NeuralTensorDesc& inputDesc,
                    float* outputData,
                    const NeuralTensorDesc& outputDesc,
                    std::string& outError) override;

    void Unload() override;

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace mnr
