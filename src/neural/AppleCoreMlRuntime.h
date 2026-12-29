#pragma once

#include "neural/INeuralRuntime.h"

#include <memory>

namespace mnr {

// Apple iOS CoreML + Apple Neural Engine (ANE) Runtime (backed by AppleCoreMlRuntime.mm on iOS).
// - Automatically loads pre-compiled .mlmodelc from app bundle (or compiles .mlpackage on-device
//   and caches under Documents/coreml_cache/).
// - Configures MLComputeUnitsAll (ANE + Metal GPU) with allowLowPrecisionAccumulationOnGPU = YES.
// - Zero-copy unified memory / IOSurface binding via MLMultiArray(dataPointer:) + iOS 16+
//   MLPredictionOptions.outputBackings in native FP16 NCHW layout (zero CPU copy/transpose).
class AppleCoreMlAneRuntime final : public INeuralRuntime {
public:
    AppleCoreMlAneRuntime();
    ~AppleCoreMlAneRuntime() override;

    NeuralBackendKind GetKind() const override { return NeuralBackendKind::AppleCoreMlAne; }
    // CoreML MLComputeUnitsAll schedules dynamically across ANE/GPU/CPU without runtime placement proof
    NeuralActualHardware GetActualHardware() const override { return NeuralActualHardware::Unknown; }
    const char* GetName() const override { return "Apple CoreML"; }
    bool IsAvailable() const override;
    std::string GetUnavailableReason() const override;
    std::string GetAvailableDetail() const override;
    std::string GetActiveDeviceDetail() const override;

    bool LoadModel(const NeuralModelPackage& pkg, std::string& outError) override;
    bool IsModelLoaded() const override;
    bool SupportsDynamicShapes() const override;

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
