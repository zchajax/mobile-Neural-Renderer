#pragma once

#include "neural/INeuralRuntime.h"

#include <memory>
#include <string>

namespace mnr {

// Desktop / PC preview runtime powered by ONNX Runtime C++ API.
// - Supports DirectML Execution Provider (runs .onnx on Windows GPU / Windows NPU)
// - Supports CPU Execution Provider as deterministic reference
// Compiled cleanly out on Android/iOS (where QNN / NeuroPilot / CoreML plugins apply).
class OnnxRuntimeBackend final : public INeuralRuntime {
public:
    explicit OnnxRuntimeBackend(bool preferDirectML);
    ~OnnxRuntimeBackend() override;

    NeuralBackendKind GetKind() const override;
    const char* GetName() const override;
    bool IsAvailable() const override;
    std::string GetUnavailableReason() const override;

    bool LoadModel(const NeuralModelPackage& pkg, std::string& outError) override;
    bool IsModelLoaded() const override;
    bool SupportsDynamicShapes() const override { return true; }
    bool SupportsMultiTensor() const override { return true; }

    float InferNamedSync(const std::vector<NamedTensorView>& inputs,
                         std::vector<NamedTensorView>& outputs,
                         std::string& outError) override;

    float InferSync(const float* inputData,
                    const NeuralTensorDesc& inputDesc,
                    float* outputData,
                    const NeuralTensorDesc& outputDesc,
                    std::string& outError) override;

    void Unload() override;

private:
    struct Impl;
    bool mPreferDirectML = true;
    std::unique_ptr<Impl> mImpl;
};

} // namespace mnr
