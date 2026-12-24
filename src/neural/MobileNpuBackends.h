#pragma once

#include "neural/INeuralRuntime.h"

namespace mnr {

// Platform-isolated Mobile NPU plugin adapters.
// Each vendor SDK (Qualcomm QNN HTP, MediaTek NeuroPilot, Apple CoreML ANE) is linked
// strictly behind its own CMake flag (MNR_ENABLE_QNN / MNR_ENABLE_NEUROPILOT / MNR_ENABLE_COREML)
// so core rendering code never includes vendor headers and devices without NPU cleanly fall back.

class QualcommQnnRuntime final : public INeuralRuntime {
public:
    NeuralBackendKind GetKind() const override { return NeuralBackendKind::QualcommQnnHtp; }
    const char* GetName() const override { return "Qualcomm QNN HTP (NPU)"; }
    bool IsAvailable() const override;
    std::string GetUnavailableReason() const override;
    bool LoadModel(const NeuralModelPackage& pkg, std::string& outError) override;
    bool IsModelLoaded() const override { return mLoaded; }
    float InferSync(const float* inputData, const NeuralTensorDesc& inputDesc,
                    float* outputData, const NeuralTensorDesc& outputDesc, std::string& outError) override;
    void Unload() override { mLoaded = false; }

private:
    bool mLoaded = false;
};

class MediaTekNeuroPilotRuntime final : public INeuralRuntime {
public:
    NeuralBackendKind GetKind() const override { return NeuralBackendKind::MediaTekNeuroPilot; }
    const char* GetName() const override { return "MediaTek NeuroPilot (APU)"; }
    bool IsAvailable() const override;
    std::string GetUnavailableReason() const override;
    bool LoadModel(const NeuralModelPackage& pkg, std::string& outError) override;
    bool IsModelLoaded() const override { return mLoaded; }
    float InferSync(const float* inputData, const NeuralTensorDesc& inputDesc,
                    float* outputData, const NeuralTensorDesc& outputDesc, std::string& outError) override;
    void Unload() override { mLoaded = false; }

private:
    bool mLoaded = false;
};

class AppleCoreMlAneRuntime final : public INeuralRuntime {
public:
    NeuralBackendKind GetKind() const override { return NeuralBackendKind::AppleCoreMlAne; }
    const char* GetName() const override { return "Apple CoreML (ANE)"; }
    bool IsAvailable() const override;
    std::string GetUnavailableReason() const override;
    bool LoadModel(const NeuralModelPackage& pkg, std::string& outError) override;
    bool IsModelLoaded() const override { return mLoaded; }
    float InferSync(const float* inputData, const NeuralTensorDesc& inputDesc,
                    float* outputData, const NeuralTensorDesc& outputDesc, std::string& outError) override;
    void Unload() override { mLoaded = false; }

private:
    bool mLoaded = false;
};

} // namespace mnr
