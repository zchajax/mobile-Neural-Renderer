#pragma once

#include "neural/INeuralRuntime.h"

namespace mnr {

// MediaTek NeuroPilot direct APU plugin adapter (linked behind MNR_ENABLE_NEUROPILOT;
// Dimensity NPU 890 already runs zero-copy AHardwareBuffer hardware NPU via AndroidNnapiRuntime).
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

} // namespace mnr
