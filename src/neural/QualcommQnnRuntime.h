#pragma once

#include "neural/INeuralRuntime.h"

#include <memory>

namespace mnr {

// Qualcomm Snapdragon Hexagon Tensor Processor (HTP) Runtime backed by QNN C API (libQnnHtp.so).
// - Dynamically probes libQnnHtp.so at runtime (zero compile-time vendor lock-in on non-QNN builds).
// - When compiled with -DMNR_QNN_SDK_DIR=/path/to/qairt (MNR_ENABLE_QNN=1):
//     * Loads serialized QNN HTP context binaries (.bin) via QnnInterface_getProviders + QnnSystemContext.
//     * Enables HTP Burst performance profile (QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_BURST).
//     * Supports FP16 NHWC zero-copy AHardwareBuffer/DMA-BUF tensor registration when supported,
//       with clean FP16/FP32 host-pointer fallback.
// - When built without QNN SDK headers, reports hardware HTP availability cleanly while Auto mode
//   automatically runs zero-copy AHardwareBuffer inference on Snapdragon `qti-htp` via AndroidNnapiRuntime.
class QualcommQnnRuntime final : public INeuralRuntime {
public:
    QualcommQnnRuntime();
    ~QualcommQnnRuntime() override;

    NeuralBackendKind GetKind() const override { return NeuralBackendKind::QualcommQnnHtp; }
    const char* GetName() const override { return "Qualcomm QNN HTP (NPU)"; }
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
