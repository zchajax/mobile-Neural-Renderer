#include "neural/OnnxRuntimeBackend.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <chrono>
#include <vector>

#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#if defined(MNR_ENABLE_DIRECTML) && MNR_ENABLE_DIRECTML
#include <dml_provider_factory.h>
#endif
#endif

namespace mnr {

struct OnnxRuntimeBackend::Impl {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    static Ort::Env& SharedEnv() {
        static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MobileNeuralRenderer");
        return env;
    }

    std::unique_ptr<Ort::Session> session;
    std::string inputName;
    std::string outputName;
    bool dmlProbedOk = false;
    std::string probeDetail;
#endif
};

OnnxRuntimeBackend::OnnxRuntimeBackend(bool preferDirectML)
    : mPreferDirectML(preferDirectML), mImpl(std::make_unique<Impl>()) {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    if (mPreferDirectML) {
#if defined(MNR_ENABLE_DIRECTML) && MNR_ENABLE_DIRECTML
        try {
            Ort::SessionOptions opts;
            opts.DisableMemPattern();
            opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            OrtStatus* st = OrtSessionOptionsAppendExecutionProvider_DML(opts, 0);
            if (st == nullptr) {
                mImpl->dmlProbedOk = true;
                mImpl->probeDetail = "DirectML EP ready";
            } else {
                const OrtApi& api = Ort::GetApi();
                mImpl->probeDetail = api.GetErrorMessage(st);
                api.ReleaseStatus(st);
                mImpl->dmlProbedOk = false;
            }
        } catch (const std::exception& e) {
            mImpl->dmlProbedOk = false;
            mImpl->probeDetail = e.what();
        }
#else
        mImpl->dmlProbedOk = false;
        mImpl->probeDetail = "Built without DirectML EP";
#endif
    } else {
        mImpl->probeDetail = "ONNX Runtime CPU EP ready";
    }
#endif
}

OnnxRuntimeBackend::~OnnxRuntimeBackend() {
    Unload();
}

NeuralBackendKind OnnxRuntimeBackend::GetKind() const {
    return mPreferDirectML ? NeuralBackendKind::OnnxRuntimeDirectML
                           : NeuralBackendKind::OnnxRuntimeCpu;
}

const char* OnnxRuntimeBackend::GetName() const {
    return mPreferDirectML ? "ONNX Runtime (DirectML NPU/GPU)"
                           : "ONNX Runtime (CPU Preview)";
}

bool OnnxRuntimeBackend::IsAvailable() const {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    if (mPreferDirectML) {
        return mImpl && mImpl->dmlProbedOk;
    }
    return true;
#else
    return false;
#endif
}

std::string OnnxRuntimeBackend::GetUnavailableReason() const {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    return mImpl ? mImpl->probeDetail : "Uninitialized";
#else
    return "ONNX Runtime SDK not linked on this target";
#endif
}

bool OnnxRuntimeBackend::LoadModel(const NeuralModelPackage& pkg, std::string& outError) {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    Unload();
    if (pkg.onnxPath.empty()) {
        outError = "Model package has empty onnxPath";
        return false;
    }

    std::vector<uint8_t> modelBytes;
    if (!FileSystem::ReadBinary(pkg.onnxPath, modelBytes) || modelBytes.empty()) {
        outError = "Cannot read ONNX model: " + pkg.onnxPath;
        return false;
    }

    try {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (mPreferDirectML) {
#if defined(MNR_ENABLE_DIRECTML) && MNR_ENABLE_DIRECTML
            opts.DisableMemPattern();
            opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            OrtStatus* st = OrtSessionOptionsAppendExecutionProvider_DML(opts, 0);
            if (st != nullptr) {
                const OrtApi& api = Ort::GetApi();
                outError = std::string("DirectML EP attach failed: ") + api.GetErrorMessage(st);
                api.ReleaseStatus(st);
                return false;
            }
#else
            outError = "DirectML EP not compiled";
            return false;
#endif
        } else {
            opts.SetIntraOpNumThreads(4);
            opts.SetInterOpNumThreads(1);
        }

        mImpl->session = std::make_unique<Ort::Session>(
            Impl::SharedEnv(), modelBytes.data(), modelBytes.size(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        auto inName = mImpl->session->GetInputNameAllocated(0, alloc);
        auto outName = mImpl->session->GetOutputNameAllocated(0, alloc);
        mImpl->inputName = inName ? std::string(inName.get()) : "input";
        mImpl->outputName = outName ? std::string(outName.get()) : "output";

        MNR_LOG_INFO("Loaded ONNX model '%s' (%zu KB) on %s (in='%s', out='%s')",
                     pkg.onnxPath.c_str(), modelBytes.size() / 1024, GetName(),
                     mImpl->inputName.c_str(), mImpl->outputName.c_str());
        return true;
    } catch (const std::exception& e) {
        outError = e.what();
        Unload();
        return false;
    }
#else
    (void)pkg;
    outError = GetUnavailableReason();
    return false;
#endif
}

bool OnnxRuntimeBackend::IsModelLoaded() const {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    return mImpl && mImpl->session != nullptr;
#else
    return false;
#endif
}

float OnnxRuntimeBackend::InferSync(const float* inputData,
                                    const NeuralTensorDesc& inputDesc,
                                    float* outputData,
                                    const NeuralTensorDesc& outputDesc,
                                    std::string& outError) {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    if (!mImpl || !mImpl->session) {
        outError = "ONNX session not loaded";
        return -1.0f;
    }
    try {
        auto t0 = std::chrono::steady_clock::now();

        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value inTensor = Ort::Value::CreateTensor<float>(
            memInfo, const_cast<float*>(inputData), inputDesc.ElementCount(),
            inputDesc.shape.data(), inputDesc.shape.size());
        Ort::Value outTensor = Ort::Value::CreateTensor<float>(
            memInfo, outputData, outputDesc.ElementCount(),
            outputDesc.shape.data(), outputDesc.shape.size());

        const char* inNames[1] = {mImpl->inputName.c_str()};
        const char* outNames[1] = {mImpl->outputName.c_str()};

        mImpl->session->Run(Ort::RunOptions{nullptr}, inNames, &inTensor, 1, outNames, &outTensor, 1);

        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<float, std::milli>(t1 - t0).count();
    } catch (const std::exception& e) {
        outError = e.what();
        return -1.0f;
    }
#else
    (void)inputData; (void)inputDesc; (void)outputData; (void)outputDesc;
    outError = GetUnavailableReason();
    return -1.0f;
#endif
}

void OnnxRuntimeBackend::Unload() {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    if (mImpl) {
        mImpl->session.reset();
    }
#endif
}

} // namespace mnr
