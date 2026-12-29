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
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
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
        const size_t numIn = mImpl->session->GetInputCount();
        const size_t numOut = mImpl->session->GetOutputCount();
        mImpl->inputNames.clear();
        mImpl->outputNames.clear();
        mImpl->inputNames.reserve(numIn);
        mImpl->outputNames.reserve(numOut);
        for (size_t i = 0; i < numIn; ++i) {
            auto nm = mImpl->session->GetInputNameAllocated(i, alloc);
            mImpl->inputNames.push_back(nm ? std::string(nm.get()) : ("input_" + std::to_string(i)));
        }
        for (size_t i = 0; i < numOut; ++i) {
            auto nm = mImpl->session->GetOutputNameAllocated(i, alloc);
            mImpl->outputNames.push_back(nm ? std::string(nm.get()) : ("output_" + std::to_string(i)));
        }
        mImpl->inputName = !mImpl->inputNames.empty() ? mImpl->inputNames[0] : "input";
        mImpl->outputName = !mImpl->outputNames.empty() ? mImpl->outputNames[0] : "output";

        MNR_LOG_INFO("Loaded ONNX model '%s' (%zu KB) on %s (inputs=%zu '%s', outputs=%zu '%s')",
                     pkg.onnxPath.c_str(), modelBytes.size() / 1024, GetName(),
                     numIn, mImpl->inputName.c_str(), numOut, mImpl->outputName.c_str());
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

float OnnxRuntimeBackend::InferNamedSync(const std::vector<NamedTensorView>& inputs,
                                         std::vector<NamedTensorView>& outputs,
                                         std::string& outError) {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    if (!mImpl || !mImpl->session) {
        outError = "ONNX session not loaded";
        return -1.0f;
    }
    if (inputs.empty() || outputs.empty()) {
        outError = "ONNX InferNamedSync requires at least 1 input and 1 output tensor";
        return -1.0f;
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        auto makeOrtTensor = [&](const NamedTensorView& tv, const char* role, size_t idx, Ort::Value& outVal) -> bool {
            if (!tv.hostPtr) {
                outError = std::string("ONNX ") + role + "[" + std::to_string(idx) + "] has null hostPtr";
                return false;
            }
            if (!tv.desc.HasValidShape()) {
                outError = std::string("ONNX ") + role + "[" + std::to_string(idx) + "] has invalid shape/rank";
                return false;
            }
            const size_t reqBytes = tv.desc.ByteSize();
            if (reqBytes == 0 || tv.byteSize < reqBytes) {
                outError = std::string("ONNX ") + role + "[" + std::to_string(idx) + "] buffer too small";
                return false;
            }
            const size_t elemCount = tv.desc.ElementCount();
            const uint32_t rank = tv.desc.EffectiveRank();
            switch (tv.desc.dtype) {
                case NeuralDType::Float32:
                    outVal = Ort::Value::CreateTensor<float>(
                        memInfo, static_cast<float*>(tv.hostPtr), elemCount, tv.desc.shape.data(), rank);
                    return true;
                case NeuralDType::Float16:
                    outVal = Ort::Value::CreateTensor<Ort::Float16_t>(
                        memInfo, static_cast<Ort::Float16_t*>(tv.hostPtr), elemCount, tv.desc.shape.data(), rank);
                    return true;
                case NeuralDType::Int8:
                    outVal = Ort::Value::CreateTensor<int8_t>(
                        memInfo, static_cast<int8_t*>(tv.hostPtr), elemCount, tv.desc.shape.data(), rank);
                    return true;
                case NeuralDType::Int4:
                default:
                    outError = std::string("ONNX ") + role + "[" + std::to_string(idx) + "] unsupported dtype";
                    return false;
            }
        };

        std::vector<Ort::Value> inTensors;
        std::vector<const char*> inNames;
        inTensors.reserve(inputs.size());
        inNames.reserve(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            Ort::Value val{nullptr};
            if (!makeOrtTensor(inputs[i], "input", i, val)) return -1.0f;
            const std::string& resolved = !inputs[i].name.empty()
                                              ? inputs[i].name
                                              : (!inputs[i].desc.name.empty()
                                                     ? inputs[i].desc.name
                                                     : (i < mImpl->inputNames.size() ? mImpl->inputNames[i] : mImpl->inputName));
            inNames.push_back(resolved.c_str());
            inTensors.push_back(std::move(val));
        }

        std::vector<Ort::Value> outTensors;
        std::vector<const char*> outNames;
        outTensors.reserve(outputs.size());
        outNames.reserve(outputs.size());
        for (size_t i = 0; i < outputs.size(); ++i) {
            Ort::Value val{nullptr};
            if (!makeOrtTensor(outputs[i], "output", i, val)) return -1.0f;
            const std::string& resolved = !outputs[i].name.empty()
                                              ? outputs[i].name
                                              : (!outputs[i].desc.name.empty()
                                                     ? outputs[i].desc.name
                                                     : (i < mImpl->outputNames.size() ? mImpl->outputNames[i] : mImpl->outputName));
            outNames.push_back(resolved.c_str());
            outTensors.push_back(std::move(val));
        }

        mImpl->session->Run(Ort::RunOptions{nullptr},
                            inNames.data(), inTensors.data(), inTensors.size(),
                            outNames.data(), outTensors.data(), outTensors.size());

        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<float, std::milli>(t1 - t0).count();
    } catch (const std::exception& e) {
        outError = e.what();
        return -1.0f;
    }
#else
    (void)inputs; (void)outputs;
    outError = GetUnavailableReason();
    return -1.0f;
#endif
}

float OnnxRuntimeBackend::InferSync(const float* inputData,
                                    const NeuralTensorDesc& inputDesc,
                                    float* outputData,
                                    const NeuralTensorDesc& outputDesc,
                                    std::string& outError) {
#if defined(MNR_ENABLE_ONNXRUNTIME) && MNR_ENABLE_ONNXRUNTIME
    if (inputDesc.dtype != NeuralDType::Float32 || outputDesc.dtype != NeuralDType::Float32) {
        outError = "ONNX InferSync requires Float32 input and output descriptors";
        return -1.0f;
    }
    NamedTensorView inV{};
    inV.name = (mImpl && !mImpl->inputName.empty()) ? mImpl->inputName : inputDesc.name;
    inV.hostPtr = const_cast<float*>(inputData);
    inV.byteSize = inputDesc.ByteSize();
    inV.desc = inputDesc;

    NamedTensorView outV{};
    outV.name = (mImpl && !mImpl->outputName.empty()) ? mImpl->outputName : outputDesc.name;
    outV.hostPtr = outputData;
    outV.byteSize = outputDesc.ByteSize();
    outV.desc = outputDesc;

    std::vector<NamedTensorView> ins{inV};
    std::vector<NamedTensorView> outs{outV};
    return InferNamedSync(ins, outs, outError);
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
        mImpl->inputNames.clear();
        mImpl->outputNames.clear();
        mImpl->inputName.clear();
        mImpl->outputName.clear();
    }
#endif
}

} // namespace mnr
