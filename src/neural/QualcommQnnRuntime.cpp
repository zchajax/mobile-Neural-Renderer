#include "neural/QualcommQnnRuntime.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(MNR_PLATFORM_ANDROID)
#include <dlfcn.h>
#endif

#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
#include <QnnInterface.h>
#include <System/QnnSystemInterface.h>
#include <HTP/QnnHtpDevice.h>
#include <HTP/QnnHtpPerfInfrastructure.h>
#endif

namespace mnr {

#if defined(MNR_PLATFORM_ANDROID)
namespace {

// Process-lifetime cached library probe: never dlclose() Qualcomm FastRPC/HTP libs to avoid driver teardown crashes
struct QnnLibCache {
    void* htpHandle = nullptr;
    void* sysHandle = nullptr;
    std::string htpPath;
};

const QnnLibCache& GetQnnLibCache() {
    static QnnLibCache cache = []() {
        QnnLibCache c{};
        static constexpr const char* kHtpPaths[] = {
            "libQnnHtp.so",
            "/vendor/lib64/libQnnHtp.so",
            "/odm/lib64/libQnnHtp.so"
        };
        for (const char* p : kHtpPaths) {
            void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
            if (h) {
                c.htpHandle = h;
                c.htpPath = p;
                break;
            }
        }
#if defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
        if (c.htpHandle) {
            static constexpr const char* kSysPaths[] = {
                "libQnnSystem.so",
                "/vendor/lib64/libQnnSystem.so",
                "/odm/lib64/libQnnSystem.so"
            };
            for (const char* p : kSysPaths) {
                void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
                if (h) {
                    c.sysHandle = h;
                    break;
                }
            }
        }
#endif
        return c;
    }();
    return cache;
}

} // namespace
#endif

struct QualcommQnnRuntime::Impl {
    std::mutex mutex;
    mutable std::mutex detailMutex;
    bool htpLibFound = false;
    bool loaded = false;
    std::string htpLibPath;
    std::string availableDetail;
    std::string unavailableReason;
    std::string activeDeviceDetail;

#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
    void* htpLib = nullptr;
    void* sysLib = nullptr;
    const QNN_INTERFACE_VER_TYPE* qnn = nullptr;
    const QNN_SYSTEM_INTERFACE_VER_TYPE* qnnSys = nullptr;
    Qnn_LogHandle_t logHandle = nullptr;
    Qnn_BackendHandle_t backendHandle = nullptr;
    Qnn_DeviceHandle_t deviceHandle = nullptr;
    Qnn_ContextHandle_t contextHandle = nullptr;
    Qnn_GraphHandle_t graphHandle = nullptr;
    std::string inputTensorName;
    std::string outputTensorName;
    uint32_t inputTensorId = 0;
    uint32_t outputTensorId = 0;
    Qnn_DataType_t inputDataType = QNN_DATATYPE_FLOAT_16;
    Qnn_DataType_t outputDataType = QNN_DATATYPE_FLOAT_16;
    std::vector<uint32_t> inDims;
    std::vector<uint32_t> outDims;
    bool useFp16 = true;
    bool useNhwc = true;
    size_t inBytes = 0;
    size_t outBytes = 0;

    void ReleaseLocked() {
        if (qnn) {
            if (contextHandle && qnn->contextFree) {
                qnn->contextFree(contextHandle, nullptr);
                contextHandle = nullptr;
            }
            graphHandle = nullptr;
            if (deviceHandle && qnn->deviceFree) {
                qnn->deviceFree(deviceHandle);
                deviceHandle = nullptr;
            }
            if (backendHandle && qnn->backendFree) {
                qnn->backendFree(backendHandle);
                backendHandle = nullptr;
            }
            if (logHandle && qnn->logFree) {
                qnn->logFree(logHandle);
                logHandle = nullptr;
            }
        }
        inputTensorId = 0;
        outputTensorId = 0;
        loaded = false;
        std::lock_guard<std::mutex> dLock(detailMutex);
        activeDeviceDetail.clear();
    }
#endif
};

QualcommQnnRuntime::QualcommQnnRuntime() : mImpl(std::make_unique<Impl>()) {
#if defined(MNR_PLATFORM_ANDROID)
    const QnnLibCache& cache = GetQnnLibCache();
    if (cache.htpHandle) {
        mImpl->htpLibFound = true;
        mImpl->htpLibPath = cache.htpPath;
#if defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
        mImpl->htpLib = cache.htpHandle;
        mImpl->sysLib = cache.sysHandle;
        if (!mImpl->sysLib) {
            mImpl->unavailableReason = "Found " + mImpl->htpLibPath + " but missing libQnnSystem.so";
        } else {
            mImpl->availableDetail = "Qualcomm QNN HTP (" + mImpl->htpLibPath + ")";
        }
#else
        mImpl->unavailableReason =
            "Found " + mImpl->htpLibPath +
            " (build with -DMNR_QNN_SDK_DIR=... for native .bin; Auto uses Zero-Copy NNAPI qti-htp)";
#endif
    } else {
        mImpl->unavailableReason = "Qualcomm libQnnHtp.so not present on device";
    }
#else
    mImpl->unavailableReason = "Android Qualcomm Snapdragon only";
#endif
}

QualcommQnnRuntime::~QualcommQnnRuntime() {
    Unload();
}

bool QualcommQnnRuntime::IsAvailable() const {
#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
    return mImpl && mImpl->htpLibFound && mImpl->sysLib != nullptr;
#else
    return false;
#endif
}

std::string QualcommQnnRuntime::GetUnavailableReason() const {
    return mImpl ? mImpl->unavailableReason : "Uninitialized";
}

std::string QualcommQnnRuntime::GetAvailableDetail() const {
    return (mImpl && !mImpl->availableDetail.empty()) ? mImpl->availableDetail : "Ready";
}

std::string QualcommQnnRuntime::GetActiveDeviceDetail() const {
    if (!mImpl) return {};
    std::lock_guard<std::mutex> dLock(mImpl->detailMutex);
    return mImpl->activeDeviceDetail;
}

bool QualcommQnnRuntime::IsModelLoaded() const {
    if (!mImpl) return false;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    return mImpl->loaded;
}

NeuralTensorSpec QualcommQnnRuntime::GetPreferredInputSpec() const {
#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
    if (!mImpl) return {};
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    if (!mImpl->loaded) return {};
    return {
        mImpl->useFp16 ? NeuralDType::Float16 : NeuralDType::Float32,
        mImpl->useNhwc ? NeuralTensorLayout::NHWC : NeuralTensorLayout::NCHW,
        false
    };
#else
    return {};
#endif
}

NeuralTensorSpec QualcommQnnRuntime::GetPreferredOutputSpec() const {
    return GetPreferredInputSpec();
}

bool QualcommQnnRuntime::SupportsZeroCopyHandles() const {
    return false;
}

bool QualcommQnnRuntime::BindZeroCopySlots(const std::vector<NeuralBufferView>&,
                                           const std::vector<NeuralBufferView>&,
                                           std::string& outError) {
    outError = "QNN context binary uses direct host/HTP buffers";
    return false;
}

void QualcommQnnRuntime::UnbindZeroCopySlots() {}

bool QualcommQnnRuntime::LoadModel(const NeuralModelPackage& pkg, std::string& outError) {
#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    mImpl->ReleaseLocked();

    if (!mImpl->htpLib || !mImpl->sysLib) {
        outError = mImpl->unavailableReason;
        return false;
    }
    if (pkg.qnnBinPath.empty()) {
        outError = "Model package has no QNN HTP context binary (.bin)";
        return false;
    }
    if (pkg.inputDesc.shape[1] <= 0 || pkg.inputDesc.shape[2] <= 0 || pkg.inputDesc.shape[3] <= 0 ||
        pkg.outputDesc.shape[1] <= 0 || pkg.outputDesc.shape[2] <= 0 || pkg.outputDesc.shape[3] <= 0) {
        outError = "Invalid tensor shape passed to QualcommQnnRuntime::LoadModel";
        return false;
    }

    std::vector<uint8_t> binData;
    if (!FileSystem::ReadBinary(pkg.qnnBinPath, binData) || binData.empty()) {
        outError = "QNN context binary not found: " + pkg.qnnBinPath + " (export with python/export_mobile_npu.py)";
        return false;
    }

    using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
    auto getProviders = reinterpret_cast<GetProvidersFn>(dlsym(mImpl->htpLib, "QnnInterface_getProviders"));
    using GetSysProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
    auto getSysProviders = reinterpret_cast<GetSysProvidersFn>(dlsym(mImpl->sysLib, "QnnSystemInterface_getProviders"));
    if (!getProviders || !getSysProviders) {
        outError = "Missing QnnInterface_getProviders / QnnSystemInterface_getProviders";
        return false;
    }

    const QnnInterface_t** providers = nullptr;
    uint32_t numProviders = 0;
    if (getProviders(&providers, &numProviders) != QNN_SUCCESS || !providers || numProviders == 0) {
        outError = "QnnInterface_getProviders returned no HTP providers";
        return false;
    }
    const QNN_INTERFACE_VER_TYPE* iface = nullptr;
    for (uint32_t i = 0; i < numProviders; ++i) {
        if (providers[i] && providers[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR) {
            iface = &providers[i]->QNN_INTERFACE_VER_NAME;
            break;
        }
    }

    const QnnSystemInterface_t** sysProviders = nullptr;
    uint32_t numSysProviders = 0;
    const QNN_SYSTEM_INTERFACE_VER_TYPE* sysIface = nullptr;
    if (getSysProviders(&sysProviders, &numSysProviders) == QNN_SUCCESS && sysProviders) {
        for (uint32_t i = 0; i < numSysProviders; ++i) {
            if (sysProviders[i] && sysProviders[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR) {
                sysIface = &sysProviders[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
                break;
            }
        }
    }
    if (!iface || !sysIface) {
        outError = "No matching QNN / QnnSystem API provider found";
        return false;
    }
    mImpl->qnn = iface;
    mImpl->qnnSys = sysIface;

    // Inspect serialized context binary metadata via QnnSystemContext_getBinaryInfo to obtain the exact
    // graph name, tensor IDs, dimensions, and data types required by QnnGraph_execute.
    QnnSystemContext_Handle_t sysCtx = nullptr;
    const QnnSystemContext_BinaryInfo_t* binInfo = nullptr;
    Qnn_ContextBinarySize_t binInfoSize = 0;
    if (sysIface->systemContextCreate(&sysCtx) != QNN_SUCCESS ||
        sysIface->systemContextGetBinaryInfo(sysCtx, binData.data(),
                                             static_cast<Qnn_ContextBinarySize_t>(binData.size()),
                                             &binInfo, &binInfoSize) != QNN_SUCCESS ||
        !binInfo || binInfo->version != QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1 ||
        binInfo->contextBinaryInfoV1.numGraphs == 0 || !binInfo->contextBinaryInfoV1.graphs) {
        if (sysCtx && sysIface->systemContextFree) sysIface->systemContextFree(sysCtx);
        outError = "QnnSystemContext_getBinaryInfo failed for " + pkg.qnnBinPath;
        return false;
    }

    const QnnSystemContext_GraphInfo_t& gWrap = binInfo->contextBinaryInfoV1.graphs[0];
    if (gWrap.version != QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
        sysIface->systemContextFree(sysCtx);
        outError = "Unsupported QNN graph info version";
        return false;
    }
    const QnnSystemContext_GraphInfoV1_t& gInfo = gWrap.graphInfoV1;
    if (!gInfo.graphName || gInfo.numGraphInputs < 1 || gInfo.numGraphOutputs < 1 ||
        !gInfo.graphInputs || !gInfo.graphOutputs ||
        !gInfo.graphInputs[0].v1.dimensions || gInfo.graphInputs[0].v1.rank != 4 ||
        !gInfo.graphOutputs[0].v1.dimensions || gInfo.graphOutputs[0].v1.rank != 4) {
        sysIface->systemContextFree(sysCtx);
        outError = "Serialized QNN graph missing valid 4D input/output tensor descriptors";
        return false;
    }

    const std::string graphName = gInfo.graphName;
    const Qnn_TensorV1_t& inMeta = gInfo.graphInputs[0].v1;
    const Qnn_TensorV1_t& outMeta = gInfo.graphOutputs[0].v1;
    mImpl->inputTensorId = inMeta.id;
    mImpl->outputTensorId = outMeta.id;
    mImpl->inputTensorName = inMeta.name ? inMeta.name : "input";
    mImpl->outputTensorName = outMeta.name ? outMeta.name : "output";
    mImpl->inputDataType = inMeta.dataType;
    mImpl->outputDataType = outMeta.dataType;
    mImpl->inDims.assign(inMeta.dimensions, inMeta.dimensions + inMeta.rank);
    mImpl->outDims.assign(outMeta.dimensions, outMeta.dimensions + outMeta.rank);
    sysIface->systemContextFree(sysCtx);

    const uint32_t reqCIn = static_cast<uint32_t>(pkg.inputDesc.shape[1]);
    const uint32_t reqH = static_cast<uint32_t>(pkg.inputDesc.shape[2]);
    const uint32_t reqW = static_cast<uint32_t>(pkg.inputDesc.shape[3]);
    const uint32_t reqCOut = static_cast<uint32_t>(pkg.outputDesc.shape[1]);
    const bool isNhwc = (mImpl->inDims[0] == 1 && mImpl->inDims[1] == reqH &&
                         mImpl->inDims[2] == reqW && mImpl->inDims[3] == reqCIn &&
                         mImpl->outDims[0] == 1 && mImpl->outDims[1] == reqH &&
                         mImpl->outDims[2] == reqW && mImpl->outDims[3] == reqCOut);
    const bool isNchw = (mImpl->inDims[0] == 1 && mImpl->inDims[1] == reqCIn &&
                         mImpl->inDims[2] == reqH && mImpl->inDims[3] == reqW &&
                         mImpl->outDims[0] == 1 && mImpl->outDims[1] == reqCOut &&
                         mImpl->outDims[2] == reqH && mImpl->outDims[3] == reqW);
    if (!isNhwc && !isNchw) {
        outError = "QNN context binary static shape does not match active GI grid " +
                   std::to_string(reqW) + "x" + std::to_string(reqH);
        return false;
    }
    mImpl->useNhwc = isNhwc;

    if ((mImpl->inputDataType != QNN_DATATYPE_FLOAT_16 && mImpl->inputDataType != QNN_DATATYPE_FLOAT_32) ||
        mImpl->inputDataType != mImpl->outputDataType) {
        outError = "Unsupported QNN binary tensor dtype (expected matching FP16 or FP32)";
        return false;
    }
    if (mImpl->inputDataType == QNN_DATATYPE_FLOAT_32 && mImpl->useNhwc) {
        outError = "Unsupported QNN FP32 NHWC binary (export FP16 NHWC or FP32 NCHW)";
        return false;
    }

    if (iface->backendCreate(nullptr, nullptr, &mImpl->backendHandle) != QNN_SUCCESS) {
        outError = "QnnBackend_create failed";
        mImpl->ReleaseLocked();
        return false;
    }
    if (iface->deviceCreate && iface->deviceCreate(nullptr, nullptr, &mImpl->deviceHandle) != QNN_SUCCESS) {
        mImpl->deviceHandle = nullptr;
    }
    if (iface->contextCreateFromBinary(mImpl->backendHandle, mImpl->deviceHandle, nullptr,
                                       binData.data(), static_cast<Qnn_ContextBinarySize_t>(binData.size()),
                                       &mImpl->contextHandle, nullptr) != QNN_SUCCESS) {
        outError = "QnnContext_createFromBinary failed for " + pkg.qnnBinPath;
        mImpl->ReleaseLocked();
        return false;
    }
    if (iface->graphRetrieve(mImpl->contextHandle, graphName.c_str(), &mImpl->graphHandle) != QNN_SUCCESS) {
        outError = "QnnGraph_retrieve('" + graphName + "') failed";
        mImpl->ReleaseLocked();
        return false;
    }

    mImpl->useFp16 = (mImpl->inputDataType == QNN_DATATYPE_FLOAT_16);
    const size_t elemBytes = mImpl->useFp16 ? sizeof(uint16_t) : sizeof(float);
    size_t inElems = 1, outElems = 1;
    for (uint32_t d : mImpl->inDims) inElems *= d;
    for (uint32_t d : mImpl->outDims) outElems *= d;
    mImpl->inBytes = inElems * elemBytes;
    mImpl->outBytes = outElems * elemBytes;
    mImpl->loaded = true;
    {
        std::lock_guard<std::mutex> dLock(mImpl->detailMutex);
        mImpl->activeDeviceDetail = std::string("Qualcomm QNN HTP (") +
                                    (mImpl->useFp16 ? "FP16 " : "FP32 ") +
                                    (mImpl->useNhwc ? "NHWC" : "NCHW") + ", " + graphName + ")";
    }
    MNR_LOG_INFO("Loaded Qualcomm QNN HTP context binary %s (graph='%s', inId=%u, outId=%u)",
                 pkg.qnnBinPath.c_str(), graphName.c_str(), mImpl->inputTensorId, mImpl->outputTensorId);
    return true;
#else
    (void)pkg;
    outError = GetUnavailableReason();
    return false;
#endif
}

float QualcommQnnRuntime::InferBuffersSync(const NeuralBufferView& input,
                                           NeuralBufferView& output,
                                           std::string& outError) {
#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    if (!mImpl->loaded || !mImpl->qnn || !mImpl->graphHandle) {
        outError = "Qualcomm QNN HTP model not loaded";
        return -1.0f;
    }
    if (!input.hostPtr || !output.hostPtr) {
        outError = "Null buffer pointer passed to QualcommQnnRuntime";
        return -1.0f;
    }
    const NeuralDType expectDtype = mImpl->useFp16 ? NeuralDType::Float16 : NeuralDType::Float32;
    const NeuralTensorLayout expectLayout = mImpl->useNhwc ? NeuralTensorLayout::NHWC : NeuralTensorLayout::NCHW;
    if (input.desc.dtype != expectDtype || output.desc.dtype != expectDtype ||
        input.desc.layout != expectLayout || output.desc.layout != expectLayout ||
        input.byteSize < mImpl->inBytes || output.byteSize < mImpl->outBytes) {
        outError = "QualcommQnnRuntime tensor format/size mismatch";
        return -1.0f;
    }
    const auto t0 = std::chrono::steady_clock::now();

    Qnn_Tensor_t inTensor = QNN_TENSOR_INIT;
    inTensor.version = QNN_TENSOR_VERSION_1;
    inTensor.v1.id = mImpl->inputTensorId;
    inTensor.v1.name = mImpl->inputTensorName.c_str();
    inTensor.v1.type = QNN_TENSOR_TYPE_APP_WRITE;
    inTensor.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    inTensor.v1.dataType = mImpl->inputDataType;
    inTensor.v1.rank = static_cast<uint32_t>(mImpl->inDims.size());
    inTensor.v1.dimensions = mImpl->inDims.data();
    inTensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
    inTensor.v1.clientBuf = {input.hostPtr, static_cast<uint32_t>(mImpl->inBytes)};

    Qnn_Tensor_t outTensor = QNN_TENSOR_INIT;
    outTensor.version = QNN_TENSOR_VERSION_1;
    outTensor.v1.id = mImpl->outputTensorId;
    outTensor.v1.name = mImpl->outputTensorName.c_str();
    outTensor.v1.type = QNN_TENSOR_TYPE_APP_READ;
    outTensor.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    outTensor.v1.dataType = mImpl->outputDataType;
    outTensor.v1.rank = static_cast<uint32_t>(mImpl->outDims.size());
    outTensor.v1.dimensions = mImpl->outDims.data();
    outTensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
    outTensor.v1.clientBuf = {output.hostPtr, static_cast<uint32_t>(mImpl->outBytes)};

    if (mImpl->qnn->graphExecute(mImpl->graphHandle, &inTensor, 1, &outTensor, 1, nullptr, nullptr) != QNN_SUCCESS) {
        outError = "QnnGraph_execute failed on Qualcomm HTP";
        return -1.0f;
    }
    return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
#else
    (void)input; (void)output;
    outError = GetUnavailableReason();
    return -1.0f;
#endif
}

float QualcommQnnRuntime::InferSync(const float* inputData, const NeuralTensorDesc& inputDesc,
                                    float* outputData, const NeuralTensorDesc& outputDesc,
                                    std::string& outError) {
    NeuralBufferView inV{const_cast<float*>(inputData), nullptr, inputDesc.ByteSize(), 0, inputDesc};
    NeuralBufferView outV{outputData, nullptr, outputDesc.ByteSize(), 0, outputDesc};
    return InferBuffersSync(inV, outV, outError);
}

void QualcommQnnRuntime::Unload() {
#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
    if (!mImpl) return;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    mImpl->ReleaseLocked();
#else
    if (mImpl) {
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        mImpl->loaded = false;
    }
#endif
}

} // namespace mnr
