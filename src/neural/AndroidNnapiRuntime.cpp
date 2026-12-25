#include "neural/AndroidNnapiRuntime.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(MNR_PLATFORM_ANDROID)
#include <android/NeuralNetworks.h>
#include <android/hardware_buffer.h>
#include <android/sharedmem.h>
#include <dlfcn.h>
#include <glm/gtc/packing.hpp>
#include <sys/mman.h>
#include <unistd.h>

// NDK <= r21 with __ANDROID_API__ < 29 omits opaque API 29 struct forward declarations;
// repeating identical typedefs is valid C++17 and keeps dlopen/dlsym portable across NDK r21..r27+.
typedef struct ANeuralNetworksDevice ANeuralNetworksDevice;
typedef struct ANeuralNetworksBurst ANeuralNetworksBurst;
#endif

namespace mnr {

#if defined(MNR_PLATFORM_ANDROID)

namespace {

// Dynamically resolved NNAPI C API (zero link-time minSdk coupling, zero NDK stub .so bundling)
struct NnapiApi {
    bool loaded = false;
    std::string loadError;

    int (*getDeviceCount)(uint32_t*) = nullptr;
    int (*getDevice)(uint32_t, ANeuralNetworksDevice**) = nullptr;
    int (*deviceGetName)(const ANeuralNetworksDevice*, const char**) = nullptr;
    int (*deviceGetType)(const ANeuralNetworksDevice*, int32_t*) = nullptr;
    int (*deviceGetVersion)(const ANeuralNetworksDevice*, const char**) = nullptr;
    int (*deviceGetFeatureLevel)(const ANeuralNetworksDevice*, int64_t*) = nullptr;

    int (*modelCreate)(ANeuralNetworksModel**) = nullptr;
    void (*modelFree)(ANeuralNetworksModel*) = nullptr;
    int (*modelAddOperand)(ANeuralNetworksModel*, const ANeuralNetworksOperandType*) = nullptr;
    int (*modelSetOperandValue)(ANeuralNetworksModel*, int32_t, const void*, size_t) = nullptr;
    int (*modelSetOperandValueFromMemory)(ANeuralNetworksModel*, int32_t,
                                          const ANeuralNetworksMemory*, size_t, size_t) = nullptr;
    int (*modelAddOperation)(ANeuralNetworksModel*, ANeuralNetworksOperationType,
                             uint32_t, const uint32_t*, uint32_t, const uint32_t*) = nullptr;
    int (*modelIdentifyInputsAndOutputs)(ANeuralNetworksModel*, uint32_t, const uint32_t*,
                                         uint32_t, const uint32_t*) = nullptr;
    int (*modelRelaxFp32ToFp16)(ANeuralNetworksModel*, bool) = nullptr;
    int (*modelFinish)(ANeuralNetworksModel*) = nullptr;
    int (*modelGetSupportedOpsForDevices)(const ANeuralNetworksModel*,
                                          const ANeuralNetworksDevice* const*,
                                          uint32_t, bool*) = nullptr;

    int (*compilationCreateForDevices)(ANeuralNetworksModel*,
                                       const ANeuralNetworksDevice* const*,
                                       uint32_t, ANeuralNetworksCompilation**) = nullptr;
    void (*compilationFree)(ANeuralNetworksCompilation*) = nullptr;
    int (*compilationSetPreference)(ANeuralNetworksCompilation*, int32_t) = nullptr;
    int (*compilationFinish)(ANeuralNetworksCompilation*) = nullptr;

    int (*memoryCreateFromFd)(size_t, int, int, size_t, ANeuralNetworksMemory**) = nullptr;
    int (*memoryCreateFromAhb)(const AHardwareBuffer*, ANeuralNetworksMemory**) = nullptr; // API 29+ zero-copy AHB
    void (*memoryFree)(ANeuralNetworksMemory*) = nullptr;

    int (*burstCreate)(ANeuralNetworksCompilation*, ANeuralNetworksBurst**) = nullptr;
    void (*burstFree)(ANeuralNetworksBurst*) = nullptr;

    int (*executionCreate)(ANeuralNetworksCompilation*, ANeuralNetworksExecution**) = nullptr;
    void (*executionFree)(ANeuralNetworksExecution*) = nullptr;
    int (*executionSetInputFromMemory)(ANeuralNetworksExecution*, int32_t,
                                       const ANeuralNetworksOperandType*,
                                       const ANeuralNetworksMemory*, size_t, size_t) = nullptr;
    int (*executionSetOutputFromMemory)(ANeuralNetworksExecution*, int32_t,
                                        const ANeuralNetworksOperandType*,
                                        const ANeuralNetworksMemory*, size_t, size_t) = nullptr;
    int (*executionCompute)(ANeuralNetworksExecution*) = nullptr;
    int (*executionBurstCompute)(ANeuralNetworksExecution*, ANeuralNetworksBurst*) = nullptr;
    int (*executionSetReusable)(ANeuralNetworksExecution*, bool) = nullptr; // Optional (API 31 / FL 5+)
};

const NnapiApi& GetNnapiApi() {
    static NnapiApi api = []() {
        NnapiApi a{};
        // Process-lifetime handle: intentionally never dlclose() so driver threads cannot crash on exit
        void* handle = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            const char* err = dlerror();
            a.loadError = err ? std::string("dlopen(libneuralnetworks.so) failed: ") + err
                              : "libneuralnetworks.so unavailable on this Android build";
            return a;
        }

        auto loadSym = [&](auto& fn, const char* sym, bool required = true) -> bool {
            void* p = dlsym(handle, sym);
            if (!p) {
                if (required && a.loadError.empty()) {
                    a.loadError = std::string("Missing NNAPI API 29+ symbol: ") + sym;
                }
                return false;
            }
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
            return true;
        };

        bool ok = true;
        ok &= loadSym(a.getDeviceCount, "ANeuralNetworks_getDeviceCount");
        ok &= loadSym(a.getDevice, "ANeuralNetworks_getDevice");
        ok &= loadSym(a.deviceGetName, "ANeuralNetworksDevice_getName");
        ok &= loadSym(a.deviceGetType, "ANeuralNetworksDevice_getType");
        ok &= loadSym(a.deviceGetVersion, "ANeuralNetworksDevice_getVersion");
        ok &= loadSym(a.deviceGetFeatureLevel, "ANeuralNetworksDevice_getFeatureLevel");

        ok &= loadSym(a.modelCreate, "ANeuralNetworksModel_create");
        ok &= loadSym(a.modelFree, "ANeuralNetworksModel_free");
        ok &= loadSym(a.modelAddOperand, "ANeuralNetworksModel_addOperand");
        ok &= loadSym(a.modelSetOperandValue, "ANeuralNetworksModel_setOperandValue");
        ok &= loadSym(a.modelSetOperandValueFromMemory, "ANeuralNetworksModel_setOperandValueFromMemory");
        ok &= loadSym(a.modelAddOperation, "ANeuralNetworksModel_addOperation");
        ok &= loadSym(a.modelIdentifyInputsAndOutputs, "ANeuralNetworksModel_identifyInputsAndOutputs");
        ok &= loadSym(a.modelRelaxFp32ToFp16, "ANeuralNetworksModel_relaxComputationFloat32toFloat16");
        ok &= loadSym(a.modelFinish, "ANeuralNetworksModel_finish");
        ok &= loadSym(a.modelGetSupportedOpsForDevices, "ANeuralNetworksModel_getSupportedOperationsForDevices");

        ok &= loadSym(a.compilationCreateForDevices, "ANeuralNetworksCompilation_createForDevices");
        ok &= loadSym(a.compilationFree, "ANeuralNetworksCompilation_free");
        ok &= loadSym(a.compilationSetPreference, "ANeuralNetworksCompilation_setPreference");
        ok &= loadSym(a.compilationFinish, "ANeuralNetworksCompilation_finish");

        ok &= loadSym(a.memoryCreateFromFd, "ANeuralNetworksMemory_createFromFd");
        loadSym(a.memoryCreateFromAhb, "ANeuralNetworksMemory_createFromAHardwareBuffer", false);
        ok &= loadSym(a.memoryFree, "ANeuralNetworksMemory_free");

        ok &= loadSym(a.burstCreate, "ANeuralNetworksBurst_create");
        ok &= loadSym(a.burstFree, "ANeuralNetworksBurst_free");

        ok &= loadSym(a.executionCreate, "ANeuralNetworksExecution_create");
        ok &= loadSym(a.executionFree, "ANeuralNetworksExecution_free");
        ok &= loadSym(a.executionSetInputFromMemory, "ANeuralNetworksExecution_setInputFromMemory");
        ok &= loadSym(a.executionSetOutputFromMemory, "ANeuralNetworksExecution_setOutputFromMemory");
        ok &= loadSym(a.executionCompute, "ANeuralNetworksExecution_compute");
        ok &= loadSym(a.executionBurstCompute, "ANeuralNetworksExecution_burstCompute");

        // Optional Android 12+ (API 31 / Feature Level 5) reusable execution
        loadSym(a.executionSetReusable, "ANeuralNetworksExecution_setReusable", false);

        a.loaded = ok;
        return a;
    }();
    return api;
}

struct NnapiAcceleratorInfo {
    ANeuralNetworksDevice* device = nullptr;
    std::string name;
    std::string version;
    int64_t featureLevel = 0;
    int priorityScore = 0;
};

int ScoreAcceleratorName(const std::string& rawName) {
    std::string s = rawName;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    // Prefer dedicated unified NPU compilers (MediaTek Neuron APU 8.0 / Qualcomm HTP / EdgeTPU)
    if (s.find("mtk-neuron") != std::string::npos ||
        s.find("qti-htp") != std::string::npos ||
        s.find("edgetpu") != std::string::npos ||
        s.find("samsung-npu") != std::string::npos) {
        return 100;
    }
    if (s.find("mtk-mdla") != std::string::npos ||
        s.find("mdla") != std::string::npos ||
        s.find("htp") != std::string::npos ||
        s.find("npu") != std::string::npos ||
        s.find("apu") != std::string::npos) {
        return 90;
    }
    if (s.find("dsp") != std::string::npos || s.find("mvpu") != std::string::npos) {
        return 70;
    }
    return 50;
}

std::vector<NnapiAcceleratorInfo> DiscoverHardwareAccelerators() {
    std::vector<NnapiAcceleratorInfo> result;
    const NnapiApi& api = GetNnapiApi();
    if (!api.loaded) return result;

    uint32_t count = 0;
    if (api.getDeviceCount(&count) != ANEURALNETWORKS_NO_ERROR || count == 0) {
        return result;
    }

    for (uint32_t i = 0; i < count; ++i) {
        ANeuralNetworksDevice* dev = nullptr;
        if (api.getDevice(i, &dev) != ANEURALNETWORKS_NO_ERROR || !dev) continue;

        int32_t type = 0;
        const char* namePtr = nullptr;
        const char* verPtr = nullptr;
        int64_t fl = 0;
        // Strictly accept ONLY hardware NPU/DSP accelerators (reject CPU/reference and GPU drivers)
        if (api.deviceGetType(dev, &type) != ANEURALNETWORKS_NO_ERROR ||
            type != ANEURALNETWORKS_DEVICE_ACCELERATOR) {
            continue;
        }
        if (api.deviceGetName(dev, &namePtr) != ANEURALNETWORKS_NO_ERROR) namePtr = nullptr;
        if (api.deviceGetVersion(dev, &verPtr) != ANEURALNETWORKS_NO_ERROR) verPtr = nullptr;
        if (api.deviceGetFeatureLevel(dev, &fl) != ANEURALNETWORKS_NO_ERROR) fl = 0;

        NnapiAcceleratorInfo info{};
        info.device = dev;
        info.name = namePtr ? std::string(namePtr) : "unknown-npu";
        info.version = verPtr ? std::string(verPtr) : "unknown";
        info.featureLevel = fl;
        info.priorityScore = ScoreAcceleratorName(info.name);
        result.push_back(std::move(info));
    }

    std::stable_sort(result.begin(), result.end(), [](const NnapiAcceleratorInfo& a, const NnapiAcceleratorInfo& b) {
        if (a.priorityScore != b.priorityScore) return a.priorityScore > b.priorityScore;
        return a.featureLevel > b.featureLevel;
    });
    return result;
}

inline uint16_t FloatToFp16Safe(float v) {
    if (!std::isfinite(v)) return 0u;
    v = std::clamp(v, -65000.0f, 65000.0f);
#if defined(__aarch64__)
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    return glm::packHalf1x16(v);
#endif
}

#if !defined(__aarch64__)
inline float Fp16ToFloatSafe(uint16_t bits) {
    float v = glm::unpackHalf1x16(bits);
    return std::isfinite(v) ? v : 0.0f;
}
#endif

struct SharedNnapiBuffer {
    int fd = -1;
    void* mapped = nullptr;
    size_t byteSize = 0;
    ANeuralNetworksMemory* memory = nullptr;

    SharedNnapiBuffer() = default;
    SharedNnapiBuffer(const SharedNnapiBuffer&) = delete;
    SharedNnapiBuffer& operator=(const SharedNnapiBuffer&) = delete;

    SharedNnapiBuffer(SharedNnapiBuffer&& other) noexcept
        : fd(other.fd), mapped(other.mapped), byteSize(other.byteSize), memory(other.memory) {
        other.fd = -1;
        other.mapped = nullptr;
        other.byteSize = 0;
        other.memory = nullptr;
    }

    SharedNnapiBuffer& operator=(SharedNnapiBuffer&& other) noexcept {
        if (this != &other) {
            Destroy(GetNnapiApi());
            fd = other.fd;
            mapped = other.mapped;
            byteSize = other.byteSize;
            memory = other.memory;
            other.fd = -1;
            other.mapped = nullptr;
            other.byteSize = 0;
            other.memory = nullptr;
        }
        return *this;
    }

    bool Allocate(const NnapiApi& api, const char* name, size_t bytes, std::string& outError) {
        Destroy(api);
        if (bytes == 0) {
            outError = "Zero-size NNAPI shared memory request";
            return false;
        }
        fd = ASharedMemory_create(name, bytes);
        if (fd < 0) {
            outError = std::string("ASharedMemory_create(") + name + ") failed";
            return false;
        }
        mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapped == MAP_FAILED) {
            mapped = nullptr;
            close(fd);
            fd = -1;
            outError = std::string("mmap(") + name + ") failed";
            return false;
        }
        std::memset(mapped, 0, bytes);
        int rc = api.memoryCreateFromFd(bytes, PROT_READ | PROT_WRITE, fd, 0, &memory);
        if (rc != ANEURALNETWORKS_NO_ERROR || !memory) {
            memory = nullptr;
            munmap(mapped, bytes);
            mapped = nullptr;
            close(fd);
            fd = -1;
            outError = std::string("ANeuralNetworksMemory_createFromFd(") + name + ") failed: rc=" + std::to_string(rc);
            return false;
        }
        byteSize = bytes;
        return true;
    }

    void Destroy(const NnapiApi& api) {
        if (memory && api.memoryFree) {
            api.memoryFree(memory);
            memory = nullptr;
        }
        if (mapped) {
            munmap(mapped, byteSize);
            mapped = nullptr;
        }
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
        byteSize = 0;
    }
};

struct GraphModeConfig {
    bool useFp16Tensors = true;
    bool useNchwLayout = true;
    const char* tag = "FP16 NCHW";
};

// Build the exact 4-layer residual 1x1 Conv2D decoder graph (shared by Neural GI outC=3+ReLU and Mobile NTC outC=8 Linear):
//   x  [1, 32, H, W] (or NHWC [1, H, W, 32])
//   h1 = ReLU(Conv1x1(x,  W1[64,1,1,32], b1[64]))
//   h2 = ReLU(Conv1x1(h1, W2[64,1,1,64], b2[64]) + h1)
//   h3 = ReLU(Conv1x1(h2, W3[64,1,1,64], b3[64]) + h2)
//   y  = Act(Conv1x1(h3, W4[outC,1,1,64], b4[outC]))   (ReLU when outC==3 GI, Linear NONE when outC==8 NTC)
// Packs all 8 weight/bias tensors into `outWeightsMem` via setOperandValueFromMemory so the
// backing memory strictly outlives model, compilation, and every execution (per NNAPI spec!).
bool BuildResMlpDecoderModel(const NnapiApi& api,
                             const std::array<const std::vector<float>*, 8>& weights,
                             uint32_t H,
                             uint32_t W,
                             uint32_t outC,
                             bool finalRelu,
                             const GraphModeConfig& cfg,
                             ANeuralNetworksModel** outModel,
                             SharedNnapiBuffer& outWeightsMem,
                             uint32_t& outOpCount,
                             std::string& outError) {
    *outModel = nullptr;
    outOpCount = 0;
    outWeightsMem.Destroy(api);

    // Compute 16-byte-aligned byte offsets for all 8 constant weight/bias tensors in one shared memory block
    const size_t elemBytes = cfg.useFp16Tensors ? sizeof(uint16_t) : sizeof(float);
    size_t offsets[8]{};
    size_t byteLens[8]{};
    size_t totalWeightBytes = 0;
    for (int i = 0; i < 8; ++i) {
        totalWeightBytes = (totalWeightBytes + 15u) & ~size_t(15u);
        offsets[i] = totalWeightBytes;
        byteLens[i] = weights[i]->size() * elemBytes;
        totalWeightBytes += byteLens[i];
    }
    totalWeightBytes = (totalWeightBytes + 15u) & ~size_t(15u);

    if (!outWeightsMem.Allocate(api, "mnr_nnapi_weights", totalWeightBytes, outError)) {
        return false;
    }

    auto* baseBytes = static_cast<uint8_t*>(outWeightsMem.mapped);
    for (int i = 0; i < 8; ++i) {
        const auto& vals = *weights[i];
        if (cfg.useFp16Tensors) {
            auto* dst = reinterpret_cast<uint16_t*>(baseBytes + offsets[i]);
            for (size_t k = 0; k < vals.size(); ++k) {
                dst[k] = FloatToFp16Safe(vals[k]);
            }
        } else {
            std::memcpy(baseBytes + offsets[i], vals.data(), byteLens[i]);
        }
    }

    ANeuralNetworksModel* model = nullptr;
    if (api.modelCreate(&model) != ANEURALNETWORKS_NO_ERROR || !model) {
        outWeightsMem.Destroy(api);
        outError = "ANeuralNetworksModel_create failed";
        return false;
    }

    const int32_t tensorType = cfg.useFp16Tensors ? ANEURALNETWORKS_TENSOR_FLOAT16 : ANEURALNETWORKS_TENSOR_FLOAT32;
    uint32_t nextIdx = 0;
    bool ok = true;

    auto addTensor4D = [&](uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) -> uint32_t {
        uint32_t dims[4] = {d0, d1, d2, d3};
        ANeuralNetworksOperandType t{tensorType, 4, dims, 0.0f, 0};
        if (api.modelAddOperand(model, &t) != ANEURALNETWORKS_NO_ERROR) ok = false;
        return nextIdx++;
    };

    auto addTensor1D = [&](uint32_t d0) -> uint32_t {
        uint32_t dims[1] = {d0};
        ANeuralNetworksOperandType t{tensorType, 1, dims, 0.0f, 0};
        if (api.modelAddOperand(model, &t) != ANEURALNETWORKS_NO_ERROR) ok = false;
        return nextIdx++;
    };

    auto bindConstWeight = [&](uint32_t operandIdx, int weightIdx) {
        if (api.modelSetOperandValueFromMemory(model, static_cast<int32_t>(operandIdx),
                                               outWeightsMem.memory,
                                               offsets[weightIdx],
                                               byteLens[weightIdx]) != ANEURALNETWORKS_NO_ERROR) {
            ok = false;
        }
    };

    auto addInt32Scalar = [&](int32_t val) -> uint32_t {
        ANeuralNetworksOperandType t{ANEURALNETWORKS_INT32, 0, nullptr, 0.0f, 0};
        if (api.modelAddOperand(model, &t) != ANEURALNETWORKS_NO_ERROR) ok = false;
        uint32_t idx = nextIdx++;
        if (api.modelSetOperandValue(model, static_cast<int32_t>(idx), &val, sizeof(val)) != ANEURALNETWORKS_NO_ERROR) {
            ok = false;
        }
        return idx;
    };

    auto addBoolScalar = [&](bool val) -> uint32_t {
        ANeuralNetworksOperandType t{ANEURALNETWORKS_BOOL, 0, nullptr, 0.0f, 0};
        if (api.modelAddOperand(model, &t) != ANEURALNETWORKS_NO_ERROR) ok = false;
        uint32_t idx = nextIdx++;
        uint8_t b = val ? 1u : 0u;
        if (api.modelSetOperandValue(model, static_cast<int32_t>(idx), &b, sizeof(b)) != ANEURALNETWORKS_NO_ERROR) {
            ok = false;
        }
        return idx;
    };

    auto addActivation4D = [&](uint32_t channels) -> uint32_t {
        if (cfg.useNchwLayout) {
            return addTensor4D(1u, channels, H, W);
        }
        return addTensor4D(1u, H, W, channels);
    };

    // Shared scalar parameters
    const uint32_t opZero = addInt32Scalar(0);
    const uint32_t opOne = addInt32Scalar(1);
    const uint32_t opFuseNone = addInt32Scalar(ANEURALNETWORKS_FUSED_NONE);
    const uint32_t opFuseRelu = addInt32Scalar(ANEURALNETWORKS_FUSED_RELU);
    const uint32_t opLayoutNchw = cfg.useNchwLayout ? addBoolScalar(true) : 0u;

    // Input & activation tensors
    const uint32_t tIn = addActivation4D(32u);
    const uint32_t tH1 = addActivation4D(64u);
    const uint32_t tPre2 = addActivation4D(64u);
    const uint32_t tH2 = addActivation4D(64u);
    const uint32_t tPre3 = addActivation4D(64u);
    const uint32_t tH3 = addActivation4D(64u);
    const uint32_t tOut = addActivation4D(outC);

    // Filter & bias constants: NNAPI Conv2D filter shape is ALWAYS [C_out, kH=1, kW=1, C_in]
    const uint32_t w1 = addTensor4D(64u, 1u, 1u, 32u);  bindConstWeight(w1, 0);
    const uint32_t b1 = addTensor1D(64u);               bindConstWeight(b1, 1);
    const uint32_t w2 = addTensor4D(64u, 1u, 1u, 64u);  bindConstWeight(w2, 2);
    const uint32_t b2 = addTensor1D(64u);               bindConstWeight(b2, 3);
    const uint32_t w3 = addTensor4D(64u, 1u, 1u, 64u);  bindConstWeight(w3, 4);
    const uint32_t b3 = addTensor1D(64u);               bindConstWeight(b3, 5);
    const uint32_t w4 = addTensor4D(outC, 1u, 1u, 64u); bindConstWeight(w4, 6);
    const uint32_t b4 = addTensor1D(outC);              bindConstWeight(b4, 7);

    auto addConv1x1 = [&](uint32_t inT, uint32_t filtT, uint32_t biasT, uint32_t fuseOp, uint32_t outT) {
        if (cfg.useNchwLayout) {
            uint32_t ins[11] = {inT, filtT, biasT, opZero, opZero, opZero, opZero, opOne, opOne, fuseOp, opLayoutNchw};
            uint32_t outs[1] = {outT};
            if (api.modelAddOperation(model, ANEURALNETWORKS_CONV_2D, 11, ins, 1, outs) != ANEURALNETWORKS_NO_ERROR) {
                ok = false;
            }
        } else {
            uint32_t ins[10] = {inT, filtT, biasT, opZero, opZero, opZero, opZero, opOne, opOne, fuseOp};
            uint32_t outs[1] = {outT};
            if (api.modelAddOperation(model, ANEURALNETWORKS_CONV_2D, 10, ins, 1, outs) != ANEURALNETWORKS_NO_ERROR) {
                ok = false;
            }
        }
        ++outOpCount;
    };

    auto addResidualRelu = [&](uint32_t aT, uint32_t bT, uint32_t outT) {
        uint32_t ins[3] = {aT, bT, opFuseRelu};
        uint32_t outs[1] = {outT};
        if (api.modelAddOperation(model, ANEURALNETWORKS_ADD, 3, ins, 1, outs) != ANEURALNETWORKS_NO_ERROR) {
            ok = false;
        }
        ++outOpCount;
    };

    // 6-op residual MLP graph:
    addConv1x1(tIn, w1, b1, opFuseRelu, tH1);      // Op 0: Layer 1 (32->64 + ReLU)
    addConv1x1(tH1, w2, b2, opFuseNone, tPre2);    // Op 1: Layer 2 (64->64)
    addResidualRelu(tPre2, tH1, tH2);              // Op 2: Residual Add + ReLU
    addConv1x1(tH2, w3, b3, opFuseNone, tPre3);    // Op 3: Layer 3 (64->64)
    addResidualRelu(tPre3, tH2, tH3);              // Op 4: Residual Add + ReLU
    addConv1x1(tH3, w4, b4, finalRelu ? opFuseRelu : opFuseNone, tOut); // Op 5: Layer 4 (64->outC)

    uint32_t modelInputs[1] = {tIn};
    uint32_t modelOutputs[1] = {tOut};
    if (api.modelIdentifyInputsAndOutputs(model, 1, modelInputs, 1, modelOutputs) != ANEURALNETWORKS_NO_ERROR) {
        ok = false;
    }
    if (!cfg.useFp16Tensors) {
        // Allow FP32-graph fallback to still execute in native FP16 on NPU hardware
        api.modelRelaxFp32ToFp16(model, true);
    }
    if (!ok || api.modelFinish(model) != ANEURALNETWORKS_NO_ERROR) {
        api.modelFree(model);
        outWeightsMem.Destroy(api);
        outError = std::string("NNAPI model build/finish failed (") + cfg.tag + ")";
        return false;
    }

    *outModel = model;
    return true;
}

// Fast cache-tiled NCHW float32 -> NHWC float16/float32 packer (L1-resident 32x16 tile)
void PackInputTensor(const float* srcNchw,
                     void* dstBuf,
                     uint32_t C,
                     uint32_t HW,
                     bool dstFp16,
                     bool dstNchw) {
    const size_t total = static_cast<size_t>(C) * HW;
    if (dstNchw) {
        if (dstFp16) {
#if defined(__aarch64__)
            auto* dst = static_cast<__fp16*>(dstBuf);
            for (size_t i = 0; i < total; ++i) {
                float v = srcNchw[i];
                v = std::isfinite(v) ? std::clamp(v, -65000.0f, 65000.0f) : 0.0f;
                dst[i] = static_cast<__fp16>(v);
            }
#else
            auto* dst = static_cast<uint16_t*>(dstBuf);
            for (size_t i = 0; i < total; ++i) {
                dst[i] = FloatToFp16Safe(srcNchw[i]);
            }
#endif
        } else {
            auto* dst = static_cast<float*>(dstBuf);
            for (size_t i = 0; i < total; ++i) {
                float v = srcNchw[i];
                dst[i] = std::isfinite(v) ? v : 0.0f;
            }
        }
        return;
    }

    // Cache-tiled NCHW [C, HW] -> NHWC [HW, C]
    assert(C <= 32u);
    if (C > 32u) return;
    constexpr uint32_t kTile = 16u;
    float tile[32][kTile];
    for (uint32_t p0 = 0; p0 < HW; p0 += kTile) {
        const uint32_t count = std::min(kTile, HW - p0);
        for (uint32_t c = 0; c < C; ++c) {
            const float* row = srcNchw + static_cast<size_t>(c) * HW + p0;
            for (uint32_t k = 0; k < count; ++k) {
                float v = row[k];
                tile[c][k] = std::isfinite(v) ? std::clamp(v, -65000.0f, 65000.0f) : 0.0f;
            }
        }
        if (dstFp16) {
#if defined(__aarch64__)
            auto* dst = static_cast<__fp16*>(dstBuf);
            for (uint32_t k = 0; k < count; ++k) {
                __fp16* outPix = dst + static_cast<size_t>(p0 + k) * C;
                for (uint32_t c = 0; c < C; ++c) {
                    outPix[c] = static_cast<__fp16>(tile[c][k]);
                }
            }
#else
            auto* dst = static_cast<uint16_t*>(dstBuf);
            for (uint32_t k = 0; k < count; ++k) {
                uint16_t* outPix = dst + static_cast<size_t>(p0 + k) * C;
                for (uint32_t c = 0; c < C; ++c) {
                    outPix[c] = FloatToFp16Safe(tile[c][k]);
                }
            }
#endif
        } else {
            auto* dst = static_cast<float*>(dstBuf);
            for (uint32_t k = 0; k < count; ++k) {
                float* outPix = dst + static_cast<size_t>(p0 + k) * C;
                for (uint32_t c = 0; c < C; ++c) {
                    outPix[c] = tile[c][k];
                }
            }
        }
    }
}

void UnpackOutputTensor(const void* srcBuf,
                        float* dstNchw,
                        uint32_t C,
                        uint32_t HW,
                        bool srcFp16,
                        bool srcNchw,
                        bool clampNonNeg) {
    auto sanitize = [clampNonNeg](float v) -> float {
        if (!std::isfinite(v)) return 0.0f;
        return (clampNonNeg && v < 0.0f) ? 0.0f : v;
    };
    const size_t total = static_cast<size_t>(C) * HW;
    if (srcNchw) {
        if (srcFp16) {
#if defined(__aarch64__)
            const auto* src = static_cast<const __fp16*>(srcBuf);
            for (size_t i = 0; i < total; ++i) {
                dstNchw[i] = sanitize(static_cast<float>(src[i]));
            }
#else
            const auto* src = static_cast<const uint16_t*>(srcBuf);
            for (size_t i = 0; i < total; ++i) {
                dstNchw[i] = sanitize(Fp16ToFloatSafe(src[i]));
            }
#endif
        } else {
            const auto* src = static_cast<const float*>(srcBuf);
            for (size_t i = 0; i < total; ++i) {
                dstNchw[i] = sanitize(src[i]);
            }
        }
        return;
    }

    // Generic NHWC [HW, C] -> NCHW [C, HW] (supports GI C=3 and Mobile NTC C=8)
    assert(C > 0u && C <= 32u);
    if (C == 0u || C > 32u) return;
    if (srcFp16) {
#if defined(__aarch64__)
        const auto* src = static_cast<const __fp16*>(srcBuf);
        for (uint32_t i = 0; i < HW; ++i) {
            const __fp16* inPix = src + static_cast<size_t>(i) * C;
            for (uint32_t c = 0; c < C; ++c) {
                dstNchw[static_cast<size_t>(c) * HW + i] = sanitize(static_cast<float>(inPix[c]));
            }
        }
#else
        const auto* src = static_cast<const uint16_t*>(srcBuf);
        for (uint32_t i = 0; i < HW; ++i) {
            const uint16_t* inPix = src + static_cast<size_t>(i) * C;
            for (uint32_t c = 0; c < C; ++c) {
                dstNchw[static_cast<size_t>(c) * HW + i] = sanitize(Fp16ToFloatSafe(inPix[c]));
            }
        }
#endif
    } else {
        const auto* src = static_cast<const float*>(srcBuf);
        for (uint32_t i = 0; i < HW; ++i) {
            const float* inPix = src + static_cast<size_t>(i) * C;
            for (uint32_t c = 0; c < C; ++c) {
                dstNchw[static_cast<size_t>(c) * HW + i] = sanitize(inPix[c]);
            }
        }
    }
}

} // namespace

#endif // MNR_PLATFORM_ANDROID

struct AndroidNnapiRuntime::Impl {
    std::mutex mutex;
    mutable std::mutex detailMutex;
    bool loaded = false;
    std::string availableDetail;
    std::string unavailableReason;
    std::string activeDeviceDetail;

#if defined(MNR_PLATFORM_ANDROID)
    struct ZeroCopySlotBinding {
        const void* inHandle = nullptr;
        const void* outHandle = nullptr;
        ANeuralNetworksMemory* inMem = nullptr;
        ANeuralNetworksMemory* outMem = nullptr;
        ANeuralNetworksExecution* reusableExec = nullptr;
        size_t inBytes = 0;
        size_t outBytes = 0;
    };

    std::vector<NnapiAcceleratorInfo> accelerators;
    ANeuralNetworksModel* model = nullptr;
    ANeuralNetworksCompilation* compilation = nullptr;
    ANeuralNetworksBurst* burst = nullptr;
    ANeuralNetworksExecution* reusableExec = nullptr;
    SharedNnapiBuffer weightsShared;
    SharedNnapiBuffer inShared;
    SharedNnapiBuffer outShared;
    std::vector<ZeroCopySlotBinding> zcSlots;
    bool zeroCopyBound = false;
    int64_t activeFeatureLevel = 0;
    size_t compiledInBytes = 0;
    size_t compiledOutBytes = 0;

    bool useFp16Tensors = true;
    bool useNchwLayout = true;
    bool loggedTimingBreakdown = false;
    std::string activeDeviceName;
    std::string activeModeTag;
    uint32_t compiledH = 0;
    uint32_t compiledW = 0;
    uint32_t compiledOutC = 3;
    std::array<int64_t, 4> expectedInShape{0, 0, 0, 0};
    std::array<int64_t, 4> expectedOutShape{0, 0, 0, 0};

    void RefreshActiveDeviceDetailLocked() {
        bool hasReusable = (reusableExec != nullptr);
        if (zeroCopyBound) {
            hasReusable = !zcSlots.empty() && (zcSlots[0].reusableExec != nullptr);
        }
        std::string next = activeDeviceName + " (" + activeModeTag +
                           (burst ? ", Burst" : "") +
                           (hasReusable ? "+Reuse" : "") +
                           (zeroCopyBound ? ", AHB Zero-Copy" : ", SharedMem") + ")";
        std::lock_guard<std::mutex> dLock(detailMutex);
        activeDeviceDetail = std::move(next);
    }

    float InferSyncHostLocked(const float* inputData,
                              const NeuralTensorDesc& inputDesc,
                              float* outputData,
                              const NeuralTensorDesc& outputDesc,
                              std::string& outError);

    void ReleaseZeroCopyLocked() {
        const NnapiApi& api = GetNnapiApi();
        for (auto& s : zcSlots) {
            if (s.reusableExec && api.executionFree) {
                api.executionFree(s.reusableExec);
                s.reusableExec = nullptr;
            }
            if (s.outMem && api.memoryFree) {
                api.memoryFree(s.outMem);
                s.outMem = nullptr;
            }
            if (s.inMem && api.memoryFree) {
                api.memoryFree(s.inMem);
                s.inMem = nullptr;
            }
        }
        zcSlots.clear();
        zeroCopyBound = false;
    }

    void ReleaseLocked() {
        const NnapiApi& api = GetNnapiApi();
        ReleaseZeroCopyLocked();
        if (reusableExec && api.executionFree) {
            api.executionFree(reusableExec);
            reusableExec = nullptr;
        }
        if (burst && api.burstFree) {
            api.burstFree(burst);
            burst = nullptr;
        }
        outShared.Destroy(api);
        inShared.Destroy(api);
        if (compilation && api.compilationFree) {
            api.compilationFree(compilation);
            compilation = nullptr;
        }
        if (model && api.modelFree) {
            api.modelFree(model);
            model = nullptr;
        }
        weightsShared.Destroy(api);
        loaded = false;
        loggedTimingBreakdown = false;
        compiledH = 0;
        compiledW = 0;
        compiledInBytes = 0;
        compiledOutBytes = 0;
        activeFeatureLevel = 0;
        activeDeviceName.clear();
        activeModeTag.clear();
        {
            std::lock_guard<std::mutex> dLock(detailMutex);
            activeDeviceDetail.clear();
        }
    }
#endif
};

AndroidNnapiRuntime::AndroidNnapiRuntime() : mImpl(std::make_unique<Impl>()) {
#if defined(MNR_PLATFORM_ANDROID)
    const NnapiApi& api = GetNnapiApi();
    if (!api.loaded) {
        mImpl->unavailableReason = api.loadError.empty() ? "NNAPI unavailable" : api.loadError;
        return;
    }
    mImpl->accelerators = DiscoverHardwareAccelerators();
    if (mImpl->accelerators.empty()) {
        mImpl->unavailableReason = "No hardware NNAPI NPU/DSP accelerator found on device";
        return;
    }
    std::string summary = "NPU: ";
    for (size_t i = 0; i < mImpl->accelerators.size(); ++i) {
        if (i > 0) summary += ", ";
        summary += mImpl->accelerators[i].name + " (FL=" + std::to_string(mImpl->accelerators[i].featureLevel) + ")";
    }
    mImpl->availableDetail = std::move(summary);
#else
    mImpl->unavailableReason = "Android hardware NPU (NNAPI) only";
#endif
}

AndroidNnapiRuntime::~AndroidNnapiRuntime() {
    Unload();
}

bool AndroidNnapiRuntime::IsAvailable() const {
#if defined(MNR_PLATFORM_ANDROID)
    return mImpl && !mImpl->accelerators.empty();
#else
    return false;
#endif
}

std::string AndroidNnapiRuntime::GetUnavailableReason() const {
    return mImpl ? mImpl->unavailableReason : "Uninitialized";
}

std::string AndroidNnapiRuntime::GetAvailableDetail() const {
    return (mImpl && !mImpl->availableDetail.empty()) ? mImpl->availableDetail : "Ready";
}

std::string AndroidNnapiRuntime::GetActiveDeviceDetail() const {
    if (!mImpl) return {};
    std::lock_guard<std::mutex> dLock(mImpl->detailMutex);
    return mImpl->activeDeviceDetail;
}

bool AndroidNnapiRuntime::IsModelLoaded() const {
    if (!mImpl) return false;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    return mImpl->loaded;
}

bool AndroidNnapiRuntime::LoadModel(const NeuralModelPackage& pkg, std::string& outError) {
#if defined(MNR_PLATFORM_ANDROID)
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    mImpl->ReleaseLocked();

    const NnapiApi& api = GetNnapiApi();
    if (!api.loaded || mImpl->accelerators.empty()) {
        outError = mImpl->unavailableReason;
        return false;
    }

    // Validate supported 4-layer Residual 1x1 Conv2D tensor contracts:
    //   - Neural GI:  [1, 32, H, W] -> [1, 3, H, W] (ReLU final output)
    //   - Mobile NTC: [1, 32, H, W] -> [1, 8, H, W] (Linear final output)
    const auto& inShape = pkg.inputDesc.shape;
    const auto& outShape = pkg.outputDesc.shape;
    const bool validOutC = (outShape[1] == 3 || outShape[1] == 8);
    if (inShape[0] != 1 || inShape[1] != 32 || inShape[2] <= 0 || inShape[3] <= 0 ||
        outShape[0] != 1 || !validOutC || outShape[2] != inShape[2] || outShape[3] != inShape[3]) {
        outError = "Unsupported tensor shape for NNAPI 4-layer ResMLP decoder";
        return false;
    }
    const uint32_t H = static_cast<uint32_t>(inShape[2]);
    const uint32_t W = static_cast<uint32_t>(inShape[3]);
    const uint32_t outC = static_cast<uint32_t>(outShape[1]);
    const bool finalRelu = (outC == 3u);
    if (H > 2048u || W > 2048u) {
        outError = "NNAPI grid extent exceeds safe mobile bounds";
        return false;
    }

    if (pkg.mnrwPath.empty()) {
        outError = "Model package has empty mnrwPath";
        return false;
    }

    std::unordered_map<std::string, std::vector<float>> tensors;
    if (!NeuralWeightBank::LoadNamedMnrwTensors(pkg.mnrwPath, tensors)) {
        outError = "Failed to load .mnrw weights from " + pkg.mnrwPath;
        return false;
    }

    static constexpr const char* kNames[8] = {"W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"};
    const size_t kSizes[8] = {2048, 64, 4096, 64, 4096, 64, static_cast<size_t>(outC) * 64u, outC};
    std::array<const std::vector<float>*, 8> weightPtrs{};
    for (int i = 0; i < 8; ++i) {
        auto it = tensors.find(kNames[i]);
        if (it == tensors.end() || it->second.size() != kSizes[i]) {
            outError = std::string("Missing or mismatched ResMLP weight tensor '") + kNames[i] + "' in " + pkg.mnrwPath;
            return false;
        }
        for (float v : it->second) {
            if (!std::isfinite(v)) {
                outError = std::string("Non-finite weight detected in '") + kNames[i] + "'";
                return false;
            }
        }
        weightPtrs[i] = &it->second;
    }

    // Probe candidate hardware NPU devices and graph formats in fastest-first order:
    //   1. FP16 NCHW (zero CPU transpose, 50% bandwidth, native FP16 MDLA/HTP)
    //   2. FP16 NHWC (universal mobile NPU layout, 50% bandwidth, cache-tiled CPU pack)
    //   3. FP32-Relaxed-FP16 NHWC (widest legacy accelerator compatibility)
    static constexpr GraphModeConfig kModes[3] = {
        {true,  true,  "FP16 NCHW"},
        {true,  false, "FP16 NHWC"},
        {false, false, "FP32->FP16 NHWC"},
    };

    std::string lastErr;
    const auto compileStart = std::chrono::steady_clock::now();

    for (const auto& acc : mImpl->accelerators) {
        for (const auto& mode : kModes) {
            ANeuralNetworksModel* model = nullptr;
            SharedNnapiBuffer weightsMem;
            uint32_t opCount = 0;
            std::string buildErr;
            if (!BuildResMlpDecoderModel(api, weightPtrs, H, W, outC, finalRelu, mode, &model, weightsMem, opCount, buildErr)) {
                lastErr = buildErr;
                continue;
            }

            // Verify 100% of ops run natively on this single hardware NPU (zero silent CPU partition!)
            bool supported[16]{};
            const ANeuralNetworksDevice* devList[1] = {acc.device};
            int supRc = (opCount <= 16u)
                            ? api.modelGetSupportedOpsForDevices(model, devList, 1, supported)
                            : ANEURALNETWORKS_BAD_DATA;
            bool allSupported = (supRc == ANEURALNETWORKS_NO_ERROR);
            if (allSupported) {
                for (uint32_t op = 0; op < opCount; ++op) {
                    if (!supported[op]) {
                        allSupported = false;
                        break;
                    }
                }
            }
            if (!allSupported) {
                lastErr = acc.name + " rejected full offload for " + mode.tag;
                api.modelFree(model);
                weightsMem.Destroy(api);
                continue;
            }

            ANeuralNetworksCompilation* comp = nullptr;
            int cRc = api.compilationCreateForDevices(model, devList, 1, &comp);
            if (cRc != ANEURALNETWORKS_NO_ERROR || !comp) {
                lastErr = acc.name + " compilationCreateForDevices failed rc=" + std::to_string(cRc);
                api.modelFree(model);
                weightsMem.Destroy(api);
                continue;
            }

            api.compilationSetPreference(comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
            int finRc = api.compilationFinish(comp);
            if (finRc != ANEURALNETWORKS_NO_ERROR) {
                lastErr = acc.name + " compilationFinish(" + mode.tag + ") failed rc=" + std::to_string(finRc);
                api.compilationFree(comp);
                api.modelFree(model);
                weightsMem.Destroy(api);
                continue;
            }

            // Allocate persistent ASharedMemory I/O buffers bound once to NNAPI Burst session
            const size_t elemBytes = mode.useFp16Tensors ? sizeof(uint16_t) : sizeof(float);
            const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
            const size_t inBytes = hw * 32u * elemBytes;
            const size_t outBytes = hw * static_cast<size_t>(outC) * elemBytes;

            std::string memErr;
            if (!mImpl->inShared.Allocate(api, "mnr_nnapi_in", inBytes, memErr) ||
                !mImpl->outShared.Allocate(api, "mnr_nnapi_out", outBytes, memErr)) {
                mImpl->inShared.Destroy(api);
                mImpl->outShared.Destroy(api);
                api.compilationFree(comp);
                api.modelFree(model);
                weightsMem.Destroy(api);
                lastErr = memErr;
                continue;
            }

            ANeuralNetworksBurst* burst = nullptr;
            if (api.burstCreate(comp, &burst) != ANEURALNETWORKS_NO_ERROR) {
                burst = nullptr; // Non-fatal: can still execute via ANeuralNetworksExecution_compute
            }

            // Try reusable execution (Android 12+ / NNAPI FL 5 = API 31+) for zero per-frame object setup.
            // Use explicit constant 31 for portability across NDK < r23 headers.
            static constexpr int64_t kNnapiFeatureLevel5 = 31;
            ANeuralNetworksExecution* reusable = nullptr;
            if (api.executionSetReusable && acc.featureLevel >= kNnapiFeatureLevel5) {
                if (api.executionCreate(comp, &reusable) == ANEURALNETWORKS_NO_ERROR && reusable) {
                    bool okReuse =
                        (api.executionSetReusable(reusable, true) == ANEURALNETWORKS_NO_ERROR) &&
                        (api.executionSetInputFromMemory(reusable, 0, nullptr, mImpl->inShared.memory, 0, inBytes) == ANEURALNETWORKS_NO_ERROR) &&
                        (api.executionSetOutputFromMemory(reusable, 0, nullptr, mImpl->outShared.memory, 0, outBytes) == ANEURALNETWORKS_NO_ERROR);
                    if (!okReuse) {
                        api.executionFree(reusable);
                        reusable = nullptr;
                    }
                }
            }

            mImpl->weightsShared = std::move(weightsMem);
            mImpl->model = model;
            mImpl->compilation = comp;
            mImpl->burst = burst;
            mImpl->reusableExec = reusable;
            mImpl->useFp16Tensors = mode.useFp16Tensors;
            mImpl->useNchwLayout = mode.useNchwLayout;
            mImpl->compiledH = H;
            mImpl->compiledW = W;
            mImpl->compiledOutC = outC;
            mImpl->compiledInBytes = inBytes;
            mImpl->compiledOutBytes = outBytes;
            mImpl->activeFeatureLevel = acc.featureLevel;
            mImpl->expectedInShape = inShape;
            mImpl->expectedOutShape = outShape;
            mImpl->activeDeviceName = acc.name;
            mImpl->activeModeTag = mode.tag;
            mImpl->RefreshActiveDeviceDetailLocked();
            mImpl->loaded = true;

            const float compileMs = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - compileStart).count();

            MNR_LOG_INFO("Compiled Neural ResMLP '%s' [%ux%u -> %uch] on Hardware NPU %s in %.1f ms (in=%.1f KB, out=%.1f KB)",
                         pkg.featureId.c_str(), W, H, outC, mImpl->activeDeviceDetail.c_str(),
                         compileMs, inBytes / 1024.0, outBytes / 1024.0);
            return true;
        }
    }

    outError = lastErr.empty() ? "All hardware NNAPI accelerators failed to compile ResMLP model" : lastErr;
    return false;
#else
    (void)pkg;
    outError = GetUnavailableReason();
    return false;
#endif
}

NeuralTensorSpec AndroidNnapiRuntime::GetPreferredInputSpec() const {
#if defined(MNR_PLATFORM_ANDROID)
    if (!mImpl) return {};
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    const NnapiApi& api = GetNnapiApi();
    // Only FP16 NCHW / FP16 NHWC match direct zero-copy GPU shader formats (1=FP16 NHWC, 2=FP16 NCHW);
    // legacy FP32->FP16 NHWC fallback (kModes[2]) uses host FP32 NCHW staging via PackInputTensor.
    if (!mImpl->loaded || !api.memoryCreateFromAhb || !mImpl->useFp16Tensors) return {};
    return {
        NeuralDType::Float16,
        mImpl->useNchwLayout ? NeuralTensorLayout::NCHW : NeuralTensorLayout::NHWC,
        true
    };
#else
    return {};
#endif
}

NeuralTensorSpec AndroidNnapiRuntime::GetPreferredOutputSpec() const {
    return GetPreferredInputSpec();
}

bool AndroidNnapiRuntime::SupportsZeroCopyHandles() const {
#if defined(MNR_PLATFORM_ANDROID)
    if (!mImpl) return false;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    return mImpl->loaded && mImpl->useFp16Tensors && (GetNnapiApi().memoryCreateFromAhb != nullptr);
#else
    return false;
#endif
}

bool AndroidNnapiRuntime::BindZeroCopySlots(const std::vector<NeuralBufferView>& inSlots,
                                            const std::vector<NeuralBufferView>& outSlots,
                                            std::string& outError) {
#if defined(MNR_PLATFORM_ANDROID)
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    mImpl->ReleaseZeroCopyLocked();

    const NnapiApi& api = GetNnapiApi();
    if (!mImpl->loaded || !mImpl->compilation || !api.memoryCreateFromAhb) {
        outError = "NNAPI AHardwareBuffer zero-copy unavailable";
        return false;
    }
    if (inSlots.empty() || inSlots.size() != outSlots.size()) {
        outError = "Invalid zero-copy slot array size";
        return false;
    }

    const NeuralDType expectDtype = mImpl->useFp16Tensors ? NeuralDType::Float16 : NeuralDType::Float32;
    const NeuralTensorLayout expectLayout = mImpl->useNchwLayout ? NeuralTensorLayout::NCHW : NeuralTensorLayout::NHWC;
    static constexpr int64_t kNnapiFeatureLevel5 = 31;

    std::vector<Impl::ZeroCopySlotBinding> bindings;
    bindings.reserve(inSlots.size());

    auto cleanupBindings = [&]() {
        for (auto& b : bindings) {
            if (b.reusableExec && api.executionFree) api.executionFree(b.reusableExec);
            if (b.outMem && api.memoryFree) api.memoryFree(b.outMem);
            if (b.inMem && api.memoryFree) api.memoryFree(b.inMem);
        }
        bindings.clear();
    };

    for (size_t i = 0; i < inSlots.size(); ++i) {
        const auto& inV = inSlots[i];
        const auto& outV = outSlots[i];
        if (!inV.nativeHandle || !outV.nativeHandle) {
            cleanupBindings();
            outError = "Missing AHardwareBuffer native handle in slot " + std::to_string(i);
            return false;
        }
        if (inV.desc.dtype != expectDtype || outV.desc.dtype != expectDtype ||
            inV.desc.layout != expectLayout || outV.desc.layout != expectLayout ||
            inV.desc.shape != mImpl->expectedInShape || outV.desc.shape != mImpl->expectedOutShape) {
            cleanupBindings();
            outError = "Zero-copy slot tensor format/shape mismatch";
            return false;
        }
        if (inV.byteSize < mImpl->compiledInBytes || outV.byteSize < mImpl->compiledOutBytes) {
            cleanupBindings();
            outError = "Zero-copy AHardwareBuffer smaller than compiled NNAPI tensor";
            return false;
        }

        Impl::ZeroCopySlotBinding b{};
        b.inHandle = inV.nativeHandle;
        b.outHandle = outV.nativeHandle;
        b.inBytes = mImpl->compiledInBytes;
        b.outBytes = mImpl->compiledOutBytes;

        int rcIn = api.memoryCreateFromAhb(static_cast<const AHardwareBuffer*>(inV.nativeHandle), &b.inMem);
        int rcOut = (rcIn == ANEURALNETWORKS_NO_ERROR)
                        ? api.memoryCreateFromAhb(static_cast<const AHardwareBuffer*>(outV.nativeHandle), &b.outMem)
                        : rcIn;
        if (rcIn != ANEURALNETWORKS_NO_ERROR || rcOut != ANEURALNETWORKS_NO_ERROR || !b.inMem || !b.outMem) {
            if (b.outMem && api.memoryFree) api.memoryFree(b.outMem);
            if (b.inMem && api.memoryFree) api.memoryFree(b.inMem);
            cleanupBindings();
            outError = "ANeuralNetworksMemory_createFromAHardwareBuffer failed (rcIn=" +
                       std::to_string(rcIn) + ", rcOut=" + std::to_string(rcOut) + ")";
            return false;
        }

        // Pre-bind per-slot reusable execution on Android 12+ (FL >= 5) for zero per-frame setup overhead
        if (api.executionSetReusable && mImpl->activeFeatureLevel >= kNnapiFeatureLevel5) {
            if (api.executionCreate(mImpl->compilation, &b.reusableExec) == ANEURALNETWORKS_NO_ERROR && b.reusableExec) {
                bool okReuse =
                    (api.executionSetReusable(b.reusableExec, true) == ANEURALNETWORKS_NO_ERROR) &&
                    (api.executionSetInputFromMemory(b.reusableExec, 0, nullptr, b.inMem, 0, b.inBytes) == ANEURALNETWORKS_NO_ERROR) &&
                    (api.executionSetOutputFromMemory(b.reusableExec, 0, nullptr, b.outMem, 0, b.outBytes) == ANEURALNETWORKS_NO_ERROR);
                if (!okReuse) {
                    api.executionFree(b.reusableExec);
                    b.reusableExec = nullptr;
                }
            }
        }
        bindings.push_back(b);
    }

    // Smoke-verify slot 0 with the same 3-stage fallback cascade as InferBuffersSync:
    //   1. reusable + burst -> 2. fresh + burst (disable reuse) -> 3. fresh + compute (disable burst)
    auto runProbeFresh = [&](bool useBurst) -> int {
        ANeuralNetworksExecution* exec = nullptr;
        int eRc = api.executionCreate(mImpl->compilation, &exec);
        if (eRc == ANEURALNETWORKS_NO_ERROR && exec) {
            eRc = api.executionSetInputFromMemory(exec, 0, nullptr, bindings[0].inMem, 0, bindings[0].inBytes);
            if (eRc == ANEURALNETWORKS_NO_ERROR) {
                eRc = api.executionSetOutputFromMemory(exec, 0, nullptr, bindings[0].outMem, 0, bindings[0].outBytes);
            }
            if (eRc == ANEURALNETWORKS_NO_ERROR) {
                eRc = (useBurst && mImpl->burst)
                          ? api.executionBurstCompute(exec, mImpl->burst)
                          : api.executionCompute(exec);
            }
            api.executionFree(exec);
        }
        return eRc;
    };

    int probeRc = ANEURALNETWORKS_NO_ERROR;
    if (bindings[0].reusableExec) {
        probeRc = mImpl->burst
                      ? api.executionBurstCompute(bindings[0].reusableExec, mImpl->burst)
                      : api.executionCompute(bindings[0].reusableExec);
        if (probeRc != ANEURALNETWORKS_NO_ERROR) {
            MNR_LOG_WARN("NNAPI AHB probe rejected reusable exec (rc=%d); disabling reuse and retrying", probeRc);
            for (auto& b : bindings) {
                if (b.reusableExec && api.executionFree) {
                    api.executionFree(b.reusableExec);
                    b.reusableExec = nullptr;
                }
            }
            probeRc = runProbeFresh(mImpl->burst != nullptr);
        }
    } else {
        probeRc = runProbeFresh(mImpl->burst != nullptr);
    }

    if (probeRc != ANEURALNETWORKS_NO_ERROR && mImpl->burst) {
        MNR_LOG_WARN("NNAPI AHB probe rejected Burst FMQ (rc=%d); disabling burst and retrying compute()", probeRc);
        if (api.burstFree) api.burstFree(mImpl->burst);
        mImpl->burst = nullptr;
        probeRc = runProbeFresh(false);
    }

    if (probeRc != ANEURALNETWORKS_NO_ERROR) {
        cleanupBindings();
        mImpl->RefreshActiveDeviceDetailLocked();
        outError = "NNAPI AHardwareBuffer execution probe failed (rc=" + std::to_string(probeRc) + ")";
        return false;
    }

    mImpl->zcSlots = std::move(bindings);
    mImpl->zeroCopyBound = true;
    mImpl->loggedTimingBreakdown = false;
    // Free unused host ASharedMemory staging buffers now that AHB zero-copy is active
    if (mImpl->reusableExec && api.executionFree) {
        api.executionFree(mImpl->reusableExec);
        mImpl->reusableExec = nullptr;
    }
    mImpl->inShared.Destroy(api);
    mImpl->outShared.Destroy(api);
    mImpl->RefreshActiveDeviceDetailLocked();
    MNR_LOG_INFO("Activated TRUE ZERO-COPY AHardwareBuffer NNAPI path on %s (%zu slots, in=%.1f KB, out=%.1f KB)",
                 mImpl->activeDeviceDetail.c_str(), mImpl->zcSlots.size(),
                 mImpl->compiledInBytes / 1024.0, mImpl->compiledOutBytes / 1024.0);
    return true;
#else
    (void)inSlots; (void)outSlots;
    outError = "Android NNAPI zero-copy only";
    return false;
#endif
}

void AndroidNnapiRuntime::UnbindZeroCopySlots() {
#if defined(MNR_PLATFORM_ANDROID)
    if (!mImpl) return;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    mImpl->ReleaseZeroCopyLocked();
    if (mImpl->loaded) {
        mImpl->RefreshActiveDeviceDetailLocked();
    }
#endif
}

float AndroidNnapiRuntime::InferBuffersSync(const NeuralBufferView& input,
                                            NeuralBufferView& output,
                                            std::string& outError) {
#if defined(MNR_PLATFORM_ANDROID)
    std::unique_lock<std::mutex> lock(mImpl->mutex);
    if (!mImpl->loaded || !mImpl->compilation) {
        outError = "Android NNAPI model not loaded";
        return -1.0f;
    }

    if (mImpl->zeroCopyBound && input.slotIndex < mImpl->zcSlots.size()) {
        auto& slot = mImpl->zcSlots[input.slotIndex];
        if (input.nativeHandle == slot.inHandle && output.nativeHandle == slot.outHandle) {
            const NnapiApi& api = GetNnapiApi();
            const auto t0 = std::chrono::steady_clock::now();

            auto runFreshZc = [&](bool useBurst) -> int {
                ANeuralNetworksExecution* exec = nullptr;
                int eRc = api.executionCreate(mImpl->compilation, &exec);
                if (eRc == ANEURALNETWORKS_NO_ERROR && exec) {
                    eRc = api.executionSetInputFromMemory(exec, 0, nullptr, slot.inMem, 0, slot.inBytes);
                    if (eRc == ANEURALNETWORKS_NO_ERROR) {
                        eRc = api.executionSetOutputFromMemory(exec, 0, nullptr, slot.outMem, 0, slot.outBytes);
                    }
                    if (eRc == ANEURALNETWORKS_NO_ERROR) {
                        eRc = (useBurst && mImpl->burst)
                                  ? api.executionBurstCompute(exec, mImpl->burst)
                                  : api.executionCompute(exec);
                    }
                    api.executionFree(exec);
                }
                return eRc;
            };

            int rc = ANEURALNETWORKS_NO_ERROR;
            if (slot.reusableExec) {
                rc = mImpl->burst
                         ? api.executionBurstCompute(slot.reusableExec, mImpl->burst)
                         : api.executionCompute(slot.reusableExec);
                if (rc != ANEURALNETWORKS_NO_ERROR) {
                    MNR_LOG_WARN("NNAPI zero-copy reusable exec failed (rc=%d); disabling reuse", rc);
                    for (auto& s : mImpl->zcSlots) {
                        if (s.reusableExec && api.executionFree) {
                            api.executionFree(s.reusableExec);
                            s.reusableExec = nullptr;
                        }
                    }
                    mImpl->RefreshActiveDeviceDetailLocked();
                    rc = runFreshZc(mImpl->burst != nullptr);
                }
            } else {
                rc = runFreshZc(mImpl->burst != nullptr);
            }

            if (rc != ANEURALNETWORKS_NO_ERROR && mImpl->burst) {
                MNR_LOG_WARN("NNAPI zero-copy burst failed (rc=%d); disabling Burst FMQ", rc);
                if (api.burstFree) api.burstFree(mImpl->burst);
                mImpl->burst = nullptr;
                mImpl->RefreshActiveDeviceDetailLocked();
                rc = runFreshZc(false);
            }

            if (rc != ANEURALNETWORKS_NO_ERROR) {
                outError = "NNAPI zero-copy AHB execution failed: rc=" + std::to_string(rc);
                return -1.0f;
            }

            const float npuMs = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (!mImpl->loggedTimingBreakdown) {
                mImpl->loggedTimingBreakdown = true;
                MNR_LOG_INFO("NNAPI ZERO-COPY AHB first inference on %s: total=%.2fms (pack=0.00ms, npuExec=%.2fms, unpack=0.00ms)",
                             mImpl->activeDeviceDetail.c_str(), npuMs, npuMs);
            }
            return npuMs;
        }
    }

    // Host fallback path (strictly verify FP32 NCHW and keep mImpl->mutex locked — zero TOCTOU race!)
    if (input.desc.dtype != NeuralDType::Float32 || output.desc.dtype != NeuralDType::Float32 ||
        input.desc.layout != NeuralTensorLayout::NCHW || output.desc.layout != NeuralTensorLayout::NCHW) {
        outError = "NNAPI host fallback requires FP32 NCHW tensor buffers";
        return -1.0f;
    }
    return mImpl->InferSyncHostLocked(static_cast<const float*>(input.hostPtr), input.desc,
                                      static_cast<float*>(output.hostPtr), output.desc, outError);
#else
    return INeuralRuntime::InferBuffersSync(input, output, outError);
#endif
}

float AndroidNnapiRuntime::InferSync(const float* inputData,
                                     const NeuralTensorDesc& inputDesc,
                                     float* outputData,
                                     const NeuralTensorDesc& outputDesc,
                                     std::string& outError) {
#if defined(MNR_PLATFORM_ANDROID)
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    return mImpl->InferSyncHostLocked(inputData, inputDesc, outputData, outputDesc, outError);
#else
    (void)inputData; (void)inputDesc; (void)outputData; (void)outputDesc;
    outError = "Android NNAPI runtime not available on this platform";
    return -1.0f;
#endif
}

#if defined(MNR_PLATFORM_ANDROID)
float AndroidNnapiRuntime::Impl::InferSyncHostLocked(const float* inputData,
                                                     const NeuralTensorDesc& inputDesc,
                                                     float* outputData,
                                                     const NeuralTensorDesc& outputDesc,
                                                     std::string& outError) {
    if (!loaded || !compilation) {
        outError = "Android NNAPI model not loaded";
        return -1.0f;
    }
    if (!inputData || !outputData) {
        outError = "Null tensor pointer passed to AndroidNnapiRuntime::InferSync";
        return -1.0f;
    }
    if (inputDesc.shape != expectedInShape || outputDesc.shape != expectedOutShape) {
        outError = "NNAPI static shape mismatch (expected grid reload)";
        return -1.0f;
    }

    const NnapiApi& api = GetNnapiApi();
    // Lazily (re)allocate ASharedMemory buffers if previously freed by BindZeroCopySlots (atomic rollback on error)
    if (!inShared.memory || !inShared.mapped || !outShared.memory || !outShared.mapped) {
        if (reusableExec && api.executionFree) {
            api.executionFree(reusableExec);
            reusableExec = nullptr;
        }
        inShared.Destroy(api);
        outShared.Destroy(api);
        std::string memErr;
        if (!inShared.Allocate(api, "mnr_nnapi_in", compiledInBytes, memErr) ||
            !outShared.Allocate(api, "mnr_nnapi_out", compiledOutBytes, memErr)) {
            inShared.Destroy(api);
            outShared.Destroy(api);
            outError = memErr;
            return -1.0f;
        }
    }

    const uint32_t HW = compiledH * compiledW;
    const auto t0 = std::chrono::steady_clock::now();

    PackInputTensor(inputData, inShared.mapped, 32u, HW, useFp16Tensors, useNchwLayout);
    const auto tPack = std::chrono::steady_clock::now();

    auto runFreshExecution = [&](bool useBurst) -> int {
        ANeuralNetworksExecution* exec = nullptr;
        int eRc = api.executionCreate(compilation, &exec);
        if (eRc == ANEURALNETWORKS_NO_ERROR && exec) {
            eRc = api.executionSetInputFromMemory(exec, 0, nullptr, inShared.memory, 0, inShared.byteSize);
            if (eRc == ANEURALNETWORKS_NO_ERROR) {
                eRc = api.executionSetOutputFromMemory(exec, 0, nullptr, outShared.memory, 0, outShared.byteSize);
            }
            if (eRc == ANEURALNETWORKS_NO_ERROR) {
                eRc = (useBurst && burst)
                          ? api.executionBurstCompute(exec, burst)
                          : api.executionCompute(exec);
            }
            api.executionFree(exec);
        }
        return eRc;
    };

    int rc = ANEURALNETWORKS_NO_ERROR;
    if (reusableExec) {
        rc = burst
                 ? api.executionBurstCompute(reusableExec, burst)
                 : api.executionCompute(reusableExec);
        if (rc != ANEURALNETWORKS_NO_ERROR) {
            MNR_LOG_WARN("NNAPI reusable execution failed (rc=%d); disabling reusable exec and retrying", rc);
            api.executionFree(reusableExec);
            reusableExec = nullptr;
            RefreshActiveDeviceDetailLocked();
            rc = runFreshExecution(burst != nullptr);
        }
    } else {
        rc = runFreshExecution(burst != nullptr);
    }

    if (rc != ANEURALNETWORKS_NO_ERROR && burst) {
        MNR_LOG_WARN("NNAPI burst execution failed (rc=%d); disabling Burst FMQ and retrying via compute()", rc);
        if (api.burstFree) {
            api.burstFree(burst);
        }
        burst = nullptr;
        RefreshActiveDeviceDetailLocked();
        rc = runFreshExecution(false);
    }

    if (rc != ANEURALNETWORKS_NO_ERROR) {
        outError = "NNAPI NPU execution failed: rc=" + std::to_string(rc);
        return -1.0f;
    }

    const auto tExec = std::chrono::steady_clock::now();

    UnpackOutputTensor(outShared.mapped, outputData, compiledOutC, HW, useFp16Tensors, useNchwLayout, compiledOutC == 3u);

    const auto t1 = std::chrono::steady_clock::now();
    const float totalMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
    if (!loggedTimingBreakdown) {
        loggedTimingBreakdown = true;
        const float packMs = std::chrono::duration<float, std::milli>(tPack - t0).count();
        const float npuMs = std::chrono::duration<float, std::milli>(tExec - tPack).count();
        const float unpackMs = std::chrono::duration<float, std::milli>(t1 - tExec).count();
        double sumOut = 0.0;
        float maxOut = 0.0f;
        const size_t nOut = static_cast<size_t>(HW) * compiledOutC;
        for (size_t i = 0; i < nOut; ++i) {
            sumOut += outputData[i];
            if (outputData[i] > maxOut) maxOut = outputData[i];
        }
        MNR_LOG_INFO("NNAPI first inference on %s: total=%.2fms (pack=%.2fms, npuExec=%.2fms, unpack=%.2fms) | outMean=%.4f, outMax=%.4f",
                     activeDeviceDetail.c_str(), totalMs, packMs, npuMs, unpackMs,
                     static_cast<float>(sumOut / std::max<size_t>(nOut, 1u)), maxOut);
    }
    return totalMs;
}
#endif

void AndroidNnapiRuntime::Unload() {
#if defined(MNR_PLATFORM_ANDROID)
    if (!mImpl) return;
    std::lock_guard<std::mutex> lock(mImpl->mutex);
    mImpl->ReleaseLocked();
#else
    if (mImpl) {
        std::lock_guard<std::mutex> lock(mImpl->mutex);
        mImpl->loaded = false;
        std::lock_guard<std::mutex> dLock(mImpl->detailMutex);
        mImpl->activeDeviceDetail.clear();
    }
#endif
}

} // namespace mnr
