#include "neural/MobileNpuBackends.h"
#include "neural/AndroidNnapiRuntime.h"
#include "neural/AppleCoreMlRuntime.h"
#include "neural/OnnxRuntimeBackend.h"
#include "neural/QualcommQnnRuntime.h"
#include "core/Log.h"

namespace mnr {

// ============================================================================
// MediaTek NeuroPilot (Android Dimensity Direct APU SDK Plugin)
// ============================================================================
bool MediaTekNeuroPilotRuntime::IsAvailable() const {
#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_NEUROPILOT) && MNR_ENABLE_NEUROPILOT
    return true;
#else
    return false;
#endif
}

std::string MediaTekNeuroPilotRuntime::GetUnavailableReason() const {
#if !defined(MNR_PLATFORM_ANDROID)
    return "Android MediaTek only";
#elif !defined(MNR_ENABLE_NEUROPILOT) || !MNR_ENABLE_NEUROPILOT
    return "NeuroPilot SDK not linked (Auto uses Zero-Copy NNAPI mtk-neuron)";
#else
    return {};
#endif
}

bool MediaTekNeuroPilotRuntime::LoadModel(const NeuralModelPackage& /*pkg*/, std::string& outError) {
    outError = GetUnavailableReason();
    return false;
}

float MediaTekNeuroPilotRuntime::InferSync(const float*, const NeuralTensorDesc&, float*, const NeuralTensorDesc&, std::string& outError) {
    outError = "MediaTek NeuroPilot runtime not active";
    return -1.0f;
}

// ============================================================================
// Apple CoreML (ANE) non-iOS stub (real Objective-C++ runtime in AppleCoreMlRuntime.mm)
// ============================================================================
#if !defined(MNR_PLATFORM_IOS) || !defined(MNR_ENABLE_COREML) || !MNR_ENABLE_COREML
struct AppleCoreMlAneRuntime::Impl {};

AppleCoreMlAneRuntime::AppleCoreMlAneRuntime() : mImpl(std::make_unique<Impl>()) {}
AppleCoreMlAneRuntime::~AppleCoreMlAneRuntime() = default;

bool AppleCoreMlAneRuntime::IsAvailable() const { return false; }

std::string AppleCoreMlAneRuntime::GetUnavailableReason() const {
#if !defined(MNR_PLATFORM_IOS)
    return "iOS Apple Silicon only";
#else
    return "CoreML bridge disabled (build with -DMNR_ENABLE_COREML=ON)";
#endif
}

std::string AppleCoreMlAneRuntime::GetAvailableDetail() const { return "Unavailable"; }
std::string AppleCoreMlAneRuntime::GetActiveDeviceDetail() const { return {}; }
bool AppleCoreMlAneRuntime::LoadModel(const NeuralModelPackage&, std::string& outError) {
    outError = GetUnavailableReason();
    return false;
}
bool AppleCoreMlAneRuntime::IsModelLoaded() const { return false; }
bool AppleCoreMlAneRuntime::SupportsDynamicShapes() const { return false; }
NeuralTensorSpec AppleCoreMlAneRuntime::GetPreferredInputSpec() const { return {}; }
NeuralTensorSpec AppleCoreMlAneRuntime::GetPreferredOutputSpec() const { return {}; }
bool AppleCoreMlAneRuntime::SupportsZeroCopyHandles() const { return false; }
bool AppleCoreMlAneRuntime::BindZeroCopySlots(const std::vector<NeuralBufferView>&,
                                              const std::vector<NeuralBufferView>&,
                                              std::string& outError) {
    outError = GetUnavailableReason();
    return false;
}
void AppleCoreMlAneRuntime::UnbindZeroCopySlots() {}
float AppleCoreMlAneRuntime::InferBuffersSync(const NeuralBufferView&, NeuralBufferView&, std::string& outError) {
    outError = GetUnavailableReason();
    return -1.0f;
}
float AppleCoreMlAneRuntime::InferSync(const float*, const NeuralTensorDesc&, float*, const NeuralTensorDesc&, std::string& outError) {
    outError = GetUnavailableReason();
    return -1.0f;
}
void AppleCoreMlAneRuntime::Unload() {}
#endif

// ============================================================================
// NeuralRuntimeManager: Priority Discovery + Graceful Fallback Orchestration
// ============================================================================
std::unique_ptr<INeuralRuntime> NeuralRuntimeManager::TryInstantiate(NeuralBackendKind kind) const {
    switch (kind) {
        case NeuralBackendKind::QualcommQnnHtp:
            return std::make_unique<QualcommQnnRuntime>();
        case NeuralBackendKind::MediaTekNeuroPilot:
            return std::make_unique<MediaTekNeuroPilotRuntime>();
        case NeuralBackendKind::AppleCoreMlAne:
            return std::make_unique<AppleCoreMlAneRuntime>();
        case NeuralBackendKind::AndroidNnapiNpu:
            return std::make_unique<AndroidNnapiRuntime>();
        case NeuralBackendKind::OnnxRuntimeDirectML:
            return std::make_unique<OnnxRuntimeBackend>(true);
        case NeuralBackendKind::OnnxRuntimeCpu:
            return std::make_unique<OnnxRuntimeBackend>(false);
        default:
            return nullptr;
    }
}

void NeuralRuntimeManager::Initialize() {
    if (mInitialized) return;
    mProbes.clear();

    const NeuralBackendKind candidates[] = {
        NeuralBackendKind::QualcommQnnHtp,
        NeuralBackendKind::MediaTekNeuroPilot,
        NeuralBackendKind::AppleCoreMlAne,
        NeuralBackendKind::AndroidNnapiNpu,
        NeuralBackendKind::OnnxRuntimeDirectML,
        NeuralBackendKind::OnnxRuntimeCpu
    };

    MNR_LOG_INFO("================ Neural / NPU Runtime Probe ================");
    for (NeuralBackendKind k : candidates) {
        auto rt = TryInstantiate(k);
        if (!rt) continue;
        RuntimeProbeEntry e{};
        e.kind = k;
        e.name = rt->GetName();
        e.available = rt->IsAvailable();
        e.detail = e.available ? rt->GetAvailableDetail() : rt->GetUnavailableReason();
        mProbes.push_back(e);
        MNR_LOG_INFO("  %-32s : %s (%s)", e.name.c_str(), e.available ? "AVAILABLE" : "unavailable", e.detail.c_str());
    }
    // Always register universal GPU Compute fallback (Vulkan on Win/Android, Metal on iOS)
    mProbes.push_back({
        NeuralBackendKind::VulkanComputeFallback,
        NeuralBackendName(NeuralBackendKind::VulkanComputeFallback),
        true,
#if defined(MNR_PLATFORM_IOS)
        "Universal Metal 2.4 Compute Fallback"
#else
        "Universal Vulkan 1.1 Compute Fallback"
#endif
    });
    MNR_LOG_INFO("  %-32s : AVAILABLE (Universal Fallback)", NeuralBackendName(NeuralBackendKind::VulkanComputeFallback));
    MNR_LOG_INFO("============================================================");
    mInitialized = true;
}

void NeuralRuntimeManager::Shutdown() {
    mProbes.clear();
    mInitialized = false;
}

bool NeuralRuntimeManager::HasAnyHostNpuRuntime() const {
    for (const auto& p : mProbes) {
        if (p.available && IsHardwareNpuKind(p.kind)) return true;
    }
    return false;
}

std::unique_ptr<INeuralRuntime> NeuralRuntimeManager::CreateRuntimeForPackage(
    const NeuralModelPackage& pkg,
    NeuralBackendKind preference,
    std::string& outFallbackReason) const {
    outFallbackReason.clear();

    if (preference == NeuralBackendKind::VulkanComputeFallback) {
        outFallbackReason = "User selected GPU Compute Fallback";
        return nullptr;
    }

    std::vector<NeuralBackendKind> order;
    if (preference == NeuralBackendKind::Auto) {
        // Priority: Mobile hardware NPUs (vendor SDK -> NNAPI) -> Desktop ONNX -> (nullptr = GPU fallback)
        order = {
            NeuralBackendKind::QualcommQnnHtp,
            NeuralBackendKind::MediaTekNeuroPilot,
            NeuralBackendKind::AppleCoreMlAne,
            NeuralBackendKind::AndroidNnapiNpu,
            NeuralBackendKind::OnnxRuntimeDirectML,
            NeuralBackendKind::OnnxRuntimeCpu
        };
    } else if (preference == NeuralBackendKind::OnnxRuntimeDirectML) {
        order = {NeuralBackendKind::OnnxRuntimeDirectML, NeuralBackendKind::OnnxRuntimeCpu};
    } else {
        order = {preference};
    }

    std::string lastErr;
    for (NeuralBackendKind k : order) {
        auto rt = TryInstantiate(k);
        if (!rt) continue;
        if (!rt->IsAvailable()) {
            if (preference != NeuralBackendKind::Auto) {
                lastErr = std::string(rt->GetName()) + ": " + rt->GetUnavailableReason();
            }
            continue;
        }
        std::string err;
        if (rt->LoadModel(pkg, err)) {
            if (preference != NeuralBackendKind::Auto && rt->GetKind() != preference) {
                outFallbackReason = lastErr.empty()
                                        ? (std::string("Requested ") + NeuralBackendName(preference) +
                                           " unavailable -> downgraded to " + rt->GetName())
                                        : (lastErr + " -> downgraded to " + rt->GetName());
                MNR_LOG_WARN("Neural feature '%s' downgraded from %s to %s (%s)",
                             pkg.featureId.c_str(), NeuralBackendName(preference),
                             rt->GetName(), outFallbackReason.c_str());
            } else {
                MNR_LOG_INFO("Neural feature '%s' activated runtime: %s", pkg.featureId.c_str(), rt->GetName());
            }
            return rt;
        }
        lastErr = std::string(rt->GetName()) + " load failed: " + err;
        MNR_LOG_WARN("Neural runtime fallback for '%s': %s", pkg.featureId.c_str(), lastErr.c_str());
    }

    outFallbackReason = lastErr.empty()
                            ? "No external neural runtime available -> GPU Compute Fallback"
                            : (lastErr + " -> GPU Compute Fallback");
    MNR_LOG_INFO("Neural feature '%s' using GPU fallback (%s)", pkg.featureId.c_str(), outFallbackReason.c_str());
    return nullptr;
}

} // namespace mnr
