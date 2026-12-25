#include "neural/MobileNpuBackends.h"
#include "neural/AndroidNnapiRuntime.h"
#include "neural/OnnxRuntimeBackend.h"
#include "core/Log.h"

namespace mnr {

// ============================================================================
// Qualcomm QNN HTP (Android Snapdragon NPU)
// ============================================================================
bool QualcommQnnRuntime::IsAvailable() const {
#if defined(MNR_PLATFORM_ANDROID) && defined(MNR_ENABLE_QNN) && MNR_ENABLE_QNN
    return true;
#else
    return false;
#endif
}

std::string QualcommQnnRuntime::GetUnavailableReason() const {
#if !defined(MNR_PLATFORM_ANDROID)
    return "Android Snapdragon only";
#elif !defined(MNR_ENABLE_QNN) || !MNR_ENABLE_QNN
    return "QNN SDK not linked (build with -DMNR_ENABLE_QNN=ON)";
#else
    return {};
#endif
}

bool QualcommQnnRuntime::LoadModel(const NeuralModelPackage& /*pkg*/, std::string& outError) {
    outError = GetUnavailableReason();
    return false;
}

float QualcommQnnRuntime::InferSync(const float*, const NeuralTensorDesc&, float*, const NeuralTensorDesc&, std::string& outError) {
    outError = "Qualcomm QNN HTP runtime not active";
    return -1.0f;
}

// ============================================================================
// MediaTek NeuroPilot (Android Dimensity APU)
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
    return "NeuroPilot SDK not linked (build with -DMNR_ENABLE_NEUROPILOT=ON)";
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
// Apple CoreML (iOS Apple Neural Engine)
// ============================================================================
bool AppleCoreMlAneRuntime::IsAvailable() const {
#if defined(MNR_PLATFORM_IOS) && defined(MNR_ENABLE_COREML) && MNR_ENABLE_COREML
    return true;
#else
    return false;
#endif
}

std::string AppleCoreMlAneRuntime::GetUnavailableReason() const {
#if !defined(MNR_PLATFORM_IOS)
    return "iOS Apple Silicon only";
#elif !defined(MNR_ENABLE_COREML) || !MNR_ENABLE_COREML
    return "CoreML bridge not enabled (build with -DMNR_ENABLE_COREML=ON)";
#else
    return {};
#endif
}

bool AppleCoreMlAneRuntime::LoadModel(const NeuralModelPackage& /*pkg*/, std::string& outError) {
    outError = GetUnavailableReason();
    return false;
}

float AppleCoreMlAneRuntime::InferSync(const float*, const NeuralTensorDesc&, float*, const NeuralTensorDesc&, std::string& outError) {
    outError = "Apple CoreML ANE runtime not active";
    return -1.0f;
}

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
    // Always register universal Vulkan Compute fallback
    mProbes.push_back({
        NeuralBackendKind::VulkanComputeFallback,
        NeuralBackendName(NeuralBackendKind::VulkanComputeFallback),
        true,
        "Universal Vulkan 1.1 Compute Fallback"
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
            MNR_LOG_INFO("Neural feature '%s' activated runtime: %s", pkg.featureId.c_str(), rt->GetName());
            return rt;
        }
        lastErr = std::string(rt->GetName()) + " load failed: " + err;
        MNR_LOG_WARN("Neural runtime fallback for '%s': %s", pkg.featureId.c_str(), lastErr.c_str());
    }

    outFallbackReason = lastErr.empty()
                            ? "No hardware NPU runtime available -> Vulkan Compute Fallback"
                            : (lastErr + " -> Vulkan Compute Fallback");
    MNR_LOG_INFO("Neural feature '%s' using GPU fallback (%s)", pkg.featureId.c_str(), outFallbackReason.c_str());
    return nullptr;
}

} // namespace mnr
