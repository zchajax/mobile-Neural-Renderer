#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#if defined(MNR_PLATFORM_IOS)
#include <vulkan/vulkan.h>
// Static MoltenVK.xcframework exports Vulkan symbols directly; provide zero-overhead volk shims.
inline VkResult volkInitialize() { return VK_SUCCESS; }
inline void volkLoadInstance(VkInstance) {}
inline void volkLoadDevice(VkDevice) {}
#else
#include <volk.h>
#endif

#include "core/Log.h"

namespace mnr {

constexpr uint32_t kMaxFramesInFlight = 2;

enum class NeuralMode : int {
    Off = 0,               // Bilinear / traditional reference path
    TemporalUpscale = 1,   // Temporal Neural Super-Sampling (Tiny Residual MLP Compute)
    InlineMaterialMlp = 2  // Per-pixel inline 3-layer MLP (NTC / Neural Shading / PostFX template)
};

enum class DebugViewMode : int {
    FinalComposite = 0,
    SplitCompare = 1,      // Left: Baseline, Right: Neural Pass
    SceneColorLowRes = 2,
    Albedo = 3,
    WorldNormal = 4,
    Roughness = 5,
    MotionVectors = 6,
    Depth = 7,
    ErrorHeatmap = 8,      // |Neural - Baseline| amplified heatmap
    IndirectGiOnly = 9,    // Isolated indirect GI irradiance (for Neural GI verification)
    AmbientOcclusion = 10, // Mobile GTAO horizon-based contact visibility buffer
    SpecularIbl = 11,      // Isolated Mobile Split-Sum Specular IBL + Specular Occlusion
    CompressionError = 12  // Amplified |Compressed - Uncompressed| multi-channel PBR error heatmap (Texture Compression Lab)
};

enum class TextureCompressionMode : int {
    Uncompressed = 0, // Ground truth RGBA8 (128 bpp w/ mips across Albedo+Normal+ORM)
    Astc4x4 = 1,      // True Arm ASTC 4x4 hardware baseline (32 bpp w/ mips)
    Astc6x6 = 2,      // True Arm ASTC 6x6 hardware baseline (~14.3 bpp w/ mips)
    Astc8x8 = 3,      // True Arm ASTC 8x8 hardware baseline (~8.0 bpp w/ mips — exposes clear block artifacts)
    NtcStreaming = 4, // Unified .mntc NPU/GPU decode -> uncompressed cache (160 MiB Mip0 / 40 MiB Mip1)
    NtcTranscode = 5, // Unified .mntc NPU/GPU decode -> GPU online ETC2/EAC (mobile) or BC1/BC5 (PC) HW block cache (32 MiB / 8 MiB!)
    NtcInline = 6     // Unified .mntc zero-cache per-pixel GPU shader decode (~7.17 MiB active latents, no pre-decode pass)
};

enum class NtcBitrateTier : int {
    Medium = 0, // 4.78 bpp INT4 (512/256/128) — Balanced default (7.17 MiB / 12 mats)
    High   = 1, // 9.53 bpp INT8 (512/256/128) — Hero / Lobby HQ (14.29 MiB / 12 mats)
    Low    = 2, // 2.40 bpp INT8 (256/128/64)  — Props / Map Ground (3.61 MiB / 12 mats)
    Mixed  = 3  // MOBA Mixed-Tier: 4 Hero mats High + 4 Medium + 4 Props Low (ONE shared NPU decoder!)
};

inline const char* NtcBitrateTierId(NtcBitrateTier tier) {
    switch (tier) {
        case NtcBitrateTier::High:   return "high";
        case NtcBitrateTier::Low:    return "low";
        case NtcBitrateTier::Mixed:  return "mixed";
        case NtcBitrateTier::Medium:
        default:                     return "medium";
    }
}

enum class GiMode : int {
    Off = 0,               // Direct lighting only (no ambient / no GI)
    AnalyticAmbient = 1,   // Traditional constant/hemisphere mobile ambient baseline
    NeuralGi = 2           // NPU-accelerated Neural GI (with automatic Vulkan Compute GPU fallback)
};

enum class ScenePreset : int {
    SubPixelStress_NSS = 0,     // Optical Siemens Star + thin grates + grazing checkerboard + moving occluders
    CornellBox_GI = 1,          // Classic closed Cornell Box (red/green walls, area light, rotated tall/short blocks)
    SponzaAtrium_MultiLight = 2,// Two-story Sponza-inspired colonnade courtyard with banners & multi-light occlusion
    MaterialGallery_NTC = 3,    // 5x5 Roughness/Metallic PBR sphere matrix + high-freq texture calibration panels
    TextureCompressionLab = 4,  // 12x high-detail CC0 multi-channel PBR materials for ASTC vs NTC stress testing
    CustomGltf = 5              // External user-loaded glTF 2.0 / .glb scene
};

enum class TonemapMode : int {
    ACES = 0,
    Neutral = 1,
    Reinhard = 2,
    None = 3
};

enum class CameraMode : int {
    UEFreeFly = 0, // UE5 Viewport default: RMB/LMB in-place look, WASD+QE 3D fly, Alt+LMB orbit, MMB pan
    Orbit = 1      // Turntable orbit around focus target (LMB orbit, RMB look, MMB pan)
};

enum class MobileQualityPreset : int {
    Custom = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Ultra = 4
};

struct RenderSettings {
    ScenePreset scenePreset = ScenePreset::SubPixelStress_NSS;
    CameraMode cameraMode = CameraMode::UEFreeFly;

    // General mobile rendering feature toggles (UE5 Mobile / Unity URP style)
    bool enableShadows = true;
    int shadowResolution = 1024; // 512 / 1024 / 2048
    float shadowBias = 0.0025f;
    bool enableGtao = true;      // Mobile Horizon-Based GTAO (modulates indirect GI + crevices)
    bool gtaoHalfRes = false;    // Mobile Half-Res GTAO (1/4 pixel cost + LDS joint bilateral upsample)
    float gtaoRadius = 0.55f;    // World-space contact AO radius in meters
    float gtaoIntensity = 1.15f; // Perceptual AO strength exponent
    bool enableIbl = true;       // Mobile Split-Sum Specular IBL + Box Reflection Probe + Specular Occlusion
    float iblIntensity = 1.0f;   // Specular IBL intensity multiplier
    bool enableTranslucency = true;
    bool enableTaa = false;      // Standalone Mobile TAA (active when NeuralMode != TemporalUpscale)
    bool enablePostProcess = true;
    bool enableBloom = true;
    float bloomThreshold = 1.15f;
    float bloomIntensity = 0.35f;
    TonemapMode tonemapMode = TonemapMode::ACES;
    bool enableVignette = false;

    // Time-Of-Day (TOD) Dynamic Sun, Shadows, Sky & Relightable Neural GI
    bool enableTod = false;      // Toggle dynamic TOD lighting (sun arc + shadow sweep + sky + Neural GI)
    bool todAutoAdvance = false; // Automatically cycle time of day smoothly
    float todHour = 10.2f;       // Local solar hour [5.0..20.0] (6:00 sunrise, 12:00 noon, 18:00 sunset, 19:30 night)
    float todSpeed = 0.65f;      // Auto-advance speed in hours per second

    // Neural GI (NPU-first with automatic Vulkan Compute fallback)
    GiMode giMode = GiMode::NeuralGi;
    float giIntensity = 1.0f;
    int giBackendPref = 0;       // 0=Auto(NPU->GPU), 1=GPU Fallback, 2=ONNX DirectML, 3=ONNX CPU, 4=QNN, 5=MTK, 6=CoreML, 7=Android NNAPI
    bool giAsyncPipelined = true;// True: zero-bubble 3-slot GPU/NPU overlap; False: 0-frame Sync mode
    bool giShowBaselineSplit = false; // When SplitCompare is active, compare Direct/Ambient vs Neural GI
    int giGridScaleMode = 0;     // 0=High (320w / 1/2), 1=Medium (224w / 1/3), 2=Low (160w / 1/4)
    bool giUseInt8Lightmap = false; // Compress UV2 Lightmap to RGBA8_UNORM per-channel INT8 (50% VRAM & bandwidth)

    // Texture Compression Lab (ASTC 4x4 / 6x6 / 8x8 vs Mobile NTC multi-channel PBR stress test)
    TextureCompressionMode texCompressionMode = TextureCompressionMode::Uncompressed;
    bool texBudgetMode = false;   // Production Budget Mode: lazy-load Raw only for Split/Loupe/Heatmap & release post-bake latents/NPU!
    bool texSplitCompare = false; // When SplitCompare active in TexLab: Left = Raw Ground Truth, Right = Compressed
    float normalMapStrength = 1.0f;
    int ntcBackendPref = 0;       // 0=Auto(NPU->GPU FP16), 1=GPU Compute FP16(No-NPU), 2=NPU Single-Graph, 3=GPU Compute FP32
    int ntcTargetMip = 0;         // Unified .mntc Tier Cap: 0=1024px Flagship, 1=512px Low-End(1/4 Cost), 2=256px Ultra-Low(1/16)
    NtcBitrateTier ntcBitrateTier = NtcBitrateTier::Medium; // Per-asset bitrate tier: Medium(4.78) / High(9.53) / Low(2.40) / Mixed MOBA
    bool ntcInlineFast32 = false; // False: 64-wide Quality (10,752 MACs/px); True: 32-wide Fast Mobile (2,304 MACs/px, 4.67x fewer MACs)
    bool requestNtcBenchmark = false; // One-shot trigger to run cold-start decode/transcode benchmark across all 12 materials

    MobileQualityPreset qualityPreset = MobileQualityPreset::Custom;
    int targetFpsCap = 0;        // 0=Uncapped/VSync, 60, 90, 120 (mobile thermal-sustained pacing)

    float renderScale = 0.5f;  // Internal render scale (0.5x = 540p -> 1080p)
    bool enableJitter = true;
    bool enableNegativeMipBias = true; // log2(renderScale) mip bias for super-sampling (UE5 TSR / DLSS / NSS standard)
    // Default Off (standard bilinear/hardware upscale): flagship mobile GPUs already ship native upscalers
    // (MetalFX, Snapdragon GSR, Arm ASR); custom research NSS / Inline MLP remain opt-in via UI or --mode.
    NeuralMode neuralMode = NeuralMode::Off;
    DebugViewMode debugView = DebugViewMode::FinalComposite;
    float splitPosition = 0.5f;
    float neuralStrength = 1.0f;
    float temporalBlend = 0.88f;
    float exposure = 1.0f;
    bool animateScene = true;
    bool autoOrbitCamera = false;
    bool showImGui = true;
    bool useFp16Hint = true;

    // 4K Research Magnifier Loupe (Side-by-side zoomed Baseline vs Neural lens)
    bool enableLoupe = false;
    bool loupeFollowMouse = true;
    float loupeZoom = 4.0f;
    glm::vec2 loupeCenterUv{0.5f, 0.5f};

    // One-shot triggers (reset by app after execution)
    bool requestSceneSwitch = false;
    bool requestShadowResize = false;
    bool requestCameraReset = false;
    bool requestDatasetDump = false;
    bool requestWeightReload = false;
    bool requestScreenshot = false;
};

// Single source of truth for Mobile Scalability Presets (shared by Mobile boot, ImGui UI, and CLI --quality)
inline void ApplyMobileQualityPreset(RenderSettings& s, MobileQualityPreset preset) {
    s.qualityPreset = preset;
    if (preset == MobileQualityPreset::Low) {
        s.renderScale = 0.50f;
        s.giMode = GiMode::AnalyticAmbient;
        s.giGridScaleMode = 2; // 1/4 grid (160w)
        s.giUseInt8Lightmap = true;
        s.gtaoHalfRes = true;
        s.enableGtao = false;
        s.enableShadows = false;
        s.enableIbl = true;
        s.ntcTargetMip = 1; // Low-End: direct 512px decode from unified .mntc (4x faster & 4x less VRAM!)
    } else if (preset == MobileQualityPreset::Medium) {
        s.renderScale = 0.50f;
        s.giMode = GiMode::NeuralGi;
        s.giGridScaleMode = 2; // 1/4 grid (160w)
        s.giUseInt8Lightmap = true;
        s.gtaoHalfRes = true;
        s.enableGtao = true;
        s.enableShadows = true;
        s.enableIbl = true;
        s.ntcTargetMip = 1; // Mid-Range: direct 512px decode from unified .mntc
    } else if (preset == MobileQualityPreset::High) {
        s.renderScale = 0.50f;
        s.giMode = GiMode::NeuralGi;
        s.giGridScaleMode = 1; // 1/3 grid (224w)
        s.giUseInt8Lightmap = true;
        s.gtaoHalfRes = true;
        s.enableGtao = true;
        s.enableShadows = true;
        s.enableIbl = true;
        s.ntcTargetMip = 0; // Flagship High: full 1024px decode from unified .mntc
    } else if (preset == MobileQualityPreset::Ultra) {
        s.renderScale = 0.67f;
        s.giMode = GiMode::NeuralGi;
        s.giGridScaleMode = 0; // 1/2 grid (320w)
        s.giUseInt8Lightmap = false;
        s.gtaoHalfRes = false;
        s.enableGtao = true;
        s.enableShadows = true;
        s.enableIbl = true;
        s.ntcTargetMip = 0; // Flagship Ultra: full 1024px decode from unified .mntc
    }
}

struct PassTiming {
    std::string name;
    float gpuMs = 0.0f;
    float avgGpuMs = 0.0f;
};

inline const char* VkResultToString(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
        case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
        default: return "VK_RESULT_UNKNOWN";
    }
}

} // namespace mnr

#define MNR_VK_CHECK(expr)                                                                 \
    do {                                                                                   \
        VkResult _mnr_res = (expr);                                                        \
        if (_mnr_res != VK_SUCCESS) {                                                      \
            mnr::LogError("Vulkan error %s (%d) at %s:%d in %s",                           \
                          mnr::VkResultToString(_mnr_res), static_cast<int>(_mnr_res),     \
                          __FILE__, __LINE__, #expr);                                      \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)
