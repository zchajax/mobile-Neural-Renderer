#pragma once

#include "app/ImGuiOverlay.h"
#include "app/ModuleRegistry.h"
#include "core/OptionRegistry.h"
#include "core/TelemetrySink.h"
#include "core/Timer.h"
#include "core/Types.h"
#include "neural/INeuralRuntime.h"
#include "neural/NeuralJobScheduler.h"
#include "neural/NeuralWeightBank.h"
#include "passes/LabTransportPass.h"
#include "render_graph/DebugViewRegistry.h"
#include "render_graph/RenderGraph.h"
#include "research/BenchmarkRunner.h"
#include "research/LabCapture.h"
#include "research/LabSnapshot.h"
#include "rhi/Rhi.h"
#include "scene/Camera.h"
#include "scene/DynamicGiLab.h"
#include "scene/Scene.h"

#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace mnr {

class ShadowMapPass;
class TexCompareRefPass;
class GBufferPbrPass;
class LabDirectPass;
class LabGiSolverPass;
class GtaoPass;
class NeuralGiPass;
class IblPass;
class TranslucentPass;
class NeuralUpscalePass;
class NeuralMaterialMlpPass;
class TaaPass;
class BloomPass;
class CompositePass;

struct AppConfig {
    rhi::BackendType backend =
#if defined(MNR_PLATFORM_IOS)
        rhi::BackendType::Metal;
#else
        rhi::BackendType::Vulkan;
#endif
    uint32_t width = 1280;
    uint32_t height = 720;
    bool headless = false;
    bool isMobileUi = false;
    bool vsync = true;
    std::string gltfPath;
    std::string upscalerWeightsPath;
    std::string inlineMlpWeightsPath;
    RenderSettings initialSettings;
    LabControls initialLabControls;
    std::string labSnapshotPath;
    LabTransportMode labTransportMode = LabTransportMode::Off;
    bool labTransportDetail = false;
    std::string labPerfCsvPath;
    uint32_t labPerfMaxFrames = 0;
    std::string labGnnWeightsPath;
    std::string labGnnDumpPath;
    std::string labDumpDir;
    std::vector<uint32_t> labCaptureFrames;
    bool labFixedSingleFrame = false;
    std::string labCliSummary;
    std::vector<std::pair<std::string, std::string>> optionOverrides; // Deferred --set / Android set.* overrides
    std::vector<const char*> extraPlatformExtensions;
    std::function<uint64_t(void*)> createVulkanSurfaceFn;
    void* nativeWindowHandle = nullptr;
};

class RendererApp {
public:
    ~RendererApp() { Shutdown(); }

    bool Initialize(const AppConfig& config);
    void Shutdown();
    void WaitIdle() { if (mDevice) mDevice->WaitIdle(); }

    void OnWindowResized(uint32_t width, uint32_t height);
    void RenderFrame();
    bool HasRenderError() const { return mRenderFailed; }

    // Research utilities callable from CLI or mobile triggers
    void StartBenchmark(uint32_t frames, const std::string& outputDir);
    bool IsBenchmarkFinished() const { return mBenchmark.IsFinished(); }
    bool DumpDataset(const std::string& outputDir);
    bool SaveScreenshot(const std::string& pngPath);
    bool FinalizeLabCapture();
    bool FinalizeLabGnnDump();
    bool FlushLabPerfCsv();
    bool HasLabCaptureError() const { return mLabCaptureFailed; }
    bool HasLabPerfError() const { return mPerfRecorder.HasWriteError(); }
    bool IsLabPerfFinished() const { return mPerfRecorder.IsFinished(); }
    LabControls& GetLabControls() { return mLabControls; }
    OptionRegistry& GetOptions() { return mOptions; }
    const TelemetrySink& GetTelemetry() const { return mTelemetry; }
    DebugViewRegistry& GetDebugViews() { return mDebugViews; }
    ModuleRegistry& GetModules() { return mModules; }

    // Unified Mobile Touch input API (Left half = Virtual Joystick movement, Right half = Look/Orbit)
    void SetVirtualJoystick(bool active, glm::vec2 originPx, glm::vec2 knobPx, float radiusPx, glm::vec2 axis);
    void HandleMobileLookDrag(float deltaX, float deltaY);
    void ResetCameraToSceneDefault();

    Camera& GetCamera() { return mCamera; }
    const Scene& GetScene() const { return mScene; }
    float GetLastDeltaSeconds() const { return mTimer.GetDeltaSeconds(); }
    RenderSettings& GetSettings() { return mSettings; }
    ImGuiOverlay& GetUi() { return mUi; }
    const rhi::IRhiDevice& GetDevice() const { return *mDevice; }
    RenderGraph& GetRenderGraph() { return mGraph; }

private:
    void CreateRenderTargets(rhi::Extent2D displayExtent, float renderScale);
    bool EnsureReferenceColorTarget();
    void DestroyRenderTargets();
    bool HandlePendingResizeOrScaleChange();

    std::unique_ptr<rhi::IRhiDevice> mDevice;
    RenderTargets mTargets;
    Scene mScene;
    Camera mCamera;
    NeuralWeightBank mWeights;
    NeuralRuntimeManager mNeuralRuntime;
    NeuralJobScheduler mNeuralScheduler;
    std::unique_ptr<LabSnapshot> mLabSnapshot; // Declared before mGraph so LabTransportPass reference stays valid on unwind
    DebugViewRegistry mDebugViews;
    ModuleRegistry mModules;                   // Declared before mGraph so module state outlives module-owned passes
    RenderGraph mGraph;
    ImGuiOverlay mUi;
    BenchmarkRunner mBenchmark;
    FrameTimer mTimer;

    // Direct pointers to default passes (owned by mGraph)
    ShadowMapPass* mShadowPass = nullptr;
    TexCompareRefPass* mTexCompareRefPass = nullptr;
    GBufferPbrPass* mGBufferPass = nullptr;
    LabDirectPass* mLabDirectPass = nullptr;
    LabGiSolverPass* mLabGiSolverPass = nullptr;
    LabTransportPass* mLabTransportPass = nullptr;
    GtaoPass* mGtaoPass = nullptr;
    NeuralGiPass* mGiPass = nullptr;
    IblPass* mIblPass = nullptr;
    TranslucentPass* mTranslucentPass = nullptr;
    NeuralUpscalePass* mUpscalePass = nullptr;
    NeuralMaterialMlpPass* mMlpPass = nullptr;
    TaaPass* mTaaPass = nullptr;
    BloomPass* mBloomPass = nullptr;
    CompositePass* mCompositePass = nullptr;

    RenderSettings mSettings;
    float mAppliedRenderScale = 0.5f;
    int mAppliedGiGridScaleMode = 0;
    bool mAppliedGiInt8Lightmap = false;
    NeuralMode mLastNeuralMode = NeuralMode::Off;
    GiMode mLastGiMode = GiMode::NeuralGi;
    TextureCompressionMode mLastTexCompressionMode = TextureCompressionMode::Uncompressed;
    int mLastNtcBackendPref = 0;
    int mLastNtcTargetMip = 0;
    NtcBitrateTier mLastNtcBitrateTier = NtcBitrateTier::Medium;
    bool mLastNtcInlineFast32 = false;
    bool mLastTexBudgetMode = false;
    bool mLastUseFp16Hint = true;
    bool mLastGtaoEnabled = true;
    bool mLastShadowsEnabled = true;
    bool mLastTaaEnabled = false;
    bool mLastViewUsedJitter = false;
    bool mReferenceColorFullRes = false;
    rhi::Extent2D mPendingExtent{1280, 720};
    bool mPendingResize = false;
    bool mVsync = true;
    void* mNativeWindowHandle = nullptr;
    rhi::Format mSwapchainFormat = rhi::Format::Undefined;
    uint32_t mSwapchainImageCount = 0;
    uint64_t mFrameNumber = 0;
    bool mIsMobileUi = false;
    VirtualJoystickVisual mJoystickVis;
    glm::vec2 mJoystickAxis{0.0f};
    std::string mStatusBanner;
    bool mInitialized = false;
    bool mRenderFailed = false;

    // DynamicGI_Lab deterministic replay & capture state
    LabDefinition mLabDef;
    LabControls mLabControls;
    LabState mLabCurrState;
    LabState mLabPrevState;
    bool mHasLabPrevState = false;
    double mLabAnimAccumSec = 0.0;
    bool mInLabMode = false;
    bool mHasSavedPreLabSettings = false;
    RenderSettings mSavedPreLabSettings;
    bool mInTexLabMode = false;
    bool mHasSavedPreTexLabScale = false;
    float mSavedPreTexLabRenderScale = 0.5f;
    MobileQualityPreset mSavedPreTexLabQualityPreset = MobileQualityPreset::Medium;
    LabFrozenFrameMeta mLastLabFrozenMeta;
    bool mHasLabFrozenMeta = false;
    std::string mLabDumpDir;
    std::string mLabGnnWeightsPath;
    std::string mLabGnnDumpPath;
    std::unordered_set<uint32_t> mLabCaptureFrameSet;
    bool mLabFixedSingleFrame = false;
    std::string mLabCliSummary;
    std::vector<LabCapturedFrameEntry> mLabCapturedEntries;
    bool mLabCaptureFailed = false;
    LabTransportMode mLabTransportMode = LabTransportMode::Off;
    bool mLabTransportReadback = false;
    bool mLabTransportDetail = false;

    OptionRegistry mOptions;
    TelemetrySink mTelemetry;
    FramePerfRecorder mPerfRecorder;
};

} // namespace mnr
