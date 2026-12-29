#pragma once

#include "app/ImGuiOverlay.h"
#include "core/Timer.h"
#include "core/Types.h"
#include "neural/INeuralRuntime.h"
#include "neural/NeuralJobScheduler.h"
#include "neural/NeuralWeightBank.h"
#include "passes/LabTransportPass.h"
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
    std::string labDumpDir;
    std::vector<uint32_t> labCaptureFrames;
    bool labFixedSingleFrame = false;
    std::string labCliSummary;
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
    bool FlushLabPerfCsv();
    bool HasLabCaptureError() const { return mLabCaptureFailed; }
    bool HasLabPerfError() const { return mLabPerfWriteFailed; }
    bool IsLabPerfFinished() const { return mLabPerfMaxFrames > 0 && mLabPerfFlushed; }
    LabControls& GetLabControls() { return mLabControls; }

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
    RenderGraph mGraph;
    ImGuiOverlay mUi;
    BenchmarkRunner mBenchmark;
    FrameTimer mTimer;

    // Direct pointers to default passes (owned by mGraph)
    ShadowMapPass* mShadowPass = nullptr;
    TexCompareRefPass* mTexCompareRefPass = nullptr;
    GBufferPbrPass* mGBufferPass = nullptr;
    LabDirectPass* mLabDirectPass = nullptr;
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
    bool mIndirectGiHasData = false;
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
    bool mInLabMode = false;
    bool mHasSavedPreLabSettings = false;
    RenderSettings mSavedPreLabSettings;
    LabFrozenFrameMeta mLastLabFrozenMeta;
    bool mHasLabFrozenMeta = false;
    std::string mLabDumpDir;
    std::unordered_set<uint32_t> mLabCaptureFrameSet;
    bool mLabFixedSingleFrame = false;
    std::string mLabCliSummary;
    std::vector<LabCapturedFrameEntry> mLabCapturedEntries;
    bool mLabCaptureFailed = false;
    LabTransportMode mLabTransportMode = LabTransportMode::Off;
    bool mLabTransportReadback = false;
    bool mLabTransportDetail = false;

    struct LabPerfSample {
        uint64_t frame = 0;
        float cpuMs = 0.0f;
        uint64_t gpuSampleFrame = 0;
        uint8_t gpuValid = 0;
        float gpuSpanMs = 0.0f;
        float gpuTopSumMs = 0.0f;
        float labDirectMs = 0.0f;
        float labTransportMs = 0.0f;
        float stageMs[10]{};
    };
    std::string mLabPerfCsvPath;
    uint32_t mLabPerfMaxFrames = 0;
    bool mLabPerfFlushed = false;
    bool mLabPerfWriteFailed = false;
    std::vector<LabPerfSample> mLabPerfSamples;
};

} // namespace mnr
