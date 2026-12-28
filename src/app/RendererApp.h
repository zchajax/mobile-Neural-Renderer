#pragma once

#include "app/ImGuiOverlay.h"
#include "core/Timer.h"
#include "core/Types.h"
#include "neural/INeuralRuntime.h"
#include "neural/NeuralJobScheduler.h"
#include "neural/NeuralWeightBank.h"
#include "render_graph/RenderGraph.h"
#include "research/BenchmarkRunner.h"
#include "rhi/GpuProfiler.h"
#include "rhi/VulkanContext.h"
#include "rhi/VulkanSwapchain.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <functional>
#include <string>
#include <vector>

namespace mnr {

class ShadowMapPass;
class GBufferPbrPass;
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
    uint32_t width = 1280;
    uint32_t height = 720;
    bool headless = false;
    bool isMobileUi = false;
    bool vsync = true;
    std::string gltfPath;
    std::string upscalerWeightsPath;
    std::string inlineMlpWeightsPath;
    RenderSettings initialSettings;
    std::vector<const char*> extraInstanceExtensions;
    std::function<VkSurfaceKHR(VkInstance)> createSurfaceFn;
    void* nativeWindowHandle = nullptr;
};

class RendererApp {
public:
    ~RendererApp() { Shutdown(); }

    bool Initialize(const AppConfig& config);
    void Shutdown();
    void WaitIdle() { mCtx.WaitIdle(); }

    void OnWindowResized(uint32_t width, uint32_t height);
    void RenderFrame();

    // Research utilities callable from CLI or mobile triggers
    void StartBenchmark(uint32_t frames, const std::string& outputDir);
    bool IsBenchmarkFinished() const { return mBenchmark.IsFinished(); }
    bool DumpDataset(const std::string& outputDir);
    bool SaveScreenshot(const std::string& pngPath);

    // Unified Mobile Touch input API (Left half = Virtual Joystick movement, Right half = Look/Orbit)
    void SetVirtualJoystick(bool active, glm::vec2 originPx, glm::vec2 knobPx, float radiusPx, glm::vec2 axis);
    void HandleMobileLookDrag(float deltaX, float deltaY);
    void ResetCameraToSceneDefault();

    Camera& GetCamera() { return mCamera; }
    const Scene& GetScene() const { return mScene; }
    float GetLastDeltaSeconds() const { return mTimer.GetDeltaSeconds(); }
    RenderSettings& GetSettings() { return mSettings; }
    ImGuiOverlay& GetUi() { return mUi; }
    const VulkanContext& GetContext() const { return mCtx; }
    RenderGraph& GetRenderGraph() { return mGraph; }

private:
    void CreateSyncObjects();
    void DestroySyncObjects();
    void RecreateRenderFinishedSemaphores();
    void DestroyRenderFinishedSemaphores();
    void CreateRenderTargets(VkExtent2D displayExtent, float renderScale);
    void DestroyRenderTargets();
    void HandlePendingResizeOrScaleChange();

    VulkanContext mCtx;
    VulkanSwapchain mSwapchain;
    RenderTargets mTargets;
    GpuProfiler mProfiler;
    Scene mScene;
    Camera mCamera;
    NeuralWeightBank mWeights;
    NeuralRuntimeManager mNeuralRuntime;
    NeuralJobScheduler mNeuralScheduler;
    RenderGraph mGraph;
    ImGuiOverlay mUi;
    BenchmarkRunner mBenchmark;
    FrameTimer mTimer;

    // Direct pointers to default passes (owned by mGraph)
    ShadowMapPass* mShadowPass = nullptr;
    GBufferPbrPass* mGBufferPass = nullptr;
    GtaoPass* mGtaoPass = nullptr;
    NeuralGiPass* mGiPass = nullptr;
    IblPass* mIblPass = nullptr;
    TranslucentPass* mTranslucentPass = nullptr;
    NeuralUpscalePass* mUpscalePass = nullptr;
    NeuralMaterialMlpPass* mMlpPass = nullptr;
    TaaPass* mTaaPass = nullptr;
    BloomPass* mBloomPass = nullptr;
    CompositePass* mCompositePass = nullptr;

    VkCommandPool mCmdPool = VK_NULL_HANDLE;
    VkCommandBuffer mCmdBuffers[kMaxFramesInFlight]{};
    VkSemaphore mImageAvailableSems[kMaxFramesInFlight]{};
    std::vector<VkSemaphore> mRenderFinishedSems; // Indexed by swapchainImageIndex per Vulkan present spec!
    VkFence mInFlightFences[kMaxFramesInFlight]{};
    VkFence mHostSyncFence = VK_NULL_HANDLE;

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
    VkExtent2D mPendingExtent{1280, 720};
    bool mPendingResize = false;
    bool mVsync = true;
    void* mNativeWindowHandle = nullptr;
    VkFormat mSwapchainFormat = VK_FORMAT_UNDEFINED;
    uint32_t mSwapchainImageCount = 0;
    uint32_t mFrameIndex = 0;
    uint64_t mFrameNumber = 0;
    bool mIsMobileUi = false;
    VirtualJoystickVisual mJoystickVis;
    glm::vec2 mJoystickAxis{0.0f};
    std::string mStatusBanner;
    bool mInitialized = false;
};

} // namespace mnr
