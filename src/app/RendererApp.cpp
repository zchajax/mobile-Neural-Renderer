#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "passes/BloomPass.h"
#include "passes/CompositePass.h"
#include "passes/GBufferPbrPass.h"
#include "passes/GtaoPass.h"
#include "passes/IblPass.h"
#include "passes/NeuralGiPass.h"
#include "passes/NeuralMaterialMlpPass.h"
#include "passes/NeuralUpscalePass.h"
#include "passes/ShadowMapPass.h"
#include "passes/TaaPass.h"
#include "passes/TranslucentPass.h"
#include "research/DatasetDumper.h"
#include "rhi/VulkanResources.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mnr {

bool RendererApp::Initialize(const AppConfig& config) {
    mSettings = config.initialSettings;
    mIsMobileUi = config.isMobileUi;
    if (mIsMobileUi) {
        mSettings.cameraMode = CameraMode::UEFreeFly;
        mSettings.loupeFollowMouse = false;
        mJoystickVis.showRestingPad = true;
        // Mobile-optimized High defaults: Half-Res GTAO + 1/3 GI Grid + INT8 UV2 Lightmap (50% VRAM)
        if (mSettings.qualityPreset == MobileQualityPreset::Custom) {
            ApplyMobileQualityPreset(mSettings, MobileQualityPreset::High);
        }
    }
    mAppliedRenderScale = std::clamp(mSettings.renderScale, 0.25f, 1.0f);
    mAppliedGiGridScaleMode = std::clamp(mSettings.giGridScaleMode, 0, 2);
    mAppliedGiInt8Lightmap = mSettings.giUseInt8Lightmap;
    mLastNeuralMode = mSettings.neuralMode;
    mLastGiMode = mSettings.giMode;
    mLastTexCompressionMode = mSettings.texCompressionMode;
    mLastNtcBackendPref = mSettings.ntcBackendPref;
    mLastNtcTargetMip = mSettings.ntcTargetMip;
    mLastNtcBitrateTier = mSettings.ntcBitrateTier;
    mLastNtcInlineFast32 = mSettings.ntcInlineFast32;
    mLastTexBudgetMode = mSettings.texBudgetMode;
    mLastUseFp16Hint = mSettings.useFp16Hint;
    mLastGtaoEnabled = mSettings.enableGtao;
    mLastShadowsEnabled = mSettings.enableShadows;
    mLastTaaEnabled = mSettings.enableTaa;
    mVsync = config.vsync;
    mNativeWindowHandle = config.nativeWindowHandle;
    const uint32_t safeWidth = std::max(1u, config.width);
    const uint32_t safeHeight = std::max(1u, config.height);
    mPendingExtent = {safeWidth, safeHeight};

    VulkanInitParams vkParams{};
    vkParams.appName = "MobileNeuralRenderer";
    vkParams.headless = config.headless;
    vkParams.extraInstanceExtensions = config.extraInstanceExtensions;
    vkParams.createSurfaceFn = config.createSurfaceFn;

    if (!mCtx.Initialize(vkParams)) {
        return false;
    }

    VkExtent2D displayExtent{safeWidth, safeHeight};
    VkFormat outputFormat = VK_FORMAT_R8G8B8A8_UNORM;

    if (!config.headless) {
        if (!mSwapchain.Create(mCtx, safeWidth, safeHeight, mVsync)) {
            return false;
        }
        displayExtent = mSwapchain.GetExtent();
        outputFormat = mSwapchain.GetFormat();
        mSwapchainFormat = outputFormat;
        mSwapchainImageCount = mSwapchain.GetImageCount();
    }

    CreateSyncObjects();
    mProfiler.Initialize(mCtx);

    // Create shared samplers once
    mTargets.linearSampler = rhi::CreateSampler(mCtx, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    mTargets.nearestSampler = rhi::CreateSampler(mCtx, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    mTargets.repeatSampler = rhi::CreateSampler(mCtx, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT);
    mTargets.shadowSampler = rhi::CreateShadowSampler(mCtx);

    CreateRenderTargets(displayExtent, mAppliedRenderScale);

    // Initialize pluggable NPU / ONNX / Fallback runtime manager & async worker thread
    // BEFORE Scene::LoadPreset so --tex-mode ntc can use Hardware NPU / DirectML on boot!
    mNeuralRuntime.Initialize();
    mNeuralScheduler.Initialize();

    const bool initNeedsTexRef =
        (mSettings.texCompressionMode == TextureCompressionMode::Uncompressed) ||
        (mSettings.debugView == DebugViewMode::SplitCompare) ||
        (mSettings.debugView == DebugViewMode::ErrorHeatmap) ||
        (mSettings.debugView == DebugViewMode::CompressionError) ||
        mSettings.enableLoupe;

    // Load scene (custom glTF or chosen classic benchmark preset)
    if (!config.gltfPath.empty()) {
        if (mScene.LoadGltf(mCtx, config.gltfPath)) {
            mSettings.scenePreset = ScenePreset::CustomGltf;
        } else {
            mScene.LoadPreset(mCtx, mSettings.scenePreset, mSettings.texBudgetMode,
                              mSettings.texCompressionMode, initNeedsTexRef);
        }
    } else {
        mScene.LoadPreset(mCtx, mSettings.scenePreset, mSettings.texBudgetMode,
                          mSettings.texCompressionMode, initNeedsTexRef);
    }
    if (mScene.HasPbrLabMaterials()) {
        mScene.SwitchPbrCompressionMode(mCtx, mSettings.texCompressionMode,
                                        &mNeuralRuntime, &mNeuralScheduler,
                                        mSettings.ntcBackendPref, mSettings.ntcTargetMip,
                                        mSettings.useFp16Hint, false, mSettings.ntcInlineFast32,
                                        mSettings.texBudgetMode, initNeedsTexRef,
                                        mSettings.ntcBitrateTier);
        mSettings.texCompressionMode = mScene.GetActiveTexCompressionMode();
        mLastTexCompressionMode = mSettings.texCompressionMode;
    }

    ShadowMapPass::UpdateSceneLighting(mScene, mSettings, mTargets);

    mCamera.SetAspect(static_cast<float>(displayExtent.width) / static_cast<float>(displayExtent.height));
    mCamera.SetTarget(mScene.GetSuggestedCameraTarget(), mScene.GetSuggestedCameraDistance(),
                      mScene.GetSuggestedCameraYaw(), mScene.GetSuggestedCameraPitch());

    // Initialize neural weights (.mnrw or analytic bootstrap)
    mWeights.Initialize(mCtx);
    if (!config.upscalerWeightsPath.empty()) {
        mWeights.LoadUpscalerWeights(mCtx, config.upscalerWeightsPath);
    }
    if (!config.inlineMlpWeightsPath.empty()) {
        mWeights.LoadInlineMlpWeights(mCtx, config.inlineMlpWeightsPath);
    }

    // Build UE RDG-inspired default research pipeline
    mShadowPass = mGraph.AddPass<ShadowMapPass>();
    mGBufferPass = mGraph.AddPass<GBufferPbrPass>();
    mGtaoPass = mGraph.AddPass<GtaoPass>();
    mGiPass = mGraph.AddPass<NeuralGiPass>();
    mGiPass->SetGridScaleMode(mAppliedGiGridScaleMode);
    mGiPass->SetUseInt8Lightmap(mCtx, mAppliedGiInt8Lightmap);
    mIblPass = mGraph.AddPass<IblPass>();
    mTranslucentPass = mGraph.AddPass<TranslucentPass>();
    mUpscalePass = mGraph.AddPass<NeuralUpscalePass>();
    mMlpPass = mGraph.AddPass<NeuralMaterialMlpPass>();
    mTaaPass = mGraph.AddPass<TaaPass>();
    mBloomPass = mGraph.AddPass<BloomPass>();
    mCompositePass = mGraph.AddPass<CompositePass>();

    mGraph.InitializeAll(mCtx, mTargets, outputFormat);

    mGBufferPass->UpdateSceneTextures(mCtx, mScene, mTargets.repeatSampler);
    mUpscalePass->BindWeightBuffer(mCtx, mWeights.GetUpscalerBuffer());
    mMlpPass->BindWeightBuffer(mCtx, mWeights.GetInlineMlpBuffer());

    if (config.headless) {
        mCompositePass->SetOutputViews(mCtx, {mTargets.headlessColor.view}, displayExtent);
    } else {
        std::vector<VkImageView> views;
        for (uint32_t i = 0; i < mSwapchain.GetImageCount(); ++i) {
            views.push_back(mSwapchain.GetImageView(i));
        }
        mCompositePass->SetOutputViews(mCtx, views, displayExtent);
        mUi.Initialize(mCtx, mCompositePass->GetRenderPass(), mSwapchain.GetImageCount(),
                       config.nativeWindowHandle, displayExtent, config.isMobileUi);
    }

    mInitialized = true;
    mTimer.Tick(); // Reset timer baseline after initialization so first benchmark frame excludes startup time
    MNR_LOG_INFO("MobileNeuralRenderer initialized (%ux%u, renderScale=%.2f, headless=%d)",
                 displayExtent.width, displayExtent.height, mAppliedRenderScale, config.headless ? 1 : 0);
    return true;
}

void RendererApp::CreateSyncObjects() {
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = mCtx.GetGraphicsQueueFamily();
    MNR_VK_CHECK(vkCreateCommandPool(mCtx.GetDevice(), &pci, nullptr, &mCmdPool));

    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = mCmdPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = kMaxFramesInFlight;
    MNR_VK_CHECK(vkAllocateCommandBuffers(mCtx.GetDevice(), &ai, mCmdBuffers));

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        MNR_VK_CHECK(vkCreateSemaphore(mCtx.GetDevice(), &sci, nullptr, &mImageAvailableSems[i]));
        MNR_VK_CHECK(vkCreateFence(mCtx.GetDevice(), &fci, nullptr, &mInFlightFences[i]));
    }
    RecreateRenderFinishedSemaphores();
    VkFenceCreateInfo syncFci{};
    syncFci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    MNR_VK_CHECK(vkCreateFence(mCtx.GetDevice(), &syncFci, nullptr, &mHostSyncFence));
}

void RendererApp::RecreateRenderFinishedSemaphores() {
    DestroyRenderFinishedSemaphores();
    if (mCtx.IsHeadless()) return;
    uint32_t count = std::max<uint32_t>(mSwapchain.GetImageCount(), kMaxFramesInFlight);
    mRenderFinishedSems.resize(count, VK_NULL_HANDLE);
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
    for (uint32_t i = 0; i < count; ++i) {
        MNR_VK_CHECK(vkCreateSemaphore(mCtx.GetDevice(), &sci, nullptr, &mRenderFinishedSems[i]));
    }
}

void RendererApp::DestroyRenderFinishedSemaphores() {
    VkDevice dev = mCtx.GetDevice();
    for (VkSemaphore sem : mRenderFinishedSems) {
        if (sem != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, sem, nullptr);
        }
    }
    mRenderFinishedSems.clear();
}

void RendererApp::DestroySyncObjects() {
    VkDevice dev = mCtx.GetDevice();
    DestroyRenderFinishedSemaphores();
    if (mHostSyncFence) {
        vkDestroyFence(dev, mHostSyncFence, nullptr);
        mHostSyncFence = VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (mImageAvailableSems[i]) vkDestroySemaphore(dev, mImageAvailableSems[i], nullptr);
        if (mInFlightFences[i]) vkDestroyFence(dev, mInFlightFences[i], nullptr);
    }
    if (mCmdPool) {
        vkDestroyCommandPool(dev, mCmdPool, nullptr);
        mCmdPool = VK_NULL_HANDLE;
    }
}

void RendererApp::CreateRenderTargets(VkExtent2D displayExtent, float renderScale) {
    DestroyRenderTargets();

    displayExtent.width = std::max(1u, displayExtent.width);
    displayExtent.height = std::max(1u, displayExtent.height);
    mTargets.displayExtent = displayExtent;
    uint32_t rw = std::max(64u, static_cast<uint32_t>(std::round(displayExtent.width * renderScale)));
    uint32_t rh = std::max(64u, static_cast<uint32_t>(std::round(displayExtent.height * renderScale)));
    mTargets.renderExtent = {rw, rh};

    VkImageUsageFlags colorUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImageUsageFlags sceneColorUsage = colorUsage | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageUsageFlags storageUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    mTargets.sceneColor = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, sceneColorUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_SceneColor");
    mTargets.indirectGi = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, storageUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_IndirectGI");
    mTargets.albedo = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R8G8B8A8_UNORM, colorUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_Albedo");
    mTargets.normalRoughness = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, colorUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_NormalRoughness");
    mTargets.motionVectors = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, colorUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_MotionVectorsUv2");
    mTargets.depth = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_D32_SFLOAT,
                                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                        VK_IMAGE_ASPECT_DEPTH_BIT, "RT_Depth");
    mTargets.aoRaw = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R8_UNORM, storageUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_GtaoRaw");
    mTargets.aoBuffer = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R8_UNORM, storageUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_GtaoDenoised");
    mTargets.aoHistory = rhi::CreateImage2D(mCtx, rw, rh, VK_FORMAT_R8_UNORM, storageUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_GtaoHistory");

    // Mobile Directional Shadow Map (D16_UNORM: half memory & bandwidth on Adreno/Mali/Apple)
    uint32_t shadowRes = static_cast<uint32_t>(std::clamp(mSettings.shadowResolution, 512, 2048));
    mTargets.shadowExtent = {shadowRes, shadowRes};
    mTargets.shadowMap = rhi::CreateImage2D(mCtx, shadowRes, shadowRes, VK_FORMAT_D16_UNORM,
                                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                            VK_IMAGE_ASPECT_DEPTH_BIT, "RT_ShadowMap_D16");

    // Quarter-res Bloom ping-pong targets
    uint32_t bw = std::max(32u, displayExtent.width / 4);
    uint32_t bh = std::max(32u, displayExtent.height / 4);
    mTargets.bloomExtent = {bw, bh};
    mTargets.bloomPing = rhi::CreateImage2D(mCtx, bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, storageUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_BloomPing");
    mTargets.bloomPong = rhi::CreateImage2D(mCtx, bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, storageUsage, VK_IMAGE_ASPECT_COLOR_BIT, "RT_BloomPong");

    for (int i = 0; i < 2; ++i) {
        mTargets.neuralHistory[i] = rhi::CreateImage2D(mCtx, displayExtent.width, displayExtent.height,
                                                       VK_FORMAT_R16G16B16A16_SFLOAT, storageUsage,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, i == 0 ? "RT_NeuralHist0" : "RT_NeuralHist1");
    }
    mTargets.neuralOutput = rhi::CreateImage2D(mCtx, displayExtent.width, displayExtent.height,
                                               VK_FORMAT_R16G16B16A16_SFLOAT, storageUsage,
                                               VK_IMAGE_ASPECT_COLOR_BIT, "RT_NeuralOutput");

    if (mCtx.IsHeadless()) {
        mTargets.headlessColor = rhi::CreateImage2D(mCtx, displayExtent.width, displayExtent.height,
                                                    VK_FORMAT_R8G8B8A8_UNORM, colorUsage,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, "RT_HeadlessColor");
    }

    // Clear initial history, neuralOutput, bloom & shadowMap so unused passes never read UNDEFINED layouts
    mCtx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        GpuImage* imgs[6] = {&mTargets.neuralHistory[0], &mTargets.neuralHistory[1], &mTargets.neuralOutput,
                             &mTargets.bloomPing, &mTargets.bloomPong, &mTargets.indirectGi};
        for (auto* im : imgs) {
            rhi::TransitionImage(cmd, *im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, im->handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            rhi::TransitionImage(cmd, *im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 VK_ACCESS_SHADER_READ_BIT);
        }
        VkClearColorValue white{{1.0f, 1.0f, 1.0f, 1.0f}};
        GpuImage* aoImgs[3] = {&mTargets.aoRaw, &mTargets.aoBuffer, &mTargets.aoHistory};
        for (auto* im : aoImgs) {
            rhi::TransitionImage(cmd, *im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, im->handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1, &range);
            rhi::TransitionImage(cmd, *im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 VK_ACCESS_SHADER_READ_BIT);
        }
        VkClearDepthStencilValue depthClear{1.0f, 0};
        VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        rhi::TransitionImage(cmd, mTargets.shadowMap, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdClearDepthStencilImage(cmd, mTargets.shadowMap.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    &depthClear, 1, &depthRange);
        rhi::TransitionImage(cmd, mTargets.shadowMap, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    });

    mTargets.historyIndex = 0;
    mTargets.historyValid = false;
    mTargets.aoHistoryValid = false;
    mIndirectGiHasData = false;
}

void RendererApp::DestroyRenderTargets() {
    rhi::DestroyImage(mCtx, mTargets.sceneColor);
    rhi::DestroyImage(mCtx, mTargets.indirectGi);
    rhi::DestroyImage(mCtx, mTargets.albedo);
    rhi::DestroyImage(mCtx, mTargets.normalRoughness);
    rhi::DestroyImage(mCtx, mTargets.motionVectors);
    rhi::DestroyImage(mCtx, mTargets.depth);
    rhi::DestroyImage(mCtx, mTargets.aoRaw);
    rhi::DestroyImage(mCtx, mTargets.aoBuffer);
    rhi::DestroyImage(mCtx, mTargets.aoHistory);
    rhi::DestroyImage(mCtx, mTargets.shadowMap);
    rhi::DestroyImage(mCtx, mTargets.bloomPing);
    rhi::DestroyImage(mCtx, mTargets.bloomPong);
    rhi::DestroyImage(mCtx, mTargets.neuralHistory[0]);
    rhi::DestroyImage(mCtx, mTargets.neuralHistory[1]);
    rhi::DestroyImage(mCtx, mTargets.neuralOutput);
    rhi::DestroyImage(mCtx, mTargets.headlessColor);
}

void RendererApp::OnWindowResized(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return;
    mPendingExtent = {width, height};
    mPendingResize = true;
}

void RendererApp::HandlePendingResizeOrScaleChange() {
    float desiredScale = std::clamp(mSettings.renderScale, 0.25f, 1.0f);
    bool scaleChanged = std::abs(desiredScale - mAppliedRenderScale) > 0.005f;
    bool shadowChanged = mSettings.requestShadowResize;
    mSettings.requestShadowResize = false;

    const int desiredGiGrid = std::clamp(mSettings.giGridScaleMode, 0, 2);
    const bool giGridChanged = (mGiPass && desiredGiGrid != mAppliedGiGridScaleMode);
    const bool giInt8Changed = (mGiPass && mSettings.giUseInt8Lightmap != mAppliedGiInt8Lightmap);

    if (giInt8Changed) {
        mNeuralScheduler.FlushAll();
        mGiPass->SetUseInt8Lightmap(mCtx, mSettings.giUseInt8Lightmap);
        mAppliedGiInt8Lightmap = mSettings.giUseInt8Lightmap;
    }

    if (!mPendingResize && !scaleChanged && !shadowChanged) {
        if (giGridChanged) {
            mNeuralScheduler.FlushAll();
            mCtx.WaitIdle();
            mGiPass->SetGridScaleMode(desiredGiGrid);
            VkFormat outFmt = mCtx.IsHeadless() ? VK_FORMAT_R8G8B8A8_UNORM : mSwapchain.GetFormat();
            mGiPass->OnResize(mCtx, mTargets, outFmt);
            mAppliedGiGridScaleMode = desiredGiGrid;
            mTargets.historyValid = false;
        }
        return;
    }
    if (mPendingExtent.width == 0 || mPendingExtent.height == 0) return;

    mNeuralScheduler.FlushAll();
    mCtx.WaitIdle();

    VkExtent2D displayExtent = mTargets.displayExtent;
    VkFormat outFmt = VK_FORMAT_R8G8B8A8_UNORM;

    if (!mCtx.IsHeadless()) {
        if (mPendingResize) {
            if (!mSwapchain.Create(mCtx, mPendingExtent.width, mPendingExtent.height, mVsync)) {
                if (shadowChanged) {
                    mSettings.requestShadowResize = true;
                }
                return;
            }
            RecreateRenderFinishedSemaphores();
        }
        displayExtent = mSwapchain.GetExtent();
        outFmt = mSwapchain.GetFormat();
    } else if (mPendingResize) {
        displayExtent = mPendingExtent;
    }

    mAppliedRenderScale = desiredScale;
    if (giGridChanged) {
        mGiPass->SetGridScaleMode(desiredGiGrid);
        mAppliedGiGridScaleMode = desiredGiGrid;
    }

    CreateRenderTargets(displayExtent, mAppliedRenderScale);
    mCamera.SetAspect(static_cast<float>(displayExtent.width) / static_cast<float>(displayExtent.height));
    mGraph.ResizeAll(mCtx, mTargets, outFmt);

    if (mCtx.IsHeadless()) {
        mCompositePass->SetOutputViews(mCtx, {mTargets.headlessColor.view}, displayExtent);
    } else {
        std::vector<VkImageView> views;
        for (uint32_t i = 0; i < mSwapchain.GetImageCount(); ++i) {
            views.push_back(mSwapchain.GetImageView(i));
        }
        mCompositePass->SetOutputViews(mCtx, views, displayExtent);
        if (outFmt != mSwapchainFormat || mSwapchain.GetImageCount() != mSwapchainImageCount) {
            mUi.Shutdown(mCtx);
            mUi.Initialize(mCtx, mCompositePass->GetRenderPass(), mSwapchain.GetImageCount(),
                           mNativeWindowHandle, displayExtent, mIsMobileUi);
            mSwapchainFormat = outFmt;
            mSwapchainImageCount = mSwapchain.GetImageCount();
        }
    }
    mPendingResize = false;
}

void RendererApp::RenderFrame() {
    if (!mInitialized) return;

    const auto needTexRawCompareRef = [&]() -> bool {
        return (mSettings.texCompressionMode == TextureCompressionMode::Uncompressed) ||
               (mSettings.debugView == DebugViewMode::SplitCompare) ||
               (mSettings.debugView == DebugViewMode::ErrorHeatmap) ||
               (mSettings.debugView == DebugViewMode::CompressionError) ||
               mSettings.enableLoupe;
    };

    // Handle one-shot research triggers
    if (mSettings.requestSceneSwitch) {
        mSettings.requestSceneSwitch = false;
        mNeuralScheduler.FlushAll();
        mCtx.WaitIdle();
        const bool needRef = needTexRawCompareRef();
        mScene.LoadPreset(mCtx, mSettings.scenePreset, mSettings.texBudgetMode,
                          mSettings.texCompressionMode, needRef);
        if (mScene.HasPbrLabMaterials()) {
            // Interactive switch into Texture Compression Lab defaults to crisp 1.00x native resolution
            // so 0.50x bilinear blur never masks pixel-level ASTC / NTC compression differences.
            if (!mCtx.IsHeadless() && mSettings.renderScale < 0.99f) {
                mSettings.renderScale = 1.0f;
                mSettings.qualityPreset = MobileQualityPreset::Custom;
            }
            mScene.SwitchPbrCompressionMode(mCtx, mSettings.texCompressionMode,
                                            &mNeuralRuntime, &mNeuralScheduler,
                                            mSettings.ntcBackendPref, mSettings.ntcTargetMip,
                                            mSettings.useFp16Hint, false, mSettings.ntcInlineFast32,
                                            mSettings.texBudgetMode, needRef,
                                            mSettings.ntcBitrateTier);
            mSettings.texCompressionMode = mScene.GetActiveTexCompressionMode();
            mLastTexCompressionMode = mSettings.texCompressionMode;
            mLastNtcBackendPref = mSettings.ntcBackendPref;
            mLastNtcTargetMip = mSettings.ntcTargetMip;
            mLastNtcBitrateTier = mSettings.ntcBitrateTier;
            mLastNtcInlineFast32 = mSettings.ntcInlineFast32;
            mLastTexBudgetMode = mSettings.texBudgetMode;
            mLastUseFp16Hint = mSettings.useFp16Hint;
        }
        ShadowMapPass::UpdateSceneLighting(mScene, mSettings, mTargets);
        mGBufferPass->UpdateSceneTextures(mCtx, mScene, mTargets.repeatSampler);
        mCamera.SetTarget(mScene.GetSuggestedCameraTarget(), mScene.GetSuggestedCameraDistance(),
                          mScene.GetSuggestedCameraYaw(), mScene.GetSuggestedCameraPitch());
        mTargets.historyValid = false;
        mTargets.aoHistoryValid = false;
        mStatusBanner = "Switched scene to: " + mScene.GetName();
    }

    const bool isNtcCacheMode =
        (mSettings.texCompressionMode == TextureCompressionMode::NtcStreaming ||
         mSettings.texCompressionMode == TextureCompressionMode::NtcTranscode);
    const bool isNtcInlineMode = (mSettings.texCompressionMode == TextureCompressionMode::NtcInline);
    const bool ntcConfigChanged =
        (mSettings.texBudgetMode != mLastTexBudgetMode) ||
        ((isNtcCacheMode || isNtcInlineMode) && (mSettings.ntcBitrateTier != mLastNtcBitrateTier)) ||
        (isNtcCacheMode &&
         (mSettings.ntcBackendPref != mLastNtcBackendPref ||
          mSettings.ntcTargetMip != mLastNtcTargetMip ||
          mSettings.useFp16Hint != mLastUseFp16Hint ||
          mSettings.requestNtcBenchmark)) ||
        (isNtcInlineMode &&
         (mSettings.ntcInlineFast32 != mLastNtcInlineFast32 ||
          mSettings.useFp16Hint != mLastUseFp16Hint));
    const bool forceRedecode = mSettings.requestNtcBenchmark;
    mSettings.requestNtcBenchmark = false;

    if (mSettings.texCompressionMode != mLastTexCompressionMode || ntcConfigChanged) {
        mLastTexCompressionMode = mSettings.texCompressionMode;
        mLastNtcBackendPref = mSettings.ntcBackendPref;
        mLastNtcTargetMip = mSettings.ntcTargetMip;
        mLastNtcBitrateTier = mSettings.ntcBitrateTier;
        mLastNtcInlineFast32 = mSettings.ntcInlineFast32;
        mLastTexBudgetMode = mSettings.texBudgetMode;
        mLastUseFp16Hint = mSettings.useFp16Hint;
        if (mScene.HasPbrLabMaterials()) {
            mNeuralScheduler.FlushAll();
            mCtx.WaitIdle();
            const bool needRef = needTexRawCompareRef();
            const bool switchedOk = mScene.SwitchPbrCompressionMode(
                mCtx, mSettings.texCompressionMode,
                &mNeuralRuntime, &mNeuralScheduler,
                mSettings.ntcBackendPref, mSettings.ntcTargetMip,
                mSettings.useFp16Hint, forceRedecode, mSettings.ntcInlineFast32,
                mSettings.texBudgetMode, needRef, mSettings.ntcBitrateTier);
            // Unconditionally sync UI + Scene + GBufferPbrPass descriptors even on fallback so
            // destroyed NTC cache VkImageViews can NEVER remain bound in GBufferPbrPass!
            mSettings.texCompressionMode = mScene.GetActiveTexCompressionMode();
            mLastTexCompressionMode = mSettings.texCompressionMode;
            mGBufferPass->UpdateSceneTextures(mCtx, mScene, mTargets.repeatSampler);
            mTargets.historyValid = false;
            mTargets.aoHistoryValid = false;
            if (switchedOk) {
                const auto& pbrSet = mScene.GetActivePbrArraySet();
                const auto& ntc = mScene.GetNtcDecodeStats();
                const auto mem = mScene.GetTexLabMemoryBreakdown();
                char buf[224];
                if (mSettings.texCompressionMode == TextureCompressionMode::NtcStreaming) {
                    std::snprintf(buf, sizeof(buf), "NTC-Streaming %ux %upx: %.1f ms | Cache %.1f MiB (Total %.1f MiB)",
                                  ntc.materialCount, ntc.decodedRes, ntc.totalDecodeMs,
                                  static_cast<double>(mem.decodedCacheVramBytes) / (1024.0 * 1024.0),
                                  static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0));
                } else if (mSettings.texCompressionMode == TextureCompressionMode::NtcTranscode) {
                    if (ntc.hasStageBreakdown && ntc.stageTimingFromGpuTimestamps) {
                        std::snprintf(buf, sizeof(buf), "NTC-Transcode [%s] %ux %upx: %.1f ms (dec %.1f + mip %.1f + HW %.1f) | HW %.1f MiB (Total %.1f MiB)",
                                      NtcBitrateTierId(ntc.bitrateTier),
                                      ntc.materialCount, ntc.decodedRes, ntc.totalDecodeMs,
                                      ntc.decodeOnlyMs, ntc.mipGenOnlyMs, ntc.transcodeOnlyMs,
                                      static_cast<double>(mem.decodedCacheVramBytes) / (1024.0 * 1024.0),
                                      static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0));
                    } else if (ntc.hasStageBreakdown && ntc.npuGpuOverlapped) {
                        std::snprintf(buf, sizeof(buf), "NTC-Transcode [%s] %ux %upx: %.1f ms overlapped (NPU %.1f + tail %.1f) | HW %.1f MiB (Total %.1f MiB)",
                                      NtcBitrateTierId(ntc.bitrateTier),
                                      ntc.materialCount, ntc.decodedRes, ntc.totalDecodeMs,
                                      ntc.npuInferMs, ntc.transcodeOnlyMs,
                                      static_cast<double>(mem.decodedCacheVramBytes) / (1024.0 * 1024.0),
                                      static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0));
                    } else if (ntc.hasStageBreakdown) {
                        std::snprintf(buf, sizeof(buf), "NTC-Transcode [%s] %ux %upx: %.1f ms (dec %.1f + HW %.1f) | HW %.1f MiB (Total %.1f MiB)",
                                      NtcBitrateTierId(ntc.bitrateTier),
                                      ntc.materialCount, ntc.decodedRes, ntc.totalDecodeMs,
                                      ntc.decodeOnlyMs, ntc.transcodeOnlyMs,
                                      static_cast<double>(mem.decodedCacheVramBytes) / (1024.0 * 1024.0),
                                      static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0));
                    } else {
                        std::snprintf(buf, sizeof(buf), "NTC-Transcode [%s] %ux %upx: %.1f ms fused | HW %.1f MiB (Total %.1f MiB)",
                                      NtcBitrateTierId(ntc.bitrateTier),
                                      ntc.materialCount, ntc.decodedRes, ntc.totalDecodeMs,
                                      static_cast<double>(mem.decodedCacheVramBytes) / (1024.0 * 1024.0),
                                      static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0));
                    }
                } else if (mSettings.texCompressionMode == TextureCompressionMode::NtcInline) {
                    std::snprintf(buf, sizeof(buf), "NTC-Inline: No Pre-Decode | Active %.2f MiB (Total %.1f MiB, RefRaw %.0f MiB)",
                                  static_cast<double>(mem.activeLatentWeightsBytes) / (1024.0 * 1024.0),
                                  static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0),
                                  static_cast<double>(mem.referenceRawVramBytes) / (1024.0 * 1024.0));
                } else {
                    std::snprintf(buf, sizeof(buf), "Texture mode switched (%.1f ms load, %.1f MiB disk)",
                                  pbrSet.loadTimeMs, static_cast<double>(pbrSet.diskBytes) / (1024.0 * 1024.0));
                }
                mStatusBanner = buf;
            } else {
                mStatusBanner = "Texture mode fallback to Uncompressed (check logs / .mntc assets)";
            }
        }
    }

    // Dynamic lazy-load / auto-release of 192 MiB Raw A/B reference when Split/Loupe/Heatmap toggles in Budget Mode
    if (mScene.HasPbrLabMaterials()) {
        const bool needRef = needTexRawCompareRef();
        if (needRef && !mScene.IsReferencePbrResident()) {
            mNeuralScheduler.FlushAll();
            mCtx.WaitIdle();
            if (mScene.EnsureReferencePbrLoaded(mCtx)) {
                mGBufferPass->UpdateSceneTextures(mCtx, mScene, mTargets.repeatSampler);
            }
        } else if (mSettings.texBudgetMode && !needRef && mScene.IsReferencePbrResident() &&
                   mScene.GetActiveTexCompressionMode() != TextureCompressionMode::Uncompressed) {
            mNeuralScheduler.FlushAll();
            mCtx.WaitIdle();
            if (mScene.ReleaseReferencePbrIfUnused(mCtx)) {
                mGBufferPass->UpdateSceneTextures(mCtx, mScene, mTargets.repeatSampler);
            }
        }
    }

    if (mSettings.requestCameraReset) {
        mSettings.requestCameraReset = false;
        ResetCameraToSceneDefault();
    }

    if (mSettings.requestWeightReload) {
        mSettings.requestWeightReload = false;
        mNeuralScheduler.FlushAll();
        mCtx.WaitIdle();
        mWeights.Reload(mCtx);
        if (mGiPass) {
            mGiPass->ReloadRuntime(mCtx, &mNeuralRuntime, &mNeuralScheduler,
                                   BackendPrefIndexToKind(mSettings.giBackendPref));
        }
        if (mScene.HasPbrLabMaterials()) {
            mScene.ReloadNtcAssets(mCtx, &mNeuralRuntime, &mNeuralScheduler,
                                   mSettings.ntcBackendPref, mSettings.ntcTargetMip,
                                   mSettings.useFp16Hint, mSettings.ntcInlineFast32,
                                   mSettings.texBudgetMode, needTexRawCompareRef(),
                                   mSettings.ntcBitrateTier);
            mSettings.texCompressionMode = mScene.GetActiveTexCompressionMode();
            mLastTexCompressionMode = mSettings.texCompressionMode;
            mGBufferPass->UpdateSceneTextures(mCtx, mScene, mTargets.repeatSampler);
            mTargets.historyValid = false;
            mTargets.aoHistoryValid = false;
        }
        mStatusBanner = "Reloaded .mnrw / .onnx / .mntc neural models cleanly.";
    }

    if (mSettings.neuralMode != mLastNeuralMode || mSettings.enableTaa != mLastTaaEnabled ||
        mSettings.giMode != mLastGiMode || mSettings.enableGtao != mLastGtaoEnabled ||
        mSettings.enableShadows != mLastShadowsEnabled) {
        mLastNeuralMode = mSettings.neuralMode;
        mLastTaaEnabled = mSettings.enableTaa;
        mLastGiMode = mSettings.giMode;
        mLastGtaoEnabled = mSettings.enableGtao;
        mLastShadowsEnabled = mSettings.enableShadows;
        mTargets.historyValid = false;
        mTargets.aoHistoryValid = false;
    }

    HandlePendingResizeOrScaleChange();

    const uint32_t fi = mFrameIndex;
    MNR_VK_CHECK(vkWaitForFences(mCtx.GetDevice(), 1, &mInFlightFences[fi], VK_TRUE, UINT64_MAX));

    // Resolve GPU timestamps from previous cycle of this frame slot
    mProfiler.Resolve(mCtx, fi);

    // Always measure real wall-clock frame duration; keep fixed sim step in headless mode for determinism
    const float realDtSec = mTimer.Tick();
    const float dt = mCtx.IsHeadless() ? (1.0f / 60.0f) : realDtSec;
    if (mBenchmark.IsActive()) {
        mCamera.SetDeterministicFrame(mBenchmark.GetCurrentFrame(), mBenchmark.GetTotalFrames());
        mScene.SetDeterministicTime(static_cast<float>(mBenchmark.GetCurrentFrame()) * (1.0f / 60.0f));
    } else {
        if (mSettings.autoOrbitCamera) {
            mCamera.UpdateAutoOrbit(dt);
        }
        // Apply mobile virtual joystick movement smoothly every frame
        if (mJoystickVis.active && glm::length(mJoystickAxis) > 0.05f) {
            mCamera.MoveWalk(mJoystickAxis.y, mJoystickAxis.x, 0.0f, dt);
        }
        mScene.Update(dt, mSettings.animateScene);
    }

    // Advance Time-Of-Day clock smoothly when Auto Time is active, then update sun/sky/shadow matrix
    if (mSettings.enableTod && mSettings.todAutoAdvance) {
        mSettings.todHour += mSettings.todSpeed * dt;
        if (mSettings.todHour > 20.0f) {
            mSettings.todHour = 5.0f + std::fmod(mSettings.todHour - 5.0f, 15.0f);
        }
    }
    mSettings.todHour = std::clamp(mSettings.todHour, 5.0f, 20.0f);
    ShadowMapPass::UpdateSceneLighting(mScene, mSettings, mTargets);

    // Suppress Halton(2,3) sub-pixel camera jitter on non-temporally-resolved debug views
    // (Indirect GI, Ambient Occlusion, raw G-Buffer) so debug inspection never flickers at 60Hz,
    // while keeping jitter active for Final Composite / Split Compare / Error Heatmap (UE5 standard).
    const bool viewUsesTemporalResolve =
        (mSettings.debugView == DebugViewMode::FinalComposite) ||
        (mSettings.debugView == DebugViewMode::SplitCompare) ||
        (mSettings.debugView == DebugViewMode::ErrorHeatmap);
    bool useJitter = mSettings.enableJitter && viewUsesTemporalResolve &&
                     (mSettings.neuralMode == NeuralMode::TemporalUpscale || mSettings.enableTaa);
    if (useJitter != mLastViewUsedJitter) {
        mLastViewUsedJitter = useJitter;
        mTargets.historyValid = false;
        mTargets.aoHistoryValid = false;
    }
    mCamera.PrepareFrame(mFrameNumber, mTargets.renderExtent, useJitter);

    uint32_t imageIndex = 0;
    if (!mCtx.IsHeadless()) {
        VkResult acq = vkAcquireNextImageKHR(mCtx.GetDevice(), mSwapchain.GetHandle(), UINT64_MAX,
                                             mImageAvailableSems[fi], VK_NULL_HANDLE, &imageIndex);
        if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
            mPendingResize = true;
            return;
        }
        if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
            MNR_VK_CHECK(acq);
        }
    }

    MNR_VK_CHECK(vkResetFences(mCtx.GetDevice(), 1, &mInFlightFences[fi]));
    MNR_VK_CHECK(vkResetCommandBuffer(mCmdBuffers[fi], 0));

    // Build ImGui frame before command recording
    if (!mCtx.IsHeadless()) {
        UiTelemetry tel{};
        tel.fps = mTimer.GetFps();
        tel.cpuFrameMs = mTimer.GetAvgFrameMs();
        tel.gpuTotalMs = mProfiler.GetTotalGpuMs();
        tel.renderExtent = mTargets.renderExtent;
        tel.displayExtent = mTargets.displayExtent;
        tel.sceneName = mScene.GetName();
        tel.statusBanner = mStatusBanner;
        tel.passTimings = mProfiler.GetTimings();
        tel.joystick = mJoystickVis;
        tel.joystick.showRestingPad = mIsMobileUi && (mSettings.cameraMode == CameraMode::UEFreeFly);
        if (mGiPass) {
            tel.giStats = mGiPass->GetFeatureStats();
            tel.giSceneSupported = NeuralGiPass::SceneHasGiModel(mScene.GetPreset());
            tel.giHasUv2Lightmap = mGiPass->HasUv2Lightmap();
            tel.giLightmapRes = mGiPass->GetLightmapRes();
            tel.giUsingInt8Lightmap = mGiPass->IsUsingInt8Lightmap();
            tel.giLightmapVramKb = mGiPass->GetLightmapVramKb();
        }
        if (mScene.HasPbrLabMaterials()) {
            const auto& activeSet = mScene.GetActivePbrArraySet();
            const auto& metas = mScene.GetPbrLabMaterials();
            const auto mode = mScene.GetActiveTexCompressionMode();
            const auto& ntcStats = mScene.GetNtcDecodeStats();
            const int ntcMip = std::clamp(mSettings.ntcTargetMip, 0, 2);
            tel.texLab.active = true;
            tel.texLab.materialCount = static_cast<uint32_t>(metas.size());
            tel.texLab.resolution = activeSet.resolution;
            tel.texLab.diskMb = static_cast<float>(activeSet.diskBytes) / (1024.0f * 1024.0f);
            tel.texLab.vramMb = static_cast<float>(activeSet.vramBytes) / (1024.0f * 1024.0f);
            tel.texLab.loadTimeMs = activeSet.loadTimeMs;
            tel.texLab.nativeHardwareCompressed = activeSet.nativeHardwareCompressed;
            tel.texLab.memBreakdown = mScene.GetTexLabMemoryBreakdown();
            tel.texLab.ntcStats = ntcStats;
            tel.texLab.materials.reserve(metas.size());

            // Exact per-path & per-tier quality label & measurement status
            const NtcBitrateTier activeTier = ntcStats.valid ? ntcStats.bitrateTier : mSettings.ntcBitrateTier;
            auto tierIdxForMat = [&](size_t matIdx) -> int {
                if (activeTier == NtcBitrateTier::High) return 1;
                if (activeTier == NtcBitrateTier::Low) return 2;
                if (activeTier == NtcBitrateTier::Mixed) {
                    if (matIdx <= 2u || matIdx == 9u) return 1;
                    if (matIdx == 6u || matIdx == 7u || matIdx == 8u || matIdx == 10u) return 2;
                    return 0;
                }
                return 0;
            };
            tel.texLab.metricsMeasured = true;
            if (mode == TextureCompressionMode::Astc4x4) tel.texLab.metricsLabel = "ASTC 4x4 Mip0";
            else if (mode == TextureCompressionMode::Astc6x6) tel.texLab.metricsLabel = "ASTC 6x6 Mip0";
            else if (mode == TextureCompressionMode::Astc8x8) tel.texLab.metricsLabel = "ASTC 8x8 Mip0";
            else if (mode == TextureCompressionMode::NtcStreaming) {
                char lbuf[64];
                std::snprintf(lbuf, sizeof(lbuf), "NTC-64 [%s] Mip%d", NtcBitrateTierId(activeTier), ntcMip);
                tel.texLab.metricsLabel = lbuf;
            } else if (mode == TextureCompressionMode::NtcInline) {
                char lbuf[80];
                std::snprintf(lbuf, sizeof(lbuf), "%s [%s] Mip0 (nearest-texel)",
                              ntcStats.usingFast32 ? "Fast32" : "NTC-64", NtcBitrateTierId(activeTier));
                tel.texLab.metricsLabel = lbuf;
            } else if (mode == TextureCompressionMode::NtcTranscode) {
                char lbuf[80];
                std::snprintf(lbuf, sizeof(lbuf), "Transcode %s [%s] Mip%d",
                              mCtx.GetCaps().supportsEtc2 ? "ETC2/EAC" : "BC1/BC5",
                              NtcBitrateTierId(activeTier), ntcMip);
                tel.texLab.metricsLabel = lbuf;
                tel.texLab.metricsMeasured = false;
            }

            double sumAlb = 0.0, sumNor = 0.0, sumOrm = 0.0, sumBpp = 0.0;
            double sumA10Alb = 0.0, sumA10Nor = 0.0, sumA10Orm = 0.0;
            uint32_t a10Count = 0;
            bool allPathMeasured = true;
            for (size_t matIdx = 0; matIdx < metas.size(); ++matIdx) {
                const auto& m = metas[matIdx];
                const int ti = tierIdxForMat(matIdx);
                if (m.hasAstc10x10) {
                    sumA10Alb += m.astc10x10.albedoPsnrDb;
                    sumA10Nor += m.astc10x10.normalAngErrDeg;
                    sumA10Orm += m.astc10x10.ormPsnrDb;
                    ++a10Count;
                }
                TexLabMaterialStat st{};
                st.displayName = m.displayName;
                st.category = m.category;
                if (mode == TextureCompressionMode::Astc4x4) {
                    st.albedoPsnrDb = m.astc4x4.albedoPsnrDb;
                    st.normalAngErrDeg = m.astc4x4.normalAngErrDeg;
                    st.ormPsnrDb = m.astc4x4.ormPsnrDb;
                    st.bppWithMips = m.astc4x4.bppWithMips;
                    st.sizeKb = static_cast<float>(m.astc4x4.compressedBytes) / 1024.0f;
                } else if (mode == TextureCompressionMode::Astc6x6) {
                    st.albedoPsnrDb = m.astc6x6.albedoPsnrDb;
                    st.normalAngErrDeg = m.astc6x6.normalAngErrDeg;
                    st.ormPsnrDb = m.astc6x6.ormPsnrDb;
                    st.bppWithMips = m.astc6x6.bppWithMips;
                    st.sizeKb = static_cast<float>(m.astc6x6.compressedBytes) / 1024.0f;
                } else if (mode == TextureCompressionMode::Astc8x8) {
                    st.albedoPsnrDb = m.astc8x8.albedoPsnrDb;
                    st.normalAngErrDeg = m.astc8x8.normalAngErrDeg;
                    st.ormPsnrDb = m.astc8x8.ormPsnrDb;
                    st.bppWithMips = m.astc8x8.bppWithMips;
                    st.sizeKb = static_cast<float>(m.astc8x8.compressedBytes) / 1024.0f;
                } else if (mode == TextureCompressionMode::NtcStreaming ||
                           mode == TextureCompressionMode::NtcTranscode) {
                    if (m.hasNtcTier64[ti][ntcMip]) {
                        st.albedoPsnrDb = m.ntcTier64[ti][ntcMip].albedoPsnrDb;
                        st.normalAngErrDeg = m.ntcTier64[ti][ntcMip].normalAngErrDeg;
                        st.ormPsnrDb = m.ntcTier64[ti][ntcMip].ormPsnrDb;
                        st.bppWithMips = m.ntcTier64[ti][ntcMip].bppWithMips;
                        st.sizeKb = static_cast<float>(m.ntcTier64[ti][ntcMip].compressedBytes) / 1024.0f;
                    } else {
                        allPathMeasured = false;
                    }
                } else if (mode == TextureCompressionMode::NtcInline) {
                    if (ntcStats.usingFast32) {
                        if (m.hasNtcTierFast32[ti][0]) {
                            st.albedoPsnrDb = m.ntcTierFast32[ti][0].albedoPsnrDb;
                            st.normalAngErrDeg = m.ntcTierFast32[ti][0].normalAngErrDeg;
                            st.ormPsnrDb = m.ntcTierFast32[ti][0].ormPsnrDb;
                            st.bppWithMips = m.ntcTierFast32[ti][0].bppWithMips;
                            st.sizeKb = static_cast<float>(m.ntcTierFast32[ti][0].compressedBytes) / 1024.0f;
                        } else {
                            allPathMeasured = false;
                        }
                    } else if (m.hasNtcTier64[ti][0]) {
                        st.albedoPsnrDb = m.ntcTier64[ti][0].albedoPsnrDb;
                        st.normalAngErrDeg = m.ntcTier64[ti][0].normalAngErrDeg;
                        st.ormPsnrDb = m.ntcTier64[ti][0].ormPsnrDb;
                        st.bppWithMips = m.ntcTier64[ti][0].bppWithMips;
                        st.sizeKb = static_cast<float>(m.ntcTier64[ti][0].compressedBytes) / 1024.0f;
                    } else {
                        allPathMeasured = false;
                    }
                } else {
                    st.albedoPsnrDb = 99.0f;
                    st.normalAngErrDeg = 0.0f;
                    st.ormPsnrDb = 99.0f;
                    st.bppWithMips = 128.0f;
                    st.sizeKb = 16384.0f;
                }
                sumAlb += st.albedoPsnrDb;
                sumNor += st.normalAngErrDeg;
                sumOrm += st.ormPsnrDb;
                sumBpp += st.bppWithMips;
                tel.texLab.materials.push_back(std::move(st));
            }
            if (!metas.empty()) {
                const double invN = 1.0 / static_cast<double>(metas.size());
                if (mode == TextureCompressionMode::NtcTranscode) {
                    tel.texLab.metricsMeasured = false;
                    tel.texLab.hasPreTranscodeSourceMetrics = allPathMeasured;
                    tel.texLab.preTranscodeAlbPsnrDb = static_cast<float>(sumAlb * invN);
                    tel.texLab.preTranscodeNorAngDeg = static_cast<float>(sumNor * invN);
                    tel.texLab.preTranscodeOrmPsnrDb = static_cast<float>(sumOrm * invN);
                } else {
                    tel.texLab.metricsMeasured = allPathMeasured;
                    tel.texLab.avgAlbedoPsnrDb = static_cast<float>(sumAlb * invN);
                    tel.texLab.avgNormalAngErrDeg = static_cast<float>(sumNor * invN);
                    tel.texLab.avgOrmPsnrDb = static_cast<float>(sumOrm * invN);
                }
                if (a10Count == metas.size()) {
                    tel.texLab.hasAstc10x10Ref = true;
                    tel.texLab.astc10AlbPsnrDb = static_cast<float>(sumA10Alb * invN);
                    tel.texLab.astc10NorAngDeg = static_cast<float>(sumA10Nor * invN);
                    tel.texLab.astc10OrmPsnrDb = static_cast<float>(sumA10Orm * invN);
                }
                // Include amortized shared decoder weights in NTC effective bpp (matches manifest summary!)
                const bool isAnyNtc = (mode == TextureCompressionMode::NtcStreaming ||
                                       mode == TextureCompressionMode::NtcTranscode ||
                                       mode == TextureCompressionMode::NtcInline);
                if (isAnyNtc && activeSet.diskBytes > 0) {
                    tel.texLab.avgBppWithMips = static_cast<float>(
                        (static_cast<double>(activeSet.diskBytes) * 8.0) /
                        (1024.0 * 1024.0 * static_cast<double>(metas.size())));
                } else {
                    tel.texLab.avgBppWithMips = static_cast<float>(sumBpp * invN);
                }
            }
        }
        tel.runtimeProbes = mNeuralRuntime.GetProbeReport();

        mUi.BeginFrame(mTargets.displayExtent, dt);
        mUi.BuildResearchPanel(mCtx, mSettings, mWeights, tel);
    }

    VkCommandBuffer cmd = mCmdBuffers[fi];

    FrameContext fc{};
    fc.ctx = &mCtx;
    fc.cmd = cmd;
    fc.frameIndex = fi;
    fc.frameNumber = mFrameNumber;
    fc.swapchainImageIndex = imageIndex;
    fc.outputFormat = mCtx.IsHeadless() ? mTargets.headlessColor.format : mSwapchain.GetFormat();
    fc.targets = &mTargets;
    fc.scene = &mScene;
    fc.camera = &mCamera;
    fc.settings = &mSettings;
    fc.weights = &mWeights;
    fc.neuralRuntime = &mNeuralRuntime;
    fc.neuralScheduler = &mNeuralScheduler;
    if (!mCtx.IsHeadless()) {
        fc.swapchainImage = mSwapchain.GetImage(imageIndex);
        fc.swapchainImageView = mSwapchain.GetImageView(imageIndex);
        fc.drawUiFn = [this](VkCommandBuffer c) { mUi.EndFrameAndRender(c); };
    }

    // Trigger pre-frame async NPU scheduling after vkWaitForFences(fi) & before recording cmd
    mGraph.PreFrameAll(fc);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    MNR_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    mProfiler.BeginFrame(cmd, fi);

    // Optional mid-frame host-sync split callback (ONLY invoked if a pass requests SyncZeroFrame NPU mode)
    fc.flushAndRestartCmdFn = [this, cmd, bi]() {
        MNR_VK_CHECK(vkEndCommandBuffer(cmd));
        MNR_VK_CHECK(vkResetFences(mCtx.GetDevice(), 1, &mHostSyncFence));
        VkSubmitInfo preSi{};
        preSi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        preSi.commandBufferCount = 1;
        preSi.pCommandBuffers = &cmd;
        MNR_VK_CHECK(vkQueueSubmit(mCtx.GetGraphicsQueue(), 1, &preSi, mHostSyncFence));
        MNR_VK_CHECK(vkWaitForFences(mCtx.GetDevice(), 1, &mHostSyncFence, VK_TRUE, UINT64_MAX));
        MNR_VK_CHECK(vkResetCommandBuffer(cmd, 0));
        MNR_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    };

    // Clear stale indirectGi once whenever NeuralGiPass becomes inactive (e.g. switching from Sponza -> Studio NSS
    // or toggling GI Mode to Off/Ambient) so Indirect GI debug view never displays a frozen previous-scene frame.
    const bool giActive = mGiPass && mGiPass->IsEnabled(fc);
    if (giActive) {
        mIndirectGiHasData = true;
    } else if (mIndirectGiHasData) {
        rhi::TransitionImage(cmd, mTargets.indirectGi, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 1.0f}};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, mTargets.indirectGi.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
        rhi::TransitionImage(cmd, mTargets.indirectGi, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
        mIndirectGiHasData = false;
    }

    // In Texture Compression Lab, when Split / Loupe / ErrorHeatmap compares Uncompressed vs Compressed,
    // snapshot full Lit+Shadow+GTAO+IBL Uncompressed Reference into unused targets.indirectGi first so
    // CompositePass can render both exact full-screen A/B wipe AND twin same-pixel 4x-8x Loupe!
    const bool needTexCompareRef =
        mScene.HasPbrLabMaterials() &&
        mScene.IsReferencePbrResident() &&
        mScene.GetActiveTexCompressionMode() != TextureCompressionMode::Uncompressed &&
        ((mSettings.debugView == DebugViewMode::SplitCompare) ||
         (mSettings.debugView == DebugViewMode::ErrorHeatmap) ||
         mSettings.enableLoupe);
    if (needTexCompareRef) {
        if (mShadowPass && mShadowPass->IsEnabled(fc)) {
            mShadowPass->Execute(fc);
        }
        if (mGBufferPass) {
            mGBufferPass->ExecuteWithMode(fc, true);
        }
        if (mGtaoPass && mGtaoPass->IsEnabled(fc)) {
            mGtaoPass->Execute(fc);
        }
        if (mIblPass && mIblPass->IsEnabled(fc)) {
            mIblPass->Execute(fc);
        }
        rhi::TransitionImage(cmd, mTargets.sceneColor, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        rhi::TransitionImage(cmd, mTargets.indirectGi, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkImageCopy cp{};
        cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.extent = {mTargets.renderExtent.width, mTargets.renderExtent.height, 1};
        vkCmdCopyImage(cmd, mTargets.sceneColor.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       mTargets.indirectGi.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        rhi::TransitionImage(cmd, mTargets.sceneColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        rhi::TransitionImage(cmd, mTargets.indirectGi, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
    }

    mGraph.ExecuteAll(fc, mProfiler);

    MNR_VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (!mCtx.IsHeadless()) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &mImageAvailableSems[fi];
        si.pWaitDstStageMask = &waitStage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &mRenderFinishedSems[imageIndex];
    }

    MNR_VK_CHECK(vkQueueSubmit(mCtx.GetGraphicsQueue(), 1, &si, mInFlightFences[fi]));

    if (!mCtx.IsHeadless()) {
        VkSwapchainKHR sc = mSwapchain.GetHandle();
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &mRenderFinishedSems[imageIndex];
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc;
        pi.pImageIndices = &imageIndex;

        VkResult pres = vkQueuePresentKHR(mCtx.GetGraphicsQueue(), &pi);
#if defined(MNR_PLATFORM_ANDROID)
        // On Android landscape mode with IDENTITY preTransform, SurfaceFlinger intentionally
        // returns VK_SUBOPTIMAL_KHR every frame while rotating in the compositor.
        // Only recreate on VK_ERROR_OUT_OF_DATE_KHR (or APP_CMD_WINDOW_RESIZED).
        if (pres == VK_ERROR_OUT_OF_DATE_KHR) {
            mPendingResize = true;
        }
#else
        if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
            mPendingResize = true;
        }
#endif
    } else {
        // In headless mode wait immediately so readbacks/benchmarks are deterministic
        MNR_VK_CHECK(vkWaitForFences(mCtx.GetDevice(), 1, &mInFlightFences[fi], VK_TRUE, UINT64_MAX));
        mProfiler.Resolve(mCtx, fi);
    }

    // Flip temporal ping-pong slot AFTER frame submission
    mTargets.historyIndex = 1 - mTargets.historyIndex;

    if (mBenchmark.IsActive()) {
        const NeuralFeatureStats giSt = (mGiPass && giActive) ? mGiPass->GetFeatureStats() : NeuralFeatureStats{};
        const float npuMs = giActive ? giSt.lastInferMs : 0.0f;
        mBenchmark.RecordFrame(realDtSec * 1000.0f, mProfiler.GetLastFrameGpuMs(), npuMs, mProfiler.GetTimings());
        if (mBenchmark.IsFinished()) {
            BenchmarkExecutionEvidence ev{};
            ev.sceneName = mScene.GetName();
            ev.giActive = giActive;
            ev.giStats = giSt;
            ev.texLabActive = mScene.HasPbrLabMaterials();
            ev.texMode = mScene.GetActiveTexCompressionMode();
            ev.ntcStats = mScene.GetNtcDecodeStats();
            ev.texMem = mScene.GetTexLabMemoryBreakdown();
            mBenchmark.WriteReport(mCtx, mSettings, mTargets.renderExtent, mTargets.displayExtent, ev);
        }
    }

    if (mSettings.requestDatasetDump) {
        mSettings.requestDatasetDump = false;
        std::string dumpDir = FileSystem::JoinPath(FileSystem::GetWritableDir(), "dumps");
        if (DumpDataset(dumpDir)) {
            mStatusBanner = "Dumped G-Buffer + Neural dataset to " + dumpDir;
        }
    }

    if (mSettings.requestScreenshot) {
        mSettings.requestScreenshot = false;
        char fname[96];
        std::snprintf(fname, sizeof(fname), "outputs/screenshot_%06llu.png",
                      static_cast<unsigned long long>(mFrameNumber));
        std::string outPath = FileSystem::JoinPath(FileSystem::GetWritableDir(), fname);
        if (SaveScreenshot(outPath)) {
            mStatusBanner = "Saved screenshot: " + outPath;
        }
    }

#if defined(MNR_MOBILE)
    if (mFrameNumber > 0 && (mFrameNumber % 120) == 0) {
        std::string passSummary;
        for (const auto& pt : mProfiler.GetTimings()) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), " | %s=%.2fms", pt.name.c_str(), pt.gpuMs);
            passSummary += buf;
        }
        const NeuralFeatureStats giSt = mGiPass ? mGiPass->GetFeatureStats() : NeuralFeatureStats{};
        std::string giBackendStr = "INACTIVE";
        if (giActive) {
            if (giSt.usingExternalRuntime) {
                giBackendStr = !giSt.activeDeviceDetail.empty() ? giSt.activeDeviceDetail : NeuralBackendName(giSt.activeBackend);
            } else {
                giBackendStr = giSt.usingFp16Compute ? "GPU_FP16" : "GPU_FP32";
            }
        }
        std::string texSummary;
        if (mScene.HasPbrLabMaterials()) {
            const auto mem = mScene.GetTexLabMemoryBreakdown();
            const auto& ntc = mScene.GetNtcDecodeStats();
            char tbuf[256];
            std::snprintf(tbuf, sizeof(tbuf),
                          " | texMode=%d tier=%s budget=%d rawRef=%d activeLat=%.2fMiB cache=%.2fMiB totalTex=%.2fMiB ntcBackend=[%s]",
                          static_cast<int>(mScene.GetActiveTexCompressionMode()),
                          ntc.valid ? NtcBitrateTierId(ntc.bitrateTier) : "none",
                          mem.budgetModeActive ? 1 : 0,
                          mem.rawReferenceResident ? 1 : 0,
                          static_cast<double>(mem.activeLatentWeightsBytes) / (1024.0 * 1024.0),
                          static_cast<double>(mem.decodedCacheVramBytes) / (1024.0 * 1024.0),
                          static_cast<double>(mem.totalResidentTexLabVramBytes) / (1024.0 * 1024.0),
                          ntc.valid ? ntc.activeBackendName.c_str() : "N/A");
            texSummary = tbuf;
        }
        MNR_LOG_INFO("MNR_PERF scene=%s res=%ux%u->%ux%u giActive=%d giGrid=%ux%u(%s) giBackend=[%s] giHwNpu=%d npuMs=%.2f gtao=%s fps=%.1f cpu=%.2fms gpu=%.2fms%s%s",
                     mScene.GetName().c_str(),
                     mTargets.renderExtent.width, mTargets.renderExtent.height,
                     mTargets.displayExtent.width, mTargets.displayExtent.height,
                     giActive ? 1 : 0,
                     giActive ? giSt.gridWidth : 0u, giActive ? giSt.gridHeight : 0u,
                     mSettings.giUseInt8Lightmap ? "INT8" : "FP16",
                     giBackendStr.c_str(), (giActive && giSt.usingHardwareNpu) ? 1 : 0,
                     giActive ? giSt.avgInferMs : 0.0f,
                     mSettings.gtaoHalfRes ? "half" : "full",
                     mTimer.GetFps(), mTimer.GetAvgFrameMs(), mProfiler.GetTotalGpuMs(),
                     passSummary.c_str(), texSummary.c_str());
    }
#endif

    mFrameIndex = (mFrameIndex + 1) % kMaxFramesInFlight;
    ++mFrameNumber;
}

void RendererApp::SetVirtualJoystick(bool active, glm::vec2 originPx, glm::vec2 knobPx, float radiusPx, glm::vec2 axis) {
    mJoystickVis.active = active;
    mJoystickVis.originPx = originPx;
    mJoystickVis.knobPx = knobPx;
    mJoystickVis.radiusPx = radiusPx;
    mJoystickAxis = active ? axis : glm::vec2(0.0f);
}

void RendererApp::HandleMobileLookDrag(float deltaX, float deltaY) {
    // Consistent UE look convention: drag right -> turn right (+dx), drag down -> look down (-dy)
    if (mSettings.cameraMode == CameraMode::UEFreeFly) {
        mCamera.RotateLook(deltaX * 0.18f, -deltaY * 0.15f);
    } else {
        mCamera.Orbit(deltaX * 0.22f, -deltaY * 0.20f);
    }
}

void RendererApp::ResetCameraToSceneDefault() {
    mCamera.SetTarget(mScene.GetSuggestedCameraTarget(), mScene.GetSuggestedCameraDistance(),
                      mScene.GetSuggestedCameraYaw(), mScene.GetSuggestedCameraPitch());
    mTargets.historyValid = false;
    mTargets.aoHistoryValid = false;
}

void RendererApp::StartBenchmark(uint32_t frames, const std::string& outputDir) {
    mBenchmark.Begin(frames, outputDir);
}

bool RendererApp::DumpDataset(const std::string& outputDir) {
    return DatasetDumper::DumpFrameBundle(mCtx, mTargets, mCamera, mSettings, mFrameNumber, outputDir);
}

bool RendererApp::SaveScreenshot(const std::string& pngPath) {
    return DatasetDumper::SaveScreenshotPng(mCtx, mTargets, mSettings, pngPath);
}

void RendererApp::Shutdown() {
    if (!mInitialized) return;
    mNeuralScheduler.Shutdown();
    mCtx.WaitIdle();
    mUi.Shutdown(mCtx);
    mGraph.DestroyAll(mCtx);
    mScene.Destroy(mCtx);
    mNeuralRuntime.Shutdown();
    mWeights.Destroy(mCtx);
    DestroyRenderTargets();

    VkDevice dev = mCtx.GetDevice();
    if (mTargets.linearSampler) vkDestroySampler(dev, mTargets.linearSampler, nullptr);
    if (mTargets.nearestSampler) vkDestroySampler(dev, mTargets.nearestSampler, nullptr);
    if (mTargets.repeatSampler) vkDestroySampler(dev, mTargets.repeatSampler, nullptr);
    if (mTargets.shadowSampler) vkDestroySampler(dev, mTargets.shadowSampler, nullptr);
    mTargets.linearSampler = mTargets.nearestSampler = mTargets.repeatSampler = mTargets.shadowSampler = VK_NULL_HANDLE;

    mProfiler.Destroy(mCtx);
    DestroySyncObjects();
    mSwapchain.Destroy(mCtx);
    mCtx.Shutdown();
    mInitialized = false;
}

} // namespace mnr
