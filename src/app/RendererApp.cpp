#include "app/RendererApp.h"
#include "app/BuiltinModules.h"
#include "app/CoreOptions.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "passes/BloomPass.h"
#include "passes/CompositePass.h"
#include "passes/GBufferPbrPass.h"
#include "passes/GtaoPass.h"
#include "passes/IblPass.h"
#include "passes/LabDirectPass.h"
#include "passes/LabGiSolverPass.h"
#include "passes/LabTransportPass.h"
#include "passes/NeuralGiPass.h"
#include "passes/NeuralMaterialMlpPass.h"
#include "passes/NeuralUpscalePass.h"
#include "passes/ShadowMapPass.h"
#include "passes/TaaPass.h"
#include "passes/TexCompareRefPass.h"
#include "passes/TranslucentPass.h"
#include "research/DatasetDumper.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mnr {

namespace {

std::vector<PassTiming> ToPassTimings(const std::vector<rhi::ScopeTiming>& src) {
    std::vector<PassTiming> out;
    out.reserve(src.size());
    for (const auto& s : src) {
        out.push_back({s.name, s.gpuMs, s.avgGpuMs});
    }
    return out;
}

} // namespace

bool RendererApp::Initialize(const AppConfig& config) {
    mRenderFailed = false;
    mSettings = config.initialSettings;
    mLabControls = config.initialLabControls;
    mLabDumpDir = config.labDumpDir;
    mLabGnnWeightsPath = config.labGnnWeightsPath;
    mLabGnnDumpPath = config.labGnnDumpPath;
    mLabFixedSingleFrame = config.labFixedSingleFrame;
    mLabCliSummary = config.labCliSummary;
    mLabCaptureFrameSet.clear();
    for (uint32_t f : config.labCaptureFrames) {
        mLabCaptureFrameSet.insert(f);
    }
    mLabCapturedEntries.clear();
    mLabCaptureFailed = false;
    mHasLabPrevState = false;
    mHasLabFrozenMeta = false;
    mLabSnapshot.reset();
    mLabTransportPass = nullptr;
    mLabGiSolverPass = nullptr;
    mLabTransportMode = config.labTransportMode;
    mLabTransportDetail = config.labTransportDetail;
    mLabTransportReadback = (mLabTransportMode != LabTransportMode::Off) && !mLabDumpDir.empty();
    mInTexLabMode = false;
    mHasSavedPreTexLabScale = false;
    mTelemetry.ResetFrame();
    mDebugViews = DebugViewRegistry{};
    mModules.Clear();
    RegisterBuiltinResearchModules(mModules);
    mOptions = OptionRegistry{};
    RegisterRuntimeOptions(mOptions, mSettings, mLabControls);
    mOptions.AddAction(
        "Debug", "debug.custom_view",
        [this](const std::string& raw, std::string& /*err*/) -> bool {
            if (raw.empty() || raw == "none") mDebugViews.ClearSelection();
            else mDebugViews.Select(raw);
            return true;
        },
        "Inspect any module-published texture by exact name (empty/none = built-in view)",
        "", "", false, "", false,
        [this]() { return mDebugViews.GetSelectedName(); });
    mModules.RegisterAllOptions(mOptions);
    mIsMobileUi = config.isMobileUi;
    if (mIsMobileUi) {
        mSettings.cameraMode = CameraMode::UEFreeFly;
        mSettings.loupeFollowMouse = false;
        mJoystickVis.showRestingPad = true;
        // Mobile-optimized High defaults: Half-Res GTAO + 1/3 GI Grid + INT8 UV2 Lightmap (50% VRAM)
        if (mSettings.qualityPreset == MobileQualityPreset::Custom &&
            mSettings.scenePreset != ScenePreset::DynamicGiLab) {
            ApplyMobileQualityPreset(mSettings, MobileQualityPreset::High);
        }
    }
    if (!config.optionOverrides.empty()) {
        std::string optErr;
        if (!mOptions.ApplyOverrides(config.optionOverrides, optErr)) {
            MNR_LOG_ERROR("RendererApp::Initialize rejected option override: %s", optErr.c_str());
            return false;
        }
    }
    const char* trModeName = (mLabTransportMode == LabTransportMode::B3) ? "b3"
                           : (mLabTransportMode == LabTransportMode::Inputs) ? "inputs"
                           : (mLabControls.solver != LabSolverMode::None ? LabSolverName(mLabControls.solver) : "off");
    const bool perfDetail = mLabTransportDetail || mLabControls.giDetailTimings;
    mPerfRecorder.Reset({config.labPerfCsvPath, config.labPerfMaxFrames, trModeName, perfDetail});
    if (!config.labSnapshotPath.empty()) {
        if (mSettings.scenePreset != ScenePreset::DynamicGiLab || !config.gltfPath.empty()) return false;
        mLabSnapshot = std::make_unique<LabSnapshot>();
        std::string error;
        if (!LoadLabSnapshot(config.labSnapshotPath, *mLabSnapshot, error)) {
            MNR_LOG_ERROR("Lab snapshot rejected: %s", error.c_str());
            return false;
        }
        const LabState& st = mLabSnapshot->state;
        mLabControls.worldSeed = st.worldSeed;
        mLabControls.caseName = st.caseName;
        mLabControls.logicalFrame = st.logicalFrame;
        mLabControls.playing = false;
        mLabFixedSingleFrame = true;
        MNR_LOG_INFO("MNR_LAB_SNAPSHOT world=%u frame=%u objects=%zu lights=%zu anchors=%zu queries=%zu",
                     st.worldSeed, st.logicalFrame, st.objects.size(), st.lights.size(),
                     mLabSnapshot->anchors.size(), st.probes.size());
    }
    if (mLabTransportMode != LabTransportMode::Off && !mLabSnapshot) {
        MNR_LOG_ERROR("LabTransportPass requires a valid --lab-snapshot.");
        return false;
    }
    if (mLabTransportDetail && mLabTransportMode == LabTransportMode::Off) {
        MNR_LOG_ERROR("LabTransport detail timing requires --lab-transport inputs|b3.");
        return false;
    }
    if (mSettings.scenePreset == ScenePreset::DynamicGiLab) {
        mSavedPreLabSettings = mSettings;
        mHasSavedPreLabSettings = true;
        mInLabMode = true;
        mLabDef = BuildLabDefinition("room_v1", mLabControls.worldSeed);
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

    mDevice = rhi::CreateDevice(config.backend);
    if (!mDevice) {
        MNR_LOG_ERROR("Failed to create RHI device for backend %d.", static_cast<int>(config.backend));
        return false;
    }

    rhi::DeviceInitParams devParams{};
    devParams.backend = config.backend;
    devParams.appName = "MobileNeuralRenderer";
    devParams.width = safeWidth;
    devParams.height = safeHeight;
    devParams.headless = config.headless;
    devParams.vsync = config.vsync;
    devParams.nativeWindowHandle = config.nativeWindowHandle;
    devParams.extraPlatformExtensions = config.extraPlatformExtensions;
    devParams.createVulkanSurfaceFn = config.createVulkanSurfaceFn;

    if (!mDevice->Initialize(devParams)) {
        mDevice.reset();
        return false;
    }

    rhi::Extent2D displayExtent = mDevice->GetSwapchainExtent();
    rhi::Format outputFormat = mDevice->GetSwapchainFormat();
    mSwapchainFormat = outputFormat;
    mSwapchainImageCount = mDevice->GetSwapchainImageCount();

    // Create shared samplers once
    mTargets.linearSampler = mDevice->CreateSampler({
        rhi::Filter::Linear, rhi::Filter::Linear, rhi::Filter::Linear,
        rhi::AddressMode::ClampToEdge, rhi::AddressMode::ClampToEdge, rhi::AddressMode::ClampToEdge,
        false, rhi::CompareOp::LessOrEqual, 1.0f, 12.0f, "LinearClampSampler"
    });
    mTargets.nearestSampler = mDevice->CreateSampler({
        rhi::Filter::Nearest, rhi::Filter::Nearest, rhi::Filter::Nearest,
        rhi::AddressMode::ClampToEdge, rhi::AddressMode::ClampToEdge, rhi::AddressMode::ClampToEdge,
        false, rhi::CompareOp::LessOrEqual, 1.0f, 12.0f, "NearestClampSampler"
    });
    mTargets.repeatSampler = mDevice->CreateSampler({
        rhi::Filter::Linear, rhi::Filter::Linear, rhi::Filter::Linear,
        rhi::AddressMode::Repeat, rhi::AddressMode::Repeat, rhi::AddressMode::Repeat,
        false, rhi::CompareOp::LessOrEqual, 8.0f, 12.0f, "LinearRepeatSampler"
    });
    mTargets.shadowSampler = mDevice->CreateSampler({
        rhi::Filter::Linear, rhi::Filter::Linear, rhi::Filter::Nearest,
        rhi::AddressMode::ClampToEdge, rhi::AddressMode::ClampToEdge, rhi::AddressMode::ClampToEdge,
        true, rhi::CompareOp::LessOrEqual, 1.0f, 0.0f, "ShadowCompareSampler"
    });

    CreateRenderTargets(displayExtent, mAppliedRenderScale);

    // Initialize pluggable NPU / ONNX / Fallback runtime manager & async worker thread
    mNeuralRuntime.Initialize();
    mNeuralScheduler.Initialize();

    const bool initNeedsTexRef =
        (mSettings.texCompressionMode == TextureCompressionMode::Uncompressed) ||
        (mSettings.debugView == DebugViewMode::SplitCompare) ||
        (mSettings.debugView == DebugViewMode::ErrorHeatmap) ||
        (mSettings.debugView == DebugViewMode::CompressionError) ||
        mSettings.enableLoupe;

    if (!config.gltfPath.empty()) {
        if (mScene.LoadGltf(*mDevice, config.gltfPath)) {
            mSettings.scenePreset = ScenePreset::CustomGltf;
        } else {
            mScene.LoadPreset(*mDevice, mSettings.scenePreset, mSettings.texBudgetMode,
                              mSettings.texCompressionMode, initNeedsTexRef);
        }
    } else {
        mScene.LoadPreset(*mDevice, mSettings.scenePreset, mSettings.texBudgetMode,
                          mSettings.texCompressionMode, initNeedsTexRef);
    }
    if (mScene.HasPbrLabMaterials()) {
        mScene.SwitchPbrCompressionMode(*mDevice, mSettings.texCompressionMode,
                                        &mNeuralRuntime, &mNeuralScheduler,
                                        mSettings.ntcBackendPref, mSettings.ntcTargetMip,
                                        mSettings.useFp16Hint, false, mSettings.ntcInlineFast32,
                                        mSettings.texBudgetMode, initNeedsTexRef,
                                        mSettings.ntcBitrateTier);
        mSettings.texCompressionMode = mScene.GetActiveTexCompressionMode();
        mLastTexCompressionMode = mSettings.texCompressionMode;
    }
    EnsureReferenceColorTarget();

    ShadowMapPass::UpdateSceneLighting(mScene, mSettings, mTargets);

    mCamera.SetAspect(static_cast<float>(displayExtent.width) / static_cast<float>(displayExtent.height));
    mCamera.SetTarget(mScene.GetSuggestedCameraTarget(), mScene.GetSuggestedCameraDistance(),
                      mScene.GetSuggestedCameraYaw(), mScene.GetSuggestedCameraPitch());

    mWeights.Initialize(*mDevice);
    if (!config.upscalerWeightsPath.empty()) {
        mWeights.LoadUpscalerWeights(*mDevice, config.upscalerWeightsPath);
    }
    if (!config.inlineMlpWeightsPath.empty()) {
        mWeights.LoadInlineMlpWeights(*mDevice, config.inlineMlpWeightsPath);
    }

    mShadowPass        = mGraph.AddPass<ShadowMapPass>(RenderStage::Shadow, 0);
    mTexCompareRefPass = mGraph.AddPass<TexCompareRefPass>(RenderStage::PrePass, 0);
    mGBufferPass       = mGraph.AddPass<GBufferPbrPass>(RenderStage::Geometry, 0);
    mLabDirectPass     = mGraph.AddPass<LabDirectPass>(RenderStage::Geometry, 10);
    if (mLabSnapshot && mLabTransportMode != LabTransportMode::Off) {
        mLabTransportPass = mGraph.AddPass<LabTransportPass>(
            RenderStage::SceneAnalysis, 0,
            *mLabSnapshot, mLabTransportMode, mLabTransportReadback, mLabTransportDetail);
    }
    mGtaoPass          = mGraph.AddPass<GtaoPass>(RenderStage::AmbientOcclusion, 0);
    mGiPass            = mGraph.AddPass<NeuralGiPass>(RenderStage::IndirectLighting, 0);
    mLabGiSolverPass   = mGraph.AddPass<LabGiSolverPass>(RenderStage::IndirectLighting, 10);
    mGiPass->SetGridScaleMode(mAppliedGiGridScaleMode);
    mGiPass->SetUseInt8Lightmap(*mDevice, mAppliedGiInt8Lightmap);
    mIblPass           = mGraph.AddPass<IblPass>(RenderStage::SpecularIbl, 0);
    mTexCompareRefPass->SetSubPasses(mGBufferPass, mGtaoPass, mIblPass);
    mTranslucentPass   = mGraph.AddPass<TranslucentPass>(RenderStage::Translucency, 0);
    mUpscalePass       = mGraph.AddPass<NeuralUpscalePass>(RenderStage::DenoiseUpscale, 0);
    mMlpPass           = mGraph.AddPass<NeuralMaterialMlpPass>(RenderStage::DenoiseUpscale, 10);
    mTaaPass           = mGraph.AddPass<TaaPass>(RenderStage::DenoiseUpscale, 20);
    mBloomPass         = mGraph.AddPass<BloomPass>(RenderStage::PostProcess, 0);
    mCompositePass     = mGraph.AddPass<CompositePass>(RenderStage::Composite, 0);

    ModuleInitContext modCtx{};
    modCtx.device = mDevice.get();
    modCtx.targets = &mTargets;
    modCtx.scene = &mScene;
    modCtx.settings = &mSettings;
    modCtx.options = &mOptions;
    modCtx.debugViews = &mDebugViews;
    if (!mModules.RegisterAllPasses(mGraph, modCtx)) {
        MNR_LOG_ERROR("RendererApp::Initialize: Research module pass registration failed; rolling back.");
        mInitialized = true;
        Shutdown();
        return false;
    }

    if (!mGraph.InitializeAll(*mDevice, mTargets, outputFormat)) {
        MNR_LOG_ERROR("RendererApp::Initialize: RenderGraph pass initialization failed; rolling back.");
        mInitialized = true; // Allow Shutdown() to cleanly unwind partially initialized resources
        Shutdown();
        return false;
    }

    mModules.NotifySceneChanged(mScene, *mDevice);

    mGBufferPass->UpdateSceneTextures(*mDevice, mScene, mTargets.repeatSampler);
    mUpscalePass->BindWeightBuffer(*mDevice, mWeights.GetUpscalerBuffer());
    mMlpPass->BindWeightBuffer(*mDevice, mWeights.GetInlineMlpBuffer());

    if (!config.headless) {
        mUi.Initialize(*mDevice, outputFormat, mSwapchainImageCount,
                       config.nativeWindowHandle, displayExtent, config.isMobileUi);
    }

    mInitialized = true;
    mPerfRecorder.SetMetadata(mTargets.renderExtent, mTargets.displayExtent,
                              (mLabTransportPass ? mLabTransportPass->BufferBytes() : 0ull) +
                              (mLabGiSolverPass ? mLabGiSolverPass->BufferBytes() : 0ull));
    mTimer.Tick();
    MNR_LOG_INFO("MobileNeuralRenderer initialized (%ux%u, renderScale=%.2f, headless=%d, backend=%s)",
                 displayExtent.width, displayExtent.height, mAppliedRenderScale,
                 config.headless ? 1 : 0,
                 mDevice->GetBackend() == rhi::BackendType::Metal ? "Metal" : "Vulkan");
    return true;
}

void RendererApp::CreateRenderTargets(rhi::Extent2D displayExtent, float renderScale) {
    DestroyRenderTargets();

    displayExtent.width = std::max(1u, displayExtent.width);
    displayExtent.height = std::max(1u, displayExtent.height);
    mTargets.displayExtent = displayExtent;
    uint32_t rw = std::max(64u, static_cast<uint32_t>(std::round(displayExtent.width * renderScale)));
    uint32_t rh = std::max(64u, static_cast<uint32_t>(std::round(displayExtent.height * renderScale)));
    mTargets.renderExtent = {rw, rh};

    const rhi::TextureUsage colorUsage = rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferSrc;
    const rhi::TextureUsage sceneColorUsage = colorUsage | rhi::TextureUsage::Storage | rhi::TextureUsage::TransferDst;
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;

    mTargets.sceneColor = mDevice->CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, sceneColorUsage, "RT_SceneColor"});
    mTargets.albedo = mDevice->CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R8G8B8A8_Unorm, colorUsage, "RT_Albedo"});
    mTargets.normalRoughness = mDevice->CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, colorUsage, "RT_NormalRoughness"});
    mTargets.motionVectors = mDevice->CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, colorUsage, "RT_MotionVectorsUv2"});
    mTargets.depth = mDevice->CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::D32_Float,
                                             rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferSrc,
                                             "RT_Depth"});
    mTargets.aoBuffer = mDevice->CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R8_Unorm, storageUsage, "RT_GtaoDenoised"});

    uint32_t shadowRes = static_cast<uint32_t>(std::clamp(mSettings.shadowResolution, 512, 2048));
    mTargets.shadowExtent = {shadowRes, shadowRes};
    mTargets.shadowMap = mDevice->CreateTexture({shadowRes, shadowRes, 1, 1, rhi::TextureType::Tex2D, rhi::Format::D16_Unorm,
                                                 rhi::TextureUsage::DepthStencil | rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst,
                                                 "RT_ShadowMap_D16"});

    uint32_t bw = std::max(32u, displayExtent.width / 4);
    uint32_t bh = std::max(32u, displayExtent.height / 4);
    mTargets.bloomExtent = {bw, bh};

    // Tiny 4x4 RGBA16F black fallback (128 B) for disabled optional pass bindings;
    // GTAO Raw/History, Bloom Ping/Pong, IndirectGI, and Neural History/Output are allocated on-demand by TransientTexturePool (0 B when off).
    mTargets.dummyBlack = mDevice->CreateTexture({4, 4, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RT_DummyBlack"});
    mTargets.aoRaw = {};
    mTargets.aoHistory = {};
    mTargets.bloomPing = {};
    mTargets.bloomPong = {};
    mTargets.indirectGi = {};
    mTargets.neuralHistory[0] = {};
    mTargets.neuralHistory[1] = {};
    mTargets.neuralOutput = {};

    mTargets.backbufferCopy = mDevice->IsHeadless() ? mDevice->GetHeadlessBackbuffer() : rhi::TextureHandle{};

    mDevice->ImmediateSubmit([&](rhi::ICommandList& cmd) {
        cmd.ClearColorTexture(mTargets.dummyBlack, {0.0f, 0.0f, 0.0f, 1.0f});
        cmd.ClearColorTexture(mTargets.aoBuffer, {1.0f, 1.0f, 1.0f, 1.0f});
        cmd.ClearDepthTexture(mTargets.shadowMap, 1.0f);
        const rhi::TextureBarrierDesc initBarriers[3] = {
            {mTargets.dummyBlack, rhi::ResourceState::ShaderRead},
            {mTargets.aoBuffer, rhi::ResourceState::ShaderRead},
            {mTargets.shadowMap, rhi::ResourceState::ShaderRead},
        };
        cmd.TransitionBatch(initBarriers, 3);
    });

    mTargets.historyIndex = 0;
    mTargets.historyValid = false;
    mTargets.aoHistoryValid = false;
    EnsureReferenceColorTarget();
}

bool RendererApp::EnsureReferenceColorTarget() {
    if (!mDevice) return false;
    const bool wantFullRes = mScene.HasPbrLabMaterials();
    const uint32_t wantW = wantFullRes ? std::max(1u, mTargets.renderExtent.width) : 4u;
    const uint32_t wantH = wantFullRes ? std::max(1u, mTargets.renderExtent.height) : 4u;

    if (mTargets.referenceColor.IsValid()) {
        const auto td = mDevice->GetTextureDesc(mTargets.referenceColor);
        if (td.width == wantW && td.height == wantH && mReferenceColorFullRes == wantFullRes) {
            return false;
        }
        mDevice->DestroyTexture(mTargets.referenceColor);
    }

    const rhi::TextureUsage refUsage = rhi::TextureUsage::Sampled |
                                       rhi::TextureUsage::TransferSrc |
                                       rhi::TextureUsage::TransferDst;
    mTargets.referenceColor = mDevice->CreateTexture({
        wantW, wantH, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float,
        refUsage, wantFullRes ? "RT_TexCompareReference" : "RT_TexCompareReferenceDummy"
    });
    mReferenceColorFullRes = wantFullRes;
    if (mTargets.referenceColor.IsValid()) {
        mDevice->ImmediateSubmit([&](rhi::ICommandList& cmd) {
            cmd.ClearColorTexture(mTargets.referenceColor, {0.0f, 0.0f, 0.0f, 1.0f});
            cmd.TransitionTexture(mTargets.referenceColor, rhi::ResourceState::ShaderRead);
        });
    }
    return true;
}

void RendererApp::DestroyRenderTargets() {
    if (!mDevice) return;
    mDevice->DestroyTexture(mTargets.sceneColor);
    mDevice->DestroyTexture(mTargets.referenceColor);
    mReferenceColorFullRes = false;
    mDevice->DestroyTexture(mTargets.albedo);
    mDevice->DestroyTexture(mTargets.normalRoughness);
    mDevice->DestroyTexture(mTargets.motionVectors);
    mDevice->DestroyTexture(mTargets.depth);
    mDevice->DestroyTexture(mTargets.aoBuffer);
    mDevice->DestroyTexture(mTargets.shadowMap);
    mDevice->DestroyTexture(mTargets.dummyBlack);
    // Pool-owned handles are destroyed via RenderGraph::PurgeTransientPool / DestroyAll
    mTargets.aoRaw = {};
    mTargets.aoHistory = {};
    mTargets.bloomPing = {};
    mTargets.bloomPong = {};
    mTargets.indirectGi = {};
    mTargets.neuralHistory[0] = {};
    mTargets.neuralHistory[1] = {};
    mTargets.neuralOutput = {};
    mTargets.backbufferCopy = {};
}

void RendererApp::OnWindowResized(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return;
    mPendingExtent = {width, height};
    mPendingResize = true;
}

bool RendererApp::HandlePendingResizeOrScaleChange() {
    if (mDevice->NeedsSwapchainRecreate()) {
        mPendingResize = true;
    }

    float desiredScale = std::clamp(mSettings.renderScale, 0.25f, 1.0f);
    bool scaleChanged = std::abs(desiredScale - mAppliedRenderScale) > 0.005f;
    bool shadowChanged = mSettings.requestShadowResize;
    mSettings.requestShadowResize = false;

    const int desiredGiGrid = std::clamp(mSettings.giGridScaleMode, 0, 2);
    const bool giGridChanged = (mGiPass && desiredGiGrid != mAppliedGiGridScaleMode);
    const bool giInt8Changed = (mGiPass && mSettings.giUseInt8Lightmap != mAppliedGiInt8Lightmap);

    if (giInt8Changed) {
        mNeuralScheduler.FlushAll();
        mGiPass->SetUseInt8Lightmap(*mDevice, mSettings.giUseInt8Lightmap);
        mAppliedGiInt8Lightmap = mSettings.giUseInt8Lightmap;
    }

    if (!mPendingResize && !scaleChanged && !shadowChanged) {
        if (giGridChanged) {
            mNeuralScheduler.FlushAll();
            mDevice->WaitIdle();
            mGiPass->SetGridScaleMode(desiredGiGrid);
            mGiPass->OnResize(*mDevice, mTargets, mDevice->GetSwapchainFormat());
            mAppliedGiGridScaleMode = desiredGiGrid;
            mTargets.historyValid = false;
        }
        return true;
    }
    if (mPendingExtent.width == 0 || mPendingExtent.height == 0) {
        if (shadowChanged) mSettings.requestShadowResize = true;
        return !mPendingResize;
    }

    mNeuralScheduler.FlushAll();
    mDevice->WaitIdle();

    if (mPendingResize) {
        const rhi::FrameStatus rs = mDevice->ResizeSwapchain(mPendingExtent.width, mPendingExtent.height);
        if (rs != rhi::FrameStatus::Ready) {
            if (shadowChanged) mSettings.requestShadowResize = true;
            mPendingResize = true; // Keep resize pending & skip frame until swapchain succeeds
            return false;
        }
    }

    rhi::Extent2D displayExtent = mDevice->GetSwapchainExtent();
    rhi::Format outFmt = mDevice->GetSwapchainFormat();
    uint32_t imgCount = mDevice->GetSwapchainImageCount();

    mAppliedRenderScale = desiredScale;
    if (giGridChanged) {
        mGiPass->SetGridScaleMode(desiredGiGrid);
        mAppliedGiGridScaleMode = desiredGiGrid;
    }

    mGraph.PurgeTransientPool(*mDevice);
    CreateRenderTargets(displayExtent, mAppliedRenderScale);
    mCamera.SetAspect(static_cast<float>(displayExtent.width) / static_cast<float>(displayExtent.height));
    mGraph.ResizeAll(*mDevice, mTargets, outFmt);

    if (!mDevice->IsHeadless() && (outFmt != mSwapchainFormat || imgCount != mSwapchainImageCount)) {
        mUi.Shutdown(*mDevice);
        mUi.Initialize(*mDevice, outFmt, imgCount, mNativeWindowHandle, displayExtent, mIsMobileUi);
        mSwapchainFormat = outFmt;
        mSwapchainImageCount = imgCount;
    }
    mPendingResize = false;
    return true;
}

void RendererApp::RenderFrame() {
    if (!mInitialized || mRenderFailed || mLabCaptureFailed) return;
    // Fail closed: no early return may leave the preceding frame eligible for publication.
    mHasLabFrozenMeta = false;
    if (!mLabDumpDir.empty()) mLabCaptureFailed = true;

    const auto needTexRawCompareRef = [&]() -> bool {
        return (mSettings.texCompressionMode == TextureCompressionMode::Uncompressed) ||
               (mSettings.debugView == DebugViewMode::SplitCompare) ||
               (mSettings.debugView == DebugViewMode::ErrorHeatmap) ||
               (mSettings.debugView == DebugViewMode::CompressionError) ||
               mSettings.enableLoupe;
    };

    if (mSettings.requestSceneSwitch) {
        mSettings.requestSceneSwitch = false;
        mNeuralScheduler.FlushAll();
        mDevice->WaitIdle();
        // Restore pre-TexLab renderScale/qualityPreset when leaving TextureCompressionLab so cycling
        // TexLab -> DynamicGI_Lab never traps mobile devices at 1.00x (4x pixel load & thermal throttling).
        if (mInTexLabMode && mSettings.scenePreset != ScenePreset::TextureCompressionLab) {
            if (mHasSavedPreTexLabScale && mSettings.renderScale >= 0.99f &&
                mSettings.qualityPreset == MobileQualityPreset::Custom) {
                mSettings.renderScale = mSavedPreTexLabRenderScale;
                mSettings.qualityPreset = mSavedPreTexLabQualityPreset;
            }
            mInTexLabMode = false;
            mHasSavedPreTexLabScale = false;
        }
        if (mInLabMode && mSettings.scenePreset != ScenePreset::DynamicGiLab) {
            const ScenePreset nextPreset = mSettings.scenePreset;
            const bool keepUi = mSettings.showImGui;
            if (mHasSavedPreLabSettings) {
                mSettings = mSavedPreLabSettings;
            }
            mSettings.scenePreset = nextPreset;
            mSettings.showImGui = keepUi;
            mInLabMode = false;
            mHasLabPrevState = false;
            mHasLabFrozenMeta = false;
            if (mLabDirectPass) {
                mLabDirectPass->SetLabState(nullptr, LabInspectMode::LitFinal, true);
                mLabDirectPass->ReleaseLabTargets(*mDevice);
            }
            if (mLabGiSolverPass) {
                mLabGiSolverPass->ReleaseDynamicResources(*mDevice);
            }
        } else if (!mInLabMode && mSettings.scenePreset == ScenePreset::DynamicGiLab) {
            mSavedPreLabSettings = mSettings;
            mHasSavedPreLabSettings = true;
            mInLabMode = true;
            mLabDef = BuildLabDefinition("room_v1", mLabControls.worldSeed);
            mLabControls.logicalFrame = 0;
            mLabControls.manualOverride = false;
            mLabAnimAccumSec = 0.0;
            if (!mDevice->IsHeadless() && mLabControls.solver == LabSolverMode::None) {
                mLabControls.solver = LabSolverMode::N3Gnn;
            }
            mHasLabPrevState = false;
            mHasLabFrozenMeta = false;
        }
        const bool needRef = needTexRawCompareRef();
        mScene.LoadPreset(*mDevice, mSettings.scenePreset, mSettings.texBudgetMode,
                          mSettings.texCompressionMode, needRef);
        if (mScene.HasPbrLabMaterials()) {
            mInTexLabMode = true;
            if (!mDevice->IsHeadless() && mSettings.renderScale < 0.99f) {
                mSavedPreTexLabRenderScale = mSettings.renderScale;
                mSavedPreTexLabQualityPreset = mSettings.qualityPreset;
                mHasSavedPreTexLabScale = true;
                mSettings.renderScale = 1.0f;
                mSettings.qualityPreset = MobileQualityPreset::Custom;
            }
            mScene.SwitchPbrCompressionMode(*mDevice, mSettings.texCompressionMode,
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
        if (EnsureReferenceColorTarget() && mCompositePass) {
            mCompositePass->OnResize(*mDevice, mTargets, mDevice->GetSwapchainFormat());
        }
        mGBufferPass->UpdateSceneTextures(*mDevice, mScene, mTargets.repeatSampler);
        mModules.NotifySceneChanged(mScene, *mDevice);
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
            mDevice->WaitIdle();
            const bool needRef = needTexRawCompareRef();
            const bool switchedOk = mScene.SwitchPbrCompressionMode(
                *mDevice, mSettings.texCompressionMode,
                &mNeuralRuntime, &mNeuralScheduler,
                mSettings.ntcBackendPref, mSettings.ntcTargetMip,
                mSettings.useFp16Hint, forceRedecode, mSettings.ntcInlineFast32,
                mSettings.texBudgetMode, needRef, mSettings.ntcBitrateTier);
            mSettings.texCompressionMode = mScene.GetActiveTexCompressionMode();
            mLastTexCompressionMode = mSettings.texCompressionMode;
            mGBufferPass->UpdateSceneTextures(*mDevice, mScene, mTargets.repeatSampler);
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

    if (mScene.HasPbrLabMaterials()) {
        const bool needRef = needTexRawCompareRef();
        if (needRef && !mScene.IsReferencePbrResident()) {
            mNeuralScheduler.FlushAll();
            mDevice->WaitIdle();
            if (mScene.EnsureReferencePbrLoaded(*mDevice)) {
                mGBufferPass->UpdateSceneTextures(*mDevice, mScene, mTargets.repeatSampler);
            }
        } else if (mSettings.texBudgetMode && !needRef && mScene.IsReferencePbrResident() &&
                   mScene.GetActiveTexCompressionMode() != TextureCompressionMode::Uncompressed) {
            mNeuralScheduler.FlushAll();
            mDevice->WaitIdle();
            if (mScene.ReleaseReferencePbrIfUnused(*mDevice)) {
                mGBufferPass->UpdateSceneTextures(*mDevice, mScene, mTargets.repeatSampler);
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
        mDevice->WaitIdle();
        mWeights.Reload(*mDevice);
        if (mLabGiSolverPass) {
            mLabGiSolverPass->InvalidateGnnWeightsCache();
        }
        if (mGiPass) {
            mGiPass->ReloadRuntime(*mDevice, &mNeuralRuntime, &mNeuralScheduler,
                                   BackendPrefIndexToKind(mSettings.giBackendPref));
        }
        if (mScene.HasPbrLabMaterials()) {
            mScene.ReloadNtcAssets(*mDevice, &mNeuralRuntime, &mNeuralScheduler,
                                   mSettings.ntcBackendPref, mSettings.ntcTargetMip,
                                   mSettings.useFp16Hint, mSettings.ntcInlineFast32,
                                   mSettings.texBudgetMode, needTexRawCompareRef(),
                                   mSettings.ntcBitrateTier);
            mSettings.texCompressionMode = mScene.GetActiveTexCompressionMode();
            mLastTexCompressionMode = mSettings.texCompressionMode;
            mGBufferPass->UpdateSceneTextures(*mDevice, mScene, mTargets.repeatSampler);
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

    if (!HandlePendingResizeOrScaleChange()) {
        return;
    }

    // Evaluate DynamicGI_Lab pure-CPU state & prepare GI solver GPU buffers BEFORE BeginFrame()
    // so any lazy allocation, capacity growth, or release can WaitIdle() cleanly without an open command list.
    const bool isDynamicGiLab = (mScene.GetPreset() == ScenePreset::DynamicGiLab);
    bool labHistReset = false;
    if (isDynamicGiLab) {
        if (mLabDef.worldSeed != mLabControls.worldSeed) {
            mLabDef = BuildLabDefinition("room_v1", mLabControls.worldSeed);
            mHasLabPrevState = false;
        }
        if (mLabControls.requestReset) {
            mLabControls.requestReset = false;
            mLabFixedSingleFrame = false;
            mLabControls.logicalFrame = 0;
            mLabControls.manualOverride = false;
            mLabAnimAccumSec = 0.0;
            mHasLabPrevState = false;
        }
        if (mLabControls.requestStepDelta != 0) {
            int nextF = static_cast<int>(mLabControls.logicalFrame) + mLabControls.requestStepDelta;
            mLabControls.logicalFrame = static_cast<uint32_t>(std::clamp(nextF, 0, static_cast<int>(LabControls::kSequenceLength - 1)));
            mLabControls.requestStepDelta = 0;
        }
        if (mLabControls.calibrateMode) {
            mSettings.enableShadows = false;
            mSettings.enableGtao = false;
            mSettings.enableIbl = false;
            mSettings.enableTranslucency = false;
            mSettings.enableBloom = false;
            mSettings.enableTaa = false;
            mSettings.enableJitter = false;
            mSettings.enableTod = false;
            mSettings.todAutoAdvance = false;
            mSettings.neuralMode = NeuralMode::Off;
            mSettings.giMode = GiMode::Off;
        }

        LabState now = mLabSnapshot ? mLabSnapshot->state :
                       EvalLabState(mLabDef, mLabControls.caseName, mLabControls.logicalFrame, &mLabControls);
        now.solver = mLabControls.solver;
        const bool sequentialStep = mHasLabPrevState &&
                                    (mLabPrevState.caseName == now.caseName) &&
                                    (mLabPrevState.worldSeed == now.worldSeed) &&
                                    ((now.logicalFrame == mLabPrevState.logicalFrame + 1) ||
                                     (now.logicalFrame == mLabPrevState.logicalFrame));
        labHistReset = mLabSnapshot || mLabFixedSingleFrame || mLabControls.forceColdHistory || !sequentialStep;
        AttachLabPrevState(now, mHasLabPrevState ? &mLabPrevState : nullptr, labHistReset);
        mScene.ApplyDynamicGiLabState(now);
        mLabCurrState = std::move(now);

        if (mLabDirectPass) {
            mLabDirectPass->SetLabState(&mLabCurrState, mLabControls.inspectMode, true);
        }
        if (mLabGiSolverPass) {
            const bool exactAlbedo = mDevice->IsHeadless() || !mLabDumpDir.empty() || !mLabGnnDumpPath.empty() ||
                                     (mLabSnapshot != nullptr) || mLabControls.requestCaptureFrame;
            if (!mLabGiSolverPass->PrepareForFrame(
                    *mDevice, true, mLabCurrState, mLabSnapshot.get(),
                    mLabControls.inspectMode, mLabControls.giAnchorCount,
                    mLabControls.giDetailTimings, mLabGnnWeightsPath,
                    !mLabGnnDumpPath.empty(), exactAlbedo,
                    mLabControls.glossyIndirect, mLabControls.glossyRoughness)) {
                MNR_LOG_ERROR("RendererApp::RenderFrame: LabGiSolverPass::PrepareForFrame failed: %s",
                              mLabGiSolverPass->GetLastError().c_str());
                mRenderFailed = true;
                return;
            }
        }
    } else if (mLabGiSolverPass) {
        mLabGiSolverPass->PrepareForFrame(*mDevice, false, mLabCurrState, nullptr,
                                          LabInspectMode::LitFinal, 192u, false, {}, false, true);
    }

    uint32_t fi = 0;
    uint32_t backbufferIndex = 0;
    rhi::TextureHandle backbufferTex;
    rhi::ICommandList* cmd = nullptr;
    const rhi::FrameStatus beginStatus = mDevice->BeginFrame(fi, backbufferIndex, backbufferTex, cmd);
    if (beginStatus != rhi::FrameStatus::Ready) {
        if (beginStatus == rhi::FrameStatus::Retry || beginStatus == rhi::FrameStatus::SurfaceLost ||
            mDevice->NeedsSwapchainRecreate()) {
            mPendingResize = true;
        } else {
            MNR_LOG_ERROR("RendererApp::RenderFrame: BeginFrame failed with fatal/device-lost status (%u)",
                          static_cast<unsigned>(beginStatus));
            mRenderFailed = true;
        }
        return;
    }
    if (mDevice->IsHeadless()) {
        mTargets.backbufferCopy = backbufferTex;
    }

    const float realDtSec = mTimer.Tick();
    const float dt = mDevice->IsHeadless() ? (1.0f / 60.0f) : realDtSec;
    if (isDynamicGiLab) {
        if (mLabControls.lockCamera && !mLabControls.hasCustomCamOverride) {
            mCamera.SetLookAtPose(
                glm::vec3(mLabCurrState.camera.eye), glm::vec3(mLabCurrState.camera.target), labHistReset,
                glm::vec3(mLabCurrState.camera.up),
                static_cast<float>(mLabCurrState.camera.fovYDeg),
                static_cast<float>(mLabCurrState.camera.nearPlane),
                static_cast<float>(mLabCurrState.camera.farPlane));
        } else if (labHistReset) {
            mCamera.ResetHistory();
        }
    } else if (mBenchmark.IsActive()) {
        mCamera.SetDeterministicFrame(mBenchmark.GetCurrentFrame(), mBenchmark.GetTotalFrames());
        mScene.SetDeterministicTime(static_cast<float>(mBenchmark.GetCurrentFrame()) * (1.0f / 60.0f));
    } else {
        if (mSettings.autoOrbitCamera) {
            mCamera.UpdateAutoOrbit(dt);
        }
        if (mJoystickVis.active && glm::length(mJoystickAxis) > 0.05f) {
            mCamera.MoveWalk(mJoystickAxis.y, mJoystickAxis.x, 0.0f, dt);
        }
        mScene.Update(dt, mSettings.animateScene);
    }

    if (mSettings.enableTod && mSettings.todAutoAdvance) {
        mSettings.todHour += mSettings.todSpeed * dt;
        if (mSettings.todHour > 20.0f) {
            mSettings.todHour = 5.0f + std::fmod(mSettings.todHour - 5.0f, 15.0f);
        }
    }
    mSettings.todHour = std::clamp(mSettings.todHour, 5.0f, 20.0f);
    ShadowMapPass::UpdateSceneLighting(mScene, mSettings, mTargets);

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

    if (isDynamicGiLab) {
        // The inverse view basis is authoritative even for a free camera, camera roll, or --cam.
        auto& pose = mLabCurrState.camera;
        if (!mLabControls.lockCamera || mLabControls.hasCustomCamOverride) pose.id = "custom";
        const glm::mat4 basis = glm::transpose(mCamera.GetView());
        pose.eye = mCamera.GetPosition();
        pose.target = pose.eye - glm::dvec3(basis[2]);
        const glm::dvec3 rawUp = glm::dvec3(basis[1]);
        const double upLen = glm::length(rawUp);
        pose.up = (upLen > 1e-12) ? (rawUp / upLen) : glm::dvec3(0.0, 1.0, 0.0);
        pose.fovYDeg = mCamera.GetFovYDeg();
        pose.nearPlane = mCamera.GetNearPlane();
        pose.farPlane = mCamera.GetFarPlane();
        mLastLabFrozenMeta.state = mLabCurrState;
        mLastLabFrozenMeta.view = mCamera.GetView();
        mLastLabFrozenMeta.projUnjittered = mCamera.GetProjUnjittered();
        mLastLabFrozenMeta.projJittered = mCamera.GetProjJittered();
        mLastLabFrozenMeta.viewProjUnjittered = mCamera.GetViewProjUnjittered();
        mLastLabFrozenMeta.viewProjJittered = mCamera.GetViewProjJittered();
        mLastLabFrozenMeta.invViewProjUnjittered = glm::inverse(mCamera.GetViewProjUnjittered());
        mLastLabFrozenMeta.invViewProjJittered = glm::inverse(mCamera.GetViewProjJittered());
        mLastLabFrozenMeta.prevViewProjUnjittered = mCamera.GetPrevViewProjUnjittered();
        mLastLabFrozenMeta.jitterPixels = mCamera.GetJitterPixels();
        mLastLabFrozenMeta.renderExtent = mTargets.renderExtent;
        mLastLabFrozenMeta.displayExtent = mTargets.displayExtent;
        mLastLabFrozenMeta.appliedSettings = mSettings;
        mLastLabFrozenMeta.calibrateMode = mLabControls.calibrateMode;
        mLastLabFrozenMeta.useExactAlbedoById = true;
    }

    const auto passTimings = ToPassTimings(mDevice->GetProfiler().GetLastTimings());

    if (!mDevice->IsHeadless()) {
        UiTelemetry tel{};
        tel.fps = mTimer.GetFps();
        tel.cpuFrameMs = mTimer.GetAvgFrameMs();
        tel.gpuTotalMs = mDevice->GetProfiler().GetTotalGpuMs();
        tel.renderExtent = mTargets.renderExtent;
        tel.displayExtent = mTargets.displayExtent;
        tel.sceneName = mScene.GetName();
        tel.statusBanner = mStatusBanner;
        tel.passTimings = passTimings;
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
                              mDevice->GetCaps().supportsEtc2 ? "ETC2/EAC" : "BC1/BC5",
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
        tel.labState = isDynamicGiLab ? &mLabCurrState : nullptr;

        mUi.BeginFrame(*mDevice, mTargets.displayExtent, dt);
        mUi.BuildResearchPanel(*mDevice, mSettings, mWeights, tel,
                               mLabSnapshot ? nullptr : &mLabControls,
                               &mDebugViews, &mModules, &mTelemetry);
        if (isDynamicGiLab && mLabGiSolverPass) {
            if (mLabControls.requestCaptureFrame) {
                mLabGiSolverPass->SetUseExactAlbedo(true);
            }
            mLabGiSolverPass->SetGlossyIndirect(mLabControls.glossyIndirect, mLabControls.glossyRoughness);
        }
    }

    mDebugViews.BeginFrame();

    FrameContext fc{};
    fc.device = mDevice.get();
    fc.cmd = cmd;
    fc.frameIndex = fi;
    fc.frameNumber = mFrameNumber;
    fc.backbufferIndex = backbufferIndex;
    fc.backbufferTexture = backbufferTex;
    fc.outputFormat = mDevice->GetSwapchainFormat();
    fc.targets = &mTargets;
    fc.scene = &mScene;
    fc.camera = &mCamera;
    fc.settings = &mSettings;
    fc.weights = &mWeights;
    fc.neuralRuntime = &mNeuralRuntime;
    fc.neuralScheduler = &mNeuralScheduler;
    fc.debugViews = &mDebugViews;
    if (!mDevice->IsHeadless()) {
        fc.drawUiFn = [this](rhi::ICommandList& c) { mUi.EndFrameAndRender(*mDevice, c); };
    }
    fc.flushAndRestartCmdFn = [this, cmd](bool* outPreBatchCompleted) -> bool {
        return mDevice->FlushAndRestartCommandList(cmd, outPreBatchCompleted);
    };

    mModules.PreFrameAll(fc);
    mGraph.PreFrameAll(fc);
    cmd->ResetTimestamps(fi, mFrameNumber);

    const bool giActive = mGiPass && mGiPass->IsEnabled(fc);

    if (!mGraph.ExecuteAll(fc)) {
        MNR_LOG_ERROR("RendererApp::RenderFrame: RenderGraph aborted mid-frame; cleaning up frame state");
        if (!mDevice->IsHeadless()) mUi.CancelFrame();
        mDevice->AbortFrame(fi);
        // Resource layout bookkeeping was advanced while recording an unsubmitted list.
        // Never retry against that state. A new renderer/device must start fresh.
        mRenderFailed = true;
        return;
    }

    const rhi::FrameStatus endStatus = mDevice->EndFrameAndPresent(fi, backbufferIndex);
    if (endStatus == rhi::FrameStatus::Retry || endStatus == rhi::FrameStatus::SurfaceLost ||
        mDevice->NeedsSwapchainRecreate()) {
        mPendingResize = true;
    } else if (endStatus != rhi::FrameStatus::Ready) {
        MNR_LOG_ERROR("RendererApp::RenderFrame: EndFrameAndPresent failed with status (%u)",
                      static_cast<unsigned>(endStatus));
        mRenderFailed = true;
    }

    mTargets.historyIndex = 1 - mTargets.historyIndex;

    // DynamicGI_Lab: capture frozen frame and advance logical clock ONLY when GPU submission succeeded
    if (isDynamicGiLab && endStatus == rhi::FrameStatus::Ready && mLabDirectPass) {
        mHasLabFrozenMeta = true;
        if (!mLabDumpDir.empty()) {
            const bool wantImages = (!mLabCaptureFrameSet.empty()) &&
                                    (mLabCaptureFrameSet.count(mLabCurrState.logicalFrame) > 0);
            LabCapturedFrameEntry entry{};
            if (!LabCapture::CaptureFrame(*mDevice, mTargets, *mLabDirectPass, mLastLabFrozenMeta,
                                         mLabDumpDir, wantImages, &entry)) return;
            mLabCapturedEntries.push_back(std::move(entry));
            mLabCaptureFailed = false;
        }
        if (mLabControls.requestCaptureFrame) {
            mLabControls.requestCaptureFrame = false;
            char frameTag[32];
            std::snprintf(frameTag, sizeof(frameTag), "%s_f%06u",
                          mLabCurrState.caseName.c_str(), mLabCurrState.logicalFrame);
            std::string capRoot = FileSystem::JoinPath(
                FileSystem::JoinPath(FileSystem::GetWritableDir(), "lab_captures"),
                frameTag);
            LabCapturedFrameEntry entry{};
            if (LabCapture::BeginRun(capRoot) &&
                LabCapture::CaptureFrame(*mDevice, mTargets, *mLabDirectPass, mLastLabFrozenMeta,
                                         capRoot, true, &entry) &&
                LabCapture::WriteManifest(capRoot, mLastLabFrozenMeta, {entry}, "interactive_ui_capture")) {
                mStatusBanner = "Captured GI Lab frame " + std::to_string(mLabCurrState.logicalFrame) + " -> " + capRoot;
            } else {
                mStatusBanner = "Failed to capture GI Lab frame!";
            }
        }

        mLabPrevState = mLabCurrState;
        mHasLabPrevState = true;
        if (mLabControls.playing && !mLabFixedSingleFrame && !mLabControls.manualOverride) {
            if (mDevice->IsHeadless()) {
                ++mLabControls.logicalFrame;
            } else {
                // Advance interactive playback at true 60 logical fps (prevents 2x fast-forward on 120 Hz phones)
                constexpr double kLogicalStepSec = 1.0 / 60.0;
                mLabAnimAccumSec += std::clamp(static_cast<double>(realDtSec), 0.0, 0.1);
                const uint32_t steps = static_cast<uint32_t>(mLabAnimAccumSec / kLogicalStepSec);
                if (steps > 0u) {
                    mLabAnimAccumSec -= static_cast<double>(steps) * kLogicalStepSec;
                    mLabControls.logicalFrame = (mLabControls.logicalFrame + steps) % LabControls::kSequenceLength;
                }
            }
        } else {
            mLabAnimAccumSec = 0.0;
        }
    }

    if (mBenchmark.IsActive()) {
        const NeuralFeatureStats giSt = (mGiPass && giActive) ? mGiPass->GetFeatureStats() : NeuralFeatureStats{};
        const float npuMs = giActive ? giSt.lastInferMs : 0.0f;
        mBenchmark.RecordFrame(realDtSec * 1000.0f, mDevice->GetProfiler().GetLastFrameGpuMs(), npuMs,
                               ToPassTimings(mDevice->GetProfiler().GetLastTimings()));
        if (mBenchmark.IsFinished()) {
            BenchmarkExecutionEvidence ev{};
            ev.sceneName = mScene.GetName();
            ev.giActive = giActive;
            ev.giStats = giSt;
            ev.texLabActive = mScene.HasPbrLabMaterials();
            ev.texMode = mScene.GetActiveTexCompressionMode();
            ev.ntcStats = mScene.GetNtcDecodeStats();
            ev.texMem = mScene.GetTexLabMemoryBreakdown();
            mBenchmark.WriteReport(*mDevice, mSettings, mTargets.renderExtent, mTargets.displayExtent, ev);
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

    // Record unified per-frame telemetry & memory ledger
    {
        const auto& prof = mDevice->GetProfiler();
        mTelemetry.ResetFrame();
        mTelemetry.RecordTag("Core", "scene", mScene.GetName());
        mTelemetry.RecordMetric("Core", "fps", mTimer.GetFps());
        mTelemetry.RecordMetric("Core", "cpu_ms", realDtSec * 1000.0, "ms");
        mTelemetry.RecordMetric("Core", "gpu_span_ms", prof.GetLastFrameGpuSpanMs(), "ms");
        mTelemetry.RecordMetric("Core", "gpu_top_sum_ms", prof.GetLastFrameGpuMs(), "ms");
        if (mLabTransportPass) {
            mTelemetry.RecordMemory("LabTransport", "resident", mLabTransportPass->BufferBytes());
        }
        if (mLabGiSolverPass && mLabGiSolverPass->BufferBytes() > 0) {
            mTelemetry.RecordMemory("LabGiSolver", "resident", mLabGiSolverPass->BufferBytes());
            mTelemetry.RecordTag("LabGi", "solver", LabSolverName(mLabControls.solver));
            mTelemetry.RecordMetric("LabGi", "anchors", static_cast<double>(mLabGiSolverPass->GetActiveAnchorCount()));
        }
        if (mScene.HasPbrLabMaterials()) {
            const auto mem = mScene.GetTexLabMemoryBreakdown();
            mTelemetry.RecordMemory("TexLab", "resident", mem.totalResidentTexLabVramBytes);
        }
        mGraph.ReportTelemetry(mTelemetry);
        mModules.ReportAllTelemetry(mTelemetry);
    }

    if (mPerfRecorder.IsEnabled() && !mPerfRecorder.IsFlushed() && endStatus == rhi::FrameStatus::Ready) {
        const uint64_t trBytes = (mLabTransportPass ? mLabTransportPass->BufferBytes() : 0ull) +
                                 (mLabGiSolverPass ? mLabGiSolverPass->BufferBytes() : 0ull);
        mPerfRecorder.RecordFrame(mFrameNumber, realDtSec * 1000.0f, mDevice->GetProfiler(),
                                  mTargets.renderExtent, mTargets.displayExtent, trBytes);
    }

#if defined(MNR_MOBILE)
    if (mFrameNumber > 0 && (mFrameNumber % 120) == 0) {
        const auto& prof = mDevice->GetProfiler();
        std::string passSummary;
        for (const auto& pt : prof.GetLastTimings()) {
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
        const char* trModeStr = (mLabTransportMode == LabTransportMode::B3) ? "b3"
                              : (mLabTransportMode == LabTransportMode::Inputs) ? "inputs"
                              : (mLabControls.solver != LabSolverMode::None ? LabSolverName(mLabControls.solver) : "off");
        const int trActive = ((mLabTransportPass && mLabTransportPass->IsEnabled(fc)) ||
                              (mLabGiSolverPass && mLabGiSolverPass->IsEnabled(fc))) ? 1 : 0;
        const uint64_t trBytes = (mLabTransportPass ? mLabTransportPass->BufferBytes() : 0ull) +
                                 (mLabGiSolverPass ? mLabGiSolverPass->BufferBytes() : 0ull);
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
        MNR_LOG_INFO("MNR_PERF scene=%s res=%ux%u->%ux%u giActive=%d giGrid=%ux%u(%s) giBackend=[%s] giHwNpu=%d npuMs=%.2f gtao=%s labTransport=%s labTransportActive=%d labTransportBytes=%llu fps=%.1f cpu=%.2fms gpu=%.2fms gpuSpan=%.2fms gpuSampleFrame=%llu%s%s",
                     mScene.GetName().c_str(),
                     mTargets.renderExtent.width, mTargets.renderExtent.height,
                     mTargets.displayExtent.width, mTargets.displayExtent.height,
                     giActive ? 1 : 0,
                     giActive ? giSt.gridWidth : 0u, giActive ? giSt.gridHeight : 0u,
                     mSettings.giUseInt8Lightmap ? "INT8" : "FP16",
                     giBackendStr.c_str(), (giActive && giSt.usingHardwareNpu) ? 1 : 0,
                     giActive ? giSt.avgInferMs : 0.0f,
                     mSettings.gtaoHalfRes ? "half" : "full",
                     trModeStr, trActive, static_cast<unsigned long long>(trBytes),
                     mTimer.GetFps(), mTimer.GetAvgFrameMs(), prof.GetTotalGpuMs(),
                     prof.GetLastFrameGpuSpanMs(),
                     static_cast<unsigned long long>(prof.GetLastResolvedFrameNumber()),
                     passSummary.c_str(), texSummary.c_str());
    }
#endif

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
    return DatasetDumper::DumpFrameBundle(*mDevice, mTargets, mCamera, mSettings, mFrameNumber, outputDir);
}

bool RendererApp::SaveScreenshot(const std::string& pngPath) {
    return DatasetDumper::SaveScreenshotPng(*mDevice, mTargets, mSettings, pngPath);
}

bool RendererApp::FinalizeLabCapture() {
    if (mLabDumpDir.empty()) return true;
    if (mLabCaptureFailed || !mHasLabFrozenMeta || !mLabDirectPass) {
        MNR_LOG_ERROR("FinalizeLabCapture: previous capture failed or no Lab frame rendered.");
        return false;
    }
    // Manual Section 6.4: when --lab-capture is omitted, export full images for the final rendered frame
    if (mLabCaptureFrameSet.empty()) {
        LabCapturedFrameEntry finalEntry{};
        if (!LabCapture::CaptureFrame(*mDevice, mTargets, *mLabDirectPass, mLastLabFrozenMeta,
                                      mLabDumpDir, true, &finalEntry)) {
            mLabCaptureFailed = true;
            return false;
        }
        if (!mLabCapturedEntries.empty() &&
            mLabCapturedEntries.back().logicalFrame == finalEntry.logicalFrame) {
            mLabCapturedEntries.back() = std::move(finalEntry);
        } else {
            mLabCapturedEntries.push_back(std::move(finalEntry));
        }
    }
    if (!mLabCaptureFrameSet.empty()) {
        std::unordered_set<uint32_t> capturedImageFrames;
        for (const auto& e : mLabCapturedEntries) {
            if (e.hasImages) capturedImageFrames.insert(e.logicalFrame);
        }
        for (uint32_t reqFrame : mLabCaptureFrameSet) {
            if (capturedImageFrames.count(reqFrame) == 0) {
                MNR_LOG_ERROR("FinalizeLabCapture: requested --lab-capture frame %u was never rendered/captured!", reqFrame);
                mLabCaptureFailed = true;
                return false;
            }
        }
    }
    if (mLabTransportPass && mLabTransportReadback) {
        const std::string transportPath = FileSystem::JoinPath(mLabDumpDir, "transport.bin");
        if (!mLabTransportPass->Dump(*mDevice, mLabTransportPass->GetLastWrittenSlot(), transportPath)) {
            MNR_LOG_ERROR("FinalizeLabCapture: LabTransportPass::Dump failed -> %s", transportPath.c_str());
            mLabCaptureFailed = true;
            return false;
        }
    }
    if (!LabCapture::WriteManifest(mLabDumpDir, mLastLabFrozenMeta, mLabCapturedEntries, mLabCliSummary)) {
        mLabCaptureFailed = true;
        return false;
    }
    MNR_LOG_INFO("Finalized DynamicGI_Lab run (%zu frames) -> %s", mLabCapturedEntries.size(), mLabDumpDir.c_str());
    return true;
}

bool RendererApp::FinalizeLabGnnDump() {
    if (mLabGnnDumpPath.empty()) return true;
    if (!mDevice || !mLabGiSolverPass || mRenderFailed) {
        MNR_LOG_ERROR("FinalizeLabGnnDump: invalid renderer or LabGiSolverPass state.");
        return false;
    }
    return mLabGiSolverPass->DumpParity(*mDevice, mLabGiSolverPass->GetLastWrittenSlot(), mLabGnnDumpPath);
}

bool RendererApp::FlushLabPerfCsv() {
    if (mPerfRecorder.SampleCount() == 0) {
        const uint64_t trBytes = (mLabTransportPass ? mLabTransportPass->BufferBytes() : 0ull) +
                                 (mLabGiSolverPass ? mLabGiSolverPass->BufferBytes() : 0ull);
        mPerfRecorder.SetMetadata(mTargets.renderExtent, mTargets.displayExtent, trBytes);
    }
    return mPerfRecorder.Flush();
}

void RendererApp::Shutdown() {
    if (!mInitialized) return;
    if (mPerfRecorder.IsEnabled() && !mPerfRecorder.IsFlushed() && mPerfRecorder.SampleCount() > 0) {
        mPerfRecorder.Flush();
    }
    mNeuralScheduler.Shutdown();
    if (mDevice) mDevice->WaitIdle();
    mUi.Shutdown(*mDevice);
    mGraph.DestroyAll(*mDevice);
    mModules.ShutdownAll(*mDevice);
    mLabTransportPass = nullptr;
    mLabGiSolverPass = nullptr;
    mScene.Destroy(*mDevice);
    mNeuralRuntime.Shutdown();
    mWeights.Destroy(*mDevice);
    DestroyRenderTargets();

    mDevice->DestroySampler(mTargets.linearSampler);
    mDevice->DestroySampler(mTargets.nearestSampler);
    mDevice->DestroySampler(mTargets.repeatSampler);
    mDevice->DestroySampler(mTargets.shadowSampler);

    mDevice->Shutdown();
    mDevice.reset();
    mInitialized = false;
}

} // namespace mnr
