#include "passes/IblPass.h"
#include "core/Log.h"
#include "render_graph/RenderGraph.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>

namespace mnr {

bool IblPass::BakeBrdfLutOnce(rhi::IRhiDevice& device) {
    rhi::BindGroupLayoutHandle lutLayout = device.CreateBindGroupLayout({
        {{0, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute}},
        "IblBrdfLutLayout"
    });
    rhi::BindGroupHandle lutGroup = device.CreateBindGroup({
        lutLayout, {rhi::BindGroupEntry::StorageTex(0, mBrdfLut)}, "IblBrdfLutGroup"
    });
    rhi::PipelineHandle pipe = device.CreateComputePipeline({
        "ibl_brdf_lut.comp", {lutLayout}, 0, "IblBrdfLutPipe"
    });

    bool ok = false;
    if (lutLayout.IsValid() && lutGroup.IsValid() && pipe.IsValid()) {
        ok = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
            cmd.TransitionTexture(mBrdfLut, rhi::ResourceState::StorageReadWrite);
            cmd.BindComputePipeline(pipe);
            cmd.BindGroup(0, lutGroup);
            cmd.Dispatch((kBrdfLutSize + 7) / 8, (kBrdfLutSize + 7) / 8, 1);
            cmd.TransitionTexture(mBrdfLut, rhi::ResourceState::ShaderRead);
        });
    }

    device.DestroyPipeline(pipe);
    device.DestroyBindGroup(lutGroup);
    device.DestroyBindGroupLayout(lutLayout);
    return ok;
}

bool IblPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    const rhi::TextureUsage iblUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    mBrdfLut = device.CreateTexture({
        kBrdfLutSize, kBrdfLutSize, 1, 1, rhi::TextureType::Tex2D,
        rhi::Format::R16G16_Float, iblUsage, "IBL_BrdfLut_RG16F"
    });
    mEnvCube = device.CreateTexture({
        kEnvSize, kEnvSize, 1, 6, rhi::TextureType::TexCube,
        rhi::Format::R16G16B16A16_Float, iblUsage, "IBL_EnvCube"
    });
    mPrefilteredCube = device.CreateTexture({
        kEnvSize, kEnvSize, kPrefilterMips, 6, rhi::TextureType::TexCube,
        rhi::Format::R16G16B16A16_Float, iblUsage, "IBL_PrefilteredCube"
    });

    mEnvArrayView = device.CreateTextureView({
        mEnvCube, rhi::TextureType::Tex2DArray, rhi::Format::Undefined, rhi::TextureUsage::None,
        0, 1, 0, 6, "IBL_EnvArrayView"
    });
    for (uint32_t m = 0; m < kPrefilterMips; ++m) {
        mPrefilterMipViews[m] = device.CreateTextureView({
            mPrefilteredCube, rhi::TextureType::Tex2DArray, rhi::Format::Undefined, rhi::TextureUsage::None,
            m, 1, 0, 6, "IBL_PrefilterMipView"
        });
    }

    if (!mBrdfLut.IsValid() || !mEnvCube.IsValid() || !mPrefilteredCube.IsValid() || !BakeBrdfLutOnce(device)) {
        return false;
    }

    // 1. Env gen layout: UBO(0), EnvCube2DArrayW(1)
    mGenLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer,  1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
        },
        "IblGenLayout"
    });

    // 2. Prefilter layout: EnvCube(0), PrefilteredMip2DArrayW(1), LinearSampler(2)
    mPrefilterLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute, rhi::TextureType::TexCube},
            {1, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {2, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute},
        },
        "IblPrefilterLayout"
    });

    // 3. Runtime Specular IBL Apply layout:
    //    UBO(0), Depth(1), NormalRough(2), Albedo(3), AoBuffer(4), IndirectGi(5), PrefilteredCube(6), BrdfLut(7), SceneColorRW(8), LinearSampler(9)
    {
        rhi::BindGroupLayoutDesc d{};
        d.debugName = "IblApplyLayout";
        d.entries.push_back({0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Compute});
        for (uint32_t i = 1; i <= 7; ++i) {
            const rhi::TextureType tt = (i == 6) ? rhi::TextureType::TexCube : rhi::TextureType::Tex2D;
            d.entries.push_back({i, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute, tt});
        }
        d.entries.push_back({8, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute});
        d.entries.push_back({9, rhi::BindingType::Sampler, 1, rhi::ShaderStage::Compute});
        mApplyLayout = device.CreateBindGroupLayout(d);
    }

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        mGenUbos[f] = device.CreateBuffer({
            sizeof(IblGenUboGpu), rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "IblGenUBO"
        });
        using E = rhi::BindGroupEntry;
        mGenGroups[f] = device.CreateBindGroup({
            mGenLayout,
            {E::Uniform(0, mGenUbos[f], sizeof(IblGenUboGpu)), E::StorageTexView(1, mEnvArrayView)},
            "IblGenGroup"
        });
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            mApplyUbos[f][v] = device.CreateBuffer({
                sizeof(IblApplyUboGpu), rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true,
                v == 0 ? "IblApplyUBO_Main" : "IblApplyUBO_Ref"
            });
            mApplyGroups[f][v] = device.CreateBindGroup({mApplyLayout, {}, "IblApplyGroup"});
        }
    }

    for (uint32_t m = 0; m < kPrefilterMips; ++m) {
        using E = rhi::BindGroupEntry;
        mPrefilterGroups[m] = device.CreateBindGroup({
            mPrefilterLayout,
            {E::Texture(0, mEnvCube), E::StorageTexView(1, mPrefilterMipViews[m]), E::Sampler(2, targets.linearSampler)},
            "IblPrefilterGroup"
        });
    }

    mGenPipeline = device.CreateComputePipeline({"ibl_env_gen.comp", {mGenLayout}, 0, "IblGenPipe"});
    mPrefilterPipeline = device.CreateComputePipeline({
        "ibl_prefilter.comp", {mPrefilterLayout}, static_cast<uint32_t>(sizeof(PrefilterPushGpu)), "IblPrefilterPipe"
    });
    mApplyPipeline = device.CreateComputePipeline({"ibl_specular.comp", {mApplyLayout}, 0, "IblApplyPipe"});
    if (!mGenPipeline.IsValid() || !mPrefilterPipeline.IsValid() || !mApplyPipeline.IsValid()) {
        return false;
    }

    UpdateApplyDescriptors(device, targets);
    MNR_LOG_INFO("IblPass initialized (BRDF LUT %ux%u RG16F + Prefiltered Cubemap %ux%ux6x%u mips)",
                 kBrdfLutSize, kBrdfLutSize, kEnvSize, kEnvSize, kPrefilterMips);
    return true;
}

void IblPass::UpdateApplyDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    const rhi::TextureHandle giFallback = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            device.UpdateBindGroup(mApplyGroups[f][v], {
                E::Uniform(0, mApplyUbos[f][v], sizeof(IblApplyUboGpu)),
                E::Texture(1, targets.depth),
                E::Texture(2, targets.normalRoughness),
                E::Texture(3, targets.albedo),
                E::Texture(4, targets.aoBuffer),
                E::Texture(5, giFallback),
                E::Texture(6, mPrefilteredCube),
                E::Texture(7, mBrdfLut),
                E::StorageTex(8, targets.sceneColor),
                E::Sampler(9, targets.linearSampler),
            });
            mBoundIndirectGi[f][v] = giFallback;
        }
    }
}

void IblPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateApplyDescriptors(device, targets);
}

void IblPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    const bool enabled = (fc.settings == nullptr) || fc.settings->enableIbl;
    if (!enabled) return;
    if (b.HasResource("IndirectGI")) {
        b.Read("IndirectGI", rhi::ResourceState::ShaderRead);
    }
}

void IblPass::RebuildProbeIfDirty(FrameContext& fc, int lightingProfile, const glm::vec3& probeCenter) {
    const auto& targets = *fc.targets;
    const bool dirty = !mProbeInitialized ||
                       lightingProfile != mBakedProfile ||
                       glm::length(targets.lightDir - mBakedSunDir) > 1e-3f ||
                       glm::length(targets.sunRadiance - mBakedSunRad) > 2e-3f ||
                       glm::length(targets.skyRadiance - mBakedSkyRad) > 2e-3f;
    if (!dirty) return;

    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;
    IblGenUboGpu genUbo{};
    genUbo.sunDirIntensity = glm::vec4(targets.lightDir, static_cast<float>(lightingProfile));
    genUbo.sunColorAndHour = glm::vec4(targets.sunRadiance, targets.effectiveTodHour);
    genUbo.skyColorAndTod = glm::vec4(targets.skyRadiance, (fc.settings && fc.settings->enableTod) ? 1.0f : 0.0f);
    genUbo.probeCenterPad = glm::vec4(probeCenter, static_cast<float>(kEnvSize));
    fc.device->UpdateBuffer(mGenUbos[fi], &genUbo, sizeof(genUbo));

    // Stage A: Generate base 128x128x6 environment cubemap
    fc.cmd->TransitionTexture(mEnvCube, rhi::ResourceState::StorageReadWrite);
    fc.cmd->BindComputePipeline(mGenPipeline);
    fc.cmd->BindGroup(0, mGenGroups[fi]);
    fc.cmd->Dispatch((kEnvSize + 7) / 8, (kEnvSize + 7) / 8, 6);

    // Stage B: GGX prefilter all 6 mip levels into mPrefilteredCube
    fc.cmd->TransitionTexture(mEnvCube, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(mPrefilteredCube, rhi::ResourceState::StorageReadWrite);

    fc.cmd->BindComputePipeline(mPrefilterPipeline);
    for (uint32_t m = 0; m < kPrefilterMips; ++m) {
        const uint32_t mipSize = std::max(1u, kEnvSize >> m);
        const float roughness = static_cast<float>(m) / static_cast<float>(kPrefilterMips - 1);
        const float samples = (m == 0) ? 1.0f : ((m <= 2) ? 32.0f : 64.0f);
        PrefilterPushGpu pc{{static_cast<float>(mipSize), roughness, samples, 0.0f}};
        fc.cmd->BindGroup(0, mPrefilterGroups[m]);
        fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(pc), &pc);
        fc.cmd->Dispatch((mipSize + 7) / 8, (mipSize + 7) / 8, 6);
    }

    fc.cmd->TransitionTexture(mPrefilteredCube, rhi::ResourceState::ShaderRead);

    mProbeInitialized = true;
    mBakedProfile = lightingProfile;
    mBakedSunDir = targets.lightDir;
    mBakedSunRad = targets.sunRadiance;
    mBakedSkyRad = targets.skyRadiance;
}

void IblPass::Execute(FrameContext& fc) {
    if (fc.settings && fc.settings->debugView == DebugViewMode::CompressionError) {
        return; // Preserve pure sRGB compression error heatmap written by GBufferPbrPass
    }
    auto& targets = *fc.targets;
    const bool enabled = (fc.settings == nullptr) || fc.settings->enableIbl;
    const bool debugIsolate = fc.settings && (fc.settings->debugView == DebugViewMode::SpecularIbl);

    if (!enabled) {
        if (debugIsolate) {
            fc.cmd->ClearColorTexture(targets.sceneColor, {0.0f, 0.0f, 0.0f, 0.0f});
            fc.cmd->TransitionTexture(targets.sceneColor, rhi::ResourceState::ShaderRead);
        }
        return;
    }

    const int lightingProfile = fc.scene ? static_cast<int>(std::round(fc.scene->GetLightingProfile())) : 0;
    glm::vec3 boxMin{-10.0f}, boxMax{10.0f}, probeCenter{0.0f, 2.0f, 0.0f};
    bool useBoxParallax = false;
    if (lightingProfile == 1) {
        boxMin = {-2.75f, 0.0f, -2.75f};
        boxMax = { 2.75f, 5.0f,  2.75f};
        probeCenter = {0.0f, 2.5f, 0.0f};
        useBoxParallax = true;
    } else if (lightingProfile == 2) {
        boxMin = {-8.75f, 0.0f, -5.4f};
        boxMax = { 8.75f, 8.4f,  5.4f};
        probeCenter = {0.0f, 2.6f, 0.0f};
        useBoxParallax = true;
    }

    RebuildProbeIfDirty(fc, lightingProfile, probeCenter);

    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;
    const uint32_t vi = (fc.viewRole == RenderViewRole::TexCompareRef) ? 1u : 0u;
    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;
    const glm::mat4 vp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    const glm::vec3 camPos = fc.camera ? fc.camera->GetPosition() : glm::vec3(0.0f, 2.0f, 6.0f);
    const bool neuralGiActive = fc.HasFlag("IndirectGI.Active") && (fc.viewRole == RenderViewRole::Main);
    rhi::TextureHandle desiredGiTex = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
    if (neuralGiActive && fc.blackboard) {
        const rhi::TextureHandle giTex = fc.blackboard->GetTexture("IndirectGI");
        if (giTex.IsValid()) desiredGiTex = giTex;
    }
    if (mBoundIndirectGi[fi][vi] != desiredGiTex && desiredGiTex.IsValid()) {
        fc.device->UpdateBindGroup(mApplyGroups[fi][vi], {
            rhi::BindGroupEntry::Texture(5, desiredGiTex),
        });
        mBoundIndirectGi[fi][vi] = desiredGiTex;
    }

    IblApplyUboGpu ubo{};
    ubo.invViewProj = glm::inverse(vp);
    ubo.cameraPosAndIntensity = glm::vec4(camPos, fc.settings ? fc.settings->iblIntensity : 1.0f);
    ubo.renderSizeInvSize = {
        static_cast<float>(rw), static_cast<float>(rh),
        1.0f / static_cast<float>(std::max(rw, 1u)),
        1.0f / static_cast<float>(std::max(rh, 1u))
    };
    ubo.probeBoxMin = glm::vec4(boxMin, useBoxParallax ? 1.0f : 0.0f);
    ubo.probeBoxMax = glm::vec4(boxMax, static_cast<float>(kPrefilterMips - 1));
    ubo.probeCenterPad = glm::vec4(probeCenter, 0.0f);
    ubo.flagsVec = {
        neuralGiActive ? 1.0f : 0.0f,
        (lightingProfile == 2) ? 1.0f : 0.0f,
        debugIsolate ? 1.0f : 0.0f,
        0.0f
    };
    fc.device->UpdateBuffer(mApplyUbos[fi][vi], &ubo, sizeof(ubo));

    fc.cmd->TransitionTexture(targets.sceneColor, rhi::ResourceState::StorageReadWrite);
    fc.cmd->BindComputePipeline(mApplyPipeline);
    fc.cmd->BindGroup(0, mApplyGroups[fi][vi]);
    fc.cmd->Dispatch((rw + 7) / 8, (rh + 7) / 8, 1);
    fc.cmd->TransitionTexture(targets.sceneColor, rhi::ResourceState::ShaderRead);
}

void IblPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mGenPipeline);
    device.DestroyPipeline(mPrefilterPipeline);
    device.DestroyPipeline(mApplyPipeline);
    for (auto& g : mGenGroups) device.DestroyBindGroup(g);
    for (auto& g : mPrefilterGroups) device.DestroyBindGroup(g);
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            device.DestroyBindGroup(mApplyGroups[f][v]);
            device.DestroyBuffer(mApplyUbos[f][v]);
            mBoundIndirectGi[f][v] = {};
        }
    }
    device.DestroyBindGroupLayout(mGenLayout);
    device.DestroyBindGroupLayout(mPrefilterLayout);
    device.DestroyBindGroupLayout(mApplyLayout);
    device.DestroyTextureView(mEnvArrayView);
    for (auto& v : mPrefilterMipViews) device.DestroyTextureView(v);
    for (auto& u : mGenUbos) device.DestroyBuffer(u);
    device.DestroyTexture(mBrdfLut);
    device.DestroyTexture(mEnvCube);
    device.DestroyTexture(mPrefilteredCube);
    mProbeInitialized = false;
}

} // namespace mnr
