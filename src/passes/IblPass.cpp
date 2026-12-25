#include "passes/IblPass.h"
#include "passes/NeuralGiPass.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>

namespace mnr {

namespace {

VkImageView CreateCubeArrayMipView(VkDevice dev, VkImage img, VkFormat fmt, uint32_t mipLevel) {
    VkImageViewCreateInfo iv{};
    iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv.image = img;
    iv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    iv.format = fmt;
    iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mipLevel, 1, 0, 6};
    VkImageView view = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateImageView(dev, &iv, nullptr, &view));
    return view;
}

} // namespace

void IblPass::BakeBrdfLutOnce(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();

    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &b};
    VkDescriptorSetLayout lutLayout = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &lutLayout));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &ps};
    VkDescriptorPool lutPool = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &lutPool));

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, lutPool, 1, &lutLayout};
    VkDescriptorSet lutSet = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &lutSet));

    VkDescriptorImageInfo imgInfo{VK_NULL_HANDLE, mBrdfLut.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, lutSet, 0, 0, 1,
                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgInfo, nullptr, nullptr};
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);

    VkPipelineLayout pipeLayout = rhi::CreatePipelineLayout(ctx, {lutLayout}, {});
    VkPipeline pipe = rhi::CreateComputePipeline(ctx, "shaders/ibl_brdf_lut.comp.spv", pipeLayout);

    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        rhi::TransitionImage(cmd, mBrdfLut, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &lutSet, 0, nullptr);
        vkCmdDispatch(cmd, (kBrdfLutSize + 7) / 8, (kBrdfLutSize + 7) / 8, 1);
        rhi::TransitionImage(cmd, mBrdfLut, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
    });

    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
    vkDestroyDescriptorPool(dev, lutPool, nullptr);
    vkDestroyDescriptorSetLayout(dev, lutLayout, nullptr);
}

void IblPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkDevice dev = ctx.GetDevice();

    const VkImageUsageFlags iblUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    mBrdfLut = rhi::CreateImage2D(ctx, kBrdfLutSize, kBrdfLutSize, VK_FORMAT_R16G16_SFLOAT,
                                  iblUsage, VK_IMAGE_ASPECT_COLOR_BIT, "IBL_BrdfLut_RG16F");
    mEnvCube = rhi::CreateCubemap(ctx, kEnvSize, 1, VK_FORMAT_R16G16B16A16_SFLOAT, iblUsage, "IBL_EnvCube");
    mPrefilteredCube = rhi::CreateCubemap(ctx, kEnvSize, kPrefilterMips, VK_FORMAT_R16G16B16A16_SFLOAT,
                                          iblUsage, "IBL_PrefilteredCube");

    mEnvArrayView = CreateCubeArrayMipView(dev, mEnvCube.handle, mEnvCube.format, 0);
    for (uint32_t m = 0; m < kPrefilterMips; ++m) {
        mPrefilterMipViews[m] = CreateCubeArrayMipView(dev, mPrefilteredCube.handle, mPrefilteredCube.format, m);
    }

    BakeBrdfLutOnce(ctx);

    // 1. Env gen layout: UBO(0), EnvCube2DArrayW(1)
    {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mGenDescLayout));
    }

    // 2. Prefilter layout: EnvCubeSampler(0), PrefilteredMip2DArrayW(1)
    {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mPrefilterDescLayout));
    }

    // 3. Runtime Specular IBL Apply layout (1 UBO, 7 Samplers, 1 Storage Image -> Vulkan 1.1 compliant!):
    //    UBO(0), Depth(1), NormalRough(2), Albedo(3), AoBuffer(4), IndirectGi(5), PrefilteredCube(6), BrdfLut(7), SceneColorRW(8)
    {
        VkDescriptorSetLayoutBinding b[9]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 1; i <= 7; ++i) {
            b[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        b[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 9, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mApplyDescLayout));
    }

    VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFramesInFlight * 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kPrefilterMips + kMaxFramesInFlight * 7},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxFramesInFlight * 2 + kPrefilterMips}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kMaxFramesInFlight * 2 + kPrefilterMips;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout genLayouts[kMaxFramesInFlight] = {mGenDescLayout, mGenDescLayout};
    VkDescriptorSetLayout appLayouts[kMaxFramesInFlight] = {mApplyDescLayout, mApplyDescLayout};
    std::array<VkDescriptorSetLayout, kPrefilterMips> prefLayouts;
    prefLayouts.fill(mPrefilterDescLayout);

    VkDescriptorSetAllocateInfo aiGen{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, kMaxFramesInFlight, genLayouts};
    VkDescriptorSetAllocateInfo aiPref{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, kPrefilterMips, prefLayouts.data()};
    VkDescriptorSetAllocateInfo aiApp{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, kMaxFramesInFlight, appLayouts};
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &aiGen, mGenSets));
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &aiPref, mPrefilterSets.data()));
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &aiApp, mApplySets));

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        mGenUbos[f] = rhi::CreateBuffer(ctx, sizeof(IblGenUboGpu),
                                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                        VMA_MEMORY_USAGE_CPU_TO_GPU, true, "IblGenUBO");
        mApplyUbos[f] = rhi::CreateBuffer(ctx, sizeof(IblApplyUboGpu),
                                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                          VMA_MEMORY_USAGE_CPU_TO_GPU, true, "IblApplyUBO");
    }

    // Bind static precompute descriptors (Gen & Prefilter)
    VkDescriptorImageInfo envArrayWrite{VK_NULL_HANDLE, mEnvArrayView, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo envCubeRead{targets.linearSampler, mEnvCube.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        VkDescriptorBufferInfo bi{mGenUbos[f].handle, 0, sizeof(IblGenUboGpu)};
        VkWriteDescriptorSet w[2]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGenSets[f], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bi, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGenSets[f], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &envArrayWrite, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
    }
    for (uint32_t m = 0; m < kPrefilterMips; ++m) {
        VkDescriptorImageInfo mipWrite{VK_NULL_HANDLE, mPrefilterMipViews[m], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPrefilterSets[m], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envCubeRead, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPrefilterSets[m], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mipWrite, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 2, w, 0, nullptr);
    }

    VkPushConstantRange prefPcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PrefilterPushGpu)};
    mGenPipeLayout = rhi::CreatePipelineLayout(ctx, {mGenDescLayout}, {});
    mPrefilterPipeLayout = rhi::CreatePipelineLayout(ctx, {mPrefilterDescLayout}, {prefPcr});
    mApplyPipeLayout = rhi::CreatePipelineLayout(ctx, {mApplyDescLayout}, {});

    mGenPipeline = rhi::CreateComputePipeline(ctx, "shaders/ibl_env_gen.comp.spv", mGenPipeLayout);
    mPrefilterPipeline = rhi::CreateComputePipeline(ctx, "shaders/ibl_prefilter.comp.spv", mPrefilterPipeLayout);
    mApplyPipeline = rhi::CreateComputePipeline(ctx, "shaders/ibl_specular.comp.spv", mApplyPipeLayout);

    UpdateApplyDescriptors(ctx, targets);
    MNR_LOG_INFO("IblPass initialized (BRDF LUT %ux%u RG16F + Prefiltered Cubemap %ux%ux6x%u mips)",
                 kBrdfLutSize, kBrdfLutSize, kEnvSize, kEnvSize, kPrefilterMips);
}

void IblPass::UpdateApplyDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    VkDevice dev = ctx.GetDevice();
    VkDescriptorImageInfo depthInfo{targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo normInfo{targets.nearestSampler, targets.normalRoughness.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo albInfo{targets.nearestSampler, targets.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo aoInfo{targets.nearestSampler, targets.aoBuffer.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo giInfo{targets.nearestSampler, targets.indirectGi.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo envInfo{targets.linearSampler, mPrefilteredCube.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo lutInfo{targets.linearSampler, mBrdfLut.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo scRw{VK_NULL_HANDLE, targets.sceneColor.view, VK_IMAGE_LAYOUT_GENERAL};

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        VkDescriptorBufferInfo uboInfo{mApplyUbos[f].handle, 0, sizeof(IblApplyUboGpu)};
        VkWriteDescriptorSet w[9]{};
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo, nullptr, nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &aoInfo, nullptr, nullptr};
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &giInfo, nullptr, nullptr};
        w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envInfo, nullptr, nullptr};
        w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lutInfo, nullptr, nullptr};
        w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[f], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &scRw, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 9, w, 0, nullptr);
    }
}

void IblPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    UpdateApplyDescriptors(ctx, targets);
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
    rhi::UpdateBuffer(*fc.ctx, mGenUbos[fi], &genUbo, sizeof(genUbo));

    // Stage A: Generate base 128x128x6 environment cubemap
    rhi::TransitionImage(fc.cmd, mEnvCube, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mGenPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mGenPipeLayout, 0, 1, &mGenSets[fi], 0, nullptr);
    vkCmdDispatch(fc.cmd, (kEnvSize + 7) / 8, (kEnvSize + 7) / 8, 6);

    // Stage B: GGX prefilter all 6 mip levels into mPrefilteredCube
    rhi::TransitionImage(fc.cmd, mEnvCube, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, mPrefilteredCube, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPrefilterPipeline);
    for (uint32_t m = 0; m < kPrefilterMips; ++m) {
        const uint32_t mipSize = std::max(1u, kEnvSize >> m);
        const float roughness = static_cast<float>(m) / static_cast<float>(kPrefilterMips - 1);
        const float samples = (m == 0) ? 1.0f : ((m <= 2) ? 32.0f : 64.0f);
        PrefilterPushGpu pc{{static_cast<float>(mipSize), roughness, samples, 0.0f}};
        vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPrefilterPipeLayout, 0, 1, &mPrefilterSets[m], 0, nullptr);
        vkCmdPushConstants(fc.cmd, mPrefilterPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(fc.cmd, (mipSize + 7) / 8, (mipSize + 7) / 8, 6);
    }

    rhi::TransitionImage(fc.cmd, mPrefilteredCube, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);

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
            rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            VkClearColorValue zero{{0.0f, 0.0f, 0.0f, 0.0f}};
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(fc.cmd, targets.sceneColor.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_ACCESS_SHADER_READ_BIT);
        }
        return;
    }

    const int lightingProfile = fc.scene ? static_cast<int>(std::round(fc.scene->GetLightingProfile())) : 0;
    glm::vec3 boxMin{-10.0f}, boxMax{10.0f}, probeCenter{0.0f, 2.0f, 0.0f};
    bool useBoxParallax = false;
    if (lightingProfile == 1) {
        // Cornell Box indoor reflection capture volume
        boxMin = {-2.75f, 0.0f, -2.75f};
        boxMax = { 2.75f, 5.0f,  2.75f};
        probeCenter = {0.0f, 2.5f, 0.0f};
        useBoxParallax = true;
    } else if (lightingProfile == 2) {
        // Sponza Atrium courtyard reflection capture volume (matches Scene.cpp inner walls +/-8.75)
        boxMin = {-8.75f, 0.0f, -5.4f};
        boxMax = { 8.75f, 8.4f,  5.4f};
        probeCenter = {0.0f, 2.6f, 0.0f};
        useBoxParallax = true;
    }

    RebuildProbeIfDirty(fc, lightingProfile, probeCenter);

    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;
    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;
    const glm::mat4 vp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    const glm::vec3 camPos = fc.camera ? fc.camera->GetPosition() : glm::vec3(0.0f, 2.0f, 6.0f);
    const bool neuralGiActive = fc.settings && fc.scene &&
                                (fc.settings->giMode == GiMode::NeuralGi) &&
                                NeuralGiPass::SceneHasGiModel(fc.scene->GetPreset());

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
        (lightingProfile == 2) ? 1.0f : 0.0f, // Multi-room Sponza corridor GI coupling
        debugIsolate ? 1.0f : 0.0f,
        0.0f
    };
    rhi::UpdateBuffer(*fc.ctx, mApplyUbos[fi], &ubo, sizeof(ubo));

    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mApplyPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mApplyPipeLayout, 0, 1, &mApplySets[fi], 0, nullptr);
    vkCmdDispatch(fc.cmd, (rw + 7) / 8, (rh + 7) / 8, 1);

    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
}

void IblPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mGenPipeline) { vkDestroyPipeline(dev, mGenPipeline, nullptr); mGenPipeline = VK_NULL_HANDLE; }
    if (mPrefilterPipeline) { vkDestroyPipeline(dev, mPrefilterPipeline, nullptr); mPrefilterPipeline = VK_NULL_HANDLE; }
    if (mApplyPipeline) { vkDestroyPipeline(dev, mApplyPipeline, nullptr); mApplyPipeline = VK_NULL_HANDLE; }
    if (mGenPipeLayout) { vkDestroyPipelineLayout(dev, mGenPipeLayout, nullptr); mGenPipeLayout = VK_NULL_HANDLE; }
    if (mPrefilterPipeLayout) { vkDestroyPipelineLayout(dev, mPrefilterPipeLayout, nullptr); mPrefilterPipeLayout = VK_NULL_HANDLE; }
    if (mApplyPipeLayout) { vkDestroyPipelineLayout(dev, mApplyPipeLayout, nullptr); mApplyPipeLayout = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mGenDescLayout) { vkDestroyDescriptorSetLayout(dev, mGenDescLayout, nullptr); mGenDescLayout = VK_NULL_HANDLE; }
    if (mPrefilterDescLayout) { vkDestroyDescriptorSetLayout(dev, mPrefilterDescLayout, nullptr); mPrefilterDescLayout = VK_NULL_HANDLE; }
    if (mApplyDescLayout) { vkDestroyDescriptorSetLayout(dev, mApplyDescLayout, nullptr); mApplyDescLayout = VK_NULL_HANDLE; }
    if (mEnvArrayView) { vkDestroyImageView(dev, mEnvArrayView, nullptr); mEnvArrayView = VK_NULL_HANDLE; }
    for (auto& v : mPrefilterMipViews) {
        if (v) { vkDestroyImageView(dev, v, nullptr); v = VK_NULL_HANDLE; }
    }
    for (auto& u : mGenUbos) rhi::DestroyBuffer(ctx, u);
    for (auto& u : mApplyUbos) rhi::DestroyBuffer(ctx, u);
    rhi::DestroyImage(ctx, mBrdfLut);
    rhi::DestroyImage(ctx, mEnvCube);
    rhi::DestroyImage(ctx, mPrefilteredCube);
    mProbeInitialized = false;
}

} // namespace mnr
