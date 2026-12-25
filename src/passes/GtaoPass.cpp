#include "passes/GtaoPass.h"
#include "passes/NeuralGiPass.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>

namespace mnr {

void GtaoPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkDevice dev = ctx.GetDevice();

    // Stage 1 (gtao.comp): UBO(0), Depth(1), NormalRoughness(2), RawAoOut(3), SceneColorEmissive(4)
    {
        VkDescriptorSetLayoutBinding b[5]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mGtaoDescLayout));
    }

    // Stage 2 (gtao_denoise.comp): UBO(0), RawAo(1), Depth(2), NormalRoughness(3), Albedo(4), AoOut(5), SceneColorRW(6), AoHistory(7), MotionVectors(8)
    {
        VkDescriptorSetLayoutBinding b[9]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 9, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mDenoiseDescLayout));
    }

    VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFramesInFlight * 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * 9},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxFramesInFlight * 3}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kMaxFramesInFlight * 2;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout gtaoLayouts[kMaxFramesInFlight] = {mGtaoDescLayout, mGtaoDescLayout};
    VkDescriptorSetLayout denLayouts[kMaxFramesInFlight] = {mDenoiseDescLayout, mDenoiseDescLayout};
    VkDescriptorSetAllocateInfo ai1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, kMaxFramesInFlight, gtaoLayouts};
    VkDescriptorSetAllocateInfo ai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, kMaxFramesInFlight, denLayouts};
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &ai1, mGtaoSets));
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &ai2, mDenoiseSets));

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        mUbos[f] = rhi::CreateBuffer(ctx, sizeof(GtaoUboGpu),
                                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                     VMA_MEMORY_USAGE_CPU_TO_GPU, true, "GtaoUBO");
    }

    mGtaoPipeLayout = rhi::CreatePipelineLayout(ctx, {mGtaoDescLayout}, {});
    mDenoisePipeLayout = rhi::CreatePipelineLayout(ctx, {mDenoiseDescLayout}, {});
    mGtaoPipeline = rhi::CreateComputePipeline(ctx, "shaders/gtao.comp.spv", mGtaoPipeLayout);
    mDenoisePipeline = rhi::CreateComputePipeline(ctx, "shaders/gtao_denoise.comp.spv", mDenoisePipeLayout);

    UpdateDescriptors(ctx, targets);
}

void GtaoPass::UpdateDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    VkDevice dev = ctx.GetDevice();
    VkDescriptorImageInfo depthInfo{targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo normInfo{targets.nearestSampler, targets.normalRoughness.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo albInfo{targets.nearestSampler, targets.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo sceneColorSample{targets.nearestSampler, targets.sceneColor.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo rawAoSample{targets.nearestSampler, targets.aoRaw.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo histAoSample{targets.linearSampler, targets.aoHistory.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo motionInfo{targets.nearestSampler, targets.motionVectors.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo rawAoStore{VK_NULL_HANDLE, targets.aoRaw.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo aoStore{VK_NULL_HANDLE, targets.aoBuffer.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo sceneColorRw{VK_NULL_HANDLE, targets.sceneColor.view, VK_IMAGE_LAYOUT_GENERAL};

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        VkDescriptorBufferInfo uboInfo{mUbos[f].handle, 0, sizeof(GtaoUboGpu)};
        VkWriteDescriptorSet w[14]{};
        // Stage 1: gtao.comp
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGtaoSets[f], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGtaoSets[f], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGtaoSets[f], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGtaoSets[f], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rawAoStore, nullptr, nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGtaoSets[f], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sceneColorSample, nullptr, nullptr};
        // Stage 2: gtao_denoise.comp
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &rawAoSample, nullptr, nullptr};
        w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo, nullptr, nullptr};
        w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &aoStore, nullptr, nullptr};
        w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sceneColorRw, nullptr, nullptr};
        w[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &histAoSample, nullptr, nullptr};
        w[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDenoiseSets[f], 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &motionInfo, nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 14, w, 0, nullptr);
    }
}

void GtaoPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    mPrevJitterUv = {0.0f, 0.0f};
    UpdateDescriptors(ctx, targets);
}

void GtaoPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const bool enabled = (fc.settings == nullptr) || fc.settings->enableGtao;

    if (!enabled) {
        targets.aoHistoryValid = false;
        // Fast clear aoBuffer = 1.0 (white / no occlusion) so NeuralGiPass & DebugView always read valid AO
        rhi::TransitionImage(fc.cmd, targets.aoBuffer, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkClearColorValue white{{1.0f, 1.0f, 1.0f, 1.0f}};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(fc.cmd, targets.aoBuffer.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1, &range);
        rhi::TransitionImage(fc.cmd, targets.aoBuffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
        return;
    }

    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;
    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;

    const glm::mat4 view = fc.camera ? fc.camera->GetView() : glm::mat4(1.0f);
    const glm::mat4 proj = fc.camera ? fc.camera->GetProjJittered() : glm::mat4(1.0f);
    const float projScaleY = std::abs(proj[1][1]) * 0.5f * static_cast<float>(rh);
    const glm::vec2 currJitterUv = fc.camera ? fc.camera->GetJitterUv() : glm::vec2(0.0f);
    const bool histValid = targets.aoHistoryValid;
    const glm::vec2 jitterDelta = histValid ? (currJitterUv - mPrevJitterUv) : glm::vec2(0.0f);

    // When NeuralGiPass runs on Cornell/Sponza, NeuralGiPass applies physically exact Multi-Bounce AO
    // exclusively to Indirect GI (zero darkening of direct sunlight!). On Studio/AnalyticAmbient scenes,
    // gtao_denoise applies a gentle crevice modulation directly to sceneColor.
    const bool neuralGiActive = fc.settings && fc.scene &&
                                (fc.settings->giMode == GiMode::NeuralGi) &&
                                NeuralGiPass::SceneHasGiModel(fc.scene->GetPreset());

    const bool halfRes = fc.settings && fc.settings->gtaoHalfRes;
    const uint32_t rawW = halfRes ? std::max(1u, (rw + 1u) / 2u) : rw;
    const uint32_t rawH = halfRes ? std::max(1u, (rh + 1u) / 2u) : rh;

    // Fast 3-ALU Reversed-Z Vulkan unproject (eliminates mat4*vec4 inside the 16-tap GTAO loop!):
    //   depth = -p[2][2] + p[3][2] / z   => z  = p[3][2] / (depth + p[2][2])
    //   ndc.x =  p[0][0] * (vx/z) - p[2][0] => vx = ((uv.x*2 - 1) + p[2][0]) / p[0][0] * z
    GtaoUboGpu ubo{};
    ubo.view = view;
    ubo.projUnproj = {
        2.0f / proj[0][0],
        2.0f / proj[1][1],
        (-1.0f + proj[2][0]) / proj[0][0],
        (-1.0f + proj[2][1]) / proj[1][1]
    };
    ubo.depthUnproj = {proj[3][2], proj[2][2], jitterDelta.x, jitterDelta.y};
    ubo.renderSizeInvSize = {
        static_cast<float>(rw), static_cast<float>(rh),
        1.0f / static_cast<float>(std::max(rw, 1u)),
        1.0f / static_cast<float>(std::max(rh, 1u))
    };
    ubo.params = {
        fc.settings ? fc.settings->gtaoRadius : 0.55f,
        fc.settings ? fc.settings->gtaoIntensity : 1.15f,
        projScaleY,
        0.0f
    };
    ubo.flags = {neuralGiActive ? 0.0f : 1.0f, histValid ? 1.0f : 0.0f, halfRes ? 1.0f : 0.0f, 0.0f};
    ubo.aoRawSizeInvSize = {
        static_cast<float>(rawW), static_cast<float>(rawH),
        1.0f / static_cast<float>(rawW),
        1.0f / static_cast<float>(rawH)
    };
    rhi::UpdateBuffer(*fc.ctx, mUbos[fi], &ubo, sizeof(ubo));

    // Stage 1: Horizon-based GTAO -> targets.aoRaw (full-res or mobile 1/4-pixel half-res!)
    rhi::TransitionImage(fc.cmd, targets.aoRaw, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mGtaoPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mGtaoPipeLayout, 0, 1, &mGtaoSets[fi], 0, nullptr);
    vkCmdDispatch(fc.cmd, (rawW + 7) / 8, (rawH + 7) / 8, 1);

    // Stage 2: Edge-aware 5x5 bilateral + temporal reprojection denoise -> targets.aoBuffer
    rhi::TransitionImage(fc.cmd, targets.aoRaw, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, targets.aoHistory, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, targets.aoBuffer, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    // gtao_denoise.comp statically binds uSceneColor as STORAGE_IMAGE (GENERAL); transition
    // unconditionally to satisfy Vulkan 1.1 VUID-vkCmdDispatch-None-09600 on all mobile drivers.
    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mDenoisePipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mDenoisePipeLayout, 0, 1, &mDenoiseSets[fi], 0, nullptr);
    vkCmdDispatch(fc.cmd, (rw + 7) / 8, (rh + 7) / 8, 1);

    // Persist denoised AO into 1-byte/px aoHistory for next frame's zero-flicker temporal reprojection
    rhi::TransitionImage(fc.cmd, targets.aoBuffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    rhi::TransitionImage(fc.cmd, targets.aoHistory, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy copyRegion{};
    copyRegion.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copyRegion.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copyRegion.extent = {rw, rh, 1};
    vkCmdCopyImage(fc.cmd, targets.aoBuffer.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   targets.aoHistory.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copyRegion);

    rhi::TransitionImage(fc.cmd, targets.aoHistory, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, targets.aoBuffer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);

    mPrevJitterUv = currJitterUv;
    targets.aoHistoryValid = true;
}

void GtaoPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mGtaoPipeline) { vkDestroyPipeline(dev, mGtaoPipeline, nullptr); mGtaoPipeline = VK_NULL_HANDLE; }
    if (mDenoisePipeline) { vkDestroyPipeline(dev, mDenoisePipeline, nullptr); mDenoisePipeline = VK_NULL_HANDLE; }
    if (mGtaoPipeLayout) { vkDestroyPipelineLayout(dev, mGtaoPipeLayout, nullptr); mGtaoPipeLayout = VK_NULL_HANDLE; }
    if (mDenoisePipeLayout) { vkDestroyPipelineLayout(dev, mDenoisePipeLayout, nullptr); mDenoisePipeLayout = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mGtaoDescLayout) { vkDestroyDescriptorSetLayout(dev, mGtaoDescLayout, nullptr); mGtaoDescLayout = VK_NULL_HANDLE; }
    if (mDenoiseDescLayout) { vkDestroyDescriptorSetLayout(dev, mDenoiseDescLayout, nullptr); mDenoiseDescLayout = VK_NULL_HANDLE; }
    for (auto& u : mUbos) rhi::DestroyBuffer(ctx, u);
}

} // namespace mnr
