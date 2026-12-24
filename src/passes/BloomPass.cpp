#include "passes/BloomPass.h"
#include "rhi/VulkanPipeline.h"
#include "rhi/VulkanResources.h"

namespace mnr {

void BloomPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 2;
    dsl.pBindings = bindings;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &dsl, nullptr, &mDescLayout));

    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 6;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout layouts[6] = {mDescLayout, mDescLayout, mDescLayout, mDescLayout, mDescLayout, mDescLayout};
    VkDescriptorSet allSets[6]{};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = mDescPool;
    dsai.descriptorSetCount = 6;
    dsai.pSetLayouts = layouts;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &dsai, allSets));
    for (int i = 0; i < 4; ++i) mPrefilterSets[i] = allSets[i];
    mBlurSets[0] = allSets[4];
    mBlurSets[1] = allSets[5];

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PrefilterPush)};
    mPipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout}, {pcr});
    mPrefilterPipeline = rhi::CreateComputePipeline(ctx, "shaders/bloom_prefilter.comp.spv", mPipelineLayout);
    mBlurPipeline = rhi::CreateComputePipeline(ctx, "shaders/bloom_blur.comp.spv", mPipelineLayout);

    UpdateDescriptors(ctx, targets);
}

void BloomPass::UpdateDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    auto writePair = [&](VkDescriptorSet set, VkImageView srcView, VkImageView dstView) {
        VkDescriptorImageInfo src{targets.linearSampler, srcView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dst{VK_NULL_HANDLE, dstView, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[2]{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = set;
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[0].pImageInfo = &src;

        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = set;
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[1].pImageInfo = &dst;
        vkUpdateDescriptorSets(ctx.GetDevice(), 2, w, 0, nullptr);
    };

    writePair(mPrefilterSets[0], targets.neuralHistory[0].view, targets.bloomPing.view);
    writePair(mPrefilterSets[1], targets.neuralHistory[1].view, targets.bloomPing.view);
    writePair(mPrefilterSets[2], targets.neuralOutput.view,     targets.bloomPing.view);
    writePair(mPrefilterSets[3], targets.sceneColor.view,       targets.bloomPing.view);

    writePair(mBlurSets[0], targets.bloomPing.view, targets.bloomPong.view);
    writePair(mBlurSets[1], targets.bloomPong.view, targets.bloomPing.view);
}

void BloomPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    UpdateDescriptors(ctx, targets);
}

void BloomPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const uint32_t bw = targets.bloomExtent.width;
    const uint32_t bh = targets.bloomExtent.height;
    const uint32_t gx = (bw + 7) / 8;
    const uint32_t gy = (bh + 7) / 8;

    // Pick whichever HDR target holds the latest resolved color
    uint32_t srcSet = 3; // sceneColor
    if (fc.settings->neuralMode == NeuralMode::TemporalUpscale || fc.settings->enableTaa) {
        srcSet = targets.historyIndex; // history[historyIndex] just written by NSS or TAA
    } else if (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) {
        srcSet = 2; // neuralOutput
    }

    // 1. Prefilter -> bloomPing
    rhi::TransitionImage(fc.cmd, targets.bloomPing, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPrefilterPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipelineLayout, 0, 1, &mPrefilterSets[srcSet], 0, nullptr);

    PrefilterPush ppc{};
    ppc.bloomSizeInvSize = {static_cast<float>(bw), static_cast<float>(bh),
                            1.0f / static_cast<float>(bw), 1.0f / static_cast<float>(bh)};
    ppc.params = {fc.settings->bloomThreshold, 0.45f, 12.0f, 0.0f};
    vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ppc), &ppc);
    vkCmdDispatch(fc.cmd, gx, gy, 1);

    // 2. Horizontal Blur: bloomPing -> bloomPong
    rhi::TransitionImage(fc.cmd, targets.bloomPing, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, targets.bloomPong, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mBlurPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipelineLayout, 0, 1, &mBlurSets[0], 0, nullptr);

    BlurPush bpc{};
    bpc.bloomSizeInvSize = ppc.bloomSizeInvSize;
    bpc.direction = {1.0f, 0.0f, 0.0f, 0.0f};
    vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
    vkCmdDispatch(fc.cmd, gx, gy, 1);

    // 3. Vertical Blur: bloomPong -> bloomPing
    rhi::TransitionImage(fc.cmd, targets.bloomPong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, targets.bloomPing, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipelineLayout, 0, 1, &mBlurSets[1], 0, nullptr);
    bpc.direction = {0.0f, 1.0f, 0.0f, 0.0f};
    vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
    vkCmdDispatch(fc.cmd, gx, gy, 1);

    // Ready for CompositePass sampling
    rhi::TransitionImage(fc.cmd, targets.bloomPing, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void BloomPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPrefilterPipeline) { vkDestroyPipeline(dev, mPrefilterPipeline, nullptr); mPrefilterPipeline = VK_NULL_HANDLE; }
    if (mBlurPipeline) { vkDestroyPipeline(dev, mBlurPipeline, nullptr); mBlurPipeline = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
}

} // namespace mnr
