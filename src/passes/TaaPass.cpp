#include "passes/TaaPass.h"
#include "rhi/VulkanPipeline.h"
#include "rhi/VulkanResources.h"
#include "scene/Camera.h"

namespace mnr {

void TaaPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkDescriptorSetLayoutBinding bindings[5]{};
    for (int i = 0; i < 4; ++i) {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[4].binding = 4;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[4].descriptorCount = 1;
    bindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 5;
    dsl.pBindings = bindings;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &dsl, nullptr, &mDescLayout));

    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 4;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout layouts[4] = {mDescLayout, mDescLayout, mDescLayout, mDescLayout};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = mDescPool;
    dsai.descriptorSetCount = 4;
    dsai.pSetLayouts = layouts;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &dsai, mDescSets));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
    mPipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout}, {pcr});
    mPipeline = rhi::CreateComputePipeline(ctx, "shaders/taa_resolve.comp.spv", mPipelineLayout);

    UpdateDescriptors(ctx, targets);
}

void TaaPass::UpdateDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    VkImageView sources[2] = {targets.sceneColor.view, targets.neuralOutput.view};

    for (int srcIdx = 0; srcIdx < 2; ++srcIdx) {
        for (int ping = 0; ping < 2; ++ping) {
            int setIdx = srcIdx * 2 + ping;
            int readIdx = 1 - ping;
            int writeIdx = ping;

            VkDescriptorImageInfo imgs[5]{
                {targets.linearSampler, sources[srcIdx], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {targets.linearSampler, targets.neuralHistory[readIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {targets.nearestSampler, targets.motionVectors.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, targets.neuralHistory[writeIdx].view, VK_IMAGE_LAYOUT_GENERAL}
            };

            VkWriteDescriptorSet writes[5]{};
            for (int i = 0; i < 5; ++i) {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = mDescSets[setIdx];
                writes[i].dstBinding = static_cast<uint32_t>(i);
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = (i < 4) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[i].pImageInfo = &imgs[i];
            }
            vkUpdateDescriptorSets(ctx.GetDevice(), 5, writes, 0, nullptr);
        }
    }
}

void TaaPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    UpdateDescriptors(ctx, targets);
}

void TaaPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    uint32_t writeIdx = targets.historyIndex;
    uint32_t srcKind = (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) ? 1u : 0u;

    GpuImage& readImg = targets.CurrentHistoryRead();
    GpuImage& writeImg = targets.CurrentHistoryWrite();

    rhi::TransitionImage(fc.cmd, readImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, writeImg, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipelineLayout, 0, 1,
                            &mDescSets[srcKind * 2 + writeIdx], 0, nullptr);

    PushConstants pc{};
    pc.renderSizeInvSize = {
        static_cast<float>(targets.renderExtent.width), static_cast<float>(targets.renderExtent.height),
        1.0f / static_cast<float>(targets.renderExtent.width), 1.0f / static_cast<float>(targets.renderExtent.height)
    };
    pc.displaySizeInvSize = {
        static_cast<float>(targets.displayExtent.width), static_cast<float>(targets.displayExtent.height),
        1.0f / static_cast<float>(targets.displayExtent.width), 1.0f / static_cast<float>(targets.displayExtent.height)
    };
    pc.params = {
        targets.historyValid ? 1.0f : 0.0f,
        fc.settings->temporalBlend,
        fc.camera->GetJitterUv().x,
        fc.camera->GetJitterUv().y
    };
    vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    uint32_t gx = (targets.displayExtent.width + 7) / 8;
    uint32_t gy = (targets.displayExtent.height + 7) / 8;
    vkCmdDispatch(fc.cmd, gx, gy, 1);

    rhi::TransitionImage(fc.cmd, writeImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    targets.historyValid = true;
}

void TaaPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPipeline) { vkDestroyPipeline(dev, mPipeline, nullptr); mPipeline = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
}

} // namespace mnr
