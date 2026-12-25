#include "passes/NeuralUpscalePass.h"
#include "rhi/VulkanPipeline.h"
#include "rhi/VulkanResources.h"
#include "scene/Camera.h"

namespace mnr {

void NeuralUpscalePass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkDescriptorSetLayoutBinding bindings[7]{};
    for (int i = 0; i < 5; ++i) {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[5].binding = 5;
    bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[5].descriptorCount = 1;
    bindings[5].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[6].binding = 6;
    bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[6].descriptorCount = 1;
    bindings[6].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 7;
    dsl.pBindings = bindings;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &dsl, nullptr, &mDescLayout));

    VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 10},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout layouts[2] = {mDescLayout, mDescLayout};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = mDescPool;
    dsai.descriptorSetCount = 2;
    dsai.pSetLayouts = layouts;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &dsai, mDescSets));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstants); // 64 bytes (<= 128B mobile limit)
    mPipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout}, {pcr});
    mPipeline = rhi::CreateComputePipeline(ctx, "shaders/neural_upscale.comp.spv", mPipelineLayout);
    if (ctx.GetCaps().supportsFloat16) {
        mPipelineFp16 = rhi::CreateComputePipeline(ctx, "shaders/neural_upscale_fp16.comp.spv", mPipelineLayout);
        MNR_LOG_INFO("NeuralUpscalePass enabled native FP16 (f16vec4) compute pipeline.");
    }

    UpdateTargetDescriptors(ctx, targets);
}

void NeuralUpscalePass::UpdateTargetDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    for (int ping = 0; ping < 2; ++ping) {
        int readIdx = 1 - ping;
        int writeIdx = ping;

        VkDescriptorImageInfo imgs[6]{};
        imgs[0] = {targets.linearSampler, targets.sceneColor.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[1] = {targets.linearSampler, targets.neuralHistory[readIdx].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[2] = {targets.nearestSampler, targets.motionVectors.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[3] = {targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[4] = {targets.linearSampler, targets.normalRoughness.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[5] = {VK_NULL_HANDLE, targets.neuralHistory[writeIdx].view, VK_IMAGE_LAYOUT_GENERAL};

        VkWriteDescriptorSet writes[6]{};
        for (int i = 0; i < 6; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = mDescSets[ping];
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i < 5) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo = &imgs[i];
        }
        vkUpdateDescriptorSets(ctx.GetDevice(), 6, writes, 0, nullptr);
    }
}

void NeuralUpscalePass::BindWeightBuffer(VulkanContext& ctx, const GpuBuffer& weightBuf) {
    VkDescriptorBufferInfo bi{weightBuf.handle, 0, weightBuf.size};
    for (int ping = 0; ping < 2; ++ping) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = mDescSets[ping];
        w.dstBinding = 6;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(ctx.GetDevice(), 1, &w, 0, nullptr);
    }
}

void NeuralUpscalePass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    UpdateTargetDescriptors(ctx, targets);
}

void NeuralUpscalePass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    uint32_t writeIdx = targets.historyIndex;
    GpuImage& readImg = targets.CurrentHistoryRead();
    GpuImage& writeImg = targets.CurrentHistoryWrite();

    rhi::TransitionImage(fc.cmd, readImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, writeImg, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    const bool useFp16 = (mPipelineFp16 != VK_NULL_HANDLE) && (!fc.settings || fc.settings->useFp16Hint);
    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, useFp16 ? mPipelineFp16 : mPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipelineLayout, 0, 1, &mDescSets[writeIdx], 0, nullptr);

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
        fc.settings->neuralStrength,
        fc.settings->temporalBlend,
        fc.camera->GetJitterUv().x
    };
    pc.jitterYPad = {fc.camera->GetJitterUv().y, 0.0f, 0.0f, 0.0f};

    vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    uint32_t gx = (targets.displayExtent.width + 7) / 8;
    uint32_t gy = (targets.displayExtent.height + 7) / 8;
    vkCmdDispatch(fc.cmd, gx, gy, 1);

    // Transition written output to shader-readable for BloomPass (Compute) & CompositePass (Fragment)
    rhi::TransitionImage(fc.cmd, writeImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
    targets.historyValid = true;
}

void NeuralUpscalePass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPipeline) { vkDestroyPipeline(dev, mPipeline, nullptr); mPipeline = VK_NULL_HANDLE; }
    if (mPipelineFp16) { vkDestroyPipeline(dev, mPipelineFp16, nullptr); mPipelineFp16 = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
}

} // namespace mnr
