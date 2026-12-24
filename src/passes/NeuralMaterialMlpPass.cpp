#include "passes/NeuralMaterialMlpPass.h"
#include "rhi/VulkanPipeline.h"
#include "rhi/VulkanResources.h"

namespace mnr {

void NeuralMaterialMlpPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    VkDescriptorSetLayoutBinding bindings[6]{};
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

    bindings[5].binding = 5;
    bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[5].descriptorCount = 1;
    bindings[5].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 6;
    dsl.pBindings = bindings;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &dsl, nullptr, &mDescLayout));

    VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &dpci, nullptr, &mDescPool));

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = mDescPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &mDescLayout;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &dsai, &mDescSet));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstants); // 32 bytes
    mPipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout}, {pcr});
    mPipeline = rhi::CreateComputePipeline(ctx, "shaders/neural_tonemap_mlp.comp.spv", mPipelineLayout);

    UpdateTargetDescriptors(ctx, targets);
}

void NeuralMaterialMlpPass::UpdateTargetDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    VkDescriptorImageInfo imgs[5]{};
    imgs[0] = {targets.linearSampler, targets.sceneColor.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    imgs[1] = {targets.linearSampler, targets.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    imgs[2] = {targets.linearSampler, targets.normalRoughness.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    imgs[3] = {targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    imgs[4] = {VK_NULL_HANDLE, targets.neuralOutput.view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[5]{};
    for (int i = 0; i < 5; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = mDescSet;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = (i < 4) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                           : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &imgs[i];
    }
    vkUpdateDescriptorSets(ctx.GetDevice(), 5, writes, 0, nullptr);
}

void NeuralMaterialMlpPass::BindWeightBuffer(VulkanContext& ctx, const GpuBuffer& weightBuf) {
    VkDescriptorBufferInfo bi{weightBuf.handle, 0, weightBuf.size};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = mDescSet;
    w.dstBinding = 5;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.GetDevice(), 1, &w, 0, nullptr);
}

void NeuralMaterialMlpPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    UpdateTargetDescriptors(ctx, targets);
}

void NeuralMaterialMlpPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;

    rhi::TransitionImage(fc.cmd, targets.neuralOutput, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPipelineLayout, 0, 1, &mDescSet, 0, nullptr);

    PushConstants pc{};
    pc.displaySizeInvSize = {
        static_cast<float>(targets.displayExtent.width), static_cast<float>(targets.displayExtent.height),
        1.0f / static_cast<float>(targets.displayExtent.width), 1.0f / static_cast<float>(targets.displayExtent.height)
    };
    pc.params = {fc.settings->neuralStrength, 0.0f, 0.0f, 0.0f};

    vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    uint32_t gx = (targets.displayExtent.width + 7) / 8;
    uint32_t gy = (targets.displayExtent.height + 7) / 8;
    vkCmdDispatch(fc.cmd, gx, gy, 1);

    rhi::TransitionImage(fc.cmd, targets.neuralOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
}

void NeuralMaterialMlpPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPipeline) { vkDestroyPipeline(dev, mPipeline, nullptr); mPipeline = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
}

} // namespace mnr
