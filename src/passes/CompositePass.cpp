#include "passes/CompositePass.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

namespace mnr {

void CompositePass::CreateRenderPass(VulkanContext& ctx, VkFormat outputFormat, bool headless) {
    if (mRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(ctx.GetDevice(), mRenderPass, nullptr);
        mRenderPass = VK_NULL_HANDLE;
    }

    VkAttachmentDescription att{};
    att.format = outputFormat;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; // Fullscreen triangle overwrites every pixel (TBDR-friendly!)
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = headless ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;

    MNR_VK_CHECK(vkCreateRenderPass(ctx.GetDevice(), &rpci, nullptr, &mRenderPass));
    mCurrentFormat = outputFormat;
}

void CompositePass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) {
    CreateRenderPass(ctx, outputFormat, ctx.IsHeadless());

    VkDescriptorSetLayoutBinding bindings[9]{};
    for (int i = 0; i < 9; ++i) {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 9;
    dsl.pBindings = bindings;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &dsl, nullptr, &mDescLayout));

    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 27};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 3;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout layouts[3] = {mDescLayout, mDescLayout, mDescLayout};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = mDescPool;
    dsai.descriptorSetCount = 3;
    dsai.pSetLayouts = layouts;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &dsai, mDescSets));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstants); // 16 bytes
    mPipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout}, {pcr});

    rhi::GraphicsPipelineDesc pd{};
    pd.vertSpvPath = "shaders/fullscreen.vert.spv";
    pd.fragSpvPath = "shaders/composite.frag.spv";
    pd.renderPass = mRenderPass;
    pd.layout = mPipelineLayout;
    pd.colorAttachmentCount = 1;
    pd.depthTest = false;
    pd.depthWrite = false;
    pd.cullMode = VK_CULL_MODE_NONE;
    mPipeline = rhi::CreateGraphicsPipeline(ctx, pd);

    UpdateDescriptors(ctx, targets);
}

void CompositePass::UpdateDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    VkImageView neuralViews[3] = {
        targets.neuralHistory[0].view,
        targets.neuralHistory[1].view,
        targets.neuralOutput.view
    };

    for (int s = 0; s < 3; ++s) {
        VkDescriptorImageInfo imgs[9] = {
            {targets.linearSampler, targets.sceneColor.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.linearSampler, neuralViews[s], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.linearSampler, targets.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.linearSampler, targets.normalRoughness.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.nearestSampler, targets.motionVectors.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.linearSampler, targets.bloomPing.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.linearSampler, targets.indirectGi.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {targets.linearSampler, targets.aoBuffer.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
        };

        VkWriteDescriptorSet writes[9]{};
        for (int i = 0; i < 9; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = mDescSets[s];
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &imgs[i];
        }
        vkUpdateDescriptorSets(ctx.GetDevice(), 9, writes, 0, nullptr);
    }
}

void CompositePass::DestroyFramebuffers(VulkanContext& ctx) {
    for (VkFramebuffer fb : mFramebuffers) {
        vkDestroyFramebuffer(ctx.GetDevice(), fb, nullptr);
    }
    mFramebuffers.clear();
}

void CompositePass::SetOutputViews(VulkanContext& ctx, const std::vector<VkImageView>& views, VkExtent2D extent) {
    DestroyFramebuffers(ctx);
    mFramebuffers.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        VkFramebufferCreateInfo fbci{};
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = mRenderPass;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &views[i];
        fbci.width = extent.width;
        fbci.height = extent.height;
        fbci.layers = 1;
        MNR_VK_CHECK(vkCreateFramebuffer(ctx.GetDevice(), &fbci, nullptr, &mFramebuffers[i]));
    }
}

void CompositePass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) {
    if (outputFormat != mCurrentFormat) {
        CreateRenderPass(ctx, outputFormat, ctx.IsHeadless());
        if (mPipeline) vkDestroyPipeline(ctx.GetDevice(), mPipeline, nullptr);
        rhi::GraphicsPipelineDesc pd{};
        pd.vertSpvPath = "shaders/fullscreen.vert.spv";
        pd.fragSpvPath = "shaders/composite.frag.spv";
        pd.renderPass = mRenderPass;
        pd.layout = mPipelineLayout;
        pd.colorAttachmentCount = 1;
        pd.depthTest = false;
        pd.depthWrite = false;
        pd.cullMode = VK_CULL_MODE_NONE;
        mPipeline = rhi::CreateGraphicsPipeline(ctx, pd);
    }
    UpdateDescriptors(ctx, targets);
}

void CompositePass::Execute(FrameContext& fc) {
    if (fc.swapchainImageIndex >= mFramebuffers.size()) return;
    auto& targets = *fc.targets;

    // Pick which pre-bound descriptor set holds the resolved HDR color (NSS / TAA / Inline MLP)
    uint32_t descIdx = 2;
    bool resolvedActive = false;
    if (fc.settings->neuralMode == NeuralMode::TemporalUpscale || fc.settings->enableTaa) {
        descIdx = targets.historyIndex; // History buffer just written by NSS or Mobile TAA
        resolvedActive = true;
    } else if (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) {
        descIdx = 2; // targets.neuralOutput
        resolvedActive = true;
    } else {
        rhi::TransitionImage(fc.cmd, targets.neuralOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    if (!fc.settings->enablePostProcess || !fc.settings->enableBloom) {
        rhi::TransitionImage(fc.cmd, targets.bloomPing, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    if (targets.indirectGi.IsValid() && targets.indirectGi.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        rhi::TransitionImage(fc.cmd, targets.indirectGi, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = mRenderPass;
    rpbi.framebuffer = mFramebuffers[fc.swapchainImageIndex];
    rpbi.renderArea = {{0, 0}, targets.displayExtent};

    vkCmdBeginRenderPass(fc.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(targets.displayExtent.width),
                  static_cast<float>(targets.displayExtent.height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, targets.displayExtent};
    vkCmdSetViewport(fc.cmd, 0, 1, &vp);
    vkCmdSetScissor(fc.cmd, 0, 1, &scissor);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipelineLayout, 0, 1, &mDescSets[descIdx], 0, nullptr);

    PushConstants pc{};
    pc.params = {
        static_cast<float>(fc.settings->debugView),
        fc.settings->splitPosition,
        fc.settings->exposure,
        resolvedActive ? 1.0f : 0.0f
    };
    pc.jitterAndScreen = {
        fc.camera ? fc.camera->GetJitterUv().x : 0.0f,
        fc.camera ? fc.camera->GetJitterUv().y : 0.0f,
        static_cast<float>(targets.displayExtent.width),
        static_cast<float>(targets.displayExtent.height)
    };
    const bool texCompareActive =
        fc.scene && fc.scene->HasPbrLabMaterials() &&
        fc.scene->IsReferencePbrResident() &&
        fc.scene->GetActiveTexCompressionMode() != TextureCompressionMode::Uncompressed &&
        ((fc.settings->debugView == DebugViewMode::SplitCompare) ||
         (fc.settings->debugView == DebugViewMode::ErrorHeatmap) ||
         fc.settings->enableLoupe);
    const bool giSplitActive = !texCompareActive && fc.settings->giShowBaselineSplit &&
                               fc.settings->giMode == GiMode::NeuralGi;
    pc.loupeParams = {
        fc.settings->loupeCenterUv.x,
        fc.settings->loupeCenterUv.y,
        fc.settings->enableLoupe ? fc.settings->loupeZoom : 0.0f,
        texCompareActive ? 2.0f : (giSplitActive ? 1.0f : 0.0f)
    };
    pc.postParams = {
        fc.settings->enableBloom ? fc.settings->bloomIntensity : 0.0f,
        static_cast<float>(fc.settings->tonemapMode),
        fc.settings->enableVignette ? 0.45f : 0.0f,
        fc.settings->enablePostProcess ? 1.0f : 0.0f
    };
    vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);

    vkCmdDraw(fc.cmd, 3, 1, 0, 0);

    // Draw ImGui overlay inside the same TBDR RenderPass (zero extra fullscreen pass!)
    if (fc.drawUiFn) {
        fc.drawUiFn(fc.cmd);
    }

    vkCmdEndRenderPass(fc.cmd);

    if (fc.ctx->IsHeadless()) {
        targets.headlessColor.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
}

void CompositePass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    DestroyFramebuffers(ctx);
    if (mPipeline) { vkDestroyPipeline(dev, mPipeline, nullptr); mPipeline = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mRenderPass) { vkDestroyRenderPass(dev, mRenderPass, nullptr); mRenderPass = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
}

} // namespace mnr
