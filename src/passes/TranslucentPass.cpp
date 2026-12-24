#include "passes/TranslucentPass.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace mnr {

void TranslucentPass::CreateRenderPass(VulkanContext& ctx, const RenderTargets& targets) {
    VkAttachmentDescription atts[2]{};
    // Attachment 0: Existing SceneColor (LOAD existing opaque render, STORE blended result)
    atts[0].format = targets.sceneColor.format;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    // Attachment 1: Existing Reversed-Z Depth (read-only depth test, preserve depth for NSS/TAA)
    atts[1].format = targets.depth.format;
    atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;
    subpass.pDepthStencilAttachment = &depthRef;

    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;

    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 2;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;

    MNR_VK_CHECK(vkCreateRenderPass(ctx.GetDevice(), &rpci, nullptr, &mRenderPass));
}

void TranslucentPass::CreateFramebuffer(VulkanContext& ctx, const RenderTargets& targets) {
    if (mFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(ctx.GetDevice(), mFramebuffer, nullptr);
        mFramebuffer = VK_NULL_HANDLE;
    }

    VkImageView views[2] = {targets.sceneColor.view, targets.depth.view};
    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = mRenderPass;
    fbci.attachmentCount = 2;
    fbci.pAttachments = views;
    fbci.width = targets.renderExtent.width;
    fbci.height = targets.renderExtent.height;
    fbci.layers = 1;
    MNR_VK_CHECK(vkCreateFramebuffer(ctx.GetDevice(), &fbci, nullptr, &mFramebuffer));
}

void TranslucentPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    CreateRenderPass(ctx, targets);
    CreateFramebuffer(ctx, targets);

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 2;
    dsl.pBindings = bindings;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &dsl, nullptr, &mDescLayout));

    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFramesInFlight},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kMaxFramesInFlight;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout layouts[kMaxFramesInFlight] = {mDescLayout, mDescLayout};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = mDescPool;
    dsai.descriptorSetCount = kMaxFramesInFlight;
    dsai.pSetLayouts = layouts;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &dsai, mDescSets));

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mFrameUbos[i] = rhi::CreateBuffer(ctx, sizeof(FrameUniformsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                          VMA_MEMORY_USAGE_CPU_TO_GPU, true, "TransFrameUBO");
        mObjSsbos[i] = rhi::CreateBuffer(ctx, sizeof(ObjectGpuData) * kMaxObjects, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         VMA_MEMORY_USAGE_CPU_TO_GPU, true, "TransObjSSBO");

        VkDescriptorBufferInfo biUbo{mFrameUbos[i].handle, 0, sizeof(FrameUniformsGpu)};
        VkDescriptorBufferInfo biObj{mObjSsbos[i].handle, 0, sizeof(ObjectGpuData) * kMaxObjects};

        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = mDescSets[i];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].pBufferInfo = &biUbo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = mDescSets[i];
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &biObj;
        vkUpdateDescriptorSets(ctx.GetDevice(), 2, writes, 0, nullptr);
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t)};
    mPipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout}, {pcr});

    rhi::GraphicsPipelineDesc pd{};
    pd.vertSpvPath = "shaders/translucent.vert.spv";
    pd.fragSpvPath = "shaders/translucent.frag.spv";
    pd.renderPass = mRenderPass;
    pd.layout = mPipelineLayout;
    pd.colorAttachmentCount = 1;
    pd.depthTest = true;
    pd.depthWrite = false; // Mobile forward translucency reads depth without writing
    pd.alphaBlend = true;
    pd.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z
    pd.cullMode = VK_CULL_MODE_NONE; // Double-sided glass
    pd.vertexBindings = {Vertex::GetBindingDesc()};
    pd.vertexAttributes = Vertex::GetAttributeDescs();
    mPipeline = rhi::CreateGraphicsPipeline(ctx, pd);
}

void TranslucentPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    CreateFramebuffer(ctx, targets);
}

void TranslucentPass::Execute(FrameContext& fc) {
    const auto& objs = fc.scene->GetObjects();
    const glm::vec3 camPos = fc.camera->GetPosition();

    // Collect & sort translucent meshes back-to-front by squared camera distance
    std::vector<std::pair<float, uint32_t>> sorted;
    uint32_t objCount = static_cast<uint32_t>(std::min<size_t>(objs.size(), kMaxObjects));
    for (uint32_t i = 0; i < objCount; ++i) {
        if (objs[i].material.baseColor.a < 0.99f) {
            glm::vec3 worldPos = glm::vec3(objs[i].model[3]);
            glm::vec3 d = worldPos - camPos;
            sorted.push_back({glm::dot(d, d), i});
        }
    }
    if (sorted.empty()) return;

    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;

    FrameUniformsGpu ubo{};
    ubo.viewProjJittered = fc.camera->GetViewProjJittered();
    ubo.viewProjUnjittered = fc.camera->GetViewProjUnjittered();
    ubo.prevViewProjUnjittered = fc.camera->GetPrevViewProjUnjittered();
    ubo.lightViewProj = targets.lightViewProj;
    ubo.cameraPosTime = glm::vec4(camPos, fc.scene->GetElapsedTime());
    ubo.sunDirIntensity = glm::vec4(targets.lightDir, 1.0f);
    ubo.sunColorAndHour = glm::vec4(targets.sunRadiance, targets.effectiveTodHour);
    ubo.skyColorAndFactor = glm::vec4(targets.skyRadiance,
                                      (fc.settings && fc.settings->enableTod) ? 1.0f : 0.0f);
    rhi::UpdateBuffer(*fc.ctx, mFrameUbos[fi], &ubo, sizeof(ubo));

    auto* dst = static_cast<ObjectGpuData*>(mObjSsbos[fi].mapped);
    for (uint32_t i = 0; i < static_cast<uint32_t>(sorted.size()); ++i) {
        const auto& src = objs[sorted[i].second];
        dst[i].model = src.model;
        dst[i].prevModel = src.prevModel;
        dst[i].baseColor = src.material.baseColor;
        dst[i].pbrParams = {src.material.roughness, src.material.metallic, src.material.emissive,
                            static_cast<float>(src.material.textureIndex)};
    }
    vmaFlushAllocation(fc.ctx->GetAllocator(), mObjSsbos[fi].allocation, 0, sizeof(ObjectGpuData) * sorted.size());

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = mRenderPass;
    rpbi.framebuffer = mFramebuffer;
    rpbi.renderArea = {{0, 0}, targets.renderExtent};
    vkCmdBeginRenderPass(fc.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(targets.renderExtent.width),
                  static_cast<float>(targets.renderExtent.height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, targets.renderExtent};
    vkCmdSetViewport(fc.cmd, 0, 1, &vp);
    vkCmdSetScissor(fc.cmd, 0, 1, &scissor);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipelineLayout, 0, 1, &mDescSets[fi], 0, nullptr);

    const auto& meshes = fc.scene->GetMeshes();
    for (uint32_t i = 0; i < static_cast<uint32_t>(sorted.size()); ++i) {
        const auto& obj = objs[sorted[i].second];
        if (obj.meshIndex >= meshes.size()) continue;
        const auto& mesh = meshes[obj.meshIndex];

        vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &i);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(fc.cmd, 0, 1, &mesh.vertexBuffer.handle, &offset);
        vkCmdBindIndexBuffer(fc.cmd, mesh.indexBuffer.handle, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(fc.cmd, mesh.indexCount, 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(fc.cmd);
}

void TranslucentPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPipeline) { vkDestroyPipeline(dev, mPipeline, nullptr); mPipeline = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mFramebuffer) { vkDestroyFramebuffer(dev, mFramebuffer, nullptr); mFramebuffer = VK_NULL_HANDLE; }
    if (mRenderPass) { vkDestroyRenderPass(dev, mRenderPass, nullptr); mRenderPass = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
    for (auto& u : mFrameUbos) rhi::DestroyBuffer(ctx, u);
    for (auto& s : mObjSsbos) rhi::DestroyBuffer(ctx, s);
}

} // namespace mnr
