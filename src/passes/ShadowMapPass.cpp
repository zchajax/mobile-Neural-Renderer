#include "passes/ShadowMapPass.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Scene.h"
#include "scene/TodLighting.h"

#include <algorithm>

namespace mnr {

void ShadowMapPass::UpdateSceneLighting(const Scene& scene, const RenderSettings& settings, RenderTargets& targets) {
    glm::vec3 target(0.0f, 1.5f, 0.0f);
    float halfExtent = 8.5f;
    float zNear = 0.5f;
    float zFar = 28.0f;
    float camBackDist = 13.5f;

    const ScenePreset preset = scene.GetPreset();
    const bool useTod = settings.enableTod && (preset != ScenePreset::CornellBox_GI);
    const float effectiveHour = useTod ? settings.todHour : 10.2f;
    const TodLightingState tod = ComputeTodLighting(effectiveHour);

    switch (preset) {
        case ScenePreset::CornellBox_GI:
            // Indoor ceiling area light (closed box unaffected by outdoor sun)
            targets.lightDir = glm::normalize(glm::vec3(0.18f, 0.96f, 0.22f));
            targets.sunRadiance = glm::vec3(2.9f, 2.75f, 2.45f);
            targets.skyRadiance = glm::vec3(0.035f, 0.045f, 0.065f);
            targets.skyClearColor = glm::vec3(0.045f, 0.060f, 0.095f);
            targets.effectiveTodHour = 12.0f;
            target = {0.0f, 1.8f, 0.0f};
            halfExtent = 4.6f;
            zNear = 0.5f;
            zFar = 16.0f;
            camBackDist = 7.7f;
            break;
        case ScenePreset::SponzaAtrium_MultiLight:
            // Unified physical TOD sun/sky curve (default static hour = 10.2 matches classic sunlit atrium!)
            targets.lightDir = tod.sunDir;
            targets.sunRadiance = tod.sunRadiance;
            targets.skyRadiance = tod.skyRadiance;
            targets.skyClearColor = tod.skyClearColor;
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 3.2f, 0.0f};
            halfExtent = 12.2f;
            zNear = 1.0f;
            zFar = 38.0f;
            camBackDist = 18.0f;
            break;
        case ScenePreset::MaterialGallery_NTC:
            targets.lightDir = useTod ? tod.sunDir : glm::normalize(glm::vec3(0.45f, 0.82f, 0.42f));
            targets.sunRadiance = useTod ? tod.sunRadiance : glm::vec3(2.8f, 2.65f, 2.45f);
            targets.skyRadiance = useTod ? tod.skyRadiance : glm::vec3(0.28f, 0.42f, 0.68f);
            targets.skyClearColor = useTod ? tod.skyClearColor : glm::vec3(0.055f, 0.085f, 0.145f);
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 2.2f, -0.5f};
            halfExtent = 9.5f;
            zNear = 0.5f;
            zFar = 28.0f;
            camBackDist = 13.5f;
            break;
        case ScenePreset::TextureCompressionLab:
            targets.lightDir = useTod ? tod.sunDir : glm::normalize(glm::vec3(0.38f, 0.78f, 0.50f));
            targets.sunRadiance = useTod ? tod.sunRadiance : glm::vec3(2.9f, 2.75f, 2.55f);
            targets.skyRadiance = useTod ? tod.skyRadiance : glm::vec3(0.32f, 0.46f, 0.68f);
            targets.skyClearColor = useTod ? tod.skyClearColor : glm::vec3(0.055f, 0.075f, 0.115f);
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 1.5f, -1.2f};
            halfExtent = 10.5f;
            zNear = 0.5f;
            zFar = 32.0f;
            camBackDist = 15.0f;
            break;
        case ScenePreset::SubPixelStress_NSS:
        default:
            targets.lightDir = useTod ? tod.sunDir : glm::normalize(glm::vec3(0.48f, 0.82f, 0.42f));
            targets.sunRadiance = useTod ? tod.sunRadiance : glm::vec3(2.8f, 2.65f, 2.45f);
            targets.skyRadiance = useTod ? tod.skyRadiance : glm::vec3(0.28f, 0.42f, 0.68f);
            targets.skyClearColor = useTod ? tod.skyClearColor : glm::vec3(0.055f, 0.085f, 0.145f);
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 1.4f, -0.8f};
            halfExtent = 9.0f;
            zNear = 0.5f;
            zFar = 28.0f;
            camBackDist = 13.5f;
            break;
    }

    glm::vec3 lightPos = target + targets.lightDir * camBackDist;
    glm::mat4 view = glm::lookAt(lightPos, target, glm::vec3(0.0f, 1.0f, 0.0f));
    glm::mat4 proj = glm::orthoRH_ZO(-halfExtent, halfExtent, -halfExtent, halfExtent, zNear, zFar);
    proj[1][1] *= -1.0f; // Vulkan Y-down clip space
    targets.lightViewProj = proj * view;
}

void ShadowMapPass::CreateRenderPass(VulkanContext& ctx, const RenderTargets& targets) {
    VkAttachmentDescription depthAtt{};
    depthAtt.format = targets.shadowMap.format;
    depthAtt.samples = VK_SAMPLE_COUNT_1_BIT;
    depthAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depthAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depthAtt.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depthAtt.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depthAtt.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    depthAtt.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkAttachmentReference depthRef{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 0;
    subpass.pDepthStencilAttachment = &depthRef;

    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    deps[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &depthAtt;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;

    MNR_VK_CHECK(vkCreateRenderPass(ctx.GetDevice(), &rpci, nullptr, &mRenderPass));
}

void ShadowMapPass::CreateFramebuffer(VulkanContext& ctx, const RenderTargets& targets) {
    if (mFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(ctx.GetDevice(), mFramebuffer, nullptr);
        mFramebuffer = VK_NULL_HANDLE;
    }

    VkImageView view = targets.shadowMap.view;
    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = mRenderPass;
    fbci.attachmentCount = 1;
    fbci.pAttachments = &view;
    fbci.width = targets.shadowExtent.width;
    fbci.height = targets.shadowExtent.height;
    fbci.layers = 1;
    MNR_VK_CHECK(vkCreateFramebuffer(ctx.GetDevice(), &fbci, nullptr, &mFramebuffer));
}

void ShadowMapPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    CreateRenderPass(ctx, targets);
    CreateFramebuffer(ctx, targets);

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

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
        mUbos[i] = rhi::CreateBuffer(ctx, sizeof(ShadowUboGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                     VMA_MEMORY_USAGE_CPU_TO_GPU, true, "ShadowUBO");
        mObjSsbos[i] = rhi::CreateBuffer(ctx, sizeof(ShadowObjGpu) * kMaxObjects, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                         VMA_MEMORY_USAGE_CPU_TO_GPU, true, "ShadowObjSSBO");

        VkDescriptorBufferInfo biUbo{mUbos[i].handle, 0, sizeof(ShadowUboGpu)};
        VkDescriptorBufferInfo biObj{mObjSsbos[i].handle, 0, sizeof(ShadowObjGpu) * kMaxObjects};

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
    pd.vertSpvPath = "shaders/shadow_depth.vert.spv";
    pd.fragSpvPath = "shaders/shadow_depth.frag.spv";
    pd.renderPass = mRenderPass;
    pd.layout = mPipelineLayout;
    pd.colorAttachmentCount = 0;
    pd.depthTest = true;
    pd.depthWrite = true;
    pd.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL; // Standard [0..1] linear depth for ortho D16 shadow map
    // Front-face culling reduces shadow acne cleanly on closed boxes/columns (classic mobile trick)
    pd.cullMode = VK_CULL_MODE_BACK_BIT;
    pd.vertexBindings = {Vertex::GetBindingDesc()};
    pd.vertexAttributes = {Vertex::GetAttributeDescs()[0]}; // Position only
    mPipeline = rhi::CreateGraphicsPipeline(ctx, pd);
}

void ShadowMapPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    CreateFramebuffer(ctx, targets);
}

void ShadowMapPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;

    if (fc.settings) {
        UpdateSceneLighting(*fc.scene, *fc.settings, targets);
    }

    ShadowUboGpu ubo{targets.lightViewProj};
    rhi::UpdateBuffer(*fc.ctx, mUbos[fi], &ubo, sizeof(ubo));

    const auto& objs = fc.scene->GetObjects();
    uint32_t objCount = static_cast<uint32_t>(std::min<size_t>(objs.size(), kMaxObjects));
    auto* dst = static_cast<ShadowObjGpu*>(mObjSsbos[fi].mapped);
    for (uint32_t i = 0; i < objCount; ++i) {
        dst[i].model = objs[i].model;
    }
    vmaFlushAllocation(fc.ctx->GetAllocator(), mObjSsbos[fi].allocation, 0, sizeof(ShadowObjGpu) * objCount);

    VkClearValue clear{};
    clear.depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = mRenderPass;
    rpbi.framebuffer = mFramebuffer;
    rpbi.renderArea = {{0, 0}, targets.shadowExtent};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear;

    vkCmdBeginRenderPass(fc.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(targets.shadowExtent.width),
                  static_cast<float>(targets.shadowExtent.height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, targets.shadowExtent};
    vkCmdSetViewport(fc.cmd, 0, 1, &vp);
    vkCmdSetScissor(fc.cmd, 0, 1, &scissor);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mPipelineLayout, 0, 1, &mDescSets[fi], 0, nullptr);

    const auto& meshes = fc.scene->GetMeshes();
    for (uint32_t i = 0; i < objCount; ++i) {
        const auto& obj = objs[i];
        // Skip transparent objects, emissive ceiling light panels, and Cornell ceiling slab from blocking light
        if (obj.material.baseColor.a < 0.99f || obj.material.emissive > 0.5f) continue;
        if (fc.scene->GetPreset() == ScenePreset::CornellBox_GI && obj.basePos.y > 4.9f) continue;
        if (obj.meshIndex >= meshes.size()) continue;

        const auto& mesh = meshes[obj.meshIndex];
        vkCmdPushConstants(fc.cmd, mPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(uint32_t), &i);

        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(fc.cmd, 0, 1, &mesh.vertexBuffer.handle, &offset);
        vkCmdBindIndexBuffer(fc.cmd, mesh.indexBuffer.handle, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(fc.cmd, mesh.indexCount, 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(fc.cmd);
    targets.shadowMap.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

void ShadowMapPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPipeline) { vkDestroyPipeline(dev, mPipeline, nullptr); mPipeline = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mFramebuffer) { vkDestroyFramebuffer(dev, mFramebuffer, nullptr); mFramebuffer = VK_NULL_HANDLE; }
    if (mRenderPass) { vkDestroyRenderPass(dev, mRenderPass, nullptr); mRenderPass = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
    for (auto& u : mUbos) rhi::DestroyBuffer(ctx, u);
    for (auto& s : mObjSsbos) rhi::DestroyBuffer(ctx, s);
}

} // namespace mnr
