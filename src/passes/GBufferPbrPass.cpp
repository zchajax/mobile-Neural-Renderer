#include "passes/GBufferPbrPass.h"
#include "core/FileSystem.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mnr {

void GBufferPbrPass::CreateRenderPass(VulkanContext& ctx, const RenderTargets& targets) {
    VkAttachmentDescription atts[5]{};
    VkFormat colorFmts[4] = {
        targets.sceneColor.format,
        targets.albedo.format,
        targets.normalRoughness.format,
        targets.motionVectors.format
    };

    for (int i = 0; i < 4; ++i) {
        atts[i].format = colorFmts[i];
        atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[i].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    atts[4].format = targets.depth.format;
    atts[4].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[4].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[4].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[4].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[4].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[4].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[4].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkAttachmentReference colorRefs[4]{};
    for (int i = 0; i < 4; ++i) {
        colorRefs[i] = {static_cast<uint32_t>(i), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    VkAttachmentReference depthRef{4, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 4;
    subpass.pColorAttachments = colorRefs;
    subpass.pDepthStencilAttachment = &depthRef;

    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 5;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;

    MNR_VK_CHECK(vkCreateRenderPass(ctx.GetDevice(), &rpci, nullptr, &mRenderPass));
}

void GBufferPbrPass::CreateFramebuffer(VulkanContext& ctx, const RenderTargets& targets) {
    if (mFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(ctx.GetDevice(), mFramebuffer, nullptr);
        mFramebuffer = VK_NULL_HANDLE;
    }

    VkImageView views[5] = {
        targets.sceneColor.view,
        targets.albedo.view,
        targets.normalRoughness.view,
        targets.motionVectors.view,
        targets.depth.view
    };

    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = mRenderPass;
    fbci.attachmentCount = 5;
    fbci.pAttachments = views;
    fbci.width = targets.renderExtent.width;
    fbci.height = targets.renderExtent.height;
    fbci.layers = 1;
    MNR_VK_CHECK(vkCreateFramebuffer(ctx.GetDevice(), &fbci, nullptr, &mFramebuffer));
}

void GBufferPbrPass::Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    CreateRenderPass(ctx, targets);
    CreateFramebuffer(ctx, targets);

    VkDescriptorSetLayoutBinding bindings[10]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = Scene::kMaxTextures;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    bindings[3].binding = 3;
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[3].descriptorCount = 1;
    bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    // Multi-channel PBR texture arrays (bindings 4..6 = Active mode, 7..9 = Reference Ground Truth)
    for (uint32_t b = 4; b <= 9; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 10;
    dsl.pBindings = bindings;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &dsl, nullptr, &mDescLayout));

    // Set 1 layout for Zero-Cache NTC-Inline fragment decoder (0 extra samplers — stays at Vulkan 1.1 16-sampler floor!)
    VkDescriptorSetLayoutBinding ntcB[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        ntcB[i].binding = i;
        ntcB[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ntcB[i].descriptorCount = 1;
        ntcB[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ntcDsl{};
    ntcDsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ntcDsl.bindingCount = 3;
    ntcDsl.pBindings = ntcB;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(ctx.GetDevice(), &ntcDsl, nullptr, &mNtcInlineDescLayout));

    VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFramesInFlight},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * (Scene::kMaxTextures + 7)},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight + 6}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kMaxFramesInFlight + 2;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = sizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &dpci, nullptr, &mDescPool));

    VkDescriptorSetLayout layouts[kMaxFramesInFlight] = {mDescLayout, mDescLayout};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = mDescPool;
    dsai.descriptorSetCount = kMaxFramesInFlight;
    dsai.pSetLayouts = layouts;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &dsai, mDescSets));

    VkDescriptorSetLayout ntcLayouts[2] = {mNtcInlineDescLayout, mNtcInlineDescLayout};
    VkDescriptorSet ntcSets[2]{};
    VkDescriptorSetAllocateInfo ntcAi{};
    ntcAi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ntcAi.descriptorPool = mDescPool;
    ntcAi.descriptorSetCount = 2;
    ntcAi.pSetLayouts = ntcLayouts;
    MNR_VK_CHECK(vkAllocateDescriptorSets(ctx.GetDevice(), &ntcAi, ntcSets));
    mNtcInlineDescSetQuality = ntcSets[0];
    mNtcInlineDescSetFast32 = ntcSets[1];

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mFrameUbos[i] = rhi::CreateBuffer(ctx, sizeof(FrameUniformsGpu),
                                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                          VMA_MEMORY_USAGE_CPU_TO_GPU, true, "FrameUBO");
        mObjectSsbos[i] = rhi::CreateBuffer(ctx, sizeof(ObjectGpuData) * kMaxObjects,
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            VMA_MEMORY_USAGE_CPU_TO_GPU, true, "ObjectSSBO");

        VkDescriptorBufferInfo biUbo{mFrameUbos[i].handle, 0, sizeof(FrameUniformsGpu)};
        VkDescriptorBufferInfo biSsbo{mObjectSsbos[i].handle, 0, sizeof(ObjectGpuData) * kMaxObjects};

        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = mDescSets[i];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[0].pBufferInfo = &biUbo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = mDescSets[i];
        writes[1].dstBinding = 2;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &biSsbo;

        vkUpdateDescriptorSets(ctx.GetDevice(), 2, writes, 0, nullptr);
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(uint32_t) * 2; // { objectIndex, forceRef }
    mPipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout}, {pcr});
    mNtcInlinePipelineLayout = rhi::CreatePipelineLayout(ctx, {mDescLayout, mNtcInlineDescLayout}, {pcr});

    rhi::GraphicsPipelineDesc pd{};
    pd.vertSpvPath = "shaders/gbuffer_pbr.vert.spv";
    pd.fragSpvPath = "shaders/gbuffer_pbr.frag.spv";
    pd.renderPass = mRenderPass;
    pd.layout = mPipelineLayout;
    pd.colorAttachmentCount = 4;
    pd.depthTest = true;
    pd.depthWrite = true;
    pd.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z
    pd.vertexBindings = {Vertex::GetBindingDesc()};
    pd.vertexAttributes = Vertex::GetAttributeDescs();
    mPipeline = rhi::CreateGraphicsPipeline(ctx, pd);

    std::vector<uint8_t> spvProbe;
    rhi::GraphicsPipelineDesc ntcPd = pd;
    ntcPd.layout = mNtcInlinePipelineLayout;
    if (FileSystem::ReadBinary("shaders/gbuffer_pbr_ntc_inline.frag.spv", spvProbe)) {
        ntcPd.fragSpvPath = "shaders/gbuffer_pbr_ntc_inline.frag.spv";
        mNtcInlineFp32Pipeline = rhi::CreateGraphicsPipeline(ctx, ntcPd);
    }
    if (ctx.GetCaps().supportsFloat16 &&
        FileSystem::ReadBinary("shaders/gbuffer_pbr_ntc_inline_fp16.frag.spv", spvProbe)) {
        ntcPd.fragSpvPath = "shaders/gbuffer_pbr_ntc_inline_fp16.frag.spv";
        mNtcInlineFp16Pipeline = rhi::CreateGraphicsPipeline(ctx, ntcPd);
    }
    if (ctx.GetCaps().supportsFloat16 &&
        FileSystem::ReadBinary("shaders/gbuffer_pbr_ntc_inline_fast32_fp16.frag.spv", spvProbe)) {
        ntcPd.fragSpvPath = "shaders/gbuffer_pbr_ntc_inline_fast32_fp16.frag.spv";
        mNtcInlineFast32Fp16Pipeline = rhi::CreateGraphicsPipeline(ctx, ntcPd);
    }
    UpdateShadowDescriptor(ctx, targets);
}

void GBufferPbrPass::UpdateShadowDescriptor(VulkanContext& ctx, const RenderTargets& targets) {
    if (!targets.shadowMap.IsValid() || !targets.shadowSampler) return;
    VkDescriptorImageInfo shadowInfo{
        targets.shadowSampler,
        targets.shadowMap.view,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = mDescSets[f];
        w.dstBinding = 3;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &shadowInfo;
        vkUpdateDescriptorSets(ctx.GetDevice(), 1, &w, 0, nullptr);
    }
}

void GBufferPbrPass::UpdateSceneTextures(VulkanContext& ctx, const Scene& scene, VkSampler repeatSampler) {
    const auto& textures = scene.GetTextures();
    if (textures.empty()) return;

    VkDescriptorImageInfo imgInfos[Scene::kMaxTextures]{};
    for (uint32_t i = 0; i < Scene::kMaxTextures; ++i) {
        uint32_t src = (i < textures.size()) ? i : 0;
        imgInfos[i].sampler = repeatSampler;
        imgInfos[i].imageView = textures[src].view;
        imgInfos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    const auto& activePbr = scene.GetActivePbrArraySet();
    const auto& refPbr = scene.GetReferencePbrArraySet();
    VkDescriptorImageInfo pbrInfos[6]{};
    pbrInfos[0] = {repeatSampler, activePbr.albedoArray.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    pbrInfos[1] = {repeatSampler, activePbr.normalArray.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    pbrInfos[2] = {repeatSampler, activePbr.ormArray.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    pbrInfos[3] = {repeatSampler, refPbr.albedoArray.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    pbrInfos[4] = {repeatSampler, refPbr.normalArray.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    pbrInfos[5] = {repeatSampler, refPbr.ormArray.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        VkWriteDescriptorSet writes[7]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = mDescSets[f];
        writes[0].dstBinding = 1;
        writes[0].descriptorCount = Scene::kMaxTextures;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = imgInfos;

        uint32_t writeCount = 1;
        if (activePbr.valid && refPbr.valid) {
            for (uint32_t k = 0; k < 6; ++k) {
                writes[writeCount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[writeCount].dstSet = mDescSets[f];
                writes[writeCount].dstBinding = 4 + k;
                writes[writeCount].descriptorCount = 1;
                writes[writeCount].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[writeCount].pImageInfo = &pbrInfos[k];
                ++writeCount;
            }
        }
        vkUpdateDescriptorSets(ctx.GetDevice(), writeCount, writes, 0, nullptr);
    }

    // Bind Zero-Cache NTC-Inline Set 1 buffers whenever NtcDecoder is initialized
    mNtcInlineQualityBound = false;
    mNtcInlineFast32Bound = false;
    const NtcDecoder& dec = scene.GetNtcDecoder();
    if (dec.IsInitialized() && dec.GetAllLatentsBuffer().IsValid() &&
        dec.GetSharedWeightsBuffer().IsValid() && dec.GetMatMetaBuffer().IsValid()) {
        VkDescriptorBufferInfo biLat{dec.GetAllLatentsBuffer().handle, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo biW64{dec.GetSharedWeightsBuffer().handle, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo biMeta{dec.GetMatMetaBuffer().handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet qw[3] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mNtcInlineDescSetQuality, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biLat, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mNtcInlineDescSetQuality, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW64, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mNtcInlineDescSetQuality, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biMeta, nullptr},
        };
        vkUpdateDescriptorSets(ctx.GetDevice(), 3, qw, 0, nullptr);
        mNtcInlineQualityBound = true;

        if (dec.HasFastWeights()) {
            VkDescriptorBufferInfo biW32{dec.GetFastWeightsBuffer().handle, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet fw[3] = {
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mNtcInlineDescSetFast32, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biLat, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mNtcInlineDescSetFast32, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW32, nullptr},
                {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mNtcInlineDescSetFast32, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biMeta, nullptr},
            };
            vkUpdateDescriptorSets(ctx.GetDevice(), 3, fw, 0, nullptr);
            mNtcInlineFast32Bound = true;
        }
    }
}

void GBufferPbrPass::OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat /*outputFormat*/) {
    CreateFramebuffer(ctx, targets);
    UpdateShadowDescriptor(ctx, targets);
}

void GBufferPbrPass::Execute(FrameContext& fc) {
    ExecuteWithMode(fc, false);
}

void GBufferPbrPass::ExecuteWithMode(FrameContext& fc, bool forceReference) {
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;

    FrameUniformsGpu ubo{};
    ubo.viewProjJittered = fc.camera->GetViewProjJittered();
    ubo.viewProjUnjittered = fc.camera->GetViewProjUnjittered();
    ubo.prevViewProjUnjittered = fc.camera->GetPrevViewProjUnjittered();
    ubo.lightViewProj = targets.lightViewProj;
    ubo.cameraPosTime = glm::vec4(fc.camera->GetPosition(), fc.scene->GetElapsedTime());
    ubo.renderSizeInvSize = glm::vec4(
        static_cast<float>(targets.renderExtent.width), static_cast<float>(targets.renderExtent.height),
        1.0f / static_cast<float>(targets.renderExtent.width), 1.0f / static_cast<float>(targets.renderExtent.height));
    ubo.displaySizeInvSize = glm::vec4(
        static_cast<float>(targets.displayExtent.width), static_cast<float>(targets.displayExtent.height),
        1.0f / static_cast<float>(targets.displayExtent.width), 1.0f / static_cast<float>(targets.displayExtent.height));
    ubo.jitterParams = glm::vec4(fc.camera->GetJitterUv(), fc.camera->GetJitterPixels());
    ubo.sunDirIntensity = glm::vec4(targets.lightDir, 1.0f);
    float mipBias = 0.0f;
    if (fc.settings && fc.settings->enableNegativeMipBias &&
        fc.settings->neuralMode == NeuralMode::TemporalUpscale &&
        fc.settings->renderScale < 0.99f) {
        mipBias = std::log2(std::max(fc.settings->renderScale, 0.125f));
    }
    bool shadowsOn = fc.settings && fc.settings->enableShadows;
    ubo.mipAndSceneParams = glm::vec4(
        mipBias,
        fc.scene ? fc.scene->GetLightingProfile() : 0.0f,
        shadowsOn ? 1.0f : 0.0f,
        fc.settings ? fc.settings->shadowBias : 0.0025f);
    float ambientScale = 1.0f;
    if (fc.settings) {
        if (fc.settings->giMode == GiMode::Off) {
            ambientScale = 0.0f;
        } else if (fc.settings->giMode == GiMode::NeuralGi && fc.scene) {
            // Scenes with dedicated trained Neural GI models drop flat analytic ambient cleanly
            const ScenePreset sp = fc.scene->GetPreset();
            if (sp == ScenePreset::CornellBox_GI || sp == ScenePreset::SponzaAtrium_MultiLight) {
                ambientScale = 0.0f;
            }
        }
    }
    ubo.shadowTexelSize = glm::vec4(
        1.0f / static_cast<float>(std::max(targets.shadowExtent.width, 1u)),
        1.0f / static_cast<float>(std::max(targets.shadowExtent.height, 1u)),
        0.035f, ambientScale);
    ubo.sunColorAndHour = glm::vec4(targets.sunRadiance, targets.effectiveTodHour);
    ubo.skyColorAndFactor = glm::vec4(targets.skyRadiance,
                                      (fc.settings && fc.settings->enableTod) ? 1.0f : 0.0f);
    const bool inTexLab = fc.scene && fc.scene->HasPbrLabMaterials();
    const bool refPbrReady = inTexLab && fc.scene->IsReferencePbrResident();
    const bool texSplitActive = refPbrReady && fc.settings && fc.settings->texSplitCompare &&
                                (fc.settings->debugView == DebugViewMode::SplitCompare);
    const bool texErrActive = refPbrReady && fc.settings &&
                              (fc.settings->debugView == DebugViewMode::CompressionError);
    ubo.texCompareParams = glm::vec4(
        texSplitActive ? 1.0f : 0.0f,
        fc.settings ? fc.settings->splitPosition : 0.5f,
        texErrActive ? 1.0f : 0.0f,
        fc.settings ? fc.settings->normalMapStrength : 1.0f);
    rhi::UpdateBuffer(*fc.ctx, mFrameUbos[fi], &ubo, sizeof(ubo));

    // Upload per-object transform & material SSBO
    const auto& objs = fc.scene->GetObjects();
    uint32_t objCount = static_cast<uint32_t>(std::min<size_t>(objs.size(), kMaxObjects));
    auto* dstObjs = static_cast<ObjectGpuData*>(mObjectSsbos[fi].mapped);
    for (uint32_t i = 0; i < objCount; ++i) {
        dstObjs[i].model = objs[i].model;
        dstObjs[i].prevModel = objs[i].prevModel;
        dstObjs[i].baseColor = objs[i].material.baseColor;
        dstObjs[i].pbrParams = {objs[i].material.roughness, objs[i].material.metallic,
                                objs[i].material.emissive, static_cast<float>(objs[i].material.textureIndex)};
        dstObjs[i].extraParams = {static_cast<float>(objs[i].material.pbrArrayIndex),
                                  objs[i].material.normalStrength, 0.0f, 0.0f};
    }
    vmaFlushAllocation(fc.ctx->GetAllocator(), mObjectSsbos[fi].allocation, 0, sizeof(ObjectGpuData) * objCount);

    VkClearValue clears[5]{};
    clears[0].color = {{targets.skyClearColor.r, targets.skyClearColor.g, targets.skyClearColor.b, 1.0f}};
    clears[1].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    clears[2].color = {{0.0f, 1.0f, 0.0f, 1.0f}};
    clears[3].color = {{0.0f, 0.0f, -1.0f, -1.0f}}; // xy = motion(0,0), zw = invalid UV2 (-1,-1) for sky
    clears[4].depthStencil = {0.0f, 0}; // Reversed-Z far = 0.0

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = mRenderPass;
    rpbi.framebuffer = mFramebuffer;
    rpbi.renderArea = {{0, 0}, targets.renderExtent};
    rpbi.clearValueCount = 5;
    rpbi.pClearValues = clears;

    vkCmdBeginRenderPass(fc.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(targets.renderExtent.width),
                  static_cast<float>(targets.renderExtent.height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, targets.renderExtent};
    vkCmdSetViewport(fc.cmd, 0, 1, &vp);
    vkCmdSetScissor(fc.cmd, 0, 1, &scissor);

    VkPipeline activePipe = mPipeline;
    VkPipelineLayout activeLayout = mPipelineLayout;
    VkDescriptorSet inlineSet = VK_NULL_HANDLE;
    const bool wantNtcInline =
        !forceReference && fc.scene && fc.scene->HasPbrLabMaterials() &&
        fc.scene->GetActiveTexCompressionMode() == TextureCompressionMode::NtcInline &&
        mNtcInlineQualityBound;
    if (wantNtcInline) {
        const bool allowFp16 = !fc.settings || fc.settings->useFp16Hint;
        const bool wantFast32 = fc.settings && fc.settings->ntcInlineFast32 &&
                                mNtcInlineFast32Bound && allowFp16 &&
                                (mNtcInlineFast32Fp16Pipeline != VK_NULL_HANDLE);
        if (wantFast32) {
            activePipe = mNtcInlineFast32Fp16Pipeline;
            activeLayout = mNtcInlinePipelineLayout;
            inlineSet = mNtcInlineDescSetFast32;
        } else if (allowFp16 && mNtcInlineFp16Pipeline != VK_NULL_HANDLE) {
            activePipe = mNtcInlineFp16Pipeline;
            activeLayout = mNtcInlinePipelineLayout;
            inlineSet = mNtcInlineDescSetQuality;
        } else if (mNtcInlineFp32Pipeline != VK_NULL_HANDLE) {
            activePipe = mNtcInlineFp32Pipeline;
            activeLayout = mNtcInlinePipelineLayout;
            inlineSet = mNtcInlineDescSetQuality;
        }
    }

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, activePipe);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, activeLayout, 0, 1, &mDescSets[fi], 0, nullptr);
    if (inlineSet != VK_NULL_HANDLE) {
        vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, activeLayout, 1, 1, &inlineSet, 0, nullptr);
    }

    const auto& meshes = fc.scene->GetMeshes();
    for (uint32_t i = 0; i < objCount; ++i) {
        const auto& obj = objs[i];
        // Translucent meshes are rendered in Forward TranslucentPass after Opaque GBuffer
        if (obj.material.baseColor.a < 0.99f) continue;
        if (obj.meshIndex >= meshes.size()) continue;
        const auto& mesh = meshes[obj.meshIndex];

        const uint32_t pushVals[2] = {i, forceReference ? 1u : 0u};
        vkCmdPushConstants(fc.cmd, activeLayout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pushVals), pushVals);

        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(fc.cmd, 0, 1, &mesh.vertexBuffer.handle, &offset);
        vkCmdBindIndexBuffer(fc.cmd, mesh.indexBuffer.handle, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(fc.cmd, mesh.indexCount, 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(fc.cmd);

    targets.sceneColor.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets.albedo.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets.normalRoughness.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets.motionVectors.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    targets.depth.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

void GBufferPbrPass::Destroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPipeline) { vkDestroyPipeline(dev, mPipeline, nullptr); mPipeline = VK_NULL_HANDLE; }
    if (mNtcInlineFp32Pipeline) { vkDestroyPipeline(dev, mNtcInlineFp32Pipeline, nullptr); mNtcInlineFp32Pipeline = VK_NULL_HANDLE; }
    if (mNtcInlineFp16Pipeline) { vkDestroyPipeline(dev, mNtcInlineFp16Pipeline, nullptr); mNtcInlineFp16Pipeline = VK_NULL_HANDLE; }
    if (mNtcInlineFast32Fp16Pipeline) { vkDestroyPipeline(dev, mNtcInlineFast32Fp16Pipeline, nullptr); mNtcInlineFast32Fp16Pipeline = VK_NULL_HANDLE; }
    if (mPipelineLayout) { vkDestroyPipelineLayout(dev, mPipelineLayout, nullptr); mPipelineLayout = VK_NULL_HANDLE; }
    if (mNtcInlinePipelineLayout) { vkDestroyPipelineLayout(dev, mNtcInlinePipelineLayout, nullptr); mNtcInlinePipelineLayout = VK_NULL_HANDLE; }
    if (mFramebuffer) { vkDestroyFramebuffer(dev, mFramebuffer, nullptr); mFramebuffer = VK_NULL_HANDLE; }
    if (mRenderPass) { vkDestroyRenderPass(dev, mRenderPass, nullptr); mRenderPass = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mDescLayout) { vkDestroyDescriptorSetLayout(dev, mDescLayout, nullptr); mDescLayout = VK_NULL_HANDLE; }
    if (mNtcInlineDescLayout) { vkDestroyDescriptorSetLayout(dev, mNtcInlineDescLayout, nullptr); mNtcInlineDescLayout = VK_NULL_HANDLE; }
    mNtcInlineDescSetQuality = VK_NULL_HANDLE;
    mNtcInlineDescSetFast32 = VK_NULL_HANDLE;
    mNtcInlineQualityBound = false;
    mNtcInlineFast32Bound = false;
    for (auto& u : mFrameUbos) rhi::DestroyBuffer(ctx, u);
    for (auto& s : mObjectSsbos) rhi::DestroyBuffer(ctx, s);
}

} // namespace mnr
