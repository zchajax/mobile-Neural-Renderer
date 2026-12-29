#include "rhi/VulkanPipeline.h"
#include "core/FileSystem.h"
#include "core/Log.h"

namespace mnr::rhi {

VkShaderModule LoadShaderModule(VulkanContext& ctx, const std::string& spvPath) {
    std::vector<uint8_t> bytes;
    if (!FileSystem::ReadBinary(spvPath, bytes) || bytes.empty() || (bytes.size() % 4) != 0) {
        MNR_LOG_ERROR("Failed to load SPIR-V shader: %s", spvPath.c_str());
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = bytes.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(bytes.data());

    VkShaderModule mod = VK_NULL_HANDLE;
    VkResult rc = vkCreateShaderModule(ctx.GetDevice(), &ci, nullptr, &mod);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("vkCreateShaderModule failed for %s (%s)", spvPath.c_str(), VkResultToString(rc));
        return VK_NULL_HANDLE;
    }
    return mod;
}

VkPipelineLayout CreatePipelineLayout(VulkanContext& ctx,
                                      const std::vector<VkDescriptorSetLayout>& setLayouts,
                                      const std::vector<VkPushConstantRange>& pushConstants) {
    VkPipelineLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    ci.pSetLayouts = setLayouts.data();
    ci.pushConstantRangeCount = static_cast<uint32_t>(pushConstants.size());
    ci.pPushConstantRanges = pushConstants.data();

    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkResult rc = vkCreatePipelineLayout(ctx.GetDevice(), &ci, nullptr, &layout);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("vkCreatePipelineLayout failed (%s)", VkResultToString(rc));
        return VK_NULL_HANDLE;
    }
    return layout;
}

VkPipeline CreateGraphicsPipeline(VulkanContext& ctx, const VkGraphicsPipelineDesc& desc) {
    VkShaderModule vertMod = LoadShaderModule(ctx, desc.vertSpvPath);
    VkShaderModule fragMod = LoadShaderModule(ctx, desc.fragSpvPath);
    if (!vertMod || !fragMod) {
        if (vertMod) vkDestroyShaderModule(ctx.GetDevice(), vertMod, nullptr);
        if (fragMod) vkDestroyShaderModule(ctx.GetDevice(), fragMod, nullptr);
        return VK_NULL_HANDLE;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertMod;
    stages[0].pName = "main";

    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragMod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = static_cast<uint32_t>(desc.vertexBindings.size());
    vi.pVertexBindingDescriptions = desc.vertexBindings.data();
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(desc.vertexAttributes.size());
    vi.pVertexAttributeDescriptions = desc.vertexAttributes.data();

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = desc.cullMode;
    rs.frontFace = desc.frontFace;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = desc.depthTest ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = desc.depthWrite ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = desc.depthCompareOp;

    std::vector<VkPipelineColorBlendAttachmentState> blendAtts(desc.colorAttachmentCount);
    for (auto& a : blendAtts) {
        a.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (desc.alphaBlend) {
            a.blendEnable = VK_TRUE;
            a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            a.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            a.colorBlendOp = VK_BLEND_OP_ADD;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            a.alphaBlendOp = VK_BLEND_OP_ADD;
        } else {
            a.blendEnable = VK_FALSE;
        }
    }

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = desc.colorAttachmentCount;
    cb.pAttachments = blendAtts.data();

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pci.stageCount = 2;
    pci.pStages = stages;
    pci.pVertexInputState = &vi;
    pci.pInputAssemblyState = &ia;
    pci.pViewportState = &vp;
    pci.pRasterizationState = &rs;
    pci.pMultisampleState = &ms;
    pci.pDepthStencilState = &ds;
    pci.pColorBlendState = &cb;
    pci.pDynamicState = &dyn;
    pci.layout = desc.layout;
    pci.renderPass = desc.renderPass;
    pci.subpass = 0;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult rc = vkCreateGraphicsPipelines(ctx.GetDevice(), VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline);

    vkDestroyShaderModule(ctx.GetDevice(), vertMod, nullptr);
    vkDestroyShaderModule(ctx.GetDevice(), fragMod, nullptr);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("vkCreateGraphicsPipelines failed for (%s, %s): %s",
                      desc.vertSpvPath.c_str(), desc.fragSpvPath.c_str(), VkResultToString(rc));
        return VK_NULL_HANDLE;
    }
    return pipeline;
}

VkPipeline CreateComputePipeline(VulkanContext& ctx, const std::string& compSpvPath,
                                 VkPipelineLayout layout) {
    VkShaderModule compMod = LoadShaderModule(ctx, compSpvPath);
    if (!compMod) return VK_NULL_HANDLE;

    VkComputePipelineCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = compMod;
    pci.stage.pName = "main";
    pci.layout = layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult rc = vkCreateComputePipelines(ctx.GetDevice(), VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline);

    vkDestroyShaderModule(ctx.GetDevice(), compMod, nullptr);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("vkCreateComputePipelines failed for %s: %s",
                      compSpvPath.c_str(), VkResultToString(rc));
        return VK_NULL_HANDLE;
    }
    return pipeline;
}

} // namespace mnr::rhi
