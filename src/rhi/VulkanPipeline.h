#pragma once

#include "rhi/VulkanContext.h"
#include <string>
#include <vector>

namespace mnr::rhi {

VkShaderModule LoadShaderModule(VulkanContext& ctx, const std::string& spvPath);

struct VkGraphicsPipelineDesc {
    std::string vertSpvPath;
    std::string fragSpvPath;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t colorAttachmentCount = 1;
    bool depthTest = true;
    bool depthWrite = true;
    bool alphaBlend = false;
    VkCompareOp depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL; // Reversed-Z default (UE style)
    VkCullModeFlags cullMode = VK_CULL_MODE_BACK_BIT;
    VkFrontFace frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    std::vector<VkVertexInputBindingDescription> vertexBindings;
    std::vector<VkVertexInputAttributeDescription> vertexAttributes;
};

VkPipeline CreateGraphicsPipeline(VulkanContext& ctx, const VkGraphicsPipelineDesc& desc);

VkPipeline CreateComputePipeline(VulkanContext& ctx, const std::string& compSpvPath,
                                 VkPipelineLayout layout);

VkPipelineLayout CreatePipelineLayout(VulkanContext& ctx,
                                      const std::vector<VkDescriptorSetLayout>& setLayouts,
                                      const std::vector<VkPushConstantRange>& pushConstants = {});

} // namespace mnr::rhi
