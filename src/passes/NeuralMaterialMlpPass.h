#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

class NeuralMaterialMlpPass : public IRenderPass {
public:
    const char* GetName() const override { return "NeuralMaterialMlpPass (Inline MLP)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.55f, 0.15f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->neuralMode == NeuralMode::InlineMaterialMlp;
    }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

    void BindWeightBuffer(VulkanContext& ctx, const GpuBuffer& weightBuf);

private:
    struct PushConstants {
        glm::vec4 displaySizeInvSize;
        glm::vec4 params; // x = neuralStrength
    };

    void UpdateTargetDescriptors(VulkanContext& ctx, const RenderTargets& targets);

    VkDescriptorSetLayout mDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkDescriptorSet mDescSet = VK_NULL_HANDLE;
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkPipeline mPipeline = VK_NULL_HANDLE;
};

} // namespace mnr
