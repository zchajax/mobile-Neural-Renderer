#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

class NeuralUpscalePass : public IRenderPass {
public:
    const char* GetName() const override { return "NeuralUpscalePass (NSS)"; }
    glm::vec4 GetDebugColor() const override { return {0.85f, 0.35f, 0.95f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->neuralMode == NeuralMode::TemporalUpscale;
    }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

    void BindWeightBuffer(VulkanContext& ctx, const GpuBuffer& weightBuf);

private:
    struct PushConstants {
        glm::vec4 renderSizeInvSize;
        glm::vec4 displaySizeInvSize;
        glm::vec4 params;     // x=historyValid, y=neuralStrength, z=temporalBlend, w=jitterX
        glm::vec4 jitterYPad; // x=jitterY
    };

    void UpdateTargetDescriptors(VulkanContext& ctx, const RenderTargets& targets);

    VkDescriptorSetLayout mDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkDescriptorSet mDescSets[2]{}; // [0]: reads hist[1], writes hist[0]; [1]: reads hist[0], writes hist[1]
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkPipeline mPipeline = VK_NULL_HANDLE;
    VkPipeline mPipelineFp16 = VK_NULL_HANDLE;
};

} // namespace mnr
