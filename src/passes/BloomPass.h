#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

// Mobile Quarter-Resolution Compute Bloom (Karis Prefilter + Separable 5-tap H/V Blur)
class BloomPass : public IRenderPass {
public:
    const char* GetName() const override { return "BloomPass (Mobile 1/4 Res)"; }
    glm::vec4 GetDebugColor() const override { return {0.98f, 0.78f, 0.24f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->enablePostProcess && fc.settings->enableBloom;
    }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

private:
    struct PrefilterPush {
        glm::vec4 bloomSizeInvSize;
        glm::vec4 params; // x=threshold, y=knee, z=clampMax
    };
    struct BlurPush {
        glm::vec4 bloomSizeInvSize;
        glm::vec4 direction;
    };

    void UpdateDescriptors(VulkanContext& ctx, const RenderTargets& targets);

    VkDescriptorSetLayout mDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    // Prefilter sets for 4 possible HDR input sources: [0]=hist0, [1]=hist1, [2]=neuralOutput, [3]=sceneColor
    VkDescriptorSet mPrefilterSets[4]{};
    // Blur sets: [0]=ping->pong (H), [1]=pong->ping (V)
    VkDescriptorSet mBlurSets[2]{};
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkPipeline mPrefilterPipeline = VK_NULL_HANDLE;
    VkPipeline mBlurPipeline = VK_NULL_HANDLE;
};

} // namespace mnr
