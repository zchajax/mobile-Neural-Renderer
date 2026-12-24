#pragma once

#include "render_graph/RenderPass.h"
#include <vector>

namespace mnr {

class CompositePass : public IRenderPass {
public:
    const char* GetName() const override { return "CompositeAndUIPass"; }
    glm::vec4 GetDebugColor() const override { return {0.20f, 0.65f, 0.95f, 1.0f}; }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

    // Must be called after swapchain creation/resize (or with headlessColor view in headless mode)
    void SetOutputViews(VulkanContext& ctx, const std::vector<VkImageView>& views, VkExtent2D extent);
    VkRenderPass GetRenderPass() const { return mRenderPass; }

private:
    struct PushConstants {
        glm::vec4 params;          // x=debugView, y=splitPos, z=exposure, w=resolvedActive
        glm::vec4 jitterAndScreen; // xy=jitterUv, z=displayWidth, w=displayHeight
        glm::vec4 loupeParams;     // xy=loupeCenterUv, z=loupeZoom (<=1 disabled), w=0
        glm::vec4 postParams;      // x=bloomIntensity, y=tonemapMode, z=vignette, w=postEnabled
    };

    void CreateRenderPass(VulkanContext& ctx, VkFormat outputFormat, bool headless);
    void UpdateDescriptors(VulkanContext& ctx, const RenderTargets& targets);
    void DestroyFramebuffers(VulkanContext& ctx);

    VkRenderPass mRenderPass = VK_NULL_HANDLE;
    VkFormat mCurrentFormat = VK_FORMAT_UNDEFINED;
    std::vector<VkFramebuffer> mFramebuffers;
    VkDescriptorSetLayout mDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    // 3 sets: [0]=neuralHistory[0], [1]=neuralHistory[1], [2]=neuralOutput
    VkDescriptorSet mDescSets[3]{};
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkPipeline mPipeline = VK_NULL_HANDLE;
};

} // namespace mnr
