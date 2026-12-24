#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

// Mobile-friendly D16_UNORM Directional Shadow Map pass (UE5 Mobile / Unity URP style)
class ShadowMapPass : public IRenderPass {
public:
    static constexpr uint32_t kMaxObjects = 2048;

    const char* GetName() const override { return "ShadowMapPass (D16 PCF)"; }
    glm::vec4 GetDebugColor() const override { return {0.42f, 0.38f, 0.72f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->enableShadows;
    }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

    static void UpdateSceneLighting(const Scene& scene, const RenderSettings& settings, RenderTargets& targets);

private:
    struct ShadowUboGpu {
        glm::mat4 lightViewProj;
    };
    struct ShadowObjGpu {
        glm::mat4 model;
    };

    void CreateRenderPass(VulkanContext& ctx, const RenderTargets& targets);
    void CreateFramebuffer(VulkanContext& ctx, const RenderTargets& targets);

    VkRenderPass mRenderPass = VK_NULL_HANDLE;
    VkFramebuffer mFramebuffer = VK_NULL_HANDLE;
    VkDescriptorSetLayout mDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkDescriptorSet mDescSets[kMaxFramesInFlight]{};
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkPipeline mPipeline = VK_NULL_HANDLE;
    GpuBuffer mUbos[kMaxFramesInFlight]{};
    GpuBuffer mObjSsbos[kMaxFramesInFlight]{};
};

} // namespace mnr
