#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

class GBufferPbrPass : public IRenderPass {
public:
    static constexpr uint32_t kMaxObjects = 2048;

    const char* GetName() const override { return "GBufferPbrPass"; }
    glm::vec4 GetDebugColor() const override { return {0.20f, 0.75f, 0.45f, 1.0f}; }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void ExecuteWithMode(FrameContext& fc, bool forceReference);
    void Destroy(VulkanContext& ctx) override;

    void UpdateSceneTextures(VulkanContext& ctx, const Scene& scene, VkSampler repeatSampler);
    void UpdateShadowDescriptor(VulkanContext& ctx, const RenderTargets& targets);

private:
    struct FrameUniformsGpu {
        glm::mat4 viewProjJittered;
        glm::mat4 viewProjUnjittered;
        glm::mat4 prevViewProjUnjittered;
        glm::mat4 lightViewProj;
        glm::vec4 cameraPosTime;
        glm::vec4 renderSizeInvSize;
        glm::vec4 displaySizeInvSize;
        glm::vec4 jitterParams;
        glm::vec4 sunDirIntensity;
        glm::vec4 mipAndSceneParams;
        glm::vec4 shadowTexelSize;
        glm::vec4 sunColorAndHour;
        glm::vec4 skyColorAndFactor;
        glm::vec4 texCompareParams; // x=texSplitActive, y=splitPos, z=texErrorHeatmap, w=normalMapStrength
    };

    struct ObjectGpuData {
        glm::mat4 model;
        glm::mat4 prevModel;
        glm::vec4 baseColor;
        glm::vec4 pbrParams;   // roughness, metallic, emissive, textureIndex
        glm::vec4 extraParams; // pbrArrayIndex (-1 legacy), normalStrength, 0, 0
    };

    void CreateRenderPass(VulkanContext& ctx, const RenderTargets& targets);
    void CreateFramebuffer(VulkanContext& ctx, const RenderTargets& targets);

    VkRenderPass mRenderPass = VK_NULL_HANDLE;
    VkFramebuffer mFramebuffer = VK_NULL_HANDLE;
    VkDescriptorSetLayout mDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout mNtcInlineDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkDescriptorSet mDescSets[kMaxFramesInFlight]{};
    VkDescriptorSet mNtcInlineDescSetQuality = VK_NULL_HANDLE;
    VkDescriptorSet mNtcInlineDescSetFast32 = VK_NULL_HANDLE;
    bool mNtcInlineQualityBound = false;
    bool mNtcInlineFast32Bound = false;
    VkPipelineLayout mPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout mNtcInlinePipelineLayout = VK_NULL_HANDLE;
    VkPipeline mPipeline = VK_NULL_HANDLE;
    VkPipeline mNtcInlineFp32Pipeline = VK_NULL_HANDLE;
    VkPipeline mNtcInlineFp16Pipeline = VK_NULL_HANDLE;
    VkPipeline mNtcInlineFast32Fp16Pipeline = VK_NULL_HANDLE;
    GpuBuffer mFrameUbos[kMaxFramesInFlight]{};
    GpuBuffer mObjectSsbos[kMaxFramesInFlight]{};
};

} // namespace mnr
