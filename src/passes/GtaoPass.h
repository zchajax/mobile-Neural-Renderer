#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

// Mobile Horizon-Based Ground-Truth Ambient Occlusion (UE5 Mobile XeGTAO / Jimenez 2016):
// - Runs after GBufferPbrPass and before NeuralGiPass
// - Outputs denoised R8_UNORM visibility into targets.aoBuffer (1 byte/pixel mobile-friendly!)
// - When NeuralGiPass is active, NeuralGiPass applies physically pure Jimenez Multi-Bounce AO
//   exclusively to indirect GI (zero darkening of direct sunlight!).
class GtaoPass final : public IRenderPass {
public:
    const char* GetName() const override { return "GtaoPass (Mobile GTAO)"; }
    glm::vec4 GetDebugColor() const override { return {0.42f, 0.52f, 0.95f, 1.0f}; }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

private:
    struct GtaoUboGpu {
        glm::mat4 view;
        glm::vec4 projUnproj;        // xy = 2 / proj[0][0], 2 / proj[1][1]; zw = (-1 + proj[2][0]) / proj[0][0], (-1 + proj[2][1]) / proj[1][1]
        glm::vec4 depthUnproj;       // x = proj[3][2], y = proj[2][2], zw = currJitterUv - prevJitterUv
        glm::vec4 renderSizeInvSize; // xy = renderExtent, zw = 1 / renderExtent
        glm::vec4 params;            // x = worldRadius, y = intensityPower, z = projScaleY, w = reserved
        glm::vec4 flags;             // x = applyToSceneColorDirect, y = historyValid, z = halfResEnabled, w = unused
        glm::vec4 aoRawSizeInvSize;  // xy = aoRawActiveExtent (half or full), zw = 1 / aoRawActiveExtent
    };

    void UpdateDescriptors(VulkanContext& ctx, const RenderTargets& targets);

    VkDescriptorSetLayout mGtaoDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout mDenoiseDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkDescriptorSet mGtaoSets[kMaxFramesInFlight]{};
    VkDescriptorSet mDenoiseSets[kMaxFramesInFlight]{};

    VkPipelineLayout mGtaoPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout mDenoisePipeLayout = VK_NULL_HANDLE;
    VkPipeline mGtaoPipeline = VK_NULL_HANDLE;
    VkPipeline mDenoisePipeline = VK_NULL_HANDLE;

    GpuBuffer mUbos[kMaxFramesInFlight]{};
    glm::vec2 mPrevJitterUv{0.0f};
};

} // namespace mnr
