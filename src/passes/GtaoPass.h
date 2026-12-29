#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

// Mobile Horizon-Based Ground-Truth Ambient Occlusion (UE5 Mobile XeGTAO / Jimenez 2016)
class GtaoPass final : public IRenderPass {
public:
    const char* GetName() const override { return "GtaoPass (Mobile GTAO)"; }
    glm::vec4 GetDebugColor() const override { return {0.42f, 0.52f, 0.95f, 1.0f}; }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

private:
    struct GtaoUboGpu {
        glm::mat4 view;
        glm::vec4 projUnproj;
        glm::vec4 depthUnproj;
        glm::vec4 renderSizeInvSize;
        glm::vec4 params;
        glm::vec4 flags;
        glm::vec4 aoRawSizeInvSize;
    };

    void UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets);

    rhi::BindGroupLayoutHandle mGtaoBindLayout;
    rhi::BindGroupLayoutHandle mDenoiseBindLayout;
    rhi::BindGroupHandle mGtaoGroups[kMaxFramesInFlight]{};
    rhi::BindGroupHandle mDenoiseGroups[kMaxFramesInFlight]{};
    rhi::PipelineHandle mGtaoPipeline;
    rhi::PipelineHandle mDenoisePipeline;
    rhi::BufferHandle mUbos[kMaxFramesInFlight]{};
    glm::vec2 mPrevJitterUv{0.0f};
};

} // namespace mnr
