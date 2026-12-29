#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

class CompositePass : public IRenderPass {
public:
    const char* GetName() const override { return "CompositeAndUIPass"; }
    glm::vec4 GetDebugColor() const override { return {0.20f, 0.65f, 0.95f, 1.0f}; }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

private:
    struct PushConstants {
        glm::vec4 params;          // x=debugView, y=splitPos, z=exposure, w=resolvedActive
        glm::vec4 jitterAndScreen; // xy=jitterUv, z=displayWidth, w=displayHeight
        glm::vec4 loupeParams;     // xy=loupeCenterUv, z=loupeZoom (<=1 disabled), w=splitMode
        glm::vec4 postParams;      // x=bloomIntensity, y=tonemapMode, z=vignette, w=postEnabled
    };

    bool BuildPipeline(rhi::IRhiDevice& device, rhi::Format outputFormat);
    void UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets);

    rhi::Format mCurrentFormat = rhi::Format::Undefined;
    rhi::BindGroupLayoutHandle mBindLayout;
    // Per-frame-slot sets: [frameIndex][0=neuralHistory0, 1=neuralHistory1, 2=neuralOutput]
    rhi::BindGroupHandle mBindGroups[kMaxFramesInFlight][3]{};
    rhi::TextureHandle mBoundCustomTex[kMaxFramesInFlight][3]{};
    rhi::PipelineHandle mPipeline;
};

} // namespace mnr
