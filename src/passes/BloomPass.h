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

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

private:
    struct PrefilterPush {
        glm::vec4 bloomSizeInvSize;
        glm::vec4 params; // x=threshold, y=knee, z=clampMax
    };
    struct BlurPush {
        glm::vec4 bloomSizeInvSize;
        glm::vec4 direction;
    };

    void UpdateStaticSamplers(rhi::IRhiDevice& device, const RenderTargets& targets);

    rhi::BindGroupLayoutHandle mBindLayout;
    rhi::BindGroupHandle mPrefilterGroups[kMaxFramesInFlight]{};
    rhi::BindGroupHandle mBlurGroups[kMaxFramesInFlight][2]{};
    rhi::TextureHandle mBoundPrefilterSrc[kMaxFramesInFlight]{};
    rhi::TextureHandle mBoundPrefilterDst[kMaxFramesInFlight]{};
    rhi::TextureHandle mBoundBlurSrc[kMaxFramesInFlight][2]{};
    rhi::TextureHandle mBoundBlurDst[kMaxFramesInFlight][2]{};
    rhi::PipelineHandle mPrefilterPipeline;
    rhi::PipelineHandle mBlurPipeline;
};

} // namespace mnr
