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

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    void BindWeightBuffer(rhi::IRhiDevice& device, rhi::BufferHandle weightBuf);

private:
    struct PushConstants {
        glm::vec4 renderSizeInvSize;
        glm::vec4 displaySizeInvSize;
        glm::vec4 params;     // x=historyValid, y=neuralStrength, z=temporalBlend, w=jitterX
        glm::vec4 jitterYPad; // x=jitterY
    };

    void UpdateTargetDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets);

    rhi::BindGroupLayoutHandle mBindLayout;
    rhi::BindGroupHandle mBindGroups[kMaxFramesInFlight]{};
    rhi::TextureHandle mBoundReadHist[kMaxFramesInFlight]{};
    rhi::TextureHandle mBoundWriteHist[kMaxFramesInFlight]{};
    rhi::PipelineHandle mPipeline;
    rhi::PipelineHandle mPipelineFp16;
};

} // namespace mnr
