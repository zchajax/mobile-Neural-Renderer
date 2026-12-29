#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

class NeuralMaterialMlpPass : public IRenderPass {
public:
    const char* GetName() const override { return "NeuralMaterialMlpPass (Inline MLP)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.55f, 0.15f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->neuralMode == NeuralMode::InlineMaterialMlp;
    }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    void BindWeightBuffer(rhi::IRhiDevice& device, rhi::BufferHandle weightBuf);

private:
    struct PushConstants {
        glm::vec4 displaySizeInvSize;
        glm::vec4 params; // x = neuralStrength
    };

    void UpdateTargetDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets);

    rhi::BindGroupLayoutHandle mBindLayout;
    rhi::BindGroupHandle mBindGroups[kMaxFramesInFlight]{};
    rhi::TextureHandle mBoundOutTex[kMaxFramesInFlight]{};
    rhi::PipelineHandle mPipeline;
};

} // namespace mnr
