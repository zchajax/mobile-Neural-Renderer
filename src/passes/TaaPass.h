#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

// Standalone Mobile TAA Pass (UE5 Mobile / Unity URP style):
// Runs when enableTaa == true and NeuralMode != TemporalUpscale (reuses targets.neuralHistory[0..1]).
class TaaPass : public IRenderPass {
public:
    const char* GetName() const override { return "TaaPass (Mobile TAA)"; }
    glm::vec4 GetDebugColor() const override { return {0.45f, 0.78f, 0.98f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->enableTaa &&
               fc.settings->neuralMode != NeuralMode::TemporalUpscale;
    }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

private:
    struct PushConstants {
        glm::vec4 renderSizeInvSize;
        glm::vec4 displaySizeInvSize;
        glm::vec4 params; // x=historyValid, y=blendMax, z=jitterUv.x, w=jitterUv.y
    };

    void UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets);

    rhi::BindGroupLayoutHandle mBindLayout;
    // 4 sets: [0..1] = source sceneColor (ping 0/1), [2..3] = source neuralOutput (ping 0/1)
    rhi::BindGroupHandle mBindGroups[4]{};
    rhi::PipelineHandle mPipeline;
};

} // namespace mnr
