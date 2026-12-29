#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

// Mobile-friendly D16_Unorm Directional Shadow Map pass (UE5 Mobile / Unity URP style)
class ShadowMapPass : public IRenderPass {
public:
    static constexpr uint32_t kMaxObjects = 2048;

    const char* GetName() const override { return "ShadowMapPass (D16 PCF)"; }
    glm::vec4 GetDebugColor() const override { return {0.42f, 0.38f, 0.72f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->enableShadows;
    }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    static void UpdateSceneLighting(const Scene& scene, const RenderSettings& settings, RenderTargets& targets);

private:
    struct ShadowUboGpu {
        glm::mat4 lightViewProj;
    };
    struct ShadowObjGpu {
        glm::mat4 model;
    };

    rhi::BindGroupLayoutHandle mBindLayout;
    rhi::BindGroupHandle mBindGroups[kMaxFramesInFlight]{};
    rhi::PipelineHandle mPipeline;
    rhi::BufferHandle mUbos[kMaxFramesInFlight]{};
    rhi::BufferHandle mObjSsbos[kMaxFramesInFlight]{};
};

} // namespace mnr
