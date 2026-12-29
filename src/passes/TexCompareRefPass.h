#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

class GBufferPbrPass;
class GtaoPass;
class IblPass;

// Graph-managed Reference View pass for TexLab A/B texture compression comparison.
// Runs immediately after ShadowMapPass (reusing the freshly rendered shadow map),
// executes GBuffer + GTAO + IBL with RenderViewRole::TexCompareRef and read-only
// temporal history (allowHistoryWrite = false), and copies the lit result into
// targets.referenceColor without touching targets.indirectGi or temporal history.
class TexCompareRefPass final : public IRenderPass {
public:
    const char* GetName() const override { return "TexCompareRefPass"; }
    glm::vec4 GetDebugColor() const override { return {0.65f, 0.45f, 0.90f, 1.0f}; }
    bool IsEnabled(const FrameContext& fc) const override;

    void SetSubPasses(GBufferPbrPass* gbuffer, GtaoPass* gtao, IblPass* ibl) {
        mGBufferPass = gbuffer;
        mGtaoPass = gtao;
        mIblPass = ibl;
    }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

private:
    GBufferPbrPass* mGBufferPass = nullptr;
    GtaoPass* mGtaoPass = nullptr;
    IblPass* mIblPass = nullptr;
};

} // namespace mnr
