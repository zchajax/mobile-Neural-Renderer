#include "render_graph/RenderGraph.h"
#include "rhi/VulkanContext.h"

namespace mnr {

void RenderGraph::InitializeAll(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) {
    for (auto& p : mPasses) {
        p->Initialize(ctx, targets, outputFormat);
    }
}

void RenderGraph::ResizeAll(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) {
    for (auto& p : mPasses) {
        p->OnResize(ctx, targets, outputFormat);
    }
}

void RenderGraph::ExecuteAll(FrameContext& fc, GpuProfiler& profiler) {
    for (auto& p : mPasses) {
        if (!p->IsEnabled(fc)) continue;

        fc.ctx->BeginDebugLabel(fc.cmd, p->GetName(), p->GetDebugColor());
        uint32_t scope = profiler.BeginScope(fc.cmd, fc.frameIndex, p->GetName());

        p->Execute(fc);

        profiler.EndScope(fc.cmd, fc.frameIndex, scope);
        fc.ctx->EndDebugLabel(fc.cmd);
    }
}

void RenderGraph::DestroyAll(VulkanContext& ctx) {
    for (auto it = mPasses.rbegin(); it != mPasses.rend(); ++it) {
        (*it)->Destroy(ctx);
    }
    mPasses.clear();
}

} // namespace mnr
