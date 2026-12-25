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

void RenderGraph::PreFrameAll(FrameContext& fc) {
    for (auto& p : mPasses) {
        // Always notify passes (even when currently disabled) so stateful async NPU passes
        // observe enabled -> disabled transitions and flush/reset their pipeline cleanly.
        p->OnPreFrame(fc);
    }
}

void RenderGraph::ExecuteAll(FrameContext& fc, GpuProfiler& profiler) {
    for (auto& p : mPasses) {
        if (!p->IsEnabled(fc)) continue;

        if (p->NeedsHostSync(fc) && fc.flushAndRestartCmdFn) {
            std::string packLabel = std::string(p->GetName()) + " [Pack]";
            fc.ctx->BeginDebugLabel(fc.cmd, packLabel.c_str(), p->GetDebugColor());
            uint32_t sPack = profiler.BeginScope(fc.cmd, fc.frameIndex, packLabel.c_str());
            p->RecordPreHostSync(fc);
            profiler.EndScope(fc.cmd, fc.frameIndex, sPack);
            fc.ctx->EndDebugLabel(fc.cmd);

            // Submit GPU work up to Pack, wait fence, execute NPU/ONNX synchronously, then continue command buffer
            fc.flushAndRestartCmdFn();
            p->ExecuteHostSync(fc);

            std::string applyLabel = std::string(p->GetName()) + " [Apply]";
            fc.ctx->BeginDebugLabel(fc.cmd, applyLabel.c_str(), p->GetDebugColor());
            uint32_t sApply = profiler.BeginScope(fc.cmd, fc.frameIndex, applyLabel.c_str());
            p->RecordPostHostSync(fc);
            profiler.EndScope(fc.cmd, fc.frameIndex, sApply);
            fc.ctx->EndDebugLabel(fc.cmd);
            continue;
        }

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
