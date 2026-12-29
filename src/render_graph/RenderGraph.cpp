#include "render_graph/RenderGraph.h"
#include "core/Log.h"

namespace mnr {

bool RenderGraph::InitializeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) {
    for (size_t i = 0; i < mPasses.size(); ++i) {
        if (!mPasses[i]->Initialize(device, targets, outputFormat)) {
            MNR_LOG_ERROR("RenderGraph: pass '%s' failed to initialize; rolling back initialized passes.",
                          mPasses[i]->GetName());
            for (size_t j = i + 1; j > 0; --j) {
                mPasses[j - 1]->Destroy(device);
            }
            return false;
        }
    }
    return true;
}

void RenderGraph::ResizeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) {
    for (auto& p : mPasses) {
        p->OnResize(device, targets, outputFormat);
    }
}

void RenderGraph::PreFrameAll(FrameContext& fc) {
    for (auto& p : mPasses) {
        // Notify host-sync / async NPU passes (even when disabled) so enabled -> disabled transitions flush cleanly.
        if (IHostSyncPass* hs = p->GetHostSyncInterface()) {
            hs->OnPreFrame(fc);
        }
    }
}

bool RenderGraph::ExecuteAll(FrameContext& fc) {
    for (auto& p : mPasses) {
        if (!p->IsEnabled(fc)) continue;

        if (IHostSyncPass* hs = p->GetHostSyncInterface(); hs && hs->NeedsHostSync(fc) && fc.flushAndRestartCmdFn) {
            std::string packLabel = std::string(p->GetName()) + " [Pack]";
            fc.cmd->BeginDebugLabel(packLabel.c_str(), p->GetDebugColor());
            uint32_t sPack = fc.cmd->BeginTimestampScope(fc.frameIndex, packLabel);
            hs->RecordPreHostSync(fc);
            fc.cmd->EndTimestampScope(fc.frameIndex, sPack);
            fc.cmd->EndDebugLabel();

            // Submit GPU work up to Pack, wait fence, execute NPU/ONNX synchronously, then continue command list
            bool preBatchCompleted = false;
            if (!fc.flushAndRestartCmdFn(&preBatchCompleted)) {
                MNR_LOG_ERROR("RenderGraph: mid-frame GPU flush failed before host sync in pass '%s' (preBatchCompleted=%d); aborting frame.",
                              p->GetName(), preBatchCompleted ? 1 : 0);
                hs->OnHostSyncFlushFailed(fc, preBatchCompleted);
                return false;
            }
            hs->ExecuteHostSync(fc);

            std::string applyLabel = std::string(p->GetName()) + " [Apply]";
            fc.cmd->BeginDebugLabel(applyLabel.c_str(), p->GetDebugColor());
            uint32_t sApply = fc.cmd->BeginTimestampScope(fc.frameIndex, applyLabel);
            hs->RecordPostHostSync(fc);
            fc.cmd->EndTimestampScope(fc.frameIndex, sApply);
            fc.cmd->EndDebugLabel();
            continue;
        }

        fc.cmd->BeginDebugLabel(p->GetName(), p->GetDebugColor());
        uint32_t scope = fc.cmd->BeginTimestampScope(fc.frameIndex, p->GetName());

        p->Execute(fc);

        fc.cmd->EndTimestampScope(fc.frameIndex, scope);
        fc.cmd->EndDebugLabel();
    }
    return true;
}

void RenderGraph::DestroyAll(rhi::IRhiDevice& device) {
    for (auto it = mPasses.rbegin(); it != mPasses.rend(); ++it) {
        (*it)->Destroy(device);
    }
    mPasses.clear();
}

} // namespace mnr
