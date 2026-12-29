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
        if (fc.Failed()) break;
        // Notify host-sync / async NPU passes (even when disabled) so enabled -> disabled transitions flush cleanly.
        if (IHostSyncPass* hs = p->GetHostSyncInterface()) {
            hs->OnPreFrame(fc);
        }
    }
}

bool RenderGraph::ExecuteAll(FrameContext& fc) {
    const char* passName = "frame setup";
    if (!fc.device || !fc.cmd || fc.frameIndex >= kMaxFramesInFlight) {
        fc.Fail("invalid device, command list or frame slot");
    } else if (!fc.backbufferTexture.IsValid() || fc.backbufferIndex >= fc.device->GetSwapchainImageCount()) {
        fc.Fail("invalid backbuffer");
    }

    for (auto& p : mPasses) {
        if (fc.Failed()) break;
        if (!p->IsEnabled(fc)) continue;

        passName = p->GetName();
        const auto record = [&](const std::string& label, auto execute) {
            fc.cmd->BeginDebugLabel(label.c_str(), p->GetDebugColor());
            const uint32_t scope = fc.cmd->BeginTimestampScope(fc.frameIndex, label);
            execute();
            fc.cmd->EndTimestampScope(fc.frameIndex, scope);
            fc.cmd->EndDebugLabel();
        };

        IHostSyncPass* hs = p->GetHostSyncInterface();
        if (!hs || !hs->NeedsHostSync(fc) || !fc.flushAndRestartCmdFn) {
            record(passName, [&] { p->Execute(fc); });
            continue;
        }

        record(std::string(passName) + " [Pack]", [&] { hs->RecordPreHostSync(fc); });
        // A failed Pack was never submitted; restore pre-batch ownership just as on a failed flush.
        bool preBatchCompleted = false;
        if (fc.Failed() || !fc.flushAndRestartCmdFn(&preBatchCompleted)) {
            fc.Fail(preBatchCompleted ? "command list restart failed after GPU flush" : "pre-host GPU flush failed");
            hs->OnHostSyncFlushFailed(fc, preBatchCompleted);
            break;
        }
        hs->ExecuteHostSync(fc);
        if (fc.Failed()) break;
        record(std::string(passName) + " [Apply]", [&] { hs->RecordPostHostSync(fc); });
    }

    if (fc.Failed()) {
        MNR_LOG_ERROR("RenderGraph: '%s' failed: %s", passName, fc.failureReason.c_str());
        return false;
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
