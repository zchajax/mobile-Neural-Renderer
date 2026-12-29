#include "render_graph/RenderGraph.h"
#include "core/Log.h"

#include <algorithm>

namespace mnr {

void RenderGraph::SortPasses() {
    if (mSorted && mOrderedView.size() == mSlots.size()) return;
    std::stable_sort(mSlots.begin(), mSlots.end(), [](const PassSlot& a, const PassSlot& b) {
        if (a.stage != b.stage) return static_cast<uint8_t>(a.stage) < static_cast<uint8_t>(b.stage);
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.insertionOrder < b.insertionOrder;
    });
    mOrderedView.clear();
    mOrderedView.reserve(mSlots.size());
    for (const auto& s : mSlots) {
        mOrderedView.push_back(s.pass.get());
    }
    mSorted = true;
}

const std::vector<IRenderPass*>& RenderGraph::GetOrderedPasses() {
    SortPasses();
    return mOrderedView;
}

bool RenderGraph::InitializeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) {
    SortPasses();
    for (size_t i = 0; i < mSlots.size(); ++i) {
        if (!mSlots[i].pass->Initialize(device, targets, outputFormat)) {
            MNR_LOG_ERROR("RenderGraph: pass '%s' failed to initialize; rolling back initialized passes.",
                          mSlots[i].pass->GetName());
            for (size_t j = i + 1; j > 0; --j) {
                mSlots[j - 1].pass->Destroy(device);
            }
            return false;
        }
    }
    return true;
}

void RenderGraph::ResizeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) {
    SortPasses();
    for (auto& s : mSlots) {
        s.pass->OnResize(device, targets, outputFormat);
    }
}

void RenderGraph::PreFrameAll(FrameContext& fc) {
    SortPasses();
    for (auto& s : mSlots) {
        if (fc.Failed()) break;
        // Notify host-sync / async NPU passes (even when disabled) so enabled -> disabled transitions flush cleanly.
        if (IHostSyncPass* hs = s.pass->GetHostSyncInterface()) {
            hs->OnPreFrame(fc);
        }
    }
}

bool RenderGraph::ExecuteAll(FrameContext& fc) {
    SortPasses();
    const char* passName = "frame setup";
    if (!fc.device || !fc.cmd || fc.frameIndex >= kMaxFramesInFlight) {
        fc.Fail("invalid device, command list or frame slot");
    } else if (!fc.backbufferTexture.IsValid() || fc.backbufferIndex >= fc.device->GetSwapchainImageCount()) {
        fc.Fail("invalid backbuffer");
    }

    for (auto& s : mSlots) {
        auto& p = s.pass;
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
    for (auto it = mSlots.rbegin(); it != mSlots.rend(); ++it) {
        it->pass->Destroy(device);
    }
    mSlots.clear();
    mOrderedView.clear();
    mNextOrder = 0;
    mSorted = true;
}

} // namespace mnr
