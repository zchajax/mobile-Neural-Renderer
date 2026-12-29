#include "render_graph/RenderGraph.h"
#include "core/Log.h"
#include "core/TelemetrySink.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace mnr {

struct RenderGraphCompileState {
    struct TransientDecl {
        std::string name;
        rhi::TextureDesc desc{};
        uint32_t firstPass = 0;
        uint32_t lastPass = 0;
        bool pinUntilEndOfFrame = false;
    };

    struct PersistentDecl {
        std::string name;
        rhi::TextureDesc desc{};
        glm::vec4 clearColor{0.0f, 0.0f, 0.0f, 1.0f};
        bool clearOnAlloc = true;
        bool forceReset = false;
    };

    struct PassBarriers {
        std::vector<std::pair<std::string, rhi::ResourceState>> texBarriers;
        std::vector<rhi::BufferBarrierDesc> bufBarriers;
    };

    struct DebugViewDecl {
        std::string viewName;
        std::string resourceName;
        DebugVizMode viz = DebugVizMode::HdrTonemap;
        float scale = 1.0f;
    };

    std::vector<TransientDecl> transients;
    std::unordered_map<std::string, size_t> transientIndex;

    std::vector<PersistentDecl> persistents;
    std::unordered_map<std::string, size_t> persistentIndex;

    std::vector<PassBarriers> passBarriers;
    std::vector<std::vector<DebugViewDecl>> passDebugViews;
    std::unordered_set<std::string> pendingPins;
    std::vector<std::string> pinnedDebugReadNames;
    std::string compileError;

    void Reset(size_t passCount) {
        transients.clear();
        transientIndex.clear();
        persistents.clear();
        persistentIndex.clear();
        passBarriers.assign(passCount, {});
        passDebugViews.assign(passCount, {});
        pendingPins.clear();
        pinnedDebugReadNames.clear();
        compileError.clear();
    }

    void ExtendLifetime(const std::string& name, uint32_t passIdx) {
        auto it = transientIndex.find(name);
        if (it != transientIndex.end()) {
            auto& d = transients[it->second];
            d.firstPass = std::min(d.firstPass, passIdx);
            d.lastPass = std::max(d.lastPass, passIdx);
        }
    }
};

RenderGraphBuilder::RenderGraphBuilder(RenderGraphCompileState& state, uint32_t passIdx,
                                       const ResourceBlackboard& blackboard, const DebugViewRegistry* debugViews)
    : mState(state), mPassIdx(passIdx), mBlackboard(blackboard), mDebugViews(debugViews) {}

void RenderGraphBuilder::CreateTransient(const std::string& name,
                                         const rhi::TextureDesc& desc,
                                         rhi::ResourceState initialState) {
    if (name.empty()) {
        if (mState.compileError.empty()) mState.compileError = "CreateTransient: empty resource name";
        return;
    }
    auto it = mState.transientIndex.find(name);
    if (it != mState.transientIndex.end()) {
        auto& existing = mState.transients[it->second];
        if (TexturePoolKey::FromDesc(existing.desc) != TexturePoolKey::FromDesc(desc)) {
            if (mState.compileError.empty()) {
                mState.compileError = "CreateTransient: descriptor mismatch for '" + name + "'";
            }
            return;
        }
        existing.firstPass = std::min(existing.firstPass, mPassIdx);
        existing.lastPass = std::max(existing.lastPass, mPassIdx);
    } else {
        mState.transientIndex[name] = mState.transients.size();
        mState.transients.push_back({name, desc, mPassIdx, mPassIdx, false});
    }
    if (initialState != rhi::ResourceState::Undefined) {
        mState.passBarriers[mPassIdx].texBarriers.emplace_back(name, initialState);
    }
}

void RenderGraphBuilder::AcquirePersistent(const std::string& name,
                                           const rhi::TextureDesc& desc,
                                           const glm::vec4& clearColor,
                                           bool clearOnAlloc,
                                           bool forceReset) {
    if (name.empty()) {
        if (mState.compileError.empty()) mState.compileError = "AcquirePersistent: empty resource name";
        return;
    }
    rhi::TextureDesc effectiveDesc = desc;
    if (clearOnAlloc) {
        if (rhi::IsCompressedFormat(effectiveDesc.format)) {
            if (mState.compileError.empty()) {
                mState.compileError = "AcquirePersistent: cannot clear compressed format for '" + name + "'";
            }
            return;
        }
        if (!rhi::HasFlag(effectiveDesc.usage, rhi::TextureUsage::TransferDst)) {
            effectiveDesc.usage = effectiveDesc.usage | rhi::TextureUsage::TransferDst;
        }
    }
    auto it = mState.persistentIndex.find(name);
    if (it != mState.persistentIndex.end()) {
        auto& existing = mState.persistents[it->second];
        if (TexturePoolKey::FromDesc(existing.desc) != TexturePoolKey::FromDesc(effectiveDesc)) {
            if (mState.compileError.empty()) {
                mState.compileError = "AcquirePersistent: descriptor mismatch for '" + name + "'";
            }
            return;
        }
        existing.forceReset = existing.forceReset || forceReset;
    } else {
        mState.persistentIndex[name] = mState.persistents.size();
        mState.persistents.push_back({name, effectiveDesc, clearColor, clearOnAlloc, forceReset});
    }
}

void RenderGraphBuilder::Read(const std::string& name, rhi::ResourceState state) {
    if (name.empty()) return;
    mState.ExtendLifetime(name, mPassIdx);
    if (state != rhi::ResourceState::Undefined) {
        mState.passBarriers[mPassIdx].texBarriers.emplace_back(name, state);
    }
}

void RenderGraphBuilder::Write(const std::string& name, rhi::ResourceState state) {
    if (name.empty()) return;
    mState.ExtendLifetime(name, mPassIdx);
    if (state != rhi::ResourceState::Undefined) {
        mState.passBarriers[mPassIdx].texBarriers.emplace_back(name, state);
    }
}

void RenderGraphBuilder::AddBufferBarrier(rhi::BufferHandle buf, rhi::BufferBarrierKind kind) {
    mState.passBarriers[mPassIdx].bufBarriers.push_back({buf, kind});
}

void RenderGraphBuilder::PinUntilEndOfFrame(const std::string& name) {
    if (!name.empty()) {
        mState.pendingPins.insert(name);
    }
}

void RenderGraphBuilder::PublishDebugView(const std::string& viewName,
                                          const std::string& resourceName,
                                          DebugVizMode viz,
                                          float scale) {
    if (viewName.empty() || resourceName.empty()) return;
    mState.passDebugViews[mPassIdx].push_back({viewName, resourceName, viz, scale});
    if (mDebugViews && mDebugViews->GetSelectedName() == viewName) {
        PinUntilEndOfFrame(resourceName);
        mState.pinnedDebugReadNames.push_back(resourceName);
    }
}

bool RenderGraphBuilder::HasResource(const std::string& name) const {
    return mState.transientIndex.find(name) != mState.transientIndex.end() ||
           mState.persistentIndex.find(name) != mState.persistentIndex.end() ||
           mBlackboard.HasTexture(name);
}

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
    if (!mUniformArena.Initialize(device)) {
        MNR_LOG_ERROR("RenderGraph: failed to initialize FrameUniformArena.");
        return false;
    }
    for (size_t i = 0; i < mSlots.size(); ++i) {
        if (!mSlots[i].pass->Initialize(device, targets, outputFormat)) {
            MNR_LOG_ERROR("RenderGraph: pass '%s' failed to initialize; rolling back initialized passes.",
                          mSlots[i].pass->GetName());
            for (size_t j = i + 1; j > 0; --j) {
                mSlots[j - 1].pass->Destroy(device);
            }
            mBindGroupCache.PurgeAll(device);
            mUniformArena.Destroy(device);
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

void RenderGraph::PurgeTransientPool(rhi::IRhiDevice& device) {
    mPool.PurgeAll(device);
    mBindGroupCache.PurgeAll(device);
}

void RenderGraph::ReportTelemetry(TelemetrySink& sink) const {
    const auto& st = mPool.GetStats();
    if (st.totalResidentBytes > 0) {
        sink.RecordMemory("RenderGraph", "transient_resident", st.totalResidentBytes);
    }
    if (st.aliasedSavedBytes > 0) {
        sink.RecordMemory("RenderGraph", "transient_aliased_saved", st.aliasedSavedBytes);
    }
    if (mUniformArena.GetTotalAllocatedBytes() > 0) {
        sink.RecordMemory("RenderGraph", "uniform_arena", mUniformArena.GetTotalAllocatedBytes());
    }
    sink.RecordMetric("RenderGraph", "transient_logical_cnt", static_cast<double>(st.logicalTransientCount));
    sink.RecordMetric("RenderGraph", "transient_physical_cnt", static_cast<double>(st.physicalTransientCount));
    sink.RecordMetric("RenderGraph", "uniform_peak_bytes", static_cast<double>(mUniformArena.GetPeakBytes()));
    sink.RecordMetric("RenderGraph", "bg_cache_live", static_cast<double>(mBindGroupCache.GetStats().liveGroups));
}

bool RenderGraph::ExecuteAll(FrameContext& fc) {
    SortPasses();
    const char* passName = "frame setup";
    if (!fc.device || !fc.cmd || fc.frameIndex >= kMaxFramesInFlight) {
        fc.Fail("invalid device, command list or frame slot");
    } else if (!fc.backbufferTexture.IsValid() || fc.backbufferIndex >= fc.device->GetSwapchainImageCount()) {
        fc.Fail("invalid backbuffer");
    }

    if (fc.Failed()) {
        MNR_LOG_ERROR("RenderGraph: '%s' failed: %s", passName, fc.failureReason.c_str());
        return false;
    }

    // 1. Seed per-frame ResourceBlackboard, FrameUniformArena & TransientBindGroupCache
    mBlackboard.BeginFrame();
    if (fc.targets) {
        mBlackboard.SeedFromRenderTargets(*fc.targets, fc.backbufferTexture);
    }
    mUniformArena.BeginFrame(fc.frameIndex);
    mBindGroupCache.BeginFrame(fc.frameIndex);
    fc.blackboard = &mBlackboard;
    fc.uniforms = &mUniformArena;
    fc.bindGroupCache = &mBindGroupCache;

    // 2. Collect enabled passes in deterministic stage order
    std::vector<IRenderPass*> enabledPasses;
    enabledPasses.reserve(mSlots.size());
    for (auto& s : mSlots) {
        if (s.pass->IsEnabled(fc)) {
            enabledPasses.push_back(s.pass.get());
        }
    }

    // 3. Declarative Setup phase
    RenderGraphCompileState compile{};
    compile.Reset(enabledPasses.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(enabledPasses.size()); ++i) {
        RenderGraphBuilder builder(compile, i, mBlackboard, fc.debugViews);
        enabledPasses[i]->Setup(builder, fc);
        if (!compile.compileError.empty()) {
            passName = enabledPasses[i]->GetName();
            fc.Fail(compile.compileError);
            break;
        }
    }

    // Apply order-independent pins (supports PinUntilEndOfFrame / PublishDebugView called before CreateTransient)
    if (!fc.Failed() && !compile.pendingPins.empty()) {
        for (const auto& name : compile.pendingPins) {
            auto it = compile.transientIndex.find(name);
            if (it != compile.transientIndex.end()) {
                compile.transients[it->second].pinUntilEndOfFrame = true;
            }
        }
    }

    // Ensure pinned debug-view textures are transitioned to ShaderRead before the final pass (Composite)
    if (!fc.Failed() && !enabledPasses.empty() && !compile.pinnedDebugReadNames.empty()) {
        auto& lastBarriers = compile.passBarriers.back().texBarriers;
        for (const auto& name : compile.pinnedDebugReadNames) {
            lastBarriers.emplace_back(name, rhi::ResourceState::ShaderRead);
        }
    }

    // 4. Realize transient & persistent resources from TransientTexturePool
    if (!fc.Failed()) {
        mPool.BeginFrame(fc.frameNumber);
        const uint32_t lastFramePass = enabledPasses.empty() ? 0u : static_cast<uint32_t>(enabledPasses.size() - 1);

        for (const auto& td : compile.transients) {
            const uint32_t lastUse = td.pinUntilEndOfFrame ? lastFramePass : td.lastPass;
            rhi::TextureHandle h = mPool.AcquireTransient(*fc.device, td.desc, td.firstPass, lastUse);
            if (!h.IsValid()) {
                passName = "transient pool alloc";
                fc.Fail("failed to allocate transient texture '" + td.name + "'");
                break;
            }
            mBlackboard.PublishTexture(td.name, h);
        }

        if (!fc.Failed()) {
            std::vector<rhi::TextureBarrierDesc> postClearBarriers;
            for (const auto& pd : compile.persistents) {
                bool needsClear = false;
                rhi::TextureHandle h = mPool.AcquirePersistent(*fc.device, pd.name, pd.desc, pd.forceReset, needsClear);
                if (!h.IsValid()) {
                    passName = "persistent pool alloc";
                    fc.Fail("failed to allocate persistent texture '" + pd.name + "'");
                    break;
                }
                mBlackboard.PublishTexture(pd.name, h);
                if (needsClear) {
                    mBlackboard.MarkPersistentReset(pd.name);
                    if (pd.clearOnAlloc) {
                        if (rhi::IsDepthFormat(pd.desc.format)) {
                            fc.cmd->ClearDepthTexture(h, pd.clearColor.r);
                        } else {
                            fc.cmd->ClearColorTexture(h, pd.clearColor);
                        }
                        postClearBarriers.push_back({h, rhi::ResourceState::ShaderRead});
                    }
                }
            }
            if (!fc.Failed() && !postClearBarriers.empty()) {
                fc.cmd->TransitionBatch(postClearBarriers.data(), static_cast<uint32_t>(postClearBarriers.size()));
            }
        }

        // Sync non-owning convenience handles onto RenderTargets for DatasetDumper & legacy inspection
        if (!fc.Failed() && fc.targets) {
            fc.targets->aoRaw            = mBlackboard.GetTexture("Gtao.Raw");
            fc.targets->aoHistory        = mBlackboard.GetTexture("Gtao.History");
            fc.targets->bloomPing        = mBlackboard.GetTexture("Bloom.Ping");
            fc.targets->bloomPong        = mBlackboard.GetTexture("Bloom.Pong");
            fc.targets->indirectGi       = mBlackboard.GetTexture("IndirectGI");
            fc.targets->neuralHistory[0] = mBlackboard.GetTexture("Neural.History0");
            fc.targets->neuralHistory[1] = mBlackboard.GetTexture("Neural.History1");
            fc.targets->neuralOutput     = mBlackboard.GetTexture("Neural.Output");
        }
    }

    // 5. Execute enabled passes with automatic batched pre-pass barriers
    std::vector<rhi::TextureBarrierDesc> resolvedTexBarriers;
    for (uint32_t i = 0; i < static_cast<uint32_t>(enabledPasses.size()); ++i) {
        if (fc.Failed()) break;
        IRenderPass* p = enabledPasses[i];
        passName = p->GetName();

        const auto& pb = compile.passBarriers[i];
        if (!pb.texBarriers.empty() || !pb.bufBarriers.empty()) {
            resolvedTexBarriers.clear();
            resolvedTexBarriers.reserve(pb.texBarriers.size());
            for (const auto& tb : pb.texBarriers) {
                rhi::TextureHandle h = mBlackboard.GetTexture(tb.first);
                if (h.IsValid()) {
                    resolvedTexBarriers.push_back({h, tb.second});
                }
            }
            if (!resolvedTexBarriers.empty() || !pb.bufBarriers.empty()) {
                fc.cmd->TransitionBatch(
                    resolvedTexBarriers.empty() ? nullptr : resolvedTexBarriers.data(),
                    static_cast<uint32_t>(resolvedTexBarriers.size()),
                    pb.bufBarriers.empty() ? nullptr : pb.bufBarriers.data(),
                    static_cast<uint32_t>(pb.bufBarriers.size()));
            }
        }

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
        } else {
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

        if (!fc.Failed() && fc.debugViews) {
            for (const auto& dv : compile.passDebugViews[i]) {
                rhi::TextureHandle h = mBlackboard.GetTexture(dv.resourceName);
                if (h.IsValid()) {
                    fc.debugViews->Publish(dv.viewName, h, dv.viz, dv.scale);
                }
            }
        }
    }

    // 6. Advance pool & bind-group cache GC only on successful frame recording
    if (!fc.Failed()) {
        mPool.EndFrame(*fc.device);
        mBindGroupCache.EndFrame(*fc.device, fc.frameIndex);
        return true;
    }

    MNR_LOG_ERROR("RenderGraph: '%s' failed: %s", passName, fc.failureReason.c_str());
    return false;
}

void RenderGraph::DestroyAll(rhi::IRhiDevice& device) {
    // Purge cached BindGroups before passes destroy their BindGroupLayouts (canonical Vulkan/Metal order)
    mBindGroupCache.PurgeAll(device);
    for (auto it = mSlots.rbegin(); it != mSlots.rend(); ++it) {
        it->pass->Destroy(device);
    }
    mSlots.clear();
    mOrderedView.clear();
    mBlackboard.BeginFrame();
    mPool.PurgeAll(device);
    mUniformArena.Destroy(device);
    mNextOrder = 0;
    mSorted = true;
}

} // namespace mnr
