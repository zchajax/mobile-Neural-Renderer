#pragma once

#include "render_graph/DebugViewRegistry.h"
#include "render_graph/FrameUniformArena.h"
#include "render_graph/PassHelpers.h"
#include "render_graph/RenderPass.h"
#include "render_graph/ResourceBlackboard.h"
#include "render_graph/TransientTexturePool.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mnr {

class TelemetrySink;

// Canonical frame insertion slots (inspired by UE ISceneViewExtension / Falcor RenderGraph).
// Research modules insert passes into their semantic stage without knowing about sibling passes.
enum class RenderStage : uint8_t {
    Shadow = 0,          // Shadow maps, light-view RSM
    PrePass,             // Reference compare views / depth prepass
    Geometry,            // G-Buffer / direct lighting
    SceneAnalysis,       // Sparse transport / voxelization / probes (e.g. LabTransportPass)
    AmbientOcclusion,    // GTAO / Neural AO
    IndirectLighting,    // Neural GI / Dynamic GI / DDGI
    SpecularIbl,         // Split-Sum IBL / SSR / Reflections
    Translucency,        // Forward glass / alpha
    DenoiseUpscale,      // Neural Upscale / Denoiser / Inline MLP / TAA
    PostProcess,         // Bloom / Edge probes / Custom post
    Composite,           // Final present + Debug Inspector + UI
};

// Internal compile state shared between RenderGraphBuilder and RenderGraph::ExecuteAll
struct RenderGraphCompileState;

// Declarative per-pass setup builder (RenderGraph v2):
// - CreateTransient / AcquirePersistent delegate allocation & aliasing to TransientTexturePool
// - Read / Write / AddBufferBarrier automatically coalesce barriers into ICommandList::TransitionBatch
// - PublishDebugView pins transient resources until CompositePass ONLY when actively inspected
class RenderGraphBuilder {
public:
    RenderGraphBuilder(RenderGraphCompileState& state, uint32_t passIdx,
                       const ResourceBlackboard& blackboard, const DebugViewRegistry* debugViews);

    void CreateTransient(const std::string& name,
                         const rhi::TextureDesc& desc,
                         rhi::ResourceState initialState = rhi::ResourceState::StorageReadWrite);

    void AcquirePersistent(const std::string& name,
                           const rhi::TextureDesc& desc,
                           const glm::vec4& clearColor = {0.0f, 0.0f, 0.0f, 1.0f},
                           bool clearOnAlloc = true,
                           bool forceReset = false);

    void Read(const std::string& name, rhi::ResourceState state = rhi::ResourceState::ShaderRead);
    void Write(const std::string& name, rhi::ResourceState state = rhi::ResourceState::StorageReadWrite);
    void AddBufferBarrier(rhi::BufferHandle buf, rhi::BufferBarrierKind kind);

    // Extends a transient texture's lifetime through the final pass (e.g., Composite) to prevent aliasing
    void PinUntilEndOfFrame(const std::string& name);

    // Declares a custom Viewport debug view published after this pass executes.
    // Automatically pins transient textures until end-of-frame when currently selected in DebugViewRegistry.
    void PublishDebugView(const std::string& viewName,
                          const std::string& resourceName,
                          DebugVizMode viz = DebugVizMode::HdrTonemap,
                          float scale = 1.0f);

    bool HasResource(const std::string& name) const;
    uint32_t GetPassIndex() const { return mPassIdx; }

private:
    RenderGraphCompileState& mState;
    uint32_t mPassIdx = 0;
    const ResourceBlackboard& mBlackboard;
    const DebugViewRegistry* mDebugViews = nullptr;
};

// Zero-boilerplate lambda-driven IRenderPass for quick personal research experiments
class LambdaRenderPass final : public IRenderPass {
public:
    using EnabledFn = std::function<bool(const FrameContext&)>;
    using SetupFn = std::function<void(RenderGraphBuilder&, const FrameContext&)>;
    using ExecuteFn = std::function<void(FrameContext&)>;
    using DestroyFn = std::function<void(rhi::IRhiDevice&)>;

    LambdaRenderPass(std::string name, glm::vec4 color,
                     EnabledFn enabledFn, SetupFn setupFn, ExecuteFn executeFn, DestroyFn destroyFn = {})
        : mName(std::move(name)), mColor(color),
          mEnabledFn(std::move(enabledFn)), mSetupFn(std::move(setupFn)),
          mExecuteFn(std::move(executeFn)), mDestroyFn(std::move(destroyFn)) {}

    const char* GetName() const override { return mName.c_str(); }
    glm::vec4 GetDebugColor() const override { return mColor; }
    bool IsEnabled(const FrameContext& fc) const override { return mEnabledFn ? mEnabledFn(fc) : true; }
    bool Initialize(rhi::IRhiDevice&, const RenderTargets&, rhi::Format) override { return true; }
    void OnResize(rhi::IRhiDevice&, const RenderTargets&, rhi::Format) override {}
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override { if (mSetupFn) mSetupFn(b, fc); }
    void Execute(FrameContext& fc) override { if (mExecuteFn) mExecuteFn(fc); }
    void Destroy(rhi::IRhiDevice& device) override { if (mDestroyFn) mDestroyFn(device); }

private:
    std::string mName;
    glm::vec4 mColor{0.35f, 0.80f, 0.65f, 1.0f};
    EnabledFn mEnabledFn;
    SetupFn mSetupFn;
    ExecuteFn mExecuteFn;
    DestroyFn mDestroyFn;
};

// Lightweight declarative RenderGraph v2 (100% backend-agnostic over rhi::IRhiDevice / ICommandList):
// - Deterministic (RenderStage, priority, insertionOrder) scheduling
// - Two-phase frame execution: declarative Setup() -> TransientTexturePool realize -> TransitionBatch + Execute()
// - Full backward compatibility with legacy passes that leave Setup() empty
class RenderGraph {
public:
    template <typename T, typename... Args>
    T* AddPass(RenderStage stage, int32_t priority, Args&&... args) {
        auto pass = std::make_unique<T>(std::forward<Args>(args)...);
        T* raw = pass.get();
        mSlots.push_back({std::move(pass), stage, priority, mNextOrder++});
        mSorted = false;
        return raw;
    }

    template <typename T, typename... Args>
    T* AddPass(Args&&... args) {
        return AddPass<T>(RenderStage::Geometry, 0, std::forward<Args>(args)...);
    }

    LambdaRenderPass* AddLambdaPass(RenderStage stage, int32_t priority, std::string name,
                                    LambdaRenderPass::EnabledFn enabledFn,
                                    LambdaRenderPass::SetupFn setupFn,
                                    LambdaRenderPass::ExecuteFn executeFn,
                                    glm::vec4 color = {0.35f, 0.80f, 0.65f, 1.0f},
                                    LambdaRenderPass::DestroyFn destroyFn = {}) {
        return AddPass<LambdaRenderPass>(stage, priority, std::move(name), color,
                                         std::move(enabledFn), std::move(setupFn),
                                         std::move(executeFn), std::move(destroyFn));
    }

    bool InitializeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat);
    void ResizeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat);
    void PreFrameAll(FrameContext& fc);
    bool ExecuteAll(FrameContext& fc);
    void DestroyAll(rhi::IRhiDevice& device);

    // Must be called ONLY after device.WaitIdle() (e.g., on resize or render-scale change)
    void PurgeTransientPool(rhi::IRhiDevice& device);

    // Ensures passes are sorted by (RenderStage, priority, insertionOrder) and returns pass list
    void SortPasses();
    const std::vector<IRenderPass*>& GetOrderedPasses();

    ResourceBlackboard& GetBlackboard() { return mBlackboard; }
    const ResourceBlackboard& GetBlackboard() const { return mBlackboard; }
    const TransientPoolStats& GetTransientPoolStats() const { return mPool.GetStats(); }
    const BindGroupCacheStats& GetBindGroupCacheStats() const { return mBindGroupCache.GetStats(); }
    const FrameUniformArena& GetUniformArena() const { return mUniformArena; }
    void ReportTelemetry(TelemetrySink& sink) const;

private:
    struct PassSlot {
        std::unique_ptr<IRenderPass> pass;
        RenderStage stage = RenderStage::Geometry;
        int32_t priority = 0;
        uint32_t insertionOrder = 0;
    };

    std::vector<PassSlot> mSlots;
    std::vector<IRenderPass*> mOrderedView;
    ResourceBlackboard mBlackboard;
    TransientTexturePool mPool;
    FrameUniformArena mUniformArena;
    TransientBindGroupCache mBindGroupCache;
    uint32_t mNextOrder = 0;
    bool mSorted = true;
};

} // namespace mnr
