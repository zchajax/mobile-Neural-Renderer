#pragma once

#include "render_graph/RenderPass.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace mnr {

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

// Lightweight UE RDG-inspired stage-ordered pass graph (100% backend-agnostic over rhi::IRhiDevice / ICommandList):
// - Register any IRenderPass at a semantic RenderStage + priority (deterministic ordering!)
// - Automatically wraps each pass with GPU debug labels & timestamp scopes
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

    bool InitializeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat);
    void ResizeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat);
    void PreFrameAll(FrameContext& fc);
    bool ExecuteAll(FrameContext& fc);
    void DestroyAll(rhi::IRhiDevice& device);

    // Ensures passes are sorted by (RenderStage, priority, insertionOrder) and returns pass list
    void SortPasses();
    const std::vector<IRenderPass*>& GetOrderedPasses();

private:
    struct PassSlot {
        std::unique_ptr<IRenderPass> pass;
        RenderStage stage = RenderStage::Geometry;
        int32_t priority = 0;
        uint32_t insertionOrder = 0;
    };

    std::vector<PassSlot> mSlots;
    std::vector<IRenderPass*> mOrderedView;
    uint32_t mNextOrder = 0;
    bool mSorted = true;
};

} // namespace mnr
