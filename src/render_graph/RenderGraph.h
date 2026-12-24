#pragma once

#include "render_graph/RenderPass.h"
#include "rhi/GpuProfiler.h"

#include <memory>
#include <vector>

namespace mnr {

// Lightweight UE RDG-inspired pass graph:
// - Register any IRenderPass (PBR, Neural Upscale, NTC, NRC, Denoiser, Custom Experiment)
// - Automatically wraps each pass with RenderDoc/Nsight debug labels & GPU timestamp scopes
class RenderGraph {
public:
    template <typename T, typename... Args>
    T* AddPass(Args&&... args) {
        auto pass = std::make_unique<T>(std::forward<Args>(args)...);
        T* raw = pass.get();
        mPasses.push_back(std::move(pass));
        return raw;
    }

    void InitializeAll(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat);
    void ResizeAll(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat);
    void PreFrameAll(FrameContext& fc);
    void ExecuteAll(FrameContext& fc, GpuProfiler& profiler);
    void DestroyAll(VulkanContext& ctx);

    const std::vector<std::unique_ptr<IRenderPass>>& GetPasses() const { return mPasses; }

private:
    std::vector<std::unique_ptr<IRenderPass>> mPasses;
};

} // namespace mnr
