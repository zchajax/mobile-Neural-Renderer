#pragma once

#include "render_graph/RenderPass.h"

#include <memory>
#include <vector>

namespace mnr {

// Lightweight UE RDG-inspired pass graph (100% backend-agnostic over rhi::IRhiDevice / ICommandList):
// - Register any IRenderPass (PBR, Neural Upscale, NTC, Dynamic GI, Denoiser, Custom Experiment)
// - Automatically wraps each pass with GPU debug labels & timestamp scopes
class RenderGraph {
public:
    template <typename T, typename... Args>
    T* AddPass(Args&&... args) {
        auto pass = std::make_unique<T>(std::forward<Args>(args)...);
        T* raw = pass.get();
        mPasses.push_back(std::move(pass));
        return raw;
    }

    bool InitializeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat);
    void ResizeAll(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat);
    void PreFrameAll(FrameContext& fc);
    bool ExecuteAll(FrameContext& fc);
    void DestroyAll(rhi::IRhiDevice& device);

    const std::vector<std::unique_ptr<IRenderPass>>& GetPasses() const { return mPasses; }

private:
    std::vector<std::unique_ptr<IRenderPass>> mPasses;
};

} // namespace mnr
