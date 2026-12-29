#pragma once

#include "core/ResearchModule.h"

#include <memory>
#include <string>
#include <vector>

namespace mnr {

class ModuleRegistry {
public:
    template <typename T, typename... Args>
    T* Add(Args&&... args) {
        auto mod = std::make_unique<T>(std::forward<Args>(args)...);
        T* raw = mod.get();
        mModules.push_back(std::move(mod));
        return raw;
    }

    void RegisterAllOptions(OptionRegistry& opts);
    bool RegisterAllPasses(RenderGraph& graph, const ModuleInitContext& ctx);
    void NotifySceneChanged(Scene& scene, rhi::IRhiDevice& device);
    void PreFrameAll(FrameContext& fc);
    void ReportAllTelemetry(TelemetrySink& sink) const;
    void DrawAllUi(const ModuleUiContext& ui);
    void ShutdownAll(rhi::IRhiDevice& device);

    IResearchModule* FindById(const std::string& id) const;
    const std::vector<std::unique_ptr<IResearchModule>>& GetModules() const { return mModules; }
    void Clear() { mModules.clear(); }

private:
    std::vector<std::unique_ptr<IResearchModule>> mModules;
};

} // namespace mnr
