#include "app/ModuleRegistry.h"
#include "core/Log.h"

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#endif

namespace mnr {

void ModuleRegistry::RegisterAllOptions(OptionRegistry& opts) {
    for (auto& m : mModules) {
        m->RegisterOptions(opts);
    }
}

bool ModuleRegistry::RegisterAllPasses(RenderGraph& graph, const ModuleInitContext& ctx) {
    for (auto& m : mModules) {
        if (!m->RegisterPasses(graph, ctx)) {
            MNR_LOG_ERROR("ModuleRegistry: module '%s' failed to register passes.", m->GetId());
            return false;
        }
    }
    return true;
}

void ModuleRegistry::NotifySceneChanged(Scene& scene, rhi::IRhiDevice& device) {
    for (auto& m : mModules) {
        m->OnSceneChanged(scene, device);
    }
}

void ModuleRegistry::PreFrameAll(FrameContext& fc) {
    for (auto& m : mModules) {
        if (fc.Failed()) break;
        m->OnPreFrame(fc);
    }
}

void ModuleRegistry::ReportAllTelemetry(TelemetrySink& sink) const {
    for (const auto& m : mModules) {
        m->ReportTelemetry(sink);
    }
}

void ModuleRegistry::DrawAllUi(const ModuleUiContext& ui) {
#if defined(MNR_ENABLE_IMGUI)
    for (auto& m : mModules) {
        ImGui::PushID(m->GetId());
        if (ImGui::CollapsingHeader(m->GetDisplayName(), ImGuiTreeNodeFlags_DefaultOpen)) {
            m->DrawUi(ui);
        }
        ImGui::PopID();
    }
#else
    (void)ui;
#endif
}

void ModuleRegistry::ShutdownAll(rhi::IRhiDevice& device) {
    for (auto it = mModules.rbegin(); it != mModules.rend(); ++it) {
        (*it)->OnShutdown(device);
    }
    mModules.clear();
}

IResearchModule* ModuleRegistry::FindById(const std::string& id) const {
    for (const auto& m : mModules) {
        if (id == m->GetId()) return m.get();
    }
    return nullptr;
}

} // namespace mnr
