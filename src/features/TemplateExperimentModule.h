#pragma once

#include "core/ResearchModule.h"

namespace mnr {

// Living starter template & E2E verification module for personal graphics / neural experiments.
// Disabled by default (0 bytes VRAM, 0 GPU dispatches).
// Enable via:
//   Desktop: --set template_exp.enable=1 --set debug.custom_view="TemplateExp / EdgeMagnitude"
//   Android: --es set.template_exp.enable 1 --es set.debug.custom_view "TemplateExp / EdgeMagnitude"
//   UI:      MNR Lab Controls -> Modules tab -> Template Experiment
class TemplateExperimentModule final : public IResearchModule {
public:
    const char* GetId() const override { return "template_exp"; }
    const char* GetDisplayName() const override { return "Template Experiment (Edge Probe)"; }

    void RegisterOptions(OptionRegistry& opts) override;
    bool RegisterPasses(RenderGraph& graph, const ModuleInitContext& ctx) override;
    void OnPreFrame(FrameContext& fc) override;
    void DrawUi(const ModuleUiContext& ui) override;
    void ReportTelemetry(TelemetrySink& sink) const override;

private:
    class EdgeProbePass;

    bool mEnabled = false;
    float mGain = 2.0f;
    EdgeProbePass* mPass = nullptr;
};

} // namespace mnr
