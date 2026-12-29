#include "features/TemplateExperimentModule.h"
#include "render_graph/DebugViewRegistry.h"
#include "render_graph/PassHelpers.h"
#include "rhi/ShaderReflection.h"

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#endif

namespace mnr {

class TemplateExperimentModule::EdgeProbePass final : public IRenderPass {
public:
    EdgeProbePass(const bool* enabled, const float* gain) : mEnabled(enabled), mGain(gain) {}

    const char* GetName() const override { return "TemplateExp (EdgeProbe)"; }
    glm::vec4 GetDebugColor() const override { return {0.35f, 0.85f, 0.70f, 1.0f}; }

    bool IsEnabled(const FrameContext& /*fc*/) const override {
        return mEnabled && *mEnabled;
    }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) override {
        mPipeline = rhi::CreateComputePipelineReflected(device, "template_edge_probe.comp", mLayout, "TemplateEdgeProbe");
        return mPipeline.IsValid();
    }

    void OnResize(rhi::IRhiDevice&, const RenderTargets&, rhi::Format) override {}

    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override {
        if (!fc.targets || fc.targets->renderExtent.width == 0 || fc.targets->renderExtent.height == 0) return;
        const auto ext = fc.targets->renderExtent;
        const rhi::TextureUsage usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                        rhi::TextureUsage::TransferSrc;
        b.Read("SceneColor", rhi::ResourceState::ShaderRead);
        b.CreateTransient("TemplateExp.EdgeMag",
                          {ext.width, ext.height, 1, 1, rhi::TextureType::Tex2D,
                           rhi::Format::R16G16B16A16_Float, usage, "RG_TemplateExp_EdgeMag"},
                          rhi::ResourceState::StorageReadWrite);
        b.PublishDebugView("TemplateExp / EdgeMagnitude", "TemplateExp.EdgeMag",
                           DebugVizMode::HeatmapScaled, 1.0f);
    }

    void Execute(FrameContext& fc) override {
        if (!fc.targets || !fc.blackboard) return fc.Fail("TemplateEdgeProbePass: invalid frame context");
        const auto ext = fc.targets->renderExtent;
        const rhi::TextureHandle sceneColor = fc.blackboard->SceneColor();
        const rhi::TextureHandle outTex = fc.blackboard->GetTexture("TemplateExp.EdgeMag");
        if (ext.width == 0 || ext.height == 0 || !sceneColor.IsValid() || !outTex.IsValid()) {
            return fc.Fail("TemplateEdgeProbePass: missing blackboard textures");
        }

        using E = rhi::BindGroupEntry;
        const glm::vec4 pc{mGain ? *mGain : 2.0f, static_cast<float>(ext.width), static_cast<float>(ext.height), 0.0f};
        PassHelpers::DispatchCompute(fc, mPipeline, mLayout,
                                     {E::Texture(0, sceneColor), E::StorageTex(1, outTex)},
                                     PassHelpers::DivUp(ext.width, 8u), PassHelpers::DivUp(ext.height, 8u), 1u, pc);
    }

    void Destroy(rhi::IRhiDevice& device) override {
        device.DestroyPipeline(mPipeline);
        device.DestroyBindGroupLayout(mLayout);
    }

private:
    const bool* mEnabled = nullptr;
    const float* mGain = nullptr;
    rhi::BindGroupLayoutHandle mLayout;
    rhi::PipelineHandle mPipeline;
};

void TemplateExperimentModule::RegisterOptions(OptionRegistry& opts) {
    opts.AddBool("TemplateExp", "template_exp.enable", &mEnabled,
                 "Enable Template Experiment luminance edge-probe pass (0 VRAM when off)");
    opts.AddFloat("TemplateExp", "template_exp.gain", &mGain, 0.1f, 20.0f, true,
                  "Template Experiment edge magnitude gain");
}

bool TemplateExperimentModule::RegisterPasses(RenderGraph& graph, const ModuleInitContext& /*ctx*/) {
    mPass = graph.AddPass<EdgeProbePass>(RenderStage::PostProcess, 10, &mEnabled, &mGain);
    return mPass != nullptr;
}

void TemplateExperimentModule::DrawUi(const ModuleUiContext& ui) {
#if defined(MNR_ENABLE_IMGUI)
    ImGui::TextDisabled("Zero-invasion RenderGraph v2 module (disabled = 0 B VRAM via TransientTexturePool)");
    ImGui::Checkbox("Enable Edge Probe", &mEnabled);
    if (mEnabled) {
        ImGui::SliderFloat("Edge Gain", &mGain, 0.1f, 20.0f, "%.2f");
        if (ui.debugViews) {
            const bool inspecting = (ui.debugViews->GetSelectedName() == "TemplateExp / EdgeMagnitude");
            if (ImGui::Button(inspecting ? "Stop Inspecting Edge Output" : "Inspect Edge Output in Viewport")) {
                if (inspecting) ui.debugViews->ClearSelection();
                else ui.debugViews->Select("TemplateExp / EdgeMagnitude");
            }
        }
    }
#else
    (void)ui;
#endif
}

void TemplateExperimentModule::ReportTelemetry(TelemetrySink& sink) const {
    if (mEnabled) {
        sink.RecordTag("TemplateExp", "active", "1");
        sink.RecordMetric("TemplateExp", "gain", mGain);
    }
}

} // namespace mnr
