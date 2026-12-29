#include "features/TemplateExperimentModule.h"
#include "core/Log.h"
#include "render_graph/DebugViewRegistry.h"

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#endif

#include <algorithm>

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
        mLayout = device.CreateBindGroupLayout({
            {
                {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
                {1, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
            },
            "TemplateEdgeProbeBGL"
        });
        if (!mLayout.IsValid()) return false;

        for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
            mGroups[fi] = device.CreateBindGroup({mLayout, {}, "TemplateEdgeProbeBG"});
            if (!mGroups[fi].IsValid()) {
                Destroy(device);
                return false;
            }
        }

        // Explicit inline workgroup size (8,8,1) matching [numthreads(8,8,1)] in template_edge_probe.comp.hlsl
        mPipeline = device.CreateComputePipeline({
            "template_edge_probe.comp", {mLayout}, sizeof(glm::vec4), "TemplateEdgeProbePipe", 8, 8, 1
        });
        if (!mPipeline.IsValid()) {
            Destroy(device);
            return false;
        }
        return true;
    }

    void OnResize(rhi::IRhiDevice& device, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) override {
        DestroyOutput(device);
    }

    void Execute(FrameContext& fc) override {
        if (!fc.device || !fc.cmd || !fc.targets || fc.frameIndex >= kMaxFramesInFlight) {
            return fc.Fail("TemplateEdgeProbePass: invalid frame context");
        }
        const auto ext = fc.targets->renderExtent;
        if (ext.width == 0 || ext.height == 0 || !fc.targets->sceneColor.IsValid()) {
            return fc.Fail("TemplateEdgeProbePass: invalid render targets");
        }
        if (!EnsureOutput(*fc.device, ext)) {
            return fc.Fail("TemplateEdgeProbePass: failed to allocate output texture");
        }

        const uint32_t fi = fc.frameIndex;
        if (mBoundSceneColor[fi] != fc.targets->sceneColor || mBoundOutTex[fi] != mOutputTex) {
            using E = rhi::BindGroupEntry;
            fc.device->UpdateBindGroup(mGroups[fi], {
                E::Texture(0, fc.targets->sceneColor),
                E::StorageTex(1, mOutputTex),
            });
            mBoundSceneColor[fi] = fc.targets->sceneColor;
            mBoundOutTex[fi] = mOutputTex;
        }

        fc.cmd->TransitionTexture(fc.targets->sceneColor, rhi::ResourceState::ShaderRead);
        fc.cmd->TransitionTexture(mOutputTex, rhi::ResourceState::StorageReadWrite);
        fc.cmd->BindComputePipeline(mPipeline);
        fc.cmd->BindGroup(0, mGroups[fi]);
        const glm::vec4 pc{mGain ? *mGain : 2.0f, static_cast<float>(ext.width), static_cast<float>(ext.height), 0.0f};
        fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(pc), &pc);
        fc.cmd->Dispatch((ext.width + 7u) / 8u, (ext.height + 7u) / 8u, 1u);
        fc.cmd->TransitionTexture(mOutputTex, rhi::ResourceState::ShaderRead);

        if (fc.debugViews) {
            fc.debugViews->Publish("TemplateExp / EdgeMagnitude", mOutputTex, DebugVizMode::HeatmapScaled, 1.0f);
        }
    }

    void Destroy(rhi::IRhiDevice& device) override {
        DestroyOutput(device);
        device.DestroyPipeline(mPipeline);
        for (auto& g : mGroups) device.DestroyBindGroup(g);
        device.DestroyBindGroupLayout(mLayout);
    }

    void ReleaseOutput(rhi::IRhiDevice& device) { DestroyOutput(device); }
    uint64_t GetAllocatedBytes() const { return mAllocatedBytes; }

private:
    bool EnsureOutput(rhi::IRhiDevice& device, rhi::Extent2D ext) {
        if (mOutputTex.IsValid() && mOutExtent == ext) return true;
        if (mOutputTex.IsValid()) {
            // Unexpected mid-frame extent change without OnResize: drain in-flight GPU references first
            device.WaitIdle();
            DestroyOutput(device);
        }
        const rhi::TextureUsage usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                        rhi::TextureUsage::TransferSrc;
        mOutputTex = device.CreateTexture({
            ext.width, ext.height, 1, 1, rhi::TextureType::Tex2D,
            rhi::Format::R16G16B16A16_Float, usage, "TemplateExp_EdgeMag"
        });
        if (!mOutputTex.IsValid()) return false;
        mOutExtent = ext;
        mAllocatedBytes = static_cast<uint64_t>(ext.width) * static_cast<uint64_t>(ext.height) * 8ull;
        return true;
    }

    void DestroyOutput(rhi::IRhiDevice& device) {
        device.DestroyTexture(mOutputTex);
        mOutExtent = {0, 0};
        mAllocatedBytes = 0;
        for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
            mBoundSceneColor[fi] = {};
            mBoundOutTex[fi] = {};
        }
    }

    const bool* mEnabled = nullptr;
    const float* mGain = nullptr;
    rhi::BindGroupLayoutHandle mLayout;
    rhi::BindGroupHandle mGroups[kMaxFramesInFlight]{};
    rhi::PipelineHandle mPipeline;
    rhi::TextureHandle mOutputTex;
    rhi::Extent2D mOutExtent{0, 0};
    uint64_t mAllocatedBytes = 0;
    rhi::TextureHandle mBoundSceneColor[kMaxFramesInFlight]{};
    rhi::TextureHandle mBoundOutTex[kMaxFramesInFlight]{};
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

void TemplateExperimentModule::OnPreFrame(FrameContext& fc) {
    // Reclaim VRAM cleanly when toggled off at runtime so disabled modules always stay at 0 B
    if (!mEnabled && mPass && mPass->GetAllocatedBytes() > 0 && fc.device) {
        fc.device->WaitIdle();
        mPass->ReleaseOutput(*fc.device);
    }
}

void TemplateExperimentModule::DrawUi(const ModuleUiContext& ui) {
#if defined(MNR_ENABLE_IMGUI)
    ImGui::TextDisabled("Zero-invasion research module starter (disabled = 0 B VRAM)");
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
        if (mPass) {
            ImGui::TextDisabled("VRAM: %.2f MiB", static_cast<double>(mPass->GetAllocatedBytes()) / (1024.0 * 1024.0));
        }
    }
#else
    (void)ui;
#endif
}

void TemplateExperimentModule::ReportTelemetry(TelemetrySink& sink) const {
    if (!mPass) return;
    const uint64_t resident = mPass->GetAllocatedBytes();
    if (resident > 0) {
        sink.RecordMemory("TemplateExp", "resident", resident);
    }
    if (mEnabled) {
        sink.RecordTag("TemplateExp", "active", "1");
        sink.RecordMetric("TemplateExp", "gain", mGain);
    }
}

} // namespace mnr
