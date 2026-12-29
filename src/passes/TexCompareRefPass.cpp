#include "passes/TexCompareRefPass.h"
#include "passes/GBufferPbrPass.h"
#include "passes/GtaoPass.h"
#include "passes/IblPass.h"
#include "scene/Scene.h"

namespace mnr {

bool TexCompareRefPass::IsEnabled(const FrameContext& fc) const {
    if (!fc.scene || !fc.settings || !fc.targets || !mGBufferPass) return false;
    if (!fc.targets->referenceColor.IsValid()) return false;
    if (fc.settings->debugView == DebugViewMode::CompressionError) return false;
    return fc.scene->HasPbrLabMaterials() &&
           fc.scene->IsReferencePbrResident() &&
           fc.scene->GetActiveTexCompressionMode() != TextureCompressionMode::Uncompressed &&
           ((fc.settings->debugView == DebugViewMode::SplitCompare) ||
            (fc.settings->debugView == DebugViewMode::ErrorHeatmap) ||
            fc.settings->enableLoupe);
}

bool TexCompareRefPass::Initialize(rhi::IRhiDevice& /*device*/, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {
    return true;
}

void TexCompareRefPass::OnResize(rhi::IRhiDevice& /*device*/, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {}

void TexCompareRefPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;

    // Reference view runs with explicit read-only history ownership so GTAO/temporal
    // history is never double-updated or polluted within the same frame.
    FrameContext refFc = fc;
    refFc.viewRole = RenderViewRole::TexCompareRef;
    refFc.allowHistoryWrite = false;

    if (mGBufferPass) {
        fc.cmd->BeginDebugLabel("TexCompareRef/GBuffer", {0.55f, 0.40f, 0.85f, 1.0f});
        mGBufferPass->Execute(refFc);
        fc.cmd->EndDebugLabel();
    }
    if (mGtaoPass && mGtaoPass->IsEnabled(refFc)) {
        fc.cmd->BeginDebugLabel("TexCompareRef/GTAO", {0.55f, 0.40f, 0.85f, 1.0f});
        mGtaoPass->Execute(refFc);
        fc.cmd->EndDebugLabel();
    }
    if (mIblPass && mIblPass->IsEnabled(refFc)) {
        fc.cmd->BeginDebugLabel("TexCompareRef/IBL", {0.55f, 0.40f, 0.85f, 1.0f});
        mIblPass->Execute(refFc);
        fc.cmd->EndDebugLabel();
    }

    fc.cmd->CopyTexture(targets.sceneColor, targets.referenceColor, targets.renderExtent);
    fc.cmd->TransitionTexture(targets.sceneColor, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(targets.referenceColor, rhi::ResourceState::ShaderRead);
}

void TexCompareRefPass::Destroy(rhi::IRhiDevice& /*device*/) {}

} // namespace mnr
