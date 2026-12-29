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

void TexCompareRefPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (mGtaoPass && mGtaoPass->IsEnabled(fc)) {
        mGtaoPass->Setup(b, fc);
    }
}

void TexCompareRefPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;

    // Reference view runs with explicit read-only history ownership so GTAO/temporal
    // history is never double-updated or polluted within the same frame.
    FrameContext refFc = fc;
    refFc.viewRole = RenderViewRole::TexCompareRef;
    refFc.allowHistoryWrite = false;

    const auto record = [&](IRenderPass* pass, const char* label) {
        if (!pass || !pass->IsEnabled(refFc)) return true;
        fc.cmd->BeginDebugLabel(label, {0.55f, 0.40f, 0.85f, 1.0f});
        pass->Execute(refFc);
        fc.cmd->EndDebugLabel();
        return !refFc.Failed();
    };
    if (!record(mGBufferPass, "TexCompareRef/GBuffer") ||
        !record(mGtaoPass, "TexCompareRef/GTAO") ||
        !record(mIblPass, "TexCompareRef/IBL")) {
        return fc.Fail(refFc.failureReason);
    }

    fc.cmd->CopyTexture(targets.sceneColor, targets.referenceColor, targets.renderExtent);
    const rhi::TextureBarrierDesc endBarriers[2] = {
        {targets.sceneColor, rhi::ResourceState::ShaderRead},
        {targets.referenceColor, rhi::ResourceState::ShaderRead},
    };
    fc.cmd->TransitionBatch(endBarriers, 2);
}

void TexCompareRefPass::Destroy(rhi::IRhiDevice& /*device*/) {}

} // namespace mnr
