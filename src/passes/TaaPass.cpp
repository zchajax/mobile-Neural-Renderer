#include "passes/TaaPass.h"
#include "render_graph/PassHelpers.h"
#include "render_graph/RenderGraph.h"
#include "rhi/ShaderReflection.h"
#include "scene/Camera.h"

#include <algorithm>

namespace mnr {

bool TaaPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {
    mPipeline = rhi::CreateComputePipelineReflected(device, "taa_resolve.comp", mBindLayout, "TaaPipeline");
    return mPipeline.IsValid();
}

void TaaPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (!fc.targets) return;
    const uint32_t dw = std::max(1u, fc.targets->displayExtent.width);
    const uint32_t dh = std::max(1u, fc.targets->displayExtent.height);
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    const rhi::TextureDesc histDesc0{dw, dh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_NeuralHist0"};
    const rhi::TextureDesc histDesc1{dw, dh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_NeuralHist1"};
    b.AcquirePersistent("Neural.History0", histDesc0, {0.0f, 0.0f, 0.0f, 1.0f}, true, false);
    b.AcquirePersistent("Neural.History1", histDesc1, {0.0f, 0.0f, 0.0f, 1.0f}, true, false);

    const bool fromNeural = fc.settings && (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp);
    b.Read((fromNeural && b.HasResource("Neural.Output")) ? "Neural.Output" : "SceneColor", rhi::ResourceState::ShaderRead);

    const uint32_t writeIdx = fc.targets->historyIndex;
    b.Read(writeIdx == 0 ? "Neural.History1" : "Neural.History0", rhi::ResourceState::ShaderRead);
    b.Write(writeIdx == 0 ? "Neural.History0" : "Neural.History1", rhi::ResourceState::StorageReadWrite);
}

void TaaPass::Execute(FrameContext& fc) {
    if (!fc.targets || !fc.blackboard) return fc.Fail("TaaPass: invalid frame context");
    auto& targets = *fc.targets;
    const uint32_t writeIdx = targets.historyIndex;
    const bool fromNeural = fc.settings && (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp);

    rhi::TextureHandle srcTex = fromNeural ? fc.blackboard->GetTexture("Neural.Output") : fc.blackboard->SceneColor();
    if (!srcTex.IsValid()) srcTex = targets.sceneColor;
    const rhi::TextureHandle readTex  = fc.blackboard->GetTexture(writeIdx == 0 ? "Neural.History1" : "Neural.History0");
    const rhi::TextureHandle writeTex = fc.blackboard->GetTexture(writeIdx == 0 ? "Neural.History0" : "Neural.History1");
    if (!srcTex.IsValid() || !readTex.IsValid() || !writeTex.IsValid()) {
        return fc.Fail("TaaPass: missing pooled TAA history textures");
    }
    if (fc.blackboard->WasPersistentReset("Neural.History0") ||
        fc.blackboard->WasPersistentReset("Neural.History1")) {
        targets.historyValid = false;
    }

    PushConstants pc{};
    pc.renderSizeInvSize = {
        static_cast<float>(targets.renderExtent.width), static_cast<float>(targets.renderExtent.height),
        1.0f / static_cast<float>(targets.renderExtent.width), 1.0f / static_cast<float>(targets.renderExtent.height)
    };
    pc.displaySizeInvSize = {
        static_cast<float>(targets.displayExtent.width), static_cast<float>(targets.displayExtent.height),
        1.0f / static_cast<float>(targets.displayExtent.width), 1.0f / static_cast<float>(targets.displayExtent.height)
    };
    pc.params = {
        targets.historyValid ? 1.0f : 0.0f,
        fc.settings->temporalBlend,
        fc.camera->GetJitterUv().x,
        fc.camera->GetJitterUv().y
    };

    using E = rhi::BindGroupEntry;
    if (!PassHelpers::DispatchCompute(fc, mPipeline, mBindLayout,
                                      {
                                          E::Texture(0, srcTex),
                                          E::Texture(1, readTex),
                                          E::Texture(2, targets.motionVectors),
                                          E::Texture(3, targets.depth),
                                          E::StorageTex(4, writeTex),
                                          E::Sampler(5, targets.linearSampler),
                                          E::Sampler(6, targets.nearestSampler),
                                      },
                                      PassHelpers::DivUp(targets.displayExtent.width, 8u),
                                      PassHelpers::DivUp(targets.displayExtent.height, 8u), 1u, pc)) {
        return;
    }

    fc.cmd->TransitionTexture(writeTex, rhi::ResourceState::ShaderRead);
    if (fc.allowHistoryWrite) {
        targets.historyValid = true;
    }
}

void TaaPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
