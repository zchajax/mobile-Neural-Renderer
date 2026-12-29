#include "passes/TaaPass.h"
#include "render_graph/RenderGraph.h"
#include "scene/Camera.h"

#include <algorithm>

namespace mnr {

bool TaaPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "TaaBGL";
    bgl.entries = {
        {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {4, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        {5, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute},
        {6, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute},
    };
    mBindLayout = device.CreateBindGroupLayout(bgl);

    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        mBindGroups[fi] = device.CreateBindGroup({mBindLayout, {}, "TaaBG"});
    }
    mPipeline = device.CreateComputePipeline({"taa_resolve.comp", {mBindLayout}, sizeof(PushConstants), "TaaPipeline"});
    if (!mPipeline.IsValid()) return false;

    UpdateDescriptors(device, targets);
    return true;
}

void TaaPass::UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    const rhi::TextureHandle placeholder = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.UpdateBindGroup(mBindGroups[fi], {
            E::Texture(0, targets.sceneColor),
            E::Texture(1, placeholder),
            E::Texture(2, targets.motionVectors),
            E::Texture(3, targets.depth),
            E::StorageTex(4, placeholder),
            E::Sampler(5, targets.linearSampler),
            E::Sampler(6, targets.nearestSampler),
        });
        mBoundSrc[fi] = targets.sceneColor;
        mBoundReadHist[fi] = placeholder;
        mBoundWriteHist[fi] = placeholder;
    }
}

void TaaPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateDescriptors(device, targets);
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
    if (!fc.targets || !fc.blackboard || fc.frameIndex >= kMaxFramesInFlight) {
        return fc.Fail("TaaPass: invalid frame context");
    }
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex;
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

    if (mBoundSrc[fi] != srcTex || mBoundReadHist[fi] != readTex || mBoundWriteHist[fi] != writeTex) {
        using E = rhi::BindGroupEntry;
        fc.device->UpdateBindGroup(mBindGroups[fi], {
            E::Texture(0, srcTex),
            E::Texture(1, readTex),
            E::StorageTex(4, writeTex),
        });
        mBoundSrc[fi] = srcTex;
        mBoundReadHist[fi] = readTex;
        mBoundWriteHist[fi] = writeTex;
    }

    fc.cmd->BindComputePipeline(mPipeline);
    fc.cmd->BindGroup(0, mBindGroups[fi]);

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
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(pc), &pc);
    fc.cmd->Dispatch((targets.displayExtent.width + 7) / 8, (targets.displayExtent.height + 7) / 8, 1);

    fc.cmd->TransitionTexture(writeTex, rhi::ResourceState::ShaderRead);
    if (fc.allowHistoryWrite) {
        targets.historyValid = true;
    }
}

void TaaPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.DestroyBindGroup(mBindGroups[fi]);
        mBoundSrc[fi] = {};
        mBoundReadHist[fi] = {};
        mBoundWriteHist[fi] = {};
    }
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
