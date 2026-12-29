#include "passes/TaaPass.h"
#include "scene/Camera.h"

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

    for (auto& g : mBindGroups) g = device.CreateBindGroup({mBindLayout, {}, "TaaBG"});
    mPipeline = device.CreateComputePipeline({"taa_resolve.comp", {mBindLayout}, sizeof(PushConstants), "TaaPipeline"});
    if (!mPipeline.IsValid()) return false;

    UpdateDescriptors(device, targets);
    return true;
}

void TaaPass::UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    rhi::TextureHandle sources[2] = {targets.sceneColor, targets.neuralOutput};

    using E = rhi::BindGroupEntry;
    for (int srcIdx = 0; srcIdx < 2; ++srcIdx) {
        for (int ping = 0; ping < 2; ++ping) {
            const int setIdx = srcIdx * 2 + ping;
            device.UpdateBindGroup(mBindGroups[setIdx], {
                E::Texture(0, sources[srcIdx]),
                E::Texture(1, targets.neuralHistory[1 - ping]),
                E::Texture(2, targets.motionVectors),
                E::Texture(3, targets.depth),
                E::StorageTex(4, targets.neuralHistory[ping]),
                E::Sampler(5, targets.linearSampler),
                E::Sampler(6, targets.nearestSampler),
            });
        }
    }
}

void TaaPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateDescriptors(device, targets);
}

void TaaPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const uint32_t writeIdx = targets.historyIndex;
    const uint32_t srcKind = (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) ? 1u : 0u;

    rhi::TextureHandle readTex = targets.CurrentHistoryRead();
    rhi::TextureHandle writeTex = targets.CurrentHistoryWrite();

    fc.cmd->TransitionTexture(readTex, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(writeTex, rhi::ResourceState::StorageReadWrite);

    fc.cmd->BindComputePipeline(mPipeline);
    fc.cmd->BindGroup(0, mBindGroups[srcKind * 2 + writeIdx]);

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
    for (auto& g : mBindGroups) device.DestroyBindGroup(g);
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
