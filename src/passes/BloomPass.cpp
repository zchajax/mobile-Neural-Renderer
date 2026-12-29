#include "passes/BloomPass.h"

namespace mnr {

bool BloomPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "BloomBGL";
    bgl.entries = {
        {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {1, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        {2, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute},
    };
    mBindLayout = device.CreateBindGroupLayout(bgl);

    for (auto& g : mPrefilterGroups) g = device.CreateBindGroup({mBindLayout, {}, "BloomPrefilterBG"});
    for (auto& g : mBlurGroups)      g = device.CreateBindGroup({mBindLayout, {}, "BloomBlurBG"});

    mPrefilterPipeline = device.CreateComputePipeline({"bloom_prefilter.comp", {mBindLayout}, sizeof(PrefilterPush), "BloomPrefilterPipe"});
    mBlurPipeline      = device.CreateComputePipeline({"bloom_blur.comp",      {mBindLayout}, sizeof(BlurPush),      "BloomBlurPipe"});
    if (!mBindLayout.IsValid() || !mPrefilterPipeline.IsValid() || !mBlurPipeline.IsValid()) {
        return false;
    }

    UpdateDescriptors(device, targets);
    return true;
}

void BloomPass::UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    auto writePair = [&](rhi::BindGroupHandle group, rhi::TextureHandle srcTex, rhi::TextureHandle dstTex) {
        using E = rhi::BindGroupEntry;
        device.UpdateBindGroup(group, {
            E::Texture(0, srcTex),
            E::StorageTex(1, dstTex),
            E::Sampler(2, targets.linearSampler),
        });
    };

    writePair(mPrefilterGroups[0], targets.neuralHistory[0], targets.bloomPing);
    writePair(mPrefilterGroups[1], targets.neuralHistory[1], targets.bloomPing);
    writePair(mPrefilterGroups[2], targets.neuralOutput,     targets.bloomPing);
    writePair(mPrefilterGroups[3], targets.sceneColor,       targets.bloomPing);

    writePair(mBlurGroups[0], targets.bloomPing, targets.bloomPong);
    writePair(mBlurGroups[1], targets.bloomPong, targets.bloomPing);
}

void BloomPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateDescriptors(device, targets);
}

void BloomPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const uint32_t bw = targets.bloomExtent.width;
    const uint32_t bh = targets.bloomExtent.height;
    const uint32_t gx = (bw + 7) / 8;
    const uint32_t gy = (bh + 7) / 8;

    uint32_t srcSet = 3;
    if (fc.settings->neuralMode == NeuralMode::TemporalUpscale || fc.settings->enableTaa) {
        srcSet = targets.historyIndex;
    } else if (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) {
        srcSet = 2;
    }

    // 1. Prefilter -> bloomPing
    fc.cmd->TransitionTexture(targets.bloomPing, rhi::ResourceState::StorageReadWrite);
    fc.cmd->BindComputePipeline(mPrefilterPipeline);
    fc.cmd->BindGroup(0, mPrefilterGroups[srcSet]);

    PrefilterPush ppc{};
    ppc.bloomSizeInvSize = {static_cast<float>(bw), static_cast<float>(bh),
                            1.0f / static_cast<float>(bw), 1.0f / static_cast<float>(bh)};
    ppc.params = {fc.settings->bloomThreshold, 0.45f, 12.0f, 0.0f};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(ppc), &ppc);
    fc.cmd->Dispatch(gx, gy, 1);

    // 2. Horizontal Blur: bloomPing -> bloomPong
    fc.cmd->TransitionTexture(targets.bloomPing, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(targets.bloomPong, rhi::ResourceState::StorageReadWrite);
    fc.cmd->BindComputePipeline(mBlurPipeline);
    fc.cmd->BindGroup(0, mBlurGroups[0]);

    BlurPush bpc{ppc.bloomSizeInvSize, {1.0f, 0.0f, 0.0f, 0.0f}};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(bpc), &bpc);
    fc.cmd->Dispatch(gx, gy, 1);

    // 3. Vertical Blur: bloomPong -> bloomPing
    fc.cmd->TransitionTexture(targets.bloomPong, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(targets.bloomPing, rhi::ResourceState::StorageReadWrite);
    fc.cmd->BindGroup(0, mBlurGroups[1]);
    bpc.direction = {0.0f, 1.0f, 0.0f, 0.0f};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(bpc), &bpc);
    fc.cmd->Dispatch(gx, gy, 1);

    fc.cmd->TransitionTexture(targets.bloomPing, rhi::ResourceState::ShaderRead);
}

void BloomPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPrefilterPipeline);
    device.DestroyPipeline(mBlurPipeline);
    for (auto& g : mPrefilterGroups) device.DestroyBindGroup(g);
    for (auto& g : mBlurGroups) device.DestroyBindGroup(g);
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
