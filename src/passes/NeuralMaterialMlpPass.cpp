#include "passes/NeuralMaterialMlpPass.h"

namespace mnr {

bool NeuralMaterialMlpPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "NeuralMatMlpBGL";
    for (uint32_t i = 0; i < 4; ++i) {
        bgl.entries.push_back({i, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute});
    }
    bgl.entries.push_back({4, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute});
    bgl.entries.push_back({5, rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::Compute});
    bgl.entries.push_back({6, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute});
    bgl.entries.push_back({7, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute});
    mBindLayout = device.CreateBindGroupLayout(bgl);

    mBindGroup = device.CreateBindGroup({mBindLayout, {}, "NeuralMatMlpBG"});
    mPipeline = device.CreateComputePipeline({"neural_tonemap_mlp.comp", {mBindLayout}, sizeof(PushConstants), "NeuralMatMlpPipe"});
    if (!mPipeline.IsValid()) return false;

    UpdateTargetDescriptors(device, targets);
    return true;
}

void NeuralMaterialMlpPass::UpdateTargetDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    device.UpdateBindGroup(mBindGroup, {
        E::Texture(0, targets.sceneColor),
        E::Texture(1, targets.albedo),
        E::Texture(2, targets.normalRoughness),
        E::Texture(3, targets.depth),
        E::StorageTex(4, targets.neuralOutput),
        E::Sampler(6, targets.linearSampler),
        E::Sampler(7, targets.nearestSampler),
    });
}

void NeuralMaterialMlpPass::BindWeightBuffer(rhi::IRhiDevice& device, rhi::BufferHandle weightBuf) {
    device.UpdateBindGroup(mBindGroup, {
        rhi::BindGroupEntry::StorageBuf(5, weightBuf, device.GetBufferSize(weightBuf)),
    });
}

void NeuralMaterialMlpPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateTargetDescriptors(device, targets);
}

void NeuralMaterialMlpPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    fc.cmd->TransitionTexture(targets.neuralOutput, rhi::ResourceState::StorageReadWrite);
    fc.cmd->BindComputePipeline(mPipeline);
    fc.cmd->BindGroup(0, mBindGroup);

    PushConstants pc{};
    pc.displaySizeInvSize = {
        static_cast<float>(targets.displayExtent.width), static_cast<float>(targets.displayExtent.height),
        1.0f / static_cast<float>(targets.displayExtent.width), 1.0f / static_cast<float>(targets.displayExtent.height)
    };
    pc.params = {fc.settings->neuralStrength, 0.0f, 0.0f, 0.0f};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(pc), &pc);
    fc.cmd->Dispatch((targets.displayExtent.width + 7) / 8, (targets.displayExtent.height + 7) / 8, 1);

    fc.cmd->TransitionTexture(targets.neuralOutput, rhi::ResourceState::ShaderRead);
}

void NeuralMaterialMlpPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    device.DestroyBindGroup(mBindGroup);
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
