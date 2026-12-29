#include "passes/NeuralUpscalePass.h"
#include "core/Log.h"
#include "scene/Camera.h"

namespace mnr {

bool NeuralUpscalePass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "NeuralUpscaleBGL";
    for (uint32_t i = 0; i < 5; ++i) {
        bgl.entries.push_back({i, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute});
    }
    bgl.entries.push_back({5, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute});
    bgl.entries.push_back({6, rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::Compute});
    bgl.entries.push_back({7, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute});
    mBindLayout = device.CreateBindGroupLayout(bgl);

    for (auto& g : mBindGroups) g = device.CreateBindGroup({mBindLayout, {}, "NeuralUpscaleBG"});

    mPipeline = device.CreateComputePipeline({"neural_upscale.comp", {mBindLayout}, sizeof(PushConstants), "NSS_FP32"});
    if (!mPipeline.IsValid()) return false;
    if (device.GetCaps().supportsFloat16) {
        mPipelineFp16 = device.CreateComputePipeline({"neural_upscale_fp16.comp", {mBindLayout}, sizeof(PushConstants), "NSS_FP16"});
        if (mPipelineFp16.IsValid()) {
            MNR_LOG_INFO("NeuralUpscalePass enabled native FP16 compute pipeline.");
        } else {
            MNR_LOG_WARN("NeuralUpscalePass optional FP16 pipeline unavailable -> falling back to FP32.");
        }
    }

    UpdateTargetDescriptors(device, targets);
    return true;
}

void NeuralUpscalePass::UpdateTargetDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    for (int ping = 0; ping < 2; ++ping) {
        device.UpdateBindGroup(mBindGroups[ping], {
            E::Texture(0, targets.sceneColor),
            E::Texture(1, targets.neuralHistory[1 - ping]),
            E::Texture(2, targets.motionVectors),
            E::Texture(3, targets.depth),
            E::Texture(4, targets.normalRoughness),
            E::StorageTex(5, targets.neuralHistory[ping]),
            E::Sampler(7, targets.linearSampler),
        });
    }
}

void NeuralUpscalePass::BindWeightBuffer(rhi::IRhiDevice& device, rhi::BufferHandle weightBuf) {
    const uint64_t sz = device.GetBufferSize(weightBuf);
    for (int ping = 0; ping < 2; ++ping) {
        device.UpdateBindGroup(mBindGroups[ping], {rhi::BindGroupEntry::StorageBuf(6, weightBuf, sz)});
    }
}

void NeuralUpscalePass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateTargetDescriptors(device, targets);
}

void NeuralUpscalePass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const uint32_t writeIdx = targets.historyIndex;
    rhi::TextureHandle readTex = targets.CurrentHistoryRead();
    rhi::TextureHandle writeTex = targets.CurrentHistoryWrite();

    fc.cmd->TransitionTexture(readTex, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(writeTex, rhi::ResourceState::StorageReadWrite);

    const bool useFp16 = mPipelineFp16.IsValid() && (!fc.settings || fc.settings->useFp16Hint);
    fc.cmd->BindComputePipeline(useFp16 ? mPipelineFp16 : mPipeline);
    fc.cmd->BindGroup(0, mBindGroups[writeIdx]);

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
        fc.settings->neuralStrength,
        fc.settings->temporalBlend,
        fc.camera->GetJitterUv().x
    };
    pc.jitterYPad = {fc.camera->GetJitterUv().y, 0.0f, 0.0f, 0.0f};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(pc), &pc);
    fc.cmd->Dispatch((targets.displayExtent.width + 7) / 8, (targets.displayExtent.height + 7) / 8, 1);

    fc.cmd->TransitionTexture(writeTex, rhi::ResourceState::ShaderRead);
    if (fc.allowHistoryWrite) {
        targets.historyValid = true;
    }
}

void NeuralUpscalePass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    device.DestroyPipeline(mPipelineFp16);
    for (auto& g : mBindGroups) device.DestroyBindGroup(g);
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
