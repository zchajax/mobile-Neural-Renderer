#include "passes/NeuralUpscalePass.h"
#include "core/Log.h"
#include "render_graph/RenderGraph.h"
#include "scene/Camera.h"

#include <algorithm>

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

    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        mBindGroups[fi] = device.CreateBindGroup({mBindLayout, {}, "NeuralUpscaleBG"});
    }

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
    const rhi::TextureHandle placeholder = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.UpdateBindGroup(mBindGroups[fi], {
            E::Texture(0, targets.sceneColor),
            E::Texture(1, placeholder),
            E::Texture(2, targets.motionVectors),
            E::Texture(3, targets.depth),
            E::Texture(4, targets.normalRoughness),
            E::StorageTex(5, placeholder),
            E::Sampler(7, targets.linearSampler),
        });
        mBoundReadHist[fi] = placeholder;
        mBoundWriteHist[fi] = placeholder;
    }
}

void NeuralUpscalePass::BindWeightBuffer(rhi::IRhiDevice& device, rhi::BufferHandle weightBuf) {
    const uint64_t sz = device.GetBufferSize(weightBuf);
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.UpdateBindGroup(mBindGroups[fi], {rhi::BindGroupEntry::StorageBuf(6, weightBuf, sz)});
    }
}

void NeuralUpscalePass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateTargetDescriptors(device, targets);
}

void NeuralUpscalePass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (!fc.targets) return;
    const uint32_t dw = std::max(1u, fc.targets->displayExtent.width);
    const uint32_t dh = std::max(1u, fc.targets->displayExtent.height);
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    const rhi::TextureDesc histDesc0{dw, dh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_NeuralHist0"};
    const rhi::TextureDesc histDesc1{dw, dh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_NeuralHist1"};
    b.AcquirePersistent("Neural.History0", histDesc0, {0.0f, 0.0f, 0.0f, 1.0f}, true, false);
    b.AcquirePersistent("Neural.History1", histDesc1, {0.0f, 0.0f, 0.0f, 1.0f}, true, false);

    const uint32_t writeIdx = fc.targets->historyIndex;
    b.Read("SceneColor", rhi::ResourceState::ShaderRead);
    b.Read(writeIdx == 0 ? "Neural.History1" : "Neural.History0", rhi::ResourceState::ShaderRead);
    b.Write(writeIdx == 0 ? "Neural.History0" : "Neural.History1", rhi::ResourceState::StorageReadWrite);
}

void NeuralUpscalePass::Execute(FrameContext& fc) {
    if (!fc.targets || !fc.blackboard || fc.frameIndex >= kMaxFramesInFlight) {
        return fc.Fail("NeuralUpscalePass: invalid frame context");
    }
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex;
    const uint32_t writeIdx = targets.historyIndex;
    const rhi::TextureHandle readTex  = fc.blackboard->GetTexture(writeIdx == 0 ? "Neural.History1" : "Neural.History0");
    const rhi::TextureHandle writeTex = fc.blackboard->GetTexture(writeIdx == 0 ? "Neural.History0" : "Neural.History1");
    if (!readTex.IsValid() || !writeTex.IsValid()) {
        return fc.Fail("NeuralUpscalePass: missing pooled neural history textures");
    }
    if (fc.blackboard->WasPersistentReset("Neural.History0") ||
        fc.blackboard->WasPersistentReset("Neural.History1")) {
        targets.historyValid = false;
    }

    if (mBoundReadHist[fi] != readTex || mBoundWriteHist[fi] != writeTex) {
        using E = rhi::BindGroupEntry;
        fc.device->UpdateBindGroup(mBindGroups[fi], {
            E::Texture(1, readTex),
            E::StorageTex(5, writeTex),
        });
        mBoundReadHist[fi] = readTex;
        mBoundWriteHist[fi] = writeTex;
    }

    const bool useFp16 = mPipelineFp16.IsValid() && (!fc.settings || fc.settings->useFp16Hint);
    fc.cmd->BindComputePipeline(useFp16 ? mPipelineFp16 : mPipeline);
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
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.DestroyBindGroup(mBindGroups[fi]);
        mBoundReadHist[fi] = {};
        mBoundWriteHist[fi] = {};
    }
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
