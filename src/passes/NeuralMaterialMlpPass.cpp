#include "passes/NeuralMaterialMlpPass.h"
#include "render_graph/RenderGraph.h"

#include <algorithm>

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

    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        mBindGroups[fi] = device.CreateBindGroup({mBindLayout, {}, "NeuralMatMlpBG"});
    }
    mPipeline = device.CreateComputePipeline({"neural_tonemap_mlp.comp", {mBindLayout}, sizeof(PushConstants), "NeuralMatMlpPipe"});
    if (!mPipeline.IsValid()) return false;

    UpdateTargetDescriptors(device, targets);
    return true;
}

void NeuralMaterialMlpPass::UpdateTargetDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    const rhi::TextureHandle placeholder = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.UpdateBindGroup(mBindGroups[fi], {
            E::Texture(0, targets.sceneColor),
            E::Texture(1, targets.albedo),
            E::Texture(2, targets.normalRoughness),
            E::Texture(3, targets.depth),
            E::StorageTex(4, placeholder),
            E::Sampler(6, targets.linearSampler),
            E::Sampler(7, targets.nearestSampler),
        });
        mBoundOutTex[fi] = placeholder;
    }
}

void NeuralMaterialMlpPass::BindWeightBuffer(rhi::IRhiDevice& device, rhi::BufferHandle weightBuf) {
    const uint64_t sz = device.GetBufferSize(weightBuf);
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.UpdateBindGroup(mBindGroups[fi], {
            rhi::BindGroupEntry::StorageBuf(5, weightBuf, sz),
        });
    }
}

void NeuralMaterialMlpPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateTargetDescriptors(device, targets);
}

void NeuralMaterialMlpPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (!fc.targets) return;
    const uint32_t dw = std::max(1u, fc.targets->displayExtent.width);
    const uint32_t dh = std::max(1u, fc.targets->displayExtent.height);
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    b.Read("SceneColor", rhi::ResourceState::ShaderRead);
    b.CreateTransient("Neural.Output",
                      {dw, dh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_NeuralOutput"},
                      rhi::ResourceState::StorageReadWrite);
}

void NeuralMaterialMlpPass::Execute(FrameContext& fc) {
    if (!fc.targets || !fc.blackboard || fc.frameIndex >= kMaxFramesInFlight) {
        return fc.Fail("NeuralMaterialMlpPass: invalid frame context");
    }
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex;
    const rhi::TextureHandle outTex = fc.blackboard->GetTexture("Neural.Output");
    if (!outTex.IsValid()) {
        return fc.Fail("NeuralMaterialMlpPass: missing transient Neural.Output");
    }
    if (mBoundOutTex[fi] != outTex) {
        fc.device->UpdateBindGroup(mBindGroups[fi], {
            rhi::BindGroupEntry::StorageTex(4, outTex),
        });
        mBoundOutTex[fi] = outTex;
    }

    fc.cmd->BindComputePipeline(mPipeline);
    fc.cmd->BindGroup(0, mBindGroups[fi]);

    PushConstants pc{};
    pc.displaySizeInvSize = {
        static_cast<float>(targets.displayExtent.width), static_cast<float>(targets.displayExtent.height),
        1.0f / static_cast<float>(targets.displayExtent.width), 1.0f / static_cast<float>(targets.displayExtent.height)
    };
    pc.params = {fc.settings->neuralStrength, 0.0f, 0.0f, 0.0f};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(pc), &pc);
    fc.cmd->Dispatch((targets.displayExtent.width + 7) / 8, (targets.displayExtent.height + 7) / 8, 1);

    fc.cmd->TransitionTexture(outTex, rhi::ResourceState::ShaderRead);
}

void NeuralMaterialMlpPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.DestroyBindGroup(mBindGroups[fi]);
        mBoundOutTex[fi] = {};
    }
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
