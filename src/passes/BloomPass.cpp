#include "passes/BloomPass.h"
#include "render_graph/RenderGraph.h"

#include <algorithm>

namespace mnr {

namespace {

const char* ResolveBloomSourceName(const FrameContext& fc) {
    if (fc.settings && fc.targets) {
        if (fc.settings->neuralMode == NeuralMode::TemporalUpscale || fc.settings->enableTaa) {
            return (fc.targets->historyIndex == 0) ? "Neural.History0" : "Neural.History1";
        }
        if (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) {
            return "Neural.Output";
        }
    }
    return "SceneColor";
}

} // namespace

bool BloomPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "BloomBGL";
    bgl.entries = {
        {0, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {1, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        {2, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute},
    };
    mBindLayout = device.CreateBindGroupLayout(bgl);

    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        mPrefilterGroups[fi] = device.CreateBindGroup({mBindLayout, {}, "BloomPrefilterBG"});
        mBlurGroups[fi][0]   = device.CreateBindGroup({mBindLayout, {}, "BloomBlurHBG"});
        mBlurGroups[fi][1]   = device.CreateBindGroup({mBindLayout, {}, "BloomBlurVBG"});
    }

    mPrefilterPipeline = device.CreateComputePipeline({"bloom_prefilter.comp", {mBindLayout}, sizeof(PrefilterPush), "BloomPrefilterPipe"});
    mBlurPipeline      = device.CreateComputePipeline({"bloom_blur.comp",      {mBindLayout}, sizeof(BlurPush),      "BloomBlurPipe"});
    if (!mBindLayout.IsValid() || !mPrefilterPipeline.IsValid() || !mBlurPipeline.IsValid()) {
        return false;
    }

    UpdateStaticSamplers(device, targets);
    return true;
}

void BloomPass::UpdateStaticSamplers(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    const rhi::TextureHandle placeholder = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.UpdateBindGroup(mPrefilterGroups[fi], {
            E::Texture(0, placeholder),
            E::StorageTex(1, placeholder),
            E::Sampler(2, targets.linearSampler),
        });
        mBoundPrefilterSrc[fi] = placeholder;
        mBoundPrefilterDst[fi] = placeholder;
        for (int b = 0; b < 2; ++b) {
            device.UpdateBindGroup(mBlurGroups[fi][b], {
                E::Texture(0, placeholder),
                E::StorageTex(1, placeholder),
                E::Sampler(2, targets.linearSampler),
            });
            mBoundBlurSrc[fi][b] = placeholder;
            mBoundBlurDst[fi][b] = placeholder;
        }
    }
}

void BloomPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateStaticSamplers(device, targets);
}

void BloomPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (!fc.targets) return;
    const uint32_t bw = std::max(1u, fc.targets->bloomExtent.width);
    const uint32_t bh = std::max(1u, fc.targets->bloomExtent.height);
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    const char* srcName = ResolveBloomSourceName(fc);
    if (b.HasResource(srcName)) {
        b.Read(srcName, rhi::ResourceState::ShaderRead);
    } else {
        b.Read("SceneColor", rhi::ResourceState::ShaderRead);
    }
    b.CreateTransient("Bloom.Ping",
                      {bw, bh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_BloomPing"},
                      rhi::ResourceState::StorageReadWrite);
    b.CreateTransient("Bloom.Pong",
                      {bw, bh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_BloomPong"},
                      rhi::ResourceState::Undefined);
}

void BloomPass::Execute(FrameContext& fc) {
    if (!fc.targets || !fc.blackboard || fc.frameIndex >= kMaxFramesInFlight) {
        return fc.Fail("BloomPass: invalid frame context");
    }
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex;
    const uint32_t bw = targets.bloomExtent.width;
    const uint32_t bh = targets.bloomExtent.height;
    const uint32_t gx = (bw + 7) / 8;
    const uint32_t gy = (bh + 7) / 8;

    const char* srcName = ResolveBloomSourceName(fc);
    rhi::TextureHandle srcTex = fc.blackboard->GetTexture(srcName);
    if (!srcTex.IsValid()) srcTex = fc.blackboard->SceneColor();
    const rhi::TextureHandle bloomPing = fc.blackboard->GetTexture("Bloom.Ping");
    const rhi::TextureHandle bloomPong = fc.blackboard->GetTexture("Bloom.Pong");
    if (!srcTex.IsValid() || !bloomPing.IsValid() || !bloomPong.IsValid()) {
        return fc.Fail("BloomPass: missing transient bloom textures");
    }

    using E = rhi::BindGroupEntry;
    if (mBoundPrefilterSrc[fi] != srcTex || mBoundPrefilterDst[fi] != bloomPing) {
        fc.device->UpdateBindGroup(mPrefilterGroups[fi], {
            E::Texture(0, srcTex),
            E::StorageTex(1, bloomPing),
        });
        mBoundPrefilterSrc[fi] = srcTex;
        mBoundPrefilterDst[fi] = bloomPing;
    }
    if (mBoundBlurSrc[fi][0] != bloomPing || mBoundBlurDst[fi][0] != bloomPong) {
        fc.device->UpdateBindGroup(mBlurGroups[fi][0], {
            E::Texture(0, bloomPing),
            E::StorageTex(1, bloomPong),
        });
        mBoundBlurSrc[fi][0] = bloomPing;
        mBoundBlurDst[fi][0] = bloomPong;
    }
    if (mBoundBlurSrc[fi][1] != bloomPong || mBoundBlurDst[fi][1] != bloomPing) {
        fc.device->UpdateBindGroup(mBlurGroups[fi][1], {
            E::Texture(0, bloomPong),
            E::StorageTex(1, bloomPing),
        });
        mBoundBlurSrc[fi][1] = bloomPong;
        mBoundBlurDst[fi][1] = bloomPing;
    }

    // 1. Prefilter -> bloomPing (pre-pass RenderGraph batch already transitioned bloomPing to StorageReadWrite)
    fc.cmd->BindComputePipeline(mPrefilterPipeline);
    fc.cmd->BindGroup(0, mPrefilterGroups[fi]);

    PrefilterPush ppc{};
    ppc.bloomSizeInvSize = {static_cast<float>(bw), static_cast<float>(bh),
                            1.0f / static_cast<float>(bw), 1.0f / static_cast<float>(bh)};
    ppc.params = {fc.settings->bloomThreshold, 0.45f, 12.0f, 0.0f};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(ppc), &ppc);
    fc.cmd->Dispatch(gx, gy, 1);

    // 2. Horizontal Blur: bloomPing -> bloomPong (single batched barrier)
    const rhi::TextureBarrierDesc hBarriers[2] = {
        {bloomPing, rhi::ResourceState::ShaderRead},
        {bloomPong, rhi::ResourceState::StorageReadWrite},
    };
    fc.cmd->TransitionBatch(hBarriers, 2);
    fc.cmd->BindComputePipeline(mBlurPipeline);
    fc.cmd->BindGroup(0, mBlurGroups[fi][0]);

    BlurPush bpc{ppc.bloomSizeInvSize, {1.0f, 0.0f, 0.0f, 0.0f}};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(bpc), &bpc);
    fc.cmd->Dispatch(gx, gy, 1);

    // 3. Vertical Blur: bloomPong -> bloomPing (single batched barrier)
    const rhi::TextureBarrierDesc vBarriers[2] = {
        {bloomPong, rhi::ResourceState::ShaderRead},
        {bloomPing, rhi::ResourceState::StorageReadWrite},
    };
    fc.cmd->TransitionBatch(vBarriers, 2);
    fc.cmd->BindGroup(0, mBlurGroups[fi][1]);
    bpc.direction = {0.0f, 1.0f, 0.0f, 0.0f};
    fc.cmd->PushConstants(rhi::ShaderStage::Compute, 0, sizeof(bpc), &bpc);
    fc.cmd->Dispatch(gx, gy, 1);

    fc.cmd->TransitionTexture(bloomPing, rhi::ResourceState::ShaderRead);
}

void BloomPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPrefilterPipeline);
    device.DestroyPipeline(mBlurPipeline);
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.DestroyBindGroup(mPrefilterGroups[fi]);
        device.DestroyBindGroup(mBlurGroups[fi][0]);
        device.DestroyBindGroup(mBlurGroups[fi][1]);
        mBoundPrefilterSrc[fi] = {};
        mBoundPrefilterDst[fi] = {};
        mBoundBlurSrc[fi][0] = {};
        mBoundBlurDst[fi][0] = {};
        mBoundBlurSrc[fi][1] = {};
        mBoundBlurDst[fi][1] = {};
    }
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
