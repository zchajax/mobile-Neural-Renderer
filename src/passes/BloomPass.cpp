#include "passes/BloomPass.h"
#include "render_graph/PassHelpers.h"
#include "render_graph/RenderGraph.h"
#include "rhi/ShaderReflection.h"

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

bool BloomPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {
    mPrefilterPipeline = rhi::CreateComputePipelineReflected(
        device, "bloom_prefilter.comp", mBindLayout, "BloomPrefilterPipe");
    if (!mPrefilterPipeline.IsValid()) {
        Destroy(device);
        return false;
    }
    mBlurPipeline = rhi::CreateComputePipelineWithLayoutReflected(
        device, "bloom_blur.comp", {mBindLayout}, "BloomBlurPipe");
    if (!mBlurPipeline.IsValid()) {
        Destroy(device);
        return false;
    }
    return true;
}

void BloomPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (!fc.targets) return;
    const uint32_t bw = std::max(1u, fc.targets->bloomExtent.width);
    const uint32_t bh = std::max(1u, fc.targets->bloomExtent.height);
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    const char* srcName = ResolveBloomSourceName(fc);
    b.Read(b.HasResource(srcName) ? srcName : "SceneColor", rhi::ResourceState::ShaderRead);
    b.CreateTransient("Bloom.Ping",
                      {bw, bh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_BloomPing"},
                      rhi::ResourceState::StorageReadWrite);
    b.CreateTransient("Bloom.Pong",
                      {bw, bh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_BloomPong"},
                      rhi::ResourceState::Undefined);
}

void BloomPass::Execute(FrameContext& fc) {
    if (!fc.targets || !fc.blackboard) return fc.Fail("BloomPass: invalid frame context");
    auto& targets = *fc.targets;
    const uint32_t bw = targets.bloomExtent.width;
    const uint32_t bh = targets.bloomExtent.height;
    const uint32_t gx = PassHelpers::DivUp(bw, 8u);
    const uint32_t gy = PassHelpers::DivUp(bh, 8u);

    rhi::TextureHandle srcTex = fc.blackboard->GetTexture(ResolveBloomSourceName(fc));
    if (!srcTex.IsValid()) srcTex = fc.blackboard->SceneColor();
    const rhi::TextureHandle bloomPing = fc.blackboard->GetTexture("Bloom.Ping");
    const rhi::TextureHandle bloomPong = fc.blackboard->GetTexture("Bloom.Pong");
    if (!srcTex.IsValid() || !bloomPing.IsValid() || !bloomPong.IsValid()) {
        return fc.Fail("BloomPass: missing transient bloom textures");
    }

    using E = rhi::BindGroupEntry;
    const glm::vec4 sizeInv{static_cast<float>(bw), static_cast<float>(bh),
                            1.0f / static_cast<float>(bw), 1.0f / static_cast<float>(bh)};

    // 1. Prefilter -> bloomPing
    const PrefilterPush ppc{sizeInv, {fc.settings->bloomThreshold, 0.45f, 12.0f, 0.0f}};
    if (!PassHelpers::DispatchCompute(fc, mPrefilterPipeline, mBindLayout,
                                      {E::Texture(0, srcTex), E::StorageTex(1, bloomPing), E::Sampler(2, targets.linearSampler)},
                                      gx, gy, 1u, ppc)) {
        return;
    }

    // 2. Horizontal Blur: bloomPing -> bloomPong
    const rhi::TextureBarrierDesc hBarriers[2] = {
        {bloomPing, rhi::ResourceState::ShaderRead},
        {bloomPong, rhi::ResourceState::StorageReadWrite},
    };
    fc.cmd->TransitionBatch(hBarriers, 2);
    const BlurPush hpc{sizeInv, {1.0f, 0.0f, 0.0f, 0.0f}};
    if (!PassHelpers::DispatchCompute(fc, mBlurPipeline, mBindLayout,
                                      {E::Texture(0, bloomPing), E::StorageTex(1, bloomPong), E::Sampler(2, targets.linearSampler)},
                                      gx, gy, 1u, hpc)) {
        return;
    }

    // 3. Vertical Blur: bloomPong -> bloomPing
    const rhi::TextureBarrierDesc vBarriers[2] = {
        {bloomPong, rhi::ResourceState::ShaderRead},
        {bloomPing, rhi::ResourceState::StorageReadWrite},
    };
    fc.cmd->TransitionBatch(vBarriers, 2);
    const BlurPush vpc{sizeInv, {0.0f, 1.0f, 0.0f, 0.0f}};
    if (!PassHelpers::DispatchCompute(fc, mBlurPipeline, mBindLayout,
                                      {E::Texture(0, bloomPong), E::StorageTex(1, bloomPing), E::Sampler(2, targets.linearSampler)},
                                      gx, gy, 1u, vpc)) {
        return;
    }

    fc.cmd->TransitionTexture(bloomPing, rhi::ResourceState::ShaderRead);
}

void BloomPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPrefilterPipeline);
    device.DestroyPipeline(mBlurPipeline);
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
