#include "passes/GtaoPass.h"
#include "render_graph/RenderGraph.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>

namespace mnr {

bool GtaoPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc gBgl{};
    gBgl.debugName = "GtaoBGL";
    gBgl.entries = {
        {0, rhi::BindingType::UniformBuffer,  1, rhi::ShaderStage::Compute},
        {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {3, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
    };
    mGtaoBindLayout = device.CreateBindGroupLayout(gBgl);

    rhi::BindGroupLayoutDesc dBgl{};
    dBgl.debugName = "GtaoDenoiseBGL";
    dBgl.entries = {
        {0, rhi::BindingType::UniformBuffer,  1, rhi::ShaderStage::Compute},
        {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {5, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        {6, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        {7, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {8, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
        {9, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute},
    };
    mDenoiseBindLayout = device.CreateBindGroupLayout(dBgl);

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            mUbos[f][v] = device.CreateBuffer({sizeof(GtaoUboGpu), rhi::BufferUsage::Uniform,
                                               rhi::MemoryUsage::CpuToGpu, true,
                                               v == 0 ? "GtaoUBO_Main" : "GtaoUBO_Ref"});
            mGtaoGroups[f][v] = device.CreateBindGroup({mGtaoBindLayout, {}, "GtaoBG"});
            mDenoiseGroups[f][v] = device.CreateBindGroup({mDenoiseBindLayout, {}, "GtaoDenoiseBG"});
        }
    }

    mGtaoPipeline = device.CreateComputePipeline({"gtao.comp", {mGtaoBindLayout}, 0, "GtaoPipe"});
    mDenoisePipeline = device.CreateComputePipeline({"gtao_denoise.comp", {mDenoiseBindLayout}, 0, "GtaoDenoisePipe"});
    if (!mGtaoPipeline.IsValid() || !mDenoisePipeline.IsValid()) {
        return false;
    }

    UpdateDescriptors(device, targets);
    return true;
}

void GtaoPass::UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    const rhi::TextureHandle aoPlaceholder = targets.aoBuffer;
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            device.UpdateBindGroup(mGtaoGroups[f][v], {
                E::Uniform(0, mUbos[f][v], sizeof(GtaoUboGpu)),
                E::Texture(1, targets.depth),
                E::Texture(2, targets.normalRoughness),
                E::StorageTex(3, aoPlaceholder),
                E::Texture(4, targets.sceneColor),
            });
            device.UpdateBindGroup(mDenoiseGroups[f][v], {
                E::Uniform(0, mUbos[f][v], sizeof(GtaoUboGpu)),
                E::Texture(1, aoPlaceholder),
                E::Texture(2, targets.depth),
                E::Texture(3, targets.normalRoughness),
                E::Texture(4, targets.albedo),
                E::StorageTex(5, targets.aoBuffer),
                E::StorageTex(6, targets.sceneColor),
                E::Texture(7, aoPlaceholder),
                E::Texture(8, targets.motionVectors),
                E::Sampler(9, targets.linearSampler),
            });
            mBoundAoRaw[f][v] = aoPlaceholder;
            mBoundAoHistory[f][v] = aoPlaceholder;
        }
    }
}

void GtaoPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    mPrevJitterUv = {0.0f, 0.0f};
    UpdateDescriptors(device, targets);
}

void GtaoPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    const bool enabled = (fc.settings == nullptr) || fc.settings->enableGtao;
    if (!enabled || !fc.targets) return;

    const uint32_t rw = std::max(1u, fc.targets->renderExtent.width);
    const uint32_t rh = std::max(1u, fc.targets->renderExtent.height);
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    b.CreateTransient("Gtao.Raw",
                      {rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R8_Unorm, storageUsage, "RG_GtaoRaw"},
                      rhi::ResourceState::Undefined);
    b.AcquirePersistent("Gtao.History",
                        {rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R8_Unorm, storageUsage, "RG_GtaoHistory"},
                        {1.0f, 1.0f, 1.0f, 1.0f}, true, false);
}

void GtaoPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const bool enabled = (fc.settings == nullptr) || fc.settings->enableGtao;

    if (!enabled) {
        if (fc.allowHistoryWrite) {
            targets.aoHistoryValid = false;
        }
        fc.cmd->ClearColorTexture(targets.aoBuffer, {1.0f, 1.0f, 1.0f, 1.0f});
        fc.cmd->TransitionTexture(targets.aoBuffer, rhi::ResourceState::ShaderRead);
        return;
    }

    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;
    const uint32_t vi = (fc.viewRole == RenderViewRole::TexCompareRef) ? 1u : 0u;
    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;

    const rhi::TextureHandle aoRaw = fc.blackboard ? fc.blackboard->GetTexture("Gtao.Raw") : targets.aoRaw;
    const rhi::TextureHandle aoHistory = fc.blackboard ? fc.blackboard->GetTexture("Gtao.History") : targets.aoHistory;
    if (!aoRaw.IsValid() || !aoHistory.IsValid()) {
        return fc.Fail("GtaoPass: missing pooled Gtao.Raw or Gtao.History");
    }
    if (fc.blackboard && fc.blackboard->WasPersistentReset("Gtao.History")) {
        targets.aoHistoryValid = false;
    }

    if (mBoundAoRaw[fi][vi] != aoRaw) {
        fc.device->UpdateBindGroup(mGtaoGroups[fi][vi], {
            rhi::BindGroupEntry::StorageTex(3, aoRaw),
        });
    }
    if (mBoundAoRaw[fi][vi] != aoRaw || mBoundAoHistory[fi][vi] != aoHistory) {
        fc.device->UpdateBindGroup(mDenoiseGroups[fi][vi], {
            rhi::BindGroupEntry::Texture(1, aoRaw),
            rhi::BindGroupEntry::Texture(7, aoHistory),
        });
        mBoundAoRaw[fi][vi] = aoRaw;
        mBoundAoHistory[fi][vi] = aoHistory;
    }

    const glm::mat4 view = fc.camera ? fc.camera->GetView() : glm::mat4(1.0f);
    const glm::mat4 proj = fc.camera ? fc.camera->GetProjJittered() : glm::mat4(1.0f);
    const float projScaleY = std::abs(proj[1][1]) * 0.5f * static_cast<float>(rh);
    const glm::vec2 currJitterUv = fc.camera ? fc.camera->GetJitterUv() : glm::vec2(0.0f);
    const bool histValid = targets.aoHistoryValid;
    const glm::vec2 jitterDelta = histValid ? (currJitterUv - mPrevJitterUv) : glm::vec2(0.0f);

    const bool neuralGiActive = fc.HasFlag("IndirectGI.Active");

    const bool halfRes = fc.settings && fc.settings->gtaoHalfRes;
    const uint32_t rawW = halfRes ? std::max(1u, (rw + 1u) / 2u) : rw;
    const uint32_t rawH = halfRes ? std::max(1u, (rh + 1u) / 2u) : rh;

    GtaoUboGpu ubo{};
    ubo.view = view;
    ubo.projUnproj = {
        2.0f / proj[0][0],
        2.0f / proj[1][1],
        (-1.0f + proj[2][0]) / proj[0][0],
        (-1.0f + proj[2][1]) / proj[1][1]
    };
    ubo.depthUnproj = {proj[3][2], proj[2][2], jitterDelta.x, jitterDelta.y};
    ubo.renderSizeInvSize = {
        static_cast<float>(rw), static_cast<float>(rh),
        1.0f / static_cast<float>(std::max(rw, 1u)),
        1.0f / static_cast<float>(std::max(rh, 1u))
    };
    ubo.params = {
        fc.settings ? fc.settings->gtaoRadius : 0.55f,
        fc.settings ? fc.settings->gtaoIntensity : 1.15f,
        projScaleY,
        0.0f
    };
    ubo.flags = {neuralGiActive ? 0.0f : 1.0f, histValid ? 1.0f : 0.0f, halfRes ? 1.0f : 0.0f, 0.0f};
    ubo.aoRawSizeInvSize = {
        static_cast<float>(rawW), static_cast<float>(rawH),
        1.0f / static_cast<float>(rawW),
        1.0f / static_cast<float>(rawH)
    };
    fc.device->UpdateBuffer(mUbos[fi][vi], &ubo, sizeof(ubo));

    // Stage 1: Horizon-based GTAO -> pooled Gtao.Raw
    fc.cmd->TransitionTexture(aoRaw, rhi::ResourceState::StorageReadWrite);
    fc.cmd->BindComputePipeline(mGtaoPipeline);
    fc.cmd->BindGroup(0, mGtaoGroups[fi][vi]);
    fc.cmd->Dispatch((rawW + 7) / 8, (rawH + 7) / 8, 1);

    // Stage 2: Edge-aware 5x5 bilateral + temporal denoise -> targets.aoBuffer (single batched barrier)
    const rhi::TextureBarrierDesc stage2Barriers[4] = {
        {aoRaw, rhi::ResourceState::ShaderRead},
        {aoHistory, rhi::ResourceState::ShaderRead},
        {targets.aoBuffer, rhi::ResourceState::StorageReadWrite},
        {targets.sceneColor, rhi::ResourceState::StorageReadWrite},
    };
    fc.cmd->TransitionBatch(stage2Barriers, 4);

    fc.cmd->BindComputePipeline(mDenoisePipeline);
    fc.cmd->BindGroup(0, mDenoiseGroups[fi][vi]);
    fc.cmd->Dispatch((rw + 7) / 8, (rh + 7) / 8, 1);

    // Persist denoised AO into aoHistory ONLY when this view owns temporal history writes
    if (fc.allowHistoryWrite) {
        fc.cmd->CopyTexture(targets.aoBuffer, aoHistory, {rw, rh});
        const rhi::TextureBarrierDesc endBarriers[3] = {
            {aoHistory, rhi::ResourceState::ShaderRead},
            {targets.aoBuffer, rhi::ResourceState::ShaderRead},
            {targets.sceneColor, rhi::ResourceState::ShaderRead},
        };
        fc.cmd->TransitionBatch(endBarriers, 3);
        mPrevJitterUv = currJitterUv;
        targets.aoHistoryValid = true;
    } else {
        const rhi::TextureBarrierDesc endBarriers[2] = {
            {targets.aoBuffer, rhi::ResourceState::ShaderRead},
            {targets.sceneColor, rhi::ResourceState::ShaderRead},
        };
        fc.cmd->TransitionBatch(endBarriers, 2);
    }
}

void GtaoPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mGtaoPipeline);
    device.DestroyPipeline(mDenoisePipeline);
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            device.DestroyBindGroup(mGtaoGroups[f][v]);
            device.DestroyBindGroup(mDenoiseGroups[f][v]);
            device.DestroyBuffer(mUbos[f][v]);
            mBoundAoRaw[f][v] = {};
            mBoundAoHistory[f][v] = {};
        }
    }
    device.DestroyBindGroupLayout(mGtaoBindLayout);
    device.DestroyBindGroupLayout(mDenoiseBindLayout);
}

} // namespace mnr
