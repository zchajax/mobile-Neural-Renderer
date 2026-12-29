#include "passes/CompositePass.h"
#include "core/Log.h"
#include "render_graph/DebugViewRegistry.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

namespace mnr {

bool CompositePass::BuildPipeline(rhi::IRhiDevice& device, rhi::Format outputFormat) {
    device.DestroyPipeline(mPipeline);
    rhi::GraphicsPipelineDesc pd{};
    pd.vertShader = "fullscreen.vert";
    pd.fragShader = "composite.frag";
    pd.colorFormats = {outputFormat};
    pd.depthTest = false;
    pd.depthWrite = false;
    pd.cullMode = rhi::CullMode::None;
    pd.bindGroupLayouts = {mBindLayout};
    pd.pushConstantSize = sizeof(PushConstants);
    pd.pushConstantStages = rhi::ShaderStage::Fragment;
    pd.debugName = "CompositePipeline";
    mPipeline = device.CreateGraphicsPipeline(pd);
    mCurrentFormat = outputFormat;
    return mPipeline.IsValid();
}

bool CompositePass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "CompositeBGL";
    for (uint32_t i = 0; i < 9; ++i) {
        bgl.entries.push_back({i, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Fragment});
    }
    bgl.entries.push_back({9,  rhi::BindingType::Sampler,        1, rhi::ShaderStage::Fragment});
    bgl.entries.push_back({10, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Fragment});
    bgl.entries.push_back({11, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Fragment});
    bgl.entries.push_back({12, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Fragment});
    mBindLayout = device.CreateBindGroupLayout(bgl);

    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        for (int s = 0; s < 3; ++s) {
            mBindGroups[fi][s] = device.CreateBindGroup({mBindLayout, {}, "CompositeBG"});
            mBoundCustomTex[fi][s] = {};
        }
    }

    if (!mBindLayout.IsValid() || !BuildPipeline(device, outputFormat)) {
        return false;
    }
    UpdateDescriptors(device, targets);
    return true;
}

void CompositePass::UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    rhi::TextureHandle neuralTexs[3] = {
        targets.neuralHistory[0],
        targets.neuralHistory[1],
        targets.neuralOutput
    };
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        for (int s = 0; s < 3; ++s) {
            using E = rhi::BindGroupEntry;
            device.UpdateBindGroup(mBindGroups[fi][s], {
                E::Texture(0, targets.sceneColor),
                E::Texture(1, neuralTexs[s]),
                E::Texture(2, targets.albedo),
                E::Texture(3, targets.normalRoughness),
                E::Texture(4, targets.motionVectors),
                E::Texture(5, targets.depth),
                E::Texture(6, targets.bloomPing),
                E::Texture(7, targets.indirectGi),
                E::Texture(8, targets.aoBuffer),
                E::Sampler(9, targets.linearSampler),
                E::Sampler(10, targets.nearestSampler),
                E::Texture(11, targets.referenceColor.IsValid() ? targets.referenceColor : targets.indirectGi),
                E::Texture(12, targets.sceneColor),
            });
            mBoundCustomTex[fi][s] = targets.sceneColor;
        }
    }
}

void CompositePass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) {
    if (outputFormat != mCurrentFormat) {
        BuildPipeline(device, outputFormat);
    }
    UpdateDescriptors(device, targets);
}

void CompositePass::Execute(FrameContext& fc) {
    if (!fc.backbufferTexture.IsValid() || fc.frameIndex >= kMaxFramesInFlight) return;
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex;

    uint32_t descIdx = 2;
    bool resolvedActive = false;
    if (fc.settings->neuralMode == NeuralMode::TemporalUpscale || fc.settings->enableTaa) {
        descIdx = targets.historyIndex;
        resolvedActive = true;
    } else if (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) {
        descIdx = 2;
        resolvedActive = true;
    } else {
        fc.cmd->TransitionTexture(targets.neuralOutput, rhi::ResourceState::ShaderRead);
    }

    if (!fc.settings->enablePostProcess || !fc.settings->enableBloom) {
        fc.cmd->TransitionTexture(targets.bloomPing, rhi::ResourceState::ShaderRead);
    }
    if (targets.indirectGi.IsValid()) {
        fc.cmd->TransitionTexture(targets.indirectGi, rhi::ResourceState::ShaderRead);
    }
    if (targets.referenceColor.IsValid()) {
        fc.cmd->TransitionTexture(targets.referenceColor, rhi::ResourceState::ShaderRead);
    }

    // Resolve optional custom published debug view (race-free per-frame-slot binding 12 update)
    const PublishedDebugView* activeCustom = fc.debugViews ? fc.debugViews->GetActiveSelection() : nullptr;
    rhi::TextureHandle desiredCustomTex = targets.sceneColor;
    bool customValid = false;
    if (activeCustom && activeCustom->texture.IsValid()) {
        const auto td = fc.device->GetTextureDesc(activeCustom->texture);
        const bool compatible = (td.width > 0 && td.height > 0) &&
                                (td.format != rhi::Format::Undefined) &&
                                (td.type == rhi::TextureType::Tex2D) &&
                                rhi::HasFlag(td.usage, rhi::TextureUsage::Sampled) &&
                                !rhi::IsDepthFormat(td.format) &&
                                td.format != rhi::Format::R32_Uint;
        if (compatible) {
            desiredCustomTex = activeCustom->texture;
            customValid = true;
            fc.cmd->TransitionTexture(desiredCustomTex, rhi::ResourceState::ShaderRead);
        }
    }
    if (mBoundCustomTex[fi][descIdx] != desiredCustomTex && desiredCustomTex.IsValid()) {
        fc.device->UpdateBindGroup(mBindGroups[fi][descIdx], {
            rhi::BindGroupEntry::Texture(12, desiredCustomTex),
        });
        mBoundCustomTex[fi][descIdx] = desiredCustomTex;
    }

    rhi::RenderPassBeginDesc rp{};
    rp.extent = targets.displayExtent;
    rp.colorAttachments = {
        {fc.backbufferTexture, {}, rhi::LoadOp::DontCare, rhi::StoreOp::Store, {0.0f, 0.0f, 0.0f, 1.0f},
         fc.device->IsHeadless() ? rhi::ResourceState::TransferSrc : rhi::ResourceState::Present}
    };
    fc.cmd->BeginRenderPass(rp);

    fc.cmd->SetViewport({0.0f, 0.0f, static_cast<float>(targets.displayExtent.width),
                         static_cast<float>(targets.displayExtent.height), 0.0f, 1.0f});
    fc.cmd->SetScissor({{0, 0}, targets.displayExtent});
    fc.cmd->BindGraphicsPipeline(mPipeline);
    fc.cmd->BindGroup(0, mBindGroups[fi][descIdx]);

    PushConstants pc{};
    pc.params = {
        customValid ? (100.0f + static_cast<float>(activeCustom->viz)) : static_cast<float>(fc.settings->debugView),
        customValid ? activeCustom->scale : fc.settings->splitPosition,
        fc.settings->exposure,
        resolvedActive ? 1.0f : 0.0f
    };
    pc.jitterAndScreen = {
        fc.camera ? fc.camera->GetJitterUv().x : 0.0f,
        fc.camera ? fc.camera->GetJitterUv().y : 0.0f,
        static_cast<float>(targets.displayExtent.width),
        static_cast<float>(targets.displayExtent.height)
    };
    const bool texCompareActive =
        !customValid &&
        targets.referenceColor.IsValid() &&
        fc.scene && fc.scene->HasPbrLabMaterials() &&
        fc.scene->IsReferencePbrResident() &&
        fc.scene->GetActiveTexCompressionMode() != TextureCompressionMode::Uncompressed &&
        (fc.settings->debugView != DebugViewMode::CompressionError) &&
        ((fc.settings->debugView == DebugViewMode::SplitCompare) ||
         (fc.settings->debugView == DebugViewMode::ErrorHeatmap) ||
         fc.settings->enableLoupe);
    const bool giSplitActive = !customValid && !texCompareActive && fc.settings->giShowBaselineSplit &&
                               fc.settings->giMode == GiMode::NeuralGi;
    pc.loupeParams = {
        fc.settings->loupeCenterUv.x,
        fc.settings->loupeCenterUv.y,
        fc.settings->enableLoupe ? fc.settings->loupeZoom : 0.0f,
        texCompareActive ? 2.0f : (giSplitActive ? 1.0f : 0.0f)
    };
    pc.postParams = {
        fc.settings->enableBloom ? fc.settings->bloomIntensity : 0.0f,
        static_cast<float>(fc.settings->tonemapMode),
        fc.settings->enableVignette ? 0.45f : 0.0f,
        fc.settings->enablePostProcess ? 1.0f : 0.0f
    };
    fc.cmd->PushConstants(rhi::ShaderStage::Fragment, 0, sizeof(pc), &pc);
    fc.cmd->Draw(3);

    // Draw ImGui overlay inside the same TBDR RenderPass (zero extra fullscreen pass!)
    if (fc.drawUiFn) {
        fc.drawUiFn(*fc.cmd);
    }

    fc.cmd->EndRenderPass();
}

void CompositePass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        for (int s = 0; s < 3; ++s) {
            device.DestroyBindGroup(mBindGroups[fi][s]);
            mBoundCustomTex[fi][s] = {};
        }
    }
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
