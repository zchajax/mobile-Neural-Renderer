#include "passes/CompositePass.h"
#include "core/Log.h"
#include "render_graph/DebugViewRegistry.h"
#include "render_graph/RenderGraph.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

namespace mnr {

namespace {

const char* ResolveCompositeNeuralName(const FrameContext& fc, bool& outActive) {
    outActive = false;
    if (!fc.settings || !fc.targets) return nullptr;
    if (fc.settings->neuralMode == NeuralMode::TemporalUpscale || fc.settings->enableTaa) {
        outActive = true;
        return (fc.targets->historyIndex == 0) ? "Neural.History0" : "Neural.History1";
    }
    if (fc.settings->neuralMode == NeuralMode::InlineMaterialMlp) {
        outActive = true;
        return "Neural.Output";
    }
    return nullptr;
}

} // namespace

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
        mBindGroups[fi] = device.CreateBindGroup({mBindLayout, {}, "CompositeBG"});
        mBoundNeuralTex[fi] = {};
        mBoundBloomTex[fi] = {};
        mBoundIndirectGiTex[fi] = {};
        mBoundCustomTex[fi] = {};
    }

    if (!mBindLayout.IsValid() || !BuildPipeline(device, outputFormat)) {
        return false;
    }
    UpdateDescriptors(device, targets);
    return true;
}

void CompositePass::UpdateDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    const rhi::TextureHandle fallback = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        using E = rhi::BindGroupEntry;
        device.UpdateBindGroup(mBindGroups[fi], {
            E::Texture(0, targets.sceneColor),
            E::Texture(1, fallback),
            E::Texture(2, targets.albedo),
            E::Texture(3, targets.normalRoughness),
            E::Texture(4, targets.motionVectors),
            E::Texture(5, targets.depth),
            E::Texture(6, fallback),
            E::Texture(7, fallback),
            E::Texture(8, targets.aoBuffer),
            E::Sampler(9, targets.linearSampler),
            E::Sampler(10, targets.nearestSampler),
            E::Texture(11, targets.referenceColor.IsValid() ? targets.referenceColor : fallback),
            E::Texture(12, targets.sceneColor),
        });
        mBoundNeuralTex[fi] = fallback;
        mBoundBloomTex[fi] = fallback;
        mBoundIndirectGiTex[fi] = fallback;
        mBoundCustomTex[fi] = targets.sceneColor;
    }
}

void CompositePass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) {
    if (outputFormat != mCurrentFormat) {
        BuildPipeline(device, outputFormat);
    }
    UpdateDescriptors(device, targets);
}

void CompositePass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    bool resolvedActive = false;
    const char* neuralName = ResolveCompositeNeuralName(fc, resolvedActive);
    if (resolvedActive && neuralName && b.HasResource(neuralName)) {
        b.Read(neuralName, rhi::ResourceState::ShaderRead);
    }
    if (b.HasResource("Bloom.Ping")) {
        b.Read("Bloom.Ping", rhi::ResourceState::ShaderRead);
    }
    if (b.HasResource("IndirectGI")) {
        b.Read("IndirectGI", rhi::ResourceState::ShaderRead);
    }
    if (b.HasResource("ReferenceColor")) {
        b.Read("ReferenceColor", rhi::ResourceState::ShaderRead);
    }
}

void CompositePass::Execute(FrameContext& fc) {
    if (!fc.backbufferTexture.IsValid() || fc.frameIndex >= kMaxFramesInFlight) return;
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex;
    const rhi::TextureHandle fallback = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;

    bool resolvedActive = false;
    const char* neuralName = ResolveCompositeNeuralName(fc, resolvedActive);
    rhi::TextureHandle desiredNeuralTex = fallback;
    if (resolvedActive && neuralName && fc.blackboard) {
        const rhi::TextureHandle h = fc.blackboard->GetTexture(neuralName);
        if (h.IsValid()) {
            desiredNeuralTex = h;
        } else {
            resolvedActive = false;
        }
    }

    rhi::TextureHandle desiredBloomTex = fallback;
    if (fc.settings && fc.settings->enablePostProcess && fc.settings->enableBloom && fc.blackboard) {
        const rhi::TextureHandle h = fc.blackboard->GetTexture("Bloom.Ping");
        if (h.IsValid()) desiredBloomTex = h;
    }

    rhi::TextureHandle desiredGiTex = fallback;
    if (fc.blackboard) {
        const rhi::TextureHandle h = fc.blackboard->GetTexture("IndirectGI");
        if (h.IsValid()) desiredGiTex = h;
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

    std::vector<rhi::BindGroupEntry> updates;
    updates.reserve(4);
    if (mBoundNeuralTex[fi] != desiredNeuralTex && desiredNeuralTex.IsValid()) {
        updates.push_back(rhi::BindGroupEntry::Texture(1, desiredNeuralTex));
        mBoundNeuralTex[fi] = desiredNeuralTex;
    }
    if (mBoundBloomTex[fi] != desiredBloomTex && desiredBloomTex.IsValid()) {
        updates.push_back(rhi::BindGroupEntry::Texture(6, desiredBloomTex));
        mBoundBloomTex[fi] = desiredBloomTex;
    }
    if (mBoundIndirectGiTex[fi] != desiredGiTex && desiredGiTex.IsValid()) {
        updates.push_back(rhi::BindGroupEntry::Texture(7, desiredGiTex));
        mBoundIndirectGiTex[fi] = desiredGiTex;
    }
    if (mBoundCustomTex[fi] != desiredCustomTex && desiredCustomTex.IsValid()) {
        updates.push_back(rhi::BindGroupEntry::Texture(12, desiredCustomTex));
        mBoundCustomTex[fi] = desiredCustomTex;
    }
    if (!updates.empty()) {
        fc.device->UpdateBindGroup(mBindGroups[fi], updates);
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
    fc.cmd->BindGroup(0, mBindGroups[fi]);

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
        device.DestroyBindGroup(mBindGroups[fi]);
        mBoundNeuralTex[fi] = {};
        mBoundBloomTex[fi] = {};
        mBoundIndirectGiTex[fi] = {};
        mBoundCustomTex[fi] = {};
    }
    device.DestroyBindGroupLayout(mBindLayout);
}

} // namespace mnr
