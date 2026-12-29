#include "passes/GBufferPbrPass.h"
#include "core/FileSystem.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mnr {

bool GBufferPbrPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    {
        rhi::BindGroupLayoutDesc d{};
        d.debugName = "GBufferPbrSet0Layout";
        d.entries.push_back({0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::AllGraphics});
        d.entries.push_back({1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::AllGraphics});
        d.entries.push_back({2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Fragment});
        // Multi-channel PBR texture arrays (bindings 3..5 = Active mode, 6..8 = Reference Ground Truth)
        for (uint32_t b = 3; b <= 8; ++b) {
            d.entries.push_back({b, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Fragment, rhi::TextureType::Tex2DArray});
        }
        d.entries.push_back({9,  rhi::BindingType::Sampler, 1, rhi::ShaderStage::Fragment});
        d.entries.push_back({10, rhi::BindingType::Sampler, 1, rhi::ShaderStage::Fragment});
        // Descriptor array placed LAST (binding 11 -> Metal Argument Buffer [[id(11..19)]]) to avoid ID overlap
        d.entries.push_back({11, rhi::BindingType::SampledTexture, Scene::kMaxTextures, rhi::ShaderStage::Fragment});
        mLayout = device.CreateBindGroupLayout(d);
        if (!mLayout.IsValid()) return false;
    }

    // Dedicated contiguous Set 0 layout for NTC-Inline (bindings 0..8, zero sparse Metal [[id(N)]] gaps)
    {
        rhi::BindGroupLayoutDesc d{};
        d.debugName = "GBufferNtcInlineSet0Layout";
        d.entries.push_back({0, rhi::BindingType::UniformBuffer,  1, rhi::ShaderStage::AllGraphics});
        d.entries.push_back({1, rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::AllGraphics});
        d.entries.push_back({2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Fragment});
        for (uint32_t b = 3; b <= 5; ++b) {
            d.entries.push_back({b, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Fragment, rhi::TextureType::Tex2DArray});
        }
        d.entries.push_back({6, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Fragment});
        d.entries.push_back({7, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Fragment});
        d.entries.push_back({8, rhi::BindingType::SampledTexture, Scene::kMaxTextures, rhi::ShaderStage::Fragment});
        mNtcInlineSet0Layout = device.CreateBindGroupLayout(d);
    }

    // Set 1 layout for Zero-Cache NTC-Inline fragment decoder (0 extra samplers — stays at Vulkan 1.1 16-sampler floor!)
    mNtcInlineLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Fragment},
            {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Fragment},
            {2, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Fragment},
        },
        "GBufferNtcInlineSet1Layout"
    });

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mObjectSsbos[i] = device.CreateBuffer({
            sizeof(ObjectGpuData) * kMaxObjects, rhi::BufferUsage::Storage, rhi::MemoryUsage::CpuToGpu, true, "ObjectSSBO"
        });
        if (!GetMappedPassBuffer<ObjectGpuData>(device, mObjectSsbos[i], kMaxObjects)) return false;
        using E = rhi::BindGroupEntry;
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            mFrameUbos[i][v] = device.CreateBuffer({
                sizeof(FrameUniformsGpu), rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true,
                v == 0 ? "FrameUBO_Main" : "FrameUBO_Ref"
            });
            if (!GetMappedPassBuffer<FrameUniformsGpu>(device, mFrameUbos[i][v])) return false;
            const std::vector<E> commonBufs = {
                E::Uniform(0, mFrameUbos[i][v], sizeof(FrameUniformsGpu)),
                E::StorageBuf(1, mObjectSsbos[i], sizeof(ObjectGpuData) * kMaxObjects),
            };
            mGroups[i][v] = device.CreateBindGroup({mLayout, commonBufs, "GBufferSet0Group"});
            if (!mGroups[i][v].IsValid()) return false;
            mNtcInlineSet0Groups[i][v] = device.CreateBindGroup({mNtcInlineSet0Layout, commonBufs, "GBufferNtcInlineSet0Group"});
        }
    }

    mNtcInlineGroupQuality = device.CreateBindGroup({mNtcInlineLayout, {}, "GBufferNtcInlineQualityGroup"});
    mNtcInlineGroupFast32 = device.CreateBindGroup({mNtcInlineLayout, {}, "GBufferNtcInlineFast32Group"});

    rhi::GraphicsPipelineDesc pd{};
    pd.vertShader = "gbuffer_pbr.vert";
    pd.fragShader = "gbuffer_pbr.frag";
    pd.colorFormats = {
        device.GetTextureDesc(targets.sceneColor).format,
        device.GetTextureDesc(targets.albedo).format,
        device.GetTextureDesc(targets.normalRoughness).format,
        device.GetTextureDesc(targets.motionVectors).format,
    };
    pd.depthFormat = device.GetTextureDesc(targets.depth).format;
    pd.depthTest = true;
    pd.depthWrite = true;
    pd.depthCompare = rhi::CompareOp::GreaterOrEqual; // Reversed-Z
    pd.vertexBindings = {Vertex::GetBindingDesc()};
    pd.vertexAttributes = Vertex::GetAttributeDescs();
    pd.bindGroupLayouts = {mLayout};
    pd.pushConstantSize = sizeof(uint32_t) * 2; // { objectIndex, forceRef }
    pd.pushConstantStages = rhi::ShaderStage::AllGraphics;
    pd.debugName = "GBufferPbrPipe";
    mPipeline = device.CreateGraphicsPipeline(pd);
    if (!mPipeline.IsValid()) {
        return false;
    }

    rhi::GraphicsPipelineDesc ntcPd = pd;
    ntcPd.bindGroupLayouts = {mNtcInlineSet0Layout, mNtcInlineLayout};
    ntcPd.fragShader = "gbuffer_pbr_ntc_inline.frag";
    ntcPd.debugName = "GBufferNtcInlineFp32Pipe";
    mNtcInlineFp32Pipeline = device.CreateGraphicsPipeline(ntcPd);

    if (device.GetCaps().supportsFloat16) {
        ntcPd.fragShader = "gbuffer_pbr_ntc_inline_fp16.frag";
        ntcPd.debugName = "GBufferNtcInlineFp16Pipe";
        mNtcInlineFp16Pipeline = device.CreateGraphicsPipeline(ntcPd);

        ntcPd.fragShader = "gbuffer_pbr_ntc_inline_fast32_fp16.frag";
        ntcPd.debugName = "GBufferNtcInlineFast32Fp16Pipe";
        mNtcInlineFast32Fp16Pipeline = device.CreateGraphicsPipeline(ntcPd);
    }

    UpdateShadowDescriptor(device, targets);
    return true;
}

void GBufferPbrPass::UpdateShadowDescriptor(rhi::IRhiDevice& device, const RenderTargets& targets) {
    if (!targets.shadowMap.IsValid() || !targets.shadowSampler.IsValid()) return;
    using E = rhi::BindGroupEntry;
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            device.UpdateBindGroup(mGroups[f][v], {
                E::Texture(2, targets.shadowMap),
                E::Sampler(10, targets.shadowSampler),
            });
            device.UpdateBindGroup(mNtcInlineSet0Groups[f][v], {
                E::Texture(2, targets.shadowMap),
                E::Sampler(7, targets.shadowSampler),
            });
        }
    }
}

void GBufferPbrPass::UpdateSceneTextures(rhi::IRhiDevice& device, const Scene& scene, rhi::SamplerHandle repeatSampler) {
    const auto& textures = scene.GetTextures();
    if (textures.empty()) return;

    const auto& activePbr = scene.GetActivePbrArraySet();
    const auto& refPbr = scene.GetReferencePbrArraySet();

    using E = rhi::BindGroupEntry;
    std::vector<E> entries;
    entries.reserve(Scene::kMaxTextures + 7);
    std::vector<E> ntcEntries;
    ntcEntries.reserve(Scene::kMaxTextures + 4);
    for (uint32_t i = 0; i < Scene::kMaxTextures; ++i) {
        const rhi::TextureHandle tex = textures[(i < textures.size()) ? i : 0];
        entries.push_back(E::Texture(11, tex, i));
        ntcEntries.push_back(E::Texture(8, tex, i));
    }
    if (activePbr.valid && refPbr.valid) {
        const rhi::TextureHandle pbrTexs[6] = {
            activePbr.albedoArray, activePbr.normalArray, activePbr.ormArray,
            refPbr.albedoArray, refPbr.normalArray, refPbr.ormArray
        };
        for (uint32_t k = 0; k < 6; ++k) entries.push_back(E::Texture(3u + k, pbrTexs[k]));
        for (uint32_t k = 0; k < 3; ++k) ntcEntries.push_back(E::Texture(3u + k, pbrTexs[3u + k]));
    }
    entries.push_back(E::Sampler(9, repeatSampler));
    ntcEntries.push_back(E::Sampler(6, repeatSampler));

    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            device.UpdateBindGroup(mGroups[f][v], entries);
            device.UpdateBindGroup(mNtcInlineSet0Groups[f][v], ntcEntries);
        }
    }

    // Bind Zero-Cache NTC-Inline Set 1 buffers whenever NtcDecoder is initialized
    mNtcInlineQualityBound = false;
    mNtcInlineFast32Bound = false;
    const NtcDecoder& dec = scene.GetNtcDecoder();
    if (dec.IsInitialized() && dec.GetAllLatentsBuffer().IsValid() &&
        dec.GetSharedWeightsBuffer().IsValid() && dec.GetMatMetaBuffer().IsValid()) {
        device.UpdateBindGroup(mNtcInlineGroupQuality, {
            E::StorageBuf(0, dec.GetAllLatentsBuffer()),
            E::StorageBuf(1, dec.GetSharedWeightsBuffer()),
            E::StorageBuf(2, dec.GetMatMetaBuffer()),
        });
        mNtcInlineQualityBound = true;

        if (dec.HasFastWeights()) {
            device.UpdateBindGroup(mNtcInlineGroupFast32, {
                E::StorageBuf(0, dec.GetAllLatentsBuffer()),
                E::StorageBuf(1, dec.GetFastWeightsBuffer()),
                E::StorageBuf(2, dec.GetMatMetaBuffer()),
            });
            mNtcInlineFast32Bound = true;
        }
    }
}

void GBufferPbrPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    UpdateShadowDescriptor(device, targets);
}

void GBufferPbrPass::Execute(FrameContext& fc) {
    const uint32_t fi = fc.frameIndex;
    const uint32_t vi = static_cast<uint32_t>(fc.viewRole);
    if (!fc.device || !fc.cmd || !fc.targets || !fc.scene || !fc.camera ||
        fi >= kMaxFramesInFlight || vi >= kViewSlots) {
        return fc.Fail("invalid G-buffer frame or view");
    }
    const bool forceReference = (fc.viewRole == RenderViewRole::TexCompareRef);
    auto& targets = *fc.targets;
    if (!targets.renderExtent.width || !targets.renderExtent.height ||
        !targets.displayExtent.width || !targets.displayExtent.height ||
        !targets.sceneColor || !targets.albedo || !targets.normalRoughness || !targets.motionVectors || !targets.depth) {
        return fc.Fail("invalid G-buffer targets or extent");
    }
    const auto& objs = fc.scene->GetObjects();
    const auto& meshes = fc.scene->GetMeshes();
    if (objs.size() > kMaxObjects) return fc.Fail("G-buffer object count exceeds SSBO capacity");
    const uint32_t objCount = static_cast<uint32_t>(objs.size());
    auto* frame = GetMappedPassBuffer<FrameUniformsGpu>(*fc.device, mFrameUbos[fi][vi]);
    auto* dstObjs = GetMappedPassBuffer<ObjectGpuData>(*fc.device, mObjectSsbos[fi], kMaxObjects);
    if (!frame || !dstObjs) return fc.Fail("G-buffer frame UBO or object SSBO unmapped or undersized");

    FrameUniformsGpu ubo{};
    ubo.viewProjJittered = fc.camera->GetViewProjJittered();
    ubo.viewProjUnjittered = fc.camera->GetViewProjUnjittered();
    ubo.prevViewProjUnjittered = fc.camera->GetPrevViewProjUnjittered();
    ubo.lightViewProj = targets.lightViewProj;
    ubo.cameraPosTime = glm::vec4(fc.camera->GetPosition(), fc.scene->GetElapsedTime());
    ubo.renderSizeInvSize = glm::vec4(
        static_cast<float>(targets.renderExtent.width), static_cast<float>(targets.renderExtent.height),
        1.0f / static_cast<float>(targets.renderExtent.width), 1.0f / static_cast<float>(targets.renderExtent.height));
    ubo.displaySizeInvSize = glm::vec4(
        static_cast<float>(targets.displayExtent.width), static_cast<float>(targets.displayExtent.height),
        1.0f / static_cast<float>(targets.displayExtent.width), 1.0f / static_cast<float>(targets.displayExtent.height));
    ubo.jitterParams = glm::vec4(fc.camera->GetJitterUv(), fc.camera->GetJitterPixels());
    ubo.sunDirIntensity = glm::vec4(targets.lightDir, 1.0f);
    float mipBias = 0.0f;
    if (fc.settings && fc.settings->enableNegativeMipBias &&
        fc.settings->neuralMode == NeuralMode::TemporalUpscale &&
        fc.settings->renderScale < 0.99f) {
        mipBias = std::log2(std::max(fc.settings->renderScale, 0.125f));
    }
    bool shadowsOn = fc.settings && fc.settings->enableShadows;
    ubo.mipAndSceneParams = glm::vec4(
        mipBias,
        fc.scene->GetLightingProfile(),
        shadowsOn ? 1.0f : 0.0f,
        fc.settings ? fc.settings->shadowBias : 0.0025f);
    float ambientScale = 1.0f;
    if (fc.settings) {
        if (fc.settings->giMode == GiMode::Off) {
            ambientScale = 0.0f;
        } else if (fc.settings->giMode == GiMode::NeuralGi) {
            const ScenePreset sp = fc.scene->GetPreset();
            if (sp == ScenePreset::CornellBox_GI || sp == ScenePreset::SponzaAtrium_MultiLight) {
                ambientScale = 0.0f;
            }
        }
    }
    ubo.shadowTexelSize = glm::vec4(
        1.0f / static_cast<float>(std::max(targets.shadowExtent.width, 1u)),
        1.0f / static_cast<float>(std::max(targets.shadowExtent.height, 1u)),
        0.035f, ambientScale);
    ubo.sunColorAndHour = glm::vec4(targets.sunRadiance, targets.effectiveTodHour);
    ubo.skyColorAndFactor = glm::vec4(targets.skyRadiance,
                                      (fc.settings && fc.settings->enableTod) ? 1.0f : 0.0f);
    const bool inTexLab = fc.scene->HasPbrLabMaterials();
    const bool refPbrReady = inTexLab && fc.scene->IsReferencePbrResident();
    const bool texSplitActive = refPbrReady && fc.settings && fc.settings->texSplitCompare &&
                                (fc.settings->debugView == DebugViewMode::SplitCompare);
    const bool texErrActive = !forceReference && refPbrReady && fc.settings &&
                              (fc.settings->debugView == DebugViewMode::CompressionError);
    ubo.texCompareParams = glm::vec4(
        texSplitActive ? 1.0f : 0.0f,
        fc.settings ? fc.settings->splitPosition : 0.5f,
        texErrActive ? 1.0f : 0.0f,
        fc.settings ? fc.settings->normalMapStrength : 1.0f);
    std::memcpy(frame, &ubo, sizeof(ubo));
    fc.device->FlushMappedBuffer(mFrameUbos[fi][vi], 0, sizeof(ubo));

    // Upload per-object transform & material SSBO
    const uint32_t ntcMatCount = static_cast<uint32_t>(std::max<size_t>(fc.scene->GetNtcDecoder().GetMaterialCount(), 1u));
    for (uint32_t i = 0; i < objCount; ++i) {
        if (objs[i].meshIndex >= meshes.size()) return fc.Fail("G-buffer mesh index out of range");
        const auto& mesh = meshes[objs[i].meshIndex];
        if (!mesh.vertexBuffer || !mesh.indexBuffer) return fc.Fail("missing G-buffer mesh buffers");
        dstObjs[i].model = objs[i].model;
        dstObjs[i].prevModel = objs[i].prevModel;
        dstObjs[i].baseColor = objs[i].material.baseColor;
        dstObjs[i].pbrParams = {objs[i].material.roughness, objs[i].material.metallic,
                                objs[i].material.emissive, static_cast<float>(objs[i].material.textureIndex)};
        dstObjs[i].extraParams = {static_cast<float>(objs[i].material.pbrArrayIndex),
                                  objs[i].material.normalStrength,
                                  static_cast<float>(ntcMatCount), 0.0f};
    }
    if (objCount) fc.device->FlushMappedBuffer(mObjectSsbos[fi], 0, sizeof(ObjectGpuData) * objCount);

    rhi::RenderPassBeginDesc rp{};
    rp.extent = targets.renderExtent;
    rp.debugName = "GBufferPbrPass";
    rp.colorAttachments = {
        {targets.sceneColor, {}, rhi::LoadOp::Clear, rhi::StoreOp::Store,
         {targets.skyClearColor.r, targets.skyClearColor.g, targets.skyClearColor.b, 1.0f},
         rhi::ResourceState::ShaderRead},
        {targets.albedo, {}, rhi::LoadOp::Clear, rhi::StoreOp::Store,
         {0.0f, 0.0f, 0.0f, 0.0f}, rhi::ResourceState::ShaderRead},
        {targets.normalRoughness, {}, rhi::LoadOp::Clear, rhi::StoreOp::Store,
         {0.0f, 1.0f, 0.0f, 1.0f}, rhi::ResourceState::ShaderRead},
        {targets.motionVectors, {}, rhi::LoadOp::Clear, rhi::StoreOp::Store,
         {0.0f, 0.0f, -1.0f, -1.0f}, rhi::ResourceState::ShaderRead}, // xy=motion, zw=invalid UV2
    };
    rp.hasDepth = true;
    rp.depthAttachment = {
        targets.depth, {}, rhi::LoadOp::Clear, rhi::StoreOp::Store,
        0.0f, false, rhi::ResourceState::ShaderRead
    };

    rhi::PipelineHandle activePipe = mPipeline;
    rhi::BindGroupHandle inlineGroup;
    const bool wantNtcInline =
        !forceReference && inTexLab &&
        fc.scene->GetActiveTexCompressionMode() == TextureCompressionMode::NtcInline &&
        mNtcInlineQualityBound;
    if (wantNtcInline) {
        const bool allowFp16 = !fc.settings || fc.settings->useFp16Hint;
        const bool wantFast32 = fc.settings && fc.settings->ntcInlineFast32 &&
                                mNtcInlineFast32Bound && allowFp16 &&
                                mNtcInlineFast32Fp16Pipeline.IsValid();
        if (wantFast32) {
            activePipe = mNtcInlineFast32Fp16Pipeline;
            inlineGroup = mNtcInlineGroupFast32;
        } else if (allowFp16 && mNtcInlineFp16Pipeline.IsValid()) {
            activePipe = mNtcInlineFp16Pipeline;
            inlineGroup = mNtcInlineGroupQuality;
        } else if (mNtcInlineFp32Pipeline.IsValid()) {
            activePipe = mNtcInlineFp32Pipeline;
            inlineGroup = mNtcInlineGroupQuality;
        }
        if (activePipe != mPipeline && (!inlineGroup || !mNtcInlineSet0Groups[fi][vi])) {
            return fc.Fail("missing NTC-inline G-buffer bindings");
        }
    }

    fc.cmd->BeginRenderPass(rp);
    fc.cmd->SetViewport({0.0f, 0.0f,
                         static_cast<float>(targets.renderExtent.width),
                         static_cast<float>(targets.renderExtent.height), 0.0f, 1.0f});
    fc.cmd->SetScissor({{0, 0}, targets.renderExtent});
    fc.cmd->BindGraphicsPipeline(activePipe);
    fc.cmd->BindGroup(0, inlineGroup.IsValid() ? mNtcInlineSet0Groups[fi][vi] : mGroups[fi][vi]);
    if (inlineGroup.IsValid()) {
        fc.cmd->BindGroup(1, inlineGroup);
    }

    for (uint32_t i = 0; i < objCount; ++i) {
        const auto& obj = objs[i];
        // Translucent meshes are rendered in Forward TranslucentPass after Opaque GBuffer
        if (obj.material.baseColor.a < 0.99f) continue;
        const auto& mesh = meshes[obj.meshIndex];

        const uint32_t pushVals[2] = {i, forceReference ? 1u : 0u};
        fc.cmd->PushConstants(rhi::ShaderStage::AllGraphics, 0, sizeof(pushVals), pushVals);
        fc.cmd->BindVertexBuffer(0, mesh.vertexBuffer, 0);
        fc.cmd->BindIndexBuffer(mesh.indexBuffer, 0, rhi::IndexType::Uint32);
        fc.cmd->DrawIndexed(mesh.indexCount, 1, 0, 0, 0);
    }

    fc.cmd->EndRenderPass();
}

void GBufferPbrPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    device.DestroyPipeline(mNtcInlineFp32Pipeline);
    device.DestroyPipeline(mNtcInlineFp16Pipeline);
    device.DestroyPipeline(mNtcInlineFast32Fp16Pipeline);
    for (uint32_t f = 0; f < kMaxFramesInFlight; ++f) {
        for (uint32_t v = 0; v < kViewSlots; ++v) {
            device.DestroyBindGroup(mGroups[f][v]);
            device.DestroyBindGroup(mNtcInlineSet0Groups[f][v]);
            device.DestroyBuffer(mFrameUbos[f][v]);
        }
        device.DestroyBuffer(mObjectSsbos[f]);
    }
    device.DestroyBindGroup(mNtcInlineGroupQuality);
    device.DestroyBindGroup(mNtcInlineGroupFast32);
    device.DestroyBindGroupLayout(mLayout);
    device.DestroyBindGroupLayout(mNtcInlineSet0Layout);
    device.DestroyBindGroupLayout(mNtcInlineLayout);
    mNtcInlineQualityBound = false;
    mNtcInlineFast32Bound = false;
}

} // namespace mnr
