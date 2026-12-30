#include "passes/LabDirectPass.h"
#include "core/Log.h"
#include "render_graph/DebugViewRegistry.h"
#include "render_graph/ResourceBlackboard.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <cstring>

namespace mnr {

bool LabDirectPass::IsEnabled(const FrameContext& fc) const {
    return fc.scene && fc.scene->GetPreset() == ScenePreset::DynamicGiLab;
}

bool LabDirectPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    static_assert(sizeof(IdFrameUboGpu) == 64, "IdFrameUboGpu size mismatch");
    static_assert(sizeof(LabDirectUboGpu) == 112, "std140 LabDirectUboGpu size mismatch");
    static_assert(sizeof(LabObjectGpu) == 48, "std430 LabObjectGpu size mismatch");
    static_assert(sizeof(LabLightGpu) == 64, "std430 LabLightGpu size mismatch");

    using E = rhi::BindGroupEntry;

    // --- Sub-pass A: Hardware depth-equal R32_Uint raster ID pass ---
    {
        rhi::BindGroupLayoutDesc bgl{};
        bgl.debugName = "LabObjectIdBGL";
        bgl.entries = {
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Vertex},
            {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Vertex},
        };
        mIdLayout = device.CreateBindGroupLayout(bgl);
        if (!mIdLayout.IsValid()) return false;

        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            mIdFrameUbos[i] = device.CreateBuffer({
                sizeof(IdFrameUboGpu), rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "LabIdFrameUBO"
            });
            mIdModelSsbos[i] = device.CreateBuffer({
                sizeof(glm::mat4) * kMaxLabObjects, rhi::BufferUsage::Storage, rhi::MemoryUsage::CpuToGpu, true, "LabIdModelsSSBO"
            });
            if (!GetMappedPassBuffer<IdFrameUboGpu>(device, mIdFrameUbos[i]) ||
                !GetMappedPassBuffer<glm::mat4>(device, mIdModelSsbos[i], kMaxLabObjects)) return false;

            mIdGroups[i] = device.CreateBindGroup({
                mIdLayout,
                {
                    E::Uniform(0, mIdFrameUbos[i], sizeof(IdFrameUboGpu)),
                    E::StorageBuf(1, mIdModelSsbos[i], sizeof(glm::mat4) * kMaxLabObjects),
                },
                "LabIdBG"
            });
            if (!mIdGroups[i].IsValid()) return false;
        }

        rhi::GraphicsPipelineDesc pd{};
        pd.vertShader = "lab_object_id.vert";
        pd.fragShader = "lab_object_id.frag";
        pd.colorFormats = {rhi::Format::R32_Uint};
        pd.depthFormat = device.GetTextureDesc(targets.depth).format;
        pd.depthTest = true;
        pd.depthWrite = false; // Read-only depth against G-Buffer depth!
        pd.depthCompare = rhi::CompareOp::Equal;
        pd.alphaBlend = false;
        pd.vertexBindings = {Vertex::GetBindingDesc()};
        pd.vertexAttributes = Vertex::GetAttributeDescs();
        pd.bindGroupLayouts = {mIdLayout};
        pd.pushConstantSize = sizeof(uint32_t) * 2;
        pd.pushConstantStages = rhi::ShaderStage::Vertex;
        pd.debugName = "LabObjectIdPipe";
        mIdPipeline = device.CreateGraphicsPipeline(pd);
        if (!mIdPipeline.IsValid()) {
            MNR_LOG_ERROR("LabDirectPass: failed to create LabObjectId graphics pipeline");
            return false;
        }
    }

    // --- Sub-pass B: FP32 Calibrated Direct Compute ---
    {
        rhi::BindGroupLayoutDesc bgl{};
        bgl.debugName = "LabDirectCompBGL";
        bgl.entries = {
            {0,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute}, // uDepth
            {1,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute}, // uNormalRoughness
            {2,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute}, // uAlbedo
            {3,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute}, // uObjectId (R32_Uint)
            {4,  rhi::BindingType::UniformBuffer,  1, rhi::ShaderStage::Compute}, // LabDirectUbo
            {5,  rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::Compute}, // uObjects
            {6,  rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::Compute}, // uLights
            {7,  rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute}, // uOutDirect
            {8,  rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute}, // uOutIndirect
            {9,  rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute}, // uOutSceneColor
            {10, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute}, // uOutLitLinear
        };
        mCompLayout = device.CreateBindGroupLayout(bgl);
        if (!mCompLayout.IsValid()) return false;

        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            mCompUbos[i] = device.CreateBuffer({
                sizeof(LabDirectUboGpu), rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "LabDirectUBO"
            });
            mCompObjSsbos[i] = device.CreateBuffer({
                sizeof(LabObjectGpu) * kMaxLabObjects, rhi::BufferUsage::Storage, rhi::MemoryUsage::CpuToGpu, true, "LabObjectsSSBO"
            });
            mCompLightSsbos[i] = device.CreateBuffer({
                sizeof(LabLightGpu) * kMaxLabLights, rhi::BufferUsage::Storage, rhi::MemoryUsage::CpuToGpu, true, "LabLightsSSBO"
            });
            if (!GetMappedPassBuffer<LabDirectUboGpu>(device, mCompUbos[i]) ||
                !GetMappedPassBuffer<LabObjectGpu>(device, mCompObjSsbos[i], kMaxLabObjects) ||
                !GetMappedPassBuffer<LabLightGpu>(device, mCompLightSsbos[i], kMaxLabLights)) return false;

            mCompGroups[i] = device.CreateBindGroup({
                mCompLayout,
                {
                    E::Uniform(4, mCompUbos[i], sizeof(LabDirectUboGpu)),
                    E::StorageBuf(5, mCompObjSsbos[i], sizeof(LabObjectGpu) * kMaxLabObjects),
                    E::StorageBuf(6, mCompLightSsbos[i], sizeof(LabLightGpu) * kMaxLabLights),
                },
                "LabDirectCompBG"
            });
            if (!mCompGroups[i].IsValid()) return false;
        }

        rhi::ComputePipelineDesc cpd{};
        cpd.compShader = "lab_direct.comp";
        cpd.bindGroupLayouts = {mCompLayout};
        cpd.workgroupSizeX = 8;
        cpd.workgroupSizeY = 8;
        cpd.workgroupSizeZ = 1;
        cpd.debugName = "LabDirectCompPipe";
        mCompPipeline = device.CreateComputePipeline(cpd);
        if (!mCompPipeline.IsValid()) {
            MNR_LOG_ERROR("LabDirectPass: failed to create LabDirect compute pipeline");
            return false;
        }
    }

    return true;
}

bool LabDirectPass::EnsureLabTargets(rhi::IRhiDevice& device, const RenderTargets& targets) {
    if (!targets.depth || !targets.normalRoughness || !targets.albedo || !targets.sceneColor) return false;
    if (mTargetsAllocated && mAllocatedExtent == targets.renderExtent) {
        return true;
    }
    if (mTargetsAllocated) {
        // OnResize should already have destroyed stale targets while GPU was idle; guard defensively
        MNR_LOG_ERROR("LabDirectPass: renderExtent mismatch without OnResize (%ux%u vs %ux%u)",
                      mAllocatedExtent.width, mAllocatedExtent.height,
                      targets.renderExtent.width, targets.renderExtent.height);
        return false;
    }

    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;
    if (rw == 0 || rh == 0) return false;

    const rhi::TextureUsage idUsage =
        rhi::TextureUsage::ColorAttachment | rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferSrc;
    const rhi::TextureUsage fp32Usage =
        rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
        rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;

    mObjectIdTex  = device.CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R32_Uint, idUsage, "RT_LabObjectId"});
    mLabDirect    = device.CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R32G32B32A32_Float, fp32Usage, "RT_LabDirectFP32"});
    mLabIndirect  = device.CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R32G32B32A32_Float, fp32Usage, "RT_LabIndirectFP32"});
    mLabLitLinear = device.CreateTexture({rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R32G32B32A32_Float, fp32Usage, "RT_LabLitLinearFP32"});

    if (!mObjectIdTex.IsValid() || !mLabDirect.IsValid() || !mLabIndirect.IsValid() || !mLabLitLinear.IsValid()) {
        MNR_LOG_ERROR("LabDirectPass: failed to allocate Lab GPU targets (%ux%u)", rw, rh);
        DestroyLabTargets(device);
        return false;
    }

    mAllocatedExtent = targets.renderExtent;
    mTargetsAllocated = true;
    UpdateComputeBindGroups(device, targets);
    return true;
}

void LabDirectPass::DestroyLabTargets(rhi::IRhiDevice& device) {
    device.DestroyTexture(mObjectIdTex);
    device.DestroyTexture(mLabDirect);
    device.DestroyTexture(mLabIndirect);
    device.DestroyTexture(mLabLitLinear);
    mTargetsAllocated = false;
    mAllocatedExtent = {0, 0};
}

void LabDirectPass::ReleaseLabTargets(rhi::IRhiDevice& device) {
    DestroyLabTargets(device);
}

void LabDirectPass::UpdateComputeBindGroups(rhi::IRhiDevice& device, const RenderTargets& targets) {
    if (!mTargetsAllocated) return;
    using E = rhi::BindGroupEntry;
    const std::vector<E> entries = {
        E::Texture(0, targets.depth),
        E::Texture(1, targets.normalRoughness),
        E::Texture(2, targets.albedo),
        E::Texture(3, mObjectIdTex),
        E::StorageTex(7, mLabDirect),
        E::StorageTex(8, mLabIndirect),
        E::StorageTex(9, targets.sceneColor),
        E::StorageTex(10, mLabLitLinear),
    };
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        device.UpdateBindGroup(mCompGroups[fi], entries);
    }
}

void LabDirectPass::OnResize(rhi::IRhiDevice& device, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {
    // Reallocate lazily in Execute, where failure can abort the frame.
    if (mTargetsAllocated) DestroyLabTargets(device);
}

void LabDirectPass::Execute(FrameContext& fc) {
    const uint32_t fi = fc.frameIndex;
    if (!mState || !fc.scene || !fc.camera || !fc.targets || !fc.device || !fc.cmd || fi >= kMaxFramesInFlight) {
        return fc.Fail("missing Lab state or invalid frame inputs");
    }
    auto& device = *fc.device;
    auto& cmd = *fc.cmd;
    auto& targets = *fc.targets;

    const auto& objects = fc.scene->GetObjects();
    const auto& meshes = fc.scene->GetMeshes();
    if (objects.size() != mState->objects.size()) return fc.Fail("Lab scene and state object counts differ");
    if (objects.size() > kMaxLabObjects || mState->lights.size() > kMaxLabLights) {
        return fc.Fail("Lab object or light count exceeds SSBO capacity");
    }
    const uint32_t objCount = static_cast<uint32_t>(objects.size());
    const uint32_t nLights = static_cast<uint32_t>(mState->lights.size());

    // Validate both stages before recording any ID draws.
    auto* idFrame = GetMappedPassBuffer<IdFrameUboGpu>(device, mIdFrameUbos[fi]);
    auto* models = GetMappedPassBuffer<glm::mat4>(device, mIdModelSsbos[fi], kMaxLabObjects);
    auto* compFrame = GetMappedPassBuffer<LabDirectUboGpu>(device, mCompUbos[fi]);
    auto* gpuObjs = GetMappedPassBuffer<LabObjectGpu>(device, mCompObjSsbos[fi], kMaxLabObjects);
    auto* gpuLights = GetMappedPassBuffer<LabLightGpu>(device, mCompLightSsbos[fi], kMaxLabLights);
    if (!idFrame || !models || !compFrame || !gpuObjs || !gpuLights) {
        return fc.Fail("Lab UBO or SSBO unmapped or undersized");
    }
    if (!EnsureLabTargets(device, targets)) return fc.Fail("Lab targets unavailable or incompatible");

    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;

    // -------------------------------------------------------------------------
    // Sub-pass A: Rasterize exact uint32 stableId into R32_Uint with depth-equal
    // -------------------------------------------------------------------------
    {
        idFrame->viewProjJittered = fc.camera->GetViewProjJittered();
        device.FlushMappedBuffer(mIdFrameUbos[fi], 0, sizeof(*idFrame));
        for (uint32_t i = 0; i < objCount; ++i) {
            if (objects[i].meshIndex >= meshes.size() || objects[i].stableId != mState->objects[i].stableId) {
                return fc.Fail("invalid Lab mesh index or mismatched object ID");
            }
            models[i] = objects[i].model;
        }
        if (objCount) device.FlushMappedBuffer(mIdModelSsbos[fi], 0, sizeof(*models) * objCount);

        // Ensure G-Buffer depth is in DepthRead state before read-only depth-equal sub-pass
        cmd.TransitionTexture(targets.depth, rhi::ResourceState::DepthRead);

        rhi::RenderPassBeginDesc rp{};
        rp.extent = {rw, rh};
        rp.debugName = "LabObjectIdPass";
        rhi::ColorAttachmentDesc ca{};
        ca.texture = mObjectIdTex;
        ca.loadOp = rhi::LoadOp::Clear;
        ca.storeOp = rhi::StoreOp::Store;
        ca.clearColor = {0.0f, 0.0f, 0.0f, 0.0f};
        ca.finalState = rhi::ResourceState::ShaderRead;
        rp.colorAttachments.push_back(ca);

        rp.hasDepth = true;
        rp.depthAttachment.texture = targets.depth;
        rp.depthAttachment.loadOp = rhi::LoadOp::Load;
        rp.depthAttachment.storeOp = rhi::StoreOp::Store;
        rp.depthAttachment.clearDepth = 0.0f;
        rp.depthAttachment.readOnly = true;
        rp.depthAttachment.finalState = rhi::ResourceState::DepthRead;

        cmd.BeginRenderPass(rp);
        cmd.SetViewport({0.0f, 0.0f, static_cast<float>(rw), static_cast<float>(rh), 0.0f, 1.0f});
        cmd.SetScissor({{0, 0}, {rw, rh}});
        cmd.BindGraphicsPipeline(mIdPipeline);
        cmd.BindGroup(0, mIdGroups[fi]);

        for (uint32_t i = 0; i < objCount; ++i) {
            const auto& obj = objects[i];
            const auto& mesh = meshes[obj.meshIndex];
            const uint32_t push[2] = {i, obj.stableId};
            cmd.PushConstants(rhi::ShaderStage::Vertex, 0, sizeof(push), push);
            cmd.BindVertexBuffer(0, mesh.vertexBuffer);
            cmd.BindIndexBuffer(mesh.indexBuffer, 0, rhi::IndexType::Uint32);
            cmd.DrawIndexed(mesh.indexCount, 1, 0, 0, 0);
        }
        cmd.EndRenderPass();
    }

    // -------------------------------------------------------------------------
    // Sub-pass B: FP32 calibrated Lambert direct pass + exact OBB occlusion
    // -------------------------------------------------------------------------
    {
        for (uint32_t i = 0; i < objCount; ++i) {
            const auto& o = mState->objects[i];
            LabObjectGpu go{};
            const float yawRad = static_cast<float>(o.yawDeg * (3.14159265358979323846 / 180.0));
            go.centerYaw = glm::vec4(static_cast<float>(o.center.x), static_cast<float>(o.center.y),
                                     static_cast<float>(o.center.z), yawRad);
            float idBits = 0.0f;
            std::memcpy(&idBits, &o.stableId, sizeof(uint32_t));
            go.halfSizeId = glm::vec4(static_cast<float>(o.fullSize.x * 0.5),
                                      static_cast<float>(o.fullSize.y * 0.5),
                                      static_cast<float>(o.fullSize.z * 0.5),
                                      idBits);
            go.linearAlbedoPad = glm::vec4(static_cast<float>(o.linearAlbedo.r),
                                           static_cast<float>(o.linearAlbedo.g),
                                           static_cast<float>(o.linearAlbedo.b),
                                           0.0f);
            gpuObjs[i] = go;
        }
        if (objCount) device.FlushMappedBuffer(mCompObjSsbos[fi], 0, sizeof(*gpuObjs) * objCount);

        for (uint32_t i = 0; i < nLights; ++i) {
            const auto& l = mState->lights[i];
            LabLightGpu gl{};
            gl.posType = glm::vec4(static_cast<float>(l.position.x), static_cast<float>(l.position.y),
                                   static_cast<float>(l.position.z),
                                   (l.type == LabLightType::Spot) ? 1.0f : 0.0f);
            gl.axisSoftening = glm::vec4(static_cast<float>(l.axis.x), static_cast<float>(l.axis.y),
                                         static_cast<float>(l.axis.z), static_cast<float>(l.softeningSq));
            gl.intensityInnerCos = glm::vec4(static_cast<float>(l.intensityRgb.r),
                                             static_cast<float>(l.intensityRgb.g),
                                             static_cast<float>(l.intensityRgb.b),
                                             static_cast<float>(l.innerCos));
            gl.outerCosPad = glm::vec4(static_cast<float>(l.outerCos), 0.0f, 0.0f, 0.0f);
            gpuLights[i] = gl;
        }
        if (nLights) device.FlushMappedBuffer(mCompLightSsbos[fi], 0, sizeof(*gpuLights) * nLights);

        LabDirectUboGpu ubo{};
        ubo.invViewProj = glm::inverse(fc.camera->GetViewProjJittered());
        ubo.renderSizeInvSize = glm::vec4(
            static_cast<float>(rw), static_cast<float>(rh),
            1.0f / static_cast<float>(rw), 1.0f / static_cast<float>(rh));
        ubo.countsAndMode = glm::uvec4(
            objCount, nLights,
            static_cast<uint32_t>(mInspectMode),
            mUseExactAlbedoById ? 1u : 0u);
        // Tight FP32 ray offsets matching Section 4.4 (origin offset = 1e-4 m, segment end eps = 1e-4 m)
        const float splitPos = fc.settings ? std::clamp(fc.settings->splitPosition, 0.0f, 1.0f) : 0.5f;
        ubo.params = glm::vec4(1e-4f, 1e-4f, splitPos, fc.camera->GetFarPlane());
        std::memcpy(compFrame, &ubo, sizeof(ubo));
        device.FlushMappedBuffer(mCompUbos[fi], 0, sizeof(ubo));

        cmd.TransitionTexture(targets.depth, rhi::ResourceState::DepthRead);
        cmd.TransitionTexture(targets.normalRoughness, rhi::ResourceState::ShaderRead);
        cmd.TransitionTexture(targets.albedo, rhi::ResourceState::ShaderRead);
        cmd.TransitionTexture(mObjectIdTex, rhi::ResourceState::ShaderRead);

        cmd.TransitionTexture(mLabDirect, rhi::ResourceState::StorageReadWrite);
        cmd.TransitionTexture(mLabIndirect, rhi::ResourceState::StorageReadWrite);
        cmd.TransitionTexture(mLabLitLinear, rhi::ResourceState::StorageReadWrite);
        cmd.TransitionTexture(targets.sceneColor, rhi::ResourceState::StorageReadWrite);

        cmd.BindComputePipeline(mCompPipeline);
        cmd.BindGroup(0, mCompGroups[fi]);
        cmd.Dispatch((rw + 7u) / 8u, (rh + 7u) / 8u, 1u);

        // Transition outputs to ShaderRead so CompositePass, LabGiSolverPass & readbacks see completed compute writes
        cmd.TransitionTexture(targets.sceneColor, rhi::ResourceState::ShaderRead);
        cmd.TransitionTexture(mLabDirect, rhi::ResourceState::ShaderRead);
        cmd.TransitionTexture(mLabIndirect, rhi::ResourceState::ShaderRead);
        cmd.TransitionTexture(mLabLitLinear, rhi::ResourceState::ShaderRead);

        if (fc.blackboard) {
            fc.blackboard->PublishTexture("Lab.ObjectId", mObjectIdTex);
            fc.blackboard->PublishTexture("Lab.Direct", mLabDirect);
            fc.blackboard->PublishTexture("Lab.Indirect", mLabIndirect);
            fc.blackboard->PublishTexture("Lab.LitLinear", mLabLitLinear);
        }

        if (fc.debugViews) {
            fc.debugViews->Publish("Lab / Direct D", mLabDirect, DebugVizMode::HdrTonemap, 1.0f);
            fc.debugViews->Publish("Lab / Lit Linear", mLabLitLinear, DebugVizMode::HdrTonemap, 1.0f);
            fc.debugViews->Publish("Lab / Indirect G", mLabIndirect, DebugVizMode::HdrTonemap, 1.0f);
        }
    }
}

void LabDirectPass::Destroy(rhi::IRhiDevice& device) {
    DestroyLabTargets(device);
    device.DestroyPipeline(mIdPipeline);
    device.DestroyPipeline(mCompPipeline);
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        device.DestroyBindGroup(mIdGroups[i]);
        device.DestroyBuffer(mIdFrameUbos[i]);
        device.DestroyBuffer(mIdModelSsbos[i]);
        device.DestroyBindGroup(mCompGroups[i]);
        device.DestroyBuffer(mCompUbos[i]);
        device.DestroyBuffer(mCompObjSsbos[i]);
        device.DestroyBuffer(mCompLightSsbos[i]);
    }
    device.DestroyBindGroupLayout(mIdLayout);
    device.DestroyBindGroupLayout(mCompLayout);
}

} // namespace mnr
