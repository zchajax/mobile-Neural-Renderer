#include "passes/TranslucentPass.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace mnr {

bool TranslucentPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "TranslucentBGL";
    bgl.entries = {
        {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::AllGraphics},
        {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::AllGraphics},
    };
    mBindLayout = device.CreateBindGroupLayout(bgl);

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mFrameUbos[i] = device.CreateBuffer({sizeof(FrameUniformsGpu), rhi::BufferUsage::Uniform,
                                             rhi::MemoryUsage::CpuToGpu, true, "TransFrameUBO"});
        mObjSsbos[i] = device.CreateBuffer({sizeof(ObjectGpuData) * kMaxObjects, rhi::BufferUsage::Storage,
                                            rhi::MemoryUsage::CpuToGpu, true, "TransObjSSBO"});
        using E = rhi::BindGroupEntry;
        mBindGroups[i] = device.CreateBindGroup({
            mBindLayout,
            {E::Uniform(0, mFrameUbos[i], sizeof(FrameUniformsGpu)),
             E::StorageBuf(1, mObjSsbos[i], sizeof(ObjectGpuData) * kMaxObjects)},
            "TranslucentBG"
        });
    }

    rhi::GraphicsPipelineDesc pd{};
    pd.vertShader = "translucent.vert";
    pd.fragShader = "translucent.frag";
    pd.colorFormats = {device.GetTextureDesc(targets.sceneColor).format};
    pd.depthFormat = device.GetTextureDesc(targets.depth).format;
    pd.depthTest = true;
    pd.depthWrite = false;
    pd.alphaBlend = true;
    pd.depthCompare = rhi::CompareOp::GreaterOrEqual;
    pd.cullMode = rhi::CullMode::None;
    pd.vertexBindings = {Vertex::GetBindingDesc()};
    pd.vertexAttributes = Vertex::GetAttributeDescs();
    pd.bindGroupLayouts = {mBindLayout};
    pd.pushConstantSize = sizeof(uint32_t);
    pd.pushConstantStages = rhi::ShaderStage::Vertex;
    pd.debugName = "TranslucentPipeline";
    mPipeline = device.CreateGraphicsPipeline(pd);
    return mPipeline.IsValid();
}

void TranslucentPass::OnResize(rhi::IRhiDevice& /*device*/, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {}

void TranslucentPass::Execute(FrameContext& fc) {
    const auto& objs = fc.scene->GetObjects();
    const glm::vec3 camPos = fc.camera->GetPosition();

    std::vector<std::pair<float, uint32_t>> sorted;
    uint32_t objCount = static_cast<uint32_t>(std::min<size_t>(objs.size(), kMaxObjects));
    for (uint32_t i = 0; i < objCount; ++i) {
        if (objs[i].material.baseColor.a < 0.99f) {
            glm::vec3 d = glm::vec3(objs[i].model[3]) - camPos;
            sorted.push_back({glm::dot(d, d), i});
        }
    }
    if (sorted.empty()) return;

    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;

    FrameUniformsGpu ubo{};
    ubo.viewProjJittered = fc.camera->GetViewProjJittered();
    ubo.viewProjUnjittered = fc.camera->GetViewProjUnjittered();
    ubo.prevViewProjUnjittered = fc.camera->GetPrevViewProjUnjittered();
    ubo.lightViewProj = targets.lightViewProj;
    ubo.cameraPosTime = glm::vec4(camPos, fc.scene->GetElapsedTime());
    ubo.sunDirIntensity = glm::vec4(targets.lightDir, 1.0f);
    ubo.sunColorAndHour = glm::vec4(targets.sunRadiance, targets.effectiveTodHour);
    ubo.skyColorAndFactor = glm::vec4(targets.skyRadiance,
                                      (fc.settings && fc.settings->enableTod) ? 1.0f : 0.0f);
    fc.device->UpdateBuffer(mFrameUbos[fi], &ubo, sizeof(ubo));

    auto* dst = static_cast<ObjectGpuData*>(fc.device->GetBufferMappedPtr(mObjSsbos[fi]));
    for (uint32_t i = 0; i < static_cast<uint32_t>(sorted.size()); ++i) {
        const auto& src = objs[sorted[i].second];
        dst[i].model = src.model;
        dst[i].prevModel = src.prevModel;
        dst[i].baseColor = src.material.baseColor;
        dst[i].pbrParams = {src.material.roughness, src.material.metallic, src.material.emissive,
                            static_cast<float>(src.material.textureIndex)};
    }
    fc.device->FlushMappedBuffer(mObjSsbos[fi], 0, sizeof(ObjectGpuData) * sorted.size());

    rhi::RenderPassBeginDesc rp{};
    rp.extent = targets.renderExtent;
    rp.colorAttachments = {
        {targets.sceneColor, {}, rhi::LoadOp::Load, rhi::StoreOp::Store, {}, rhi::ResourceState::ShaderRead}
    };
    rp.hasDepth = true;
    rp.depthAttachment = {targets.depth, {}, rhi::LoadOp::Load, rhi::StoreOp::Store,
                          0.0f, /*readOnly=*/true, rhi::ResourceState::ShaderRead};
    fc.cmd->BeginRenderPass(rp);

    fc.cmd->SetViewport({0.0f, 0.0f, static_cast<float>(targets.renderExtent.width),
                         static_cast<float>(targets.renderExtent.height), 0.0f, 1.0f});
    fc.cmd->SetScissor({{0, 0}, targets.renderExtent});
    fc.cmd->BindGraphicsPipeline(mPipeline);
    fc.cmd->BindGroup(0, mBindGroups[fi]);

    const auto& meshes = fc.scene->GetMeshes();
    for (uint32_t i = 0; i < static_cast<uint32_t>(sorted.size()); ++i) {
        const auto& obj = objs[sorted[i].second];
        if (obj.meshIndex >= meshes.size()) continue;
        const auto& mesh = meshes[obj.meshIndex];
        fc.cmd->PushConstants(rhi::ShaderStage::Vertex, 0, sizeof(uint32_t), &i);
        fc.cmd->BindVertexBuffer(0, mesh.vertexBuffer);
        fc.cmd->BindIndexBuffer(mesh.indexBuffer);
        fc.cmd->DrawIndexed(mesh.indexCount);
    }

    fc.cmd->EndRenderPass();
}

void TranslucentPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    for (auto& bg : mBindGroups) device.DestroyBindGroup(bg);
    device.DestroyBindGroupLayout(mBindLayout);
    for (auto& u : mFrameUbos) device.DestroyBuffer(u);
    for (auto& s : mObjSsbos) device.DestroyBuffer(s);
}

} // namespace mnr
