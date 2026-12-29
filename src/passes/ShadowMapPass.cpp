#include "passes/ShadowMapPass.h"
#include "scene/Scene.h"
#include "scene/TodLighting.h"

#include <algorithm>

namespace mnr {

bool ShadowMapPass::IsEnabled(const FrameContext& fc) const {
    if (fc.scene && fc.scene->GetPreset() == ScenePreset::DynamicGiLab) return false;
    return fc.settings && fc.settings->enableShadows;
}

void ShadowMapPass::UpdateSceneLighting(const Scene& scene, const RenderSettings& settings, RenderTargets& targets) {
    glm::vec3 target(0.0f, 1.5f, 0.0f);
    float halfExtent = 8.5f;
    float zNear = 0.5f;
    float zFar = 28.0f;
    float camBackDist = 13.5f;

    const ScenePreset preset = scene.GetPreset();
    const bool useTod = settings.enableTod && (preset != ScenePreset::CornellBox_GI);
    const float effectiveHour = useTod ? settings.todHour : 10.2f;
    const TodLightingState tod = ComputeTodLighting(effectiveHour);

    switch (preset) {
        case ScenePreset::CornellBox_GI:
            targets.lightDir = glm::normalize(glm::vec3(0.18f, 0.96f, 0.22f));
            targets.sunRadiance = glm::vec3(2.9f, 2.75f, 2.45f);
            targets.skyRadiance = glm::vec3(0.035f, 0.045f, 0.065f);
            targets.skyClearColor = glm::vec3(0.045f, 0.060f, 0.095f);
            targets.effectiveTodHour = 12.0f;
            target = {0.0f, 1.8f, 0.0f};
            halfExtent = 4.6f;
            zNear = 0.5f;
            zFar = 16.0f;
            camBackDist = 7.7f;
            break;
        case ScenePreset::SponzaAtrium_MultiLight:
            targets.lightDir = tod.sunDir;
            targets.sunRadiance = tod.sunRadiance;
            targets.skyRadiance = tod.skyRadiance;
            targets.skyClearColor = tod.skyClearColor;
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 3.2f, 0.0f};
            halfExtent = 12.2f;
            zNear = 1.0f;
            zFar = 38.0f;
            camBackDist = 18.0f;
            break;
        case ScenePreset::MaterialGallery_NTC:
            targets.lightDir = useTod ? tod.sunDir : glm::normalize(glm::vec3(0.45f, 0.82f, 0.42f));
            targets.sunRadiance = useTod ? tod.sunRadiance : glm::vec3(2.8f, 2.65f, 2.45f);
            targets.skyRadiance = useTod ? tod.skyRadiance : glm::vec3(0.28f, 0.42f, 0.68f);
            targets.skyClearColor = useTod ? tod.skyClearColor : glm::vec3(0.055f, 0.085f, 0.145f);
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 2.2f, -0.5f};
            halfExtent = 9.5f;
            zNear = 0.5f;
            zFar = 28.0f;
            camBackDist = 13.5f;
            break;
        case ScenePreset::TextureCompressionLab:
            targets.lightDir = useTod ? tod.sunDir : glm::normalize(glm::vec3(0.38f, 0.78f, 0.50f));
            targets.sunRadiance = useTod ? tod.sunRadiance : glm::vec3(2.9f, 2.75f, 2.55f);
            targets.skyRadiance = useTod ? tod.skyRadiance : glm::vec3(0.32f, 0.46f, 0.68f);
            targets.skyClearColor = useTod ? tod.skyClearColor : glm::vec3(0.055f, 0.075f, 0.115f);
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 1.5f, -1.2f};
            halfExtent = 10.5f;
            zNear = 0.5f;
            zFar = 32.0f;
            camBackDist = 15.0f;
            break;
        case ScenePreset::DynamicGiLab:
            // Calibrated DynamicGI_Lab studio: strictly zero sun/sky/background energy and finite identity lightViewProj
            targets.lightDir = glm::vec3(0.0f, 1.0f, 0.0f);
            targets.sunRadiance = glm::vec3(0.0f);
            targets.skyRadiance = glm::vec3(0.0f);
            targets.skyClearColor = glm::vec3(0.0f);
            targets.effectiveTodHour = 12.0f;
            targets.lightViewProj = glm::mat4(1.0f);
            return;
        case ScenePreset::SubPixelStress_NSS:
        default:
            targets.lightDir = useTod ? tod.sunDir : glm::normalize(glm::vec3(0.48f, 0.82f, 0.42f));
            targets.sunRadiance = useTod ? tod.sunRadiance : glm::vec3(2.8f, 2.65f, 2.45f);
            targets.skyRadiance = useTod ? tod.skyRadiance : glm::vec3(0.28f, 0.42f, 0.68f);
            targets.skyClearColor = useTod ? tod.skyClearColor : glm::vec3(0.055f, 0.085f, 0.145f);
            targets.effectiveTodHour = tod.hour;
            target = {0.0f, 1.4f, -0.8f};
            halfExtent = 9.0f;
            zNear = 0.5f;
            zFar = 28.0f;
            camBackDist = 13.5f;
            break;
    }

    glm::vec3 lightPos = target + targets.lightDir * camBackDist;
    const glm::vec3 upVec = (std::abs(targets.lightDir.y) > 0.99f)
                                ? glm::vec3(0.0f, 0.0f, 1.0f)
                                : glm::vec3(0.0f, 1.0f, 0.0f);
    glm::mat4 view = glm::lookAt(lightPos, target, upVec);
    glm::mat4 proj = glm::orthoRH_ZO(-halfExtent, halfExtent, -halfExtent, halfExtent, zNear, zFar);
    proj[1][1] *= -1.0f; // Vulkan Y-down clip space (matched by SPIRV-Cross --flip-vert-y on Metal)
    targets.lightViewProj = proj * view;
}

bool ShadowMapPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format /*outputFormat*/) {
    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "ShadowMapBGL";
    bgl.entries = {
        {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Vertex},
        {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Vertex},
    };
    mBindLayout = device.CreateBindGroupLayout(bgl);

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mUbos[i] = device.CreateBuffer({sizeof(ShadowUboGpu), rhi::BufferUsage::Uniform,
                                        rhi::MemoryUsage::CpuToGpu, true, "ShadowUBO"});
        mObjSsbos[i] = device.CreateBuffer({sizeof(ShadowObjGpu) * kMaxObjects, rhi::BufferUsage::Storage,
                                            rhi::MemoryUsage::CpuToGpu, true, "ShadowObjSSBO"});
        using E = rhi::BindGroupEntry;
        mBindGroups[i] = device.CreateBindGroup({
            mBindLayout,
            {E::Uniform(0, mUbos[i], sizeof(ShadowUboGpu)),
             E::StorageBuf(1, mObjSsbos[i], sizeof(ShadowObjGpu) * kMaxObjects)},
            "ShadowMapBG"
        });
    }

    rhi::GraphicsPipelineDesc pd{};
    pd.vertShader = "shadow_depth.vert";
    pd.fragShader = "shadow_depth.frag";
    pd.depthFormat = device.GetTextureDesc(targets.shadowMap).format;
    pd.depthTest = true;
    pd.depthWrite = true;
    pd.depthCompare = rhi::CompareOp::LessOrEqual;
    pd.cullMode = rhi::CullMode::Back;
    pd.vertexBindings = {Vertex::GetBindingDesc()};
    pd.vertexAttributes = {Vertex::GetAttributeDescs()[0]};
    pd.bindGroupLayouts = {mBindLayout};
    pd.pushConstantSize = sizeof(uint32_t);
    pd.pushConstantStages = rhi::ShaderStage::Vertex;
    pd.debugName = "ShadowMapPipeline";
    mPipeline = device.CreateGraphicsPipeline(pd);
    return mPipeline.IsValid();
}

void ShadowMapPass::OnResize(rhi::IRhiDevice& /*device*/, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {}

void ShadowMapPass::Execute(FrameContext& fc) {
    auto& targets = *fc.targets;
    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;

    if (fc.settings) {
        UpdateSceneLighting(*fc.scene, *fc.settings, targets);
    }

    ShadowUboGpu ubo{targets.lightViewProj};
    fc.device->UpdateBuffer(mUbos[fi], &ubo, sizeof(ubo));

    const auto& objs = fc.scene->GetObjects();
    uint32_t objCount = static_cast<uint32_t>(std::min<size_t>(objs.size(), kMaxObjects));
    auto* dst = static_cast<ShadowObjGpu*>(fc.device->GetBufferMappedPtr(mObjSsbos[fi]));
    for (uint32_t i = 0; i < objCount; ++i) {
        dst[i].model = objs[i].model;
    }
    if (objCount > 0) {
        fc.device->FlushMappedBuffer(mObjSsbos[fi], 0, sizeof(ShadowObjGpu) * objCount);
    }

    rhi::RenderPassBeginDesc rp{};
    rp.extent = targets.shadowExtent;
    rp.hasDepth = true;
    rp.depthAttachment = {targets.shadowMap, {}, rhi::LoadOp::Clear, rhi::StoreOp::Store,
                          1.0f, false, rhi::ResourceState::ShaderRead};
    fc.cmd->BeginRenderPass(rp);

    fc.cmd->SetViewport({0.0f, 0.0f, static_cast<float>(targets.shadowExtent.width),
                         static_cast<float>(targets.shadowExtent.height), 0.0f, 1.0f});
    fc.cmd->SetScissor({{0, 0}, targets.shadowExtent});
    fc.cmd->BindGraphicsPipeline(mPipeline);
    fc.cmd->BindGroup(0, mBindGroups[fi]);

    const auto& meshes = fc.scene->GetMeshes();
    for (uint32_t i = 0; i < objCount; ++i) {
        const auto& obj = objs[i];
        if (obj.material.baseColor.a < 0.99f || obj.material.emissive > 0.5f) continue;
        if (fc.scene->GetPreset() == ScenePreset::CornellBox_GI && obj.basePos.y > 4.9f) continue;
        if (obj.meshIndex >= meshes.size()) continue;

        const auto& mesh = meshes[obj.meshIndex];
        fc.cmd->PushConstants(rhi::ShaderStage::Vertex, 0, sizeof(uint32_t), &i);
        fc.cmd->BindVertexBuffer(0, mesh.vertexBuffer);
        fc.cmd->BindIndexBuffer(mesh.indexBuffer);
        fc.cmd->DrawIndexed(mesh.indexCount);
    }

    fc.cmd->EndRenderPass();
}

void ShadowMapPass::Destroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPipeline);
    for (auto& bg : mBindGroups) device.DestroyBindGroup(bg);
    device.DestroyBindGroupLayout(mBindLayout);
    for (auto& u : mUbos) device.DestroyBuffer(u);
    for (auto& s : mObjSsbos) device.DestroyBuffer(s);
}

} // namespace mnr
