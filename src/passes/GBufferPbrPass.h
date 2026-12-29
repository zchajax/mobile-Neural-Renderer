#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

class GBufferPbrPass : public IRenderPass {
public:
    static constexpr uint32_t kMaxObjects = 2048;

    const char* GetName() const override { return "GBufferPbrPass"; }
    glm::vec4 GetDebugColor() const override { return {0.20f, 0.75f, 0.45f, 1.0f}; }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    void UpdateSceneTextures(rhi::IRhiDevice& device, const Scene& scene, rhi::SamplerHandle repeatSampler);
    void UpdateShadowDescriptor(rhi::IRhiDevice& device, const RenderTargets& targets);

private:
    struct FrameUniformsGpu {
        glm::mat4 viewProjJittered;
        glm::mat4 viewProjUnjittered;
        glm::mat4 prevViewProjUnjittered;
        glm::mat4 lightViewProj;
        glm::vec4 cameraPosTime;
        glm::vec4 renderSizeInvSize;
        glm::vec4 displaySizeInvSize;
        glm::vec4 jitterParams;
        glm::vec4 sunDirIntensity;
        glm::vec4 mipAndSceneParams;
        glm::vec4 shadowTexelSize;
        glm::vec4 sunColorAndHour;
        glm::vec4 skyColorAndFactor;
        glm::vec4 texCompareParams; // x=texSplitActive, y=splitPos, z=texErrorHeatmap, w=normalMapStrength
    };

    struct ObjectGpuData {
        glm::mat4 model;
        glm::mat4 prevModel;
        glm::vec4 baseColor;
        glm::vec4 pbrParams;   // roughness, metallic, emissive, textureIndex
        glm::vec4 extraParams; // pbrArrayIndex (-1 legacy), normalStrength, 0, 0
    };

    static constexpr uint32_t kViewSlots = 2; // 0 = Main view, 1 = TexCompareRef view

    rhi::BindGroupLayoutHandle mLayout;
    rhi::BindGroupLayoutHandle mNtcInlineSet0Layout;
    rhi::BindGroupLayoutHandle mNtcInlineLayout;
    rhi::BindGroupHandle mGroups[kMaxFramesInFlight][kViewSlots]{};
    rhi::BindGroupHandle mNtcInlineSet0Groups[kMaxFramesInFlight][kViewSlots]{};
    rhi::BindGroupHandle mNtcInlineGroupQuality;
    rhi::BindGroupHandle mNtcInlineGroupFast32;
    bool mNtcInlineQualityBound = false;
    bool mNtcInlineFast32Bound = false;

    rhi::PipelineHandle mPipeline;
    rhi::PipelineHandle mNtcInlineFp32Pipeline;
    rhi::PipelineHandle mNtcInlineFp16Pipeline;
    rhi::PipelineHandle mNtcInlineFast32Fp16Pipeline;

    rhi::BufferHandle mFrameUbos[kMaxFramesInFlight][kViewSlots]{};
    rhi::BufferHandle mObjectSsbos[kMaxFramesInFlight]{};
};

} // namespace mnr
