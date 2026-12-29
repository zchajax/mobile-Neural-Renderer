#pragma once

#include "render_graph/RenderPass.h"

namespace mnr {

// Mobile Forward Translucent pass (UE5 Mobile / Unity URP style):
// Back-to-front sorted alpha-blended meshes drawn directly onto SceneColor against Reversed-Z Depth (read-only).
class TranslucentPass : public IRenderPass {
public:
    static constexpr uint32_t kMaxObjects = 2048;

    const char* GetName() const override { return "TranslucentPass (Forward)"; }
    glm::vec4 GetDebugColor() const override { return {0.30f, 0.88f, 0.92f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override {
        return fc.settings && fc.settings->enableTranslucency &&
               fc.settings->debugView != DebugViewMode::SpecularIbl;
    }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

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
        glm::vec4 texCompareParams;
    };

    struct ObjectGpuData {
        glm::mat4 model;
        glm::mat4 prevModel;
        glm::vec4 baseColor;
        glm::vec4 pbrParams;
    };

    rhi::BindGroupLayoutHandle mBindLayout;
    rhi::BindGroupHandle mBindGroups[kMaxFramesInFlight]{};
    rhi::PipelineHandle mPipeline;
    rhi::BufferHandle mFrameUbos[kMaxFramesInFlight]{};
    rhi::BufferHandle mObjSsbos[kMaxFramesInFlight]{};
};

} // namespace mnr
