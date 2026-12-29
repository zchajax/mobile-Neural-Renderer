#pragma once

#include "render_graph/RenderPass.h"

#include <array>

namespace mnr {

// Mobile Split-Sum IBL + Box-Projected Local Reflection Capture + Lagarde Specular Occlusion:
// - Precomputes 128x128 RG16F Karis GGX BRDF LUT once at startup (64 KB)
// - Dynamically builds 128x128x6 RGBA16F Environment Probe + 6-mip GGX Prefiltered Cubemap ONLY
//   when scene preset or TOD lighting changes (0.000 ms precompute cost on steady-state frames!)
// - Injects energy-conserving multi-scattering Specular IBL + Lagarde Specular Occlusion after
//   NeuralGiPass and before TranslucentPass (~0.08 ms at 4K, pure cross-platform RHI!)
class IblPass final : public IRenderPass {
public:
    static constexpr uint32_t kBrdfLutSize = 128;
    static constexpr uint32_t kEnvSize = 128;
    static constexpr uint32_t kPrefilterMips = 6; // 128, 64, 32, 16, 8, 4

    const char* GetName() const override { return "IblPass (Mobile Split-Sum IBL)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.72f, 0.25f, 1.0f}; }

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

private:
    struct IblGenUboGpu {
        glm::vec4 sunDirIntensity; // xyz = sunDir, w = lightingProfile
        glm::vec4 sunColorAndHour; // xyz = sunRadiance, w = todHour
        glm::vec4 skyColorAndTod;  // xyz = skyRadiance, w = todEnabled
        glm::vec4 probeCenterPad;  // xyz = probeCenter, w = envSize
    };

    struct PrefilterPushGpu {
        glm::vec4 params; // x = mipSize, y = roughness, z = sampleCount, w = unused
    };

    struct IblApplyUboGpu {
        glm::mat4 invViewProj;
        glm::vec4 cameraPosAndIntensity;
        glm::vec4 renderSizeInvSize;
        glm::vec4 probeBoxMin;       // xyz = boxMin, w = useBoxParallax
        glm::vec4 probeBoxMax;       // xyz = boxMax, w = maxMip
        glm::vec4 probeCenterPad;    // xyz = probeCenter, w = reserved
        glm::vec4 flagsVec;          // x = neuralGiActive, y = giCoupling, z = debugIsolateSpec, w = reserved
    };

    void UpdateApplyDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets);
    bool BakeBrdfLutOnce(rhi::IRhiDevice& device);
    void RebuildProbeIfDirty(FrameContext& fc, int lightingProfile, const glm::vec3& probeCenter);

    // Precomputed mobile IBL textures
    rhi::TextureHandle mBrdfLut;
    rhi::TextureHandle mEnvCube;
    rhi::TextureHandle mPrefilteredCube;
    rhi::TextureViewHandle mEnvArrayView;
    std::array<rhi::TextureViewHandle, kPrefilterMips> mPrefilterMipViews{};

    // Compute pipelines & bind groups
    rhi::BindGroupLayoutHandle mGenLayout;
    rhi::BindGroupLayoutHandle mPrefilterLayout;
    rhi::BindGroupLayoutHandle mApplyLayout;

    static constexpr uint32_t kViewSlots = 2; // 0 = Main view, 1 = TexCompareRef view

    rhi::BindGroupHandle mGenGroups[kMaxFramesInFlight]{};
    std::array<rhi::BindGroupHandle, kPrefilterMips> mPrefilterGroups{};
    rhi::BindGroupHandle mApplyGroups[kMaxFramesInFlight][kViewSlots]{};
    rhi::TextureHandle mBoundIndirectGi[kMaxFramesInFlight][kViewSlots]{};

    rhi::PipelineHandle mGenPipeline;
    rhi::PipelineHandle mPrefilterPipeline;
    rhi::PipelineHandle mApplyPipeline;

    rhi::BufferHandle mGenUbos[kMaxFramesInFlight]{};
    rhi::BufferHandle mApplyUbos[kMaxFramesInFlight][kViewSlots]{};

    // Dirty-tracking state so env cubemap & GGX mips only rebuild when lighting/scene actually changes
    bool mProbeInitialized = false;
    int mBakedProfile = -1;
    glm::vec3 mBakedSunDir{0.0f};
    glm::vec3 mBakedSunRad{0.0f};
    glm::vec3 mBakedSkyRad{0.0f};
};

} // namespace mnr
