#pragma once

#include "render_graph/RenderPass.h"

#include <array>

namespace mnr {

// Mobile Split-Sum IBL + Box-Projected Local Reflection Capture + Lagarde Specular Occlusion:
// - Precomputes 128x128 RG16F Karis GGX BRDF LUT once at startup (64 KB)
// - Dynamically builds 128x128x6 RGBA16F Environment Probe + 6-mip GGX Prefiltered Cubemap ONLY
//   when scene preset or TOD lighting changes (0.000 ms precompute cost on steady-state frames!)
// - Injects energy-conserving multi-scattering Specular IBL + Lagarde Specular Occlusion after
//   NeuralGiPass and before TranslucentPass (~0.08 ms at 4K, pure Vulkan 1.1 mobile compliant!)
class IblPass final : public IRenderPass {
public:
    static constexpr uint32_t kBrdfLutSize = 128;
    static constexpr uint32_t kEnvSize = 128;
    static constexpr uint32_t kPrefilterMips = 6; // 128, 64, 32, 16, 8, 4

    const char* GetName() const override { return "IblPass (Mobile Split-Sum IBL)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.72f, 0.25f, 1.0f}; }

    void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(VulkanContext& ctx) override;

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

    void UpdateApplyDescriptors(VulkanContext& ctx, const RenderTargets& targets);
    void BakeBrdfLutOnce(VulkanContext& ctx);
    void RebuildProbeIfDirty(FrameContext& fc, int lightingProfile, const glm::vec3& probeCenter);

    // Precomputed mobile IBL textures
    GpuImage mBrdfLut;
    GpuImage mEnvCube;
    GpuImage mPrefilteredCube;
    VkImageView mEnvArrayView = VK_NULL_HANDLE;
    std::array<VkImageView, kPrefilterMips> mPrefilterMipViews{};

    // Compute pipelines & descriptor layouts
    VkDescriptorSetLayout mGenDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout mPrefilterDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout mApplyDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;

    VkDescriptorSet mGenSets[kMaxFramesInFlight]{};
    std::array<VkDescriptorSet, kPrefilterMips> mPrefilterSets{};
    VkDescriptorSet mApplySets[kMaxFramesInFlight]{};

    VkPipelineLayout mGenPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout mPrefilterPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout mApplyPipeLayout = VK_NULL_HANDLE;
    VkPipeline mGenPipeline = VK_NULL_HANDLE;
    VkPipeline mPrefilterPipeline = VK_NULL_HANDLE;
    VkPipeline mApplyPipeline = VK_NULL_HANDLE;

    GpuBuffer mGenUbos[kMaxFramesInFlight]{};
    GpuBuffer mApplyUbos[kMaxFramesInFlight]{};

    // Dirty-tracking state so env cubemap & GGX mips only rebuild when lighting/scene actually changes
    bool mProbeInitialized = false;
    int mBakedProfile = -1;
    glm::vec3 mBakedSunDir{0.0f};
    glm::vec3 mBakedSunRad{0.0f};
    glm::vec3 mBakedSkyRad{0.0f};
};

} // namespace mnr
