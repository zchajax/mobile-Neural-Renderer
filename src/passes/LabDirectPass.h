#pragma once

#include "render_graph/RenderPass.h"
#include "scene/DynamicGiLab.h"

namespace mnr {

// Cross-platform RHI calibrated DynamicGI_Lab direct-lighting & hardware raster objectId pass:
//  1. Sub-pass A (Graphics, Depth-Equal read-only against G-Buffer depth):
//     Rasterizes true uint32 stableId into R32_Uint mObjectIdTex (0 = background, 10..25 = boxes).
//  2. Sub-pass B (Compute, FP32):
//     Reconstructs exact world P from Reversed-Z depth + invViewProj, evaluates exact OBB segment
//     visibility per LabLight, writes pure D -> mLabDirect (RGBA32F), G=0 -> mLabIndirect (RGBA32F),
//     Lo = rho*(D+G) -> mLabLitLinear (RGBA32F), and display output -> targets.sceneColor.
// All Lab GPU textures are allocated lazily ONLY when DynamicGiLab is active (0 B cost to other scenes).
class LabDirectPass final : public IRenderPass {
public:
    static constexpr uint32_t kMaxLabObjects = 64;
    static constexpr uint32_t kMaxLabLights  = 16;

    const char* GetName() const override { return "LabDirectPass (Calibrated D + ID)"; }
    glm::vec4 GetDebugColor() const override { return {0.95f, 0.45f, 0.25f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override;

    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    void SetLabState(const LabState* state, LabInspectMode inspectMode, bool useExactAlbedoById = true) {
        mState = state;
        mInspectMode = inspectMode;
        mUseExactAlbedoById = useExactAlbedoById;
    }

    // Call ONLY when GPU is idle (e.g. after WaitIdle on scene exit) to reclaim 100% of Lab VRAM
    void ReleaseLabTargets(rhi::IRhiDevice& device);

    rhi::TextureHandle GetDirectTexture() const    { return mLabDirect; }
    rhi::TextureHandle GetIndirectTexture() const  { return mLabIndirect; }
    rhi::TextureHandle GetLitLinearTexture() const { return mLabLitLinear; }
    rhi::TextureHandle GetObjectIdTexture() const  { return mObjectIdTex; }
    bool HasAllocatedLabTargets() const { return mTargetsAllocated; }

private:
    struct IdFrameUboGpu {
        glm::mat4 viewProjJittered;
    };

    struct LabDirectUboGpu {
        glm::mat4 invViewProj;
        glm::vec4 renderSizeInvSize;
        glm::uvec4 countsAndMode;
        glm::vec4 params;
    };

    struct LabObjectGpu {
        glm::vec4 centerYaw;       // xyz = center, w = yawRad
        glm::vec4 halfSizeId;      // xyz = halfSize, w = uintBitsToFloat(stableId)
        glm::vec4 linearAlbedoPad; // rgb = linearAlbedo, w = 0
    };

    struct LabLightGpu {
        glm::vec4 posType;           // xyz = pos, w = type
        glm::vec4 axisSoftening;     // xyz = axis, w = softeningSq
        glm::vec4 intensityInnerCos; // rgb = intensity, w = innerCos
        glm::vec4 outerCosPad;       // x = outerCos
    };

    bool EnsureLabTargets(rhi::IRhiDevice& device, const RenderTargets& targets);
    void DestroyLabTargets(rhi::IRhiDevice& device);
    void UpdateComputeBindGroups(rhi::IRhiDevice& device, const RenderTargets& targets);

    const LabState* mState = nullptr;
    LabInspectMode mInspectMode = LabInspectMode::LitFinal;
    bool mUseExactAlbedoById = true;

    bool mTargetsAllocated = false;
    rhi::Extent2D mAllocatedExtent{0, 0};

    rhi::TextureHandle mObjectIdTex;  // R32_Uint
    rhi::TextureHandle mLabDirect;    // R32G32B32A32_Float
    rhi::TextureHandle mLabIndirect;  // R32G32B32A32_Float
    rhi::TextureHandle mLabLitLinear; // R32G32B32A32_Float

    // Sub-pass A: Depth-equal R32_Uint raster ID pass
    rhi::BindGroupLayoutHandle mIdLayout;
    rhi::BindGroupHandle mIdGroups[kMaxFramesInFlight]{};
    rhi::PipelineHandle mIdPipeline;
    rhi::BufferHandle mIdFrameUbos[kMaxFramesInFlight]{};
    rhi::BufferHandle mIdModelSsbos[kMaxFramesInFlight]{};

    // Sub-pass B: FP32 Calibrated Lambert Direct Compute
    rhi::BindGroupLayoutHandle mCompLayout;
    rhi::BindGroupHandle mCompGroups[kMaxFramesInFlight]{};
    rhi::PipelineHandle mCompPipeline;
    rhi::BufferHandle mCompUbos[kMaxFramesInFlight]{};
    rhi::BufferHandle mCompObjSsbos[kMaxFramesInFlight]{};
    rhi::BufferHandle mCompLightSsbos[kMaxFramesInFlight]{};
};

} // namespace mnr
