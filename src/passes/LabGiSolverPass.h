#pragma once

#include "render_graph/RenderPass.h"
#include "research/LabSnapshot.h"
#include "scene/DynamicGiLab.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

// Real-time full-screen Dynamic GI solver pass for DynamicGI_Lab (Milestone M8):
//   - Runs ONLY when scene == DynamicGiLab and solver != None (0 B VRAM & 0 dispatches when off).
//   - Supports BOTH live animated Lab cases (deterministic R2 surface anchors cached by geometry)
//     and frozen MNRGI snapshots (reusing snapshot anchors verbatim).
//   - Solvers:
//       * B3:     10-stage GPU E4/B3 2-hop sparse anchor transport
//       * N3Gnn:  7-stage E4/Edges frontend + 6-stage GPU ZeroConservingAnchorGNN_2h (29,356 FP32 params)
//   - Screen reconstruction:
//       * Half-res zero-leak visibility-verified Top-8 anchor reconstruction (lab_gi_reconstruct.comp)
//       * Full-res strict 3x3 joint-bilateral upsample & Lo = rho*(D+G) composite (lab_gi_composite.comp)
class LabGiSolverPass final : public IRenderPass {
public:
    static constexpr uint32_t kGnn2hParamCount = 29356u;

    const char* GetName() const override { return "LabGiSolver (Dynamic GI)"; }
    glm::vec4 GetDebugColor() const override { return {0.20f, 0.85f, 0.55f, 1.0f}; }

    bool IsEnabled(const FrameContext& fc) const override;
    bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) override;
    void Setup(RenderGraphBuilder& b, const FrameContext& fc) override;
    void Execute(FrameContext& fc) override;
    void Destroy(rhi::IRhiDevice& device) override;

    // Must be called BEFORE BeginFrame() so any capacity growth or release can WaitIdle safely.
    bool PrepareForFrame(rhi::IRhiDevice& device,
                         bool isDynamicGiLab,
                         const LabState& state,
                         const LabSnapshot* snapshot,
                         LabInspectMode inspectMode,
                         uint32_t desiredLiveAnchors,
                         bool detailTimings,
                         const std::string& gnnWeightsPath,
                         bool enableParityReadback,
                         bool useExactAlbedo = true,
                         bool glossyIndirect = false,
                         float glossyRoughness = 0.25f);

    // Call ONLY when GPU is idle (e.g. scene switch out of DynamicGI_Lab) to reclaim 100% VRAM.
    void ReleaseDynamicResources(rhi::IRhiDevice& device);

    // Forces next PrepareForFrame() with N3Gnn to reload the .mnrw weight file from disk.
    void InvalidateGnnWeightsCache() { mLoadedWeightsPath.clear(); }

    // Allows late same-frame promotion (e.g. interactive ImGui Capture / Glossy toggle) before Execute().
    void SetUseExactAlbedo(bool useExact) { mUseExactAlbedo = useExact; }
    void SetGlossyIndirect(bool enabled, float roughness) {
        mGlossyIndirect = enabled;
        mGlossyRoughness = roughness;
    }

    // Optional Desktop-only GPU parity verification dump (MNRGNN01 format).
    bool DumpParity(rhi::IRhiDevice& device, uint32_t frameIndex, const std::string& path);

    uint64_t BufferBytes() const;
    uint32_t GetLastWrittenSlot() const { return mWrittenSlot; }
    uint32_t GetActiveAnchorCount() const { return mActiveAnchorCount; }
    const std::string& GetLastError() const { return mLastError; }

private:
    enum TransportStage : uint32_t {
        TrGrid = 0, TrRsm, TrFlux, TrVpl, TrCluster, TrFeatures, TrRsmSpatial, TrFeaturesSpatial,
        TrEdges, TrP1, TrP2, TrResolve, TrCount
    };
    enum GnnStage : uint32_t {
        GnnNode = 0, GnnEdge, GnnLift, GnnHop1, GnnReadout, GnnResolve, GnnCount
    };

    struct FrameSlot {
        rhi::BufferHandle input;      // CpuToGpu mapped labIn
        rhi::BufferHandle work;       // GpuOnly (or GpuToCpu when mReadback) labWork
        rhi::BufferHandle gnn;        // GpuOnly (or GpuToCpu when mReadback) labGnn
        rhi::BufferHandle anchorDir;  // GpuOnly L1-SH directional indirect per anchor (12 KB)
        rhi::BufferHandle edgeQueue;  // GpuOnly indirect dispatch queue for sparse edge recovery (512 KB)
        rhi::BindGroupHandle trGroup;
        rhi::BindGroupHandle gnnGroup;
        uint64_t uploadedWorldKey = 0;
        uint64_t uploadedGeomKey = 0;
        uint32_t uploadedRows = 0;
        uint32_t uploadedAnchors = 0;
        uint32_t uploadedInputWords = 0;
        uint32_t uploadedWorkWords = 0;
        uint32_t uploadedGnnWords = 0;
        uint32_t uploadedRsmGroups = 0;
        uint32_t uploadedSpatialTiles = 0;
        LabSolverMode uploadedSolver = LabSolverMode::None;
        bool validUpload = false;
    };

    struct ReconstructUboGpu {
        glm::mat4 invViewProj;
        glm::uvec4 extents;     // fullW, fullH, lowW, lowH
        glm::vec4 invFullSize;  // 1/fullW, 1/fullH, reconDiv, repOff
    };

    struct CompositeUboGpu {
        glm::mat4 invViewProj;
        glm::vec4 renderSizeInvSize;
        glm::uvec4 halfSizeAndMode; // lowW, lowH, inspectMode, useExactAlbedoById
        glm::vec4 splitAndParams;   // splitPosition, reconDiv, repOff, maxEdgeItems
        glm::vec4 camPosAndGlossy;  // xyz = cameraWorldPos, w = glossyRoughness (<=0 disabled)
    };

    bool EnsureGnnWeightsLoaded(rhi::IRhiDevice& device, const std::string& path);
    void ReleaseGnnOnlyResources(rhi::IRhiDevice& device);
    bool EnsureSlotBuffers(rhi::IRhiDevice& device, uint32_t needInWords, uint32_t needWorkWords,
                           uint32_t needGnnWords, bool needGnn, bool readback);
    bool PackInputForCurrentState(std::vector<std::array<uint32_t, 4>>& outWords,
                                  uint32_t& outWorkWords,
                                  uint32_t& outGnnWords,
                                  uint32_t& outRsmGroups,
                                  std::string& outErr) const;

    const LabState* mState = nullptr;
    const LabSnapshot* mSnapshot = nullptr;
    LabInspectMode mInspectMode = LabInspectMode::LitFinal;
    bool mDetailTimings = false;
    bool mReadback = false;
    bool mUseExactAlbedo = true;
    bool mGlossyIndirect = false;
    float mGlossyRoughness = 0.25f;
    bool mPrepareOk = false;
    std::string mLastError;

    // Cached dynamic surface anchors (for live mode without snapshot)
    uint64_t mCachedGeomKey = 0;
    uint32_t mCachedAnchorCount = 0;
    uint32_t mCachedWorldSeed = 0;
    std::vector<LabAnchor> mCachedAnchors;
    uint32_t mActiveAnchorCount = 0;
    uint32_t mActiveRowCount = 0;
    uint32_t mActiveLightCount = 0;
    uint32_t mActiveInputWords = 0;
    uint32_t mActiveWorkWords = 0;
    uint32_t mActiveGnnWords = 0;
    uint32_t mActiveRsmGroups = 0;
    uint32_t mActiveSpatialTiles = 0;
    uint32_t mWrittenSlot = UINT32_MAX;

    // Allocated buffer capacities (in 16-byte words)
    uint32_t mCapInWords = 0;
    uint32_t mCapWorkWords = 0;
    uint32_t mCapGnnWords = 0;
    bool mAllocatedReadback = false;

    // Immutable GNN weight buffer (29,356 FP32 params = 117,424 B)
    rhi::BufferHandle mGnnWeightsBuf;
    std::string mLoadedWeightsPath;

    // Host mirror of last uploaded labIn (used ONLY when mReadback == true)
    std::vector<std::array<uint32_t, 4>> mLastInputHost;

    // Pipelines & BindGroupLayouts
    rhi::BindGroupLayoutHandle mTrLayout;
    rhi::BindGroupLayoutHandle mGnnLayout;
    rhi::BindGroupLayoutHandle mDirResolveLayout;
    rhi::BindGroupLayoutHandle mReconLayout;
    rhi::BindGroupLayoutHandle mCompLayout;
    rhi::BindGroupLayoutHandle mEdgeRecoverLayout;
    std::array<rhi::PipelineHandle, TrCount> mTrPipes{};
    std::array<rhi::PipelineHandle, GnnCount> mGnnPipes{};
    std::array<rhi::PipelineHandle, GnnCount> mGnnPipesFp16{};
    rhi::PipelineHandle mDirResolvePipe;
    rhi::PipelineHandle mReconPipe;
    rhi::PipelineHandle mCompPipe;
    rhi::PipelineHandle mEdgeRecoverPipe;
    bool mUseFp16Gnn = false;
    std::array<FrameSlot, kMaxFramesInFlight> mSlots{};
};

} // namespace mnr
