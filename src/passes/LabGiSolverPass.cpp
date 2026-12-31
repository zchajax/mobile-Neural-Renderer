#include "passes/LabGiSolverPass.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"
#include "render_graph/DebugViewRegistry.h"
#include "render_graph/PassHelpers.h"
#include "render_graph/RenderGraph.h"
#include "render_graph/ResourceBlackboard.h"
#include "rhi/ShaderReflection.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>
#include <unordered_map>

namespace mnr {
namespace {

constexpr uint32_t kLabGridX = 32;
constexpr uint32_t kLabGridY = 16;
constexpr uint32_t kLabGridZ = 32;
constexpr uint32_t kLabCells = kLabGridX * kLabGridY * kLabGridZ;
constexpr uint32_t kLabProxySteps = 32;
constexpr uint32_t kLabN = 144;
constexpr uint32_t kLabK = 16;
constexpr uint32_t kLabD = 16;
constexpr uint32_t kLabRsmRes = 32;
constexpr uint32_t kMaxEdgeRecoverItems = 131072u; // Covers >5% of native 2322x1080 (512 KB per slot)
constexpr uint64_t kEdgeQueueBytes = 16ull + static_cast<uint64_t>(kMaxEdgeRecoverItems) * sizeof(uint32_t);
constexpr uint32_t kMaxAnchorDirRows = 768u; // Up to 512 anchors + 256 snapshot queries
constexpr uint64_t kAnchorDirBytes = static_cast<uint64_t>(kMaxAnchorDirRows) * 16ull; // 12 KB per slot
constexpr double kMaxTransportSpanMeters = 32.0;

inline uint32_t ComputeReconDiv(uint32_t rw, uint32_t rh) {
    // Adaptive quarter-res (4x4) for >= 640 px targets (mobile & desktop); half-res (2x2) for tiny test targets.
    return (std::max(rw, rh) >= 640u) ? 4u : 2u;
}

// Frozen M5.5 validation gains for B3 (identical to LabTransportPass)
constexpr float kFrozenGains[4] = {
    0.9559538501572163f,
    2.8621932682660773f,
    0.9487107594564885f,
    2.0708223531307772f,
};

struct GnnTensorSpec {
    const char* name;
    uint32_t count;
    uint32_t offset;
};

// Canonical 28-tensor ABI matching shaders_hlsl/common/lab_gnn_layout.hlsli & export_lab_gnn_weights.py
constexpr GnnTensorSpec kGnn2hSpec[28] = {
    {"edge_mlp.0.weight",   29u,    0u},
    {"edge_mlp.0.bias",     29u,    29u},
    {"edge_mlp.1.weight",   928u,   58u},
    {"edge_mlp.1.bias",     32u,    986u},
    {"edge_mlp.3.weight",   512u,   1018u},
    {"edge_mlp.3.bias",     16u,    1530u},
    {"lift_w.weight",       96u,    1546u},
    {"hop_mix.0.weight",    256u,   1642u},
    {"hop_gate.0.0.weight", 26u,    1898u},
    {"hop_gate.0.0.bias",   26u,    1924u},
    {"hop_gate.0.1.weight", 1664u,  1950u},
    {"hop_gate.0.1.bias",   64u,    3614u},
    {"hop_gate.0.3.weight", 1024u,  3678u},
    {"hop_gate.0.3.bias",   16u,    4702u},
    {"msg_to_rgb.0.weight", 48u,    4718u},
    {"msg_to_rgb.1.weight", 48u,    4766u},
    {"read_net.0.weight",   103u,   4814u},
    {"read_net.0.bias",     103u,   4917u},
    {"read_net.1.weight",   9888u,  5020u},
    {"read_net.1.bias",     96u,    14908u},
    {"read_net.2.weight",   96u,    15004u},
    {"read_net.2.bias",     96u,    15100u},
    {"read_net.4.weight",   9216u,  15196u},
    {"read_net.4.bias",     96u,    24412u},
    {"read_net.5.weight",   96u,    24508u},
    {"read_net.5.bias",     96u,    24604u},
    {"read_net.7.weight",   4608u,  24700u},
    {"read_net.7.bias",     48u,    29308u},
};

using Word4 = std::array<uint32_t, 4>;

uint32_t FloatBits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

uint32_t FloatBits(double v) {
    return FloatBits(static_cast<float>(v));
}

uint32_t Crc32(std::string_view text) {
    uint32_t crc = 0xFFFFFFFFu;
    for (unsigned char c : text) {
        crc ^= static_cast<uint32_t>(c);
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return ~crc;
}

uint64_t Fnv64(const uint8_t* data, size_t size, uint64_t seed = 14695981039346656037ULL) {
    uint64_t h = seed;
    for (size_t i = 0; i < size; ++i) {
        h = (h ^ static_cast<uint64_t>(data[i])) * 1099511628211ULL;
    }
    return h;
}

double RectSolidAngle(double u0, double v0, double u1, double v1) {
    auto ae = [](double u, double v) {
        return std::atan2(u * v, std::sqrt(1.0 + u * u + v * v));
    };
    return ae(u1, v1) - ae(u0, v1) - ae(u1, v0) + ae(u0, v0);
}

uint32_t LampWorkWords(uint32_t rows, uint32_t texels) {
    return 1u + kLabK + 4u * kLabN + 11u * rows + texels / 64u + 3u * texels;
}

uint32_t GnnScratchWords(uint32_t rows, uint32_t nl) {
    return (71u + 16u * nl) * rows;
}

bool FiniteVec3(const glm::dvec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

uint64_t ComputeGeometryKey(const LabState& st, uint32_t anchorCount) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void* ptr, size_t n) {
        h = Fnv64(static_cast<const uint8_t*>(ptr), n, h);
    };
    mix(&st.worldSeed, sizeof(st.worldSeed));
    mix(&anchorCount, sizeof(anchorCount));
    const uint32_t nObj = static_cast<uint32_t>(st.objects.size());
    mix(&nObj, sizeof(nObj));
    for (const auto& o : st.objects) {
        mix(&o.stableId, sizeof(o.stableId));
        const int64_t q[7] = {
            static_cast<int64_t>(std::llround(o.center.x * 1e7)),
            static_cast<int64_t>(std::llround(o.center.y * 1e7)),
            static_cast<int64_t>(std::llround(o.center.z * 1e7)),
            static_cast<int64_t>(std::llround(o.fullSize.x * 1e7)),
            static_cast<int64_t>(std::llround(o.fullSize.y * 1e7)),
            static_cast<int64_t>(std::llround(o.fullSize.z * 1e7)),
            static_cast<int64_t>(std::llround(o.yawDeg * 1e7)),
        };
        mix(q, sizeof(q));
    }
    return h;
}

} // namespace

bool LabGiSolverPass::IsEnabled(const FrameContext& fc) const {
    return fc.scene && fc.scene->GetPreset() == ScenePreset::DynamicGiLab &&
           mState && mState->solver != LabSolverMode::None;
}

bool LabGiSolverPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {
    static_assert(sizeof(ReconstructUboGpu) == 96, "std140 ReconstructUboGpu size mismatch");
    static_assert(sizeof(CompositeUboGpu) == 128, "std140 CompositeUboGpu size mismatch");
    static_assert(kGnn2hSpec[27].offset + kGnn2hSpec[27].count == kGnn2hParamCount, "GNN 2h weight layout mismatch");

    // 1. Shared transport layout (matches LabTransportPass & lab_*.comp.hlsl)
    {
        rhi::BindGroupLayoutDesc bgl{};
        bgl.debugName = "LabGiTrBGL";
        bgl.entries = {
            {0, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
        };
        mTrLayout = device.CreateBindGroupLayout(bgl);
        if (!mTrLayout.IsValid()) return false;
    }

    // 2. Shared GNN layout (matches lab_gnn_layout.hlsli bindings 0..3; optional weights trailing at 3 for Metal 2.4!)
    {
        rhi::BindGroupLayoutDesc bgl{};
        bgl.debugName = "LabGiGnnBGL";
        bgl.entries = {
            {0, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute}, // labIn
            {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute}, // labWork
            {2, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute}, // labGnn
            {3, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute}, // labGnnWeights
        };
        mGnnLayout = device.CreateBindGroupLayout(bgl);
        if (!mGnnLayout.IsValid()) {
            Destroy(device);
            return false;
        }
    }

    // Explicit inline CreateComputePipeline descriptors so validate_shaders.py cross-checks all workgroup sizes.
    mTrPipes[TrGrid]     = device.CreateComputePipeline({"lab_grid.comp",     {mTrLayout}, 0, "LabGiGrid",     64, 1, 1});
    mTrPipes[TrRsm]      = device.CreateComputePipeline({"lab_rsm.comp",      {mTrLayout}, 0, "LabGiRsm",      64, 1, 1});
    mTrPipes[TrFlux]     = device.CreateComputePipeline({"lab_flux.comp",     {mTrLayout}, 0, "LabGiFlux",     64, 1, 1});
    mTrPipes[TrVpl]      = device.CreateComputePipeline({"lab_vpl.comp",      {mTrLayout}, 0, "LabGiVpl",      64, 1, 1});
    mTrPipes[TrCluster]         = device.CreateComputePipeline({"lab_cluster.comp",          {mTrLayout}, 0, "LabGiCluster",         64, 1, 1});
    mTrPipes[TrFeatures]        = device.CreateComputePipeline({"lab_features.comp",         {mTrLayout}, 0, "LabGiFeatures",        64, 1, 1});
    mTrPipes[TrRsmSpatial]      = device.CreateComputePipeline({"lab_rsm_spatial.comp",      {mTrLayout}, 0, "LabGiRsmSpatial",      64, 1, 1});
    mTrPipes[TrFeaturesSpatial] = device.CreateComputePipeline({"lab_features_spatial.comp", {mTrLayout}, 0, "LabGiFeaturesSpatial", 64, 1, 1});
    mTrPipes[TrEdges]           = device.CreateComputePipeline({"lab_edges.comp",            {mTrLayout}, 0, "LabGiEdges",           64, 1, 1});
    mTrPipes[TrP1]       = device.CreateComputePipeline({"lab_p1.comp",       {mTrLayout}, 0, "LabGiP1",       64, 1, 1});
    mTrPipes[TrP2]       = device.CreateComputePipeline({"lab_p2.comp",       {mTrLayout}, 0, "LabGiP2",       64, 1, 1});
    mTrPipes[TrResolve]  = device.CreateComputePipeline({"lab_resolve.comp",  {mTrLayout}, 0, "LabGiResolve",  64, 1, 1});

    for (uint32_t i = 0; i < TrCount; ++i) {
        if (!mTrPipes[i].IsValid()) {
            MNR_LOG_ERROR("LabGiSolverPass: failed to create transport compute pipeline %u", i);
            Destroy(device);
            return false;
        }
    }

    mGnnPipes[GnnNode]    = device.CreateComputePipeline({"lab_gnn_node.comp",    {mGnnLayout}, 0, "LabGnnNode",    64, 1, 1});
    mGnnPipes[GnnEdge]    = device.CreateComputePipeline({"lab_gnn_edge.comp",    {mGnnLayout}, 0, "LabGnnEdge",    64, 1, 1});
    mGnnPipes[GnnLift]    = device.CreateComputePipeline({"lab_gnn_lift.comp",    {mGnnLayout}, 0, "LabGnnLift",    64, 1, 1});
    mGnnPipes[GnnHop1]    = device.CreateComputePipeline({"lab_gnn_hop1.comp",    {mGnnLayout}, 0, "LabGnnHop1",    64, 1, 1});
    mGnnPipes[GnnReadout] = device.CreateComputePipeline({"lab_gnn_readout.comp", {mGnnLayout}, 0, "LabGnnReadout", 64, 1, 1});
    mGnnPipes[GnnResolve] = device.CreateComputePipeline({"lab_gnn_resolve.comp", {mGnnLayout}, 0, "LabGnnResolve", 64, 1, 1});

    for (uint32_t i = 0; i < GnnCount; ++i) {
        if (!mGnnPipes[i].IsValid()) {
            MNR_LOG_ERROR("LabGiSolverPass: failed to create GNN compute pipeline %u", i);
            Destroy(device);
            return false;
        }
    }

    // Optional native mobile FP16 GNN permutations (edge/hop1/readout) when device supports shaderFloat16
    mUseFp16Gnn = false;
    if (device.GetCaps().supportsFloat16) {
        mGnnPipesFp16[GnnEdge]    = device.CreateComputePipeline({"lab_gnn_edge_fp16.comp",    {mGnnLayout}, 0, "LabGnnEdgeFp16",    64, 1, 1});
        mGnnPipesFp16[GnnHop1]    = device.CreateComputePipeline({"lab_gnn_hop1_fp16.comp",    {mGnnLayout}, 0, "LabGnnHop1Fp16",    64, 1, 1});
        mGnnPipesFp16[GnnReadout] = device.CreateComputePipeline({"lab_gnn_readout_fp16.comp", {mGnnLayout}, 0, "LabGnnReadoutFp16", 64, 1, 1});
        if (mGnnPipesFp16[GnnEdge].IsValid() && mGnnPipesFp16[GnnHop1].IsValid() && mGnnPipesFp16[GnnReadout].IsValid()) {
            mUseFp16Gnn = true;
            MNR_LOG_INFO("LabGiSolverPass: enabled native FP16 GNN compute pipelines (edge/hop1/readout).");
        } else {
            for (auto& p : mGnnPipesFp16) device.DestroyPipeline(p);
            MNR_LOG_WARN("LabGiSolverPass: optional FP16 GNN pipeline(s) unavailable -> using FP32 GNN.");
        }
    }

    // Reflected directional L1-SH resolve, screen-space reconstruction, composite & indirect edge-recovery pipelines
    mDirResolvePipe  = rhi::CreateComputePipelineReflected(device, "lab_gi_dir_resolve.comp",  mDirResolveLayout,  "LabGiDirResolve");
    mReconPipe       = rhi::CreateComputePipelineReflected(device, "lab_gi_reconstruct.comp",  mReconLayout,       "LabGiReconstruct");
    mCompPipe        = rhi::CreateComputePipelineReflected(device, "lab_gi_composite.comp",    mCompLayout,        "LabGiComposite");
    mEdgeRecoverPipe = rhi::CreateComputePipelineReflected(device, "lab_gi_edge_recover.comp", mEdgeRecoverLayout, "LabGiEdgeRecover");
    if (!mDirResolvePipe.IsValid() || !mReconPipe.IsValid() || !mCompPipe.IsValid() || !mEdgeRecoverPipe.IsValid()) {
        MNR_LOG_ERROR("LabGiSolverPass: failed to create dir-resolve/reconstruction/composite/edge-recovery pipelines");
        Destroy(device);
        return false;
    }

    return true;
}

void LabGiSolverPass::OnResize(rhi::IRhiDevice&, const RenderTargets&, rhi::Format) {
    // TransientTexturePool and TransientBindGroupCache handle renderExtent changes automatically.
}

bool LabGiSolverPass::EnsureGnnWeightsLoaded(rhi::IRhiDevice& device, const std::string& path) {
    const std::string resolved = path.empty() ? std::string("assets/weights/default_lab_gnn_2h.mnrw") : path;
    if (mGnnWeightsBuf.IsValid() && mLoadedWeightsPath == resolved) {
        return true;
    }

    std::unordered_map<std::string, std::vector<float>> tensors;
    if (!NeuralWeightBank::LoadNamedMnrwTensors(resolved, tensors)) {
        mLastError = "LabGiSolverPass: failed to load GNN weights from '" + resolved + "'";
        MNR_LOG_ERROR("%s", mLastError.c_str());
        return false;
    }

    std::vector<float> flat(kGnn2hParamCount, 0.0f);
    for (const auto& spec : kGnn2hSpec) {
        auto it = tensors.find(spec.name);
        if (it == tensors.end() || it->second.size() != spec.count) {
            mLastError = "LabGiSolverPass: GNN weight tensor '" + std::string(spec.name) +
                         "' missing or wrong size in '" + resolved + "'";
            MNR_LOG_ERROR("%s", mLastError.c_str());
            return false;
        }
        for (float v : it->second) {
            if (!std::isfinite(v)) {
                mLastError = "LabGiSolverPass: non-finite float in GNN weight tensor '" + std::string(spec.name) + "'";
                MNR_LOG_ERROR("%s", mLastError.c_str());
                return false;
            }
        }
        std::memcpy(flat.data() + spec.offset, it->second.data(), static_cast<size_t>(spec.count) * sizeof(float));
    }

    device.WaitIdle();
    device.DestroyBuffer(mGnnWeightsBuf);
    // Invalidate existing GNN bind groups so EnsureSlotBuffers rebinds the fresh weight buffer
    for (auto& s : mSlots) {
        device.DestroyBindGroup(s.gnnGroup);
    }

    const uint64_t bytes = static_cast<uint64_t>(flat.size()) * sizeof(float);
    mGnnWeightsBuf = device.CreateBufferWithData(flat.data(), bytes, rhi::BufferUsage::Storage, "LabGnnWeights2h");
    if (!mGnnWeightsBuf.IsValid()) {
        mLastError = "LabGiSolverPass: failed to upload GNN weight SSBO";
        MNR_LOG_ERROR("%s", mLastError.c_str());
        return false;
    }
    mLoadedWeightsPath = resolved;
    MNR_LOG_INFO("LabGiSolverPass: loaded ZeroConservingAnchorGNN_2h weights (%u params, %llu B) <- %s",
                 kGnn2hParamCount, static_cast<unsigned long long>(bytes), resolved.c_str());
    return true;
}

void LabGiSolverPass::ReleaseGnnOnlyResources(rhi::IRhiDevice& device) {
    if (!mGnnWeightsBuf.IsValid() && mCapGnnWords == 0) return;
    device.WaitIdle();
    for (auto& s : mSlots) {
        device.DestroyBindGroup(s.gnnGroup);
        device.DestroyBuffer(s.gnn);
        if (s.uploadedSolver == LabSolverMode::N3Gnn) {
            s.validUpload = false;
        }
        s.uploadedGnnWords = 0;
    }
    device.DestroyBuffer(mGnnWeightsBuf);
    mLoadedWeightsPath.clear();
    mCapGnnWords = 0;
    mActiveGnnWords = 0;
}

bool LabGiSolverPass::EnsureSlotBuffers(rhi::IRhiDevice& device, uint32_t needInWords, uint32_t needWorkWords,
                                        uint32_t needGnnWords, bool needGnn, bool readback) {
    const bool needAllocInWork =
        !mSlots[0].input.IsValid() || !mSlots[0].work.IsValid() ||
        !mSlots[0].anchorDir.IsValid() || !mSlots[0].edgeQueue.IsValid() ||
        needInWords > mCapInWords || needWorkWords > mCapWorkWords ||
        (mAllocatedReadback != readback);
    const bool needAllocGnn =
        needGnn && (!mSlots[0].gnn.IsValid() || !mSlots[0].gnnGroup.IsValid() ||
                    needGnnWords > mCapGnnWords || needAllocInWork);

    if (!needAllocInWork && !needAllocGnn) {
        return true;
    }

    const uint32_t newCapIn = needAllocInWork ? std::max(needInWords, mCapInWords) : mCapInWords;
    const uint32_t newCapWork = needAllocInWork ? std::max(needWorkWords, mCapWorkWords) : mCapWorkWords;
    const uint32_t newCapGnn = needGnn ? std::max(std::max(needGnnWords, mCapGnnWords), 1u) : mCapGnnWords;

    const uint64_t inBytes = static_cast<uint64_t>(newCapIn) * 16ull;
    const uint64_t workBytes = static_cast<uint64_t>(newCapWork) * 16ull;
    const uint64_t gnnBytes = static_cast<uint64_t>(newCapGnn) * 16ull;
    const uint64_t maxSsbo = device.GetCaps().maxStorageBufferRange;
    if (inBytes > maxSsbo || workBytes > maxSsbo || (needGnn && gnnBytes > maxSsbo)) {
        mLastError = "LabGiSolverPass: required SSBO exceeds device maxStorageBufferRange";
        MNR_LOG_ERROR("%s (%llu / %llu / %llu > %llu)", mLastError.c_str(),
                      static_cast<unsigned long long>(inBytes),
                      static_cast<unsigned long long>(workBytes),
                      static_cast<unsigned long long>(gnnBytes),
                      static_cast<unsigned long long>(maxSsbo));
        return false;
    }

    device.WaitIdle();

    const rhi::BufferUsage workUsage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst;
    const rhi::MemoryUsage workMem = readback ? rhi::MemoryUsage::GpuToCpu : rhi::MemoryUsage::GpuOnly;
    using E = rhi::BindGroupEntry;

    if (needAllocInWork) {
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            device.DestroyBindGroup(mSlots[i].trGroup);
            device.DestroyBindGroup(mSlots[i].gnnGroup);
            device.DestroyBuffer(mSlots[i].input);
            device.DestroyBuffer(mSlots[i].work);
            device.DestroyBuffer(mSlots[i].anchorDir);
            device.DestroyBuffer(mSlots[i].edgeQueue);
            mSlots[i].validUpload = false;

            mSlots[i].input = device.CreateBuffer({
                inBytes, rhi::BufferUsage::Storage, rhi::MemoryUsage::CpuToGpu, true, "LabGiIn"
            });
            mSlots[i].work = device.CreateBuffer({
                workBytes, workUsage, workMem, readback, "LabGiWork"
            });
            mSlots[i].anchorDir = device.CreateBuffer({
                kAnchorDirBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst,
                rhi::MemoryUsage::GpuOnly, false, "LabGiAnchorDir"
            });
            mSlots[i].edgeQueue = device.CreateBuffer({
                kEdgeQueueBytes,
                rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect | rhi::BufferUsage::TransferDst,
                rhi::MemoryUsage::GpuOnly, false, "LabGiEdgeQueue"
            });
            if (!mSlots[i].input.IsValid() || !mSlots[i].work.IsValid() ||
                !mSlots[i].anchorDir.IsValid() || !mSlots[i].edgeQueue.IsValid() ||
                !GetMappedPassBuffer<uint32_t>(device, mSlots[i].input, static_cast<uint64_t>(newCapIn) * 4ull) ||
                (readback && !GetMappedPassBuffer<uint32_t>(device, mSlots[i].work, static_cast<uint64_t>(newCapWork) * 4ull))) {
                mLastError = "LabGiSolverPass: failed to allocate labIn/labWork/anchorDir/edgeQueue buffers";
                ReleaseDynamicResources(device);
                return false;
            }
            mSlots[i].trGroup = device.CreateBindGroup({
                mTrLayout,
                {
                    E::StorageBuf(0, mSlots[i].input, inBytes),
                    E::StorageBuf(1, mSlots[i].work, workBytes),
                },
                "LabGiTrBG"
            });
            if (!mSlots[i].trGroup.IsValid()) {
                mLastError = "LabGiSolverPass: failed to create transport BindGroup";
                ReleaseDynamicResources(device);
                return false;
            }
        }
        mCapInWords = newCapIn;
        mCapWorkWords = newCapWork;
        mAllocatedReadback = readback;
    }

    if (needAllocGnn) {
        if (!mGnnWeightsBuf.IsValid()) {
            mLastError = "LabGiSolverPass: GNN weights buffer invalid before binding";
            return false;
        }
        const uint64_t wBytes = static_cast<uint64_t>(kGnn2hParamCount) * sizeof(float);
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            device.DestroyBindGroup(mSlots[i].gnnGroup);
            if (!mSlots[i].gnn.IsValid() || newCapGnn > mCapGnnWords || needAllocInWork) {
                device.DestroyBuffer(mSlots[i].gnn);
                mSlots[i].gnn = device.CreateBuffer({
                    gnnBytes, workUsage, workMem, readback, "LabGiGnnScratch"
                });
            }
            if (!mSlots[i].gnn.IsValid() ||
                (readback && !GetMappedPassBuffer<uint32_t>(device, mSlots[i].gnn, static_cast<uint64_t>(newCapGnn) * 4ull))) {
                mLastError = "LabGiSolverPass: failed to allocate labGnn scratch buffers";
                ReleaseDynamicResources(device);
                return false;
            }
            mSlots[i].gnnGroup = device.CreateBindGroup({
                mGnnLayout,
                {
                    E::StorageBuf(0, mSlots[i].input, static_cast<uint64_t>(mCapInWords) * 16ull),
                    E::StorageBuf(1, mSlots[i].work,  static_cast<uint64_t>(mCapWorkWords) * 16ull),
                    E::StorageBuf(2, mSlots[i].gnn, gnnBytes),
                    E::StorageBuf(3, mGnnWeightsBuf, wBytes),
                },
                "LabGiGnnBG"
            });
            if (!mSlots[i].gnnGroup.IsValid()) {
                mLastError = "LabGiSolverPass: failed to create GNN BindGroup";
                ReleaseDynamicResources(device);
                return false;
            }
        }
        mCapGnnWords = newCapGnn;
    }

    // Zero-initialize work & gnn buffers once on allocation
    if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
            for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
                if (needAllocInWork && mSlots[i].work.IsValid()) {
                    cmd.FillBuffer(mSlots[i].work, 0, static_cast<uint64_t>(mCapWorkWords) * 16ull, 0u);
                    cmd.BufferBarrier(mSlots[i].work, rhi::BufferBarrierKind::TransferWriteToComputeRead);
                }
                if (needAllocInWork && mSlots[i].anchorDir.IsValid()) {
                    cmd.FillBuffer(mSlots[i].anchorDir, 0, kAnchorDirBytes, 0u);
                    cmd.BufferBarrier(mSlots[i].anchorDir, rhi::BufferBarrierKind::TransferWriteToComputeRead);
                }
                if (needAllocInWork && mSlots[i].edgeQueue.IsValid()) {
                    cmd.FillBuffer(mSlots[i].edgeQueue, 0, kEdgeQueueBytes, 0u);
                    cmd.BufferBarrier(mSlots[i].edgeQueue, rhi::BufferBarrierKind::TransferWriteToComputeAndIndirect);
                }
                if (needAllocGnn && mSlots[i].gnn.IsValid()) {
                    cmd.FillBuffer(mSlots[i].gnn, 0, static_cast<uint64_t>(mCapGnnWords) * 16ull, 0u);
                    cmd.BufferBarrier(mSlots[i].gnn, rhi::BufferBarrierKind::TransferWriteToComputeRead);
                }
            }
        })) {
        mLastError = "LabGiSolverPass: failed to zero-initialize GPU buffers";
        ReleaseDynamicResources(device);
        return false;
    }

    return true;
}

bool LabGiSolverPass::PackInputForCurrentState(std::vector<Word4>& outWords,
                                               uint32_t& outWorkWords,
                                               uint32_t& outGnnWords,
                                               uint32_t& outRsmGroups,
                                               std::string& outErr) const {
    if (!mState) {
        outErr = "null LabState";
        return false;
    }
    const auto& objects = mState->objects;
    const auto& lights = mState->lights;
    const auto& anchors = mSnapshot ? mSnapshot->anchors : mCachedAnchors;
    // Include scoring queries ONLY during snapshot parity readback; live screen GI needs only A anchors!
    const bool includeQueries = (mSnapshot != nullptr && mReadback);
    const uint32_t nq = includeQueries ? static_cast<uint32_t>(mState->probes.size()) : 0u;

    if (objects.empty() || objects.size() > 64 || lights.size() > 16 ||
        anchors.size() < kLabD || anchors.size() > 512 || nq > 256) {
        outErr = "LabGiSolverPass: object/light/anchor/query counts out of bounds";
        return false;
    }

    const uint32_t no = static_cast<uint32_t>(objects.size());
    const uint32_t nl = static_cast<uint32_t>(lights.size());
    const uint32_t na = static_cast<uint32_t>(anchors.size());
    const uint32_t rows = na + nq;

    std::vector<glm::dvec3> centers(no), halves(no);
    std::vector<double> cosY(no), sinY(no);
    std::unordered_map<uint32_t, glm::dvec3> albedoById;
    albedoById.reserve(no);

    auto projectAbs = [](double c, double s, const glm::dvec3& d) {
        const double ac = std::abs(c);
        const double as = std::abs(s);
        return glm::dvec3(ac * d.x + as * d.z, d.y, as * d.x + ac * d.z);
    };

    glm::dvec3 worldMin(1e30), worldMax(-1e30);
    for (uint32_t i = 0; i < no; ++i) {
        const auto& o = objects[i];
        if (!FiniteVec3(o.center) || !FiniteVec3(o.fullSize) || !FiniteVec3(o.linearAlbedo) ||
            !std::isfinite(o.yawDeg) || o.stableId == 0) {
            outErr = "invalid LabObject in state";
            return false;
        }
        centers[i] = o.center;
        halves[i] = 0.5 * o.fullSize;
        const double rad = glm::radians(o.yawDeg);
        cosY[i] = std::cos(rad);
        sinY[i] = std::sin(rad);
        const glm::dvec3 radius = projectAbs(cosY[i], sinY[i], halves[i]);
        worldMin = glm::min(worldMin, centers[i] - radius);
        worldMax = glm::max(worldMax, centers[i] + radius);
        albedoById[o.stableId] = o.linearAlbedo;
    }

    const glm::dvec3 bmin = worldMin - glm::dvec3(0.15);
    const glm::dvec3 bmax = worldMax + glm::dvec3(0.15);
    const glm::dvec3 extent = bmax - bmin;
    if (!FiniteVec3(extent) || extent.x <= 0.0 || extent.y <= 0.0 || extent.z <= 0.0 ||
        extent.x > kMaxTransportSpanMeters || extent.y > kMaxTransportSpanMeters || extent.z > kMaxTransportSpanMeters) {
        outErr = "world extent exceeds 32.0 m int32 medoid cluster bound";
        return false;
    }
    const glm::dvec3 voxelSize = extent / glm::dvec3(double(kLabGridX), double(kLabGridY), double(kLabGridZ));
    const glm::dvec3 broadMargin = (voxelSize + extent / double(kLabProxySteps)) * 0.5;

    const uint32_t boxBase0 = 4u;
    const uint32_t lightBase0 = boxBase0 + 5u * no;
    const uint32_t rowBase0 = lightBase0 + 4u * nl;
    const uint32_t lutBase0 = rowBase0 + 3u * rows;
    const uint32_t inputWords = lutBase0 + 256u * nl;

    uint32_t workCursor = kLabCells + (kLabD + 2u) * rows;
    outRsmGroups = 0u;
    std::vector<uint32_t> lampWorkOffsets(nl, 0u);
    for (uint32_t l = 0; l < nl; ++l) {
        const uint32_t texels = (lights[l].type == LabLightType::Spot) ? 1024u : 6144u;
        lampWorkOffsets[l] = workCursor;
        workCursor += LampWorkWords(rows, texels);
        outRsmGroups = std::max(outRsmGroups, texels / 64u);
    }
    outWorkWords = workCursor;
    outGnnWords = GnnScratchWords(rows, nl);

    outWords.assign(inputWords, Word4{0u, 0u, 0u, 0u});
    outWords[0] = {no, nl, na, nq};
    outWords[1] = {FloatBits(bmin.x), FloatBits(bmin.y), FloatBits(bmin.z), 0u};
    outWords[2] = {FloatBits(voxelSize.x), FloatBits(voxelSize.y), FloatBits(voxelSize.z), 0u};
    outWords[3] = {FloatBits(kFrozenGains[0]), FloatBits(kFrozenGains[1]),
                   FloatBits(kFrozenGains[2]), FloatBits(kFrozenGains[3])};

    for (uint32_t i = 0; i < no; ++i) {
        const auto& o = objects[i];
        const glm::dvec3 pitch = projectAbs(cosY[i], sinY[i], voxelSize) / 8.0;
        const glm::dvec3 qhalf = glm::ceil(halves[i] / pitch) * pitch;
        const glm::dvec3 broad = qhalf + projectAbs(cosY[i], sinY[i], broadMargin);
        const uint32_t b = boxBase0 + 5u * i;
        outWords[b + 0] = {FloatBits(centers[i].x), FloatBits(centers[i].y), FloatBits(centers[i].z), o.stableId};
        outWords[b + 1] = {FloatBits(halves[i].x), FloatBits(halves[i].y), FloatBits(halves[i].z), FloatBits(cosY[i])};
        outWords[b + 2] = {FloatBits(o.linearAlbedo.r), FloatBits(o.linearAlbedo.g), FloatBits(o.linearAlbedo.b), FloatBits(sinY[i])};
        outWords[b + 3] = {FloatBits(qhalf.x), FloatBits(qhalf.y), FloatBits(qhalf.z), 0u};
        outWords[b + 4] = {FloatBits(broad.x), FloatBits(broad.y), FloatBits(broad.z), 0u};
    }

    for (uint32_t l = 0; l < nl; ++l) {
        const auto& light = lights[l];
        if (light.stableId.empty() || !FiniteVec3(light.position) || !FiniteVec3(light.axis) ||
            !FiniteVec3(light.intensityRgb)) {
            outErr = "invalid LabLight in state";
            return false;
        }
        const uint32_t seed = Crc32(light.stableId);
        const bool isSpot = (light.type == LabLightType::Spot);
        const double halfTan = isSpot ? std::tan(glm::radians(std::min(light.outerAngleDeg + 2.0, 82.0))) : 1.0;
        const uint32_t tanBits = isSpot ? FloatBits(halfTan) : 0u;
        const uint32_t lutBase = lutBase0 + 256u * l;
        const uint32_t lb = lightBase0 + 4u * l;

        outWords[lb + 0] = {FloatBits(light.position.x), FloatBits(light.position.y), FloatBits(light.position.z), seed};
        outWords[lb + 1] = {FloatBits(light.axis.x), FloatBits(light.axis.y), FloatBits(light.axis.z), FloatBits(light.softeningSq)};
        outWords[lb + 2] = {FloatBits(light.intensityRgb.r), FloatBits(light.intensityRgb.g),
                            FloatBits(light.intensityRgb.b), FloatBits(light.innerCos)};
        outWords[lb + 3] = {FloatBits(light.outerCos), tanBits, lutBase, lampWorkOffsets[l]};

        double edges[kLabRsmRes + 1];
        for (uint32_t k = 0; k <= kLabRsmRes; ++k) {
            edges[k] = -halfTan + (2.0 * halfTan) * (static_cast<double>(k) / static_cast<double>(kLabRsmRes));
        }
        for (uint32_t row = 0; row < kLabRsmRes; ++row) {
            for (uint32_t col = 0; col < kLabRsmRes; ++col) {
                const uint32_t idx = row * kLabRsmRes + col;
                const double omega = RectSolidAngle(edges[col], edges[row], edges[col + 1], edges[row + 1]);
                outWords[lutBase + idx / 4u][idx % 4u] = FloatBits(omega);
            }
        }
    }

    for (uint32_t i = 0; i < na; ++i) {
        const auto& a = anchors[i];
        const auto it = albedoById.find(a.surfaceObjectId);
        if (it == albedoById.end() || !FiniteVec3(a.position) || !FiniteVec3(a.normal) ||
            !std::isfinite(a.area) || a.area <= 0.0) {
            outErr = "invalid LabAnchor in state";
            return false;
        }
        const uint32_t rb = rowBase0 + 3u * i;
        outWords[rb + 0] = {FloatBits(a.position.x), FloatBits(a.position.y), FloatBits(a.position.z), a.surfaceObjectId};
        outWords[rb + 1] = {FloatBits(a.normal.x), FloatBits(a.normal.y), FloatBits(a.normal.z), FloatBits(a.area)};
        outWords[rb + 2] = {FloatBits(it->second.r), FloatBits(it->second.g), FloatBits(it->second.b), 0u};
    }

    for (uint32_t i = 0; i < nq; ++i) {
        const auto& q = mState->probes[i];
        const auto it = albedoById.find(q.surfaceObjectId);
        if (it == albedoById.end() || !FiniteVec3(q.position) || !FiniteVec3(q.normal)) {
            outErr = "invalid LabProbe in state";
            return false;
        }
        const uint32_t rb = rowBase0 + 3u * (na + i);
        outWords[rb + 0] = {FloatBits(q.position.x), FloatBits(q.position.y), FloatBits(q.position.z), q.surfaceObjectId};
        outWords[rb + 1] = {FloatBits(q.normal.x), FloatBits(q.normal.y), FloatBits(q.normal.z), 0u};
        // Store receiver albedo for GNN readout (unused by B3 queries)
        outWords[rb + 2] = {FloatBits(it->second.r), FloatBits(it->second.g), FloatBits(it->second.b), 0u};
    }

    return true;
}

bool LabGiSolverPass::PrepareForFrame(rhi::IRhiDevice& device,
                                      bool isDynamicGiLab,
                                      const LabState& state,
                                      const LabSnapshot* snapshot,
                                      LabInspectMode inspectMode,
                                      uint32_t desiredLiveAnchors,
                                      bool detailTimings,
                                      const std::string& gnnWeightsPath,
                                      bool enableParityReadback,
                                      bool useExactAlbedo,
                                      bool glossyIndirect,
                                      float glossyRoughness) {
    mLastError.clear();
    mInspectMode = inspectMode;
    mDetailTimings = detailTimings;
    mReadback = enableParityReadback;
    mUseExactAlbedo = useExactAlbedo;
    mGlossyIndirect = glossyIndirect;
    mGlossyRoughness = glossyRoughness;

    if (!isDynamicGiLab || state.solver == LabSolverMode::None) {
        mState = nullptr;
        mSnapshot = nullptr;
        mPrepareOk = true;
        if (mCapInWords > 0 || mCapWorkWords > 0 || mCapGnnWords > 0 || mGnnWeightsBuf.IsValid()) {
            device.WaitIdle();
            ReleaseDynamicResources(device);
        }
        return true;
    }

    mState = &state;
    mSnapshot = snapshot;
    mPrepareOk = false;

    const uint32_t clampedLiveAnchors = std::clamp(desiredLiveAnchors, 16u, 256u);
    if (!mSnapshot) {
        const uint64_t gkey = ComputeGeometryKey(state, clampedLiveAnchors);
        if (mCachedAnchors.empty() || gkey != mCachedGeomKey ||
            mCachedAnchorCount != clampedLiveAnchors || mCachedWorldSeed != state.worldSeed) {
            if (!GenerateLabSurfaceAnchors(state, clampedLiveAnchors, state.worldSeed, mCachedAnchors)) {
                mLastError = "LabGiSolverPass: failed to generate deterministic surface anchors";
                MNR_LOG_ERROR("%s", mLastError.c_str());
                return false;
            }
            mCachedGeomKey = gkey;
            mCachedAnchorCount = clampedLiveAnchors;
            mCachedWorldSeed = state.worldSeed;
        }
    }

    const uint32_t na = static_cast<uint32_t>(mSnapshot ? mSnapshot->anchors.size() : mCachedAnchors.size());
    const uint32_t nq = (mSnapshot && mReadback) ? static_cast<uint32_t>(state.probes.size()) : 0u;
    const uint32_t nl = static_cast<uint32_t>(state.lights.size());
    const uint32_t no = static_cast<uint32_t>(state.objects.size());
    const uint32_t rows = na + nq;

    if (no == 0 || no > 64 || nl > 16 || na < kLabD || na > 512 || nq > 256) {
        mLastError = "LabGiSolverPass: state counts out of bounds";
        MNR_LOG_ERROR("%s (obj=%u light=%u anchor=%u query=%u)", mLastError.c_str(), no, nl, na, nq);
        return false;
    }

    const bool needGnn = (state.solver == LabSolverMode::N3Gnn);
    if (needGnn) {
        if (!EnsureGnnWeightsLoaded(device, gnnWeightsPath)) {
            return false;
        }
    } else {
        // Reclaim GNN weight + scratch VRAM immediately when switching live from N3Gnn -> B3
        ReleaseGnnOnlyResources(device);
    }

    // Compute exact + headroom capacities so live door/light/case changes never trigger WaitIdle mid-session
    const uint32_t exactInWords = 4u + 5u * no + 4u * nl + 3u * rows + 256u * nl;
    uint32_t exactWorkWords = kLabCells + (kLabD + 2u) * rows;
    uint32_t exactRsmGroups = 0u;
    uint32_t exactSpatialTiles = 0u;
    for (uint32_t l = 0; l < nl; ++l) {
        const bool isSpot = (state.lights[l].type == LabLightType::Spot);
        const uint32_t texels = isSpot ? 1024u : 6144u;
        exactWorkWords += LampWorkWords(rows, texels);
        exactRsmGroups = std::max(exactRsmGroups, texels / 64u);
        exactSpatialTiles = std::max(exactSpatialTiles, isSpot ? 256u : 384u);
    }
    const uint32_t exactGnnWords = needGnn ? GnnScratchWords(rows, nl) : 0u;

    const uint32_t headLights = std::max(nl, 2u);
    const uint32_t headRows = std::max(rows, 256u);
    const uint32_t headInWords = std::max(exactInWords, 4u + 5u * 64u + 4u * headLights + 3u * headRows + 256u * headLights);
    const uint32_t headWorkWords = std::max(exactWorkWords, kLabCells + (kLabD + 2u) * headRows + headLights * LampWorkWords(headRows, 6144u));
    const uint32_t headGnnWords = needGnn ? std::max(exactGnnWords, GnnScratchWords(headRows, headLights)) : 0u;

    if (!EnsureSlotBuffers(device, headInWords, headWorkWords, headGnnWords, needGnn, mReadback)) {
        return false;
    }

    mActiveAnchorCount = na;
    mActiveRowCount = rows;
    mActiveLightCount = nl;
    mActiveRsmGroups = exactRsmGroups;
    mActiveSpatialTiles = exactSpatialTiles;
    mPrepareOk = true;
    return true;
}

void LabGiSolverPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (!fc.targets || fc.targets->renderExtent.width == 0 || fc.targets->renderExtent.height == 0) return;
    const uint32_t rw = fc.targets->renderExtent.width;
    const uint32_t rh = fc.targets->renderExtent.height;
    const uint32_t reconDiv = ComputeReconDiv(rw, rh);
    const uint32_t lw = std::max(1u, (rw + reconDiv - 1u) / reconDiv);
    const uint32_t lh = std::max(1u, (rh + reconDiv - 1u) / reconDiv);
    const rhi::TextureUsage halfUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    b.CreateTransient("Lab.IndirectHalf",
                      {lw, lh, 1, 1, rhi::TextureType::Tex2D,
                       rhi::Format::R32G32B32A32_Float, halfUsage, "RG_LabIndirectHalf"},
                      rhi::ResourceState::StorageReadWrite);
    b.CreateTransient("Lab.IndirectDirHalf",
                      {lw, lh, 1, 1, rhi::TextureType::Tex2D,
                       rhi::Format::R16G16B16A16_Float, halfUsage, "RG_LabIndirectDirHalf"},
                      rhi::ResourceState::StorageReadWrite);
}

void LabGiSolverPass::Execute(FrameContext& fc) {
    if (!mState || mState->solver == LabSolverMode::None) return;
    const uint32_t fi = fc.frameIndex;
    if (!mPrepareOk || !fc.cmd || !fc.device || !fc.targets || !fc.camera || !fc.blackboard ||
        !fc.uniforms || fi >= kMaxFramesInFlight) {
        return fc.Fail(mLastError.empty() ? "LabGiSolverPass: invalid frame context or unprepared state" : mLastError);
    }

    auto& device = *fc.device;
    auto& cmd = *fc.cmd;
    auto& targets = *fc.targets;
    auto& slot = mSlots[fi];
    const bool useGnn = (mState->solver == LabSolverMode::N3Gnn);

    if (!slot.input.IsValid() || !slot.work.IsValid() || !slot.anchorDir.IsValid() || !slot.edgeQueue.IsValid() ||
        !slot.trGroup.IsValid() ||
        (useGnn && (!slot.gnn.IsValid() || !slot.gnnGroup.IsValid() || !mGnnWeightsBuf.IsValid()))) {
        return fc.Fail("LabGiSolverPass: uninitialized GPU frame slot");
    }

    const rhi::TextureHandle objIdTex   = fc.blackboard->GetTexture("Lab.ObjectId");
    const rhi::TextureHandle directTex  = fc.blackboard->GetTexture("Lab.Direct");
    const rhi::TextureHandle indirTex   = fc.blackboard->GetTexture("Lab.Indirect");
    const rhi::TextureHandle litTex     = fc.blackboard->GetTexture("Lab.LitLinear");
    const rhi::TextureHandle halfIndTex = fc.blackboard->GetTexture("Lab.IndirectHalf");
    const rhi::TextureHandle halfDirTex = fc.blackboard->GetTexture("Lab.IndirectDirHalf");
    if (!objIdTex.IsValid() || !directTex.IsValid() || !indirTex.IsValid() ||
        !litTex.IsValid() || !halfIndTex.IsValid() || !halfDirTex.IsValid() ||
        !targets.depth.IsValid() || !targets.normalRoughness.IsValid() ||
        !targets.albedo.IsValid() || !targets.sceneColor.IsValid()) {
        return fc.Fail("LabGiSolverPass: missing Lab blackboard or G-Buffer textures");
    }

    const uint64_t geomKey = mSnapshot ? mSnapshot->payloadKey : mCachedGeomKey;
    const bool needUpload = mReadback || !slot.validUpload ||
                            slot.uploadedWorldKey != mState->worldKey ||
                            slot.uploadedGeomKey != geomKey ||
                            slot.uploadedRows != mActiveRowCount ||
                            slot.uploadedAnchors != mActiveAnchorCount ||
                            slot.uploadedSolver != mState->solver;

    if (needUpload) {
        std::vector<Word4> packed;
        uint32_t workWords = 0, gnnWords = 0, rsmGroups = 0;
        std::string packErr;
        if (!PackInputForCurrentState(packed, workWords, gnnWords, rsmGroups, packErr)) {
            return fc.Fail("LabGiSolverPass: " + packErr);
        }
        if (packed.size() > mCapInWords || workWords > mCapWorkWords || (useGnn && gnnWords > mCapGnnWords)) {
            return fc.Fail("LabGiSolverPass: packed payload exceeds allocated buffer capacity");
        }
        auto* dst = GetMappedPassBuffer<Word4>(device, slot.input, packed.size());
        if (!dst) {
            return fc.Fail("LabGiSolverPass: labIn buffer unmapped or undersized");
        }
        const uint64_t uploadBytes = static_cast<uint64_t>(packed.size()) * 16ull;
        std::memcpy(dst, packed.data(), static_cast<size_t>(uploadBytes));
        device.FlushMappedBuffer(slot.input, 0, uploadBytes);

        slot.uploadedWorldKey = mState->worldKey;
        slot.uploadedGeomKey = geomKey;
        slot.uploadedRows = mActiveRowCount;
        slot.uploadedAnchors = mActiveAnchorCount;
        slot.uploadedInputWords = static_cast<uint32_t>(packed.size());
        slot.uploadedWorkWords = workWords;
        slot.uploadedGnnWords = useGnn ? gnnWords : 0u;
        slot.uploadedRsmGroups = rsmGroups;
        uint32_t spatialTiles = 0u;
        for (const auto& l : mState->lights) {
            spatialTiles = std::max(spatialTiles, (l.type == LabLightType::Spot) ? 256u : 384u);
        }
        slot.uploadedSpatialTiles = spatialTiles;
        slot.uploadedSolver = mState->solver;
        slot.validUpload = true;
        if (mReadback) {
            mLastInputHost = std::move(packed);
        }
    }

    // Always restore active per-slot dimensions even on upload cache hit (fixes cross-slot alternation)
    mActiveInputWords = slot.uploadedInputWords;
    mActiveWorkWords = slot.uploadedWorkWords;
    mActiveGnnWords = slot.uploadedGnnWords;
    mActiveRsmGroups = slot.uploadedRsmGroups;
    mActiveSpatialTiles = slot.uploadedSpatialTiles;

    const uint32_t nl = mActiveLightCount;
    const uint32_t rows = mActiveRowCount;
    const uint32_t rowGroups = PassHelpers::DivUp(rows, 64u);

    if (rows > kMaxAnchorDirRows) {
        return fc.Fail("LabGiSolverPass: active row count exceeds anchorDir buffer capacity");
    }
    if (mReadback) {
        cmd.FillBuffer(slot.work, 0, static_cast<uint64_t>(mActiveWorkWords) * 16ull, 0u);
        cmd.BufferBarrier(slot.work, rhi::BufferBarrierKind::TransferWriteToComputeRead);
        cmd.FillBuffer(slot.anchorDir, 0, kAnchorDirBytes, 0u);
        cmd.BufferBarrier(slot.anchorDir, rhi::BufferBarrierKind::TransferWriteToComputeRead);
        if (useGnn && mActiveGnnWords > 0u) {
            cmd.FillBuffer(slot.gnn, 0, static_cast<uint64_t>(mActiveGnnWords) * 16ull, 0u);
            cmd.BufferBarrier(slot.gnn, rhi::BufferBarrierKind::TransferWriteToComputeRead);
        }
    }

    auto dispatchTr = [&](TransportStage st, const char* label, uint32_t gx, uint32_t gy, bool barrierAfter) {
        uint32_t scope = UINT32_MAX;
        if (mDetailTimings) {
            cmd.BeginDebugLabel(label, {0.15f, 0.80f, 0.65f, 1.0f});
            scope = cmd.BeginTimestampScope(fi, label);
        }
        cmd.BindComputePipeline(mTrPipes[st]);
        cmd.BindGroup(0, slot.trGroup);
        cmd.Dispatch(gx, gy, 1u);
        if (barrierAfter) {
            cmd.BufferBarrier(slot.work, rhi::BufferBarrierKind::ComputeWriteToComputeRead);
        }
        if (mDetailTimings) {
            cmd.EndTimestampScope(fi, scope);
            cmd.EndDebugLabel();
        }
    };

    const bool allowFp16 = !fc.settings || fc.settings->useFp16Hint;
    auto dispatchGnn = [&](GnnStage st, const char* label, uint32_t gx, uint32_t gy,
                           bool barrierGnn, bool barrierWork) {
        uint32_t scope = UINT32_MAX;
        if (mDetailTimings) {
            cmd.BeginDebugLabel(label, {0.30f, 0.72f, 0.95f, 1.0f});
            scope = cmd.BeginTimestampScope(fi, label);
        }
        const bool useFp16 = mUseFp16Gnn && allowFp16 && !mReadback && mGnnPipesFp16[st].IsValid();
        cmd.BindComputePipeline(useFp16 ? mGnnPipesFp16[st] : mGnnPipes[st]);
        cmd.BindGroup(0, slot.gnnGroup);
        cmd.Dispatch(gx, gy, 1u);
        if (barrierGnn) {
            cmd.BufferBarrier(slot.gnn, rhi::BufferBarrierKind::ComputeWriteToComputeRead);
        }
        if (barrierWork) {
            cmd.BufferBarrier(slot.work, rhi::BufferBarrierKind::ComputeWriteToComputeRead);
        }
        if (mDetailTimings) {
            cmd.EndTimestampScope(fi, scope);
            cmd.EndDebugLabel();
        }
    };

    // -------------------------------------------------------------------------
    // Phase 1: World-Space Coarse Voxel Grid + Per-Light RSM/E4 + Edges
    // - Frozen MNRGI snapshots preserve exact M6-B/M7-A 144-VPL/16-medoid parity.
    // - Live dynamic GI uses flux-exact 2D spatial-tile RSM + per-VPL visibility
    //   (eliminates 1D CDF VPL integer oscillation and 32x32 column flicker).
    // -------------------------------------------------------------------------
    dispatchTr(TrGrid, "LabGi/Grid", 256u, 1u, true);
    if (nl > 0u) {
        if (mSnapshot != nullptr) {
            dispatchTr(TrRsm,      "LabGi/Rsm",      mActiveRsmGroups, nl, true);
            dispatchTr(TrFlux,     "LabGi/Flux",     1u,               nl, true);
            dispatchTr(TrVpl,      "LabGi/Vpl",      3u,               nl, true);
            dispatchTr(TrCluster,  "LabGi/Cluster",  1u,               nl, true);
            dispatchTr(TrFeatures, "LabGi/Features", rows,             nl, true);
        } else {
            dispatchTr(TrRsmSpatial,      "LabGi/Rsm",      mActiveSpatialTiles, nl, true);
            dispatchTr(TrFeaturesSpatial, "LabGi/Features", rows,                nl, true);
        }
    }
    dispatchTr(TrEdges, "LabGi/Edges", rows, 1u, true);

    // -------------------------------------------------------------------------
    // Phase 2: Multi-Bounce Anchor Transport Solver (B3 or ZeroConservingAnchorGNN_2h)
    // -------------------------------------------------------------------------
    if (useGnn) {
        if (nl > 0u) {
            dispatchGnn(GnnNode,    "LabGi/GnnNode",    rowGroups, 1u, true, false);
            dispatchGnn(GnnEdge,    "LabGi/GnnEdge",    PassHelpers::DivUp(rows * kLabD, 64u), 1u, true, false);
            dispatchGnn(GnnLift,    "LabGi/GnnLift",    rowGroups, nl, true, false);
            dispatchGnn(GnnHop1,    "LabGi/GnnHop1",    rowGroups, nl, true, false);
            dispatchGnn(GnnReadout, "LabGi/GnnReadout", rows,      nl, true, false);
        }
        // Resolve always runs even for nl == 0 so FinalBase(r) is deterministically zeroed
        dispatchGnn(GnnResolve, "LabGi/GnnResolve", rowGroups, 1u, false, true);
    } else {
        if (nl > 0u) {
            dispatchTr(TrP1, "LabGi/P1", rowGroups, nl, true);
            dispatchTr(TrP2, "LabGi/P2", rowGroups, nl, true);
        }
        dispatchTr(TrResolve, "LabGi/Resolve", rowGroups, 1u, true);
    }

    // -------------------------------------------------------------------------
    // Phase 2b: All-Bounce L1-SH Directional Indirect Resolver (192 threads, ~0.015 ms)
    // -------------------------------------------------------------------------
    {
        uint32_t scope = UINT32_MAX;
        if (mDetailTimings) {
            cmd.BeginDebugLabel("LabGi/DirResolve", {0.45f, 0.85f, 0.45f, 1.0f});
            scope = cmd.BeginTimestampScope(fi, "LabGi/DirResolve");
        }
        using E = rhi::BindGroupEntry;
        const bool ok = PassHelpers::DispatchCompute(
            fc, mDirResolvePipe, mDirResolveLayout,
            {
                E::StorageBuf(0, slot.input,     static_cast<uint64_t>(mCapInWords) * 16ull),
                E::StorageBuf(1, slot.work,      static_cast<uint64_t>(mCapWorkWords) * 16ull),
                E::StorageBuf(2, slot.anchorDir, kAnchorDirBytes),
            },
            rowGroups, 1u, 1u);
        cmd.BufferBarrier(slot.anchorDir, rhi::BufferBarrierKind::ComputeWriteToComputeRead);
        if (mDetailTimings) {
            cmd.EndTimestampScope(fi, scope);
            cmd.EndDebugLabel();
        }
        if (!ok || fc.Failed()) return;
    }

    // -------------------------------------------------------------------------
    // Phase 3: Adaptive Quarter/Half-Res Zero-Seam Global Anchor -> Screen Indirect GI
    // -------------------------------------------------------------------------
    const uint32_t rw = targets.renderExtent.width;
    const uint32_t rh = targets.renderExtent.height;
    const uint32_t reconDiv = ComputeReconDiv(rw, rh);
    const uint32_t repOff = (reconDiv >= 4u) ? 2u : 0u;
    const uint32_t lw = std::max(1u, (rw + reconDiv - 1u) / reconDiv);
    const uint32_t lh = std::max(1u, (rh + reconDiv - 1u) / reconDiv);
    const glm::mat4 invViewProj = glm::inverse(fc.camera->GetViewProjJittered());

    {
        ReconstructUboGpu ubo{};
        ubo.invViewProj = invViewProj;
        ubo.extents = glm::uvec4(rw, rh, lw, lh);
        ubo.invFullSize = glm::vec4(1.0f / static_cast<float>(rw), 1.0f / static_cast<float>(rh),
                                    static_cast<float>(reconDiv), static_cast<float>(repOff));
        const auto slice = fc.uniforms->Push(fc, ubo);
        if (!slice.IsValid()) {
            return fc.Fail("LabGiSolverPass: failed to allocate ReconstructUbo slice");
        }

        uint32_t scope = UINT32_MAX;
        if (mDetailTimings) {
            cmd.BeginDebugLabel("LabGi/Reconstruct", {0.95f, 0.70f, 0.20f, 1.0f});
            scope = cmd.BeginTimestampScope(fi, "LabGi/Reconstruct");
        }

        using E = rhi::BindGroupEntry;
        const bool ok = PassHelpers::DispatchCompute(
            fc, mReconPipe, mReconLayout,
            {
                E::StorageBuf(0, slot.input,     static_cast<uint64_t>(mCapInWords) * 16ull),
                E::StorageBuf(1, slot.work,      static_cast<uint64_t>(mCapWorkWords) * 16ull),
                E::StorageBuf(2, slot.anchorDir, kAnchorDirBytes),
                E::Texture(3, targets.depth),
                E::Texture(4, targets.normalRoughness),
                E::Texture(5, objIdTex),
                E::Uniform(6, slice.buffer, slice.size, slice.offset),
                E::StorageTex(7, halfIndTex),
                E::StorageTex(8, halfDirTex),
            },
            PassHelpers::DivUp(lw, 8u), PassHelpers::DivUp(lh, 8u), 1u);
        if (mDetailTimings) {
            cmd.EndTimestampScope(fi, scope);
            cmd.EndDebugLabel();
        }
        if (!ok || fc.Failed()) return;
    }

    // -------------------------------------------------------------------------
    // Phase 4: Full-Res 20-Reg 2x2 Bilinear Composite + GPU-Driven Indirect Edge Recovery
    // -------------------------------------------------------------------------
    {
        const uint32_t initHeader[4] = {0u, 1u, 1u, 0u};
        cmd.UpdateBufferInline(slot.edgeQueue, 0, sizeof(initHeader), initHeader);
        cmd.BufferBarrier(slot.edgeQueue, rhi::BufferBarrierKind::TransferWriteToComputeAndIndirect);

        const rhi::TextureBarrierDesc preComp[5] = {
            {halfIndTex,         rhi::ResourceState::ShaderRead},
            {halfDirTex,         rhi::ResourceState::ShaderRead},
            {indirTex,           rhi::ResourceState::StorageReadWrite},
            {litTex,             rhi::ResourceState::StorageReadWrite},
            {targets.sceneColor, rhi::ResourceState::StorageReadWrite},
        };
        cmd.TransitionBatch(preComp, 5);

        CompositeUboGpu ubo{};
        ubo.invViewProj = invViewProj;
        ubo.renderSizeInvSize = glm::vec4(
            static_cast<float>(rw), static_cast<float>(rh),
            1.0f / static_cast<float>(rw), 1.0f / static_cast<float>(rh));
        const bool useExactAlbedo = mUseExactAlbedo || device.IsHeadless() || mReadback || (mSnapshot != nullptr);
        ubo.halfSizeAndMode = glm::uvec4(lw, lh, static_cast<uint32_t>(mInspectMode),
                                         useExactAlbedo ? 1u : 0u);
        const float splitPos = fc.settings ? std::clamp(fc.settings->splitPosition, 0.0f, 1.0f) : 0.5f;
        ubo.splitAndParams = glm::vec4(splitPos, static_cast<float>(reconDiv), static_cast<float>(repOff),
                                       static_cast<float>(kMaxEdgeRecoverItems));
        const glm::vec3 camPos = fc.camera->GetPosition();
        const float glossyW = (mGlossyIndirect && !mReadback && !mSnapshot)
            ? std::clamp(mGlossyRoughness, 0.06f, 0.95f)
            : 0.0f;
        ubo.camPosAndGlossy = glm::vec4(camPos, glossyW);
        const auto slice = fc.uniforms->Push(fc, ubo);
        if (!slice.IsValid()) {
            return fc.Fail("LabGiSolverPass: failed to allocate CompositeUbo slice");
        }

        uint32_t scope = UINT32_MAX;
        if (mDetailTimings) {
            cmd.BeginDebugLabel("LabGi/Composite", {0.95f, 0.45f, 0.35f, 1.0f});
            scope = cmd.BeginTimestampScope(fi, "LabGi/Composite");
        }

        using E = rhi::BindGroupEntry;
        const bool ok = PassHelpers::DispatchCompute(
            fc, mCompPipe, mCompLayout,
            {
                E::Texture(0, targets.depth),
                E::Texture(1, targets.normalRoughness),
                E::Texture(2, targets.albedo),
                E::Texture(3, objIdTex),
                E::Texture(4, directTex),
                E::Texture(5, halfIndTex),
                E::StorageBuf(6, slot.input, static_cast<uint64_t>(mCapInWords) * 16ull),
                E::Uniform(7, slice.buffer, slice.size, slice.offset),
                E::StorageTex(8, indirTex),
                E::StorageTex(9, litTex),
                E::StorageTex(10, targets.sceneColor),
                E::StorageBuf(11, slot.edgeQueue, kEdgeQueueBytes),
                E::Texture(12, halfDirTex),
            },
            PassHelpers::DivUp(rw, 8u), PassHelpers::DivUp(rh, 8u), 1u);
        if (mDetailTimings) {
            cmd.EndTimestampScope(fi, scope);
            cmd.EndDebugLabel();
        }
        if (!ok || fc.Failed()) return;

        // Phase 4b: Indirect sparse zero-leak edge/jamb recovery (~1-2% failed pixels; 0.00ms if empty)
        cmd.BufferBarrier(slot.edgeQueue, rhi::BufferBarrierKind::ComputeWriteToIndirectRead);
        const rhi::TextureBarrierDesc preRecover[3] = {
            {indirTex,           rhi::ResourceState::StorageReadWrite},
            {litTex,             rhi::ResourceState::StorageReadWrite},
            {targets.sceneColor, rhi::ResourceState::StorageReadWrite},
        };
        cmd.TransitionBatch(preRecover, 3);

        if (!fc.bindGroupCache) {
            return fc.Fail("LabGiSolverPass: missing TransientBindGroupCache for EdgeRecover");
        }
        const rhi::BindGroupHandle recoverBg = fc.bindGroupCache->Acquire(
            device, fi, mEdgeRecoverLayout,
            {
                E::StorageBuf(0, slot.input,     static_cast<uint64_t>(mCapInWords) * 16ull),
                E::StorageBuf(1, slot.work,      static_cast<uint64_t>(mCapWorkWords) * 16ull),
                E::StorageBuf(2, slot.anchorDir, kAnchorDirBytes),
                E::StorageBuf(3, slot.edgeQueue, kEdgeQueueBytes),
                E::Texture(4, targets.depth),
                E::Texture(5, targets.normalRoughness),
                E::Texture(6, targets.albedo),
                E::Texture(7, objIdTex),
                E::Texture(8, directTex),
                E::Texture(9, halfIndTex),
                E::Texture(10, halfDirTex),
                E::Uniform(11, slice.buffer, slice.size, slice.offset),
                E::StorageTex(12, indirTex),
                E::StorageTex(13, litTex),
                E::StorageTex(14, targets.sceneColor),
            });
        if (!recoverBg.IsValid()) {
            return fc.Fail("LabGiSolverPass: failed to acquire EdgeRecover BindGroup");
        }

        uint32_t recScope = UINT32_MAX;
        if (mDetailTimings) {
            cmd.BeginDebugLabel("LabGi/EdgeRecover", {0.95f, 0.30f, 0.65f, 1.0f});
            recScope = cmd.BeginTimestampScope(fi, "LabGi/EdgeRecover");
        }
        cmd.BindComputePipeline(mEdgeRecoverPipe);
        cmd.BindGroup(0, recoverBg);
        cmd.DispatchIndirect(slot.edgeQueue, 0);
        if (mDetailTimings) {
            cmd.EndTimestampScope(fi, recScope);
            cmd.EndDebugLabel();
        }

        const rhi::TextureBarrierDesc postComp[3] = {
            {indirTex,           rhi::ResourceState::ShaderRead},
            {litTex,             rhi::ResourceState::ShaderRead},
            {targets.sceneColor, rhi::ResourceState::ShaderRead},
        };
        cmd.TransitionBatch(postComp, 3);
    }

    // Publish Lab indirect texture as canonical IndirectGI so built-in --view gi works too
    fc.blackboard->PublishTexture("IndirectGI", indirTex);

    if (mReadback) {
        cmd.BufferBarrier(slot.work, rhi::BufferBarrierKind::ComputeWriteToHostRead);
        if (useGnn && nl > 0u && slot.gnn.IsValid()) {
            cmd.BufferBarrier(slot.gnn, rhi::BufferBarrierKind::ComputeWriteToHostRead);
        }
    }
    mWrittenSlot = fi;
}

bool LabGiSolverPass::DumpParity(rhi::IRhiDevice& device, uint32_t frameIndex, const std::string& path) {
    if (!mState || mState->solver == LabSolverMode::None || !mReadback ||
        frameIndex >= kMaxFramesInFlight || frameIndex != mWrittenSlot ||
        mActiveInputWords == 0 || mActiveWorkWords == 0 ||
        mLastInputHost.size() != mActiveInputWords || path.empty()) {
        MNR_LOG_ERROR("LabGiSolverPass::DumpParity: invalid state or readback disabled (slot=%u written=%u)",
                      frameIndex, mWrittenSlot);
        return false;
    }

    const bool useGnn = (mState->solver == LabSolverMode::N3Gnn);
    const uint64_t inBytes   = static_cast<uint64_t>(mActiveInputWords) * 16ull;
    const uint64_t workBytes = static_cast<uint64_t>(mActiveWorkWords) * 16ull;
    const uint64_t gnnBytes  = useGnn ? (static_cast<uint64_t>(mActiveGnnWords) * 16ull) : 0ull;

    device.WaitIdle();
    device.InvalidateMappedBuffer(mSlots[frameIndex].work, 0, workBytes);
    const auto* workPtr = GetMappedPassBuffer<uint8_t>(device, mSlots[frameIndex].work, workBytes);
    if (!workPtr) return false;

    const uint8_t* gnnPtr = nullptr;
    if (useGnn && gnnBytes > 0) {
        device.InvalidateMappedBuffer(mSlots[frameIndex].gnn, 0, gnnBytes);
        gnnPtr = GetMappedPassBuffer<uint8_t>(device, mSlots[frameIndex].gnn, gnnBytes);
        if (!gnnPtr) return false;
    }

    // Header (64 B): magic "MNRGNN01" (8B), 10 uint32 (40B), payloadKey (8B), fnv64 (8B)
    constexpr size_t kHeaderBytes = 64;
    const size_t totalBytes = kHeaderBytes + static_cast<size_t>(inBytes + workBytes + gnnBytes);
    std::vector<uint8_t> blob(totalBytes, 0u);
    static constexpr char kMagic[8] = {'M', 'N', 'R', 'G', 'N', 'N', '0', '1'};
    std::memcpy(blob.data(), kMagic, 8);

    const uint32_t u32Fields[10] = {
        1u,
        static_cast<uint32_t>(mState->solver),
        static_cast<uint32_t>(mState->objects.size()),
        mActiveLightCount,
        mActiveAnchorCount,
        mActiveRowCount - mActiveAnchorCount,
        mActiveInputWords,
        mActiveWorkWords,
        useGnn ? mActiveGnnWords : 0u,
        mState->logicalFrame,
    };
    std::memcpy(blob.data() + 8, u32Fields, sizeof(u32Fields));
    const uint64_t key = mSnapshot ? mSnapshot->payloadKey : mState->worldKey;
    std::memcpy(blob.data() + 48, &key, sizeof(uint64_t));

    size_t cursor = kHeaderBytes;
    std::memcpy(blob.data() + cursor, mLastInputHost.data(), static_cast<size_t>(inBytes));
    cursor += static_cast<size_t>(inBytes);
    std::memcpy(blob.data() + cursor, workPtr, static_cast<size_t>(workBytes));
    cursor += static_cast<size_t>(workBytes);
    if (gnnBytes > 0 && gnnPtr) {
        std::memcpy(blob.data() + cursor, gnnPtr, static_cast<size_t>(gnnBytes));
    }

    uint64_t h = Fnv64(blob.data(), 56);
    h = Fnv64(blob.data() + kHeaderBytes, totalBytes - kHeaderBytes, h);
    std::memcpy(blob.data() + 56, &h, sizeof(uint64_t));

    if (!FileSystem::WriteBinaryAtomic(path, blob.data(), blob.size())) {
        MNR_LOG_ERROR("LabGiSolverPass::DumpParity: failed to write %s", path.c_str());
        return false;
    }
    MNR_LOG_INFO("LabGiSolverPass dumped %zu bytes -> %s", blob.size(), path.c_str());
    return true;
}

uint64_t LabGiSolverPass::BufferBytes() const {
    uint64_t total = 0ull;
    total += static_cast<uint64_t>(mCapInWords) * 16ull * static_cast<uint64_t>(kMaxFramesInFlight);
    total += static_cast<uint64_t>(mCapWorkWords) * 16ull * static_cast<uint64_t>(kMaxFramesInFlight);
    total += static_cast<uint64_t>(mCapGnnWords) * 16ull * static_cast<uint64_t>(kMaxFramesInFlight);
    for (const auto& s : mSlots) {
        if (s.anchorDir.IsValid()) {
            total += kAnchorDirBytes;
        }
        if (s.edgeQueue.IsValid()) {
            total += kEdgeQueueBytes;
        }
    }
    if (mGnnWeightsBuf.IsValid()) {
        total += static_cast<uint64_t>(kGnn2hParamCount) * sizeof(float);
    }
    return total;
}

void LabGiSolverPass::ReleaseDynamicResources(rhi::IRhiDevice& device) {
    for (auto& s : mSlots) {
        device.DestroyBindGroup(s.trGroup);
        device.DestroyBindGroup(s.gnnGroup);
        device.DestroyBuffer(s.input);
        device.DestroyBuffer(s.work);
        device.DestroyBuffer(s.gnn);
        device.DestroyBuffer(s.anchorDir);
        device.DestroyBuffer(s.edgeQueue);
        s.validUpload = false;
    }
    device.DestroyBuffer(mGnnWeightsBuf);
    mLoadedWeightsPath.clear();
    mLastInputHost.clear();
    mLastInputHost.shrink_to_fit();
    mCachedAnchors.clear();
    mCachedAnchors.shrink_to_fit();
    mCachedGeomKey = 0;
    mCachedAnchorCount = 0;
    mActiveAnchorCount = 0;
    mActiveRowCount = 0;
    mActiveLightCount = 0;
    mActiveInputWords = 0;
    mActiveWorkWords = 0;
    mActiveGnnWords = 0;
    mActiveRsmGroups = 0;
    mCapInWords = 0;
    mCapWorkWords = 0;
    mCapGnnWords = 0;
    mAllocatedReadback = false;
    mWrittenSlot = UINT32_MAX;
}

void LabGiSolverPass::Destroy(rhi::IRhiDevice& device) {
    ReleaseDynamicResources(device);
    for (auto& p : mTrPipes) device.DestroyPipeline(p);
    for (auto& p : mGnnPipes) device.DestroyPipeline(p);
    for (auto& p : mGnnPipesFp16) device.DestroyPipeline(p);
    mUseFp16Gnn = false;
    device.DestroyPipeline(mDirResolvePipe);
    device.DestroyPipeline(mReconPipe);
    device.DestroyPipeline(mCompPipe);
    device.DestroyPipeline(mEdgeRecoverPipe);
    device.DestroyBindGroupLayout(mTrLayout);
    device.DestroyBindGroupLayout(mGnnLayout);
    device.DestroyBindGroupLayout(mDirResolveLayout);
    device.DestroyBindGroupLayout(mReconLayout);
    device.DestroyBindGroupLayout(mCompLayout);
    device.DestroyBindGroupLayout(mEdgeRecoverLayout);
}

} // namespace mnr
