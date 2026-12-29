#include "passes/LabTransportPass.h"
#include "core/FileSystem.h"
#include "core/Log.h"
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
constexpr double kMaxTransportSpanMeters = 32.0;

// Frozen M5.5 validation gains (do not refit on test worlds):
// [0..1] = (H0, P1) for B3 P1, [2..3] = (H0, P2) for B3 P2.
constexpr float kFrozenGains[4] = {
    0.9559538501572163f,
    2.8621932682660773f,
    0.9487107594564885f,
    2.0708223531307772f,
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

uint64_t Fnv64(const uint8_t* data, size_t size) {
    uint64_t h = 14695981039346656037ULL;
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

bool FiniteVec3(const glm::dvec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

bool LabTransportPass::IsEnabled(const FrameContext& fc) const {
    return mMode != LabTransportMode::Off &&
           fc.scene && fc.scene->GetPreset() == ScenePreset::DynamicGiLab;
}

bool LabTransportPass::Initialize(rhi::IRhiDevice& device, const RenderTargets& /*targets*/, rhi::Format /*outputFormat*/) {
    if (mMode == LabTransportMode::Off) {
        return true;
    }

    const auto& st = mSnapshot.state;
    const auto& objects = st.objects;
    const auto& lights = st.lights;
    const auto& anchors = mSnapshot.anchors;
    const auto& queries = st.probes;

    if (objects.empty() || objects.size() > 64 || lights.size() > 16 ||
        anchors.empty() || anchors.size() > 512 || queries.empty() || queries.size() > 256) {
        MNR_LOG_ERROR("LabTransportPass: snapshot counts out of bounds (obj=%zu light=%zu anchor=%zu query=%zu)",
                      objects.size(), lights.size(), anchors.size(), queries.size());
        return false;
    }
    if (mMode == LabTransportMode::B3 && anchors.size() < kLabD) {
        MNR_LOG_ERROR("LabTransportPass: B3 mode requires at least %u anchors (got %zu)", kLabD, anchors.size());
        return false;
    }
    if (mSnapshot.payloadKey == 0) {
        MNR_LOG_ERROR("LabTransportPass: missing verified snapshot payloadKey");
        return false;
    }

    const uint32_t no = static_cast<uint32_t>(objects.size());
    const uint32_t nl = static_cast<uint32_t>(lights.size());
    const uint32_t na = static_cast<uint32_t>(anchors.size());
    const uint32_t nq = static_cast<uint32_t>(queries.size());
    const uint32_t rows = na + nq;

    // Build CoarseVoxelProxy parameters in FP64 (exact parity with python/gi_lab/observations.py)
    std::vector<glm::dvec3> centers(no);
    std::vector<glm::dvec3> halves(no);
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
            MNR_LOG_ERROR("LabTransportPass: invalid object %u in snapshot", i);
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
        MNR_LOG_ERROR("LabTransportPass: world extent (%.3f, %.3f, %.3f) exceeds %.1f m int32 cluster bound",
                      extent.x, extent.y, extent.z, kMaxTransportSpanMeters);
        return false;
    }
    const glm::dvec3 voxelSize = extent / glm::dvec3(double(kLabGridX), double(kLabGridY), double(kLabGridZ));
    const glm::dvec3 broadMargin = (voxelSize + extent / double(kLabProxySteps)) * 0.5;

    const uint32_t boxBase0 = 4u;
    const uint32_t lightBase0 = boxBase0 + 5u * no;
    const uint32_t rowBase0 = lightBase0 + 4u * nl;
    const uint32_t lutBase0 = rowBase0 + 3u * rows;
    mInputWords = lutBase0 + 256u * nl;

    uint32_t workCursor = kLabCells + (kLabD + 2u) * rows;
    mRsmGroups = 0;
    std::vector<uint32_t> lampWorkOffsets(nl, 0u);
    std::vector<uint32_t> lampTexels(nl, 0u);
    for (uint32_t l = 0; l < nl; ++l) {
        const uint32_t texels = (lights[l].type == LabLightType::Spot) ? 1024u : 6144u;
        lampTexels[l] = texels;
        lampWorkOffsets[l] = workCursor;
        workCursor += LampWorkWords(rows, texels);
        mRsmGroups = std::max(mRsmGroups, texels / 64u);
    }
    mWorkWords = workCursor;

    const uint64_t inputBytes = static_cast<uint64_t>(mInputWords) * 16ull;
    const uint64_t workBytes = static_cast<uint64_t>(mWorkWords) * 16ull;
    const uint64_t maxSsbo = device.GetCaps().maxStorageBufferRange;
    if (inputBytes > maxSsbo || workBytes > maxSsbo) {
        MNR_LOG_ERROR("LabTransportPass: buffer size exceeds device maxStorageBufferRange (%llu / %llu > %llu)",
                      static_cast<unsigned long long>(inputBytes),
                      static_cast<unsigned long long>(workBytes),
                      static_cast<unsigned long long>(maxSsbo));
        return false;
    }

    // Pack immutable labIn buffer (16-byte uint4 words matching lab_transport.hlsli)
    std::vector<Word4> inp(mInputWords, Word4{0u, 0u, 0u, 0u});
    inp[0] = {no, nl, na, nq};
    inp[1] = {FloatBits(bmin.x), FloatBits(bmin.y), FloatBits(bmin.z), 0u};
    inp[2] = {FloatBits(voxelSize.x), FloatBits(voxelSize.y), FloatBits(voxelSize.z), 0u};
    inp[3] = {FloatBits(kFrozenGains[0]), FloatBits(kFrozenGains[1]),
              FloatBits(kFrozenGains[2]), FloatBits(kFrozenGains[3])};

    for (uint32_t i = 0; i < no; ++i) {
        const auto& o = objects[i];
        const glm::dvec3 pitch = projectAbs(cosY[i], sinY[i], voxelSize) / 8.0;
        const glm::dvec3 qhalf = glm::ceil(halves[i] / pitch) * pitch;
        const glm::dvec3 broad = qhalf + projectAbs(cosY[i], sinY[i], broadMargin);
        const uint32_t b = boxBase0 + 5u * i;
        inp[b + 0] = {FloatBits(centers[i].x), FloatBits(centers[i].y), FloatBits(centers[i].z), o.stableId};
        inp[b + 1] = {FloatBits(halves[i].x), FloatBits(halves[i].y), FloatBits(halves[i].z), FloatBits(cosY[i])};
        inp[b + 2] = {FloatBits(o.linearAlbedo.r), FloatBits(o.linearAlbedo.g), FloatBits(o.linearAlbedo.b), FloatBits(sinY[i])};
        inp[b + 3] = {FloatBits(qhalf.x), FloatBits(qhalf.y), FloatBits(qhalf.z), 0u};
        inp[b + 4] = {FloatBits(broad.x), FloatBits(broad.y), FloatBits(broad.z), 0u};
    }

    for (uint32_t l = 0; l < nl; ++l) {
        const auto& light = lights[l];
        if (light.stableId.empty() || !FiniteVec3(light.position) || !FiniteVec3(light.axis) ||
            !FiniteVec3(light.intensityRgb)) {
            MNR_LOG_ERROR("LabTransportPass: invalid light %u in snapshot", l);
            return false;
        }
        const uint32_t seed = Crc32(light.stableId);
        const bool isSpot = (light.type == LabLightType::Spot);
        const double halfTan = isSpot ? std::tan(glm::radians(std::min(light.outerAngleDeg + 2.0, 82.0))) : 1.0;
        const uint32_t tanBits = isSpot ? FloatBits(halfTan) : 0u;
        const uint32_t lutBase = lutBase0 + 256u * l;
        const uint32_t lb = lightBase0 + 4u * l;

        inp[lb + 0] = {FloatBits(light.position.x), FloatBits(light.position.y), FloatBits(light.position.z), seed};
        inp[lb + 1] = {FloatBits(light.axis.x), FloatBits(light.axis.y), FloatBits(light.axis.z), FloatBits(light.softeningSq)};
        inp[lb + 2] = {FloatBits(light.intensityRgb.r), FloatBits(light.intensityRgb.g),
                       FloatBits(light.intensityRgb.b), FloatBits(light.innerCos)};
        inp[lb + 3] = {FloatBits(light.outerCos), tanBits, lutBase, lampWorkOffsets[l]};

        // Analytical 32x32 solid angle LUT (1024 floats = 256 uint4 words)
        double edges[kLabRsmRes + 1];
        for (uint32_t k = 0; k <= kLabRsmRes; ++k) {
            edges[k] = -halfTan + (2.0 * halfTan) * (static_cast<double>(k) / static_cast<double>(kLabRsmRes));
        }
        for (uint32_t row = 0; row < kLabRsmRes; ++row) {
            for (uint32_t col = 0; col < kLabRsmRes; ++col) {
                const uint32_t idx = row * kLabRsmRes + col;
                const double omega = RectSolidAngle(edges[col], edges[row], edges[col + 1], edges[row + 1]);
                inp[lutBase + idx / 4u][idx % 4u] = FloatBits(omega);
            }
        }
    }

    for (uint32_t i = 0; i < na; ++i) {
        const auto& a = anchors[i];
        const auto it = albedoById.find(a.surfaceObjectId);
        if (it == albedoById.end() || !FiniteVec3(a.position) || !FiniteVec3(a.normal) ||
            !std::isfinite(a.area) || a.area <= 0.0) {
            MNR_LOG_ERROR("LabTransportPass: invalid anchor %u (owner=%u)", i, a.surfaceObjectId);
            return false;
        }
        const uint32_t rb = rowBase0 + 3u * i;
        inp[rb + 0] = {FloatBits(a.position.x), FloatBits(a.position.y), FloatBits(a.position.z), a.surfaceObjectId};
        inp[rb + 1] = {FloatBits(a.normal.x), FloatBits(a.normal.y), FloatBits(a.normal.z), FloatBits(a.area)};
        inp[rb + 2] = {FloatBits(it->second.r), FloatBits(it->second.g), FloatBits(it->second.b), 0u};
    }

    for (uint32_t i = 0; i < nq; ++i) {
        const auto& q = queries[i];
        if (!albedoById.count(q.surfaceObjectId) || !FiniteVec3(q.position) || !FiniteVec3(q.normal)) {
            MNR_LOG_ERROR("LabTransportPass: invalid query %u (owner=%u)", i, q.surfaceObjectId);
            return false;
        }
        const uint32_t rb = rowBase0 + 3u * (na + i);
        inp[rb + 0] = {FloatBits(q.position.x), FloatBits(q.position.y), FloatBits(q.position.z), q.surfaceObjectId};
        inp[rb + 1] = {FloatBits(q.normal.x), FloatBits(q.normal.y), FloatBits(q.normal.z), 0u};
        inp[rb + 2] = {0u, 0u, 0u, 0u};
    }

    mInput = device.CreateBufferWithData(inp.data(), inputBytes, rhi::BufferUsage::Storage, "LabTransportIn");
    if (!mInput.IsValid()) {
        MNR_LOG_ERROR("LabTransportPass: failed to create immutable labIn buffer (%llu B)",
                      static_cast<unsigned long long>(inputBytes));
        return false;
    }
    if (mReadback) {
        mInputHost = std::move(inp);
    }

    rhi::BindGroupLayoutDesc bgl{};
    bgl.debugName = "LabTransportBGL";
    bgl.entries = {
        {0, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
        {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
    };
    mLayout = device.CreateBindGroupLayout(bgl);
    if (!mLayout.IsValid()) {
        Destroy(device);
        return false;
    }

    const rhi::BufferUsage workUsage = rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst;
    const rhi::MemoryUsage workMem = mReadback ? rhi::MemoryUsage::GpuToCpu : rhi::MemoryUsage::GpuOnly;
    using E = rhi::BindGroupEntry;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mSlots[i].work = device.CreateBuffer({workBytes, workUsage, workMem, mReadback, "LabTransportWork"});
        if (!mSlots[i].work.IsValid()) {
            MNR_LOG_ERROR("LabTransportPass: failed to allocate labWork slot %u (%llu B)",
                          i, static_cast<unsigned long long>(workBytes));
            Destroy(device);
            return false;
        }
        if (mReadback && !GetMappedPassBuffer<uint32_t>(device, mSlots[i].work, static_cast<uint64_t>(mWorkWords) * 4ull)) {
            MNR_LOG_ERROR("LabTransportPass: readback labWork slot %u is unmapped or undersized", i);
            Destroy(device);
            return false;
        }
        mSlots[i].group = device.CreateBindGroup({
            mLayout,
            {
                E::StorageBuf(0, mInput, inputBytes),
                E::StorageBuf(1, mSlots[i].work, workBytes),
            },
            "LabTransportBG"
        });
        if (!mSlots[i].group.IsValid()) {
            Destroy(device);
            return false;
        }
    }

    // Zero all work slots once at init so unused Inputs-mode words stay strictly zero without per-frame FillBuffer overhead.
    if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
            for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
                cmd.FillBuffer(mSlots[i].work, 0, workBytes, 0u);
                cmd.BufferBarrier(mSlots[i].work, rhi::BufferBarrierKind::TransferWriteToComputeRead);
            }
        })) {
        MNR_LOG_ERROR("LabTransportPass: failed to zero-initialize labWork buffers");
        Destroy(device);
        return false;
    }

    // Explicit inline CreateComputePipeline descriptors so validate_shaders.py cross-checks all 10 workgroup sizes (64,1,1).
    mPipes[Grid]     = device.CreateComputePipeline({"lab_grid.comp",     {mLayout}, 0, "LabTransportGrid",     64, 1, 1});
    mPipes[Rsm]      = device.CreateComputePipeline({"lab_rsm.comp",      {mLayout}, 0, "LabTransportRsm",      64, 1, 1});
    mPipes[Flux]     = device.CreateComputePipeline({"lab_flux.comp",     {mLayout}, 0, "LabTransportFlux",     64, 1, 1});
    mPipes[Vpl]      = device.CreateComputePipeline({"lab_vpl.comp",      {mLayout}, 0, "LabTransportVpl",      64, 1, 1});
    mPipes[Cluster]  = device.CreateComputePipeline({"lab_cluster.comp",  {mLayout}, 0, "LabTransportCluster",  64, 1, 1});
    mPipes[Features] = device.CreateComputePipeline({"lab_features.comp", {mLayout}, 0, "LabTransportFeatures", 64, 1, 1});

    const uint32_t requiredPipes = (mMode == LabTransportMode::B3) ? static_cast<uint32_t>(Count) : static_cast<uint32_t>(Edges);
    if (mMode == LabTransportMode::B3) {
        mPipes[Edges]   = device.CreateComputePipeline({"lab_edges.comp",   {mLayout}, 0, "LabTransportEdges",   64, 1, 1});
        mPipes[P1]      = device.CreateComputePipeline({"lab_p1.comp",      {mLayout}, 0, "LabTransportP1",      64, 1, 1});
        mPipes[P2]      = device.CreateComputePipeline({"lab_p2.comp",      {mLayout}, 0, "LabTransportP2",      64, 1, 1});
        mPipes[Resolve] = device.CreateComputePipeline({"lab_resolve.comp", {mLayout}, 0, "LabTransportResolve", 64, 1, 1});
    }

    for (uint32_t i = 0; i < requiredPipes; ++i) {
        if (!mPipes[i].IsValid()) {
            MNR_LOG_ERROR("LabTransportPass: failed to create compute pipeline stage %u", i);
            Destroy(device);
            return false;
        }
    }

    MNR_LOG_INFO("LabTransportPass initialized (mode=%s, readback=%d, detail=%d, rows=%u, lights=%u, bytes=%llu)",
                 mMode == LabTransportMode::B3 ? "b3" : "inputs",
                 mReadback ? 1 : 0, mDetail ? 1 : 0, rows, nl,
                 static_cast<unsigned long long>(BufferBytes()));
    return true;
}

void LabTransportPass::Execute(FrameContext& fc) {
    if (mMode == LabTransportMode::Off) return;
    const uint32_t fi = fc.frameIndex;
    if (!fc.cmd || !fc.device || fi >= kMaxFramesInFlight || !mInput.IsValid() ||
        !mSlots[fi].work.IsValid() || !mSlots[fi].group.IsValid()) {
        return fc.Fail("LabTransportPass: invalid frame slot or uninitialized GPU resources");
    }

    auto& cmd = *fc.cmd;
    const auto& slot = mSlots[fi];
    const uint32_t nl = static_cast<uint32_t>(mSnapshot.state.lights.size());
    const uint32_t rows = static_cast<uint32_t>(mSnapshot.anchors.size() + mSnapshot.state.probes.size());
    const uint32_t rowGroups = (rows + 63u) / 64u;
    const uint64_t workBytes = static_cast<uint64_t>(mWorkWords) * 16ull;

    if (mReadback) {
        // Readback mode guarantees no previous-frame data can ever linger in any slot.
        cmd.FillBuffer(slot.work, 0, workBytes, 0u);
        cmd.BufferBarrier(slot.work, rhi::BufferBarrierKind::TransferWriteToComputeRead);
    }

    auto dispatchStage = [&](Stage stage, const char* label, uint32_t gx, uint32_t gy, bool barrierAfter) {
        if (!mPipes[stage].IsValid()) {
            fc.Fail("LabTransportPass: invalid compute pipeline");
            return;
        }
        uint32_t scope = UINT32_MAX;
        if (mDetail) {
            cmd.BeginDebugLabel(label, {0.15f, 0.80f, 0.65f, 1.0f});
            scope = cmd.BeginTimestampScope(fi, label);
        }
        cmd.BindComputePipeline(mPipes[stage]);
        cmd.BindGroup(0, slot.group);
        cmd.Dispatch(gx, gy, 1u);
        if (barrierAfter) {
            cmd.BufferBarrier(slot.work, rhi::BufferBarrierKind::ComputeWriteToComputeRead);
        }
        if (mDetail) {
            cmd.EndTimestampScope(fi, scope);
            cmd.EndDebugLabel();
        }
    };

    const bool hasMoreAfterGrid = (nl > 0u) || (mMode == LabTransportMode::B3);
    dispatchStage(Grid, "LabTransport/Grid", 256u, 1u, hasMoreAfterGrid);
    if (fc.Failed()) return;

    if (nl > 0u) {
        dispatchStage(Rsm,      "LabTransport/Rsm",      mRsmGroups, nl, true);
        dispatchStage(Flux,     "LabTransport/Flux",     1u,         nl, true);
        dispatchStage(Vpl,      "LabTransport/Vpl",      3u,         nl, true);
        dispatchStage(Cluster,  "LabTransport/Cluster",  1u,         nl, true);
        dispatchStage(Features, "LabTransport/Features", rows,       nl, mMode == LabTransportMode::B3);
        if (fc.Failed()) return;
    }

    if (mMode == LabTransportMode::B3) {
        dispatchStage(Edges, "LabTransport/Edges", rows, 1u, true);
        if (fc.Failed()) return;
        if (nl > 0u) {
            dispatchStage(P1, "LabTransport/P1", rowGroups, nl, true);
            dispatchStage(P2, "LabTransport/P2", rowGroups, nl, true);
            if (fc.Failed()) return;
        }
        // Resolve always runs, even for nl == 0, to write deterministic zeros to FinalBase.
        dispatchStage(Resolve, "LabTransport/Resolve", rowGroups, 1u, false);
        if (fc.Failed()) return;
    }

    if (mReadback) {
        cmd.BufferBarrier(slot.work, rhi::BufferBarrierKind::ComputeWriteToHostRead);
    }
    mWrittenSlot = fi;
}

bool LabTransportPass::Dump(rhi::IRhiDevice& device, uint32_t frameIndex, const std::string& path) {
    if (mMode == LabTransportMode::Off || !mReadback || frameIndex >= kMaxFramesInFlight ||
        frameIndex != mWrittenSlot || mInputWords == 0 || mWorkWords == 0 ||
        mInputHost.size() != mInputWords || path.empty()) {
        MNR_LOG_ERROR("LabTransportPass::Dump: invalid state or readback disabled (slot=%u written=%u)",
                      frameIndex, mWrittenSlot);
        return false;
    }

    const uint64_t inputBytes = static_cast<uint64_t>(mInputWords) * 16ull;
    const uint64_t workBytes = static_cast<uint64_t>(mWorkWords) * 16ull;

    device.WaitIdle();
    device.InvalidateMappedBuffer(mSlots[frameIndex].work, 0, workBytes);
    const auto* workPtr = GetMappedPassBuffer<uint8_t>(device, mSlots[frameIndex].work, workBytes);
    if (!workPtr) {
        MNR_LOG_ERROR("LabTransportPass::Dump: labWork buffer unmapped or undersized");
        return false;
    }

    constexpr size_t kHeaderBytes = 64;
    const size_t totalBytes = kHeaderBytes + static_cast<size_t>(inputBytes + workBytes);
    std::vector<uint8_t> blob(totalBytes, 0u);

    // Header: struct.Struct("<8s10I2Q") — 8-byte magic, 10 uint32s, 2 uint64s (snapshot key, FNV64 checksum).
    static constexpr char kMagic[8] = {'M', 'N', 'R', 'G', 'I', 'T', '0', '1'};
    std::memcpy(blob.data(), kMagic, 8);

    const uint32_t u32Fields[10] = {
        1u,
        (mMode == LabTransportMode::Inputs) ? 1u : 2u,
        static_cast<uint32_t>(mSnapshot.state.objects.size()),
        static_cast<uint32_t>(mSnapshot.state.lights.size()),
        static_cast<uint32_t>(mSnapshot.anchors.size()),
        static_cast<uint32_t>(mSnapshot.state.probes.size()),
        mInputWords,
        mWorkWords,
        mSnapshot.state.worldSeed,
        mSnapshot.state.logicalFrame,
    };
    std::memcpy(blob.data() + 8, u32Fields, sizeof(u32Fields));
    std::memcpy(blob.data() + 48, &mSnapshot.payloadKey, sizeof(uint64_t));

    std::memcpy(blob.data() + kHeaderBytes, mInputHost.data(), static_cast<size_t>(inputBytes));
    std::memcpy(blob.data() + kHeaderBytes + static_cast<size_t>(inputBytes), workPtr, static_cast<size_t>(workBytes));

    // Checksum covers header[0..56) concatenated with payload[64..end).
    uint64_t h = Fnv64(blob.data(), 56);
    for (size_t i = kHeaderBytes; i < totalBytes; ++i) {
        h = (h ^ static_cast<uint64_t>(blob[i])) * 1099511628211ULL;
    }
    std::memcpy(blob.data() + 56, &h, sizeof(uint64_t));

    if (!FileSystem::WriteBinaryAtomic(path, blob.data(), blob.size())) {
        MNR_LOG_ERROR("LabTransportPass::Dump: failed to write %s", path.c_str());
        return false;
    }
    MNR_LOG_INFO("LabTransportPass dumped %zu bytes -> %s", blob.size(), path.c_str());
    return true;
}

uint64_t LabTransportPass::BufferBytes() const {
    if (mMode == LabTransportMode::Off) return 0ull;
    return static_cast<uint64_t>(mInputWords) * 16ull +
           static_cast<uint64_t>(mWorkWords) * 16ull * static_cast<uint64_t>(kMaxFramesInFlight);
}

void LabTransportPass::Destroy(rhi::IRhiDevice& device) {
    for (auto& p : mPipes) {
        device.DestroyPipeline(p);
    }
    for (auto& s : mSlots) {
        device.DestroyBindGroup(s.group);
        device.DestroyBuffer(s.work);
    }
    device.DestroyBindGroupLayout(mLayout);
    device.DestroyBuffer(mInput);
    mInputHost.clear();
    mInputHost.shrink_to_fit();
    mInputWords = 0;
    mWorkWords = 0;
    mRsmGroups = 0;
    mWrittenSlot = UINT32_MAX;
}

} // namespace mnr
