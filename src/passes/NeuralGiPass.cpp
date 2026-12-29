#include "passes/NeuralGiPass.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"
#include "render_graph/RenderGraph.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <glm/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace mnr {

bool NeuralGiPass::SceneHasGiModel(ScenePreset preset) {
    return preset == ScenePreset::CornellBox_GI ||
           preset == ScenePreset::SponzaAtrium_MultiLight;
}

bool NeuralGiPass::IsEnabled(const FrameContext& fc) const {
    if (!fc.settings || !fc.scene) return false;
    if (fc.settings->giMode != GiMode::NeuralGi) return false;
    return SceneHasGiModel(fc.scene->GetPreset());
}

rhi::Extent2D NeuralGiPass::ComputeGridExtent(const RenderTargets& targets) const {
    static constexpr uint32_t kMaxWidths[3] = {320u, 224u, 160u};
    static constexpr uint32_t kDivisors[3]  = {2u, 3u, 4u};
    const int mode = std::clamp(mGridScaleMode, 0, 2);

    uint32_t rw = std::max(64u, targets.renderExtent.width);
    uint32_t rh = std::max(36u, targets.renderExtent.height);
    uint32_t div = kDivisors[mode];
    uint32_t w = std::min(kMaxWidths[mode], std::max(64u, (rw + div - 1u) / div));
    uint32_t h = std::max(36u, static_cast<uint32_t>(std::round(static_cast<double>(w) * rh / rw)));
    w = (w + 7u) & ~7u;
    h = (h + 7u) & ~7u;
    return {w, h};
}

rhi::Extent2D NeuralGiPass::ComputeResolveExtent(rhi::Extent2D renderExtent) const {
    const uint32_t rw = std::max(1u, renderExtent.width);
    const uint32_t rh = std::max(1u, renderExtent.height);
    static constexpr uint32_t kMaxResolveW = 960u;
    static constexpr uint32_t kMaxResolveH = 540u;
    if (rw <= kMaxResolveW && rh <= kMaxResolveH) {
        return {rw, rh};
    }
    const double s = std::min(static_cast<double>(kMaxResolveW) / static_cast<double>(rw),
                              static_cast<double>(kMaxResolveH) / static_cast<double>(rh));
    uint32_t w = std::min(rw, std::max(64u, static_cast<uint32_t>(std::round(rw * s))));
    uint32_t h = std::min(rh, std::max(36u, static_cast<uint32_t>(std::round(rh * s))));
    return {w, h};
}

void NeuralGiPass::GetSceneBounds(ScenePreset preset, glm::vec3& outCenter, glm::vec3& outHalfExtent) const {
    if (preset == ScenePreset::SponzaAtrium_MultiLight) {
        outCenter = {0.0f, 4.0f, 0.0f};
        outHalfExtent = {9.2f, 4.2f, 5.7f};
    } else {
        outCenter = {0.0f, 2.6f, 0.0f};
        outHalfExtent = {2.8f, 2.7f, 2.8f};
    }
}

NeuralModelPackage NeuralGiPass::BuildModelPackage(const FrameContext* fc) const {
    ScenePreset preset = (fc && fc->scene) ? fc->scene->GetPreset() : mActiveScenePreset;
    NeuralModelPackage pkg{};
    if (preset == ScenePreset::SponzaAtrium_MultiLight) {
        pkg.featureId = "neural_gi_sponza";
        pkg.onnxPath = "assets/weights/default_sponza_gi.onnx";
        pkg.mnrwPath = "assets/weights/default_sponza_gi.mnrw";
        pkg.qnnBinPath = "assets/weights/default_sponza_gi_qnn.bin";
        pkg.mtkPath = "assets/weights/default_sponza_gi_mtk.dla";
        pkg.coreMlPath = "assets/weights/default_sponza_gi.mlmodelc";
    } else {
        pkg.featureId = "neural_gi_cornell";
        pkg.onnxPath = "assets/weights/default_cornell_gi.onnx";
        pkg.mnrwPath = "assets/weights/default_cornell_gi.mnrw";
        pkg.qnnBinPath = "assets/weights/default_cornell_gi_qnn.bin";
        pkg.mtkPath = "assets/weights/default_cornell_gi_mtk.dla";
        pkg.coreMlPath = "assets/weights/default_cornell_gi.mlmodelc";
    }
    pkg.inputDesc.name = "input";
    pkg.inputDesc.shape = {1, kInputChannels, static_cast<int64_t>(mGridExtent.height), static_cast<int64_t>(mGridExtent.width)};
    pkg.outputDesc.name = "output";
    pkg.outputDesc.shape = {1, kOutputChannels, static_cast<int64_t>(mGridExtent.height), static_cast<int64_t>(mGridExtent.width)};
    return pkg;
}

NeuralBackendKind NeuralGiPass::GetRequestedBackend(const FrameContext& fc) const {
    if (!fc.settings) return NeuralBackendKind::Auto;
    return BackendPrefIndexToKind(fc.settings->giBackendPref);
}

NeuralExecMode NeuralGiPass::GetRequestedExecMode(const FrameContext& fc) const {
    if (!fc.settings) return NeuralExecMode::AsyncPipelined;
    return fc.settings->giAsyncPipelined ? NeuralExecMode::AsyncPipelined : NeuralExecMode::SyncZeroFrame;
}

void NeuralGiPass::RecreateGridTextures(rhi::IRhiDevice& device, rhi::Extent2D gridExtent) {
    const uint32_t gw = std::max(1u, gridExtent.width);
    const uint32_t gh = std::max(1u, gridExtent.height);
    if (mGridTexRgb.IsValid()) {
        const auto td = device.GetTextureDesc(mGridTexRgb);
        if (td.width == gw && td.height == gh) return;
    }
    device.DestroyTexture(mGridTexRgb);
    device.DestroyTexture(mGridTexPos);
    device.DestroyTexture(mGridTexNorm);

    const rhi::TextureUsage usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    mGridTexRgb = device.CreateTexture({gw, gh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, usage, "GiGridRgbTod"});
    mGridTexPos = device.CreateTexture({gw, gh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, usage, "GiGridPos"});
    mGridTexNorm = device.CreateTexture({gw, gh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, usage, "GiGridNorm"});
}

void NeuralGiPass::RecreateResolveTargets(rhi::IRhiDevice& device, rhi::Extent2D renderExtent) {
    const rhi::Extent2D nextRes = ComputeResolveExtent(renderExtent);
    if (mResolveGi.IsValid() && mResolveExtent == nextRes) return;
    mResolveExtent = nextRes;
    device.DestroyTexture(mResolveGi);
    device.DestroyTexture(mResolveNorm);

    const rhi::TextureUsage usage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled;
    mResolveGi = device.CreateTexture({nextRes.width, nextRes.height, 1, 1, rhi::TextureType::Tex2D,
                                       rhi::Format::R16G16B16A16_Float, usage, "GiResolveIrradianceDepth"});
    mResolveNorm = device.CreateTexture({nextRes.width, nextRes.height, 1, 1, rhi::TextureType::Tex2D,
                                         rhi::Format::R8G8B8A8_Unorm, usage, "GiResolveNormal"});
}

void NeuralGiPass::RecreateInfillQueueBuffer(rhi::IRhiDevice& device, rhi::Extent2D resolveExtent) {
    const uint64_t maxItems = static_cast<uint64_t>(std::max(1u, resolveExtent.width)) *
                              static_cast<uint64_t>(std::max(1u, resolveExtent.height));
    if (mInfillQueueBufs[0].IsValid() && mInfillQueueMaxItems == maxItems) return;
    mInfillQueueMaxItems = maxItems;
    const uint64_t totalBytes = 16 + maxItems * sizeof(uint32_t) * 2;
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        device.DestroyBuffer(mInfillQueueBufs[s]);
        mInfillQueueBufs[s] = device.CreateBuffer({
            totalBytes,
            rhi::BufferUsage::Storage | rhi::BufferUsage::Indirect | rhi::BufferUsage::TransferDst,
            rhi::MemoryUsage::GpuOnly, false, "GiInfillIndirectQueue"
        });
    }
}

void NeuralGiPass::RecreateLightmapPlanes(rhi::IRhiDevice& device, uint32_t res, bool useInt8, bool clearToZero) {
    res = std::max(4u, res);
    if (mLightmapPlanes[0].IsValid()) {
        const auto td = device.GetTextureDesc(mLightmapPlanes[0]);
        if (td.width == res && td.height == res && mLightmapIsInt8Format == useInt8) {
            mLightmapRes = res;
            return;
        }
    }
    const char* lmNames[3] = {"GiUv2Lightmap_0", "GiUv2Lightmap_1", "GiUv2Lightmap_2"};
    const rhi::Format fmt = useInt8 ? rhi::Format::R8G8B8A8_Unorm : rhi::Format::R16G16B16A16_Float;
    for (int p = 0; p < 3; ++p) {
        device.DestroyTexture(mLightmapPlanes[p]);
        mLightmapPlanes[p] = device.CreateTexture({
            res, res, 1, 1, rhi::TextureType::Tex2D, fmt,
            rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst, lmNames[p]
        });
        if (clearToZero) {
            if (useInt8) {
                std::vector<uint8_t> zeros(static_cast<size_t>(res) * res * 4, 0u);
                device.GetUploadUtils().UploadTexture2DRGBA8(mLightmapPlanes[p], zeros.data());
            } else {
                std::vector<float> zeros(static_cast<size_t>(res) * res * 4, 0.0f);
                device.GetUploadUtils().UploadTexture2DRGBA16F(mLightmapPlanes[p], zeros.data());
            }
        }
    }
    mLightmapRes = res;
    mLightmapIsInt8Format = useInt8;
}

void NeuralGiPass::UploadCachedLightmapPlanes(rhi::IRhiDevice& device, uint32_t res) {
    if (!mHasUv2Lightmap || res < 4 || mCachedLmFloats[0].size() != static_cast<size_t>(res) * res * 4) return;
    const size_t pixels = static_cast<size_t>(res) * res;
    RecreateLightmapPlanes(device, res, mUseInt8Lightmap, false);

    if (mUseInt8Lightmap) {
        std::vector<uint8_t> qBytes(pixels * 4);
        for (int p = 0; p < 3; ++p) {
            const float* src = mCachedLmFloats[p].data();
            float cMin[4] = {1e9f, 1e9f, 1e9f, 1e9f};
            float cMax[4] = {-1e9f, -1e9f, -1e9f, -1e9f};
            for (size_t i = 0; i < pixels; ++i) {
                for (int c = 0; c < 4; ++c) {
                    const float raw = src[i * 4 + c];
                    const float v = std::isfinite(raw) ? std::clamp(raw, -6.0f, 6.0f) : 0.0f;
                    cMin[c] = std::min(cMin[c], v);
                    cMax[c] = std::max(cMax[c], v);
                }
            }
            float invRange[4];
            for (int c = 0; c < 4; ++c) {
                float range = std::max(cMax[c] - cMin[c], 1e-4f);
                mLmScale[p][c] = range;
                mLmBias[p][c] = cMin[c];
                invRange[c] = 255.0f / range;
            }
            for (size_t i = 0; i < pixels; ++i) {
                for (int c = 0; c < 4; ++c) {
                    const float raw = src[i * 4 + c];
                    const float v = std::isfinite(raw) ? std::clamp(raw, -6.0f, 6.0f) : 0.0f;
                    float q = std::round((v - cMin[c]) * invRange[c]);
                    qBytes[i * 4 + c] = static_cast<uint8_t>(std::clamp(q, 0.0f, 255.0f));
                }
            }
            device.GetUploadUtils().UploadTexture2DRGBA8(mLightmapPlanes[p], qBytes.data());
        }
    } else {
        for (int p = 0; p < 3; ++p) {
            mLmScale[p] = glm::vec4(1.0f);
            mLmBias[p] = glm::vec4(0.0f);
            device.GetUploadUtils().UploadTexture2DRGBA16F(mLightmapPlanes[p], mCachedLmFloats[p].data());
        }
    }
    UpdateLightmapDescriptors(device);
}

void NeuralGiPass::SetUseInt8Lightmap(rhi::IRhiDevice& device, bool useInt8) {
    if (mUseInt8Lightmap == useInt8) return;
    mUseInt8Lightmap = useInt8;
    if (mHasUv2Lightmap && !mCachedLmFloats[0].empty()) {
        device.WaitIdle();
        UploadCachedLightmapPlanes(device, mLightmapRes);
        MNR_LOG_INFO("Switched UV2 Lightmap precision -> %s (3x%ux%u = %.1f KB VRAM)",
                     mUseInt8Lightmap ? "INT8 RGBA8_UNORM" : "FP16 RGBA16F",
                     mLightmapRes, mLightmapRes, GetLightmapVramKb());
    }
}

void NeuralGiPass::UploadMlpWeightsBoth(rhi::IRhiDevice& device, const std::vector<float>& flatWeights) {
    if (flatWeights.size() < kWeightFloats) return;
    device.UpdateBuffer(mFallbackWeightsBuf, flatWeights.data(), kWeightFloats * sizeof(float));

    std::vector<uint32_t> packed(kWeightVec4Count * 2u, 0u);
    auto getW = [&](uint32_t idx) -> float { return (idx < kWeightFloats) ? flatWeights[idx] : 0.0f; };
    for (uint32_t g = 0; g < kWeightVec4Count; ++g) {
        uint32_t base = g * 4u;
        packed[g * 2u + 0u] = glm::packHalf2x16(glm::vec2(getW(base + 0u), getW(base + 1u)));
        packed[g * 2u + 1u] = glm::packHalf2x16(glm::vec2(getW(base + 2u), getW(base + 3u)));
    }
    device.UpdateBuffer(mFallbackWeightsFp16Buf, packed.data(), packed.size() * sizeof(uint32_t));
}

void NeuralGiPass::UpdateLightmapDescriptors(rhi::IRhiDevice& device) {
    if (!mLinearSampler.IsValid() || !mLightmapPlanes[0].IsValid()) return;
    using E = rhi::BindGroupEntry;
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        device.UpdateBindGroup(mPackGroups[s], {
            E::Texture(8, mLightmapPlanes[0]),
            E::Texture(9, mLightmapPlanes[1]),
            E::Texture(10, mLightmapPlanes[2]),
        });
        const std::vector<E> lmInfillEntries = {
            E::Texture(7, mLightmapPlanes[0]),
            E::Texture(8, mLightmapPlanes[1]),
            E::Texture(9, mLightmapPlanes[2]),
        };
        device.UpdateBindGroup(mInfillGroups[s], lmInfillEntries);
        device.UpdateBindGroup(mInfillGroupsFp16[s], lmInfillEntries);
    }
}

bool NeuralGiPass::OnFeatureInitialize(rhi::IRhiDevice& device, const RenderTargets& targets) {
    mLinearSampler = targets.linearSampler;

    // 1. Pack layout: UBO(0), Depth(1), NormalRough(2), InTensorSSBO(3), TriXY(4), TriXZ(5), TriYZ(6), MotionUv2(7), Lm0..2(8..10), LinearSmp(11), NearestSmp(12)
    mPackLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {3, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {5, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {6, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {7, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {8, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {9, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {10, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {11, rhi::BindingType::Sampler, 1, rhi::ShaderStage::Compute},
            {12, rhi::BindingType::Sampler, 1, rhi::ShaderStage::Compute},
        },
        "GiPackLayout"
    });

    // 2. Fallback MLP layout (contiguous 0..3 for both FP32 & FP16): UBO(0), In(1), Weights(2), Out(3)
    mFallbackLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
            {3, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
        },
        "GiFallbackLayout"
    });

    // 3.0 GridToTex layout: UBO(0), In(1), Out(2), GridRgb(3), GridPos(4), GridNorm(5)
    mGridToTexLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
            {3, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
            {4, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
            {5, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        },
        "GiGridToTexLayout"
    });

    // 3.1 ApplyResolve layout: UBO(0), Depth(1), NormalRough(2), GridRgb(3), GridPos(4), GridNorm(5), ResolveGiW(6), ResolveNormW(7), InfillQueue(8)
    mApplyLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {5, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {6, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
            {7, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
            {8, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
        },
        "GiApplyLayout"
    });

    // 3.2 Infill layout (contiguous 0..13 for both FP32 & FP16): UBO(0), Depth(1), NormalRough(2), MotionUv2(3), TriXY..YZ(4..6), Lm0..2(7..9), Weights(10), Queue(11), ResolveGiRW(12), LinearSmp(13)
    mInfillLayout = device.CreateBindGroupLayout({
        {
            {0,  rhi::BindingType::UniformBuffer,  1, rhi::ShaderStage::Compute},
            {1,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {2,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {3,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {4,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {5,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {6,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {7,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {8,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {9,  rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {10, rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::Compute},
            {11, rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::Compute},
            {12, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
            {13, rhi::BindingType::Sampler,        1, rhi::ShaderStage::Compute},
        },
        "GiInfillLayout"
    });

    // 3.3 UpsampleApply layout: UBO(0), Depth(1), NormalRough(2), Albedo(3), AoBuffer(4), ResolveGi(5), ResolveNorm(6), SceneColorRW(7), IndirectGiW(8)
    mUpsampleLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {3, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {4, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {5, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {6, rhi::BindingType::SampledTexture, 1, rhi::ShaderStage::Compute},
            {7, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
            {8, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute},
        },
        "GiUpsampleLayout"
    });

    for (uint32_t s = 0; s < kSlotCount; ++s) {
        mPackGroups[s] = device.CreateBindGroup({mPackLayout, {}, "GiPackGroup"});
        mFallbackGroups[s] = device.CreateBindGroup({mFallbackLayout, {}, "GiFallbackGroup"});
        mFallbackGroupsFp16[s] = device.CreateBindGroup({mFallbackLayout, {}, "GiFallbackFp16Group"});
        mGridToTexGroups[s] = device.CreateBindGroup({mGridToTexLayout, {}, "GiGridToTexGroup"});
        mApplyGroups[s] = device.CreateBindGroup({mApplyLayout, {}, "GiApplyGroup"});
        mInfillGroups[s] = device.CreateBindGroup({mInfillLayout, {}, "GiInfillGroup"});
        mInfillGroupsFp16[s] = device.CreateBindGroup({mInfillLayout, {}, "GiInfillFp16Group"});
        for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
            mUpsampleGroups[fi][s] = device.CreateBindGroup({mUpsampleLayout, {}, "GiUpsampleGroup"});
        }

        mParamsUbos[s] = device.CreateBuffer({
            sizeof(GiParamsUbo), rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "GiPackUBO"
        });
        mApplyUbos[s] = device.CreateBuffer({
            sizeof(GiParamsUbo), rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "GiApplyUBO"
        });
    }

    mFallbackWeightsBuf = device.CreateBuffer({
        kWeightFloats * sizeof(float),
        rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst,
        rhi::MemoryUsage::CpuToGpu, true, "GiFallbackWeightsFp32"
    });
    mFallbackWeightsFp16Buf = device.CreateBuffer({
        kWeightVec4Count * 2u * sizeof(uint32_t),
        rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst,
        rhi::MemoryUsage::CpuToGpu, true, "GiFallbackWeightsFp16"
    });

    RecreateGridTextures(device, mGridExtent);
    RecreateResolveTargets(device, targets.renderExtent);
    RecreateInfillQueueBuffer(device, mResolveExtent);

    const char* planeNames[3] = {"GiTriPlane_XY", "GiTriPlane_XZ", "GiTriPlane_YZ"};
    std::vector<float> zeroPlane(kSinglePlaneFloats, 0.0f);
    for (int p = 0; p < 3; ++p) {
        mTriPlanes[p] = device.CreateTexture({
            kTriPlaneRes, kTriPlaneRes, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float,
            rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst, planeNames[p]
        });
        device.GetUploadUtils().UploadTexture2DRGBA16F(mTriPlanes[p], zeroPlane.data());
    }
    RecreateLightmapPlanes(device, 4, mUseInt8Lightmap);
    UploadFallbackBootstrapWeights(device, ScenePreset::CornellBox_GI);

    mPackPipeline = device.CreateComputePipeline({"gi_pack.comp", {mPackLayout}, 0, "GiPackPipe"});
    mFallbackPipeline = device.CreateComputePipeline({"gi_fallback_mlp.comp", {mFallbackLayout}, 0, "GiFallbackPipe"});
    mGridToTexPipeline = device.CreateComputePipeline({"gi_grid_to_tex.comp", {mGridToTexLayout}, 0, "GiGridToTexPipe"});
    mApplyPipeline = device.CreateComputePipeline({"gi_apply_bilateral.comp", {mApplyLayout}, 0, "GiApplyPipe"});
    mInfillPipeline = device.CreateComputePipeline({"gi_infill_mlp.comp", {mInfillLayout}, 0, "GiInfillPipe", 64, 1, 1});
    mUpsamplePipeline = device.CreateComputePipeline({"gi_upsample_apply.comp", {mUpsampleLayout}, 0, "GiUpsamplePipe"});
    if (!mPackPipeline.IsValid() || !mFallbackPipeline.IsValid() || !mGridToTexPipeline.IsValid() ||
        !mApplyPipeline.IsValid() || !mInfillPipeline.IsValid() || !mUpsamplePipeline.IsValid()) {
        MNR_LOG_ERROR("NeuralGiPass: failed to create one or more mandatory GI compute pipelines!");
        return false;
    }

    if (device.GetCaps().supportsFloat16) {
        mFallbackPipelineFp16 = device.CreateComputePipeline({"gi_fallback_mlp_fp16.comp", {mFallbackLayout}, 0, "GiFallbackFp16Pipe"});
        mInfillPipelineFp16 = device.CreateComputePipeline({"gi_infill_mlp_fp16.comp", {mInfillLayout}, 0, "GiInfillFp16Pipe", 64, 1, 1});
        if (mFallbackPipelineFp16.IsValid() && mInfillPipelineFp16.IsValid()) {
            MNR_LOG_INFO("NeuralGiPass enabled native FP16 compute pipelines for Fallback & Sparse Infill.");
        } else {
            MNR_LOG_WARN("NeuralGiPass optional FP16 pipeline(s) unavailable -> falling back to FP32 where missing.");
        }
    }

    UpdateStaticDescriptors(device, targets);
    return true;
}

void NeuralGiPass::OnFeatureResize(rhi::IRhiDevice& device, const RenderTargets& targets) {
    RecreateGridTextures(device, mGridExtent);
    RecreateResolveTargets(device, targets.renderExtent);
    RecreateInfillQueueBuffer(device, mResolveExtent);
    UpdateStaticDescriptors(device, targets);
}

void NeuralGiPass::OnTensorSlotsAllocated(rhi::IRhiDevice& device,
                                          const std::array<NeuralTensorBuffer, kSlotCount>& inSlots,
                                          const std::array<NeuralTensorBuffer, kSlotCount>& outSlots) {
    using E = rhi::BindGroupEntry;
    mInTensorFormatCode = inSlots[0].desc.ShaderFormatCode();
    mOutTensorFormatCode = outSlots[0].desc.ShaderFormatCode();
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        device.UpdateBindGroup(mPackGroups[s], {
            E::Uniform(0, mParamsUbos[s], sizeof(GiParamsUbo)),
            E::StorageBuf(3, inSlots[s].gpuBuffer, inSlots[s].byteSize),
        });
        device.UpdateBindGroup(mFallbackGroups[s], {
            E::Uniform(0, mParamsUbos[s], sizeof(GiParamsUbo)),
            E::StorageBuf(1, inSlots[s].gpuBuffer, inSlots[s].byteSize),
            E::StorageBuf(2, mFallbackWeightsBuf),
            E::StorageBuf(3, outSlots[s].gpuBuffer, outSlots[s].byteSize),
        });
        device.UpdateBindGroup(mFallbackGroupsFp16[s], {
            E::Uniform(0, mParamsUbos[s], sizeof(GiParamsUbo)),
            E::StorageBuf(1, inSlots[s].gpuBuffer, inSlots[s].byteSize),
            E::StorageBuf(2, mFallbackWeightsFp16Buf),
            E::StorageBuf(3, outSlots[s].gpuBuffer, outSlots[s].byteSize),
        });
        device.UpdateBindGroup(mGridToTexGroups[s], {
            E::Uniform(0, mApplyUbos[s], sizeof(GiParamsUbo)),
            E::StorageBuf(1, inSlots[s].gpuBuffer, inSlots[s].byteSize),
            E::StorageBuf(2, outSlots[s].gpuBuffer, outSlots[s].byteSize),
        });
        device.UpdateBindGroup(mApplyGroups[s], {
            E::Uniform(0, mApplyUbos[s], sizeof(GiParamsUbo)),
        });
        device.UpdateBindGroup(mInfillGroups[s], {
            E::Uniform(0, mApplyUbos[s], sizeof(GiParamsUbo)),
            E::StorageBuf(10, mFallbackWeightsBuf),
        });
        device.UpdateBindGroup(mInfillGroupsFp16[s], {
            E::Uniform(0, mApplyUbos[s], sizeof(GiParamsUbo)),
            E::StorageBuf(10, mFallbackWeightsFp16Buf),
        });
        for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
            device.UpdateBindGroup(mUpsampleGroups[fi][s], {
                E::Uniform(0, mApplyUbos[s], sizeof(GiParamsUbo)),
            });
        }
    }
}

void NeuralGiPass::UpdateStaticDescriptors(rhi::IRhiDevice& device, const RenderTargets& targets) {
    using E = rhi::BindGroupEntry;
    mLinearSampler = targets.linearSampler;

    for (uint32_t s = 0; s < kSlotCount; ++s) {
        device.UpdateBindGroup(mPackGroups[s], {
            E::Texture(1, targets.depth),
            E::Texture(2, targets.normalRoughness),
            E::Texture(4, mTriPlanes[0]),
            E::Texture(5, mTriPlanes[1]),
            E::Texture(6, mTriPlanes[2]),
            E::Texture(7, targets.motionVectors),
            E::Sampler(11, targets.linearSampler),
            E::Sampler(12, targets.nearestSampler),
        });
        device.UpdateBindGroup(mGridToTexGroups[s], {
            E::StorageTex(3, mGridTexRgb),
            E::StorageTex(4, mGridTexPos),
            E::StorageTex(5, mGridTexNorm),
        });
        device.UpdateBindGroup(mApplyGroups[s], {
            E::Texture(1, targets.depth),
            E::Texture(2, targets.normalRoughness),
            E::Texture(3, mGridTexRgb),
            E::Texture(4, mGridTexPos),
            E::Texture(5, mGridTexNorm),
            E::StorageTex(6, mResolveGi),
            E::StorageTex(7, mResolveNorm),
            E::StorageBuf(8, mInfillQueueBufs[s]),
        });
        const std::vector<E> infillStatic = {
            E::Texture(1, targets.depth),
            E::Texture(2, targets.normalRoughness),
            E::Texture(3, targets.motionVectors),
            E::Texture(4, mTriPlanes[0]),
            E::Texture(5, mTriPlanes[1]),
            E::Texture(6, mTriPlanes[2]),
            E::StorageBuf(11, mInfillQueueBufs[s]),
            E::StorageTex(12, mResolveGi),
            E::Sampler(13, targets.linearSampler),
        };
        device.UpdateBindGroup(mInfillGroups[s], infillStatic);
        device.UpdateBindGroup(mInfillGroupsFp16[s], infillStatic);

        const rhi::TextureHandle giPlaceholder = targets.dummyBlack.IsValid() ? targets.dummyBlack : targets.sceneColor;
        for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
            device.UpdateBindGroup(mUpsampleGroups[fi][s], {
                E::Texture(1, targets.depth),
                E::Texture(2, targets.normalRoughness),
                E::Texture(3, targets.albedo),
                E::Texture(4, targets.aoBuffer),
                E::Texture(5, mResolveGi),
                E::Texture(6, mResolveNorm),
                E::StorageTex(7, targets.sceneColor),
                E::StorageTex(8, giPlaceholder),
            });
            mBoundIndirectGi[fi][s] = giPlaceholder;
        }
    }
    UpdateLightmapDescriptors(device);
}

void NeuralGiPass::Setup(RenderGraphBuilder& b, const FrameContext& fc) {
    if (!fc.targets) return;
    const uint32_t rw = std::max(1u, fc.targets->renderExtent.width);
    const uint32_t rh = std::max(1u, fc.targets->renderExtent.height);
    const rhi::TextureUsage storageUsage = rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled |
                                           rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
    b.CreateTransient("IndirectGI",
                      {rw, rh, 1, 1, rhi::TextureType::Tex2D, rhi::Format::R16G16B16A16_Float, storageUsage, "RG_IndirectGI"},
                      rhi::ResourceState::Undefined);
}

void NeuralGiPass::OnFeaturePreFrame(FrameContext& fc) {
    fc.SetFlag("IndirectGI.Active", true);
    const ScenePreset currScene = fc.scene ? fc.scene->GetPreset() : mActiveScenePreset;
    const bool currTodEnabled = fc.settings ? fc.settings->enableTod : false;
    const float currTodHour = fc.targets ? fc.targets->effectiveTodHour
                                         : (fc.settings ? fc.settings->todHour : 10.2f);
    const bool wantFp16 = mFallbackPipelineFp16.IsValid() &&
                          (!fc.settings || fc.settings->useFp16Hint);
    mStats.usingFp16Compute = wantFp16;

    if (!mHasPrevLightingState) {
        mPrevLightingScene = currScene;
        mPrevLightingTodEnabled = currTodEnabled;
        mPrevLightingTodHour = currTodHour;
        mHasPrevLightingState = true;
        if (mLightingVersion == 0) mLightingVersion = 1;
        return;
    }

    const float hourDelta = std::abs(currTodHour - mPrevLightingTodHour);
    if (currScene != mPrevLightingScene || currTodEnabled != mPrevLightingTodEnabled || hourDelta > 0.25f) {
        ++mLightingVersion;
        MNR_LOG_INFO("NeuralGiPass discrete lighting version -> %llu (scene=%d->%d, tod=%d->%d, hour=%.2f->%.2f)",
                     static_cast<unsigned long long>(mLightingVersion),
                     static_cast<int>(mPrevLightingScene), static_cast<int>(currScene),
                     mPrevLightingTodEnabled ? 1 : 0, currTodEnabled ? 1 : 0,
                     mPrevLightingTodHour, currTodHour);
    }
    mPrevLightingScene = currScene;
    mPrevLightingTodEnabled = currTodEnabled;
    mPrevLightingTodHour = currTodHour;
}

void NeuralGiPass::OnFeatureModelReloaded(rhi::IRhiDevice& device, const NeuralModelPackage& pkg) {
    ++mLightingVersion;
    mActiveScenePreset = (pkg.featureId == "neural_gi_sponza")
                             ? ScenePreset::SponzaAtrium_MultiLight
                             : ScenePreset::CornellBox_GI;

    device.WaitIdle();
    std::unordered_map<std::string, std::vector<float>> tensors;
    bool loadedNamed = !pkg.mnrwPath.empty() && NeuralWeightBank::LoadNamedMnrwTensors(pkg.mnrwPath, tensors);

    auto uploadMlpFromMap = [&]() -> bool {
        const char* names[8] = {"W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"};
        const size_t sizes[8] = {2048, 64, 4096, 64, 4096, 64, 192, 3};
        std::vector<float> flat;
        flat.reserve(kWeightFloats);
        for (int i = 0; i < 8; ++i) {
            auto it = tensors.find(names[i]);
            if (it == tensors.end() || it->second.size() != sizes[i]) return false;
            flat.insert(flat.end(), it->second.begin(), it->second.end());
        }
        UploadMlpWeightsBoth(device, flat);
        return true;
    };

    if (loadedNamed && uploadMlpFromMap()) {
        const char* triNames[3] = {"tri_xy", "tri_xz", "tri_yz"};
        std::vector<float> zeroPlane(kSinglePlaneFloats, 0.0f);
        for (int p = 0; p < 3; ++p) {
            auto it = tensors.find(triNames[p]);
            if (it != tensors.end() && it->second.size() == kSinglePlaneFloats) {
                device.GetUploadUtils().UploadTexture2DRGBA16F(mTriPlanes[p], it->second.data());
            } else {
                device.GetUploadUtils().UploadTexture2DRGBA16F(mTriPlanes[p], zeroPlane.data());
            }
        }

        mHasUv2Lightmap = false;
        for (auto& c : mCachedLmFloats) c.clear();
        auto it0 = tensors.find("lm0");
        auto it1 = tensors.find("lm1");
        auto it2 = tensors.find("lm2");
        if (it0 != tensors.end() && it1 != tensors.end() && it2 != tensors.end() &&
            it0->second.size() == it1->second.size() && it0->second.size() == it2->second.size() &&
            it0->second.size() >= 64 && (it0->second.size() % 4 == 0)) {
            uint32_t pixels = static_cast<uint32_t>(it0->second.size() / 4);
            uint32_t res = static_cast<uint32_t>(std::round(std::sqrt(static_cast<double>(pixels))));
            if (res >= 4 && res * res == pixels) {
                mCachedLmFloats[0] = std::move(it0->second);
                mCachedLmFloats[1] = std::move(it1->second);
                mCachedLmFloats[2] = std::move(it2->second);
                mHasUv2Lightmap = true;
                UploadCachedLightmapPlanes(device, res);
            }
        }

        if (mHasUv2Lightmap) {
            MNR_LOG_INFO("Loaded Neural GI UV2 Lightmap (3x%ux%u %s = %.1f KB) + 3D Probe (3x%ux%u) + MLP (%u floats, 21.2 KB FP16) from %s",
                         mLightmapRes, mLightmapRes,
                         mUseInt8Lightmap ? "INT8" : "FP16",
                         GetLightmapVramKb(),
                         kTriPlaneRes, kTriPlaneRes, kWeightFloats, pkg.mnrwPath.c_str());
        } else {
            MNR_LOG_INFO("Loaded Neural GI Tri-Planes (3x%ux%u FP16 = 96 KB) + MLP (%u floats) from %s",
                         kTriPlaneRes, kTriPlaneRes, kWeightFloats, pkg.mnrwPath.c_str());
        }
    } else {
        mHasUv2Lightmap = false;
        for (auto& c : mCachedLmFloats) c.clear();
        MNR_LOG_WARN("Trained GI .mnrw not found at %s -> using analytic bootstrap GI weights", pkg.mnrwPath.c_str());
        std::vector<float> zeroPlane(kSinglePlaneFloats, 0.0f);
        for (int p = 0; p < 3; ++p) {
            device.GetUploadUtils().UploadTexture2DRGBA16F(mTriPlanes[p], zeroPlane.data());
        }
        UploadFallbackBootstrapWeights(device, mActiveScenePreset);
    }
}

void NeuralGiPass::UploadFallbackBootstrapWeights(rhi::IRhiDevice& device, ScenePreset preset) {
    std::vector<float> w(kWeightFloats, 0.0f);
    const uint32_t OFF_B1 = 2048u;
    const uint32_t OFF_W4 = 10432u;
    const uint32_t OFF_B4 = 10624u;
    if (preset == ScenePreset::CornellBox_GI) {
        w[0 * 32 + 3] = -1.0f; w[OFF_B1 + 0] = 0.25f;
        w[1 * 32 + 3] =  1.0f; w[OFF_B1 + 1] = 0.25f;
        w[OFF_W4 + 0 * 64 + 0] = 0.22f; w[OFF_W4 + 1 * 64 + 0] = 0.04f; w[OFF_W4 + 2 * 64 + 0] = 0.03f;
        w[OFF_W4 + 0 * 64 + 1] = 0.03f; w[OFF_W4 + 1 * 64 + 1] = 0.18f; w[OFF_W4 + 2 * 64 + 1] = 0.05f;
        w[OFF_B4 + 0] = 0.08f; w[OFF_B4 + 1] = 0.08f; w[OFF_B4 + 2] = 0.08f;
    } else {
        w[OFF_B4 + 0] = 0.16f; w[OFF_B4 + 1] = 0.14f; w[OFF_B4 + 2] = 0.12f;
    }
    UploadMlpWeightsBoth(device, w);
}

NeuralGiPass::GiParamsUbo NeuralGiPass::BuildGiParamsUbo(const FrameContext& fc, rhi::Extent2D gridExtent,
                                                         const glm::mat4& reprojVp) const {
    const ScenePreset preset = fc.scene ? fc.scene->GetPreset() : ScenePreset::CornellBox_GI;
    glm::vec3 center{}, halfExt{};
    GetSceneBounds(preset, center, halfExt);

    const glm::mat4 vp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    GiParamsUbo ubo{};
    ubo.invViewProj = glm::inverse(vp);
    ubo.reprojViewProj = reprojVp;
    ubo.sceneCenter = glm::vec4(center, fc.settings ? fc.settings->giIntensity : 1.0f);
    ubo.sceneInvHalfExtent = glm::vec4(1.0f / halfExt.x, 1.0f / halfExt.y, 1.0f / halfExt.z,
                                       (fc.settings && fc.settings->giAsyncPipelined) ? 1.0f : 0.0f);
    ubo.gridAndRenderSize = glm::vec4(
        static_cast<float>(gridExtent.width), static_cast<float>(gridExtent.height),
        static_cast<float>(fc.targets->renderExtent.width), static_cast<float>(fc.targets->renderExtent.height));
    if (preset == ScenePreset::SponzaAtrium_MultiLight) {
        ubo.todSunDirSkyR = glm::vec4(fc.targets->lightDir, fc.targets->skyRadiance.r);
        ubo.todSunRadSkyB = glm::vec4(fc.targets->sunRadiance / 3.5f, fc.targets->skyRadiance.b);
    } else {
        ubo.todSunDirSkyR = glm::vec4(0.0f, 1.0f, 0.0f, 0.035f);
        ubo.todSunRadSkyB = glm::vec4(0.0f, 0.0f, 0.0f, 0.065f);
    }
    ubo.uv2Params = glm::vec4(mHasUv2Lightmap ? 1.0f : 0.0f,
                              static_cast<float>(mLightmapRes),
                              static_cast<float>(mInTensorFormatCode),
                              static_cast<float>(mOutTensorFormatCode));
    for (int p = 0; p < 3; ++p) {
        ubo.lmScale[p] = mLmScale[p];
        ubo.lmBias[p] = mLmBias[p];
    }
    const float resW = static_cast<float>(std::max(1u, mResolveExtent.width));
    const float resH = static_cast<float>(std::max(1u, mResolveExtent.height));
    ubo.resolveSizeAndInv = glm::vec4(resW, resH, 1.0f / resW, 1.0f / resH);
    return ubo;
}

void NeuralGiPass::RecordGpuPack(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& /*inputTensor*/, rhi::Extent2D gridExtent) {
    const glm::mat4 vp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    const GiParamsUbo ubo = BuildGiParamsUbo(fc, gridExtent, vp);
    fc.device->UpdateBuffer(mParamsUbos[slotIdx], &ubo, sizeof(ubo));

    fc.cmd->BindComputePipeline(mPackPipeline);
    fc.cmd->BindGroup(0, mPackGroups[slotIdx]);
    fc.cmd->Dispatch((gridExtent.width + 7) / 8, (gridExtent.height + 7) / 8, 1);
}

void NeuralGiPass::RecordGpuFallbackInfer(FrameContext& fc, uint32_t slotIdx,
                                          const NeuralTensorBuffer& /*inputTensor*/,
                                          const NeuralTensorBuffer& /*outputTensor*/,
                                          rhi::Extent2D gridExtent) {
    const bool useFp16 = mFallbackPipelineFp16.IsValid() && (!fc.settings || fc.settings->useFp16Hint);
    mStats.usingFp16Compute = useFp16;
    fc.cmd->BindComputePipeline(useFp16 ? mFallbackPipelineFp16 : mFallbackPipeline);
    fc.cmd->BindGroup(0, useFp16 ? mFallbackGroupsFp16[slotIdx] : mFallbackGroups[slotIdx]);
    fc.cmd->Dispatch((gridExtent.width + 7) / 8, (gridExtent.height + 7) / 8, 1);
}

void NeuralGiPass::RecordGpuApply(FrameContext& fc, uint32_t slotIdx,
                                  const NeuralTensorBuffer& /*outputTensor*/,
                                  rhi::Extent2D gridExtent,
                                  const glm::mat4& tensorViewProj) {
    auto& targets = *fc.targets;
    const GiParamsUbo ubo = BuildGiParamsUbo(fc, gridExtent, tensorViewProj);
    fc.device->UpdateBuffer(mApplyUbos[slotIdx], &ubo, sizeof(ubo));

    // Stage 3.0: Pack coarse NCHW SSBOs -> 3 L2-resident 2D RGBA16F textures
    fc.cmd->TransitionTexture(mGridTexRgb, rhi::ResourceState::StorageReadWrite);
    fc.cmd->TransitionTexture(mGridTexPos, rhi::ResourceState::StorageReadWrite);
    fc.cmd->TransitionTexture(mGridTexNorm, rhi::ResourceState::StorageReadWrite);

    fc.cmd->BindComputePipeline(mGridToTexPipeline);
    fc.cmd->BindGroup(0, mGridToTexGroups[slotIdx]);
    fc.cmd->Dispatch((gridExtent.width + 7) / 8, (gridExtent.height + 7) / 8, 1);

    fc.cmd->TransitionTexture(mGridTexRgb, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(mGridTexPos, rhi::ResourceState::ShaderRead);
    fc.cmd->TransitionTexture(mGridTexNorm, rhi::ResourceState::ShaderRead);

    // Reset indirect dispatch header: {dispatchX=0, dispatchY=1, dispatchZ=1, itemCount=0}
    rhi::BufferHandle queueBuf = mInfillQueueBufs[slotIdx];
    const uint32_t initHeader[4] = {0u, 1u, 1u, 0u};
    fc.cmd->UpdateBufferInline(queueBuf, 0, sizeof(initHeader), initHeader);
    fc.cmd->BufferBarrier(queueBuf, rhi::BufferBarrierKind::TransferWriteToComputeAndIndirect);

    // Stage 3.1: Capped-resolution (<= 960x540) 2x2 L2 bilateral resolve + 4x4 coplanar infill queue
    fc.cmd->TransitionTexture(mResolveGi, rhi::ResourceState::StorageReadWrite);
    fc.cmd->TransitionTexture(mResolveNorm, rhi::ResourceState::StorageReadWrite);

    fc.cmd->BindComputePipeline(mApplyPipeline);
    fc.cmd->BindGroup(0, mApplyGroups[slotIdx]);
    fc.cmd->Dispatch((mResolveExtent.width + 7) / 8, (mResolveExtent.height + 7) / 8, 1);

    // Barrier between Stage 3.1 and Stage 3.2 (indirect sparse MLP infill)
    fc.cmd->BufferBarrier(queueBuf, rhi::BufferBarrierKind::ComputeWriteToIndirectRead);
    fc.cmd->TransitionTexture(mResolveGi, rhi::ResourceState::StorageReadWrite);

    // Stage 3.2: Sparse GPU-driven indirect dispatch at capped resolveExtent
    const bool useFp16 = mInfillPipelineFp16.IsValid() && (!fc.settings || fc.settings->useFp16Hint);
    fc.cmd->BindComputePipeline(useFp16 ? mInfillPipelineFp16 : mInfillPipeline);
    fc.cmd->BindGroup(0, useFp16 ? mInfillGroupsFp16[slotIdx] : mInfillGroups[slotIdx]);
    fc.cmd->DispatchIndirect(queueBuf, 0);

    const rhi::TextureHandle indirectGiTex = fc.blackboard ? fc.blackboard->GetTexture("IndirectGI") : targets.indirectGi;
    if (!indirectGiTex.IsValid()) {
        return fc.Fail("NeuralGiPass: missing transient IndirectGI texture");
    }
    const uint32_t fi = fc.frameIndex % kMaxFramesInFlight;
    if (mBoundIndirectGi[fi][slotIdx] != indirectGiTex) {
        fc.device->UpdateBindGroup(mUpsampleGroups[fi][slotIdx], {
            rhi::BindGroupEntry::StorageTex(8, indirectGiTex),
        });
        mBoundIndirectGi[fi][slotIdx] = indirectGiTex;
    }

    // Stage 3.3: Ultra-light Lightmass-style depth/normal-aware full-res GI apply (single batched barrier)
    const rhi::TextureBarrierDesc preUpsampleBarriers[4] = {
        {mResolveGi, rhi::ResourceState::ShaderRead},
        {mResolveNorm, rhi::ResourceState::ShaderRead},
        {targets.sceneColor, rhi::ResourceState::StorageReadWrite},
        {indirectGiTex, rhi::ResourceState::StorageReadWrite},
    };
    fc.cmd->TransitionBatch(preUpsampleBarriers, 4);

    fc.cmd->BindComputePipeline(mUpsamplePipeline);
    fc.cmd->BindGroup(0, mUpsampleGroups[fi][slotIdx]);
    fc.cmd->Dispatch((targets.renderExtent.width + 7) / 8, (targets.renderExtent.height + 7) / 8, 1);

    const rhi::TextureBarrierDesc postUpsampleBarriers[2] = {
        {targets.sceneColor, rhi::ResourceState::ShaderRead},
        {indirectGiTex, rhi::ResourceState::ShaderRead},
    };
    fc.cmd->TransitionBatch(postUpsampleBarriers, 2);
}

void NeuralGiPass::OnFeatureDestroy(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mPackPipeline);
    device.DestroyPipeline(mFallbackPipeline);
    device.DestroyPipeline(mFallbackPipelineFp16);
    device.DestroyPipeline(mGridToTexPipeline);
    device.DestroyPipeline(mApplyPipeline);
    device.DestroyPipeline(mInfillPipeline);
    device.DestroyPipeline(mInfillPipelineFp16);
    device.DestroyPipeline(mUpsamplePipeline);

    for (auto& g : mPackGroups) device.DestroyBindGroup(g);
    for (auto& g : mFallbackGroups) device.DestroyBindGroup(g);
    for (auto& g : mFallbackGroupsFp16) device.DestroyBindGroup(g);
    for (auto& g : mGridToTexGroups) device.DestroyBindGroup(g);
    for (auto& g : mApplyGroups) device.DestroyBindGroup(g);
    for (auto& g : mInfillGroups) device.DestroyBindGroup(g);
    for (auto& g : mInfillGroupsFp16) device.DestroyBindGroup(g);
    for (uint32_t fi = 0; fi < kMaxFramesInFlight; ++fi) {
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            device.DestroyBindGroup(mUpsampleGroups[fi][s]);
            mBoundIndirectGi[fi][s] = {};
        }
    }

    device.DestroyBindGroupLayout(mPackLayout);
    device.DestroyBindGroupLayout(mFallbackLayout);
    device.DestroyBindGroupLayout(mGridToTexLayout);
    device.DestroyBindGroupLayout(mApplyLayout);
    device.DestroyBindGroupLayout(mInfillLayout);
    device.DestroyBindGroupLayout(mUpsampleLayout);

    for (auto& u : mParamsUbos) device.DestroyBuffer(u);
    for (auto& u : mApplyUbos) device.DestroyBuffer(u);
    device.DestroyBuffer(mFallbackWeightsBuf);
    device.DestroyBuffer(mFallbackWeightsFp16Buf);
    for (auto& q : mInfillQueueBufs) device.DestroyBuffer(q);
    mInfillQueueMaxItems = 0;

    device.DestroyTexture(mGridTexRgb);
    device.DestroyTexture(mGridTexPos);
    device.DestroyTexture(mGridTexNorm);
    device.DestroyTexture(mResolveGi);
    device.DestroyTexture(mResolveNorm);

    for (auto& tp : mTriPlanes) device.DestroyTexture(tp);
    for (auto& lm : mLightmapPlanes) device.DestroyTexture(lm);
    for (auto& c : mCachedLmFloats) { c.clear(); c.shrink_to_fit(); }
    mLightmapRes = 0;
    mHasUv2Lightmap = false;
}

} // namespace mnr
