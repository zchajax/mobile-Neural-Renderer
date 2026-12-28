#include "passes/NeuralGiPass.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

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

VkExtent2D NeuralGiPass::ComputeGridExtent(const RenderTargets& targets) const {
    // Mobile-scalable GI tensor grid:
    //   Mode 0 (High):   max 320w, 1/2 render res (default Desktop / Ultra)
    //   Mode 1 (Medium): max 224w, 1/3 render res (~50% fewer MLP pixels on mobile!)
    //   Mode 2 (Low):    max 160w, 1/4 render res (~75% fewer MLP pixels, thermal-sustained!)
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

VkExtent2D NeuralGiPass::ComputeResolveExtent(VkExtent2D renderExtent) const {
    const uint32_t rw = std::max(1u, renderExtent.width);
    const uint32_t rh = std::max(1u, renderExtent.height);
    // Cap GI Bilateral Resolve + 4x4 Coplanar Infill to ~540p (<= 960x540) so diffuse GI resolve cost
    // stays CONSTANT regardless of Render Scale (0.50x / 0.67x / 1.00x / 4K), matching UE5 Lumen / Lightmass!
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

void NeuralGiPass::RecreateGridTextures(VulkanContext& ctx, VkExtent2D gridExtent) {
    const uint32_t gw = std::max(1u, gridExtent.width);
    const uint32_t gh = std::max(1u, gridExtent.height);
    if (mGridTexRgb.IsValid() && mGridTexRgb.extent.width == gw && mGridTexRgb.extent.height == gh) {
        return;
    }
    rhi::DestroyImage(ctx, mGridTexRgb);
    rhi::DestroyImage(ctx, mGridTexPos);
    rhi::DestroyImage(ctx, mGridTexNorm);

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    mGridTexRgb = rhi::CreateImage2D(ctx, gw, gh, VK_FORMAT_R16G16B16A16_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, "GiGridRgbTod");
    mGridTexPos = rhi::CreateImage2D(ctx, gw, gh, VK_FORMAT_R16G16B16A16_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, "GiGridPos");
    mGridTexNorm = rhi::CreateImage2D(ctx, gw, gh, VK_FORMAT_R16G16B16A16_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, "GiGridNorm");
}

void NeuralGiPass::RecreateResolveTargets(VulkanContext& ctx, VkExtent2D renderExtent) {
    const VkExtent2D nextRes = ComputeResolveExtent(renderExtent);
    if (mResolveGi.IsValid() &&
        mResolveExtent.width == nextRes.width &&
        mResolveExtent.height == nextRes.height) {
        return;
    }
    mResolveExtent = nextRes;
    rhi::DestroyImage(ctx, mResolveGi);
    rhi::DestroyImage(ctx, mResolveNorm);

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    mResolveGi = rhi::CreateImage2D(ctx, nextRes.width, nextRes.height, VK_FORMAT_R16G16B16A16_SFLOAT,
                                    usage, VK_IMAGE_ASPECT_COLOR_BIT, "GiResolveIrradianceDepth");
    mResolveNorm = rhi::CreateImage2D(ctx, nextRes.width, nextRes.height, VK_FORMAT_R8G8B8A8_UNORM,
                                      usage, VK_IMAGE_ASPECT_COLOR_BIT, "GiResolveNormal");
}

void NeuralGiPass::RecreateInfillQueueBuffer(VulkanContext& ctx, VkExtent2D resolveExtent) {
    const VkDeviceSize maxItems = static_cast<VkDeviceSize>(std::max(1u, resolveExtent.width)) *
                                  static_cast<VkDeviceSize>(std::max(1u, resolveExtent.height));
    if (mInfillQueueBufs[0].IsValid() && mInfillQueueMaxItems == maxItems) {
        return;
    }
    mInfillQueueMaxItems = maxItems;
    // 16-byte VkDispatchIndirectCommand + itemCount header, followed by uvec2 (repRpx, 4x4 coplanar bitmask) items
    const VkDeviceSize totalBytes = 16 + maxItems * sizeof(uint32_t) * 2;
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        rhi::DestroyBuffer(ctx, mInfillQueueBufs[s]);
        mInfillQueueBufs[s] = rhi::CreateBuffer(
            ctx, totalBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_GPU_ONLY, false, "GiInfillIndirectQueue");
    }
}

void NeuralGiPass::RecreateLightmapPlanes(VulkanContext& ctx, uint32_t res, bool useInt8, bool clearToZero) {
    res = std::max(4u, res);
    if (mLightmapPlanes[0].IsValid() &&
        mLightmapPlanes[0].extent.width == res &&
        mLightmapPlanes[0].extent.height == res &&
        mLightmapIsInt8Format == useInt8) {
        mLightmapRes = res;
        return;
    }
    const char* lmNames[3] = {"GiUv2Lightmap_0", "GiUv2Lightmap_1", "GiUv2Lightmap_2"};
    const VkFormat fmt = useInt8 ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R16G16B16A16_SFLOAT;
    for (int p = 0; p < 3; ++p) {
        rhi::DestroyImage(ctx, mLightmapPlanes[p]);
        mLightmapPlanes[p] = rhi::CreateImage2D(ctx, res, res, fmt,
                                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                                VK_IMAGE_ASPECT_COLOR_BIT, lmNames[p]);
        if (clearToZero) {
            if (useInt8) {
                std::vector<uint8_t> zeros(static_cast<size_t>(res) * res * 4, 0u);
                rhi::UploadImage2DRGBA8(ctx, mLightmapPlanes[p], zeros.data());
            } else {
                std::vector<float> zeros(static_cast<size_t>(res) * res * 4, 0.0f);
                rhi::UploadImage2DRGBA16F(ctx, mLightmapPlanes[p], zeros.data());
            }
        }
    }
    mLightmapRes = res;
    mLightmapIsInt8Format = useInt8;
}

void NeuralGiPass::UploadCachedLightmapPlanes(VulkanContext& ctx, uint32_t res) {
    if (!mHasUv2Lightmap || res < 4 || mCachedLmFloats[0].size() != static_cast<size_t>(res) * res * 4) return;
    const size_t pixels = static_cast<size_t>(res) * res;
    // Skip zero-upload since we immediately populate all 3 images below (saves 3 ImmediateSubmits!)
    RecreateLightmapPlanes(ctx, res, mUseInt8Lightmap, false);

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
            rhi::UploadImage2DRGBA8(ctx, mLightmapPlanes[p], qBytes.data());
        }
    } else {
        for (int p = 0; p < 3; ++p) {
            mLmScale[p] = glm::vec4(1.0f);
            mLmBias[p] = glm::vec4(0.0f);
            rhi::UploadImage2DRGBA16F(ctx, mLightmapPlanes[p], mCachedLmFloats[p].data());
        }
    }
    UpdateLightmapDescriptors(ctx);
}

void NeuralGiPass::SetUseInt8Lightmap(VulkanContext& ctx, bool useInt8) {
    if (mUseInt8Lightmap == useInt8) return;
    mUseInt8Lightmap = useInt8;
    if (mHasUv2Lightmap && !mCachedLmFloats[0].empty()) {
        ctx.WaitIdle();
        UploadCachedLightmapPlanes(ctx, mLightmapRes);
        MNR_LOG_INFO("Switched UV2 Lightmap precision -> %s (3x%ux%u = %.1f KB VRAM)",
                     mUseInt8Lightmap ? "INT8 RGBA8_UNORM" : "FP16 RGBA16F",
                     mLightmapRes, mLightmapRes, GetLightmapVramKb());
    }
}

void NeuralGiPass::UploadMlpWeightsBoth(VulkanContext& ctx, const std::vector<float>& flatWeights) {
    if (flatWeights.size() < kWeightFloats) return;
    rhi::UpdateBuffer(ctx, mFallbackWeightsBuf, flatWeights.data(), kWeightFloats * sizeof(float));

    // Pack weights into 21.2 KB of uvec2 (4x FP16 per uvec2 -> 100% resident in mobile 32 KB L1 cache!)
    std::vector<uint32_t> packed(kWeightVec4Count * 2u, 0u);
    auto getW = [&](uint32_t idx) -> float { return (idx < kWeightFloats) ? flatWeights[idx] : 0.0f; };
    for (uint32_t g = 0; g < kWeightVec4Count; ++g) {
        uint32_t base = g * 4u;
        packed[g * 2u + 0u] = glm::packHalf2x16(glm::vec2(getW(base + 0u), getW(base + 1u)));
        packed[g * 2u + 1u] = glm::packHalf2x16(glm::vec2(getW(base + 2u), getW(base + 3u)));
    }
    rhi::UpdateBuffer(ctx, mFallbackWeightsFp16Buf, packed.data(), packed.size() * sizeof(uint32_t));
}

void NeuralGiPass::UpdateLightmapDescriptors(VulkanContext& ctx) {
    if (mLinearSampler == VK_NULL_HANDLE || !mLightmapPlanes[0].IsValid()) return;
    VkDevice dev = ctx.GetDevice();
    VkDescriptorImageInfo lmInfos[3] = {
        {mLinearSampler, mLightmapPlanes[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {mLinearSampler, mLightmapPlanes[1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {mLinearSampler, mLightmapPlanes[2].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
    };
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        VkWriteDescriptorSet w[6]{};
        // Pack: Lm0(8), Lm1(9), Lm2(10)
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[0], nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[1], nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[2], nullptr, nullptr};
        // Infill: Lm0(7), Lm1(8), Lm2(9)
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[0], nullptr, nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[1], nullptr, nullptr};
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[2], nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 6, w, 0, nullptr);
    }
}

void NeuralGiPass::OnFeatureInitialize(VulkanContext& ctx, const RenderTargets& targets) {
    VkDevice dev = ctx.GetDevice();
    mLinearSampler = targets.linearSampler;

    // 1. Pack layout (1 UBO, 9 Samplers, 1 SSBO):
    //    UBO(0), Depth(1), NormalRough(2), InTensorSSBO(3), TriXY(4), TriXZ(5), TriYZ(6),
    //    MotionUv2(7), Lm0(8), Lm1(9), Lm2(10)
    {
        VkDescriptorSetLayoutBinding b[11]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[9] = {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[10] = {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 11, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mPackDescLayout));
    }

    // 2. Fallback MLP layout (1 UBO, 4 SSBOs):
    //    UBO(0), InTensorSSBO(1), WeightsFp32SSBO(2), OutTensorSSBO(3), WeightsFp16SSBO(4)
    {
        VkDescriptorSetLayoutBinding b[5]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mFallbackDescLayout));
    }

    // 3.0 GridToTex layout (1 UBO, 2 SSBOs, 3 Storage Images -> Vulkan 1.1 compliant!):
    //     UBO(0), InTensorSSBO(1), OutTensorSSBO(2), GridRgb(3), GridPos(4), GridNorm(5)
    {
        VkDescriptorSetLayoutBinding b[6]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mGridToTexDescLayout));
    }

    // 3.1 Capped-Resolution Bilateral Resolve layout (1 UBO, 5 Samplers, 1 SSBO, 2 Storage Images):
    //     UBO(0), Depth(1), NormalRough(2), GridRgb(3), GridPos(4), GridNorm(5),
    //     ResolveGiW(6), ResolveNormW(7), InfillQueueSSBO(8)
    {
        VkDescriptorSetLayoutBinding b[9]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 9, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mApplyDescLayout));
    }

    // 3.2 Sparse Indirect Infill MLP layout (1 UBO, 9 Samplers, 3 SSBOs, 1 Storage Image -> Vulkan 1.1 compliant!):
    //     UBO(0), Depth(1), NormalRough(2), MotionUv2(3), TriXY(4), TriXZ(5), TriYZ(6),
    //     Lm0(7), Lm1(8), Lm2(9), WeightsFp32(10), WeightsFp16(11), InfillQueue(12), ResolveGiRW(13)
    {
        VkDescriptorSetLayoutBinding b[14]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[9] = {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[10] = {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[11] = {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[12] = {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[13] = {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 14, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mInfillDescLayout));
    }

    // 3.3 Ultra-Light Full-Res Upsample Apply layout (1 UBO, 6 Samplers, 0 SSBOs, 2 Storage Images):
    //     UBO(0), Depth(1), NormalRough(2), Albedo(3), AoBuffer(4), ResolveGi(5), ResolveNorm(6),
    //     SceneColorRW(7), IndirectGiW(8)
    {
        VkDescriptorSetLayoutBinding b[9]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 9, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mUpsampleDescLayout));
    }

    // Shared descriptor pool for 3 slots x 6 stages (29 samplers/slot, 11 SSBOs/slot, 8 storage images/slot)
    VkDescriptorPoolSize poolSizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSlotCount * 6},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlotCount * 32},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSlotCount * 12},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlotCount * 8}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kSlotCount * 6;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = poolSizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &mDescPool));

    auto allocSlots = [&](VkDescriptorSetLayout layout, std::array<VkDescriptorSet, kSlotCount>& outSets) {
        std::array<VkDescriptorSetLayout, kSlotCount> layouts;
        layouts.fill(layout);
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, kSlotCount, layouts.data()};
        MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &ai, outSets.data()));
    };
    allocSlots(mPackDescLayout, mPackSets);
    allocSlots(mFallbackDescLayout, mFallbackSets);
    allocSlots(mGridToTexDescLayout, mGridToTexSets);
    allocSlots(mApplyDescLayout, mApplySets);
    allocSlots(mInfillDescLayout, mInfillSets);
    allocSlots(mUpsampleDescLayout, mUpsampleSets);

    for (uint32_t s = 0; s < kSlotCount; ++s) {
        mParamsUbos[s] = rhi::CreateBuffer(ctx, sizeof(GiParamsUbo),
                                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                           VMA_MEMORY_USAGE_CPU_TO_GPU, true, "GiPackUBO");
        mApplyUbos[s] = rhi::CreateBuffer(ctx, sizeof(GiParamsUbo),
                                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                          VMA_MEMORY_USAGE_CPU_TO_GPU, true, "GiApplyUBO");
    }
    mFallbackWeightsBuf = rhi::CreateBuffer(ctx, kWeightFloats * sizeof(float),
                                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                            VMA_MEMORY_USAGE_CPU_TO_GPU, true, "GiFallbackWeightsFp32");
    mFallbackWeightsFp16Buf = rhi::CreateBuffer(ctx, kWeightVec4Count * 2u * sizeof(uint32_t),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                VMA_MEMORY_USAGE_CPU_TO_GPU, true, "GiFallbackWeightsFp16");

    RecreateGridTextures(ctx, mGridExtent);
    RecreateResolveTargets(ctx, targets.renderExtent);
    RecreateInfillQueueBuffer(ctx, mResolveExtent);

    const char* planeNames[3] = {"GiTriPlane_XY", "GiTriPlane_XZ", "GiTriPlane_YZ"};
    std::vector<float> zeroPlane(kSinglePlaneFloats, 0.0f);
    for (int p = 0; p < 3; ++p) {
        mTriPlanes[p] = rhi::CreateImage2D(ctx, kTriPlaneRes, kTriPlaneRes, VK_FORMAT_R16G16B16A16_SFLOAT,
                                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                           VK_IMAGE_ASPECT_COLOR_BIT, planeNames[p]);
        rhi::UploadImage2DRGBA16F(ctx, mTriPlanes[p], zeroPlane.data());
    }
    RecreateLightmapPlanes(ctx, 4, mUseInt8Lightmap);

    UploadFallbackBootstrapWeights(ctx, ScenePreset::CornellBox_GI);

    // Pipelines (0 push constants -> 100% mobile Vulkan 1.1 compliant)
    mPackPipeLayout = rhi::CreatePipelineLayout(ctx, {mPackDescLayout}, {});
    mFallbackPipeLayout = rhi::CreatePipelineLayout(ctx, {mFallbackDescLayout}, {});
    mGridToTexPipeLayout = rhi::CreatePipelineLayout(ctx, {mGridToTexDescLayout}, {});
    mApplyPipeLayout = rhi::CreatePipelineLayout(ctx, {mApplyDescLayout}, {});
    mInfillPipeLayout = rhi::CreatePipelineLayout(ctx, {mInfillDescLayout}, {});
    mUpsamplePipeLayout = rhi::CreatePipelineLayout(ctx, {mUpsampleDescLayout}, {});

    mPackPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_pack.comp.spv", mPackPipeLayout);
    mFallbackPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_fallback_mlp.comp.spv", mFallbackPipeLayout);
    mGridToTexPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_grid_to_tex.comp.spv", mGridToTexPipeLayout);
    mApplyPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_apply_bilateral.comp.spv", mApplyPipeLayout);
    mInfillPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_infill_mlp.comp.spv", mInfillPipeLayout);
    mUpsamplePipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_upsample_apply.comp.spv", mUpsamplePipeLayout);

    if (ctx.GetCaps().supportsFloat16) {
        mFallbackPipelineFp16 = rhi::CreateComputePipeline(ctx, "shaders/gi_fallback_mlp_fp16.comp.spv", mFallbackPipeLayout);
        mInfillPipelineFp16 = rhi::CreateComputePipeline(ctx, "shaders/gi_infill_mlp_fp16.comp.spv", mInfillPipeLayout);
        MNR_LOG_INFO("NeuralGiPass enabled native FP16 (f16vec4) compute pipelines for Fallback & Sparse Infill.");
    }

    UpdateStaticDescriptors(ctx, targets);
}

void NeuralGiPass::OnFeatureResize(VulkanContext& ctx, const RenderTargets& targets) {
    RecreateGridTextures(ctx, mGridExtent);
    RecreateResolveTargets(ctx, targets.renderExtent);
    RecreateInfillQueueBuffer(ctx, mResolveExtent);
    UpdateStaticDescriptors(ctx, targets);
}

void NeuralGiPass::OnTensorSlotsAllocated(VulkanContext& ctx,
                                          const std::array<NeuralTensorBuffer, kSlotCount>& inSlots,
                                          const std::array<NeuralTensorBuffer, kSlotCount>& outSlots) {
    mInTensorFormatCode = inSlots[0].desc.ShaderFormatCode();
    mOutTensorFormatCode = outSlots[0].desc.ShaderFormatCode();
    VkDevice dev = ctx.GetDevice();
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        VkDescriptorBufferInfo biPackUbo{mParamsUbos[s].handle, 0, sizeof(GiParamsUbo)};
        VkDescriptorBufferInfo biApplyUbo{mApplyUbos[s].handle, 0, sizeof(GiParamsUbo)};
        VkDescriptorBufferInfo biIn{inSlots[s].gpuBuffer.handle, 0, inSlots[s].gpuBuffer.size};
        VkDescriptorBufferInfo biOut{outSlots[s].gpuBuffer.handle, 0, outSlots[s].gpuBuffer.size};
        VkDescriptorBufferInfo biW{mFallbackWeightsBuf.handle, 0, mFallbackWeightsBuf.size};
        VkDescriptorBufferInfo biW16{mFallbackWeightsFp16Buf.handle, 0, mFallbackWeightsFp16Buf.size};

        VkWriteDescriptorSet writes[15]{};
        // Pack: UBO(0), In(3)
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biPackUbo, nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        // Fallback: UBO(0), In(1), WeightsFp32(2), Out(3), WeightsFp16(4)
        writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biPackUbo, nullptr};
        writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW, nullptr};
        writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biOut, nullptr};
        writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW16, nullptr};
        // GridToTex: ApplyUBO(0), In(1), Out(2)
        writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGridToTexSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};
        writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGridToTexSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        writes[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGridToTexSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biOut, nullptr};
        // ApplyResolve: ApplyUBO(0)
        writes[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};
        // Infill: ApplyUBO(0), WeightsFp32(10), WeightsFp16(11)
        writes[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};
        writes[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW, nullptr};
        writes[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW16, nullptr};
        // UpsampleApply: ApplyUBO(0)
        writes[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};

        vkUpdateDescriptorSets(dev, 15, writes, 0, nullptr);
    }
}

void NeuralGiPass::UpdateStaticDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    VkDevice dev = ctx.GetDevice();
    mLinearSampler = targets.linearSampler;

    VkDescriptorImageInfo depthInfo{targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo normInfo{targets.nearestSampler, targets.normalRoughness.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo albInfo{targets.nearestSampler, targets.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo mvUv2Info{targets.nearestSampler, targets.motionVectors.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo aoInfo{targets.nearestSampler, targets.aoBuffer.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo triInfos[3] = {
        {targets.linearSampler, mTriPlanes[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {targets.linearSampler, mTriPlanes[1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {targets.linearSampler, mTriPlanes[2].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
    };

    VkDescriptorImageInfo gridRgbStorage{VK_NULL_HANDLE, mGridTexRgb.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo gridPosStorage{VK_NULL_HANDLE, mGridTexPos.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo gridNormStorage{VK_NULL_HANDLE, mGridTexNorm.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo gridRgbSampled{targets.nearestSampler, mGridTexRgb.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo gridPosSampled{targets.nearestSampler, mGridTexPos.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo gridNormSampled{targets.nearestSampler, mGridTexNorm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkDescriptorImageInfo resolveGiStorage{VK_NULL_HANDLE, mResolveGi.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo resolveNormStorage{VK_NULL_HANDLE, mResolveNorm.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo resolveGiSampled{targets.nearestSampler, mResolveGi.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo resolveNormSampled{targets.nearestSampler, mResolveNorm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    VkDescriptorImageInfo sceneColorImg{VK_NULL_HANDLE, targets.sceneColor.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo indirectGiImg{VK_NULL_HANDLE, targets.indirectGi.view, VK_IMAGE_LAYOUT_GENERAL};

    for (uint32_t s = 0; s < kSlotCount; ++s) {
        VkDescriptorBufferInfo biQueue{mInfillQueueBufs[s].handle, 0, mInfillQueueBufs[s].size};
        VkWriteDescriptorSet w[33]{};
        int n = 0;

        // 1. Pack: Depth(1), NormalRough(2), TriXY(4), TriXZ(5), TriYZ(6), MotionUv2(7)
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[0], nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[1], nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[2], nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mvUv2Info, nullptr, nullptr};

        // 3.0 GridToTex: GridRgb(3), GridPos(4), GridNorm(5)
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGridToTexSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &gridRgbStorage, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGridToTexSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &gridPosStorage, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mGridToTexSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &gridNormStorage, nullptr, nullptr};

        // 3.1 ApplyResolve: Depth(1), NormalRough(2), GridRgb(3), GridPos(4), GridNorm(5), ResolveGi(6), ResolveNorm(7), InfillQueue(8)
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gridRgbSampled, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gridPosSampled, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &gridNormSampled, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &resolveGiStorage, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &resolveNormStorage, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biQueue, nullptr};

        // 3.2 Infill: Depth(1), NormalRough(2), MotionUv2(3), TriXY(4), TriXZ(5), TriYZ(6), InfillQueue(12), ResolveGi(13)
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mvUv2Info, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[0], nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[1], nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[2], nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biQueue, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &resolveGiStorage, nullptr, nullptr};

        // 3.3 UpsampleApply: Depth(1), NormalRough(2), Albedo(3), AoBuffer(4), ResolveGi(5), ResolveNorm(6), SceneColor(7), IndirectGi(8)
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &aoInfo, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &resolveGiSampled, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &resolveNormSampled, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sceneColorImg, nullptr, nullptr};
        w[n++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUpsampleSets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indirectGiImg, nullptr, nullptr};

        vkUpdateDescriptorSets(dev, static_cast<uint32_t>(n), w, 0, nullptr);
    }
    UpdateLightmapDescriptors(ctx);
}

void NeuralGiPass::OnFeaturePreFrame(FrameContext& fc) {
    const ScenePreset currScene = fc.scene ? fc.scene->GetPreset() : mActiveScenePreset;
    const bool currTodEnabled = fc.settings ? fc.settings->enableTod : false;
    const float currTodHour = fc.targets ? fc.targets->effectiveTodHour
                                         : (fc.settings ? fc.settings->todHour : 10.2f);
    const bool wantFp16 = (mFallbackPipelineFp16 != VK_NULL_HANDLE) &&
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

    // Discrete lighting version bump on scene switch, TOD toggle, or non-continuous TOD jump (> 0.25 hr,
    // e.g. timeline drag, preset Dawn/Noon/Sunset/Night click, wrap-around 20:00->05:00, or --tod-jump).
    // Smooth continuous TOD advancement (~0.01 hr/frame @ 60 FPS) preserves async slot reuse while
    // per-texel sun+sky todTrust in gi_grid_to_tex.comp guards smaller twilight shifts.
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

void NeuralGiPass::OnFeatureModelReloaded(VulkanContext& ctx, const NeuralModelPackage& pkg) {
    ++mLightingVersion;
    mActiveScenePreset = (pkg.featureId == "neural_gi_sponza")
                             ? ScenePreset::SponzaAtrium_MultiLight
                             : ScenePreset::CornellBox_GI;

    ctx.WaitIdle();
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
        UploadMlpWeightsBoth(ctx, flat);
        return true;
    };

    if (loadedNamed && uploadMlpFromMap()) {
        // 1. Upload 3D Volumetric Tri-Plane Probe (used for dynamic moving objects & fallback)
        const char* triNames[3] = {"tri_xy", "tri_xz", "tri_yz"};
        std::vector<float> zeroPlane(kSinglePlaneFloats, 0.0f);
        for (int p = 0; p < 3; ++p) {
            auto it = tensors.find(triNames[p]);
            if (it != tensors.end() && it->second.size() == kSinglePlaneFloats) {
                rhi::UploadImage2DRGBA16F(ctx, mTriPlanes[p], it->second.data());
            } else {
                rhi::UploadImage2DRGBA16F(ctx, mTriPlanes[p], zeroPlane.data());
            }
        }

        // 2. Upload optional UV2 Lightmap Neural PRT Atlas (lm0/lm1/lm2, FP16 or INT8 RGBA8_UNORM!)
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
                UploadCachedLightmapPlanes(ctx, res);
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
            rhi::UploadImage2DRGBA16F(ctx, mTriPlanes[p], zeroPlane.data());
        }
        UploadFallbackBootstrapWeights(ctx, mActiveScenePreset);
    }
}

void NeuralGiPass::UploadFallbackBootstrapWeights(VulkanContext& ctx, ScenePreset preset) {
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
    UploadMlpWeightsBoth(ctx, w);
}

NeuralGiPass::GiParamsUbo NeuralGiPass::BuildGiParamsUbo(const FrameContext& fc, VkExtent2D gridExtent,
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

void NeuralGiPass::RecordGpuPack(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& /*inputTensor*/, VkExtent2D gridExtent) {
    const glm::mat4 vp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    const GiParamsUbo ubo = BuildGiParamsUbo(fc, gridExtent, vp);
    rhi::UpdateBuffer(*fc.ctx, mParamsUbos[slotIdx], &ubo, sizeof(ubo));

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPackPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPackPipeLayout, 0, 1, &mPackSets[slotIdx], 0, nullptr);
    vkCmdDispatch(fc.cmd, (gridExtent.width + 7) / 8, (gridExtent.height + 7) / 8, 1);
}

void NeuralGiPass::RecordGpuFallbackInfer(FrameContext& fc, uint32_t slotIdx,
                                          const NeuralTensorBuffer& /*inputTensor*/,
                                          const NeuralTensorBuffer& /*outputTensor*/,
                                          VkExtent2D gridExtent) {
    const bool useFp16 = (mFallbackPipelineFp16 != VK_NULL_HANDLE) && (!fc.settings || fc.settings->useFp16Hint);
    mStats.usingFp16Compute = useFp16;
    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, useFp16 ? mFallbackPipelineFp16 : mFallbackPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mFallbackPipeLayout, 0, 1, &mFallbackSets[slotIdx], 0, nullptr);
    vkCmdDispatch(fc.cmd, (gridExtent.width + 7) / 8, (gridExtent.height + 7) / 8, 1);
}

void NeuralGiPass::RecordGpuApply(FrameContext& fc, uint32_t slotIdx,
                                  const NeuralTensorBuffer& /*outputTensor*/,
                                  VkExtent2D gridExtent,
                                  const glm::mat4& tensorViewProj) {
    auto& targets = *fc.targets;
    const GiParamsUbo ubo = BuildGiParamsUbo(fc, gridExtent, tensorViewProj);
    rhi::UpdateBuffer(*fc.ctx, mApplyUbos[slotIdx], &ubo, sizeof(ubo));

    // Stage 3.0: Pack coarse NCHW SSBOs -> 3 L2-resident 2D RGBA16F textures (~540 KB, < 0.08 ms)
    rhi::TransitionImage(fc.cmd, mGridTexRgb, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    rhi::TransitionImage(fc.cmd, mGridTexPos, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    rhi::TransitionImage(fc.cmd, mGridTexNorm, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mGridToTexPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mGridToTexPipeLayout, 0, 1, &mGridToTexSets[slotIdx], 0, nullptr);
    vkCmdDispatch(fc.cmd, (gridExtent.width + 7) / 8, (gridExtent.height + 7) / 8, 1);

    rhi::TransitionImage(fc.cmd, mGridTexRgb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, mGridTexPos, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, mGridTexNorm, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    // Reset this slot's dedicated GPU-driven indirect dispatch header: {dispatchX=0, dispatchY=1, dispatchZ=1, itemCount=0}
    GpuBuffer& queueBuf = mInfillQueueBufs[slotIdx];
    const uint32_t initHeader[4] = {0u, 1u, 1u, 0u};
    vkCmdUpdateBuffer(fc.cmd, queueBuf.handle, 0, sizeof(initHeader), initHeader);

    VkBufferMemoryBarrier initBar{};
    initBar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    initBar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    initBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    initBar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBar.buffer = queueBuf.handle;
    initBar.offset = 0;
    initBar.size = 16;
    vkCmdPipelineBarrier(fc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                         0, 0, nullptr, 1, &initBar, 0, nullptr);

    // Stage 3.1: Capped-resolution (<= 960x540) 2x2 L2 bilateral resolve + 4x4 coplanar infill queue
    rhi::TransitionImage(fc.cmd, mResolveGi, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    rhi::TransitionImage(fc.cmd, mResolveNorm, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mApplyPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mApplyPipeLayout, 0, 1, &mApplySets[slotIdx], 0, nullptr);
    vkCmdDispatch(fc.cmd, (mResolveExtent.width + 7) / 8, (mResolveExtent.height + 7) / 8, 1);

    // Barrier between Stage 3.1 (queue + preliminary resolve GI write) and Stage 3.2 (indirect sparse MLP infill)
    VkBufferMemoryBarrier queueBar{};
    queueBar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    queueBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    queueBar.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    queueBar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    queueBar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    queueBar.buffer = queueBuf.handle;
    queueBar.offset = 0;
    queueBar.size = queueBuf.size;

    VkImageMemoryBarrier resGiBar{};
    resGiBar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    resGiBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    resGiBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    resGiBar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    resGiBar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    resGiBar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    resGiBar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    resGiBar.image = mResolveGi.handle;
    resGiBar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    vkCmdPipelineBarrier(fc.cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &queueBar, 1, &resGiBar);

    // Stage 3.2: Sparse GPU-driven indirect dispatch at capped resolveExtent ONLY for queued coplanar clusters
    const bool useFp16 = (mInfillPipelineFp16 != VK_NULL_HANDLE) && (!fc.settings || fc.settings->useFp16Hint);
    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, useFp16 ? mInfillPipelineFp16 : mInfillPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mInfillPipeLayout, 0, 1, &mInfillSets[slotIdx], 0, nullptr);
    vkCmdDispatchIndirect(fc.cmd, queueBuf.handle, 0);

    // Transition resolved GI & normal textures -> SHADER_READ_ONLY_OPTIMAL for ultra-light full-res apply
    rhi::TransitionImage(fc.cmd, mResolveGi, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    rhi::TransitionImage(fc.cmd, mResolveNorm, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    // Stage 3.3: Ultra-light Lightmass-style depth/normal-aware full-res GI apply (ZERO matrices, ZERO SSBOs!)
    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    rhi::TransitionImage(fc.cmd, targets.indirectGi, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mUpsamplePipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mUpsamplePipeLayout, 0, 1, &mUpsampleSets[slotIdx], 0, nullptr);
    vkCmdDispatch(fc.cmd, (targets.renderExtent.width + 7) / 8, (targets.renderExtent.height + 7) / 8, 1);

    // Restore SHADER_READ_ONLY_OPTIMAL cleanly for IblPass (compute), TranslucentPass, UpscalePass, TAA, CompositePass
    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    rhi::TransitionImage(fc.cmd, targets.indirectGi, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT);
}

void NeuralGiPass::OnFeatureDestroy(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mPackPipeline) { vkDestroyPipeline(dev, mPackPipeline, nullptr); mPackPipeline = VK_NULL_HANDLE; }
    if (mFallbackPipeline) { vkDestroyPipeline(dev, mFallbackPipeline, nullptr); mFallbackPipeline = VK_NULL_HANDLE; }
    if (mFallbackPipelineFp16) { vkDestroyPipeline(dev, mFallbackPipelineFp16, nullptr); mFallbackPipelineFp16 = VK_NULL_HANDLE; }
    if (mGridToTexPipeline) { vkDestroyPipeline(dev, mGridToTexPipeline, nullptr); mGridToTexPipeline = VK_NULL_HANDLE; }
    if (mApplyPipeline) { vkDestroyPipeline(dev, mApplyPipeline, nullptr); mApplyPipeline = VK_NULL_HANDLE; }
    if (mInfillPipeline) { vkDestroyPipeline(dev, mInfillPipeline, nullptr); mInfillPipeline = VK_NULL_HANDLE; }
    if (mInfillPipelineFp16) { vkDestroyPipeline(dev, mInfillPipelineFp16, nullptr); mInfillPipelineFp16 = VK_NULL_HANDLE; }
    if (mUpsamplePipeline) { vkDestroyPipeline(dev, mUpsamplePipeline, nullptr); mUpsamplePipeline = VK_NULL_HANDLE; }

    if (mPackPipeLayout) { vkDestroyPipelineLayout(dev, mPackPipeLayout, nullptr); mPackPipeLayout = VK_NULL_HANDLE; }
    if (mFallbackPipeLayout) { vkDestroyPipelineLayout(dev, mFallbackPipeLayout, nullptr); mFallbackPipeLayout = VK_NULL_HANDLE; }
    if (mGridToTexPipeLayout) { vkDestroyPipelineLayout(dev, mGridToTexPipeLayout, nullptr); mGridToTexPipeLayout = VK_NULL_HANDLE; }
    if (mApplyPipeLayout) { vkDestroyPipelineLayout(dev, mApplyPipeLayout, nullptr); mApplyPipeLayout = VK_NULL_HANDLE; }
    if (mInfillPipeLayout) { vkDestroyPipelineLayout(dev, mInfillPipeLayout, nullptr); mInfillPipeLayout = VK_NULL_HANDLE; }
    if (mUpsamplePipeLayout) { vkDestroyPipelineLayout(dev, mUpsamplePipeLayout, nullptr); mUpsamplePipeLayout = VK_NULL_HANDLE; }

    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mPackDescLayout) { vkDestroyDescriptorSetLayout(dev, mPackDescLayout, nullptr); mPackDescLayout = VK_NULL_HANDLE; }
    if (mFallbackDescLayout) { vkDestroyDescriptorSetLayout(dev, mFallbackDescLayout, nullptr); mFallbackDescLayout = VK_NULL_HANDLE; }
    if (mGridToTexDescLayout) { vkDestroyDescriptorSetLayout(dev, mGridToTexDescLayout, nullptr); mGridToTexDescLayout = VK_NULL_HANDLE; }
    if (mApplyDescLayout) { vkDestroyDescriptorSetLayout(dev, mApplyDescLayout, nullptr); mApplyDescLayout = VK_NULL_HANDLE; }
    if (mInfillDescLayout) { vkDestroyDescriptorSetLayout(dev, mInfillDescLayout, nullptr); mInfillDescLayout = VK_NULL_HANDLE; }
    if (mUpsampleDescLayout) { vkDestroyDescriptorSetLayout(dev, mUpsampleDescLayout, nullptr); mUpsampleDescLayout = VK_NULL_HANDLE; }

    for (auto& u : mParamsUbos) rhi::DestroyBuffer(ctx, u);
    for (auto& u : mApplyUbos) rhi::DestroyBuffer(ctx, u);
    rhi::DestroyBuffer(ctx, mFallbackWeightsBuf);
    rhi::DestroyBuffer(ctx, mFallbackWeightsFp16Buf);
    for (auto& q : mInfillQueueBufs) rhi::DestroyBuffer(ctx, q);
    mInfillQueueMaxItems = 0;

    rhi::DestroyImage(ctx, mGridTexRgb);
    rhi::DestroyImage(ctx, mGridTexPos);
    rhi::DestroyImage(ctx, mGridTexNorm);
    rhi::DestroyImage(ctx, mResolveGi);
    rhi::DestroyImage(ctx, mResolveNorm);

    for (auto& tp : mTriPlanes) rhi::DestroyImage(ctx, tp);
    for (auto& lm : mLightmapPlanes) rhi::DestroyImage(ctx, lm);
    for (auto& c : mCachedLmFloats) { c.clear(); c.shrink_to_fit(); }
    mLightmapRes = 0;
    mHasUv2Lightmap = false;
}

} // namespace mnr
