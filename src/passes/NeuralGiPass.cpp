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
    int pref = fc.settings->giBackendPref;
    switch (pref) {
        case 1: return NeuralBackendKind::VulkanComputeFallback;
        case 2: return NeuralBackendKind::OnnxRuntimeDirectML;
        case 3: return NeuralBackendKind::OnnxRuntimeCpu;
        case 4: return NeuralBackendKind::QualcommQnnHtp;
        case 5: return NeuralBackendKind::MediaTekNeuroPilot;
        case 6: return NeuralBackendKind::AppleCoreMlAne;
        default: return NeuralBackendKind::Auto;
    }
}

NeuralExecMode NeuralGiPass::GetRequestedExecMode(const FrameContext& fc) const {
    if (!fc.settings) return NeuralExecMode::AsyncPipelined;
    return fc.settings->giAsyncPipelined ? NeuralExecMode::AsyncPipelined : NeuralExecMode::SyncZeroFrame;
}

void NeuralGiPass::RecreateInfillQueueBuffer(VulkanContext& ctx, VkExtent2D renderExtent) {
    const VkDeviceSize maxPixels = static_cast<VkDeviceSize>(std::max(1u, renderExtent.width)) *
                                   static_cast<VkDeviceSize>(std::max(1u, renderExtent.height));
    const VkDeviceSize totalBytes = 16 + maxPixels * sizeof(uint32_t);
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
        // Infill: Lm0(12), Lm1(13), Lm2(14)
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 12, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[0], nullptr, nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 13, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[1], nullptr, nullptr};
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 14, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lmInfos[2], nullptr, nullptr};
        vkUpdateDescriptorSets(dev, 6, w, 0, nullptr);
    }
}

void NeuralGiPass::OnFeatureInitialize(VulkanContext& ctx, const RenderTargets& targets) {
    VkDevice dev = ctx.GetDevice();
    mLinearSampler = targets.linearSampler;

    // 1. Pack layout (11 bindings: 1 UBO, 9 Samplers, 1 SSBO):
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

    // 2. Fallback MLP layout: UBO(0), InTensorSSBO(1), WeightsFp32SSBO(2), OutTensorSSBO(3), WeightsFp16SSBO(4)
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

    // 3. Lean Apply Bilateral layout (ZERO MLP / Tri-Plane bindings -> low VGPR high occupancy!):
    //    UBO(0), Depth(1), NormalRough(2), Albedo(3), OutTensorSSBO(4),
    //    SceneColorRW(5), IndirectGiW(6), InTensorSSBO(7), InfillQueueSSBO(8), AoBuffer(9)
    {
        VkDescriptorSetLayoutBinding b[10]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[9] = {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 10, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mApplyDescLayout));
    }

    // 4. Sparse Indirect Infill MLP layout (3 SSBOs, 11 Samplers, 2 Storage Images -> Vulkan 1.1 compliant!):
    //    UBO(0), Depth(1), NormalRough(2), Albedo(3), TriXY(4), TriXZ(5), TriYZ(6),
    //    WeightsFp32SSBO(7), InfillQueueSSBO(8), SceneColorRW(9), IndirectGiRW(10),
    //    MotionUv2(11), Lm0(12), Lm1(13), Lm2(14), AoBuffer(15), WeightsFp16SSBO(16)
    {
        VkDescriptorSetLayoutBinding b[17]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[9] = {9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[10] = {10, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[11] = {11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[12] = {12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[13] = {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[14] = {14, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[15] = {15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[16] = {16, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 17, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mInfillDescLayout));
    }

    // Shared descriptor pool for 3 slots x 4 stages (24 sampled images/slot, 11 SSBOs/slot)
    VkDescriptorPoolSize poolSizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSlotCount * 4},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlotCount * 28},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSlotCount * 12},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlotCount * 4}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = kSlotCount * 4;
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
    allocSlots(mApplyDescLayout, mApplySets);
    allocSlots(mInfillDescLayout, mInfillSets);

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
    RecreateInfillQueueBuffer(ctx, targets.renderExtent);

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
    mApplyPipeLayout = rhi::CreatePipelineLayout(ctx, {mApplyDescLayout}, {});
    mInfillPipeLayout = rhi::CreatePipelineLayout(ctx, {mInfillDescLayout}, {});

    mPackPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_pack.comp.spv", mPackPipeLayout);
    mFallbackPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_fallback_mlp.comp.spv", mFallbackPipeLayout);
    mApplyPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_apply_bilateral.comp.spv", mApplyPipeLayout);
    mInfillPipeline = rhi::CreateComputePipeline(ctx, "shaders/gi_infill_mlp.comp.spv", mInfillPipeLayout);

    if (ctx.GetCaps().supportsFloat16) {
        mFallbackPipelineFp16 = rhi::CreateComputePipeline(ctx, "shaders/gi_fallback_mlp_fp16.comp.spv", mFallbackPipeLayout);
        mInfillPipelineFp16 = rhi::CreateComputePipeline(ctx, "shaders/gi_infill_mlp_fp16.comp.spv", mInfillPipeLayout);
        MNR_LOG_INFO("NeuralGiPass enabled native FP16 (f16vec4) compute pipelines for Fallback & Sparse Infill.");
    }

    UpdateStaticDescriptors(ctx, targets);
}

void NeuralGiPass::OnFeatureResize(VulkanContext& ctx, const RenderTargets& targets) {
    RecreateInfillQueueBuffer(ctx, targets.renderExtent);
    UpdateStaticDescriptors(ctx, targets);
}

void NeuralGiPass::OnTensorSlotsAllocated(VulkanContext& ctx,
                                          const std::array<NeuralTensorBuffer, kSlotCount>& inSlots,
                                          const std::array<NeuralTensorBuffer, kSlotCount>& outSlots) {
    VkDevice dev = ctx.GetDevice();
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        VkDescriptorBufferInfo biPackUbo{mParamsUbos[s].handle, 0, sizeof(GiParamsUbo)};
        VkDescriptorBufferInfo biApplyUbo{mApplyUbos[s].handle, 0, sizeof(GiParamsUbo)};
        VkDescriptorBufferInfo biIn{inSlots[s].gpuBuffer.handle, 0, inSlots[s].gpuBuffer.size};
        VkDescriptorBufferInfo biOut{outSlots[s].gpuBuffer.handle, 0, outSlots[s].gpuBuffer.size};
        VkDescriptorBufferInfo biW{mFallbackWeightsBuf.handle, 0, mFallbackWeightsBuf.size};
        VkDescriptorBufferInfo biW16{mFallbackWeightsFp16Buf.handle, 0, mFallbackWeightsFp16Buf.size};

        VkWriteDescriptorSet writes[13]{};
        // Pack: UBO(0), In(3)
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biPackUbo, nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        // Fallback: UBO(0), In(1), WeightsFp32(2), Out(3), WeightsFp16(4)
        writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biPackUbo, nullptr};
        writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW, nullptr};
        writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biOut, nullptr};
        writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW16, nullptr};
        // Apply: ApplyUBO(0), Out(4), In(7)
        writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};
        writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biOut, nullptr};
        writes[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        // Infill: ApplyUBO(0), WeightsFp32(7), WeightsFp16(16)
        writes[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};
        writes[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW, nullptr};
        writes[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 16, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW16, nullptr};

        vkUpdateDescriptorSets(dev, 13, writes, 0, nullptr);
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
    VkDescriptorImageInfo sceneColorImg{VK_NULL_HANDLE, targets.sceneColor.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo indirectGiImg{VK_NULL_HANDLE, targets.indirectGi.view, VK_IMAGE_LAYOUT_GENERAL};

    for (uint32_t s = 0; s < kSlotCount; ++s) {
        VkDescriptorBufferInfo biQueue{mInfillQueueBufs[s].handle, 0, mInfillQueueBufs[s].size};
        VkWriteDescriptorSet w[24]{};
        // Pack: Depth(1), NormalRough(2), TriXY(4), TriXZ(5), TriYZ(6), MotionUv2(7)
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[0], nullptr, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[1], nullptr, nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[2], nullptr, nullptr};
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mvUv2Info, nullptr, nullptr};
        // Apply: Depth(1), NormalRough(2), Albedo(3), SceneColor(5), IndirectGi(6), InfillQueue(8), AoBuffer(9)
        w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo, nullptr, nullptr};
        w[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sceneColorImg, nullptr, nullptr};
        w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indirectGiImg, nullptr, nullptr};
        w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biQueue, nullptr};
        w[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &aoInfo, nullptr, nullptr};
        // Infill: Depth(1), NormalRough(2), Albedo(3), TriXY(4), TriXZ(5), TriYZ(6), InfillQueue(8), SceneColor(9), IndirectGi(10), MotionUv2(11), AoBuffer(15)
        w[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo, nullptr, nullptr};
        w[16] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[0], nullptr, nullptr};
        w[17] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[1], nullptr, nullptr};
        w[18] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[2], nullptr, nullptr};
        w[19] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biQueue, nullptr};
        w[20] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sceneColorImg, nullptr, nullptr};
        w[21] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indirectGiImg, nullptr, nullptr};
        w[22] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 11, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &mvUv2Info, nullptr, nullptr};
        w[23] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 15, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &aoInfo, nullptr, nullptr};

        vkUpdateDescriptorSets(dev, 24, w, 0, nullptr);
    }
    UpdateLightmapDescriptors(ctx);
}

void NeuralGiPass::OnFeatureModelReloaded(VulkanContext& ctx, const NeuralModelPackage& pkg) {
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
    ubo.uv2Params = glm::vec4(mHasUv2Lightmap ? 1.0f : 0.0f, static_cast<float>(mLightmapRes), 0.0f, 0.0f);
    for (int p = 0; p < 3; ++p) {
        ubo.lmScale[p] = mLmScale[p];
        ubo.lmBias[p] = mLmBias[p];
    }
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

    // Reset this slot's dedicated GPU-driven indirect dispatch header: {dispatchX=0, dispatchY=1, dispatchZ=1, pixelCount=0}
    GpuBuffer& queueBuf = mInfillQueueBufs[slotIdx];
    const uint32_t initHeader[4] = {0u, 1u, 1u, 0u};
    vkCmdUpdateBuffer(fc.cmd, queueBuf.handle, 0, sizeof(initHeader), initHeader);

    VkBufferMemoryBarrier initBar{};
    initBar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    initBar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    initBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    initBar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBar.buffer = queueBuf.handle;
    initBar.offset = 0;
    initBar.size = 16;
    vkCmdPipelineBarrier(fc.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &initBar, 0, nullptr);

    // Transition SceneColor (RW) and IndirectGi (RW) -> GENERAL
    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    rhi::TransitionImage(fc.cmd, targets.indirectGi, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // Stage 3a: Ultra-lean full-res 3D bilateral upsample + sparse queue construction
    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mApplyPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mApplyPipeLayout, 0, 1, &mApplySets[slotIdx], 0, nullptr);
    vkCmdDispatch(fc.cmd, (targets.renderExtent.width + 7) / 8, (targets.renderExtent.height + 7) / 8, 1);

    // Barrier between Stage 3a (queue + preliminary GI write) and Stage 3b (indirect sparse MLP infill)
    VkBufferMemoryBarrier queueBar{};
    queueBar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    queueBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    queueBar.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    queueBar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    queueBar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    queueBar.buffer = queueBuf.handle;
    queueBar.offset = 0;
    queueBar.size = queueBuf.size;

    VkImageMemoryBarrier imgBars[2]{};
    const VkImage imgs[2] = {targets.sceneColor.handle, targets.indirectGi.handle};
    for (int i = 0; i < 2; ++i) {
        imgBars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        imgBars[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        imgBars[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        imgBars[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        imgBars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        imgBars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imgBars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imgBars[i].image = imgs[i];
        imgBars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    vkCmdPipelineBarrier(fc.cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 1, &queueBar, 2, imgBars);

    // Stage 3b: Sparse GPU-driven indirect dispatch ONLY for queued disocclusion / edge / TOD-jump pixels!
    const bool useFp16 = (mInfillPipelineFp16 != VK_NULL_HANDLE) && (!fc.settings || fc.settings->useFp16Hint);
    vkCmdBindPipeline(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, useFp16 ? mInfillPipelineFp16 : mInfillPipeline);
    vkCmdBindDescriptorSets(fc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mInfillPipeLayout, 0, 1, &mInfillSets[slotIdx], 0, nullptr);
    vkCmdDispatchIndirect(fc.cmd, queueBuf.handle, 0);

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
    if (mApplyPipeline) { vkDestroyPipeline(dev, mApplyPipeline, nullptr); mApplyPipeline = VK_NULL_HANDLE; }
    if (mInfillPipeline) { vkDestroyPipeline(dev, mInfillPipeline, nullptr); mInfillPipeline = VK_NULL_HANDLE; }
    if (mInfillPipelineFp16) { vkDestroyPipeline(dev, mInfillPipelineFp16, nullptr); mInfillPipelineFp16 = VK_NULL_HANDLE; }
    if (mPackPipeLayout) { vkDestroyPipelineLayout(dev, mPackPipeLayout, nullptr); mPackPipeLayout = VK_NULL_HANDLE; }
    if (mFallbackPipeLayout) { vkDestroyPipelineLayout(dev, mFallbackPipeLayout, nullptr); mFallbackPipeLayout = VK_NULL_HANDLE; }
    if (mApplyPipeLayout) { vkDestroyPipelineLayout(dev, mApplyPipeLayout, nullptr); mApplyPipeLayout = VK_NULL_HANDLE; }
    if (mInfillPipeLayout) { vkDestroyPipelineLayout(dev, mInfillPipeLayout, nullptr); mInfillPipeLayout = VK_NULL_HANDLE; }
    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    if (mPackDescLayout) { vkDestroyDescriptorSetLayout(dev, mPackDescLayout, nullptr); mPackDescLayout = VK_NULL_HANDLE; }
    if (mFallbackDescLayout) { vkDestroyDescriptorSetLayout(dev, mFallbackDescLayout, nullptr); mFallbackDescLayout = VK_NULL_HANDLE; }
    if (mApplyDescLayout) { vkDestroyDescriptorSetLayout(dev, mApplyDescLayout, nullptr); mApplyDescLayout = VK_NULL_HANDLE; }
    if (mInfillDescLayout) { vkDestroyDescriptorSetLayout(dev, mInfillDescLayout, nullptr); mInfillDescLayout = VK_NULL_HANDLE; }
    for (auto& u : mParamsUbos) rhi::DestroyBuffer(ctx, u);
    for (auto& u : mApplyUbos) rhi::DestroyBuffer(ctx, u);
    rhi::DestroyBuffer(ctx, mFallbackWeightsBuf);
    rhi::DestroyBuffer(ctx, mFallbackWeightsFp16Buf);
    for (auto& q : mInfillQueueBufs) rhi::DestroyBuffer(ctx, q);
    for (auto& tp : mTriPlanes) rhi::DestroyImage(ctx, tp);
    for (auto& lm : mLightmapPlanes) rhi::DestroyImage(ctx, lm);
    for (auto& c : mCachedLmFloats) { c.clear(); c.shrink_to_fit(); }
    mLightmapRes = 0;
    mHasUv2Lightmap = false;
}

} // namespace mnr
