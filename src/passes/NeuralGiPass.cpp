#include "passes/NeuralGiPass.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"
#include "rhi/VulkanPipeline.h"
#include "scene/Camera.h"
#include "scene/Scene.h"

#include <algorithm>
#include <cmath>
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
    // Resolution-capped mobile-friendly GI tensor grid (~320x180 max, preserves aspect ratio).
    // Coplanar 3D Bilateral Upsampling + Sparse Indirect Infill restores full renderExtent sharpness!
    uint32_t rw = std::max(64u, targets.renderExtent.width);
    uint32_t rh = std::max(36u, targets.renderExtent.height);
    uint32_t w = std::min(320u, std::max(64u, (rw + 1u) / 2u));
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
    rhi::DestroyBuffer(ctx, mInfillQueueBuf);
    const VkDeviceSize maxPixels = static_cast<VkDeviceSize>(std::max(1u, renderExtent.width)) *
                                   static_cast<VkDeviceSize>(std::max(1u, renderExtent.height));
    const VkDeviceSize totalBytes = 16 + maxPixels * sizeof(uint32_t);
    mInfillQueueBuf = rhi::CreateBuffer(
        ctx, totalBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, false, "GiInfillIndirectQueue");
}

void NeuralGiPass::OnFeatureInitialize(VulkanContext& ctx, const RenderTargets& targets) {
    VkDevice dev = ctx.GetDevice();

    // 1. Pack layout: UBO(0), Depth(1), NormalRough(2), InTensorSSBO(3), TriXY(4), TriXZ(5), TriYZ(6)
    {
        VkDescriptorSetLayoutBinding b[7]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 7, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mPackDescLayout));
    }

    // 2. Fallback MLP layout: UBO(0), InTensorSSBO(1), WeightsSSBO(2), OutTensorSSBO(3)
    {
        VkDescriptorSetLayoutBinding b[4]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mFallbackDescLayout));
    }

    // 3. Lean Apply Bilateral layout (ZERO MLP / Tri-Plane bindings -> low VGPR high occupancy!):
    //    UBO(0), Depth(1), NormalRough(2), Albedo(3), OutTensorSSBO(4),
    //    SceneColorRW(5), IndirectGiW(6), InTensorSSBO(7), InfillQueueSSBO(8)
    {
        VkDescriptorSetLayoutBinding b[9]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 9, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mApplyDescLayout));
    }

    // 4. Sparse Indirect Infill MLP layout (only 2 SSBOs, 6 Samplers, 2 Storage Images -> Vulkan 1.1 compliant!):
    //    UBO(0), Depth(1), NormalRough(2), Albedo(3), TriXY(4), TriXZ(5), TriYZ(6),
    //    WeightsSSBO(7), InfillQueueSSBO(8), SceneColorRW(9), IndirectGiRW(10)
    {
        VkDescriptorSetLayoutBinding b[11]{};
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
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 11, b};
        MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &ci, nullptr, &mInfillDescLayout));
    }

    // Shared descriptor pool for 3 slots x 4 stages
    VkDescriptorPoolSize poolSizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSlotCount * 4},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlotCount * 14},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSlotCount * 9},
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
                                            VMA_MEMORY_USAGE_CPU_TO_GPU, true, "GiFallbackWeights");
    RecreateInfillQueueBuffer(ctx, targets.renderExtent);

    const char* planeNames[3] = {"GiTriPlane_XY", "GiTriPlane_XZ", "GiTriPlane_YZ"};
    std::vector<float> zeroPlane(kSinglePlaneFloats, 0.0f);
    for (int p = 0; p < 3; ++p) {
        mTriPlanes[p] = rhi::CreateImage2D(ctx, kTriPlaneRes, kTriPlaneRes, VK_FORMAT_R16G16B16A16_SFLOAT,
                                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                           VK_IMAGE_ASPECT_COLOR_BIT, planeNames[p]);
        rhi::UploadImage2DRGBA16F(ctx, mTriPlanes[p], zeroPlane.data());
    }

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

        VkWriteDescriptorSet writes[11]{};
        // Pack: UBO(0), In(3)
        writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biPackUbo, nullptr};
        writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        // Fallback: UBO(0), In(1), Weights(2), Out(3)
        writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biPackUbo, nullptr};
        writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW, nullptr};
        writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mFallbackSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biOut, nullptr};
        // Apply: ApplyUBO(0), Out(4), In(7)
        writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};
        writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biOut, nullptr};
        writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biIn, nullptr};
        // Infill: ApplyUBO(0), Weights(7)
        writes[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &biApplyUbo, nullptr};
        writes[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biW, nullptr};

        vkUpdateDescriptorSets(dev, 11, writes, 0, nullptr);
    }
}

void NeuralGiPass::UpdateStaticDescriptors(VulkanContext& ctx, const RenderTargets& targets) {
    VkDevice dev = ctx.GetDevice();
    VkDescriptorImageInfo depthInfo{targets.nearestSampler, targets.depth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo normInfo{targets.nearestSampler, targets.normalRoughness.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo albInfo{targets.nearestSampler, targets.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo triInfos[3] = {
        {targets.linearSampler, mTriPlanes[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {targets.linearSampler, mTriPlanes[1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {targets.linearSampler, mTriPlanes[2].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
    };
    VkDescriptorImageInfo sceneColorImg{VK_NULL_HANDLE, targets.sceneColor.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo indirectGiImg{VK_NULL_HANDLE, targets.indirectGi.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo biQueue{mInfillQueueBuf.handle, 0, mInfillQueueBuf.size};

    for (uint32_t s = 0; s < kSlotCount; ++s) {
        VkWriteDescriptorSet w[20]{};
        // Pack: Depth(1), NormalRough(2), TriXY(4), TriXZ(5), TriYZ(6)
        w[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[0], nullptr, nullptr};
        w[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[1], nullptr, nullptr};
        w[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackSets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[2], nullptr, nullptr};
        // Apply: Depth(1), NormalRough(2), Albedo(3), SceneColor(5), IndirectGi(6), InfillQueue(8)
        w[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo, nullptr, nullptr};
        w[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sceneColorImg, nullptr, nullptr};
        w[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indirectGiImg, nullptr, nullptr};
        w[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mApplySets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biQueue, nullptr};
        // Infill: Depth(1), NormalRough(2), Albedo(3), TriXY(4), TriXZ(5), TriYZ(6), InfillQueue(8), SceneColor(9), IndirectGi(10)
        w[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &depthInfo, nullptr, nullptr};
        w[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &normInfo, nullptr, nullptr};
        w[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &albInfo, nullptr, nullptr};
        w[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[0], nullptr, nullptr};
        w[15] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 5, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[1], nullptr, nullptr};
        w[16] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 6, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &triInfos[2], nullptr, nullptr};
        w[17] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &biQueue, nullptr};
        w[18] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sceneColorImg, nullptr, nullptr};
        w[19] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mInfillSets[s], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indirectGiImg, nullptr, nullptr};

        vkUpdateDescriptorSets(dev, 20, w, 0, nullptr);
    }
}

void NeuralGiPass::OnFeatureModelReloaded(VulkanContext& ctx, const NeuralModelPackage& pkg) {
    mActiveScenePreset = (pkg.featureId == "neural_gi_sponza")
                             ? ScenePreset::SponzaAtrium_MultiLight
                             : ScenePreset::CornellBox_GI;

    ctx.WaitIdle();
    std::vector<float> allData;
    if (!pkg.mnrwPath.empty() && NeuralWeightBank::LoadRawMnrwFloats(pkg.mnrwPath, kTotalMnrwFloats, allData)) {
        for (int p = 0; p < 3; ++p) {
            rhi::UploadImage2DRGBA16F(ctx, mTriPlanes[p], allData.data() + p * kSinglePlaneFloats);
        }
        rhi::UpdateBuffer(ctx, mFallbackWeightsBuf, allData.data() + kTriPlaneFloats, kWeightFloats * sizeof(float));
        MNR_LOG_INFO("Loaded Neural GI Tri-Planes (3x%ux%u FP16 = 96 KB) + MLP (%u floats) from %s",
                     kTriPlaneRes, kTriPlaneRes, kWeightFloats, pkg.mnrwPath.c_str());
    } else {
        MNR_LOG_WARN("Trained Tri-Plane GI .mnrw not found at %s -> using analytic bootstrap GI weights", pkg.mnrwPath.c_str());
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
    rhi::UpdateBuffer(ctx, mFallbackWeightsBuf, w.data(), w.size() * sizeof(float));
}

void NeuralGiPass::RecordGpuPack(FrameContext& fc, uint32_t slotIdx, const NeuralTensorBuffer& /*inputTensor*/, VkExtent2D gridExtent) {
    const ScenePreset preset = fc.scene ? fc.scene->GetPreset() : ScenePreset::CornellBox_GI;
    glm::vec3 center{}, halfExt{};
    GetSceneBounds(preset, center, halfExt);

    const glm::mat4 vp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    GiParamsUbo ubo{};
    ubo.invViewProj = glm::inverse(vp);
    ubo.reprojViewProj = vp;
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
    const ScenePreset preset = fc.scene ? fc.scene->GetPreset() : ScenePreset::CornellBox_GI;
    glm::vec3 center{}, halfExt{};
    GetSceneBounds(preset, center, halfExt);

    const glm::mat4 vp = fc.camera ? fc.camera->GetViewProjJittered() : glm::mat4(1.0f);
    GiParamsUbo ubo{};
    ubo.invViewProj = glm::inverse(vp);
    ubo.reprojViewProj = tensorViewProj;
    ubo.sceneCenter = glm::vec4(center, fc.settings ? fc.settings->giIntensity : 1.0f);
    ubo.sceneInvHalfExtent = glm::vec4(1.0f / halfExt.x, 1.0f / halfExt.y, 1.0f / halfExt.z,
                                       (fc.settings && fc.settings->giAsyncPipelined) ? 1.0f : 0.0f);
    ubo.gridAndRenderSize = glm::vec4(
        static_cast<float>(gridExtent.width), static_cast<float>(gridExtent.height),
        static_cast<float>(targets.renderExtent.width), static_cast<float>(targets.renderExtent.height));
    if (preset == ScenePreset::SponzaAtrium_MultiLight) {
        ubo.todSunDirSkyR = glm::vec4(targets.lightDir, targets.skyRadiance.r);
        ubo.todSunRadSkyB = glm::vec4(targets.sunRadiance / 3.5f, targets.skyRadiance.b);
    } else {
        ubo.todSunDirSkyR = glm::vec4(0.0f, 1.0f, 0.0f, 0.035f);
        ubo.todSunRadSkyB = glm::vec4(0.0f, 0.0f, 0.0f, 0.065f);
    }
    rhi::UpdateBuffer(*fc.ctx, mApplyUbos[slotIdx], &ubo, sizeof(ubo));

    // Reset GPU-driven indirect dispatch header: {dispatchX=0, dispatchY=1, dispatchZ=1, pixelCount=0}
    const uint32_t initHeader[4] = {0u, 1u, 1u, 0u};
    vkCmdUpdateBuffer(fc.cmd, mInfillQueueBuf.handle, 0, sizeof(initHeader), initHeader);

    VkBufferMemoryBarrier initBar{};
    initBar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    initBar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    initBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    initBar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initBar.buffer = mInfillQueueBuf.handle;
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
    queueBar.buffer = mInfillQueueBuf.handle;
    queueBar.offset = 0;
    queueBar.size = mInfillQueueBuf.size;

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
    vkCmdDispatchIndirect(fc.cmd, mInfillQueueBuf.handle, 0);

    // Restore SHADER_READ_ONLY_OPTIMAL cleanly for TranslucentPass, UpscalePass, TAA, CompositePass
    rhi::TransitionImage(fc.cmd, targets.sceneColor, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    rhi::TransitionImage(fc.cmd, targets.indirectGi, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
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
    rhi::DestroyBuffer(ctx, mInfillQueueBuf);
    for (auto& tp : mTriPlanes) rhi::DestroyImage(ctx, tp);
}

} // namespace mnr
