#include "neural/NtcDecoder.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"
#include "rhi/VulkanPipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace mnr {

namespace {

#pragma pack(push, 1)
struct MntcHeader {
    char magic[4];
    uint32_t version;
    uint32_t texW;
    uint32_t texH;
    uint32_t g0W;
    uint32_t g0H;
    uint32_t g0Ch;
    uint32_t g1W;
    uint32_t g1H;
    uint32_t g1Ch;
    uint32_t g2W;
    uint32_t g2H;
    uint32_t g2Ch;
    uint32_t quantBits;
    uint32_t flags;
    uint32_t reserved;
    float outScale[8];
    float outBias[8];
};
#pragma pack(pop)
static_assert(sizeof(MntcHeader) == 128, "MNTC v1 header must be exactly 128 bytes");

constexpr uint32_t kG0Bytes = 512u * 512u * 4u / 2u; // 524,288 bytes
constexpr uint32_t kG1Bytes = 256u * 256u * 2u / 2u; //  65,536 bytes
constexpr uint32_t kG2Bytes = 128u * 128u * 4u / 2u; //  32,768 bytes
constexpr uint32_t kPayloadBytes = kG0Bytes + kG1Bytes + kG2Bytes; // 622,592 bytes

uint32_t SpecToShaderFmt(const NeuralTensorDesc& desc) {
    if (desc.dtype == NeuralDType::Float16) {
        return (desc.layout == NeuralTensorLayout::NCHW) ? 2u : 1u;
    }
    return 0u; // FP32 NCHW
}

std::string DescribeNtcTensorPath(const NeuralTensorDesc& desc, bool zeroCopy) {
    const char* dt = (desc.dtype == NeuralDType::Float16) ? "FP16" : "FP32";
    const char* ly = (desc.layout == NeuralTensorLayout::NHWC) ? "NHWC" : "NCHW";
    if (zeroCopy) {
#if defined(MNR_PLATFORM_ANDROID)
        return std::string("AHardwareBuffer Zero-Copy (") + dt + " " + ly + ")";
#elif defined(MNR_PLATFORM_IOS)
        return std::string("IOSurface Zero-Copy (") + dt + " " + ly + ")";
#else
        return std::string("External Zero-Copy (") + dt + " " + ly + ")";
#endif
    }
    return std::string("Host Staging (") + dt + " " + ly + ")";
}

void FlushIfHostBuffer(VulkanContext& ctx, const GpuBuffer& buf) {
    if (!buf.IsExternalMemory() && buf.allocation != VK_NULL_HANDLE) {
        vmaFlushAllocation(ctx.GetAllocator(), buf.allocation, 0, buf.size);
    }
}

void InvalidateIfHostBuffer(VulkanContext& ctx, const GpuBuffer& buf) {
    if (!buf.IsExternalMemory() && buf.allocation != VK_NULL_HANDLE) {
        vmaInvalidateAllocation(ctx.GetAllocator(), buf.allocation, 0, buf.size);
    }
}

void BlitArrayMipchain(VkCommandBuffer cmd, GpuImage& img) {
    if (!img.IsValid()) return;
    const uint32_t mips = img.mipLevels;
    const uint32_t layers = img.arrayLayers;

    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.image = img.handle;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

    if (mips <= 1u) {
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        return;
    }

    // Mip 0: GENERAL (written by compute) -> TRANSFER_SRC_OPTIMAL
    b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);

    // Mips 1..mips-1: UNDEFINED -> TRANSFER_DST_OPTIMAL
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, mips - 1u, 0, layers};
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);

    int32_t mipW = static_cast<int32_t>(img.extent.width);
    int32_t mipH = static_cast<int32_t>(img.extent.height);
    for (uint32_t m = 1; m < mips; ++m) {
        const int32_t nextW = std::max(1, mipW / 2);
        const int32_t nextH = std::max(1, mipH / 2);

        VkImageBlit blit{};
        blit.srcOffsets[0] = {0, 0, 0};
        blit.srcOffsets[1] = {mipW, mipH, 1};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 0, layers};
        blit.dstOffsets[0] = {0, 0, 0};
        blit.dstOffsets[1] = {nextW, nextH, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
        vkCmdBlitImage(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

        // Transition mip (m-1) -> SHADER_READ_ONLY_OPTIMAL
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1, 0, layers};
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);

        if (m + 1u < mips) {
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, layers};
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b);
        }

        mipW = nextW;
        mipH = nextH;
    }

    // Final mip -> SHADER_READ_ONLY_OPTIMAL
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mips - 1u, 1, 0, layers};
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);
    img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

} // namespace

bool NtcDecoder::Initialize(VulkanContext& ctx, const std::vector<std::string>& materialSlots) {
    Destroy(ctx);
    if (materialSlots.empty()) return false;

    // Verify StorageImageExtendedFormats + R8G8_UNORM storage support BEFORE creating rg8 SPIR-V pipelines
    // so devices lacking this feature fall back cleanly to Uncompressed without VUID-08740 or abort!
    VkFormatProperties rgProps{};
    vkGetPhysicalDeviceFormatProperties(ctx.GetPhysicalDevice(), VK_FORMAT_R8G8_UNORM, &rgProps);
    if (!ctx.GetCaps().supportsStorageImageExtendedFormats ||
        (rgProps.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0) {
        MNR_LOG_WARN("NtcDecoder: device lacks StorageImageExtendedFormats or R8G8_UNORM STORAGE_IMAGE_BIT; NTC disabled");
        return false;
    }

    mSupportsForeignQueue = ctx.GetCaps().supportsExternalMemoryForeign;
    mGraphicsQueueFamily = ctx.GetGraphicsQueueFamily();

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.GetPhysicalDevice(), &props);
    const VkDeviceSize align = std::max<VkDeviceSize>(props.limits.minUniformBufferOffsetAlignment, 64u);
    auto alignUp = [align](VkDeviceSize sz) { return ((sz + align - 1u) / align) * align; };
    mUboStride = alignUp(std::max<VkDeviceSize>(sizeof(DecodeTileUbo), 128u));

    // 1. Load shared 4-layer Residual MLP weights (.mnrw)
    const std::string mnrwPath = "assets/ntc_lab/ntc/ntc_shared_decoder.mnrw";
    std::vector<uint8_t> rawMnrwBytes;
    if (!FileSystem::ReadBinary(mnrwPath, rawMnrwBytes)) {
        MNR_LOG_WARN("NtcDecoder: missing shared decoder weights %s", mnrwPath.c_str());
        return false;
    }
    mSharedWeightsFileBytes = rawMnrwBytes.size();

    std::unordered_map<std::string, std::vector<float>> weightTensors;
    if (!NeuralWeightBank::LoadNamedMnrwTensors(mnrwPath, weightTensors)) {
        MNR_LOG_WARN("NtcDecoder: failed to parse %s", mnrwPath.c_str());
        return false;
    }

    static constexpr const char* kNames[8] = {"W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"};
    static constexpr size_t kSizes[8] = {2048, 64, 4096, 64, 4096, 64, 512, 8};
    std::vector<float> flatWeights;
    flatWeights.reserve(kSharedWeightFloats);
    for (int i = 0; i < 8; ++i) {
        auto it = weightTensors.find(kNames[i]);
        if (it == weightTensors.end() || it->second.size() != kSizes[i]) {
            MNR_LOG_ERROR("NtcDecoder: missing/mismatched tensor '%s' in %s", kNames[i], mnrwPath.c_str());
            return false;
        }
        for (float v : it->second) {
            if (!std::isfinite(v)) {
                MNR_LOG_ERROR("NtcDecoder: non-finite weight in '%s'", kNames[i]);
                return false;
            }
        }
        flatWeights.insert(flatWeights.end(), it->second.begin(), it->second.end());
    }
    if (flatWeights.size() != kSharedWeightFloats) {
        MNR_LOG_ERROR("NtcDecoder: unexpected flat weight size %zu", flatWeights.size());
        return false;
    }

    // 2. Load & validate all .mntc material latent pyramids into one contiguous GPU SSBO
    std::vector<uint8_t> combinedLatents;
    combinedLatents.reserve(materialSlots.size() * kPayloadBytes);
    mMaterials.clear();
    mMaterials.reserve(materialSlots.size());
    mTotalDiskBytes = mSharedWeightsFileBytes;
    const uint64_t maxSsboRange = std::min<uint64_t>(
        static_cast<uint64_t>(props.limits.maxStorageBufferRange),
        static_cast<uint64_t>(UINT32_MAX));

    for (const auto& slot : materialSlots) {
        const std::string path = "assets/ntc_lab/ntc/" + slot + ".mntc";
        std::vector<uint8_t> blob;
        if (!FileSystem::ReadBinary(path, blob)) {
            MNR_LOG_WARN("NtcDecoder: missing .mntc asset %s", path.c_str());
            Destroy(ctx);
            return false;
        }
        if (blob.size() < sizeof(MntcHeader) + kPayloadBytes) {
            MNR_LOG_ERROR("NtcDecoder: truncated .mntc file %s (%zu bytes)", path.c_str(), blob.size());
            Destroy(ctx);
            return false;
        }
        MntcHeader hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(MntcHeader));
        if (std::memcmp(hdr.magic, "MNTC", 4) != 0 || hdr.version != 1u ||
            hdr.texW != 1024u || hdr.texH != 1024u ||
            hdr.g0W != 512u || hdr.g0H != 512u || hdr.g0Ch != 4u ||
            hdr.g1W != 256u || hdr.g1H != 256u || hdr.g1Ch != 2u ||
            hdr.g2W != 128u || hdr.g2H != 128u || hdr.g2Ch != 4u ||
            hdr.quantBits != 4u) {
            MNR_LOG_ERROR("NtcDecoder: invalid .mntc header in %s", path.c_str());
            Destroy(ctx);
            return false;
        }
        MaterialEntry entry{};
        entry.slot = slot;
        entry.fileBytes = static_cast<uint32_t>(blob.size());
        for (int c = 0; c < 8; ++c) {
            if (!std::isfinite(hdr.outScale[c]) || !std::isfinite(hdr.outBias[c])) {
                MNR_LOG_ERROR("NtcDecoder: non-finite affine header in %s", path.c_str());
                Destroy(ctx);
                return false;
            }
            entry.outScale[c] = hdr.outScale[c];
            entry.outBias[c] = hdr.outBias[c];
        }
        const uint64_t nextEnd = static_cast<uint64_t>(combinedLatents.size()) + kPayloadBytes;
        if (nextEnd > maxSsboRange) {
            MNR_LOG_ERROR("NtcDecoder: combined latent SSBO size (%llu) exceeds device limit (%llu)",
                          static_cast<unsigned long long>(nextEnd),
                          static_cast<unsigned long long>(maxSsboRange));
            Destroy(ctx);
            return false;
        }
        const uint32_t baseOff = static_cast<uint32_t>(combinedLatents.size());
        entry.g0ByteOffset = baseOff;
        entry.g1ByteOffset = baseOff + kG0Bytes;
        entry.g2ByteOffset = baseOff + kG0Bytes + kG1Bytes;
        combinedLatents.insert(combinedLatents.end(),
                               blob.begin() + sizeof(MntcHeader),
                               blob.begin() + sizeof(MntcHeader) + kPayloadBytes);
        mTotalDiskBytes += blob.size();
        mMaterials.push_back(std::move(entry));
    }

    mAllLatentsBuf = rhi::CreateDeviceBufferWithData(
        ctx, combinedLatents.data(), combinedLatents.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "NTC_AllLatentsINT4");
    mSharedWeightsBuf = rhi::CreateDeviceBufferWithData(
        ctx, flatWeights.data(), flatWeights.size() * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "NTC_SharedDecoderWeights");

    // Dynamic UBO rings
    const VkDeviceSize decodeUboBytes = mUboStride * std::max<size_t>(mMaterials.size(), 1u);
    mDecodeUboBuf = rhi::CreateBuffer(ctx, decodeUboBytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_DecodeTileUbo");
    mPackUboBuf = rhi::CreateBuffer(ctx, mUboStride * 2u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                    VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_PackTileUbo");
    mUnpackUboBuf = rhi::CreateBuffer(ctx, mUboStride * 2u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_UnpackTileUbo");

    if (!CreateComputePipelines(ctx)) {
        Destroy(ctx);
        return false;
    }

    mInitialized = true;
    MNR_LOG_INFO("NtcDecoder initialized: %zu unified .mntc materials (%.2f MB disk + %.1f KB shared decoder)",
                 mMaterials.size(),
                 static_cast<double>(mTotalDiskBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mSharedWeightsFileBytes) / 1024.0);
    return true;
}

bool NtcDecoder::CreateComputePipelines(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();

    // 1. Direct GPU Compute Tile Decoder descriptor layout (binding 0 = dynamic UBO)
    VkDescriptorSetLayoutBinding decB[6]{};
    decB[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    decB[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    decB[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    decB[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    decB[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    decB[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 6, decB};
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &mDecodeDescLayout));
    mDecodePipeLayout = rhi::CreatePipelineLayout(ctx, {mDecodeDescLayout}, {});
    mDecodeFp32Pipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_decode_tile.comp.spv", mDecodePipeLayout);
    std::vector<uint8_t> fp16SpvProbe;
    if (ctx.GetCaps().supportsFloat16 && FileSystem::ReadBinary("shaders/ntc_decode_tile_fp16.comp.spv", fp16SpvProbe)) {
        mDecodeFp16Pipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_decode_tile_fp16.comp.spv", mDecodePipeLayout);
    }

    // 2. NPU Tile Pack layout
    VkDescriptorSetLayoutBinding packB[3]{};
    packB[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    packB[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    packB[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo pdsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, packB};
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &pdsl, nullptr, &mPackDescLayout));
    mPackPipeLayout = rhi::CreatePipelineLayout(ctx, {mPackDescLayout}, {});
    mPackPipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_pack_tile.comp.spv", mPackPipeLayout);

    // 3. NPU Tile Unpack layout
    VkDescriptorSetLayoutBinding unpB[5]{};
    unpB[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    unpB[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    unpB[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    unpB[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    unpB[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo udsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5, unpB};
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &udsl, nullptr, &mUnpackDescLayout));
    mUnpackPipeLayout = rhi::CreatePipelineLayout(ctx, {mUnpackDescLayout}, {});
    mUnpackPipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_unpack_tile.comp.spv", mUnpackPipeLayout);

    // Shared descriptor pool for 1 decode set + 2 pack sets + 2 unpack sets
    VkDescriptorPoolSize poolSizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 12},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 6;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = poolSizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &mDescPool));

    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, 1, &mDecodeDescLayout};
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &ai, &mDecodeDescSet));

    VkDescriptorSetLayout packLayouts[2] = {mPackDescLayout, mPackDescLayout};
    VkDescriptorSetAllocateInfo pai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, 2, packLayouts};
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &pai, mPackDescSets));

    VkDescriptorSetLayout unpackLayouts[2] = {mUnpackDescLayout, mUnpackDescLayout};
    VkDescriptorSetAllocateInfo uai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, 2, unpackLayouts};
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &uai, mUnpackDescSets));

    // Bind static buffers into decode set (images are bound when cache arrays are allocated)
    VkDescriptorBufferInfo decUboInfo{mDecodeUboBuf.handle, 0, sizeof(DecodeTileUbo)};
    VkDescriptorBufferInfo latInfo{mAllLatentsBuf.handle, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo wInfo{mSharedWeightsBuf.handle, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDecodeDescSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &decUboInfo, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDecodeDescSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &latInfo, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDecodeDescSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &wInfo, nullptr};
    vkUpdateDescriptorSets(dev, 3, writes, 0, nullptr);

    return (mDecodeFp32Pipe != VK_NULL_HANDLE && mPackPipe != VK_NULL_HANDLE && mUnpackPipe != VK_NULL_HANDLE);
}

void NtcDecoder::DestroyComputePipelines(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mDecodeFp32Pipe) { vkDestroyPipeline(dev, mDecodeFp32Pipe, nullptr); mDecodeFp32Pipe = VK_NULL_HANDLE; }
    if (mDecodeFp16Pipe) { vkDestroyPipeline(dev, mDecodeFp16Pipe, nullptr); mDecodeFp16Pipe = VK_NULL_HANDLE; }
    if (mDecodePipeLayout) { vkDestroyPipelineLayout(dev, mDecodePipeLayout, nullptr); mDecodePipeLayout = VK_NULL_HANDLE; }
    if (mDecodeDescLayout) { vkDestroyDescriptorSetLayout(dev, mDecodeDescLayout, nullptr); mDecodeDescLayout = VK_NULL_HANDLE; }

    if (mPackPipe) { vkDestroyPipeline(dev, mPackPipe, nullptr); mPackPipe = VK_NULL_HANDLE; }
    if (mPackPipeLayout) { vkDestroyPipelineLayout(dev, mPackPipeLayout, nullptr); mPackPipeLayout = VK_NULL_HANDLE; }
    if (mPackDescLayout) { vkDestroyDescriptorSetLayout(dev, mPackDescLayout, nullptr); mPackDescLayout = VK_NULL_HANDLE; }

    if (mUnpackPipe) { vkDestroyPipeline(dev, mUnpackPipe, nullptr); mUnpackPipe = VK_NULL_HANDLE; }
    if (mUnpackPipeLayout) { vkDestroyPipelineLayout(dev, mUnpackPipeLayout, nullptr); mUnpackPipeLayout = VK_NULL_HANDLE; }
    if (mUnpackDescLayout) { vkDestroyDescriptorSetLayout(dev, mUnpackDescLayout, nullptr); mUnpackDescLayout = VK_NULL_HANDLE; }

    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    mDecodeDescSet = VK_NULL_HANDLE;
    mPackDescSets[0] = mPackDescSets[1] = VK_NULL_HANDLE;
    mUnpackDescSets[0] = mUnpackDescSets[1] = VK_NULL_HANDLE;
}

bool NtcDecoder::AllocateCacheArrays(VulkanContext& ctx, uint32_t outRes, uint32_t layerCount) {
    if (mCacheValid && mCacheRes == outRes && mCacheLayers == layerCount) {
        return true;
    }
    DestroyCacheArrays(ctx);

    VkDevice dev = ctx.GetDevice();
    VkPhysicalDevice phys = ctx.GetPhysicalDevice();

    // Verify shaderStorageImageExtendedFormats + R8G8_UNORM storage support (required for rg8 imageStore)
    VkFormatProperties rgProps{};
    vkGetPhysicalDeviceFormatProperties(phys, VK_FORMAT_R8G8_UNORM, &rgProps);
    if (!ctx.GetCaps().supportsStorageImageExtendedFormats ||
        (rgProps.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0) {
        MNR_LOG_ERROR("NtcDecoder: device lacks StorageImageExtendedFormats or R8G8_UNORM STORAGE_IMAGE_BIT");
        return false;
    }

    auto makeArray = [&](VkFormat createFmt, VkFormat sampleViewFmt, VkFormat storageViewFmt,
                         VkImageCreateFlags createFlags, const char* name,
                         GpuImage& outImg, VkImageView& outStorageView) -> bool {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, createFmt, &fp);
        VkFormatProperties stFp{};
        vkGetPhysicalDeviceFormatProperties(phys, storageViewFmt, &stFp);
        if ((stFp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0) {
            return false;
        }
        const bool canBlit = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
                             (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                             (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
        const uint32_t mipLevels = (canBlit && outRes > 1u)
                                       ? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(outRes)))) + 1u)
                                       : 1u;

        outImg.format = sampleViewFmt;
        outImg.extent = {outRes, outRes};
        outImg.mipLevels = mipLevels;
        outImg.arrayLayers = layerCount;
        outImg.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        outImg.layout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags = createFlags;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = createFmt;
        ici.extent = {outRes, outRes, 1};
        ici.mipLevels = mipLevels;
        ici.arrayLayers = layerCount;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
        MNR_VK_CHECK(vmaCreateImage(ctx.GetAllocator(), &ici, &aci, &outImg.handle, &outImg.allocation, nullptr));

        // Chain VkImageViewUsageCreateInfo so SRGB sampling view strictly excludes STORAGE_BIT
        // (satisfies VUID-VkImageViewCreateInfo-usage-02275 under Vulkan 1.1 core!).
        VkImageViewUsageCreateInfo sampleUsage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                                               VK_IMAGE_USAGE_SAMPLED_BIT};
        VkImageViewCreateInfo siv{};
        siv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        siv.pNext = &sampleUsage;
        siv.image = outImg.handle;
        siv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        siv.format = sampleViewFmt;
        siv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, layerCount};
        MNR_VK_CHECK(vkCreateImageView(dev, &siv, nullptr, &outImg.view));

        VkImageViewUsageCreateInfo storageUsage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                                                VK_IMAGE_USAGE_STORAGE_BIT};
        VkImageViewCreateInfo stv{};
        stv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        stv.pNext = &storageUsage;
        stv.image = outImg.handle;
        stv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        stv.format = storageViewFmt;
        stv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layerCount};
        MNR_VK_CHECK(vkCreateImageView(dev, &stv, nullptr, &outStorageView));

        if (name) {
            ctx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(outImg.handle), name);
        }
        return true;
    };

    // Albedo created as R8G8B8A8_SRGB with MUTABLE_FORMAT | EXTENDED_USAGE (Vulkan 1.1 core):
    //   - vkCmdBlitImage mipmaps filter in true linear light (matching Uncompressed reference 1:1!)
    //   - Sampling view uses SRGB (SAMPLED_BIT only), mip-0 compute view uses UNORM (STORAGE_BIT only)!
    if (!makeArray(VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
                   VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
                   "NTC_CacheAlbedoSRGB", mCacheAlbedo, mStorageAlbedoView) ||
        !makeArray(VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                   0, "NTC_CacheNormalRG8", mCacheNormal, mStorageNormalView) ||
        !makeArray(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                   0, "NTC_CacheOrmRGBA8", mCacheOrm, mStorageOrmView)) {
        DestroyCacheArrays(ctx);
        return false;
    }

    mCacheRes = outRes;
    mCacheLayers = layerCount;
    mCacheValid = true;
    UpdateCacheDescriptors(ctx);
    return true;
}

void NtcDecoder::DestroyCacheArrays(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    if (mStorageAlbedoView) { vkDestroyImageView(dev, mStorageAlbedoView, nullptr); mStorageAlbedoView = VK_NULL_HANDLE; }
    if (mStorageNormalView) { vkDestroyImageView(dev, mStorageNormalView, nullptr); mStorageNormalView = VK_NULL_HANDLE; }
    if (mStorageOrmView) { vkDestroyImageView(dev, mStorageOrmView, nullptr); mStorageOrmView = VK_NULL_HANDLE; }
    rhi::DestroyImage(ctx, mCacheAlbedo);
    rhi::DestroyImage(ctx, mCacheNormal);
    rhi::DestroyImage(ctx, mCacheOrm);
    mCacheValid = false;
    mCacheRes = 0;
    mCacheLayers = 0;
}

void NtcDecoder::UpdateCacheDescriptors(VulkanContext& ctx) {
    if (!mCacheValid || mDecodeDescSet == VK_NULL_HANDLE) return;
    VkDevice dev = ctx.GetDevice();
    VkDescriptorImageInfo imgs[3] = {
        {VK_NULL_HANDLE, mStorageAlbedoView, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, mStorageNormalView, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, mStorageOrmView, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet w[3]{};
    for (uint32_t i = 0; i < 3u; ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDecodeDescSet, 3u + i, 0, 1,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgs[i], nullptr, nullptr};
    }
    vkUpdateDescriptorSets(dev, 3, w, 0, nullptr);

    for (int s = 0; s < 2; ++s) {
        if (mUnpackDescSets[s] == VK_NULL_HANDLE) continue;
        VkWriteDescriptorSet uw[3]{};
        for (uint32_t i = 0; i < 3u; ++i) {
            uw[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUnpackDescSets[s], 2u + i, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgs[i], nullptr, nullptr};
        }
        vkUpdateDescriptorSets(dev, 3, uw, 0, nullptr);
    }
}

bool NtcDecoder::AllocateNpuTileSlots(VulkanContext& ctx, const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec) {
    DestroyNpuTileSlots(ctx);

    NeuralTensorDesc inDesc{};
    inDesc.name = "input";
    inDesc.shape = {1, 32, static_cast<int64_t>(kTileSize), static_cast<int64_t>(kTileSize)};
    inDesc.dtype = inSpec.dtype;
    inDesc.layout = inSpec.layout;

    NeuralTensorDesc outDesc{};
    outDesc.name = "output";
    outDesc.shape = {1, 8, static_cast<int64_t>(kTileSize), static_cast<int64_t>(kTileSize)};
    outDesc.dtype = outSpec.dtype;
    outDesc.layout = outSpec.layout;

    const bool wantsZeroCopy = inSpec.prefersZeroCopyHandle && outSpec.prefersZeroCopyHandle &&
                               (inSpec.dtype == NeuralDType::Float16) && (outSpec.dtype == NeuralDType::Float16);
    bool allocatedZeroCopy = false;

    if (wantsZeroCopy) {
        const VkDeviceSize inBytes = inDesc.ByteSize();
        const VkDeviceSize outBytes = outDesc.ByteSize();
        bool okAll = true;
        for (int s = 0; s < 2; ++s) {
            mNpuSlots[s].inDesc = inDesc;
            mNpuSlots[s].outDesc = outDesc;
#if defined(MNR_PLATFORM_ANDROID)
            bool okIn = rhi::CreateExternalAhbBuffer(
                ctx, inBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mNpuSlots[s].inBuf, &mNpuSlots[s].inNativeHandle, "NTC_TileInAHB");
            bool okOut = okIn && rhi::CreateExternalAhbBuffer(
                ctx, outBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mNpuSlots[s].outBuf, &mNpuSlots[s].outNativeHandle, "NTC_TileOutAHB");
#elif defined(MNR_PLATFORM_IOS)
            bool okIn = rhi::CreateExternalIosSurfaceBuffer(
                ctx, inBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mNpuSlots[s].inBuf, &mNpuSlots[s].inNativeHandle, "NTC_TileInIOSurface");
            bool okOut = okIn && rhi::CreateExternalIosSurfaceBuffer(
                ctx, outBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                mNpuSlots[s].outBuf, &mNpuSlots[s].outNativeHandle, "NTC_TileOutIOSurface");
#else
            bool okIn = false, okOut = false;
#endif
            if (!okIn || !okOut) {
                okAll = false;
                break;
            }
            mNpuSlots[s].isZeroCopy = true;
        }
        if (okAll) {
            allocatedZeroCopy = true;
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                for (int s = 0; s < 2; ++s) {
                    vkCmdFillBuffer(cmd, mNpuSlots[s].inBuf.handle, 0, VK_WHOLE_SIZE, 0u);
                    vkCmdFillBuffer(cmd, mNpuSlots[s].outBuf.handle, 0, VK_WHOLE_SIZE, 0u);
                }
            });
        } else {
            DestroyNpuTileSlots(ctx);
        }
    }

    if (!allocatedZeroCopy) {
        // Preserve preferred non-zero-copy layout (e.g. QNN FP16 NHWC or CoreML FP16 NCHW) unless unsupported (FP32 NHWC)
        const bool unsupportedFp32Nhwc =
            (inSpec.dtype == NeuralDType::Float32 && inSpec.layout == NeuralTensorLayout::NHWC) ||
            (outSpec.dtype == NeuralDType::Float32 && outSpec.layout == NeuralTensorLayout::NHWC);
        if (inSpec.prefersZeroCopyHandle || outSpec.prefersZeroCopyHandle || unsupportedFp32Nhwc) {
            inDesc.dtype = NeuralDType::Float32;
            inDesc.layout = NeuralTensorLayout::NCHW;
            outDesc.dtype = NeuralDType::Float32;
            outDesc.layout = NeuralTensorLayout::NCHW;
        }
        const VkDeviceSize inBytes = inDesc.ByteSize();
        const VkDeviceSize outBytes = outDesc.ByteSize();
        for (int s = 0; s < 2; ++s) {
            mNpuSlots[s].inDesc = inDesc;
            mNpuSlots[s].outDesc = outDesc;
            mNpuSlots[s].isZeroCopy = false;
            mNpuSlots[s].inBuf = rhi::CreateBuffer(
                ctx, inBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_GPU_TO_CPU, true, "NTC_TileInStaging");
            mNpuSlots[s].outBuf = rhi::CreateBuffer(
                ctx, outBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_TileOutStaging");
            if (mNpuSlots[s].outBuf.mapped) {
                std::memset(mNpuSlots[s].outBuf.mapped, 0, static_cast<size_t>(outBytes));
                FlushIfHostBuffer(ctx, mNpuSlots[s].outBuf);
            }
        }
    }

    UpdateNpuSlotDescriptors(ctx);
    return true;
}

void NtcDecoder::DestroyNpuTileSlots(VulkanContext& ctx) {
    if (mNpuRuntime && mNpuZeroCopyBound) {
        mNpuRuntime->UnbindZeroCopySlots();
        mNpuZeroCopyBound = false;
    }
    for (int s = 0; s < 2; ++s) {
        rhi::DestroyBuffer(ctx, mNpuSlots[s].inBuf);
        rhi::DestroyBuffer(ctx, mNpuSlots[s].outBuf);
        if (mNpuSlots[s].inNativeHandle) {
#if defined(MNR_PLATFORM_ANDROID)
            rhi::ReleaseExternalAhbHandle(mNpuSlots[s].inNativeHandle);
#elif defined(MNR_PLATFORM_IOS)
            rhi::ReleaseExternalIosSurfaceHandle(mNpuSlots[s].inNativeHandle);
#endif
            mNpuSlots[s].inNativeHandle = nullptr;
        }
        if (mNpuSlots[s].outNativeHandle) {
#if defined(MNR_PLATFORM_ANDROID)
            rhi::ReleaseExternalAhbHandle(mNpuSlots[s].outNativeHandle);
#elif defined(MNR_PLATFORM_IOS)
            rhi::ReleaseExternalIosSurfaceHandle(mNpuSlots[s].outNativeHandle);
#endif
            mNpuSlots[s].outNativeHandle = nullptr;
        }
        mNpuSlots[s].isZeroCopy = false;
        mNpuSlots[s].inReleasedToForeign = false;
        mNpuSlots[s].outReleasedToForeign = false;
    }
}

void NtcDecoder::UpdateNpuSlotDescriptors(VulkanContext& ctx) {
    VkDevice dev = ctx.GetDevice();
    for (int s = 0; s < 2; ++s) {
        if (!mNpuSlots[s].inBuf.IsValid() || !mNpuSlots[s].outBuf.IsValid()) continue;
        VkDescriptorBufferInfo packUbo{mPackUboBuf.handle, mUboStride * static_cast<VkDeviceSize>(s), sizeof(PackTileUbo)};
        VkDescriptorBufferInfo latInfo{mAllLatentsBuf.handle, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo inTen{mNpuSlots[s].inBuf.handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet pw[3] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackDescSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &packUbo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackDescSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &latInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mPackDescSets[s], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inTen, nullptr},
        };
        vkUpdateDescriptorSets(dev, 3, pw, 0, nullptr);

        VkDescriptorBufferInfo unpUbo{mUnpackUboBuf.handle, mUboStride * static_cast<VkDeviceSize>(s), sizeof(UnpackTileUbo)};
        VkDescriptorBufferInfo outTen{mNpuSlots[s].outBuf.handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet uw[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUnpackDescSets[s], 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &unpUbo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mUnpackDescSets[s], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &outTen, nullptr},
        };
        vkUpdateDescriptorSets(dev, 2, uw, 0, nullptr);
    }
}

bool NtcDecoder::EnsureNpuRuntime(VulkanContext& ctx, const NeuralRuntimeManager* runtimeMgr,
                                  int backendPref, std::string& outReason) {
    outReason.clear();
    if (!runtimeMgr) {
        outReason = "NeuralRuntimeManager unavailable";
        return false;
    }
    auto isDedicatedMobileNpu = [](NeuralBackendKind k) {
        return k == NeuralBackendKind::QualcommQnnHtp ||
               k == NeuralBackendKind::MediaTekNeuroPilot ||
               k == NeuralBackendKind::AppleCoreMlAne ||
               k == NeuralBackendKind::AndroidNnapiNpu;
    };
    if (mNpuRuntime && mNpuRuntime->IsModelLoaded()) {
        // Reuse already-compiled single-graph NPU runtime when toggling between Auto(0) and NPU(2)
        if (backendPref == mLoadedNpuBackendPref ||
            (backendPref == 0 && isDedicatedMobileNpu(mNpuRuntime->GetKind())) ||
            (backendPref == 2)) {
            mLoadedNpuBackendPref = backendPref;
            return true;
        }
    }
    DestroyNpuRuntime(ctx);

    // In Auto mode (0), avoid instantiating and discarding Desktop DirectML/CPU sessions when no
    // dedicated zero-copy mobile hardware NPU is present on this device!
    if (backendPref == 0) {
        bool hasMobileNpu = false;
        for (const auto& p : runtimeMgr->GetProbeReport()) {
            if (p.available && isDedicatedMobileNpu(p.kind)) {
                hasMobileNpu = true;
                break;
            }
        }
        if (!hasMobileNpu) {
            outReason = "Auto selected zero-copy Vulkan Compute FP16 (select 'NPU Single-Graph' for DirectML preview)";
            return false;
        }
    }

    NeuralModelPackage pkg{};
    pkg.featureId = "mobile_ntc_shared_decoder_tile256";
    pkg.onnxPath = "assets/ntc_lab/ntc/ntc_shared_decoder_tile256.onnx";
    pkg.mnrwPath = "assets/ntc_lab/ntc/ntc_shared_decoder.mnrw";
    pkg.qnnBinPath = "assets/ntc_lab/ntc/ntc_shared_decoder_qnn.bin";
    pkg.coreMlPath = "assets/ntc_lab/ntc/ntc_shared_decoder.mlmodelc";
    pkg.inputDesc = {"input", {1, 32, static_cast<int64_t>(kTileSize), static_cast<int64_t>(kTileSize)},
                     NeuralDType::Float32, NeuralTensorLayout::NCHW};
    pkg.outputDesc = {"output", {1, 8, static_cast<int64_t>(kTileSize), static_cast<int64_t>(kTileSize)},
                      NeuralDType::Float32, NeuralTensorLayout::NCHW};

    std::string fbReason;
    auto rt = runtimeMgr->CreateRuntimeForPackage(pkg, NeuralBackendKind::Auto, fbReason);
    if (!rt) {
        outReason = fbReason.empty() ? "No NPU runtime available -> GPU Compute FP16 fallback" : fbReason;
        return false;
    }

    // In Auto mode (0), use dedicated Zero-Copy Mobile Hardware NPUs (NNAPI / QNN / CoreML / NeuroPilot).
    // On Desktop / No-NPU devices, host-staged DirectML/CPU is ~7-20x slower than direct Vulkan Compute FP16
    // (zero host copy), so Auto selects fast GPU Compute FP16 while keeping DirectML explicit under NPU mode (2)!
    if (backendPref == 0 && !isDedicatedMobileNpu(rt->GetKind())) {
        rt->Unload();
        outReason = "Auto selected zero-copy Vulkan Compute FP16 (select 'NPU Single-Graph' for DirectML preview)";
        return false;
    }

    mNpuRuntime = std::move(rt);
    mLoadedNpuBackendPref = backendPref;

    NeuralTensorSpec inSpec = mNpuRuntime->GetPreferredInputSpec();
    NeuralTensorSpec outSpec = mNpuRuntime->GetPreferredOutputSpec();
    AllocateNpuTileSlots(ctx, inSpec, outSpec);

    if (mNpuRuntime->SupportsZeroCopyHandles() && mNpuSlots[0].isZeroCopy && mNpuSlots[1].isZeroCopy) {
        // Release GPU zero-filled AHB slots to VK_QUEUE_FAMILY_FOREIGN_EXT BEFORE BindZeroCopySlots smoke probe
        // so non-coherent ARM caches flush cleanly to DRAM and NNAPI never reads stale ION garbage!
        if (mSupportsForeignQueue &&
            (mNpuSlots[0].inBuf.usesForeignQueue || mNpuSlots[0].outBuf.usesForeignQueue)) {
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                std::vector<VkBufferMemoryBarrier> rels;
                rels.reserve(4);
                for (int s = 0; s < 2; ++s) {
                    if (mNpuSlots[s].inBuf.usesForeignQueue && !mNpuSlots[s].inReleasedToForeign) {
                        VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        b.dstAccessMask = 0;
                        b.srcQueueFamilyIndex = mGraphicsQueueFamily;
                        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
                        b.buffer = mNpuSlots[s].inBuf.handle;
                        b.offset = 0;
                        b.size = VK_WHOLE_SIZE;
                        rels.push_back(b);
                        mNpuSlots[s].inReleasedToForeign = true;
                    }
                    if (mNpuSlots[s].outBuf.usesForeignQueue && !mNpuSlots[s].outReleasedToForeign) {
                        VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        b.dstAccessMask = 0;
                        b.srcQueueFamilyIndex = mGraphicsQueueFamily;
                        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
                        b.buffer = mNpuSlots[s].outBuf.handle;
                        b.offset = 0;
                        b.size = VK_WHOLE_SIZE;
                        rels.push_back(b);
                        mNpuSlots[s].outReleasedToForeign = true;
                    }
                }
                if (!rels.empty()) {
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                         0, 0, nullptr, static_cast<uint32_t>(rels.size()), rels.data(), 0, nullptr);
                }
            });
        }

        std::vector<NeuralBufferView> inViews(2), outViews(2);
        for (int s = 0; s < 2; ++s) {
            inViews[s] = {mNpuSlots[s].inBuf.mapped, mNpuSlots[s].inNativeHandle,
                          mNpuSlots[s].inDesc.ByteSize(), static_cast<uint32_t>(s), mNpuSlots[s].inDesc};
            outViews[s] = {mNpuSlots[s].outBuf.mapped, mNpuSlots[s].outNativeHandle,
                           mNpuSlots[s].outDesc.ByteSize(), static_cast<uint32_t>(s), mNpuSlots[s].outDesc};
        }
        std::string bindErr;
        if (mNpuRuntime->BindZeroCopySlots(inViews, outViews, bindErr)) {
            mNpuZeroCopyBound = true;
        } else {
            MNR_LOG_WARN("NtcDecoder: zero-copy AHB bind failed (%s); falling back to FP32 NCHW staging", bindErr.c_str());
            AllocateNpuTileSlots(ctx, NeuralTensorSpec{}, NeuralTensorSpec{});
        }
    }
    return true;
}

void NtcDecoder::DestroyNpuRuntime(VulkanContext& ctx) {
    DestroyNpuTileSlots(ctx);
    if (mNpuRuntime) {
        mNpuRuntime->Unload();
        mNpuRuntime.reset();
    }
    mLoadedNpuBackendPref = -1;
}

void NtcDecoder::GenerateCacheMipmaps(VulkanContext& ctx, VkCommandBuffer cmd) {
    (void)ctx;
    BlitArrayMipchain(cmd, mCacheAlbedo);
    BlitArrayMipchain(cmd, mCacheNormal);
    BlitArrayMipchain(cmd, mCacheOrm);
}

bool NtcDecoder::DecodeViaGpuCompute(VulkanContext& ctx, uint32_t outRes, uint32_t mipLevel, bool useFp16) {
    VkPipeline pipe = (useFp16 && mDecodeFp16Pipe != VK_NULL_HANDLE) ? mDecodeFp16Pipe : mDecodeFp32Pipe;
    const bool actualFp16 = (pipe == mDecodeFp16Pipe && mDecodeFp16Pipe != VK_NULL_HANDLE);
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());

    // Populate all 12 material UBO slices up front so all 12 materials + mipchain blits run in ONE GPU submit!
    auto* uboBase = static_cast<uint8_t*>(mDecodeUboBuf.mapped);
    for (uint32_t i = 0; i < matCount; ++i) {
        const auto& m = mMaterials[i];
        DecodeTileUbo u{};
        u.tileRect[0] = 0;
        u.tileRect[1] = 0;
        u.tileRect[2] = outRes;
        u.tileRect[3] = outRes;
        u.mipAndLayer[0] = outRes;
        u.mipAndLayer[1] = mipLevel;
        u.mipAndLayer[2] = i;
        u.mipAndLayer[3] = m.g0ByteOffset;
        u.gridOffsets[0] = m.g1ByteOffset;
        u.gridOffsets[1] = m.g2ByteOffset;
        u.gridOffsets[2] = 0;
        u.gridOffsets[3] = 0;
        for (int c = 0; c < 4; ++c) {
            u.outScale0[c] = m.outScale[c];
            u.outScale1[c] = m.outScale[c + 4];
            u.outBias0[c] = m.outBias[c];
            u.outBias1[c] = m.outBias[c + 4];
        }
        std::memcpy(uboBase + mUboStride * static_cast<VkDeviceSize>(i), &u, sizeof(u));
    }
    FlushIfHostBuffer(ctx, mDecodeUboBuf);

    const uint32_t gx = (outRes + 7u) / 8u;
    const uint32_t gy = (outRes + 7u) / 8u;

    const auto t0 = std::chrono::steady_clock::now();
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        // Transition mip 0 of all 3 arrays -> GENERAL
        GpuImage* arrs[3] = {&mCacheAlbedo, &mCacheNormal, &mCacheOrm};
        VkImageMemoryBarrier bars[3]{};
        for (int i = 0; i < 3; ++i) {
            bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].image = arrs[i]->handle;
            bars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, matCount};
            bars[i].srcAccessMask = 0;
            bars[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 3, bars);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        for (uint32_t i = 0; i < matCount; ++i) {
            uint32_t dynOff = static_cast<uint32_t>(mUboStride * static_cast<VkDeviceSize>(i));
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mDecodePipeLayout,
                                    0, 1, &mDecodeDescSet, 1, &dynOff);
            vkCmdDispatch(cmd, gx, gy, 1);
        }

        // Blit full mipmaps for all 12 layers right inside the same submission
        GenerateCacheMipmaps(ctx, cmd);
    });
    const float totalMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);
    const uint32_t totalTiles = matCount * tilesPerAxis * tilesPerAxis;
    const double totalPix = static_cast<double>(matCount) * outRes * outRes;

    mStats.valid = true;
    mStats.usingNpu = false;
    mStats.usingZeroCopy = false;
    mStats.usingFp16Compute = actualFp16;
    mStats.materialCount = matCount;
    mStats.decodedRes = outRes;
    mStats.targetMip = mipLevel;
    mStats.totalTiles = totalTiles;
    mStats.totalDecodeMs = totalMs;
    mStats.avgPerMaterialMs = totalMs / static_cast<float>(std::max(1u, matCount));
    mStats.avgPerTileMs = totalMs / static_cast<float>(std::max(1u, totalTiles));
    mStats.npuInferMs = 0.0f;
    mStats.throughputMPixPerSec = (totalMs > 0.001f)
                                      ? static_cast<float>((totalPix / 1e6) / (totalMs * 1e-3))
                                      : 0.0f;
    mStats.activeBackendName = actualFp16 ? "Vulkan Compute FP16 (No-NPU)" : "Vulkan Compute FP32";
    mStats.activeDeviceDetail = ctx.GetCaps().deviceName + (actualFp16 ? " (f16vec4)" : " (fp32)");
    mStats.tensorMemoryPath = "GPU Direct SSBO -> image2DArray (Zero Host Copy)";
    return true;
}

bool NtcDecoder::DecodeViaNpuTiles(VulkanContext& ctx, NeuralJobScheduler* scheduler, uint32_t outRes, uint32_t mipLevel) {
    if (!mNpuRuntime || !mNpuRuntime->IsModelLoaded()) return false;

    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());
    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);

    struct TileWork {
        uint32_t matIdx;
        uint32_t ox;
        uint32_t oy;
    };
    std::vector<TileWork> tiles;
    tiles.reserve(static_cast<size_t>(matCount) * tilesPerAxis * tilesPerAxis);
    for (uint32_t m = 0; m < matCount; ++m) {
        for (uint32_t ty = 0; ty < tilesPerAxis; ++ty) {
            for (uint32_t tx = 0; tx < tilesPerAxis; ++tx) {
                tiles.push_back({m, tx * kTileSize, ty * kTileSize});
            }
        }
    }
    const uint32_t totalTiles = static_cast<uint32_t>(tiles.size());
    const uint32_t gx = (kTileSize + 7u) / 8u;
    const uint32_t gy = (kTileSize + 7u) / 8u;
    const uint32_t inShaderFmt = SpecToShaderFmt(mNpuSlots[0].inDesc);
    const uint32_t outShaderFmt = SpecToShaderFmt(mNpuSlots[0].outDesc);

    const auto tStart = std::chrono::steady_clock::now();

    // 1. Transition mip 0 of all 3 cache arrays to GENERAL before tile writes
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        GpuImage* arrs[3] = {&mCacheAlbedo, &mCacheNormal, &mCacheOrm};
        VkImageMemoryBarrier bars[3]{};
        for (int i = 0; i < 3; ++i) {
            bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].image = arrs[i]->handle;
            bars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, matCount};
            bars[i].srcAccessMask = 0;
            bars[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 3, bars);
    });

    auto writePackUbo = [&](int slot, const TileWork& tw) {
        const auto& mat = mMaterials[tw.matIdx];
        PackTileUbo u{};
        u.tileRect[0] = tw.ox;
        u.tileRect[1] = tw.oy;
        u.tileRect[2] = kTileSize;
        u.tileRect[3] = kTileSize;
        u.mipAndFormat[0] = outRes;
        u.mipAndFormat[1] = mipLevel;
        u.mipAndFormat[2] = inShaderFmt;
        u.mipAndFormat[3] = mat.g0ByteOffset;
        u.gridOffsets[0] = mat.g1ByteOffset;
        u.gridOffsets[1] = mat.g2ByteOffset;
        std::memcpy(static_cast<uint8_t*>(mPackUboBuf.mapped) + mUboStride * static_cast<VkDeviceSize>(slot),
                    &u, sizeof(u));
        FlushIfHostBuffer(ctx, mPackUboBuf);
    };

    auto writeUnpackUbo = [&](int slot, const TileWork& tw) {
        const auto& mat = mMaterials[tw.matIdx];
        UnpackTileUbo u{};
        u.tileRect[0] = tw.ox;
        u.tileRect[1] = tw.oy;
        u.tileRect[2] = kTileSize;
        u.tileRect[3] = kTileSize;
        u.mipAndLayer[0] = outRes;
        u.mipAndLayer[1] = outShaderFmt;
        u.mipAndLayer[2] = tw.matIdx;
        for (int c = 0; c < 4; ++c) {
            u.outScale0[c] = mat.outScale[c];
            u.outScale1[c] = mat.outScale[c + 4];
            u.outBias0[c] = mat.outBias[c];
            u.outBias1[c] = mat.outBias[c + 4];
        }
        std::memcpy(static_cast<uint8_t*>(mUnpackUboBuf.mapped) + mUboStride * static_cast<VkDeviceSize>(slot),
                    &u, sizeof(u));
        FlushIfHostBuffer(ctx, mUnpackUboBuf);
    };

    auto recordPack = [&](VkCommandBuffer cmd, int slot) {
        auto& sl = mNpuSlots[slot];
        if (sl.inBuf.usesForeignQueue && mSupportsForeignQueue && sl.inReleasedToForeign) {
            VkBufferMemoryBarrier acq{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            acq.srcAccessMask = 0;
            acq.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
            acq.dstQueueFamilyIndex = mGraphicsQueueFamily;
            acq.buffer = sl.inBuf.handle;
            acq.offset = 0;
            acq.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &acq, 0, nullptr);
            sl.inReleasedToForeign = false;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPackPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mPackPipeLayout, 0, 1, &mPackDescSets[slot], 0, nullptr);
        vkCmdDispatch(cmd, gx, gy, 1);

        VkBufferMemoryBarrier rel{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        rel.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        rel.buffer = sl.inBuf.handle;
        rel.offset = 0;
        rel.size = VK_WHOLE_SIZE;
        if (sl.inBuf.usesForeignQueue && mSupportsForeignQueue) {
            rel.dstAccessMask = 0;
            rel.srcQueueFamilyIndex = mGraphicsQueueFamily;
            rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 1, &rel, 0, nullptr);
            sl.inReleasedToForeign = true;
        } else {
            rel.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            rel.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &rel, 0, nullptr);
        }
    };

    auto recordUnpack = [&](VkCommandBuffer cmd, int slot) {
        auto& sl = mNpuSlots[slot];
        VkBufferMemoryBarrier acq{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        acq.buffer = sl.outBuf.handle;
        acq.offset = 0;
        acq.size = VK_WHOLE_SIZE;
        if (sl.outBuf.usesForeignQueue && mSupportsForeignQueue) {
            acq.srcAccessMask = 0;
            acq.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
            acq.dstQueueFamilyIndex = mGraphicsQueueFamily;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &acq, 0, nullptr);
            sl.outReleasedToForeign = false;
        } else {
            acq.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            acq.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            acq.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            acq.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &acq, 0, nullptr);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mUnpackPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mUnpackPipeLayout, 0, 1, &mUnpackDescSets[slot], 0, nullptr);
        vkCmdDispatch(cmd, gx, gy, 1);

        if (sl.outBuf.usesForeignQueue && mSupportsForeignQueue) {
            VkBufferMemoryBarrier rel{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            rel.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            rel.dstAccessMask = 0;
            rel.srcQueueFamilyIndex = mGraphicsQueueFamily;
            rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
            rel.buffer = sl.outBuf.handle;
            rel.offset = 0;
            rel.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 1, &rel, 0, nullptr);
            sl.outReleasedToForeign = true;
        }
    };

    // Double-buffered GPU/NPU overlap across all tiles:
    //   While NPU infers tile k on slot (k & 1), GPU concurrently packs tile (k+1) into slot ((k+1) & 1)!
    double accumNpuMs = 0.0;
    bool inferOk = true;
    std::string inferErr;

    // Prime slot 0 with tile 0
    if (totalTiles > 0) {
        writePackUbo(0, tiles[0]);
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            // If zero-copy AHB, release both output buffers to FOREIGN before first NPU write
            for (int s = 0; s < 2; ++s) {
                if (mNpuSlots[s].outBuf.usesForeignQueue && mSupportsForeignQueue && !mNpuSlots[s].outReleasedToForeign) {
                    VkBufferMemoryBarrier rel{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    rel.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    rel.dstAccessMask = 0;
                    rel.srcQueueFamilyIndex = mGraphicsQueueFamily;
                    rel.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
                    rel.buffer = mNpuSlots[s].outBuf.handle;
                    rel.offset = 0;
                    rel.size = VK_WHOLE_SIZE;
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                         0, 0, nullptr, 1, &rel, 0, nullptr);
                    mNpuSlots[s].outReleasedToForeign = true;
                }
            }
            recordPack(cmd, 0);
        });
        InvalidateIfHostBuffer(ctx, mNpuSlots[0].inBuf);
    }

    for (uint32_t k = 0; k < totalTiles && inferOk; ++k) {
        const int curSlot = static_cast<int>(k & 1u);
        const int nextSlot = curSlot ^ 1;
        const bool hasNext = (k + 1u < totalTiles);
        const bool hasPrev = (k > 0u);

        float curNpuMs = -1.0f;
        std::string curErr;
        auto runCurNpu = [&]() {
            NeuralBufferView inV{mNpuSlots[curSlot].inBuf.mapped, mNpuSlots[curSlot].inNativeHandle,
                                 mNpuSlots[curSlot].inDesc.ByteSize(), static_cast<uint32_t>(curSlot),
                                 mNpuSlots[curSlot].inDesc};
            NeuralBufferView outV{mNpuSlots[curSlot].outBuf.mapped, mNpuSlots[curSlot].outNativeHandle,
                                  mNpuSlots[curSlot].outDesc.ByteSize(), static_cast<uint32_t>(curSlot),
                                  mNpuSlots[curSlot].outDesc};
            curNpuMs = mNpuRuntime->InferBuffersSync(inV, outV, curErr);
        };

        // Launch NPU on curSlot asynchronously while GPU runs unpack(prev on nextSlot) + pack(next on nextSlot)!
        uint64_t tok = 0;
        if (scheduler && scheduler->IsRunning() && (hasNext || hasPrev)) {
            tok = scheduler->Submit(runCurNpu, NeuralJobPriority::Low);
            if (hasPrev) {
                FlushIfHostBuffer(ctx, mNpuSlots[nextSlot].outBuf);
                writeUnpackUbo(nextSlot, tiles[k - 1u]);
            }
            if (hasNext) {
                writePackUbo(nextSlot, tiles[k + 1u]);
            }
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                if (hasPrev) recordUnpack(cmd, nextSlot);
                if (hasNext) recordPack(cmd, nextSlot);
            });
            if (hasNext) InvalidateIfHostBuffer(ctx, mNpuSlots[nextSlot].inBuf);
            scheduler->WaitJob(tok);
        } else {
            runCurNpu();
            if (hasPrev) {
                FlushIfHostBuffer(ctx, mNpuSlots[nextSlot].outBuf);
                writeUnpackUbo(nextSlot, tiles[k - 1u]);
            }
            if (hasNext) {
                writePackUbo(nextSlot, tiles[k + 1u]);
            }
            if (hasPrev || hasNext) {
                ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                    if (hasPrev) recordUnpack(cmd, nextSlot);
                    if (hasNext) recordPack(cmd, nextSlot);
                });
                if (hasNext) InvalidateIfHostBuffer(ctx, mNpuSlots[nextSlot].inBuf);
            }
        }

        if (curNpuMs < 0.0f) {
            inferOk = false;
            inferErr = curErr;
            break;
        }
        accumNpuMs += static_cast<double>(curNpuMs);
    }

    if (!inferOk) {
        MNR_LOG_WARN("NtcDecoder: NPU Single-Graph tile inference failed (%s)", inferErr.c_str());
        return false;
    }

    // Unpack the final tile + generate full mipmaps across all 12 layers in ONE submit!
    if (totalTiles > 0) {
        const int lastSlot = static_cast<int>((totalTiles - 1u) & 1u);
        FlushIfHostBuffer(ctx, mNpuSlots[lastSlot].outBuf);
        writeUnpackUbo(lastSlot, tiles[totalTiles - 1u]);
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            recordUnpack(cmd, lastSlot);
            GenerateCacheMipmaps(ctx, cmd);
        });
    }

    const float totalMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tStart).count();
    const double totalPix = static_cast<double>(matCount) * outRes * outRes;

    mStats.valid = true;
    mStats.usingNpu = true;
    mStats.usingZeroCopy = mNpuZeroCopyBound;
    mStats.usingFp16Compute = false;
    mStats.materialCount = matCount;
    mStats.decodedRes = outRes;
    mStats.targetMip = mipLevel;
    mStats.totalTiles = totalTiles;
    mStats.totalDecodeMs = totalMs;
    mStats.avgPerMaterialMs = totalMs / static_cast<float>(std::max(1u, matCount));
    mStats.avgPerTileMs = totalMs / static_cast<float>(std::max(1u, totalTiles));
    mStats.npuInferMs = static_cast<float>(accumNpuMs);
    mStats.throughputMPixPerSec = (totalMs > 0.001f)
                                      ? static_cast<float>((totalPix / 1e6) / (totalMs * 1e-3))
                                      : 0.0f;
    mStats.activeBackendName = mNpuRuntime->GetName();
    mStats.activeDeviceDetail = mNpuRuntime->GetActiveDeviceDetail();
    mStats.tensorMemoryPath = DescribeNtcTensorPath(mNpuSlots[0].inDesc, mNpuZeroCopyBound);
    return true;
}

bool NtcDecoder::DecodeAllMaterials(VulkanContext& ctx,
                                    const NeuralRuntimeManager* runtimeMgr,
                                    NeuralJobScheduler* scheduler,
                                    int backendPref,
                                    int targetMip,
                                    bool allowFp16Compute) {
    if (!mInitialized || mMaterials.empty()) return false;

    const uint32_t mip = static_cast<uint32_t>(std::clamp(targetMip, 0, 2));
    const uint32_t outRes = 1024u >> mip;
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());

    if (!AllocateCacheArrays(ctx, outRes, matCount)) {
        return false;
    }

    mStats = NtcDecodeStats{};
    mStats.diskBytes = mTotalDiskBytes;
    mStats.sharedWeightsBytes = mSharedWeightsFileBytes;
    auto arrayVramBytes = [](const GpuImage& img, size_t bpp) -> size_t {
        size_t total = 0;
        uint32_t w = img.extent.width;
        uint32_t h = img.extent.height;
        for (uint32_t m = 0; m < img.mipLevels; ++m) {
            total += static_cast<size_t>(w) * h * bpp * img.arrayLayers;
            w = std::max(1u, w >> 1u);
            h = std::max(1u, h >> 1u);
        }
        return total;
    };
    mStats.cacheVramBytes = arrayVramBytes(mCacheAlbedo, 4u) +
                            arrayVramBytes(mCacheNormal, 2u) +
                            arrayVramBytes(mCacheOrm, 4u);

    bool decoded = false;
    std::string fbReason;

    // backendPref: 0=Auto(NPU->GPU FP16), 1=GPU FP16(No-NPU), 2=NPU Single-Graph, 3=GPU FP32
    const bool wantsNpu = (backendPref == 0 || backendPref == 2);
    if (!wantsNpu) {
        // Release resident NPU session + ping-pong tile buffers when user switches to GPU Compute
        DestroyNpuRuntime(ctx);
    } else if (EnsureNpuRuntime(ctx, runtimeMgr, backendPref, fbReason)) {
        decoded = DecodeViaNpuTiles(ctx, scheduler, outRes, mip);
        if (!decoded) {
            fbReason = "NPU tile execution failed -> auto-fallback to Vulkan Compute";
            DestroyNpuRuntime(ctx);
        }
    }

    if (!decoded) {
        const bool useFp16 = (backendPref != 3) && allowFp16Compute && (mDecodeFp16Pipe != VK_NULL_HANDLE);
        decoded = DecodeViaGpuCompute(ctx, outRes, mip, useFp16);
        mStats.fallbackReason = fbReason;
    }

    if (decoded) {
        MNR_LOG_INFO("NTC Cold-Start Decode [%ux%u Mip%u x %u mats = %u tiles]: %.1f ms total (%.2f ms/mat, %.1f MPix/s, npuInfer=%.1f ms, zc=%d) | Backend=%s (%s) | Disk=%.2f MB | CacheVRAM=%.2f MB",
                     outRes, outRes, mip, matCount, mStats.totalTiles,
                     mStats.totalDecodeMs, mStats.avgPerMaterialMs, mStats.throughputMPixPerSec,
                     mStats.npuInferMs, mStats.usingZeroCopy ? 1 : 0,
                     mStats.activeBackendName.c_str(), mStats.activeDeviceDetail.c_str(),
                     static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0));
    }
    return decoded;
}

void NtcDecoder::Destroy(VulkanContext& ctx) {
    DestroyNpuRuntime(ctx);
    DestroyCacheArrays(ctx);
    DestroyComputePipelines(ctx);
    rhi::DestroyBuffer(ctx, mAllLatentsBuf);
    rhi::DestroyBuffer(ctx, mSharedWeightsBuf);
    rhi::DestroyBuffer(ctx, mDecodeUboBuf);
    rhi::DestroyBuffer(ctx, mPackUboBuf);
    rhi::DestroyBuffer(ctx, mUnpackUboBuf);
    mMaterials.clear();
    mTotalDiskBytes = 0;
    mSharedWeightsFileBytes = 0;
    mStats = NtcDecodeStats{};
    mInitialized = false;
}

} // namespace mnr
