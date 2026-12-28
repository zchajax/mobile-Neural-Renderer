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

    // Mips 1..mips-1: UNDEFINED -> TRANSFER_DST_OPTIMAL (order after prior compute/transfer reads on reused scratch)
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, mips - 1u, 0, layers};
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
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

bool LoadFlatWeights(const std::string& path,
                     const char* const* names,
                     const size_t* sizes,
                     int count,
                     size_t expectedTotal,
                     std::vector<float>& outFlat,
                     size_t& outFileBytes) {
    outFlat.clear();
    outFileBytes = 0;
    std::vector<uint8_t> rawBytes;
    if (!FileSystem::ReadBinary(path, rawBytes)) {
        return false;
    }
    outFileBytes = rawBytes.size();

    std::unordered_map<std::string, std::vector<float>> weightTensors;
    if (!NeuralWeightBank::LoadNamedMnrwTensors(path, weightTensors)) {
        return false;
    }
    outFlat.reserve(expectedTotal);
    for (int i = 0; i < count; ++i) {
        auto it = weightTensors.find(names[i]);
        if (it == weightTensors.end() || it->second.size() != sizes[i]) {
            return false;
        }
        for (float v : it->second) {
            if (!std::isfinite(v)) return false;
        }
        outFlat.insert(outFlat.end(), it->second.begin(), it->second.end());
    }
    return outFlat.size() == expectedTotal;
}

} // namespace

bool NtcDecoder::Initialize(VulkanContext& ctx, const std::vector<std::string>& materialSlots) {
    Destroy(ctx);
    if (materialSlots.empty()) return false;
    const auto tInit0 = std::chrono::steady_clock::now();

    // Check RG8 storage support (required for NTC-Streaming / NTC-Transcode compute tile decode,
    // NOT required for Zero-Cache NTC-Inline fragment shader!).
    VkFormatProperties rgProps{};
    vkGetPhysicalDeviceFormatProperties(ctx.GetPhysicalDevice(), VK_FORMAT_R8G8_UNORM, &rgProps);
    mHasRg8Storage = ctx.GetCaps().supportsStorageImageExtendedFormats &&
                     ((rgProps.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0);
    if (!mHasRg8Storage) {
        MNR_LOG_WARN("NtcDecoder: device lacks StorageImageExtendedFormats or R8G8_UNORM STORAGE_IMAGE_BIT; "
                     "only NTC-Inline zero-cache shader mode will be available");
    }

    mSupportsForeignQueue = ctx.GetCaps().supportsExternalMemoryForeign;
    mGraphicsQueueFamily = ctx.GetGraphicsQueueFamily();

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.GetPhysicalDevice(), &props);
    const VkDeviceSize align = std::max<VkDeviceSize>(props.limits.minUniformBufferOffsetAlignment, 64u);
    auto alignUp = [align](VkDeviceSize sz) { return ((sz + align - 1u) / align) * align; };
    mUboStride = alignUp(std::max<VkDeviceSize>(sizeof(DecodeTileUbo), 128u));

    // 1. Load primary shared 4-layer 64-wide Residual MLP weights (.mnrw)
    const std::string mnrwPath = "assets/ntc_lab/ntc/ntc_shared_decoder.mnrw";
    static constexpr const char* kNames[8] = {"W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"};
    static constexpr size_t kSizes[8] = {2048, 64, 4096, 64, 4096, 64, 512, 8};
    std::vector<float> flatWeights;
    if (!LoadFlatWeights(mnrwPath, kNames, kSizes, 8, kSharedWeightFloats, flatWeights, mSharedWeightsFileBytes)) {
        MNR_LOG_WARN("NtcDecoder: missing or invalid shared decoder weights %s", mnrwPath.c_str());
        return false;
    }

    // 1b. Optionally load distilled Fast 32-wide Mobile Inline weights (2,304 vs 10,752 = 4.67x fewer MACs/px on exact same .mntc)
    const std::string fastPath = "assets/ntc_lab/ntc/ntc_shared_decoder_fast32.mnrw";
    static constexpr const char* kFastNames[6] = {"W1", "b1", "W2", "b2", "W3", "b3"};
    static constexpr size_t kFastSizes[6] = {1024, 32, 1024, 32, 256, 8};
    std::vector<float> fastWeights;
    const bool hasFastWeights = LoadFlatWeights(fastPath, kFastNames, kFastSizes, 6,
                                                kFast32WeightFloats, fastWeights, mFastWeightsFileBytes);

    // 2. Load & validate all .mntc material latent pyramids into one contiguous GPU SSBO
    std::vector<uint8_t> combinedLatents;
    combinedLatents.reserve(materialSlots.size() * kPayloadBytes);
    std::vector<MaterialMetaGpu> matMetaGpu;
    matMetaGpu.reserve(materialSlots.size());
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

        MaterialMetaGpu mg{};
        mg.gridOffsets[0] = entry.g0ByteOffset;
        mg.gridOffsets[1] = entry.g1ByteOffset;
        mg.gridOffsets[2] = entry.g2ByteOffset;
        mg.gridOffsets[3] = 0u;
        for (int c = 0; c < 4; ++c) {
            mg.outScale0[c] = entry.outScale[c];
            mg.outScale1[c] = entry.outScale[c + 4];
            mg.outBias0[c] = entry.outBias[c];
            mg.outBias1[c] = entry.outBias[c + 4];
        }
        matMetaGpu.push_back(mg);
        mMaterials.push_back(std::move(entry));
    }

    mAllLatentsBuf = rhi::CreateDeviceBufferWithData(
        ctx, combinedLatents.data(), combinedLatents.size(),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "NTC_AllLatentsINT4");
    mSharedWeightsBuf = rhi::CreateDeviceBufferWithData(
        ctx, flatWeights.data(), flatWeights.size() * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "NTC_SharedDecoderWeights");
    if (hasFastWeights) {
        mFastWeightsBuf = rhi::CreateDeviceBufferWithData(
            ctx, fastWeights.data(), fastWeights.size() * sizeof(float),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "NTC_Fast32DecoderWeights");
    }
    mMatMetaBuf = rhi::CreateDeviceBufferWithData(
        ctx, matMetaGpu.data(), matMetaGpu.size() * sizeof(MaterialMetaGpu),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "NTC_MaterialMetaGpu");

    // Dynamic UBO rings
    const VkDeviceSize decodeUboBytes = mUboStride * std::max<size_t>(mMaterials.size(), 1u);
    mDecodeUboBuf = rhi::CreateBuffer(ctx, decodeUboBytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_DecodeTileUbo");
    mPackUboBuf = rhi::CreateBuffer(ctx, mUboStride * 2u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                    VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_PackTileUbo");
    mUnpackUboBuf = rhi::CreateBuffer(ctx, mUboStride * 2u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_UnpackTileUbo");
    mTranscodeUboBuf = rhi::CreateBuffer(ctx, mUboStride * 12u, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                         VMA_MEMORY_USAGE_CPU_TO_GPU, true, "NTC_TranscodeMipUbo");
    mNearestClampSampler = rhi::CreateSampler(ctx, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    if (!CreateComputePipelines(ctx)) {
        Destroy(ctx);
        return false;
    }

    mInitialized = true;
    mLatentsResident = true;
    mAssetInitMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tInit0).count();
    MNR_LOG_INFO("NtcDecoder initialized in %.1f ms: %zu unified .mntc materials (%.2f MiB disk | 64w=%.1f KiB, fast32=%s | ETC2=%d BC=%d)",
                 mAssetInitMs,
                 mMaterials.size(),
                 static_cast<double>(mTotalDiskBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mSharedWeightsFileBytes) / 1024.0,
                 hasFastWeights ? "OK" : "none",
                 ctx.GetCaps().supportsEtc2 ? 1 : 0,
                 ctx.GetCaps().supportsBc ? 1 : 0);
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

    if (mHasRg8Storage) {
        mDecodeFp32Pipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_decode_tile.comp.spv", mDecodePipeLayout);
        std::vector<uint8_t> fp16SpvProbe;
        if (ctx.GetCaps().supportsFloat16 && FileSystem::ReadBinary("shaders/ntc_decode_tile_fp16.comp.spv", fp16SpvProbe)) {
            mDecodeFp16Pipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_decode_tile_fp16.comp.spv", mDecodePipeLayout);
        }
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
    if (mHasRg8Storage) {
        mUnpackPipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_unpack_tile.comp.spv", mUnpackPipeLayout);
    }

    // 4. Real-Time GPU Online Block Transcoder layout (Mobile ETC2+EAC / Desktop BC1+BC5)
    VkDescriptorSetLayoutBinding trB[7]{};
    trB[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    trB[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    trB[2] = {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    trB[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    trB[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    trB[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    trB[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo tdsl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 7, trB};
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(dev, &tdsl, nullptr, &mTranscodeDescLayout));
    mTranscodePipeLayout = rhi::CreatePipelineLayout(ctx, {mTranscodeDescLayout}, {});
    std::vector<uint8_t> spvProbe;
    if (ctx.GetCaps().supportsEtc2 && FileSystem::ReadBinary("shaders/ntc_transcode_etc2.comp.spv", spvProbe)) {
        mTranscodeEtc2Pipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_transcode_etc2.comp.spv", mTranscodePipeLayout);
    }
    if (ctx.GetCaps().supportsBc && FileSystem::ReadBinary("shaders/ntc_transcode_bc.comp.spv", spvProbe)) {
        mTranscodeBcPipe = rhi::CreateComputePipeline(ctx, "shaders/ntc_transcode_bc.comp.spv", mTranscodePipeLayout);
    }

    // Shared descriptor pool for 1 decode + 2 pack + 2 unpack + 1 transcode sets
    VkDescriptorPoolSize poolSizes[5] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 4},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 6},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 14},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 12},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 8;
    dpci.poolSizeCount = 5;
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

    VkDescriptorSetAllocateInfo tai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, mDescPool, 1, &mTranscodeDescLayout};
    MNR_VK_CHECK(vkAllocateDescriptorSets(dev, &tai, &mTranscodeDescSet));

    // Bind static buffers into decode set (images are bound dynamically to cache or scratch)
    VkDescriptorBufferInfo decUboInfo{mDecodeUboBuf.handle, 0, sizeof(DecodeTileUbo)};
    VkDescriptorBufferInfo latInfo{mAllLatentsBuf.handle, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo wInfo{mSharedWeightsBuf.handle, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo trUboInfo{mTranscodeUboBuf.handle, 0, sizeof(TranscodeUbo)};
    VkWriteDescriptorSet writes[4]{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDecodeDescSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &decUboInfo, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDecodeDescSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &latInfo, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mDecodeDescSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &wInfo, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mTranscodeDescSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &trUboInfo, nullptr};
    vkUpdateDescriptorSets(dev, 4, writes, 0, nullptr);

    return !mHasRg8Storage ||
           (mDecodeFp32Pipe != VK_NULL_HANDLE && mPackPipe != VK_NULL_HANDLE && mUnpackPipe != VK_NULL_HANDLE);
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

    if (mTranscodeEtc2Pipe) { vkDestroyPipeline(dev, mTranscodeEtc2Pipe, nullptr); mTranscodeEtc2Pipe = VK_NULL_HANDLE; }
    if (mTranscodeBcPipe) { vkDestroyPipeline(dev, mTranscodeBcPipe, nullptr); mTranscodeBcPipe = VK_NULL_HANDLE; }
    if (mTranscodePipeLayout) { vkDestroyPipelineLayout(dev, mTranscodePipeLayout, nullptr); mTranscodePipeLayout = VK_NULL_HANDLE; }
    if (mTranscodeDescLayout) { vkDestroyDescriptorSetLayout(dev, mTranscodeDescLayout, nullptr); mTranscodeDescLayout = VK_NULL_HANDLE; }

    if (mDescPool) { vkDestroyDescriptorPool(dev, mDescPool, nullptr); mDescPool = VK_NULL_HANDLE; }
    mDecodeDescSet = VK_NULL_HANDLE;
    mPackDescSets[0] = mPackDescSets[1] = VK_NULL_HANDLE;
    mUnpackDescSets[0] = mUnpackDescSets[1] = VK_NULL_HANDLE;
    mTranscodeDescSet = VK_NULL_HANDLE;
}

bool NtcDecoder::AllocateCacheArrays(VulkanContext& ctx, uint32_t outRes, uint32_t layerCount) {
    if (mCacheValid && mCacheRes == outRes && mCacheLayers == layerCount) {
        UpdateDecodeOutputViews(ctx, mStorageAlbedoView, mStorageNormalView, mStorageOrmView);
        return true;
    }
    DestroyCacheArrays(ctx);
    if (!mHasRg8Storage) {
        MNR_LOG_ERROR("NtcDecoder: device lacks StorageImageExtendedFormats / R8G8_UNORM STORAGE_IMAGE_BIT");
        return false;
    }

    VkDevice dev = ctx.GetDevice();
    VkPhysicalDevice phys = ctx.GetPhysicalDevice();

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
    UpdateDecodeOutputViews(ctx, mStorageAlbedoView, mStorageNormalView, mStorageOrmView);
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

void NtcDecoder::DestroyTranscodeArrays(VulkanContext& ctx) {
    rhi::DestroyImage(ctx, mTranscodeAlbedo);
    rhi::DestroyImage(ctx, mTranscodeNormal);
    rhi::DestroyImage(ctx, mTranscodeOrm);
    mTranscodeValid = false;
    mTranscodeRes = 0;
    mTranscodeLayers = 0;
}

void NtcDecoder::UpdateDecodeOutputViews(VulkanContext& ctx,
                                         VkImageView albView,
                                         VkImageView norView,
                                         VkImageView ormView) {
    if (mDecodeDescSet == VK_NULL_HANDLE || !albView || !norView || !ormView) return;
    VkDevice dev = ctx.GetDevice();
    VkDescriptorImageInfo imgs[3] = {
        {VK_NULL_HANDLE, albView, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, norView, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ormView, VK_IMAGE_LAYOUT_GENERAL},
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

bool NtcDecoder::CreateScratchTarget(VulkanContext& ctx, uint32_t outRes, ScratchMaterialTarget& out) {
    DestroyScratchTarget(ctx, out);
    VkDevice dev = ctx.GetDevice();
    VkPhysicalDevice phys = ctx.GetPhysicalDevice();

    auto makeLayer1 = [&](VkFormat createFmt, VkFormat sampleViewFmt, VkFormat storageViewFmt,
                          VkImageCreateFlags flags, const char* name,
                          GpuImage& img, VkImageView& outStorageView, VkImageView* outExtraUnormSample) -> bool {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(phys, createFmt, &fp);
        const bool canBlit = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
                             (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                             (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
        const uint32_t mipLevels = (canBlit && outRes > 1u)
                                       ? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(outRes)))) + 1u)
                                       : 1u;
        img.format = sampleViewFmt;
        img.extent = {outRes, outRes};
        img.mipLevels = mipLevels;
        img.arrayLayers = 1;
        img.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        img.layout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags = flags;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = createFmt;
        ici.extent = {outRes, outRes, 1};
        ici.mipLevels = mipLevels;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
        MNR_VK_CHECK(vmaCreateImage(ctx.GetAllocator(), &ici, &aci, &img.handle, &img.allocation, nullptr));

        VkImageViewUsageCreateInfo sampleUsage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                                               VK_IMAGE_USAGE_SAMPLED_BIT};
        VkImageViewCreateInfo siv{};
        siv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        siv.pNext = &sampleUsage;
        siv.image = img.handle;
        siv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        siv.format = sampleViewFmt;
        siv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 1};
        MNR_VK_CHECK(vkCreateImageView(dev, &siv, nullptr, &img.view));

        if (outExtraUnormSample) {
            VkImageViewCreateInfo uiv = siv;
            uiv.format = VK_FORMAT_R8G8B8A8_UNORM;
            MNR_VK_CHECK(vkCreateImageView(dev, &uiv, nullptr, outExtraUnormSample));
        }

        VkImageViewUsageCreateInfo storageUsage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr,
                                                VK_IMAGE_USAGE_STORAGE_BIT};
        VkImageViewCreateInfo stv{};
        stv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        stv.pNext = &storageUsage;
        stv.image = img.handle;
        stv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        stv.format = storageViewFmt;
        stv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        MNR_VK_CHECK(vkCreateImageView(dev, &stv, nullptr, &outStorageView));

        if (name) {
            ctx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(img.handle), name);
        }
        return true;
    };

    // Scratch albedo is SRGB mutable so mipmap blits filter in true linear light, while albUnormSampleView
    // lets the GPU ETC2/BC1 compressor read exact sRGB [0..1] bytes directly with zero round-trip loss!
    if (!makeLayer1(VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
                    "NTC_ScratchAlbedo", out.albedo, out.albStorageView, &out.albUnormSampleView) ||
        !makeLayer1(VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM,
                    0, "NTC_ScratchNormal", out.normal, out.norStorageView, nullptr) ||
        !makeLayer1(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                    0, "NTC_ScratchOrm", out.orm, out.ormStorageView, nullptr)) {
        DestroyScratchTarget(ctx, out);
        return false;
    }
    return true;
}

void NtcDecoder::DestroyScratchTarget(VulkanContext& ctx, ScratchMaterialTarget& s) {
    VkDevice dev = ctx.GetDevice();
    if (s.albUnormSampleView) { vkDestroyImageView(dev, s.albUnormSampleView, nullptr); s.albUnormSampleView = VK_NULL_HANDLE; }
    if (s.albStorageView) { vkDestroyImageView(dev, s.albStorageView, nullptr); s.albStorageView = VK_NULL_HANDLE; }
    if (s.norStorageView) { vkDestroyImageView(dev, s.norStorageView, nullptr); s.norStorageView = VK_NULL_HANDLE; }
    if (s.ormStorageView) { vkDestroyImageView(dev, s.ormStorageView, nullptr); s.ormStorageView = VK_NULL_HANDLE; }
    rhi::DestroyImage(ctx, s.albedo);
    rhi::DestroyImage(ctx, s.normal);
    rhi::DestroyImage(ctx, s.orm);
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
    if (mNpuRuntime && mNpuRuntime->IsModelLoaded()) {
        if (backendPref == mLoadedNpuBackendPref ||
            (backendPref == 0 && IsDedicatedHardwareNpuKind(mNpuRuntime->GetKind())) ||
            (backendPref == 2)) {
            mLoadedNpuBackendPref = backendPref;
            return true;
        }
    }
    DestroyNpuRuntime(ctx);

    if (backendPref == 0) {
        bool hasMobileNpu = false;
        for (const auto& p : runtimeMgr->GetProbeReport()) {
            if (p.available && IsDedicatedHardwareNpuKind(p.kind)) {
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

    if (backendPref == 0 && !IsDedicatedHardwareNpuKind(rt->GetKind())) {
        rt->Unload();
        outReason = "Auto selected zero-copy Vulkan Compute FP16 (select 'NPU Single-Graph' for DirectML preview)";
        return false;
    }

    if (backendPref == 2 && rt->GetKind() == NeuralBackendKind::OnnxRuntimeCpu) {
        outReason = "Requested NPU/DirectML unavailable -> downgraded to ONNX Runtime CPU";
    }

    mNpuRuntime = std::move(rt);
    mLoadedNpuBackendPref = backendPref;

    NeuralTensorSpec inSpec = mNpuRuntime->GetPreferredInputSpec();
    NeuralTensorSpec outSpec = mNpuRuntime->GetPreferredOutputSpec();
    AllocateNpuTileSlots(ctx, inSpec, outSpec);

    if (mNpuRuntime->SupportsZeroCopyHandles() && mNpuSlots[0].isZeroCopy && mNpuSlots[1].isZeroCopy) {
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
    if (pipe == VK_NULL_HANDLE) return false;
    const bool actualFp16 = (pipe == mDecodeFp16Pipe && mDecodeFp16Pipe != VK_NULL_HANDLE);
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());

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

    VkQueryPool tsPool = VK_NULL_HANDLE;
    const bool useTs = ctx.GetCaps().supportsTimestampQueries;
    if (useTs) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 3u, 0};
        if (vkCreateQueryPool(ctx.GetDevice(), &qci, nullptr, &tsPool) != VK_SUCCESS) {
            tsPool = VK_NULL_HANDLE;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        if (tsPool) vkCmdResetQueryPool(cmd, tsPool, 0, 3u);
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

        if (tsPool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 0u);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        for (uint32_t i = 0; i < matCount; ++i) {
            uint32_t dynOff = static_cast<uint32_t>(mUboStride * static_cast<VkDeviceSize>(i));
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mDecodePipeLayout,
                                    0, 1, &mDecodeDescSet, 1, &dynOff);
            vkCmdDispatch(cmd, gx, gy, 1);
        }
        if (tsPool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 1u);

        GenerateCacheMipmaps(ctx, cmd);
        if (tsPool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 2u);
    });
    const float totalMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();

    bool gotStageTs = false;
    float gpuDecMs = -1.0f;
    float gpuMipMs = -1.0f;
    if (tsPool) {
        uint64_t ts[3]{};
        if (vkGetQueryPoolResults(ctx.GetDevice(), tsPool, 0, 3u, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0] && ts[2] >= ts[1]) {
            const double nsToMs = static_cast<double>(ctx.GetCaps().timestampPeriodNs) * 1e-6;
            gpuDecMs = static_cast<float>(static_cast<double>(ts[1] - ts[0]) * nsToMs);
            gpuMipMs = static_cast<float>(static_cast<double>(ts[2] - ts[1]) * nsToMs);
            gotStageTs = true;
        }
        vkDestroyQueryPool(ctx.GetDevice(), tsPool, nullptr);
    }

    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);
    const uint32_t totalTiles = matCount * tilesPerAxis * tilesPerAxis;
    const double totalPix = static_cast<double>(matCount) * outRes * outRes;

    mStats.valid = true;
    mStats.usingNpu = false;
    mStats.usingHardwareNpu = false;
    mStats.usingZeroCopy = false;
    mStats.usingFp16Compute = actualFp16;
    mStats.isHardwareCompressedCache = false;
    mStats.isInlineZeroCache = false;
    mStats.hasStageBreakdown = gotStageTs;
    mStats.stageTimingFromGpuTimestamps = gotStageTs;
    mStats.materialCount = matCount;
    mStats.decodedRes = outRes;
    mStats.targetMip = mipLevel;
    mStats.totalTiles = totalTiles;
    mStats.totalDecodeMs = totalMs;
    mStats.decodeOnlyMs = gotStageTs ? gpuDecMs : -1.0f;
    mStats.mipGenOnlyMs = gotStageTs ? gpuMipMs : -1.0f;
    mStats.transcodeOnlyMs = 0.0f;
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
    if (!mNpuRuntime || !mNpuRuntime->IsModelLoaded() || mUnpackPipe == VK_NULL_HANDLE) return false;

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

    double accumNpuMs = 0.0;
    bool inferOk = true;
    std::string inferErr;

    if (totalTiles > 0) {
        writePackUbo(0, tiles[0]);
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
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
    mStats.usingHardwareNpu = IsDedicatedHardwareNpuKind(mNpuRuntime->GetKind());
    mStats.usingZeroCopy = mNpuZeroCopyBound;
    mStats.usingFp16Compute = false;
    mStats.isHardwareCompressedCache = false;
    mStats.isInlineZeroCache = false;
    mStats.hasStageBreakdown = false;
    mStats.stageTimingFromGpuTimestamps = false;
    mStats.materialCount = matCount;
    mStats.decodedRes = outRes;
    mStats.targetMip = mipLevel;
    mStats.totalTiles = totalTiles;
    mStats.totalDecodeMs = totalMs;
    mStats.decodeOnlyMs = totalMs;
    mStats.mipGenOnlyMs = -1.0f;
    mStats.transcodeOnlyMs = 0.0f;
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

bool NtcDecoder::DecodeSingleMaterialToScratch(VulkanContext& ctx,
                                               NeuralJobScheduler* scheduler,
                                               uint32_t matIdx,
                                               uint32_t outRes,
                                               uint32_t mipLevel,
                                               bool useNpu,
                                               bool useFp16,
                                               ScratchMaterialTarget& scratch,
                                               double& ioNpuMs) {
    const auto& m = mMaterials[matIdx];

    if (!useNpu) {
        VkPipeline pipe = (useFp16 && mDecodeFp16Pipe != VK_NULL_HANDLE) ? mDecodeFp16Pipe : mDecodeFp32Pipe;
        if (pipe == VK_NULL_HANDLE) return false;

        DecodeTileUbo u{};
        u.tileRect[0] = 0;
        u.tileRect[1] = 0;
        u.tileRect[2] = outRes;
        u.tileRect[3] = outRes;
        u.mipAndLayer[0] = outRes;
        u.mipAndLayer[1] = mipLevel;
        u.mipAndLayer[2] = 0u; // Scratch is 1-layer!
        u.mipAndLayer[3] = m.g0ByteOffset;
        u.gridOffsets[0] = m.g1ByteOffset;
        u.gridOffsets[1] = m.g2ByteOffset;
        for (int c = 0; c < 4; ++c) {
            u.outScale0[c] = m.outScale[c];
            u.outScale1[c] = m.outScale[c + 4];
            u.outBias0[c] = m.outBias[c];
            u.outBias1[c] = m.outBias[c + 4];
        }
        std::memcpy(mDecodeUboBuf.mapped, &u, sizeof(u));
        FlushIfHostBuffer(ctx, mDecodeUboBuf);

        const uint32_t gx = (outRes + 7u) / 8u;
        const uint32_t gy = (outRes + 7u) / 8u;
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            GpuImage* arrs[3] = {&scratch.albedo, &scratch.normal, &scratch.orm};
            VkImageMemoryBarrier bars[3]{};
            for (int i = 0; i < 3; ++i) {
                bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bars[i].image = arrs[i]->handle;
                bars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                bars[i].srcAccessMask = 0;
                bars[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 3, bars);

            uint32_t dynOff = 0u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mDecodePipeLayout,
                                    0, 1, &mDecodeDescSet, 1, &dynOff);
            vkCmdDispatch(cmd, gx, gy, 1);

            BlitArrayMipchain(cmd, scratch.albedo);
            BlitArrayMipchain(cmd, scratch.normal);
            BlitArrayMipchain(cmd, scratch.orm);
        });
        return true;
    }

    // NPU Single-Graph double-buffered tile decode into 1-layer scratch
    if (!mNpuRuntime || !mNpuRuntime->IsModelLoaded() || mUnpackPipe == VK_NULL_HANDLE) return false;
    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);
    struct TileXY { uint32_t ox; uint32_t oy; };
    std::vector<TileXY> tiles;
    tiles.reserve(static_cast<size_t>(tilesPerAxis) * tilesPerAxis);
    for (uint32_t ty = 0; ty < tilesPerAxis; ++ty) {
        for (uint32_t tx = 0; tx < tilesPerAxis; ++tx) {
            tiles.push_back({tx * kTileSize, ty * kTileSize});
        }
    }
    const uint32_t totalTiles = static_cast<uint32_t>(tiles.size());
    const uint32_t gx = (kTileSize + 7u) / 8u;
    const uint32_t gy = (kTileSize + 7u) / 8u;
    const uint32_t inShaderFmt = SpecToShaderFmt(mNpuSlots[0].inDesc);
    const uint32_t outShaderFmt = SpecToShaderFmt(mNpuSlots[0].outDesc);

    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        GpuImage* arrs[3] = {&scratch.albedo, &scratch.normal, &scratch.orm};
        VkImageMemoryBarrier bars[3]{};
        for (int i = 0; i < 3; ++i) {
            bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].image = arrs[i]->handle;
            bars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            bars[i].srcAccessMask = 0;
            bars[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 3, bars);
    });

    auto writePackUbo = [&](int slot, const TileXY& tw) {
        PackTileUbo u{};
        u.tileRect[0] = tw.ox;
        u.tileRect[1] = tw.oy;
        u.tileRect[2] = kTileSize;
        u.tileRect[3] = kTileSize;
        u.mipAndFormat[0] = outRes;
        u.mipAndFormat[1] = mipLevel;
        u.mipAndFormat[2] = inShaderFmt;
        u.mipAndFormat[3] = m.g0ByteOffset;
        u.gridOffsets[0] = m.g1ByteOffset;
        u.gridOffsets[1] = m.g2ByteOffset;
        std::memcpy(static_cast<uint8_t*>(mPackUboBuf.mapped) + mUboStride * static_cast<VkDeviceSize>(slot),
                    &u, sizeof(u));
        FlushIfHostBuffer(ctx, mPackUboBuf);
    };

    auto writeUnpackUbo = [&](int slot, const TileXY& tw) {
        UnpackTileUbo u{};
        u.tileRect[0] = tw.ox;
        u.tileRect[1] = tw.oy;
        u.tileRect[2] = kTileSize;
        u.tileRect[3] = kTileSize;
        u.mipAndLayer[0] = outRes;
        u.mipAndLayer[1] = outShaderFmt;
        u.mipAndLayer[2] = 0u; // Scratch layer 0!
        for (int c = 0; c < 4; ++c) {
            u.outScale0[c] = m.outScale[c];
            u.outScale1[c] = m.outScale[c + 4];
            u.outBias0[c] = m.outBias[c];
            u.outBias1[c] = m.outBias[c + 4];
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

    writePackUbo(0, tiles[0]);
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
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

    for (uint32_t k = 0; k < totalTiles; ++k) {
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

        if (scheduler && scheduler->IsRunning() && (hasNext || hasPrev)) {
            uint64_t tok = scheduler->Submit(runCurNpu, NeuralJobPriority::Low);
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
            MNR_LOG_WARN("NtcDecoder: NPU scratch decode failed on mat %u (%s)", matIdx, curErr.c_str());
            return false;
        }
        ioNpuMs += static_cast<double>(curNpuMs);
    }

    const int lastSlot = static_cast<int>((totalTiles - 1u) & 1u);
    FlushIfHostBuffer(ctx, mNpuSlots[lastSlot].outBuf);
    writeUnpackUbo(lastSlot, tiles[totalTiles - 1u]);
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        recordUnpack(cmd, lastSlot);
        BlitArrayMipchain(cmd, scratch.albedo);
        BlitArrayMipchain(cmd, scratch.normal);
        BlitArrayMipchain(cmd, scratch.orm);
    });
    return true;
}

bool NtcDecoder::DecodeAllMaterials(VulkanContext& ctx,
                                    const NeuralRuntimeManager* runtimeMgr,
                                    NeuralJobScheduler* scheduler,
                                    int backendPref,
                                    int targetMip,
                                    bool allowFp16Compute) {
    if (!mInitialized || !mLatentsResident || mMaterials.empty() || !mHasRg8Storage) return false;
    // Free hardware-compressed transcode cache before allocating uncompressed streaming cache
    DestroyTranscodeArrays(ctx);

    const uint32_t mip = static_cast<uint32_t>(std::clamp(targetMip, 0, 2));
    const uint32_t outRes = 1024u >> mip;
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());

    if (!AllocateCacheArrays(ctx, outRes, matCount)) {
        return false;
    }

    mStats = NtcDecodeStats{};
    mStats.requestedBackendPref = backendPref;
    mStats.diskBytes = mTotalDiskBytes;
    mStats.sharedWeightsBytes = mSharedWeightsFileBytes;
    mStats.activeLatentWeightsBytes = GetActiveLatentWeightsBytes();
    mStats.assetInitMs = mAssetInitMs;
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
    bool npuFailed = false;
    std::string fbReason;

    const bool wantsNpu = (backendPref == 0 || backendPref == 2);
    if (!wantsNpu) {
        DestroyNpuRuntime(ctx);
    } else if (EnsureNpuRuntime(ctx, runtimeMgr, backendPref, fbReason)) {
        decoded = DecodeViaNpuTiles(ctx, scheduler, outRes, mip);
        if (!decoded) {
            npuFailed = true;
            fbReason = "NPU tile execution failed -> auto-fallback to Vulkan Compute";
            DestroyNpuRuntime(ctx);
        }
    } else if (backendPref == 2) {
        npuFailed = true;
    }

    if (!decoded) {
        const bool useFp16 = (backendPref != 3) && allowFp16Compute && (mDecodeFp16Pipe != VK_NULL_HANDLE);
        decoded = DecodeViaGpuCompute(ctx, outRes, mip, useFp16);
        mStats.fallbackReason = fbReason;
    }

    if (decoded) {
        mStats.requestedBackendPref = backendPref;
        mStats.activeLatentWeightsBytes = GetActiveLatentWeightsBytes();
        mStats.assetInitMs = mAssetInitMs;
        mStats.transientPeakVramBytes = 0u;
        const bool downgradedToCpu =
            (backendPref == 2 && mStats.usingNpu && mNpuRuntime &&
             mNpuRuntime->GetKind() == NeuralBackendKind::OnnxRuntimeCpu);
        const bool fp16Downgraded = (backendPref == 1 && !mStats.usingFp16Compute);
        mStats.fellBackFromRequest =
            npuFailed || downgradedToCpu || fp16Downgraded || (backendPref == 2 && !mStats.usingNpu);
        if (mStats.fellBackFromRequest && mStats.fallbackReason.empty()) {
            if (fp16Downgraded) {
                mStats.fallbackReason = !allowFp16Compute
                                            ? "GPU FP16 requested but disabled by --no-fp16 -> GPU FP32"
                                            : "GPU FP16 compute unsupported -> GPU FP32 fallback";
            } else if (!fbReason.empty()) {
                mStats.fallbackReason = fbReason;
            } else {
                mStats.fallbackReason = "Downgraded from requested backend";
            }
        }

        MNR_LOG_INFO("NTC-Streaming Pre-Decode [%ux%u Mip%u x %u mats = %u tiles]: %.1f ms wall (dec=%.1f ms, mip=%.1f ms, %.2f ms/mat, %.1f MPix/s, npuInfer=%.1f ms, zc=%d, hwNpu=%d) | Backend=%s (%s) | Disk=%.2f MiB | Latents=%.2f MiB | CacheVRAM=%.2f MiB",
                     outRes, outRes, mip, matCount, mStats.totalTiles,
                     mStats.totalDecodeMs,
                     mStats.hasStageBreakdown ? mStats.decodeOnlyMs : -1.0f,
                     mStats.hasStageBreakdown ? mStats.mipGenOnlyMs : -1.0f,
                     mStats.avgPerMaterialMs, mStats.throughputMPixPerSec,
                     mStats.npuInferMs, mStats.usingZeroCopy ? 1 : 0, mStats.usingHardwareNpu ? 1 : 0,
                     mStats.activeBackendName.c_str(), mStats.activeDeviceDetail.c_str(),
                     static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.activeLatentWeightsBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0));
    }
    return decoded;
}

bool NtcDecoder::TranscodeAllMaterials(VulkanContext& ctx,
                                       const NeuralRuntimeManager* runtimeMgr,
                                       NeuralJobScheduler* scheduler,
                                       int backendPref,
                                       int targetMip,
                                       bool allowFp16Compute) {
    if (!mInitialized || !mLatentsResident || mMaterials.empty() || !mHasRg8Storage) return false;

    const bool useEtc2 = ctx.GetCaps().supportsEtc2 && (mTranscodeEtc2Pipe != VK_NULL_HANDLE);
    const bool useBc = !useEtc2 && ctx.GetCaps().supportsBc && (mTranscodeBcPipe != VK_NULL_HANDLE);
    if (!useEtc2 && !useBc) {
        MNR_LOG_WARN("NtcDecoder::TranscodeAllMaterials: device lacks BOTH ETC2 and BC hardware texture compression");
        return false;
    }

    const VkFormat albFmt = useEtc2 ? VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK : VK_FORMAT_BC1_RGB_SRGB_BLOCK;
    const VkFormat norFmt = useEtc2 ? VK_FORMAT_EAC_R11G11_UNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK;
    const VkFormat ormFmt = useEtc2 ? VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    VkPipeline transPipe = useEtc2 ? mTranscodeEtc2Pipe : mTranscodeBcPipe;
    const char* fmtLabel = useEtc2 ? "HW ETC2_SRGB + EAC_R11G11 (16 bpp)" : "HW BC1_SRGB + BC5_RG (16 bpp)";

    // Verify all 3 target compressed formats are supported for sampling & transfer dst
    auto checkCompressedFmt = [&](VkFormat f) -> bool {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.GetPhysicalDevice(), f, &fp);
        return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
               (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0;
    };
    if (!checkCompressedFmt(albFmt) || !checkCompressedFmt(norFmt) || !checkCompressedFmt(ormFmt)) {
        MNR_LOG_WARN("NtcDecoder::TranscodeAllMaterials: target hardware compressed formats unsupported");
        return false;
    }

    // Free uncompressed 160 MB streaming cache FIRST so peak memory stays tiny!
    DestroyCacheArrays(ctx);
    DestroyTranscodeArrays(ctx);
    mStats = NtcDecodeStats{};

    const uint32_t mip = static_cast<uint32_t>(std::clamp(targetMip, 0, 2));
    const uint32_t outRes = 1024u >> mip;
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());
    const uint32_t mipLevels = static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(outRes)))) + 1u;

    // 1. Allocate tiny 1-layer transient scratch target (13.3 MB at 1024px, immediately freed at end!)
    ScratchMaterialTarget scratch{};
    if (!CreateScratchTarget(ctx, outRes, scratch)) {
        return false;
    }
    const uint32_t actualMips = std::min({mipLevels, scratch.albedo.mipLevels, scratch.normal.mipLevels, scratch.orm.mipLevels});

    // 2. Allocate persistent native hardware-compressed 2D_ARRAY textures (32 MB Mip0 / 8 MB Mip1!)
    auto makeCompressedArray = [&](VkFormat fmt, const char* name, GpuImage& outImg) -> bool {
        outImg.format = fmt;
        outImg.extent = {outRes, outRes};
        outImg.mipLevels = actualMips;
        outImg.arrayLayers = matCount;
        outImg.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        outImg.layout = VK_IMAGE_LAYOUT_UNDEFINED;

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {outRes, outRes, 1};
        ici.mipLevels = actualMips;
        ici.arrayLayers = matCount;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
        MNR_VK_CHECK(vmaCreateImage(ctx.GetAllocator(), &ici, &aci, &outImg.handle, &outImg.allocation, nullptr));

        VkImageViewCreateInfo iv{};
        iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.image = outImg.handle;
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        iv.format = fmt;
        iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, actualMips, 0, matCount};
        MNR_VK_CHECK(vkCreateImageView(ctx.GetDevice(), &iv, nullptr, &outImg.view));
        if (name) {
            ctx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(outImg.handle), name);
        }
        return true;
    };

    if (!makeCompressedArray(albFmt, "NTC_TranscodeAlbedoHW", mTranscodeAlbedo) ||
        !makeCompressedArray(norFmt, "NTC_TranscodeNormalHW", mTranscodeNormal) ||
        !makeCompressedArray(ormFmt, "NTC_TranscodeOrmHW", mTranscodeOrm)) {
        DestroyScratchTarget(ctx, scratch);
        DestroyTranscodeArrays(ctx);
        return false;
    }

    // 3. Precompute per-mip block offsets for ONE material's full mipchain (16-byte aligned per mip!)
    struct MipPlan {
        uint32_t w, h, bx, by;
        uint32_t albOffBlocks; // in 8-byte blocks (even -> 16-byte aligned!)
        uint32_t norOffBlocks; // in 16-byte blocks
        uint32_t ormOffBlocks; // in 8-byte blocks (even -> 16-byte aligned!)
    };
    std::vector<MipPlan> mipPlans;
    mipPlans.reserve(actualMips);
    uint32_t totalAlbBlocks = 0, totalNorBlocks = 0, totalOrmBlocks = 0;
    size_t realCompressedVramBytesPerMat = 0;
    uint32_t mw = outRes, mh = outRes;
    for (uint32_t m = 0; m < actualMips; ++m) {
        const uint32_t bx = std::max(1u, (mw + 3u) / 4u);
        const uint32_t by = std::max(1u, (mh + 3u) / 4u);
        const uint32_t cnt = bx * by;
        const uint32_t cntEven = (cnt + 1u) & ~1u;
        mipPlans.push_back({mw, mh, bx, by, totalAlbBlocks, totalNorBlocks, totalOrmBlocks});
        totalAlbBlocks += cntEven;
        totalNorBlocks += cnt;
        totalOrmBlocks += cntEven;
        realCompressedVramBytesPerMat += static_cast<size_t>(cnt) * (8u + 16u + 8u);
        mw = std::max(1u, mw >> 1u);
        mh = std::max(1u, mh >> 1u);
    }

    // Populate TranscodeUbo slots (one per mip level, reused identically across all 12 materials!)
    auto* trUboBase = static_cast<uint8_t*>(mTranscodeUboBuf.mapped);
    for (uint32_t m = 0; m < actualMips; ++m) {
        TranscodeUbo u{};
        u.mipInfo[0] = mipPlans[m].w;
        u.mipInfo[1] = mipPlans[m].h;
        u.mipInfo[2] = mipPlans[m].bx;
        u.mipInfo[3] = mipPlans[m].by;
        u.offsets[0] = m;
        u.offsets[1] = mipPlans[m].albOffBlocks;
        u.offsets[2] = mipPlans[m].norOffBlocks;
        u.offsets[3] = mipPlans[m].ormOffBlocks;
        std::memcpy(trUboBase + mUboStride * static_cast<VkDeviceSize>(m), &u, sizeof(u));
    }
    FlushIfHostBuffer(ctx, mTranscodeUboBuf);

    // Allocate tiny 1-material GPU-ONLY compressed block staging buffers (~2.67 MB total, freed immediately after loop!)
    GpuBuffer tmpAlbBlocks = rhi::CreateBuffer(
        ctx, static_cast<VkDeviceSize>(totalAlbBlocks) * 8u,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, false, "NTC_TmpAlbBlocks");
    GpuBuffer tmpNorBlocks = rhi::CreateBuffer(
        ctx, static_cast<VkDeviceSize>(totalNorBlocks) * 16u,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, false, "NTC_TmpNorBlocks");
    GpuBuffer tmpOrmBlocks = rhi::CreateBuffer(
        ctx, static_cast<VkDeviceSize>(totalOrmBlocks) * 8u,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY, false, "NTC_TmpOrmBlocks");

    // Bind scratch textures (albedo UNORM view for raw sRGB read!) + block output SSBOs to mTranscodeDescSet
    {
        VkDescriptorImageInfo srcImgs[3] = {
            {mNearestClampSampler, scratch.albUnormSampleView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {mNearestClampSampler, scratch.normal.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {mNearestClampSampler, scratch.orm.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        };
        VkDescriptorBufferInfo outBufs[3] = {
            {tmpAlbBlocks.handle, 0, VK_WHOLE_SIZE},
            {tmpNorBlocks.handle, 0, VK_WHOLE_SIZE},
            {tmpOrmBlocks.handle, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet tw[6]{};
        for (uint32_t i = 0; i < 3u; ++i) {
            tw[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mTranscodeDescSet, 1u + i, 0, 1,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &srcImgs[i], nullptr, nullptr};
            tw[3u + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, mTranscodeDescSet, 4u + i, 0, 1,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &outBufs[i], nullptr};
        }
        vkUpdateDescriptorSets(ctx.GetDevice(), 6, tw, 0, nullptr);
    }

    // Bind scratch mip-0 storage views to decoder / unpack compute sets
    UpdateDecodeOutputViews(ctx, scratch.albStorageView, scratch.norStorageView, scratch.ormStorageView);

    // Choose NPU vs GPU Compute decode backend
    std::string fbReason;
    bool useNpu = false;
    bool npuFailed = false;
    const bool wantsNpu = (backendPref == 0 || backendPref == 2);
    if (!wantsNpu) {
        DestroyNpuRuntime(ctx);
    } else if (EnsureNpuRuntime(ctx, runtimeMgr, backendPref, fbReason)) {
        useNpu = true;
    } else if (backendPref == 2) {
        npuFailed = true;
    }
    const bool useFp16 = (backendPref != 3) && allowFp16Compute && (mDecodeFp16Pipe != VK_NULL_HANDLE);

    auto calcImgVram = [](const GpuImage& img, size_t bpp) -> size_t {
        size_t tot = 0;
        uint32_t w = img.extent.width;
        uint32_t h = img.extent.height;
        for (uint32_t m = 0; m < img.mipLevels; ++m) {
            tot += static_cast<size_t>(w) * h * bpp * img.arrayLayers;
            w = std::max(1u, w >> 1u);
            h = std::max(1u, h >> 1u);
        }
        return tot;
    };
    size_t transientPeakBytes = calcImgVram(scratch.albedo, 4u) + calcImgVram(scratch.normal, 2u) +
                                calcImgVram(scratch.orm, 4u) +
                                static_cast<size_t>(tmpAlbBlocks.size + tmpNorBlocks.size + tmpOrmBlocks.size);

    // Transition all layers & mips of persistent hardware-compressed arrays -> TRANSFER_DST_OPTIMAL
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        GpuImage* dsts[3] = {&mTranscodeAlbedo, &mTranscodeNormal, &mTranscodeOrm};
        VkImageMemoryBarrier bars[3]{};
        for (int i = 0; i < 3; ++i) {
            bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bars[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bars[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].image = dsts[i]->handle;
            bars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, actualMips, 0, matCount};
            bars[i].srcAccessMask = 0;
            bars[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 3, bars);
    });

    double totalDecodeMs = -1.0;
    double totalMipGenMs = -1.0;
    double totalTranscodeMs = -1.0;
    double accumNpuMs = 0.0;
    bool hasStageBreakdown = false;
    bool stageTimingFromGpuTs = false;
    const auto tAllStart = std::chrono::steady_clock::now();

    std::vector<VkBufferImageCopy> albCopies(actualMips);
    std::vector<VkBufferImageCopy> norCopies(actualMips);
    std::vector<VkBufferImageCopy> ormCopies(actualMips);

    auto fillCopyRegions = [&](uint32_t matIdx) {
        for (uint32_t m = 0; m < actualMips; ++m) {
            albCopies[m] = {};
            albCopies[m].bufferOffset = static_cast<VkDeviceSize>(mipPlans[m].albOffBlocks) * 8u;
            albCopies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, matIdx, 1};
            albCopies[m].imageExtent = {mipPlans[m].w, mipPlans[m].h, 1};

            norCopies[m] = {};
            norCopies[m].bufferOffset = static_cast<VkDeviceSize>(mipPlans[m].norOffBlocks) * 16u;
            norCopies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, matIdx, 1};
            norCopies[m].imageExtent = {mipPlans[m].w, mipPlans[m].h, 1};

            ormCopies[m] = {};
            ormCopies[m].bufferOffset = static_cast<VkDeviceSize>(mipPlans[m].ormOffBlocks) * 8u;
            ormCopies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, matIdx, 1};
            ormCopies[m].imageExtent = {mipPlans[m].w, mipPlans[m].h, 1};
        }
    };

    if (!useNpu) {
        // Batched GPU-Compute Fast Path: ONE single Vulkan command buffer submission across ALL materials
        // with per-stage Vulkan GPU Timestamp queries (Decode / MipGen / BlockCompress+Copy)!
        VkPipeline decPipe = (useFp16 && mDecodeFp16Pipe != VK_NULL_HANDLE) ? mDecodeFp16Pipe : mDecodeFp32Pipe;
        if (decPipe == VK_NULL_HANDLE) {
            rhi::DestroyBuffer(ctx, tmpAlbBlocks);
            rhi::DestroyBuffer(ctx, tmpNorBlocks);
            rhi::DestroyBuffer(ctx, tmpOrmBlocks);
            DestroyScratchTarget(ctx, scratch);
            DestroyTranscodeArrays(ctx);
            return false;
        }
        auto* uboBase = static_cast<uint8_t*>(mDecodeUboBuf.mapped);
        for (uint32_t i = 0; i < matCount; ++i) {
            const auto& m = mMaterials[i];
            DecodeTileUbo u{};
            u.tileRect[0] = 0; u.tileRect[1] = 0; u.tileRect[2] = outRes; u.tileRect[3] = outRes;
            u.mipAndLayer[0] = outRes; u.mipAndLayer[1] = mip; u.mipAndLayer[2] = 0u; u.mipAndLayer[3] = m.g0ByteOffset;
            u.gridOffsets[0] = m.g1ByteOffset; u.gridOffsets[1] = m.g2ByteOffset;
            for (int c = 0; c < 4; ++c) {
                u.outScale0[c] = m.outScale[c]; u.outScale1[c] = m.outScale[c + 4];
                u.outBias0[c] = m.outBias[c];   u.outBias1[c] = m.outBias[c + 4];
            }
            std::memcpy(uboBase + mUboStride * static_cast<VkDeviceSize>(i), &u, sizeof(u));
        }
        FlushIfHostBuffer(ctx, mDecodeUboBuf);

        VkQueryPool tsPool = VK_NULL_HANDLE;
        const uint32_t tsQueryCount = matCount * 3u + 1u;
        if (ctx.GetCaps().supportsTimestampQueries && matCount > 0u) {
            VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, tsQueryCount, 0};
            if (vkCreateQueryPool(ctx.GetDevice(), &qci, nullptr, &tsPool) != VK_SUCCESS) {
                tsPool = VK_NULL_HANDLE;
            }
        }

        const uint32_t gx = (outRes + 7u) / 8u;
        const uint32_t gy = (outRes + 7u) / 8u;
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            if (tsPool) {
                vkCmdResetQueryPool(cmd, tsPool, 0, tsQueryCount);
                vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, 0u);
            }
            GpuImage* scrArr[3] = {&scratch.albedo, &scratch.normal, &scratch.orm};
            for (uint32_t matIdx = 0; matIdx < matCount; ++matIdx) {
                const uint32_t qBase = 1u + matIdx * 3u;
                if (matIdx > 0u) {
                    // Ensure previous material's transcode reads & block copies finish before reusing scratch/block buffers
                    VkMemoryBarrier reuseMb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                    vkCmdPipelineBarrier(cmd,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 1, &reuseMb, 0, nullptr, 0, nullptr);
                }
                VkImageMemoryBarrier bars[3]{};
                for (int i = 0; i < 3; ++i) {
                    bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    bars[i].oldLayout = (matIdx == 0u) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    bars[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bars[i].image = scrArr[i]->handle;
                    bars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    bars[i].srcAccessMask = (matIdx == 0u) ? 0u : VK_ACCESS_SHADER_READ_BIT;
                    bars[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                }
                vkCmdPipelineBarrier(cmd,
                                     (matIdx == 0u) ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 3, bars);

                uint32_t decOff = static_cast<uint32_t>(mUboStride * static_cast<VkDeviceSize>(matIdx));
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, decPipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mDecodePipeLayout, 0, 1, &mDecodeDescSet, 1, &decOff);
                vkCmdDispatch(cmd, gx, gy, 1u);
                if (tsPool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, qBase + 0u);

                BlitArrayMipchain(cmd, scratch.albedo);
                BlitArrayMipchain(cmd, scratch.normal);
                BlitArrayMipchain(cmd, scratch.orm);
                if (tsPool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, qBase + 1u);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, transPipe);
                for (uint32_t m = 0; m < actualMips; ++m) {
                    uint32_t trOff = static_cast<uint32_t>(mUboStride * static_cast<VkDeviceSize>(m));
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mTranscodePipeLayout, 0, 1, &mTranscodeDescSet, 1, &trOff);
                    vkCmdDispatch(cmd, (mipPlans[m].bx + 7u) / 8u, (mipPlans[m].by + 7u) / 8u, 1u);
                }

                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &mb, 0, nullptr, 0, nullptr);

                fillCopyRegions(matIdx);
                vkCmdCopyBufferToImage(cmd, tmpAlbBlocks.handle, mTranscodeAlbedo.handle,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, actualMips, albCopies.data());
                vkCmdCopyBufferToImage(cmd, tmpNorBlocks.handle, mTranscodeNormal.handle,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, actualMips, norCopies.data());
                vkCmdCopyBufferToImage(cmd, tmpOrmBlocks.handle, mTranscodeOrm.handle,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, actualMips, ormCopies.data());
                if (tsPool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, qBase + 2u);
            }
        });

        if (tsPool) {
            std::vector<uint64_t> ts(tsQueryCount, 0u);
            if (vkGetQueryPoolResults(ctx.GetDevice(), tsPool, 0, tsQueryCount,
                                      ts.size() * sizeof(uint64_t), ts.data(),
                                      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const double nsToMs = static_cast<double>(ctx.GetCaps().timestampPeriodNs) * 1e-6;
                double decAcc = 0.0, mipAcc = 0.0, trAcc = 0.0;
                bool allMonotonic = true;
                for (uint32_t i = 0; i < matCount; ++i) {
                    const uint64_t tStart = ts[i * 3u + 0u];
                    const uint64_t tDec = ts[i * 3u + 1u];
                    const uint64_t tMip = ts[i * 3u + 2u];
                    const uint64_t tEnc = ts[i * 3u + 3u];
                    if (tDec < tStart || tMip < tDec || tEnc < tMip) {
                        allMonotonic = false;
                        break;
                    }
                    decAcc += static_cast<double>(tDec - tStart) * nsToMs;
                    mipAcc += static_cast<double>(tMip - tDec) * nsToMs;
                    trAcc += static_cast<double>(tEnc - tMip) * nsToMs;
                }
                if (allMonotonic) {
                    totalDecodeMs = decAcc;
                    totalMipGenMs = mipAcc;
                    totalTranscodeMs = trAcc;
                    hasStageBreakdown = true;
                    stageTimingFromGpuTs = true;
                }
            }
            vkDestroyQueryPool(ctx.GetDevice(), tsPool, nullptr);
        }
    } else {
        totalDecodeMs = 0.0;
        totalTranscodeMs = 0.0;
        hasStageBreakdown = true;
        stageTimingFromGpuTs = false;
        for (uint32_t matIdx = 0; matIdx < matCount; ++matIdx) {
            const auto tDec0 = std::chrono::steady_clock::now();
            bool decOk = DecodeSingleMaterialToScratch(ctx, scheduler, matIdx, outRes, mip, useNpu, useFp16, scratch, accumNpuMs);
            if (!decOk && useNpu) {
                npuFailed = true;
                fbReason = "NPU tile execution failed -> auto-fallback to Vulkan Compute";
                DestroyNpuRuntime(ctx);
                useNpu = false;
                decOk = DecodeSingleMaterialToScratch(ctx, scheduler, matIdx, outRes, mip, false, useFp16, scratch, accumNpuMs);
            }
            const auto tDec1 = std::chrono::steady_clock::now();
            totalDecodeMs += std::chrono::duration<double, std::milli>(tDec1 - tDec0).count();

            if (!decOk) {
                rhi::DestroyBuffer(ctx, tmpAlbBlocks);
                rhi::DestroyBuffer(ctx, tmpNorBlocks);
                rhi::DestroyBuffer(ctx, tmpOrmBlocks);
                DestroyScratchTarget(ctx, scratch);
                DestroyTranscodeArrays(ctx);
                return false;
            }

            fillCopyRegions(matIdx);
            const auto tTr0 = std::chrono::steady_clock::now();
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, transPipe);
                for (uint32_t m = 0; m < actualMips; ++m) {
                    uint32_t dynOff = static_cast<uint32_t>(mUboStride * static_cast<VkDeviceSize>(m));
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mTranscodePipeLayout,
                                            0, 1, &mTranscodeDescSet, 1, &dynOff);
                    vkCmdDispatch(cmd, (mipPlans[m].bx + 7u) / 8u, (mipPlans[m].by + 7u) / 8u, 1u);
                }

                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &mb, 0, nullptr, 0, nullptr);

                vkCmdCopyBufferToImage(cmd, tmpAlbBlocks.handle, mTranscodeAlbedo.handle,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, actualMips, albCopies.data());
                vkCmdCopyBufferToImage(cmd, tmpNorBlocks.handle, mTranscodeNormal.handle,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, actualMips, norCopies.data());
                vkCmdCopyBufferToImage(cmd, tmpOrmBlocks.handle, mTranscodeOrm.handle,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, actualMips, ormCopies.data());
            });
            const auto tTr1 = std::chrono::steady_clock::now();
            totalTranscodeMs += std::chrono::duration<double, std::milli>(tTr1 - tTr0).count();
        }
    }

    // Final layout transition -> SHADER_READ_ONLY_OPTIMAL across all layers & mip levels
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        GpuImage* dsts[3] = {&mTranscodeAlbedo, &mTranscodeNormal, &mTranscodeOrm};
        VkImageMemoryBarrier bars[3]{};
        for (int i = 0; i < 3; ++i) {
            bars[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bars[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bars[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bars[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bars[i].image = dsts[i]->handle;
            bars[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, actualMips, 0, matCount};
            bars[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bars[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            dsts[i]->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 3, bars);
    });

    // Immediately free ALL temporary scratch & block buffers! Only the 32 MiB HW-compressed array remains!
    rhi::DestroyBuffer(ctx, tmpAlbBlocks);
    rhi::DestroyBuffer(ctx, tmpNorBlocks);
    rhi::DestroyBuffer(ctx, tmpOrmBlocks);
    DestroyScratchTarget(ctx, scratch);

    const float wallTotalMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tAllStart).count();
    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);
    const uint32_t totalTiles = matCount * tilesPerAxis * tilesPerAxis;
    const double totalPix = static_cast<double>(matCount) * outRes * outRes;

    mTranscodeRes = outRes;
    mTranscodeLayers = matCount;
    mTranscodeValid = true;

    mStats = NtcDecodeStats{};
    mStats.valid = true;
    mStats.requestedBackendPref = backendPref;
    mStats.usingNpu = useNpu;
    mStats.usingHardwareNpu = useNpu && mNpuRuntime && IsDedicatedHardwareNpuKind(mNpuRuntime->GetKind());
    mStats.usingZeroCopy = useNpu && mNpuZeroCopyBound;
    mStats.usingFp16Compute = !useNpu && useFp16;
    const bool downgradedToCpu =
        (backendPref == 2 && useNpu && mNpuRuntime &&
         mNpuRuntime->GetKind() == NeuralBackendKind::OnnxRuntimeCpu);
    const bool fp16Downgraded = (backendPref == 1 && !mStats.usingFp16Compute);
    mStats.fellBackFromRequest =
        npuFailed || downgradedToCpu || fp16Downgraded || (backendPref == 2 && !useNpu);
    if (mStats.fellBackFromRequest && fbReason.empty()) {
        if (fp16Downgraded) {
            fbReason = !allowFp16Compute
                           ? "GPU FP16 requested but disabled by --no-fp16 -> GPU FP32"
                           : "GPU FP16 compute unsupported -> GPU FP32 fallback";
        } else {
            fbReason = "Downgraded from requested backend";
        }
    }
    mStats.isHardwareCompressedCache = true;
    mStats.isInlineZeroCache = false;
    mStats.hasStageBreakdown = hasStageBreakdown;
    mStats.stageTimingFromGpuTimestamps = stageTimingFromGpuTs;
    mStats.postBakeLatentsReleased = false;
    mStats.materialCount = matCount;
    mStats.decodedRes = outRes;
    mStats.targetMip = mip;
    mStats.totalTiles = totalTiles;
    mStats.diskBytes = mTotalDiskBytes;
    mStats.sharedWeightsBytes = mSharedWeightsFileBytes;
    mStats.activeLatentWeightsBytes = GetActiveLatentWeightsBytes();
    mStats.cacheVramBytes = realCompressedVramBytesPerMat * static_cast<size_t>(matCount);
    mStats.transientPeakVramBytes = transientPeakBytes;
    mStats.assetInitMs = mAssetInitMs;
    mStats.totalDecodeMs = wallTotalMs;
    mStats.decodeOnlyMs = hasStageBreakdown ? static_cast<float>(totalDecodeMs) : -1.0f;
    mStats.mipGenOnlyMs = (hasStageBreakdown && stageTimingFromGpuTs) ? static_cast<float>(totalMipGenMs) : -1.0f;
    mStats.transcodeOnlyMs = hasStageBreakdown ? static_cast<float>(totalTranscodeMs) : -1.0f;
    mStats.avgPerMaterialMs = wallTotalMs / static_cast<float>(std::max(1u, matCount));
    mStats.avgPerTileMs = wallTotalMs / static_cast<float>(std::max(1u, totalTiles));
    mStats.npuInferMs = static_cast<float>(accumNpuMs);
    mStats.throughputMPixPerSec = (wallTotalMs > 0.001f)
                                      ? static_cast<float>((totalPix / 1e6) / (wallTotalMs * 1e-3))
                                      : 0.0f;
    mStats.transcodeFormatName = fmtLabel;
    mStats.fallbackReason = fbReason;
    if (useNpu && mNpuRuntime) {
        mStats.activeBackendName = std::string(mNpuRuntime->GetName()) + " + GPU " + (useEtc2 ? "ETC2/EAC" : "BC1/BC5");
        mStats.activeDeviceDetail = mNpuRuntime->GetActiveDeviceDetail();
        mStats.tensorMemoryPath = DescribeNtcTensorPath(mNpuSlots[0].inDesc, mNpuZeroCopyBound);
    } else {
        mStats.activeBackendName = (useFp16 ? "Vulkan Compute FP16 + " : "Vulkan Compute FP32 + ") +
                                   std::string(useEtc2 ? "ETC2/EAC" : "BC1/BC5");
        mStats.activeDeviceDetail = ctx.GetCaps().deviceName + (useFp16 ? " (f16vec4)" : " (fp32)");
        mStats.tensorMemoryPath = "1-Layer Scratch -> GPU Online Block Compress -> HW 2D_ARRAY";
    }

    if (mStats.hasStageBreakdown && mStats.stageTimingFromGpuTimestamps) {
        MNR_LOG_INFO("NTC-Transcode Pre-Bake [%ux%u Mip%u x %u mats]: %.1f ms wall (GPU-TS dec=%.1f + mip=%.1f + enc+copy=%.1f ms, %.2f ms/mat) | Format=[%s] | Backend=%s | Disk=%.2f MiB | HW_VRAM=%.2f MiB | PeakTmp=%.2f MiB",
                     outRes, outRes, mip, matCount,
                     mStats.totalDecodeMs, mStats.decodeOnlyMs, mStats.mipGenOnlyMs, mStats.transcodeOnlyMs,
                     mStats.avgPerMaterialMs, mStats.transcodeFormatName.c_str(), mStats.activeBackendName.c_str(),
                     static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.transientPeakVramBytes) / (1024.0 * 1024.0));
    } else if (mStats.hasStageBreakdown) {
        MNR_LOG_INFO("NTC-Transcode Pre-Bake [%ux%u Mip%u x %u mats]: %.1f ms wall (dec+mip=%.1f + enc+copy=%.1f ms, npuInfer=%.1f ms, zc=%d, hwNpu=%d) | Format=[%s] | Backend=%s | Disk=%.2f MiB | HW_VRAM=%.2f MiB | PeakTmp=%.2f MiB",
                     outRes, outRes, mip, matCount,
                     mStats.totalDecodeMs, mStats.decodeOnlyMs, mStats.transcodeOnlyMs,
                     mStats.npuInferMs, mStats.usingZeroCopy ? 1 : 0, mStats.usingHardwareNpu ? 1 : 0,
                     mStats.transcodeFormatName.c_str(), mStats.activeBackendName.c_str(),
                     static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.transientPeakVramBytes) / (1024.0 * 1024.0));
    } else {
        MNR_LOG_INFO("NTC-Transcode Pre-Bake [%ux%u Mip%u x %u mats]: %.1f ms wall (stage breakdown N/A: fused batch, %.2f ms/mat) | Format=[%s] | Backend=%s | Disk=%.2f MiB | HW_VRAM=%.2f MiB | PeakTmp=%.2f MiB",
                     outRes, outRes, mip, matCount,
                     mStats.totalDecodeMs, mStats.avgPerMaterialMs,
                     mStats.transcodeFormatName.c_str(), mStats.activeBackendName.c_str(),
                     static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.transientPeakVramBytes) / (1024.0 * 1024.0));
    }
    return true;
}

bool NtcDecoder::ActivateInlineMode(VulkanContext& ctx, bool useFast32, bool allowFp16) {
    if (!mInitialized || !mLatentsResident || mMaterials.empty()) return false;

    const bool actualFp16 = allowFp16 && ctx.GetCaps().supportsFloat16;
    const bool hasFastWeights = HasFastWeights();
    std::vector<uint8_t> spvProbe;
    const bool hasFast32Spv = actualFp16 && FileSystem::ReadBinary("shaders/gbuffer_pbr_ntc_inline_fast32_fp16.frag.spv", spvProbe);
    const bool hasFp16Spv = actualFp16 && FileSystem::ReadBinary("shaders/gbuffer_pbr_ntc_inline_fp16.frag.spv", spvProbe);
    const bool hasFp32Spv = FileSystem::ReadBinary("shaders/gbuffer_pbr_ntc_inline.frag.spv", spvProbe);
    if (!hasFast32Spv && !hasFp16Spv && !hasFp32Spv) {
        MNR_LOG_WARN("NtcDecoder::ActivateInlineMode: missing gbuffer_pbr_ntc_inline*.frag.spv; falling back");
        return false;
    }

    // Release ALL physical decoded texture caches AND NPU tile slots so only active latent/weight SSBOs remain.
    DestroyCacheArrays(ctx);
    DestroyTranscodeArrays(ctx);
    DestroyNpuRuntime(ctx);

    const bool actualFast32 = useFast32 && hasFastWeights && hasFast32Spv;
    const bool usingFp16Pipe = actualFast32 || hasFp16Spv;
    const size_t weightBytes = actualFast32 ? mFastWeightsBuf.size : mSharedWeightsBuf.size;
    const size_t weightFileBytes = actualFast32 ? mFastWeightsFileBytes : mSharedWeightsFileBytes;
    const size_t diskBytes = (mTotalDiskBytes - mSharedWeightsFileBytes) + weightFileBytes;

    mStats = NtcDecodeStats{};
    mStats.valid = true;
    mStats.usingNpu = false;
    mStats.usingHardwareNpu = false;
    mStats.usingZeroCopy = false;
    mStats.usingFp16Compute = usingFp16Pipe;
    mStats.usingFast32 = actualFast32;
    mStats.hasFast32Weights = hasFastWeights;
    mStats.fellBackFromRequest = (useFast32 && !actualFast32) || (allowFp16 && !usingFp16Pipe);
    mStats.isHardwareCompressedCache = false;
    mStats.isInlineZeroCache = true;
    mStats.hasStageBreakdown = false;
    mStats.materialCount = static_cast<uint32_t>(mMaterials.size());
    mStats.decodedRes = 1024u;
    mStats.targetMip = 0u;
    mStats.totalTiles = 0u;
    mStats.diskBytes = diskBytes;
    mStats.sharedWeightsBytes = weightFileBytes;
    mStats.activeLatentWeightsBytes = static_cast<size_t>(mAllLatentsBuf.size + weightBytes + mMatMetaBuf.size);
    mStats.cacheVramBytes = 0u; // Zero decoded texture cache!
    mStats.transientPeakVramBytes = 0u;
    mStats.assetInitMs = mAssetInitMs;
    mStats.totalDecodeMs = 0.0f;
    mStats.decodeOnlyMs = -1.0f;
    mStats.mipGenOnlyMs = -1.0f;
    mStats.transcodeOnlyMs = -1.0f;
    mStats.avgPerMaterialMs = 0.0f;
    mStats.avgPerTileMs = 0.0f;
    mStats.npuInferMs = 0.0f;
    mStats.throughputMPixPerSec = 0.0f;
    if (actualFast32) {
        mStats.activeBackendName = "Inline Frag Shader FP16 (Fast 32-Wide, 4.67x Fewer MACs)";
    } else if (usingFp16Pipe) {
        mStats.activeBackendName = "Inline Frag Shader FP16 (Quality 64-Wide)";
    } else {
        mStats.activeBackendName = "Inline Frag Shader FP32 (Quality 64-Wide)";
    }
    mStats.activeDeviceDetail = ctx.GetCaps().deviceName + (usingFp16Pipe ? " (f16vec4)" : " (fp32)");
    mStats.tensorMemoryPath = "Zero-Cache Direct INT4 SSBO -> Fragment MLP (No Pre-Decode Pass)";
    mStats.transcodeFormatName = actualFast32 ? "Zero-Cache INT4 + 32w MLP" : "Zero-Cache INT4 + 64w MLP";
    if (useFast32 && !actualFast32) {
        mStats.fallbackReason = "Fast32 requested but FP16 or fast32 weights unavailable -> 64-wide fallback";
    } else if (allowFp16 && !usingFp16Pipe) {
        mStats.fallbackReason = "FP16 inline shader unsupported -> FP32 64-wide fallback";
    }

    MNR_LOG_INFO("NTC-Inline Activated [1024px x %u mats | Pre-Decode: N/A | AssetInit=%.1f ms]: Profile=%s | Disk=%.2f MiB | ActiveLatents=%.2f MiB | DecodedCache=0.00 MiB",
                 mStats.materialCount, mStats.assetInitMs, mStats.activeBackendName.c_str(),
                 static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mStats.activeLatentWeightsBytes) / (1024.0 * 1024.0));
    return true;
}

void NtcDecoder::ReleasePostBakeTransientResources(VulkanContext& ctx) {
    if (!mTranscodeValid) return;
    DestroyNpuRuntime(ctx);
    rhi::DestroyBuffer(ctx, mAllLatentsBuf);
    rhi::DestroyBuffer(ctx, mSharedWeightsBuf);
    rhi::DestroyBuffer(ctx, mFastWeightsBuf);
    rhi::DestroyBuffer(ctx, mMatMetaBuf);
    mLatentsResident = false;
    mStats.activeLatentWeightsBytes = 0u;
    mStats.postBakeLatentsReleased = true;
    MNR_LOG_INFO("NTC-Transcode Budget Mode: released post-bake latents/weights/NPU -> strictly %.2f MiB HW-compressed cache resident",
                 static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0));
}

void NtcDecoder::ReleaseDecodedCaches(VulkanContext& ctx) {
    DestroyNpuRuntime(ctx);
    DestroyCacheArrays(ctx);
    DestroyTranscodeArrays(ctx);
    mStats.cacheVramBytes = 0u;
    mStats.valid = false;
}

size_t NtcDecoder::GetActiveLatentWeightsBytes() const {
    if (!mLatentsResident) return 0u;
    return static_cast<size_t>(mAllLatentsBuf.size + mSharedWeightsBuf.size +
                               mFastWeightsBuf.size + mMatMetaBuf.size);
}

size_t NtcDecoder::GetResidentCacheVramBytes() const {
    return (mCacheValid || mTranscodeValid) ? mStats.cacheVramBytes : 0u;
}

size_t NtcDecoder::GetResidentNpuSlotBytes() const {
    size_t total = 0u;
    for (int s = 0; s < 2; ++s) {
        if (mNpuSlots[s].inBuf.IsValid()) total += static_cast<size_t>(mNpuSlots[s].inBuf.size);
        if (mNpuSlots[s].outBuf.IsValid()) total += static_cast<size_t>(mNpuSlots[s].outBuf.size);
    }
    return total;
}

void NtcDecoder::Destroy(VulkanContext& ctx) {
    DestroyNpuRuntime(ctx);
    DestroyCacheArrays(ctx);
    DestroyTranscodeArrays(ctx);
    DestroyComputePipelines(ctx);
    if (mNearestClampSampler) {
        vkDestroySampler(ctx.GetDevice(), mNearestClampSampler, nullptr);
        mNearestClampSampler = VK_NULL_HANDLE;
    }
    rhi::DestroyBuffer(ctx, mAllLatentsBuf);
    rhi::DestroyBuffer(ctx, mSharedWeightsBuf);
    rhi::DestroyBuffer(ctx, mFastWeightsBuf);
    rhi::DestroyBuffer(ctx, mMatMetaBuf);
    rhi::DestroyBuffer(ctx, mDecodeUboBuf);
    rhi::DestroyBuffer(ctx, mPackUboBuf);
    rhi::DestroyBuffer(ctx, mUnpackUboBuf);
    rhi::DestroyBuffer(ctx, mTranscodeUboBuf);
    mMaterials.clear();
    mTotalDiskBytes = 0;
    mSharedWeightsFileBytes = 0;
    mFastWeightsFileBytes = 0;
    mAssetInitMs = 0.0f;
    mHasRg8Storage = false;
    mLatentsResident = false;
    mStats = NtcDecodeStats{};
    mInitialized = false;
}

} // namespace mnr
