#include "neural/NtcDecoder.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"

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

uint32_t Log2Pow2(uint32_t v) {
    if (v == 0u || (v & (v - 1u)) != 0u) return 0u;
    uint32_t s = 0u;
    while ((v >> s) > 1u) ++s;
    return s;
}

const char* ResolveTierSubdir(NtcBitrateTier tier, uint32_t matIdx) {
    switch (tier) {
        case NtcBitrateTier::High: return "ntc_high";
        case NtcBitrateTier::Low:  return "ntc_low";
        case NtcBitrateTier::Mixed: {
            if (matIdx <= 2u || matIdx == 9u) return "ntc_high";
            if (matIdx == 6u || matIdx == 7u || matIdx == 8u || matIdx == 10u) return "ntc_low";
            return "ntc";
        }
        case NtcBitrateTier::Medium:
        default:
            return "ntc";
    }
}

uint32_t SpecToShaderFmt(const NeuralTensorDesc& desc) {
    if (desc.dtype == NeuralDType::Float16) {
        return (desc.layout == NeuralTensorLayout::NCHW) ? 2u : 1u;
    }
    return 0u;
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

bool HasShaderAsset(const rhi::IRhiDevice& device, const char* stem) {
    std::vector<uint8_t> probe;
    if (device.GetBackend() == rhi::BackendType::Metal) {
        return FileSystem::ReadBinary(std::string("shaders_msl/") + stem + ".metal", probe) ||
               FileSystem::ReadBinary(std::string("shaders/") + stem + ".metal", probe);
    }
    return FileSystem::ReadBinary(std::string("shaders/") + stem + ".spv", probe);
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

size_t CalcTextureArrayVramBytes(const rhi::IRhiDevice& device, rhi::TextureHandle tex, size_t bpp) {
    if (!tex.IsValid()) return 0u;
    const auto td = device.GetTextureDesc(tex);
    size_t total = 0u;
    uint32_t w = td.width;
    uint32_t h = td.height;
    for (uint32_t m = 0; m < td.mipLevels; ++m) {
        total += static_cast<size_t>(w) * h * bpp * td.arrayLayers;
        w = std::max(1u, w >> 1u);
        h = std::max(1u, h >> 1u);
    }
    return total;
}

} // namespace

bool NtcDecoder::Initialize(rhi::IRhiDevice& device,
                            const std::vector<std::string>& materialSlots,
                            NtcBitrateTier tier) {
    Destroy(device);
    if (materialSlots.empty()) return false;
    const auto tInit0 = std::chrono::steady_clock::now();
    mBitrateTier = tier;

    const auto rgSupport = device.QueryFormatSupport(rhi::Format::R8G8_Unorm);
    mHasRg8Storage = device.GetCaps().supportsStorageImageExtendedFormats && rgSupport.storageImage;
    if (!mHasRg8Storage) {
        MNR_LOG_WARN("NtcDecoder: device lacks StorageImageExtendedFormats or R8G8_Unorm storage; "
                     "only NTC-Inline zero-cache shader mode will be available");
    }

    mSupportsForeignQueue = device.GetCaps().supportsExternalMemoryForeign;

    const uint64_t align = std::max<uint64_t>(device.GetCaps().minUniformBufferOffsetAlignment, 64u);
    auto alignUp = [align](uint64_t sz) { return ((sz + align - 1u) / align) * align; };
    mUboStride = alignUp(std::max<uint64_t>(sizeof(DecodeTileUbo), 128u));

    // 1. Load primary shared 4-layer 64-wide Residual MLP weights (.mnrw)
    const std::string mnrwPath = "assets/ntc_lab/ntc/ntc_shared_decoder.mnrw";
    static constexpr const char* kNames[8] = {"W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"};
    static constexpr size_t kSizes[8] = {2048, 64, 4096, 64, 4096, 64, 512, 8};
    std::vector<float> flatWeights;
    if (!LoadFlatWeights(mnrwPath, kNames, kSizes, 8, kSharedWeightFloats, flatWeights, mSharedWeightsFileBytes)) {
        MNR_LOG_WARN("NtcDecoder: missing or invalid shared decoder weights %s", mnrwPath.c_str());
        return false;
    }

    // 1b. Optionally load distilled Fast 32-wide Mobile Inline weights
    const std::string fastPath = "assets/ntc_lab/ntc/ntc_shared_decoder_fast32.mnrw";
    static constexpr const char* kFastNames[6] = {"W1", "b1", "W2", "b2", "W3", "b3"};
    static constexpr size_t kFastSizes[6] = {1024, 32, 1024, 32, 256, 8};
    std::vector<float> fastWeights;
    const bool hasFastWeights = LoadFlatWeights(fastPath, kFastNames, kFastSizes, 6,
                                                kFast32WeightFloats, fastWeights, mFastWeightsFileBytes);

    // 2. Load & validate all .mntc material latent pyramids into one contiguous GPU SSBO
    std::vector<uint8_t> combinedLatents;
    combinedLatents.reserve(materialSlots.size() * 622592u);
    std::vector<MaterialMetaGpu> matMetaGpu;
    matMetaGpu.reserve(materialSlots.size());
    mMaterials.clear();
    mMaterials.reserve(materialSlots.size());
    mTotalDiskBytes = mSharedWeightsFileBytes;
    const uint64_t maxSsboRange = std::min<uint64_t>(
        device.GetCaps().maxStorageBufferRange,
        static_cast<uint64_t>(UINT32_MAX));

    for (uint32_t matIdx = 0; matIdx < static_cast<uint32_t>(materialSlots.size()); ++matIdx) {
        const auto& slot = materialSlots[matIdx];
        const std::string subdir = ResolveTierSubdir(tier, matIdx);
        const std::string path = "assets/ntc_lab/" + subdir + "/" + slot + ".mntc";
        std::vector<uint8_t> blob;
        if (!FileSystem::ReadBinary(path, blob)) {
            MNR_LOG_WARN("NtcDecoder: missing .mntc asset %s", path.c_str());
            Destroy(device);
            return false;
        }
        if (blob.size() < sizeof(MntcHeader)) {
            MNR_LOG_ERROR("NtcDecoder: truncated .mntc header %s (%zu bytes)", path.c_str(), blob.size());
            Destroy(device);
            return false;
        }
        MntcHeader hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(MntcHeader));
        const uint32_t g0Shift = Log2Pow2(hdr.g0W);
        const uint32_t g1Shift = Log2Pow2(hdr.g1W);
        const uint32_t g2Shift = Log2Pow2(hdr.g2W);
        const bool validDims =
            std::memcmp(hdr.magic, "MNTC", 4) == 0 && hdr.version == 1u &&
            hdr.texW == 1024u && hdr.texH == 1024u &&
            hdr.g0W == hdr.g0H && hdr.g1W == hdr.g1H && hdr.g2W == hdr.g2H &&
            hdr.g0Ch == 4u && hdr.g1Ch == 2u && hdr.g2Ch == 4u &&
            g0Shift >= 6u && g0Shift <= 10u &&
            g1Shift >= 5u && g1Shift <= 9u &&
            g2Shift >= 4u && g2Shift <= 8u &&
            (hdr.quantBits == 4u || hdr.quantBits == 8u);
        if (!validDims) {
            MNR_LOG_ERROR("NtcDecoder: invalid .mntc header in %s (g0=%ux%u g1=%ux%u g2=%ux%u q=%u)",
                          path.c_str(), hdr.g0W, hdr.g0H, hdr.g1W, hdr.g1H, hdr.g2W, hdr.g2H, hdr.quantBits);
            Destroy(device);
            return false;
        }
        const uint64_t g0Bytes = (static_cast<uint64_t>(hdr.g0W) * hdr.g0H * hdr.g0Ch * hdr.quantBits) / 8u;
        const uint64_t g1Bytes = (static_cast<uint64_t>(hdr.g1W) * hdr.g1H * hdr.g1Ch * hdr.quantBits) / 8u;
        const uint64_t g2Bytes = (static_cast<uint64_t>(hdr.g2W) * hdr.g2H * hdr.g2Ch * hdr.quantBits) / 8u;
        const uint64_t payloadBytes = g0Bytes + g1Bytes + g2Bytes;
        if ((g0Bytes % 4u) != 0u || (g1Bytes % 4u) != 0u || (g2Bytes % 4u) != 0u ||
            blob.size() < sizeof(MntcHeader) + payloadBytes) {
            MNR_LOG_ERROR("NtcDecoder: truncated or unaligned .mntc payload in %s (%zu < %llu)",
                          path.c_str(), blob.size(), static_cast<unsigned long long>(sizeof(MntcHeader) + payloadBytes));
            Destroy(device);
            return false;
        }

        MaterialEntry entry{};
        entry.slot = slot;
        entry.fileBytes = static_cast<uint32_t>(blob.size());
        entry.gridConfig = (g0Shift & 0xFu) |
                           ((g1Shift & 0xFu) << 4u) |
                           ((g2Shift & 0xFu) << 8u) |
                           ((hdr.quantBits == 8u ? 1u : 0u) << 12u);
        for (int c = 0; c < 8; ++c) {
            if (!std::isfinite(hdr.outScale[c]) || !std::isfinite(hdr.outBias[c])) {
                MNR_LOG_ERROR("NtcDecoder: non-finite affine header in %s", path.c_str());
                Destroy(device);
                return false;
            }
            entry.outScale[c] = hdr.outScale[c];
            entry.outBias[c] = hdr.outBias[c];
        }
        const uint64_t nextEnd = static_cast<uint64_t>(combinedLatents.size()) + payloadBytes;
        if (nextEnd > maxSsboRange) {
            MNR_LOG_ERROR("NtcDecoder: combined latent SSBO size (%llu) exceeds device limit (%llu)",
                          static_cast<unsigned long long>(nextEnd),
                          static_cast<unsigned long long>(maxSsboRange));
            Destroy(device);
            return false;
        }
        const uint32_t baseOff = static_cast<uint32_t>(combinedLatents.size());
        entry.g0ByteOffset = baseOff;
        entry.g1ByteOffset = baseOff + static_cast<uint32_t>(g0Bytes);
        entry.g2ByteOffset = baseOff + static_cast<uint32_t>(g0Bytes + g1Bytes);
        combinedLatents.insert(combinedLatents.end(),
                               blob.begin() + sizeof(MntcHeader),
                               blob.begin() + sizeof(MntcHeader) + static_cast<size_t>(payloadBytes));
        mTotalDiskBytes += blob.size();

        MaterialMetaGpu mg{};
        mg.gridOffsets[0] = entry.g0ByteOffset;
        mg.gridOffsets[1] = entry.g1ByteOffset;
        mg.gridOffsets[2] = entry.g2ByteOffset;
        mg.gridOffsets[3] = entry.gridConfig;
        for (int c = 0; c < 4; ++c) {
            mg.outScale0[c] = entry.outScale[c];
            mg.outScale1[c] = entry.outScale[c + 4];
            mg.outBias0[c] = entry.outBias[c];
            mg.outBias1[c] = entry.outBias[c + 4];
        }
        matMetaGpu.push_back(mg);
        mMaterials.push_back(std::move(entry));
    }

    mAllLatentsBytes = combinedLatents.size();
    mAllLatentsBuf = device.CreateBufferWithData(
        combinedLatents.data(), mAllLatentsBytes, rhi::BufferUsage::Storage, "NTC_AllLatentsINT4");
    mSharedWeightsBytes = flatWeights.size() * sizeof(float);
    mSharedWeightsBuf = device.CreateBufferWithData(
        flatWeights.data(), mSharedWeightsBytes, rhi::BufferUsage::Storage, "NTC_SharedDecoderWeights");
    if (hasFastWeights) {
        mFastWeightsBytes = fastWeights.size() * sizeof(float);
        mFastWeightsBuf = device.CreateBufferWithData(
            fastWeights.data(), mFastWeightsBytes, rhi::BufferUsage::Storage, "NTC_Fast32DecoderWeights");
        if (!mFastWeightsBuf.IsValid()) {
            MNR_LOG_WARN("NtcDecoder: failed to allocate Fast32 weights buffer; fast32 mode disabled");
            mFastWeightsBytes = 0;
        }
    }
    mMatMetaBytes = matMetaGpu.size() * sizeof(MaterialMetaGpu);
    mMatMetaBuf = device.CreateBufferWithData(
        matMetaGpu.data(), mMatMetaBytes, rhi::BufferUsage::Storage, "NTC_MaterialMetaGpu");

    const uint64_t decodeUboBytes = mUboStride * std::max<size_t>(mMaterials.size(), 1u);
    mDecodeUboBuf = device.CreateBuffer({decodeUboBytes, rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "NTC_DecodeTileUbo"});
    mPackUboBuf = device.CreateBuffer({mUboStride * 2u, rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "NTC_PackTileUbo"});
    mUnpackUboBuf = device.CreateBuffer({mUboStride * 2u, rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "NTC_UnpackTileUbo"});
    mTranscodeUboBuf = device.CreateBuffer({mUboStride * 12u, rhi::BufferUsage::Uniform, rhi::MemoryUsage::CpuToGpu, true, "NTC_TranscodeMipUbo"});

    const bool coreBuffersOk =
        mAllLatentsBuf.IsValid() && mSharedWeightsBuf.IsValid() && mMatMetaBuf.IsValid() &&
        mDecodeUboBuf.IsValid() && device.GetBufferMappedPtr(mDecodeUboBuf) != nullptr &&
        mPackUboBuf.IsValid() && device.GetBufferMappedPtr(mPackUboBuf) != nullptr &&
        mUnpackUboBuf.IsValid() && device.GetBufferMappedPtr(mUnpackUboBuf) != nullptr &&
        mTranscodeUboBuf.IsValid() && device.GetBufferMappedPtr(mTranscodeUboBuf) != nullptr;
    if (!coreBuffersOk) {
        MNR_LOG_ERROR("NtcDecoder::Initialize: core GPU buffer or host-mapped UBO allocation failed");
        Destroy(device);
        return false;
    }

    if (!CreateComputePipelines(device)) {
        Destroy(device);
        return false;
    }

    mInitialized = true;
    mLatentsResident = true;
    mAssetInitMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tInit0).count();
    MNR_LOG_INFO("NtcDecoder initialized in %.1f ms [tier=%s]: %zu unified .mntc materials (%.2f MiB disk | 64w=%.1f KiB, fast32=%s | ETC2=%d BC=%d)",
                 mAssetInitMs,
                 NtcBitrateTierId(mBitrateTier),
                 mMaterials.size(),
                 static_cast<double>(mTotalDiskBytes) / (1024.0 * 1024.0),
                 static_cast<double>(mSharedWeightsFileBytes) / 1024.0,
                 hasFastWeights ? "OK" : "none",
                 device.GetCaps().supportsEtc2 ? 1 : 0,
                 device.GetCaps().supportsBc ? 1 : 0);
    return true;
}

bool NtcDecoder::CreateComputePipelines(rhi::IRhiDevice& device) {
    // 1. Direct GPU Compute Tile Decoder layout (binding 0 = dynamic UBO)
    mDecodeLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBufferDynamic, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::StorageBuffer,        1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::StorageBuffer,        1, rhi::ShaderStage::Compute},
            {3, rhi::BindingType::StorageTexture,       1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {4, rhi::BindingType::StorageTexture,       1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {5, rhi::BindingType::StorageTexture,       1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
        },
        "NtcDecodeLayout"
    });
    mCanDecodeFp16 = mHasRg8Storage && device.GetCaps().supportsFloat16 &&
                     HasShaderAsset(device, "ntc_decode_tile_fp16.comp");

    // 2. NPU Tile Pack layout
    mPackLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::StorageBuffer, 1, rhi::ShaderStage::Compute},
        },
        "NtcPackLayout"
    });

    // 3. NPU Tile Unpack layout
    mUnpackLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBuffer,  1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::StorageBuffer,  1, rhi::ShaderStage::Compute},
            {2, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {3, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {4, rhi::BindingType::StorageTexture, 1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
        },
        "NtcUnpackLayout"
    });

    // 4. Online Block Transcoder layout
    mTranscodeLayout = device.CreateBindGroupLayout({
        {
            {0, rhi::BindingType::UniformBufferDynamic, 1, rhi::ShaderStage::Compute},
            {1, rhi::BindingType::SampledTexture,       1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {2, rhi::BindingType::SampledTexture,       1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {3, rhi::BindingType::SampledTexture,       1, rhi::ShaderStage::Compute, rhi::TextureType::Tex2DArray},
            {4, rhi::BindingType::StorageBuffer,        1, rhi::ShaderStage::Compute},
            {5, rhi::BindingType::StorageBuffer,        1, rhi::ShaderStage::Compute},
            {6, rhi::BindingType::StorageBuffer,        1, rhi::ShaderStage::Compute},
        },
        "NtcTranscodeLayout"
    });
    mCanTranscodeEtc2 = device.GetCaps().supportsEtc2 && HasShaderAsset(device, "ntc_transcode_etc2.comp");
    mCanTranscodeBc = device.GetCaps().supportsBc && HasShaderAsset(device, "ntc_transcode_bc.comp");

    using E = rhi::BindGroupEntry;
    mDecodeGroup = device.CreateBindGroup({
        mDecodeLayout,
        {
            E::UniformDynamic(0, mDecodeUboBuf, sizeof(DecodeTileUbo)),
            E::StorageBuf(1, mAllLatentsBuf),
            E::StorageBuf(2, mSharedWeightsBuf),
        },
        "NtcDecodeGroup"
    });

    bool allGroupsOk = mDecodeGroup.IsValid();
    for (int s = 0; s < 2; ++s) {
        mPackGroups[s] = device.CreateBindGroup({mPackLayout, {}, "NtcPackGroup"});
        mTranscodeGroups[s] = device.CreateBindGroup({
            mTranscodeLayout,
            {E::UniformDynamic(0, mTranscodeUboBuf, sizeof(TranscodeUbo))},
            "NtcTranscodeGroup"
        });
        allGroupsOk = allGroupsOk && mPackGroups[s].IsValid() && mTranscodeGroups[s].IsValid();
        for (int sc = 0; sc < 2; ++sc) {
            mUnpackGroups[sc][s] = device.CreateBindGroup({mUnpackLayout, {}, "NtcUnpackGroup"});
            allGroupsOk = allGroupsOk && mUnpackGroups[sc][s].IsValid();
        }
    }

    return mDecodeLayout.IsValid() && mPackLayout.IsValid() &&
           mUnpackLayout.IsValid() && mTranscodeLayout.IsValid() && allGroupsOk;
}

rhi::PipelineHandle NtcDecoder::EnsureGpuDecodePipeline(rhi::IRhiDevice& device, bool wantFp16, bool& outActualFp16) {
    outActualFp16 = false;
    if (!mHasRg8Storage || !mDecodeLayout.IsValid()) return {};
    if (wantFp16 && mCanDecodeFp16) {
        if (!mDecodeFp16Pipe.IsValid()) {
            const auto t0 = std::chrono::steady_clock::now();
            mDecodeFp16Pipe = device.CreateComputePipeline({"ntc_decode_tile_fp16.comp", {mDecodeLayout}, 0, "NtcDecodeFp16Pipe"});
            mGpuDecFp16CompileMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!mDecodeFp16Pipe.IsValid()) mCanDecodeFp16 = false;
        }
        if (mDecodeFp16Pipe.IsValid()) {
            outActualFp16 = true;
            return mDecodeFp16Pipe;
        }
    }
    if (!mDecodeFp32Pipe.IsValid()) {
        const auto t0 = std::chrono::steady_clock::now();
        mDecodeFp32Pipe = device.CreateComputePipeline({"ntc_decode_tile.comp", {mDecodeLayout}, 0, "NtcDecodeFp32Pipe"});
        mGpuDecFp32CompileMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return mDecodeFp32Pipe;
}

bool NtcDecoder::EnsurePackUnpackPipelines(rhi::IRhiDevice& device) {
    if (!mHasRg8Storage || !mPackLayout.IsValid() || !mUnpackLayout.IsValid()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    bool compiled = false;
    if (!mPackPipe.IsValid()) {
        mPackPipe = device.CreateComputePipeline({"ntc_pack_tile.comp", {mPackLayout}, 0, "NtcPackPipe"});
        compiled = true;
    }
    if (!mUnpackPipe.IsValid()) {
        mUnpackPipe = device.CreateComputePipeline({"ntc_unpack_tile.comp", {mUnpackLayout}, 0, "NtcUnpackPipe"});
        compiled = true;
    }
    if (compiled) {
        mPackUnpackCompileMs += std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return mPackPipe.IsValid() && mUnpackPipe.IsValid();
}

rhi::PipelineHandle NtcDecoder::EnsureTranscodePipeline(rhi::IRhiDevice& device, bool& outUseEtc2) {
    outUseEtc2 = false;
    if (!mTranscodeLayout.IsValid()) return {};
    if (mCanTranscodeEtc2) {
        if (!mTranscodeEtc2Pipe.IsValid()) {
            const auto t0 = std::chrono::steady_clock::now();
            mTranscodeEtc2Pipe = device.CreateComputePipeline({
                "ntc_transcode_etc2.comp", {mTranscodeLayout}, sizeof(uint32_t) * 2u, "NtcTranscodeEtc2Pipe"
            });
            mTranscodeEtc2CompileMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!mTranscodeEtc2Pipe.IsValid()) mCanTranscodeEtc2 = false;
        }
        if (mTranscodeEtc2Pipe.IsValid()) {
            outUseEtc2 = true;
            return mTranscodeEtc2Pipe;
        }
    }
    if (mCanTranscodeBc) {
        if (!mTranscodeBcPipe.IsValid()) {
            const auto t0 = std::chrono::steady_clock::now();
            mTranscodeBcPipe = device.CreateComputePipeline({
                "ntc_transcode_bc.comp", {mTranscodeLayout}, sizeof(uint32_t) * 2u, "NtcTranscodeBcPipe"
            });
            mTranscodeBcCompileMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!mTranscodeBcPipe.IsValid()) mCanTranscodeBc = false;
        }
        if (mTranscodeBcPipe.IsValid()) {
            outUseEtc2 = false;
            return mTranscodeBcPipe;
        }
    }
    return {};
}

void NtcDecoder::DestroyComputePipelines(rhi::IRhiDevice& device) {
    device.DestroyPipeline(mDecodeFp32Pipe);
    device.DestroyPipeline(mDecodeFp16Pipe);
    device.DestroyPipeline(mPackPipe);
    device.DestroyPipeline(mUnpackPipe);
    device.DestroyPipeline(mTranscodeEtc2Pipe);
    device.DestroyPipeline(mTranscodeBcPipe);

    device.DestroyBindGroup(mDecodeGroup);
    for (int s = 0; s < 2; ++s) {
        device.DestroyBindGroup(mPackGroups[s]);
        device.DestroyBindGroup(mTranscodeGroups[s]);
        for (int sc = 0; sc < 2; ++sc) {
            device.DestroyBindGroup(mUnpackGroups[sc][s]);
        }
    }

    device.DestroyBindGroupLayout(mDecodeLayout);
    device.DestroyBindGroupLayout(mPackLayout);
    device.DestroyBindGroupLayout(mUnpackLayout);
    device.DestroyBindGroupLayout(mTranscodeLayout);

    mCanDecodeFp16 = false;
    mCanTranscodeEtc2 = false;
    mCanTranscodeBc = false;
    mGpuDecFp16CompileMs = 0.0f;
    mGpuDecFp32CompileMs = 0.0f;
    mPackUnpackCompileMs = 0.0f;
    mTranscodeEtc2CompileMs = 0.0f;
    mTranscodeBcCompileMs = 0.0f;
}

bool NtcDecoder::AllocateCacheArrays(rhi::IRhiDevice& device, uint32_t outRes, uint32_t layerCount) {
    if (mCacheValid && mCacheRes == outRes && mCacheLayers == layerCount) {
        UpdateDecodeOutputViews(device, mStorageAlbedoView, mStorageNormalView, mStorageOrmView);
        return true;
    }
    DestroyCacheArrays(device);
    if (!mHasRg8Storage) {
        MNR_LOG_ERROR("NtcDecoder: device lacks StorageImageExtendedFormats / R8G8_Unorm storage");
        return false;
    }

    auto makeArray = [&](rhi::Format createFmt, rhi::Format storageViewFmt,
                         bool mutableFmt, const char* name,
                         rhi::TextureHandle& outTex, rhi::TextureViewHandle& outStorageView) -> bool {
        const auto createSup = device.QueryFormatSupport(createFmt);
        const auto storageSup = device.QueryFormatSupport(storageViewFmt);
        if (!storageSup.storageImage) return false;
        const uint32_t mipLevels = (createSup.linearBlit && outRes > 1u)
                                       ? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(outRes)))) + 1u)
                                       : 1u;

        rhi::TextureUsage usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
                                  rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
        if (mutableFmt) usage = usage | rhi::TextureUsage::MutableFormat;

        outTex = device.CreateTexture({
            outRes, outRes, mipLevels, layerCount, rhi::TextureType::Tex2DArray, createFmt, usage, name
        });
        if (!outTex.IsValid()) return false;

        outStorageView = device.CreateTextureView({
            outTex, rhi::TextureType::Tex2DArray, storageViewFmt, rhi::TextureUsage::Storage,
            0, 1, 0, layerCount, name
        });
        return outStorageView.IsValid();
    };

    if (!makeArray(rhi::Format::R8G8B8A8_Srgb, rhi::Format::R8G8B8A8_Unorm, true,
                   "NTC_CacheAlbedoSRGB", mCacheAlbedo, mStorageAlbedoView) ||
        !makeArray(rhi::Format::R8G8_Unorm, rhi::Format::R8G8_Unorm, false,
                   "NTC_CacheNormalRG8", mCacheNormal, mStorageNormalView) ||
        !makeArray(rhi::Format::R8G8B8A8_Unorm, rhi::Format::R8G8B8A8_Unorm, false,
                   "NTC_CacheOrmRGBA8", mCacheOrm, mStorageOrmView)) {
        DestroyCacheArrays(device);
        return false;
    }

    mCacheRes = outRes;
    mCacheLayers = layerCount;
    mCacheValid = true;
    UpdateDecodeOutputViews(device, mStorageAlbedoView, mStorageNormalView, mStorageOrmView);
    return true;
}

void NtcDecoder::DestroyCacheArrays(rhi::IRhiDevice& device) {
    device.DestroyTextureView(mStorageAlbedoView);
    device.DestroyTextureView(mStorageNormalView);
    device.DestroyTextureView(mStorageOrmView);
    device.DestroyTexture(mCacheAlbedo);
    device.DestroyTexture(mCacheNormal);
    device.DestroyTexture(mCacheOrm);
    mCacheValid = false;
    mCacheRes = 0;
    mCacheLayers = 0;
    ResetBindGroups(device);
}

void NtcDecoder::DestroyTranscodeArrays(rhi::IRhiDevice& device) {
    device.DestroyTexture(mTranscodeAlbedo);
    device.DestroyTexture(mTranscodeNormal);
    device.DestroyTexture(mTranscodeOrm);
    mTranscodeValid = false;
    mTranscodeRes = 0;
    mTranscodeLayers = 0;
}

void NtcDecoder::ResetBindGroups(rhi::IRhiDevice& device) {
    device.DestroyBindGroup(mDecodeGroup);
    for (int s = 0; s < 2; ++s) {
        device.DestroyBindGroup(mPackGroups[s]);
        device.DestroyBindGroup(mTranscodeGroups[s]);
        for (int sc = 0; sc < 2; ++sc) {
            device.DestroyBindGroup(mUnpackGroups[sc][s]);
        }
    }
    if (!mDecodeLayout.IsValid() || !mPackLayout.IsValid() ||
        !mUnpackLayout.IsValid() || !mTranscodeLayout.IsValid()) {
        return;
    }

    using E = rhi::BindGroupEntry;
    std::vector<rhi::BindGroupEntry> decodeEntries;
    if (mDecodeUboBuf.IsValid()) {
        decodeEntries.push_back(E::UniformDynamic(0, mDecodeUboBuf, sizeof(DecodeTileUbo)));
    }
    if (mAllLatentsBuf.IsValid()) {
        decodeEntries.push_back(E::StorageBuf(1, mAllLatentsBuf));
    }
    if (mSharedWeightsBuf.IsValid()) {
        decodeEntries.push_back(E::StorageBuf(2, mSharedWeightsBuf));
    }
    mDecodeGroup = device.CreateBindGroup({mDecodeLayout, std::move(decodeEntries), "NtcDecodeGroup"});

    for (int s = 0; s < 2; ++s) {
        mPackGroups[s] = device.CreateBindGroup({mPackLayout, {}, "NtcPackGroup"});
        std::vector<rhi::BindGroupEntry> transEntries;
        if (mTranscodeUboBuf.IsValid()) {
            transEntries.push_back(E::UniformDynamic(0, mTranscodeUboBuf, sizeof(TranscodeUbo)));
        }
        mTranscodeGroups[s] = device.CreateBindGroup({mTranscodeLayout, std::move(transEntries), "NtcTranscodeGroup"});
        for (int sc = 0; sc < 2; ++sc) {
            mUnpackGroups[sc][s] = device.CreateBindGroup({mUnpackLayout, {}, "NtcUnpackGroup"});
        }
    }
    if (mNpuSlots[0].inBuf.IsValid() && mNpuSlots[0].outBuf.IsValid()) {
        UpdateNpuSlotDescriptors(device);
    }
}

void NtcDecoder::UpdateUnpackScratchViews(rhi::IRhiDevice& device, int scratchIdx,
                                          rhi::TextureViewHandle albView,
                                          rhi::TextureViewHandle norView,
                                          rhi::TextureViewHandle ormView) {
    if (scratchIdx < 0 || scratchIdx > 1 || !albView.IsValid() || !norView.IsValid() || !ormView.IsValid()) return;
    using E = rhi::BindGroupEntry;
    for (int s = 0; s < 2; ++s) {
        if (!mUnpackGroups[scratchIdx][s].IsValid()) continue;
        device.UpdateBindGroup(mUnpackGroups[scratchIdx][s], {
            E::StorageTexView(2, albView),
            E::StorageTexView(3, norView),
            E::StorageTexView(4, ormView),
        });
    }
}

void NtcDecoder::UpdateDecodeOutputViews(rhi::IRhiDevice& device,
                                         rhi::TextureViewHandle albView,
                                         rhi::TextureViewHandle norView,
                                         rhi::TextureViewHandle ormView) {
    if (!mDecodeGroup.IsValid() || !albView.IsValid() || !norView.IsValid() || !ormView.IsValid()) return;
    using E = rhi::BindGroupEntry;
    device.UpdateBindGroup(mDecodeGroup, {
        E::StorageTexView(3, albView),
        E::StorageTexView(4, norView),
        E::StorageTexView(5, ormView),
    });
    UpdateUnpackScratchViews(device, 0, albView, norView, ormView);
}

bool NtcDecoder::CreateScratchTarget(rhi::IRhiDevice& device, uint32_t outRes, ScratchMaterialTarget& out) {
    DestroyScratchTarget(device, out);

    auto makeLayer1 = [&](rhi::Format createFmt, rhi::Format storageViewFmt,
                          bool mutableFmt, const char* name,
                          rhi::TextureHandle& tex, rhi::TextureViewHandle& outStorageView,
                          rhi::TextureViewHandle* outExtraUnormSample) -> bool {
        const auto createSup = device.QueryFormatSupport(createFmt);
        const uint32_t mipLevels = (createSup.linearBlit && outRes > 1u)
                                       ? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(outRes)))) + 1u)
                                       : 1u;
        rhi::TextureUsage usage = rhi::TextureUsage::Sampled | rhi::TextureUsage::Storage |
                                  rhi::TextureUsage::TransferSrc | rhi::TextureUsage::TransferDst;
        if (mutableFmt) usage = usage | rhi::TextureUsage::MutableFormat;

        tex = device.CreateTexture({
            outRes, outRes, mipLevels, 1, rhi::TextureType::Tex2DArray, createFmt, usage, name
        });
        if (!tex.IsValid()) return false;

        if (outExtraUnormSample) {
            *outExtraUnormSample = device.CreateTextureView({
                tex, rhi::TextureType::Tex2DArray, rhi::Format::R8G8B8A8_Unorm, rhi::TextureUsage::Sampled,
                0, mipLevels, 0, 1, name
            });
            if (!outExtraUnormSample->IsValid()) return false;
        }
        outStorageView = device.CreateTextureView({
            tex, rhi::TextureType::Tex2DArray, storageViewFmt, rhi::TextureUsage::Storage,
            0, 1, 0, 1, name
        });
        return outStorageView.IsValid();
    };

    if (!makeLayer1(rhi::Format::R8G8B8A8_Srgb, rhi::Format::R8G8B8A8_Unorm, true,
                    "NTC_ScratchAlbedo", out.albedo, out.albStorageView, &out.albUnormSampleView) ||
        !makeLayer1(rhi::Format::R8G8_Unorm, rhi::Format::R8G8_Unorm, false,
                    "NTC_ScratchNormal", out.normal, out.norStorageView, nullptr) ||
        !makeLayer1(rhi::Format::R8G8B8A8_Unorm, rhi::Format::R8G8B8A8_Unorm, false,
                    "NTC_ScratchOrm", out.orm, out.ormStorageView, nullptr)) {
        DestroyScratchTarget(device, out);
        return false;
    }
    return true;
}

void NtcDecoder::DestroyScratchTarget(rhi::IRhiDevice& device, ScratchMaterialTarget& s) {
    device.DestroyTextureView(s.albUnormSampleView);
    device.DestroyTextureView(s.albStorageView);
    device.DestroyTextureView(s.norStorageView);
    device.DestroyTextureView(s.ormStorageView);
    device.DestroyTexture(s.albedo);
    device.DestroyTexture(s.normal);
    device.DestroyTexture(s.orm);
}

bool NtcDecoder::AllocateNpuTileSlots(rhi::IRhiDevice& device, const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec) {
    DestroyNpuTileSlots(device);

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
        const uint64_t inBytes = inDesc.ByteSize();
        const uint64_t outBytes = outDesc.ByteSize();
        bool okAll = true;
        for (int s = 0; s < 2; ++s) {
            mNpuSlots[s].inDesc = inDesc;
            mNpuSlots[s].outDesc = outDesc;
            rhi::ExternalSharedBufferInfo inExt{}, outExt{};
            bool okIn = device.CreateExternalSharedBuffer(
                inBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst, inExt, "NTC_TileInShared");
            bool okOut = okIn && device.CreateExternalSharedBuffer(
                outBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc | rhi::BufferUsage::TransferDst,
                outExt, "NTC_TileOutShared");
            if (!okIn || !okOut) {
                if (okIn) device.DestroyExternalSharedBuffer(inExt);
                okAll = false;
                break;
            }
            mNpuSlots[s].inBuf = inExt.buffer;
            mNpuSlots[s].inMapped = inExt.mappedPtr;
            mNpuSlots[s].inBytes = inExt.size;
            mNpuSlots[s].inNativeHandle = inExt.nativeHandle;
            mNpuSlots[s].inUsesForeignQueue = inExt.usesForeignQueue;

            mNpuSlots[s].outBuf = outExt.buffer;
            mNpuSlots[s].outMapped = outExt.mappedPtr;
            mNpuSlots[s].outBytes = outExt.size;
            mNpuSlots[s].outNativeHandle = outExt.nativeHandle;
            mNpuSlots[s].outUsesForeignQueue = outExt.usesForeignQueue;
            mNpuSlots[s].isZeroCopy = true;
        }
        if (okAll) {
            const bool clearedOk = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                for (int s = 0; s < 2; ++s) {
                    cmd.FillBuffer(mNpuSlots[s].inBuf, 0, 0, 0u);
                    cmd.FillBuffer(mNpuSlots[s].outBuf, 0, 0, 0u);
                }
            });
            if (clearedOk) {
                allocatedZeroCopy = true;
            } else {
                MNR_LOG_WARN("NtcDecoder::AllocateNpuTileSlots: GPU zero-fill submit failed on zero-copy slots -> falling back to staging");
                DestroyNpuTileSlots(device);
            }
        } else {
            DestroyNpuTileSlots(device);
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
        const uint64_t inBytes = inDesc.ByteSize();
        const uint64_t outBytes = outDesc.ByteSize();
        for (int s = 0; s < 2; ++s) {
            mNpuSlots[s].inDesc = inDesc;
            mNpuSlots[s].outDesc = outDesc;
            mNpuSlots[s].isZeroCopy = false;
            mNpuSlots[s].inBuf = device.CreateBuffer({
                inBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferDst,
                rhi::MemoryUsage::GpuToCpu, true, "NTC_TileInStaging"
            });
            mNpuSlots[s].inMapped = device.GetBufferMappedPtr(mNpuSlots[s].inBuf);
            mNpuSlots[s].inBytes = device.GetBufferSize(mNpuSlots[s].inBuf);

            mNpuSlots[s].outBuf = device.CreateBuffer({
                outBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc,
                rhi::MemoryUsage::CpuToGpu, true, "NTC_TileOutStaging"
            });
            mNpuSlots[s].outMapped = device.GetBufferMappedPtr(mNpuSlots[s].outBuf);
            mNpuSlots[s].outBytes = device.GetBufferSize(mNpuSlots[s].outBuf);

            if (!mNpuSlots[s].inBuf.IsValid() || !mNpuSlots[s].inMapped ||
                !mNpuSlots[s].outBuf.IsValid() || !mNpuSlots[s].outMapped) {
                MNR_LOG_ERROR("NtcDecoder::AllocateNpuTileSlots: staging buffer or host mapping failed for slot %d", s);
                DestroyNpuTileSlots(device);
                return false;
            }

            std::memset(mNpuSlots[s].outMapped, 0, static_cast<size_t>(outBytes));
            device.FlushMappedBuffer(mNpuSlots[s].outBuf, 0, outBytes);
        }
    }

    UpdateNpuSlotDescriptors(device);
    return true;
}

void NtcDecoder::DestroyNpuTileSlots(rhi::IRhiDevice& device) {
    if (mNpuRuntime && mNpuZeroCopyBound) {
        mNpuRuntime->UnbindZeroCopySlots();
        mNpuZeroCopyBound = false;
    }
    for (int s = 0; s < 2; ++s) {
        if (mNpuSlots[s].isZeroCopy) {
            rhi::ExternalSharedBufferInfo inInfo{mNpuSlots[s].inBuf, mNpuSlots[s].inNativeHandle,
                                                 mNpuSlots[s].inMapped, mNpuSlots[s].inBytes,
                                                 mNpuSlots[s].inUsesForeignQueue};
            rhi::ExternalSharedBufferInfo outInfo{mNpuSlots[s].outBuf, mNpuSlots[s].outNativeHandle,
                                                  mNpuSlots[s].outMapped, mNpuSlots[s].outBytes,
                                                  mNpuSlots[s].outUsesForeignQueue};
            device.DestroyExternalSharedBuffer(inInfo);
            device.DestroyExternalSharedBuffer(outInfo);
        } else {
            device.DestroyBuffer(mNpuSlots[s].inBuf);
            device.DestroyBuffer(mNpuSlots[s].outBuf);
        }
        mNpuSlots[s] = NpuTileSlot{};
    }
    // Purge stale NPU input/output buffer bindings from pack/unpack groups without disturbing decode/transcode groups
    for (int s = 0; s < 2; ++s) {
        device.DestroyBindGroup(mPackGroups[s]);
        if (mPackLayout.IsValid()) {
            mPackGroups[s] = device.CreateBindGroup({mPackLayout, {}, "NtcPackGroup"});
        }
        for (int sc = 0; sc < 2; ++sc) {
            device.DestroyBindGroup(mUnpackGroups[sc][s]);
            if (mUnpackLayout.IsValid()) {
                mUnpackGroups[sc][s] = device.CreateBindGroup({mUnpackLayout, {}, "NtcUnpackGroup"});
            }
        }
    }
}

void NtcDecoder::UpdateNpuSlotDescriptors(rhi::IRhiDevice& device) {
    using E = rhi::BindGroupEntry;
    for (int s = 0; s < 2; ++s) {
        if (!mNpuSlots[s].inBuf.IsValid() || !mNpuSlots[s].outBuf.IsValid()) continue;
        const uint64_t uboOff = mUboStride * static_cast<uint64_t>(s);
        device.UpdateBindGroup(mPackGroups[s], {
            E::Uniform(0, mPackUboBuf, sizeof(PackTileUbo), uboOff),
            E::StorageBuf(1, mAllLatentsBuf),
            E::StorageBuf(2, mNpuSlots[s].inBuf),
        });
        for (int sc = 0; sc < 2; ++sc) {
            device.UpdateBindGroup(mUnpackGroups[sc][s], {
                E::Uniform(0, mUnpackUboBuf, sizeof(UnpackTileUbo), uboOff),
                E::StorageBuf(1, mNpuSlots[s].outBuf),
            });
        }
    }
    if (mCacheValid && mStorageAlbedoView.IsValid() && mStorageNormalView.IsValid() && mStorageOrmView.IsValid()) {
        UpdateUnpackScratchViews(device, 0, mStorageAlbedoView, mStorageNormalView, mStorageOrmView);
    }
}

bool NtcDecoder::EnsureNpuRuntime(rhi::IRhiDevice& device, const NeuralRuntimeManager* runtimeMgr,
                                  int backendPref, std::string& outReason) {
    outReason.clear();
    if (!runtimeMgr) {
        outReason = "NeuralRuntimeManager unavailable";
        return false;
    }
    if (mNpuRuntime && mNpuRuntime->IsModelLoaded()) {
        if (backendPref == mLoadedNpuBackendPref ||
            (backendPref == 0 && IsMobileNeuralRuntimeKind(mNpuRuntime->GetKind())) ||
            (backendPref == 2)) {
            mLoadedNpuBackendPref = backendPref;
            return true;
        }
    }
    DestroyNpuRuntime(device);
    const auto tNpuInit0 = std::chrono::steady_clock::now();

    if (backendPref == 0) {
        bool hasMobileNpu = false;
        for (const auto& p : runtimeMgr->GetProbeReport()) {
            if (p.available && IsMobileNeuralRuntimeKind(p.kind)) {
                hasMobileNpu = true;
                break;
            }
        }
        if (!hasMobileNpu) {
            outReason = "Auto selected zero-copy GPU Compute FP16 (select 'NPU Single-Graph' for DirectML preview)";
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
    if (backendPref == 0 && !IsMobileNeuralRuntimeKind(rt->GetKind())) {
        rt->Unload();
        outReason = "Auto selected zero-copy GPU Compute FP16 (select 'NPU Single-Graph' for DirectML preview)";
        return false;
    }
    if (backendPref == 2 && rt->GetKind() == NeuralBackendKind::OnnxRuntimeCpu) {
        outReason = "Requested NPU/DirectML unavailable -> downgraded to ONNX Runtime CPU";
    }

    mNpuRuntime = std::move(rt);
    mLoadedNpuBackendPref = backendPref;

    NeuralTensorSpec inSpec = mNpuRuntime->GetPreferredInputSpec();
    NeuralTensorSpec outSpec = mNpuRuntime->GetPreferredOutputSpec();
    if (!AllocateNpuTileSlots(device, inSpec, outSpec)) {
        outReason = "NPU tile slot allocation failed -> GPU Compute fallback";
        DestroyNpuRuntime(device);
        return false;
    }

    if (mNpuRuntime->SupportsZeroCopyHandles() && mNpuSlots[0].isZeroCopy && mNpuSlots[1].isZeroCopy) {
        bool foreignReleaseOk = true;
        if (mSupportsForeignQueue &&
            (mNpuSlots[0].inUsesForeignQueue || mNpuSlots[0].outUsesForeignQueue)) {
            foreignReleaseOk = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                for (int s = 0; s < 2; ++s) {
                    if (mNpuSlots[s].inUsesForeignQueue) {
                        cmd.ReleaseBufferToForeignQueue(mNpuSlots[s].inBuf, mNpuSlots[s].inReleasedToForeign, true);
                    }
                    if (mNpuSlots[s].outUsesForeignQueue) {
                        cmd.ReleaseBufferToForeignQueue(mNpuSlots[s].outBuf, mNpuSlots[s].outReleasedToForeign, true);
                    }
                }
            });
        }

        std::string bindErr;
        bool boundOk = false;
        if (foreignReleaseOk) {
            std::vector<NeuralBufferView> inViews(2), outViews(2);
            for (int s = 0; s < 2; ++s) {
                inViews[s] = {mNpuSlots[s].inMapped, mNpuSlots[s].inNativeHandle,
                              mNpuSlots[s].inDesc.ByteSize(), static_cast<uint32_t>(s), mNpuSlots[s].inDesc};
                outViews[s] = {mNpuSlots[s].outMapped, mNpuSlots[s].outNativeHandle,
                               mNpuSlots[s].outDesc.ByteSize(), static_cast<uint32_t>(s), mNpuSlots[s].outDesc};
            }
            boundOk = mNpuRuntime->BindZeroCopySlots(inViews, outViews, bindErr);
        } else {
            bindErr = "Foreign queue release GPU submit failed";
        }
        if (boundOk) {
            mNpuZeroCopyBound = true;
        } else {
            MNR_LOG_WARN("NtcDecoder: zero-copy bind failed (%s); falling back to FP32 NCHW staging", bindErr.c_str());
            if (!AllocateNpuTileSlots(device, NeuralTensorSpec{}, NeuralTensorSpec{})) {
                outReason = "NPU staging fallback allocation failed";
                DestroyNpuRuntime(device);
                return false;
            }
        }
    }
    mNpuRuntimeInitMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tNpuInit0).count();
    MNR_LOG_INFO("NtcDecoder: NPU runtime initialized in %.1f ms (%s, zc=%d)",
                 mNpuRuntimeInitMs, mNpuRuntime->GetName(), mNpuZeroCopyBound ? 1 : 0);
    return true;
}

void NtcDecoder::DestroyNpuRuntime(rhi::IRhiDevice& device) {
    DestroyNpuTileSlots(device);
    if (mNpuRuntime) {
        mNpuRuntime->Unload();
        mNpuRuntime.reset();
    }
    mLoadedNpuBackendPref = -1;
    mNpuRuntimeInitMs = 0.0f;
}

void NtcDecoder::GenerateCacheMipmaps(rhi::ICommandList& cmd) {
    cmd.GenerateMipmaps(mCacheAlbedo);
    cmd.GenerateMipmaps(mCacheNormal);
    cmd.GenerateMipmaps(mCacheOrm);
}

bool NtcDecoder::DecodeViaGpuCompute(rhi::IRhiDevice& device, uint32_t outRes, uint32_t mipLevel, bool useFp16) {
    bool actualFp16 = false;
    rhi::PipelineHandle pipe = EnsureGpuDecodePipeline(device, useFp16, actualFp16);
    if (!pipe.IsValid()) return false;
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());

    auto* uboBase = static_cast<uint8_t*>(device.GetBufferMappedPtr(mDecodeUboBuf));
    if (!uboBase || !mDecodeGroup.IsValid()) {
        MNR_LOG_ERROR("NtcDecoder::DecodeViaGpuCompute: invalid UBO mapping or bind group");
        return false;
    }
    for (uint32_t i = 0; i < matCount; ++i) {
        const auto& m = mMaterials[i];
        DecodeTileUbo u{};
        u.tileRect[0] = 0; u.tileRect[1] = 0; u.tileRect[2] = outRes; u.tileRect[3] = outRes;
        u.mipAndLayer[0] = outRes; u.mipAndLayer[1] = mipLevel; u.mipAndLayer[2] = i; u.mipAndLayer[3] = m.g0ByteOffset;
        u.gridOffsets[0] = m.g1ByteOffset; u.gridOffsets[1] = m.g2ByteOffset; u.gridOffsets[2] = m.gridConfig;
        for (int c = 0; c < 4; ++c) {
            u.outScale0[c] = m.outScale[c]; u.outScale1[c] = m.outScale[c + 4];
            u.outBias0[c] = m.outBias[c];   u.outBias1[c] = m.outBias[c + 4];
        }
        std::memcpy(uboBase + mUboStride * static_cast<uint64_t>(i), &u, sizeof(u));
    }
    device.FlushMappedBuffer(mDecodeUboBuf, 0, mUboStride * matCount);

    const uint32_t gx = (outRes + 7u) / 8u;
    const uint32_t gy = (outRes + 7u) / 8u;

    std::vector<double> tsMs;
    const auto t0 = std::chrono::steady_clock::now();
    const rhi::ImmediateSubmitResult submitRes = device.ImmediateSubmitWithTimestamps(
        3u,
        [&](rhi::ICommandList& cmd, const std::function<void(uint32_t)>& mark) {
            cmd.TransitionTexture(mCacheAlbedo, rhi::ResourceState::StorageReadWrite);
            cmd.TransitionTexture(mCacheNormal, rhi::ResourceState::StorageReadWrite);
            cmd.TransitionTexture(mCacheOrm, rhi::ResourceState::StorageReadWrite);

            mark(0u);
            cmd.BindComputePipeline(pipe);
            for (uint32_t i = 0; i < matCount; ++i) {
                uint32_t dynOff = static_cast<uint32_t>(mUboStride * static_cast<uint64_t>(i));
                cmd.BindGroup(0, mDecodeGroup, &dynOff, 1);
                cmd.Dispatch(gx, gy, 1);
            }
            mark(1u);

            GenerateCacheMipmaps(cmd);
            mark(2u);
        },
        tsMs);
    const float totalMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!submitRes.executedOk) {
        MNR_LOG_ERROR("NtcDecoder::DecodeViaGpuCompute: GPU compute decode submission failed");
        mStats.valid = false;
        return false;
    }
    const bool gotStageTs = submitRes.timestampsValid;

    float gpuDecMs = (gotStageTs && tsMs.size() >= 3u) ? static_cast<float>(tsMs[1] - tsMs[0]) : -1.0f;
    float gpuMipMs = (gotStageTs && tsMs.size() >= 3u) ? static_cast<float>(tsMs[2] - tsMs[1]) : -1.0f;

    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);
    const uint32_t totalTiles = matCount * tilesPerAxis * tilesPerAxis;
    const double totalPix = static_cast<double>(matCount) * outRes * outRes;

    mStats.valid = true;
    mStats.graphicsBackend = device.GetBackend();
    mStats.executor = NeuralExecutorKind::GpuCompute;
    mStats.actualHardware = NeuralActualHardware::Gpu;
    mStats.bitrateTier = mBitrateTier;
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
    mStats.decodeOnlyMs = gpuDecMs;
    mStats.mipGenOnlyMs = gpuMipMs;
    mStats.transcodeOnlyMs = 0.0f;
    mStats.avgPerMaterialMs = totalMs / static_cast<float>(std::max(1u, matCount));
    mStats.avgPerTileMs = totalMs / static_cast<float>(std::max(1u, totalTiles));
    mStats.npuInferMs = 0.0f;
    mStats.throughputMPixPerSec = (totalMs > 0.001f) ? static_cast<float>((totalPix / 1e6) / (totalMs * 1e-3)) : 0.0f;
    mStats.activeBackendName = actualFp16 ? "GPU Compute FP16 (No-NPU)" : "GPU Compute FP32";
    mStats.activeDeviceDetail = device.GetCaps().deviceName + (actualFp16 ? " (fp16)" : " (fp32)");
    mStats.tensorMemoryPath = "GPU Direct SSBO -> 2D_ARRAY (Zero Host Copy)";
    return true;
}

bool NtcDecoder::DecodeViaNpuTiles(rhi::IRhiDevice& device, NeuralJobScheduler* scheduler, uint32_t outRes, uint32_t mipLevel) {
    if (!mNpuRuntime || !mNpuRuntime->IsModelLoaded() || !EnsurePackUnpackPipelines(device)) return false;

    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());
    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);

    struct TileWork { uint32_t matIdx, ox, oy; };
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

    if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
            cmd.TransitionTexture(mCacheAlbedo, rhi::ResourceState::StorageReadWrite);
            cmd.TransitionTexture(mCacheNormal, rhi::ResourceState::StorageReadWrite);
            cmd.TransitionTexture(mCacheOrm, rhi::ResourceState::StorageReadWrite);
        })) {
        MNR_LOG_ERROR("NtcDecoder::DecodeViaNpuTiles: cache transition GPU submit failed");
        return false;
    }

    auto writePackUbo = [&](int slot, const TileWork& tw) {
        const auto& mat = mMaterials[tw.matIdx];
        PackTileUbo u{};
        u.tileRect[0] = tw.ox; u.tileRect[1] = tw.oy; u.tileRect[2] = kTileSize; u.tileRect[3] = kTileSize;
        u.mipAndFormat[0] = outRes; u.mipAndFormat[1] = mipLevel; u.mipAndFormat[2] = inShaderFmt; u.mipAndFormat[3] = mat.g0ByteOffset;
        u.gridOffsets[0] = mat.g1ByteOffset; u.gridOffsets[1] = mat.g2ByteOffset; u.gridOffsets[2] = mat.gridConfig;
        device.UpdateBuffer(mPackUboBuf, &u, sizeof(u), mUboStride * static_cast<uint64_t>(slot));
    };

    auto writeUnpackUbo = [&](int slot, const TileWork& tw) {
        const auto& mat = mMaterials[tw.matIdx];
        UnpackTileUbo u{};
        u.tileRect[0] = tw.ox; u.tileRect[1] = tw.oy; u.tileRect[2] = kTileSize; u.tileRect[3] = kTileSize;
        u.mipAndLayer[0] = outRes; u.mipAndLayer[1] = outShaderFmt; u.mipAndLayer[2] = tw.matIdx;
        for (int c = 0; c < 4; ++c) {
            u.outScale0[c] = mat.outScale[c]; u.outScale1[c] = mat.outScale[c + 4];
            u.outBias0[c] = mat.outBias[c];   u.outBias1[c] = mat.outBias[c + 4];
        }
        device.UpdateBuffer(mUnpackUboBuf, &u, sizeof(u), mUboStride * static_cast<uint64_t>(slot));
    };

    auto recordPack = [&](rhi::ICommandList& cmd, int slot) {
        auto& sl = mNpuSlots[slot];
        if (sl.inUsesForeignQueue && mSupportsForeignQueue && sl.inReleasedToForeign) {
            cmd.AcquireBufferFromForeignQueue(sl.inBuf, sl.inReleasedToForeign);
        }
        cmd.BindComputePipeline(mPackPipe);
        cmd.BindGroup(0, mPackGroups[slot]);
        cmd.Dispatch(gx, gy, 1);
        cmd.ReleaseBufferToForeignQueue(sl.inBuf, sl.inReleasedToForeign, true);
    };

    auto recordUnpack = [&](rhi::ICommandList& cmd, int slot) {
        auto& sl = mNpuSlots[slot];
        cmd.AcquireBufferFromForeignQueue(sl.outBuf, sl.outReleasedToForeign);
        cmd.BindComputePipeline(mUnpackPipe);
        cmd.BindGroup(0, mUnpackGroups[0][slot]);
        cmd.Dispatch(gx, gy, 1);
        if (sl.outUsesForeignQueue && mSupportsForeignQueue) {
            cmd.ReleaseBufferToForeignQueue(sl.outBuf, sl.outReleasedToForeign, false);
        }
    };

    double accumNpuMs = 0.0;
    bool inferOk = true;
    std::string inferErr;

    if (totalTiles > 0) {
        writePackUbo(0, tiles[0]);
        if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                for (int s = 0; s < 2; ++s) {
                    if (mNpuSlots[s].outUsesForeignQueue && mSupportsForeignQueue && !mNpuSlots[s].outReleasedToForeign) {
                        cmd.ReleaseBufferToForeignQueue(mNpuSlots[s].outBuf, mNpuSlots[s].outReleasedToForeign, true);
                    }
                }
                recordPack(cmd, 0);
            })) {
            MNR_LOG_ERROR("NtcDecoder::DecodeViaNpuTiles: initial tile pack GPU submit failed");
            return false;
        }
        if (!mNpuSlots[0].isZeroCopy) device.InvalidateMappedBuffer(mNpuSlots[0].inBuf, 0, mNpuSlots[0].inBytes);
    }

    for (uint32_t k = 0; k < totalTiles && inferOk; ++k) {
        const int curSlot = static_cast<int>(k & 1u);
        const int nextSlot = curSlot ^ 1;
        const bool hasNext = (k + 1u < totalTiles);
        const bool hasPrev = (k > 0u);

        float curNpuMs = -1.0f;
        std::string curErr;
        bool gpuStepOk = true;
        auto runCurNpu = [&]() {
            NeuralBufferView inV{mNpuSlots[curSlot].inMapped, mNpuSlots[curSlot].inNativeHandle,
                                 mNpuSlots[curSlot].inDesc.ByteSize(), static_cast<uint32_t>(curSlot),
                                 mNpuSlots[curSlot].inDesc};
            NeuralBufferView outV{mNpuSlots[curSlot].outMapped, mNpuSlots[curSlot].outNativeHandle,
                                  mNpuSlots[curSlot].outDesc.ByteSize(), static_cast<uint32_t>(curSlot),
                                  mNpuSlots[curSlot].outDesc};
            curNpuMs = mNpuRuntime->InferBuffersSync(inV, outV, curErr);
        };

        auto runGpuStep = [&]() {
            if (hasPrev) {
                if (!mNpuSlots[nextSlot].isZeroCopy) device.FlushMappedBuffer(mNpuSlots[nextSlot].outBuf, 0, mNpuSlots[nextSlot].outBytes);
                writeUnpackUbo(nextSlot, tiles[k - 1u]);
            }
            if (hasNext) {
                writePackUbo(nextSlot, tiles[k + 1u]);
            }
            if (hasPrev || hasNext) {
                gpuStepOk = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                    if (hasPrev) recordUnpack(cmd, nextSlot);
                    if (hasNext) recordPack(cmd, nextSlot);
                });
                if (gpuStepOk && hasNext && !mNpuSlots[nextSlot].isZeroCopy) {
                    device.InvalidateMappedBuffer(mNpuSlots[nextSlot].inBuf, 0, mNpuSlots[nextSlot].inBytes);
                }
            }
        };

        if (scheduler && scheduler->IsRunning() && (hasNext || hasPrev)) {
            uint64_t tok = scheduler->Submit(runCurNpu, NeuralJobPriority::Low);
            runGpuStep();
            scheduler->WaitJob(tok);
        } else {
            runCurNpu();
            runGpuStep();
        }

        if (!gpuStepOk) {
            inferOk = false;
            inferErr = "GPU pack/unpack command submission failed";
            break;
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
        if (!mNpuSlots[lastSlot].isZeroCopy) device.FlushMappedBuffer(mNpuSlots[lastSlot].outBuf, 0, mNpuSlots[lastSlot].outBytes);
        writeUnpackUbo(lastSlot, tiles[totalTiles - 1u]);
        if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                recordUnpack(cmd, lastSlot);
                GenerateCacheMipmaps(cmd);
            })) {
            MNR_LOG_ERROR("NtcDecoder::DecodeViaNpuTiles: final unpack/mipmap GPU submit failed");
            return false;
        }
    }

    const float totalMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tStart).count();
    const double totalPix = static_cast<double>(matCount) * outRes * outRes;

    mStats.valid = true;
    mStats.graphicsBackend = device.GetBackend();
    mStats.executor = BackendKindToExecutor(mNpuRuntime->GetKind());
    mStats.actualHardware = mNpuRuntime->GetActualHardware();
    mStats.bitrateTier = mBitrateTier;
    mStats.usingNpu = true;
    mStats.usingHardwareNpu = (mStats.actualHardware == NeuralActualHardware::Npu);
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
    mStats.throughputMPixPerSec = (totalMs > 0.001f) ? static_cast<float>((totalPix / 1e6) / (totalMs * 1e-3)) : 0.0f;
    mStats.activeBackendName = mNpuRuntime->GetName();
    mStats.activeDeviceDetail = mNpuRuntime->GetActiveDeviceDetail();
    mStats.tensorMemoryPath = DescribeNtcTensorPath(mNpuSlots[0].inDesc, mNpuZeroCopyBound);
    return true;
}

bool NtcDecoder::DecodeAllMaterials(rhi::IRhiDevice& device,
                                    const NeuralRuntimeManager* runtimeMgr,
                                    NeuralJobScheduler* scheduler,
                                    int backendPref,
                                    int targetMip,
                                    bool allowFp16Compute) {
    if (!mInitialized || !mLatentsResident || mMaterials.empty() || !mHasRg8Storage) return false;
    DestroyTranscodeArrays(device);

    const uint32_t mip = static_cast<uint32_t>(std::clamp(targetMip, 0, 2));
    const uint32_t outRes = 1024u >> mip;
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());

    if (!AllocateCacheArrays(device, outRes, matCount)) return false;

    mStats = NtcDecodeStats{};
    mStats.requestedBackendPref = backendPref;
    mStats.diskBytes = mTotalDiskBytes;
    mStats.sharedWeightsBytes = mSharedWeightsFileBytes;
    mStats.activeLatentWeightsBytes = GetActiveLatentWeightsBytes();
    mStats.assetInitMs = mAssetInitMs;
    mStats.cacheVramBytes = CalcTextureArrayVramBytes(device, mCacheAlbedo, 4u) +
                            CalcTextureArrayVramBytes(device, mCacheNormal, 2u) +
                            CalcTextureArrayVramBytes(device, mCacheOrm, 4u);

    bool decoded = false;
    bool npuFailed = false;
    std::string fbReason;

    const bool wantsNpu = (backendPref == 0 || backendPref == 2);
    if (!wantsNpu) {
        DestroyNpuRuntime(device);
    } else if (EnsureNpuRuntime(device, runtimeMgr, backendPref, fbReason)) {
        decoded = DecodeViaNpuTiles(device, scheduler, outRes, mip);
        if (!decoded) {
            npuFailed = true;
            fbReason = "NPU tile execution failed -> auto-fallback to GPU Compute";
            DestroyNpuRuntime(device);
        }
    } else if (backendPref == 2) {
        npuFailed = true;
    }

    if (!decoded) {
        const bool useFp16 = (backendPref != 3) && allowFp16Compute && mCanDecodeFp16;
        decoded = DecodeViaGpuCompute(device, outRes, mip, useFp16);
        mStats.fallbackReason = fbReason;
    }

    if (decoded) {
        mStats.requestedBackendPref = backendPref;
        mStats.activeLatentWeightsBytes = GetActiveLatentWeightsBytes();
        mStats.assetInitMs = mAssetInitMs +
                             (mStats.usingNpu
                                  ? (mPackUnpackCompileMs + mNpuRuntimeInitMs)
                                  : (mStats.usingFp16Compute ? mGpuDecFp16CompileMs : mGpuDecFp32CompileMs));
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
    } else {
        DestroyCacheArrays(device);
        mStats.valid = false;
    }
    return decoded;
}

bool NtcDecoder::TranscodeAllMaterials(rhi::IRhiDevice& device,
                                       const NeuralRuntimeManager* runtimeMgr,
                                       NeuralJobScheduler* scheduler,
                                       int backendPref,
                                       int targetMip,
                                       bool allowFp16Compute) {
    if (!mInitialized || !mLatentsResident || mMaterials.empty() || !mHasRg8Storage) return false;

    bool useEtc2 = false;
    rhi::PipelineHandle transPipe = EnsureTranscodePipeline(device, useEtc2);
    if (!transPipe.IsValid()) {
        MNR_LOG_WARN("NtcDecoder::TranscodeAllMaterials: device lacks BOTH ETC2 and BC hardware texture compression");
        return false;
    }

    const rhi::Format albFmt = useEtc2 ? rhi::Format::ETC2_RGB8_Srgb : rhi::Format::BC1_Srgb;
    const rhi::Format norFmt = useEtc2 ? rhi::Format::EAC_RG11_Unorm : rhi::Format::BC5_Unorm;
    const rhi::Format ormFmt = useEtc2 ? rhi::Format::ETC2_RGB8_Unorm : rhi::Format::BC1_Unorm;
    const char* fmtLabel = useEtc2 ? "HW ETC2_SRGB + EAC_R11G11 (16 bpp)" : "HW BC1_SRGB + BC5_RG (16 bpp)";

    auto checkCompressedFmt = [&](rhi::Format f) -> bool {
        const auto s = device.QueryFormatSupport(f);
        return s.sampled && s.transferDst;
    };
    if (!checkCompressedFmt(albFmt) || !checkCompressedFmt(norFmt) || !checkCompressedFmt(ormFmt)) {
        MNR_LOG_WARN("NtcDecoder::TranscodeAllMaterials: target hardware compressed formats unsupported");
        return false;
    }

    DestroyCacheArrays(device);
    DestroyTranscodeArrays(device);
    mStats = NtcDecodeStats{};

    const uint32_t mip = static_cast<uint32_t>(std::clamp(targetMip, 0, 2));
    const uint32_t outRes = 1024u >> mip;
    const uint32_t matCount = static_cast<uint32_t>(mMaterials.size());
    const uint32_t mipLevels = static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(outRes)))) + 1u;

    std::string fbReason;
    bool useNpu = false;
    bool npuFailed = false;
    const bool wantsNpu = (backendPref == 0 || backendPref == 2);
    if (!wantsNpu) {
        DestroyNpuRuntime(device);
    } else if (EnsureNpuRuntime(device, runtimeMgr, backendPref, fbReason)) {
        useNpu = true;
    } else if (backendPref == 2) {
        npuFailed = true;
    }

    bool useFp16 = false;
    rhi::PipelineHandle gpuDecPipe;
    if (useNpu) {
        if (!EnsurePackUnpackPipelines(device)) {
            useNpu = false;
            npuFailed = true;
            fbReason = "NPU pack/unpack compute pipelines unavailable";
            DestroyNpuRuntime(device);
        }
    }
    if (!useNpu) {
        gpuDecPipe = EnsureGpuDecodePipeline(device, (backendPref != 3) && allowFp16Compute, useFp16);
    }
    const int scratchCount = (useNpu && matCount > 1u) ? 2 : 1;

    ScratchMaterialTarget scratches[2]{};
    auto destroyAllScratches = [&]() {
        DestroyScratchTarget(device, scratches[0]);
        DestroyScratchTarget(device, scratches[1]);
    };
    for (int sc = 0; sc < scratchCount; ++sc) {
        if (!CreateScratchTarget(device, outRes, scratches[sc])) {
            destroyAllScratches();
            return false;
        }
    }
    const uint32_t actualMips = std::min({
        mipLevels,
        device.GetTextureDesc(scratches[0].albedo).mipLevels,
        device.GetTextureDesc(scratches[0].normal).mipLevels,
        device.GetTextureDesc(scratches[0].orm).mipLevels
    });

    mTranscodeAlbedo = device.CreateTexture({
        outRes, outRes, actualMips, matCount, rhi::TextureType::Tex2DArray, albFmt,
        rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst, "NTC_TranscodeAlbedoHW"
    });
    mTranscodeNormal = device.CreateTexture({
        outRes, outRes, actualMips, matCount, rhi::TextureType::Tex2DArray, norFmt,
        rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst, "NTC_TranscodeNormalHW"
    });
    mTranscodeOrm = device.CreateTexture({
        outRes, outRes, actualMips, matCount, rhi::TextureType::Tex2DArray, ormFmt,
        rhi::TextureUsage::Sampled | rhi::TextureUsage::TransferDst, "NTC_TranscodeOrmHW"
    });
    if (!mTranscodeAlbedo.IsValid() || !mTranscodeNormal.IsValid() || !mTranscodeOrm.IsValid()) {
        destroyAllScratches();
        DestroyTranscodeArrays(device);
        return false;
    }

    struct MipPlan {
        uint32_t w, h, bx, by;
        uint32_t albOffBlocks, norOffBlocks, ormOffBlocks;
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

    auto* trUboBase = static_cast<uint8_t*>(device.GetBufferMappedPtr(mTranscodeUboBuf));
    if (!trUboBase) {
        MNR_LOG_ERROR("NtcDecoder::TranscodeAllMaterials: transcode UBO is not host-mapped");
        destroyAllScratches();
        DestroyTranscodeArrays(device);
        return false;
    }
    for (uint32_t m = 0; m < actualMips; ++m) {
        TranscodeUbo u{};
        u.mipInfo[0] = mipPlans[m].w; u.mipInfo[1] = mipPlans[m].h; u.mipInfo[2] = mipPlans[m].bx; u.mipInfo[3] = mipPlans[m].by;
        u.offsets[0] = m; u.offsets[1] = mipPlans[m].albOffBlocks; u.offsets[2] = mipPlans[m].norOffBlocks; u.offsets[3] = mipPlans[m].ormOffBlocks;
        std::memcpy(trUboBase + mUboStride * static_cast<uint64_t>(m), &u, sizeof(u));
    }
    device.FlushMappedBuffer(mTranscodeUboBuf, 0, mUboStride * actualMips);

    const uint64_t tmpAlbBytes = static_cast<uint64_t>(totalAlbBlocks) * 8u;
    const uint64_t tmpNorBytes = static_cast<uint64_t>(totalNorBlocks) * 16u;
    const uint64_t tmpOrmBytes = static_cast<uint64_t>(totalOrmBlocks) * 8u;
    rhi::BufferHandle tmpAlbBlocks = device.CreateBuffer({
        tmpAlbBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc, rhi::MemoryUsage::GpuOnly, false, "NTC_TmpAlbBlocks"
    });
    rhi::BufferHandle tmpNorBlocks = device.CreateBuffer({
        tmpNorBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc, rhi::MemoryUsage::GpuOnly, false, "NTC_TmpNorBlocks"
    });
    rhi::BufferHandle tmpOrmBlocks = device.CreateBuffer({
        tmpOrmBytes, rhi::BufferUsage::Storage | rhi::BufferUsage::TransferSrc, rhi::MemoryUsage::GpuOnly, false, "NTC_TmpOrmBlocks"
    });
    auto cleanupTransientAndFail = [&]() {
        device.DestroyBuffer(tmpAlbBlocks);
        device.DestroyBuffer(tmpNorBlocks);
        device.DestroyBuffer(tmpOrmBlocks);
        destroyAllScratches();
        ResetBindGroups(device);
        DestroyTranscodeArrays(device);
        mStats.valid = false;
    };
    if (!tmpAlbBlocks.IsValid() || !tmpNorBlocks.IsValid() || !tmpOrmBlocks.IsValid()) {
        MNR_LOG_ERROR("NtcDecoder::TranscodeAllMaterials: failed to allocate temporary compressed block buffers");
        cleanupTransientAndFail();
        return false;
    }

    using E = rhi::BindGroupEntry;
    for (int sc = 0; sc < scratchCount; ++sc) {
        device.UpdateBindGroup(mTranscodeGroups[sc], {
            E::TextureView(1, scratches[sc].albUnormSampleView),
            E::Texture(2, scratches[sc].normal),
            E::Texture(3, scratches[sc].orm),
            E::StorageBuf(4, tmpAlbBlocks),
            E::StorageBuf(5, tmpNorBlocks),
            E::StorageBuf(6, tmpOrmBlocks),
        });
    }

    UpdateDecodeOutputViews(device, scratches[0].albStorageView, scratches[0].norStorageView, scratches[0].ormStorageView);
    if (scratchCount > 1) {
        UpdateUnpackScratchViews(device, 1, scratches[1].albStorageView, scratches[1].norStorageView, scratches[1].ormStorageView);
    }

    size_t transientPeakBytes = static_cast<size_t>(tmpAlbBytes + tmpNorBytes + tmpOrmBytes);
    for (int sc = 0; sc < scratchCount; ++sc) {
        transientPeakBytes += CalcTextureArrayVramBytes(device, scratches[sc].albedo, 4u) +
                              CalcTextureArrayVramBytes(device, scratches[sc].normal, 2u) +
                              CalcTextureArrayVramBytes(device, scratches[sc].orm, 4u);
    }

    if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
            cmd.TransitionTexture(mTranscodeAlbedo, rhi::ResourceState::TransferDst);
            cmd.TransitionTexture(mTranscodeNormal, rhi::ResourceState::TransferDst);
            cmd.TransitionTexture(mTranscodeOrm, rhi::ResourceState::TransferDst);
        })) {
        MNR_LOG_ERROR("NtcDecoder::TranscodeAllMaterials: initial destination transition GPU submit failed");
        cleanupTransientAndFail();
        return false;
    }

    double totalDecodeMs = -1.0;
    double totalMipGenMs = -1.0;
    double totalTranscodeMs = -1.0;
    double overlappedGpuMs = -1.0;
    double accumNpuMs = 0.0;
    bool hasStageBreakdown = false;
    bool stageTimingFromGpuTs = false;
    bool npuGpuOverlapped = false;
    const auto tAllStart = std::chrono::steady_clock::now();

    auto dispatchMipStrip = [&](rhi::ICommandList& cmd, int scIdx, uint32_t mIdx, uint32_t startRow, uint32_t rowCount) {
        if (mIdx >= actualMips || rowCount == 0u || startRow >= mipPlans[mIdx].by) return;
        const uint32_t clampedRows = std::min(rowCount, mipPlans[mIdx].by - startRow);
        const uint32_t pc[2] = {startRow, clampedRows};
        const uint32_t trOff = static_cast<uint32_t>(mUboStride * static_cast<uint64_t>(mIdx));
        cmd.BindComputePipeline(transPipe);
        cmd.BindGroup(0, mTranscodeGroups[scIdx], &trOff, 1);
        cmd.PushConstants(rhi::ShaderStage::Compute, 0, sizeof(pc), pc);
        cmd.Dispatch((mipPlans[mIdx].bx + 7u) / 8u, (clampedRows + 7u) / 8u, 1u);
    };

    auto finishMaterialCopy = [&](rhi::ICommandList& cmd, uint32_t matIdx) {
        cmd.BufferBarrier({}, rhi::BufferBarrierKind::ComputeWriteToTransferRead);
        for (uint32_t m = 0; m < actualMips; ++m) {
            cmd.CopyBufferToTexture(tmpAlbBlocks, mTranscodeAlbedo, mipPlans[m].w, mipPlans[m].h, m, matIdx,
                                    static_cast<uint64_t>(mipPlans[m].albOffBlocks) * 8u);
            cmd.CopyBufferToTexture(tmpNorBlocks, mTranscodeNormal, mipPlans[m].w, mipPlans[m].h, m, matIdx,
                                    static_cast<uint64_t>(mipPlans[m].norOffBlocks) * 16u);
            cmd.CopyBufferToTexture(tmpOrmBlocks, mTranscodeOrm, mipPlans[m].w, mipPlans[m].h, m, matIdx,
                                    static_cast<uint64_t>(mipPlans[m].ormOffBlocks) * 8u);
        }
    };

    if (useNpu) {
        bool inferOk = (mNpuRuntime && mNpuRuntime->IsModelLoaded() && mUnpackPipe.IsValid());
        if (inferOk) {
            const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);
            const uint32_t tilesPerMat = tilesPerAxis * tilesPerAxis;
            struct GlobalTile { uint32_t matIdx, localIdx, ox, oy; };
            std::vector<GlobalTile> tiles;
            tiles.reserve(static_cast<size_t>(matCount) * tilesPerMat);
            for (uint32_t m = 0; m < matCount; ++m) {
                uint32_t li = 0u;
                for (uint32_t ty = 0; ty < tilesPerAxis; ++ty) {
                    for (uint32_t tx = 0; tx < tilesPerAxis; ++tx) {
                        tiles.push_back({m, li++, tx * kTileSize, ty * kTileSize});
                    }
                }
            }
            const uint32_t totalGlobalTiles = static_cast<uint32_t>(tiles.size());
            const uint32_t gxTile = (kTileSize + 7u) / 8u;
            const uint32_t gyTile = (kTileSize + 7u) / 8u;
            const uint32_t inShaderFmt = SpecToShaderFmt(mNpuSlots[0].inDesc);
            const uint32_t outShaderFmt = SpecToShaderFmt(mNpuSlots[0].outDesc);

            auto writePackUbo = [&](int slot, const GlobalTile& tw) {
                const auto& mat = mMaterials[tw.matIdx];
                PackTileUbo u{};
                u.tileRect[0] = tw.ox; u.tileRect[1] = tw.oy; u.tileRect[2] = kTileSize; u.tileRect[3] = kTileSize;
                u.mipAndFormat[0] = outRes; u.mipAndFormat[1] = mip; u.mipAndFormat[2] = inShaderFmt; u.mipAndFormat[3] = mat.g0ByteOffset;
                u.gridOffsets[0] = mat.g1ByteOffset; u.gridOffsets[1] = mat.g2ByteOffset; u.gridOffsets[2] = mat.gridConfig;
                device.UpdateBuffer(mPackUboBuf, &u, sizeof(u), mUboStride * static_cast<uint64_t>(slot));
            };

            auto writeUnpackUbo = [&](int slot, const GlobalTile& tw) {
                const auto& mat = mMaterials[tw.matIdx];
                UnpackTileUbo u{};
                u.tileRect[0] = tw.ox; u.tileRect[1] = tw.oy; u.tileRect[2] = kTileSize; u.tileRect[3] = kTileSize;
                u.mipAndLayer[0] = outRes; u.mipAndLayer[1] = outShaderFmt; u.mipAndLayer[2] = 0u;
                for (int c = 0; c < 4; ++c) {
                    u.outScale0[c] = mat.outScale[c]; u.outScale1[c] = mat.outScale[c + 4];
                    u.outBias0[c] = mat.outBias[c];   u.outBias1[c] = mat.outBias[c + 4];
                }
                device.UpdateBuffer(mUnpackUboBuf, &u, sizeof(u), mUboStride * static_cast<uint64_t>(slot));
            };

            auto recordPack = [&](rhi::ICommandList& cmd, int slot) {
                auto& sl = mNpuSlots[slot];
                if (sl.inUsesForeignQueue && mSupportsForeignQueue && sl.inReleasedToForeign) {
                    cmd.AcquireBufferFromForeignQueue(sl.inBuf, sl.inReleasedToForeign);
                }
                cmd.BindComputePipeline(mPackPipe);
                cmd.BindGroup(0, mPackGroups[slot]);
                cmd.Dispatch(gxTile, gyTile, 1u);
                cmd.ReleaseBufferToForeignQueue(sl.inBuf, sl.inReleasedToForeign, true);
            };

            auto transitionScratchForWrite = [&](rhi::ICommandList& cmd, int scIdx) {
                cmd.TransitionTexture(scratches[scIdx].albedo, rhi::ResourceState::StorageReadWrite);
                cmd.TransitionTexture(scratches[scIdx].normal, rhi::ResourceState::StorageReadWrite);
                cmd.TransitionTexture(scratches[scIdx].orm, rhi::ResourceState::StorageReadWrite);
            };

            auto recordUnpack = [&](rhi::ICommandList& cmd, int scIdx, int slot) {
                auto& sl = mNpuSlots[slot];
                cmd.AcquireBufferFromForeignQueue(sl.outBuf, sl.outReleasedToForeign);
                cmd.BindComputePipeline(mUnpackPipe);
                cmd.BindGroup(0, mUnpackGroups[scIdx][slot]);
                cmd.Dispatch(gxTile, gyTile, 1u);
                if (sl.outUsesForeignQueue && mSupportsForeignQueue) {
                    cmd.ReleaseBufferToForeignQueue(sl.outBuf, sl.outReleasedToForeign, false);
                }
            };

            if (totalGlobalTiles > 0u) {
                writePackUbo(0, tiles[0]);
                if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                        for (int s = 0; s < 2; ++s) {
                            if (mNpuSlots[s].outUsesForeignQueue && mSupportsForeignQueue && !mNpuSlots[s].outReleasedToForeign) {
                                cmd.ReleaseBufferToForeignQueue(mNpuSlots[s].outBuf, mNpuSlots[s].outReleasedToForeign, true);
                            }
                        }
                        recordPack(cmd, 0);
                    })) {
                    MNR_LOG_WARN("NtcDecoder: overlapped NPU initial pack GPU submit failed");
                    inferOk = false;
                } else if (!mNpuSlots[0].isZeroCopy) {
                    device.InvalidateMappedBuffer(mNpuSlots[0].inBuf, 0, mNpuSlots[0].inBytes);
                }
            }

            int activeTransMat = -1;
            int activeTransScratch = 0;
            uint32_t activeTransStep = 0u;
            double accumGpuOverlapMs = 0.0;

            auto advanceTranscodeStrip = [&](rhi::ICommandList& cmd) {
                if (activeTransMat < 0) return;
                const uint32_t mId = static_cast<uint32_t>(activeTransMat);
                if (tilesPerMat >= 16u) {
                    if (activeTransStep < 12u) {
                        const uint32_t rowsPerStrip = (mipPlans[0].by + 11u) / 12u;
                        dispatchMipStrip(cmd, activeTransScratch, 0u, activeTransStep * rowsPerStrip, rowsPerStrip);
                    } else if (activeTransStep == 12u) {
                        if (actualMips > 1u) dispatchMipStrip(cmd, activeTransScratch, 1u, 0u, mipPlans[1].by);
                    } else if (activeTransStep == 13u) {
                        for (uint32_t m = 2u; m < actualMips; ++m) dispatchMipStrip(cmd, activeTransScratch, m, 0u, mipPlans[m].by);
                    } else {
                        finishMaterialCopy(cmd, mId);
                        activeTransMat = -1;
                        return;
                    }
                    ++activeTransStep;
                } else if (tilesPerMat >= 4u) {
                    if (activeTransStep == 0u) {
                        const uint32_t halfRows = (mipPlans[0].by + 1u) / 2u;
                        dispatchMipStrip(cmd, activeTransScratch, 0u, 0u, halfRows);
                        ++activeTransStep;
                    } else if (activeTransStep == 1u) {
                        const uint32_t halfRows = (mipPlans[0].by + 1u) / 2u;
                        dispatchMipStrip(cmd, activeTransScratch, 0u, halfRows, mipPlans[0].by - halfRows);
                        ++activeTransStep;
                    } else {
                        for (uint32_t m = 1u; m < actualMips; ++m) dispatchMipStrip(cmd, activeTransScratch, m, 0u, mipPlans[m].by);
                        finishMaterialCopy(cmd, mId);
                        activeTransMat = -1;
                    }
                } else {
                    for (uint32_t m = 0u; m < actualMips; ++m) dispatchMipStrip(cmd, activeTransScratch, m, 0u, mipPlans[m].by);
                    finishMaterialCopy(cmd, mId);
                    activeTransMat = -1;
                }
            };

            const bool canOverlapAsync = (scheduler && scheduler->IsRunning());
            for (uint32_t k = 0; k < totalGlobalTiles && inferOk; ++k) {
                const int curSlot = static_cast<int>(k & 1u);
                const int nextSlot = curSlot ^ 1;
                const bool hasNext = (k + 1u < totalGlobalTiles);
                const bool hasPrev = (k > 0u);

                float curNpuMs = -1.0f;
                std::string curErr;
                bool gpuOverlapOk = true;
                auto runCurNpu = [&]() {
                    NeuralBufferView inV{mNpuSlots[curSlot].inMapped, mNpuSlots[curSlot].inNativeHandle,
                                         mNpuSlots[curSlot].inDesc.ByteSize(), static_cast<uint32_t>(curSlot),
                                         mNpuSlots[curSlot].inDesc};
                    NeuralBufferView outV{mNpuSlots[curSlot].outMapped, mNpuSlots[curSlot].outNativeHandle,
                                          mNpuSlots[curSlot].outDesc.ByteSize(), static_cast<uint32_t>(curSlot),
                                          mNpuSlots[curSlot].outDesc};
                    curNpuMs = mNpuRuntime->InferBuffersSync(inV, outV, curErr);
                };

                auto runGpuOverlapStep = [&]() {
                    if (!hasPrev && !hasNext && activeTransMat < 0) return;
                    const auto tG0 = std::chrono::steady_clock::now();
                    if (hasPrev) {
                        if (!mNpuSlots[nextSlot].isZeroCopy) device.FlushMappedBuffer(mNpuSlots[nextSlot].outBuf, 0, mNpuSlots[nextSlot].outBytes);
                        writeUnpackUbo(nextSlot, tiles[k - 1u]);
                    }
                    if (hasNext) {
                        writePackUbo(nextSlot, tiles[k + 1u]);
                    }
                    gpuOverlapOk = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                        const bool hadActiveStrip = (activeTransMat >= 0);
                        if (hasPrev) {
                            const auto& prevTw = tiles[k - 1u];
                            const int sPrev = static_cast<int>(prevTw.matIdx & 1u) % scratchCount;
                            if (prevTw.localIdx == 0u) transitionScratchForWrite(cmd, sPrev);
                            recordUnpack(cmd, sPrev, nextSlot);
                            if (prevTw.localIdx + 1u == tilesPerMat) {
                                cmd.GenerateMipmaps(scratches[sPrev].albedo);
                                cmd.GenerateMipmaps(scratches[sPrev].normal);
                                cmd.GenerateMipmaps(scratches[sPrev].orm);
                                activeTransMat = static_cast<int>(prevTw.matIdx);
                                activeTransScratch = sPrev;
                                activeTransStep = 0u;
                                if (tilesPerMat == 1u) advanceTranscodeStrip(cmd);
                            }
                        }
                        if (hadActiveStrip) advanceTranscodeStrip(cmd);
                        if (hasNext) recordPack(cmd, nextSlot);
                    });
                    if (gpuOverlapOk && hasNext && !mNpuSlots[nextSlot].isZeroCopy) {
                        device.InvalidateMappedBuffer(mNpuSlots[nextSlot].inBuf, 0, mNpuSlots[nextSlot].inBytes);
                    }
                    accumGpuOverlapMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tG0).count();
                };

                if (canOverlapAsync && (hasNext || hasPrev || activeTransMat >= 0)) {
                    uint64_t tok = scheduler->Submit(runCurNpu, NeuralJobPriority::Low);
                    runGpuOverlapStep();
                    scheduler->WaitJob(tok);
                } else {
                    runCurNpu();
                    runGpuOverlapStep();
                }

                if (!gpuOverlapOk) {
                    MNR_LOG_WARN("NtcDecoder: overlapped GPU transcode submit failed at tile %u", k);
                    inferOk = false;
                    break;
                }
                if (curNpuMs < 0.0f) {
                    MNR_LOG_WARN("NtcDecoder: overlapped NPU tile inference failed at tile %u (%s)", k, curErr.c_str());
                    inferOk = false;
                    break;
                }
                accumNpuMs += static_cast<double>(curNpuMs);
            }

            if (inferOk && totalGlobalTiles > 0u) {
                const auto tTail0 = std::chrono::steady_clock::now();
                const auto& lastTw = tiles[totalGlobalTiles - 1u];
                const int lastSlot = static_cast<int>((totalGlobalTiles - 1u) & 1u);
                const int lastScratch = static_cast<int>(lastTw.matIdx & 1u) % scratchCount;
                if (!mNpuSlots[lastSlot].isZeroCopy) device.FlushMappedBuffer(mNpuSlots[lastSlot].outBuf, 0, mNpuSlots[lastSlot].outBytes);
                writeUnpackUbo(lastSlot, lastTw);
                if (!device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
                        bool drainedPrior = false;
                        while (activeTransMat >= 0) {
                            advanceTranscodeStrip(cmd);
                            drainedPrior = true;
                        }
                        if (drainedPrior) {
                            cmd.BufferBarrier({}, rhi::BufferBarrierKind::TransferReadToComputeWrite);
                        }
                        if (lastTw.localIdx == 0u) transitionScratchForWrite(cmd, lastScratch);
                        recordUnpack(cmd, lastScratch, lastSlot);
                        cmd.GenerateMipmaps(scratches[lastScratch].albedo);
                        cmd.GenerateMipmaps(scratches[lastScratch].normal);
                        cmd.GenerateMipmaps(scratches[lastScratch].orm);
                        for (uint32_t m = 0u; m < actualMips; ++m) {
                            dispatchMipStrip(cmd, lastScratch, m, 0u, mipPlans[m].by);
                        }
                        finishMaterialCopy(cmd, lastTw.matIdx);
                    })) {
                    MNR_LOG_WARN("NtcDecoder: overlapped tail transcode GPU submit failed");
                    inferOk = false;
                } else {
                    const double tailMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tTail0).count();
                    npuGpuOverlapped = canOverlapAsync && (matCount > 1u);
                    totalDecodeMs = accumNpuMs;
                    totalTranscodeMs = npuGpuOverlapped ? tailMs : (accumGpuOverlapMs + tailMs);
                    overlappedGpuMs = npuGpuOverlapped ? accumGpuOverlapMs : -1.0;
                    hasStageBreakdown = true;
                    stageTimingFromGpuTs = false;
                }
            }
        }

        if (!inferOk) {
            npuFailed = true;
            fbReason = "NPU tile execution failed -> auto-fallback to GPU Compute";
            DestroyNpuRuntime(device);
            useNpu = false;
            accumNpuMs = 0.0;
        }
    }

    if (!useNpu) {
        rhi::PipelineHandle decPipe = gpuDecPipe.IsValid()
                                          ? gpuDecPipe
                                          : EnsureGpuDecodePipeline(device, (backendPref != 3) && allowFp16Compute, useFp16);
        auto* uboBase = static_cast<uint8_t*>(device.GetBufferMappedPtr(mDecodeUboBuf));
        if (!decPipe.IsValid() || !uboBase || !mDecodeGroup.IsValid()) {
            cleanupTransientAndFail();
            return false;
        }
        for (uint32_t i = 0; i < matCount; ++i) {
            const auto& m = mMaterials[i];
            DecodeTileUbo u{};
            u.tileRect[0] = 0; u.tileRect[1] = 0; u.tileRect[2] = outRes; u.tileRect[3] = outRes;
            u.mipAndLayer[0] = outRes; u.mipAndLayer[1] = mip; u.mipAndLayer[2] = 0u; u.mipAndLayer[3] = m.g0ByteOffset;
            u.gridOffsets[0] = m.g1ByteOffset; u.gridOffsets[1] = m.g2ByteOffset; u.gridOffsets[2] = m.gridConfig;
            for (int c = 0; c < 4; ++c) {
                u.outScale0[c] = m.outScale[c]; u.outScale1[c] = m.outScale[c + 4];
                u.outBias0[c] = m.outBias[c];   u.outBias1[c] = m.outBias[c + 4];
            }
            std::memcpy(uboBase + mUboStride * static_cast<uint64_t>(i), &u, sizeof(u));
        }
        device.FlushMappedBuffer(mDecodeUboBuf, 0, mUboStride * matCount);

        const uint32_t tsQueryCount = matCount * 3u + 1u;
        const uint32_t gx = (outRes + 7u) / 8u;
        const uint32_t gy = (outRes + 7u) / 8u;
        std::vector<double> tsMs;

        const rhi::ImmediateSubmitResult submitRes = device.ImmediateSubmitWithTimestamps(
            tsQueryCount,
            [&](rhi::ICommandList& cmd, const std::function<void(uint32_t)>& mark) {
                mark(0u);
                for (uint32_t matIdx = 0; matIdx < matCount; ++matIdx) {
                    const uint32_t qBase = 1u + matIdx * 3u;
                    if (matIdx > 0u) {
                        cmd.BufferBarrier({}, rhi::BufferBarrierKind::TransferReadToComputeWrite);
                    }
                    cmd.TransitionTexture(scratches[0].albedo, rhi::ResourceState::StorageReadWrite);
                    cmd.TransitionTexture(scratches[0].normal, rhi::ResourceState::StorageReadWrite);
                    cmd.TransitionTexture(scratches[0].orm, rhi::ResourceState::StorageReadWrite);

                    uint32_t decOff = static_cast<uint32_t>(mUboStride * static_cast<uint64_t>(matIdx));
                    cmd.BindComputePipeline(decPipe);
                    cmd.BindGroup(0, mDecodeGroup, &decOff, 1);
                    cmd.Dispatch(gx, gy, 1u);
                    mark(qBase + 0u);

                    cmd.GenerateMipmaps(scratches[0].albedo);
                    cmd.GenerateMipmaps(scratches[0].normal);
                    cmd.GenerateMipmaps(scratches[0].orm);
                    mark(qBase + 1u);

                    for (uint32_t m = 0; m < actualMips; ++m) {
                        dispatchMipStrip(cmd, 0, m, 0u, mipPlans[m].by);
                    }
                    finishMaterialCopy(cmd, matIdx);
                    mark(qBase + 2u);
                }
            },
            tsMs);

        if (!submitRes.executedOk) {
            MNR_LOG_ERROR("NtcDecoder::TranscodeAllMaterials: GPU transcode submission failed");
            cleanupTransientAndFail();
            return false;
        }
        if (submitRes.timestampsValid && tsMs.size() >= tsQueryCount) {
            double decAcc = 0.0, mipAcc = 0.0, trAcc = 0.0;
            for (uint32_t i = 0; i < matCount; ++i) {
                decAcc += tsMs[i * 3u + 1u] - tsMs[i * 3u + 0u];
                mipAcc += tsMs[i * 3u + 2u] - tsMs[i * 3u + 1u];
                trAcc += tsMs[i * 3u + 3u] - tsMs[i * 3u + 2u];
            }
            totalDecodeMs = decAcc;
            totalMipGenMs = mipAcc;
            totalTranscodeMs = trAcc;
            hasStageBreakdown = true;
            stageTimingFromGpuTs = true;
        }
    }

    const bool finalTransitionOk = device.ImmediateSubmit([&](rhi::ICommandList& cmd) {
        cmd.TransitionTexture(mTranscodeAlbedo, rhi::ResourceState::ShaderRead);
        cmd.TransitionTexture(mTranscodeNormal, rhi::ResourceState::ShaderRead);
        cmd.TransitionTexture(mTranscodeOrm, rhi::ResourceState::ShaderRead);
    });

    device.DestroyBuffer(tmpAlbBlocks);
    device.DestroyBuffer(tmpNorBlocks);
    device.DestroyBuffer(tmpOrmBlocks);
    destroyAllScratches();
    ResetBindGroups(device);

    if (!finalTransitionOk) {
        MNR_LOG_ERROR("NtcDecoder::TranscodeAllMaterials: final ShaderRead transition GPU submit failed");
        DestroyTranscodeArrays(device);
        mStats.valid = false;
        return false;
    }

    const float wallTotalMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - tAllStart).count();
    const uint32_t tilesPerAxis = std::max(1u, (outRes + kTileSize - 1u) / kTileSize);
    const uint32_t totalTiles = matCount * tilesPerAxis * tilesPerAxis;
    const double totalPix = static_cast<double>(matCount) * outRes * outRes;

    mTranscodeRes = outRes;
    mTranscodeLayers = matCount;
    mTranscodeValid = true;

    mStats = NtcDecodeStats{};
    mStats.valid = true;
    mStats.graphicsBackend = device.GetBackend();
    mStats.executor = (useNpu && mNpuRuntime) ? BackendKindToExecutor(mNpuRuntime->GetKind()) : NeuralExecutorKind::GpuCompute;
    mStats.actualHardware = (useNpu && mNpuRuntime) ? mNpuRuntime->GetActualHardware() : NeuralActualHardware::Gpu;
    mStats.bitrateTier = mBitrateTier;
    mStats.requestedBackendPref = backendPref;
    mStats.usingNpu = useNpu;
    mStats.usingHardwareNpu = (mStats.actualHardware == NeuralActualHardware::Npu);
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
    mStats.npuGpuOverlapped = npuGpuOverlapped;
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
    const float trCompileMs = useEtc2 ? mTranscodeEtc2CompileMs : mTranscodeBcCompileMs;
    const float decInitMs = useNpu
                                ? (mPackUnpackCompileMs + mNpuRuntimeInitMs)
                                : (useFp16 ? mGpuDecFp16CompileMs : mGpuDecFp32CompileMs);
    mStats.assetInitMs = mAssetInitMs + trCompileMs + decInitMs;
    mStats.totalDecodeMs = wallTotalMs;
    mStats.decodeOnlyMs = hasStageBreakdown ? static_cast<float>(totalDecodeMs) : -1.0f;
    mStats.mipGenOnlyMs = (hasStageBreakdown && stageTimingFromGpuTs) ? static_cast<float>(totalMipGenMs) : -1.0f;
    mStats.transcodeOnlyMs = hasStageBreakdown ? static_cast<float>(totalTranscodeMs) : -1.0f;
    mStats.overlappedGpuWorkMs = (overlappedGpuMs >= 0.0) ? static_cast<float>(overlappedGpuMs) : -1.0f;
    mStats.avgPerMaterialMs = wallTotalMs / static_cast<float>(std::max(1u, matCount));
    mStats.avgPerTileMs = wallTotalMs / static_cast<float>(std::max(1u, totalTiles));
    mStats.npuInferMs = static_cast<float>(accumNpuMs);
    mStats.throughputMPixPerSec = (wallTotalMs > 0.001f) ? static_cast<float>((totalPix / 1e6) / (wallTotalMs * 1e-3)) : 0.0f;
    mStats.transcodeFormatName = fmtLabel;
    mStats.fallbackReason = fbReason;
    if (useNpu && mNpuRuntime) {
        mStats.activeBackendName = std::string(mNpuRuntime->GetName()) + " + GPU " + (useEtc2 ? "ETC2/EAC" : "BC1/BC5");
        mStats.activeDeviceDetail = mNpuRuntime->GetActiveDeviceDetail();
        mStats.tensorMemoryPath = DescribeNtcTensorPath(mNpuSlots[0].inDesc, mNpuZeroCopyBound);
    } else {
        mStats.activeBackendName = (useFp16 ? "GPU Compute FP16 + " : "GPU Compute FP32 + ") +
                                   std::string(useEtc2 ? "ETC2/EAC" : "BC1/BC5");
        mStats.activeDeviceDetail = device.GetCaps().deviceName + (useFp16 ? " (fp16)" : " (fp32)");
        mStats.tensorMemoryPath = "1-Layer Scratch -> GPU Online Block Compress -> HW 2D_ARRAY";
    }

    if (mStats.hasStageBreakdown && mStats.stageTimingFromGpuTimestamps) {
        MNR_LOG_INFO("NTC-Transcode Pre-Bake [%ux%u Mip%u tier=%s x %u mats]: %.1f ms wall (GPU-TS dec=%.1f + mip=%.1f + enc+copy=%.1f ms, %.2f ms/mat) | Format=[%s] | Backend=%s | Disk=%.2f MiB | HW_VRAM=%.2f MiB | PeakTmp=%.2f MiB",
                     outRes, outRes, mip, NtcBitrateTierId(mBitrateTier), matCount,
                     mStats.totalDecodeMs, mStats.decodeOnlyMs, mStats.mipGenOnlyMs, mStats.transcodeOnlyMs,
                     mStats.avgPerMaterialMs, mStats.transcodeFormatName.c_str(), mStats.activeBackendName.c_str(),
                     static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.transientPeakVramBytes) / (1024.0 * 1024.0));
    } else if (mStats.hasStageBreakdown && mStats.npuGpuOverlapped) {
        MNR_LOG_INFO("NTC-Transcode Pre-Bake [%ux%u Mip%u tier=%s x %u mats]: %.1f ms wall (NPU+GPU Overlapped: npuInfer=%.1f ms, overlappedGpu=%.1f ms, tail=%.1f ms, zc=%d, hwNpu=%d) | Format=[%s] | Backend=%s | Disk=%.2f MiB | HW_VRAM=%.2f MiB | PeakTmp=%.2f MiB",
                     outRes, outRes, mip, NtcBitrateTierId(mBitrateTier), matCount,
                     mStats.totalDecodeMs, mStats.npuInferMs, mStats.overlappedGpuWorkMs, mStats.transcodeOnlyMs,
                     mStats.usingZeroCopy ? 1 : 0, mStats.usingHardwareNpu ? 1 : 0,
                     mStats.transcodeFormatName.c_str(), mStats.activeBackendName.c_str(),
                     static_cast<double>(mStats.diskBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0),
                     static_cast<double>(mStats.transientPeakVramBytes) / (1024.0 * 1024.0));
    } else if (mStats.hasStageBreakdown) {
        MNR_LOG_INFO("NTC-Transcode Pre-Bake [%ux%u Mip%u tier=%s x %u mats]: %.1f ms wall (npu=%.1f + gpu=%.1f ms, zc=%d, hwNpu=%d) | Format=[%s] | Backend=%s | Disk=%.2f MiB | HW_VRAM=%.2f MiB | PeakTmp=%.2f MiB",
                     outRes, outRes, mip, NtcBitrateTierId(mBitrateTier), matCount,
                     mStats.totalDecodeMs, mStats.decodeOnlyMs, mStats.transcodeOnlyMs,
                     mStats.usingZeroCopy ? 1 : 0, mStats.usingHardwareNpu ? 1 : 0,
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

bool NtcDecoder::ActivateInlineMode(rhi::IRhiDevice& device, bool useFast32, bool allowFp16) {
    if (!mInitialized || !mLatentsResident || mMaterials.empty()) return false;

    const bool actualFp16 = allowFp16 && device.GetCaps().supportsFloat16;
    const bool hasFastWeights = HasFastWeights();
    const bool hasFast32Shader = actualFp16 && HasShaderAsset(device, "gbuffer_pbr_ntc_inline_fast32_fp16.frag");
    const bool hasFp16Shader = actualFp16 && HasShaderAsset(device, "gbuffer_pbr_ntc_inline_fp16.frag");
    const bool hasFp32Shader = HasShaderAsset(device, "gbuffer_pbr_ntc_inline.frag");
    if (!hasFast32Shader && !hasFp16Shader && !hasFp32Shader) {
        MNR_LOG_WARN("NtcDecoder::ActivateInlineMode: missing gbuffer_pbr_ntc_inline* shader; falling back");
        return false;
    }

    DestroyCacheArrays(device);
    DestroyTranscodeArrays(device);
    DestroyNpuRuntime(device);

    const bool actualFast32 = useFast32 && hasFastWeights && hasFast32Shader;
    const bool usingFp16Pipe = actualFast32 || hasFp16Shader;
    const size_t weightFileBytes = actualFast32 ? mFastWeightsFileBytes : mSharedWeightsFileBytes;
    const size_t diskBytes = (mTotalDiskBytes - mSharedWeightsFileBytes) + weightFileBytes;

    mStats = NtcDecodeStats{};
    mStats.valid = true;
    mStats.graphicsBackend = device.GetBackend();
    mStats.executor = NeuralExecutorKind::GpuCompute;
    mStats.actualHardware = NeuralActualHardware::Gpu;
    mStats.bitrateTier = mBitrateTier;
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
    mStats.activeLatentWeightsBytes = GetActiveLatentWeightsBytes();
    mStats.cacheVramBytes = 0u;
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
    mStats.activeDeviceDetail = device.GetCaps().deviceName + (usingFp16Pipe ? " (fp16)" : " (fp32)");
    const char* quantLabel = (mBitrateTier == NtcBitrateTier::Medium)
                                 ? "INT4"
                                 : (mBitrateTier == NtcBitrateTier::Mixed ? "Mixed INT4/INT8" : "INT8");
    mStats.tensorMemoryPath = std::string("Zero-Cache Direct ") + quantLabel + " SSBO -> Fragment MLP (No Pre-Decode Pass)";
    mStats.transcodeFormatName = std::string("Zero-Cache ") + quantLabel + (actualFast32 ? " + 32w MLP" : " + 64w MLP");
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

void NtcDecoder::ReleasePostBakeTransientResources(rhi::IRhiDevice& device) {
    if (!mTranscodeValid) return;
    DestroyNpuRuntime(device);
    device.DestroyBuffer(mAllLatentsBuf);
    device.DestroyBuffer(mSharedWeightsBuf);
    device.DestroyBuffer(mFastWeightsBuf);
    device.DestroyBuffer(mMatMetaBuf);
    ResetBindGroups(device);
    mAllLatentsBytes = mSharedWeightsBytes = mFastWeightsBytes = mMatMetaBytes = 0;
    mLatentsResident = false;
    mStats.activeLatentWeightsBytes = 0u;
    mStats.postBakeLatentsReleased = true;
    MNR_LOG_INFO("NTC-Transcode Budget Mode: released post-bake latents/weights/NPU -> strictly %.2f MiB HW-compressed cache resident",
                 static_cast<double>(mStats.cacheVramBytes) / (1024.0 * 1024.0));
}

void NtcDecoder::ReleaseDecodedCaches(rhi::IRhiDevice& device) {
    DestroyNpuRuntime(device);
    DestroyCacheArrays(device);
    DestroyTranscodeArrays(device);
    mStats.cacheVramBytes = 0u;
    mStats.valid = false;
}

size_t NtcDecoder::GetActiveLatentWeightsBytes() const {
    if (!mLatentsResident) return 0u;
    return static_cast<size_t>(mAllLatentsBytes + mSharedWeightsBytes + mFastWeightsBytes + mMatMetaBytes);
}

size_t NtcDecoder::GetResidentCacheVramBytes() const {
    return (mCacheValid || mTranscodeValid) ? mStats.cacheVramBytes : 0u;
}

size_t NtcDecoder::GetResidentNpuSlotBytes() const {
    size_t total = 0u;
    for (int s = 0; s < 2; ++s) {
        if (mNpuSlots[s].inBuf.IsValid()) total += static_cast<size_t>(mNpuSlots[s].inBytes);
        if (mNpuSlots[s].outBuf.IsValid()) total += static_cast<size_t>(mNpuSlots[s].outBytes);
    }
    return total;
}

void NtcDecoder::Destroy(rhi::IRhiDevice& device) {
    DestroyNpuRuntime(device);
    DestroyCacheArrays(device);
    DestroyTranscodeArrays(device);
    DestroyComputePipelines(device);
    device.DestroyBuffer(mAllLatentsBuf);
    device.DestroyBuffer(mSharedWeightsBuf);
    device.DestroyBuffer(mFastWeightsBuf);
    device.DestroyBuffer(mMatMetaBuf);
    device.DestroyBuffer(mDecodeUboBuf);
    device.DestroyBuffer(mPackUboBuf);
    device.DestroyBuffer(mUnpackUboBuf);
    device.DestroyBuffer(mTranscodeUboBuf);
    mAllLatentsBytes = mSharedWeightsBytes = mFastWeightsBytes = mMatMetaBytes = 0;
    mMaterials.clear();
    mTotalDiskBytes = 0;
    mSharedWeightsFileBytes = 0;
    mFastWeightsFileBytes = 0;
    mAssetInitMs = 0.0f;
    mHasRg8Storage = false;
    mLatentsResident = false;
    mBitrateTier = NtcBitrateTier::Medium;
    mStats = NtcDecodeStats{};
    mInitialized = false;
}

} // namespace mnr
