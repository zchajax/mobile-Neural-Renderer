#pragma once

#include "core/Types.h"
#include "neural/INeuralRuntime.h"
#include "neural/NeuralJobScheduler.h"
#include "rhi/VulkanContext.h"
#include "rhi/VulkanResources.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mnr {

struct NtcDecodeStats {
    bool valid = false;
    int requestedBackendPref = 0;
    bool usingNpu = false;                // Any external INeuralRuntime (NNAPI/QNN/CoreML/DirectML/CPU)
    bool usingHardwareNpu = false;        // Strictly dedicated hardware NPU/APU/ANE (excludes DirectML/CPU)
    bool usingZeroCopy = false;
    bool usingFp16Compute = false;
    bool usingFast32 = false;
    bool hasFast32Weights = false;
    bool fellBackFromRequest = false;
    bool isHardwareCompressedCache = false;
    bool isInlineZeroCache = false;
    bool hasStageBreakdown = false;       // False when single-submit GPU batch ran without Vulkan timestamps
    bool stageTimingFromGpuTimestamps = false;
    bool npuGpuOverlapped = false;        // True when NPU tile inference overlapped concurrently with GPU strip transcode
    bool postBakeLatentsReleased = false; // True in Production Budget Mode after HW transcode freed latents/weights/NPU
    NtcBitrateTier bitrateTier = NtcBitrateTier::Medium;
    uint32_t materialCount = 0;
    uint32_t decodedRes = 0;
    uint32_t targetMip = 0;
    uint32_t totalTiles = 0;
    size_t diskBytes = 0;                 // Distribution bytes (.mntc + active shared decoder)
    size_t sharedWeightsBytes = 0;
    size_t activeLatentWeightsBytes = 0;  // Resident GPU SSBO bytes (.mntc + active weights + meta; 0 after budget-mode post-bake release!)
    size_t cacheVramBytes = 0;            // Resident decoded/transcoded 2D_ARRAY cache VRAM ONLY (0 for Inline!)
    size_t transientPeakVramBytes = 0;    // Transient peak during decode/transcode (scratch + block staging + NPU slots)
    float assetInitMs = 0.0f;             // Disk read + SSBO upload latency for .mntc + shared decoder weights
    float totalDecodeMs = 0.0f;           // Wall-clock pre-decode/transcode time (0 when Inline has no pre-decode pass)
    float decodeOnlyMs = -1.0f;           // < 0 when unavailable (fused batch without GPU timestamps)
    float mipGenOnlyMs = -1.0f;           // < 0 when unavailable
    float transcodeOnlyMs = -1.0f;        // < 0 when unavailable (tail GPU flush when npuGpuOverlapped==true)
    float overlappedGpuWorkMs = -1.0f;    // GPU strip transcode work executed concurrently behind NPU tiles
    float avgPerMaterialMs = 0.0f;
    float avgPerTileMs = 0.0f;
    float npuInferMs = 0.0f;
    float throughputMPixPerSec = 0.0f;
    std::string activeBackendName;
    std::string activeDeviceDetail;
    std::string tensorMemoryPath;
    std::string transcodeFormatName;
    std::string fallbackReason;
};

// Unified Mobile Neural Texture Compression Runtime supporting ALL 3 production architectures
// from the EXACT SAME unified .mntc asset (~7.17 MiB for 12x 1K PBR):
//   1. NTC-Streaming : NPU/GPU decode -> uncompressed physical 2D_ARRAY cache (160 MiB Mip0 / 40 MiB Mip1)
//   2. NTC-Transcode : NPU/GPU decode into tiny 1-layer scratch -> online GPU block compress ->
//                      native HW-compressed 2D_ARRAY (Mobile ETC2+EAC / Desktop BC1+BC5: 32 MiB Mip0 / 8 MiB Mip1)
//   3. NTC-Inline    : Zero decoded texture cache (~7.17 MiB active latents+weights, no pre-decode pass) —
//                      GBufferPbrPass evaluates INT4 latents + shared FP16 MLP directly per visible fragment.
class NtcDecoder {
public:
    static constexpr uint32_t kTileSize = 256;
    static constexpr uint32_t kSharedWeightFloats = 10952; // 64*32+64 + 64*64+64 + 64*64+64 + 8*64+8 (10,752 MACs/px)
    static constexpr uint32_t kFast32WeightFloats = 2376;  // 32*32+32 + 32*32+32 + 8*32+8 (2,304 MACs/px, 4.67x fewer MACs)

    ~NtcDecoder() = default;

    // Load shared decoder weights (.mnrw + optional fast32 .mnrw) and all .mntc latents into GPU SSBOs.
    bool Initialize(VulkanContext& ctx,
                    const std::vector<std::string>& materialSlots,
                    NtcBitrateTier tier = NtcBitrateTier::Medium);

    // Mode 1 (NTC-Streaming): Decode all materials into uncompressed physical 2D_ARRAY cache.
    bool DecodeAllMaterials(VulkanContext& ctx,
                            const NeuralRuntimeManager* runtimeMgr,
                            NeuralJobScheduler* scheduler,
                            int backendPref,
                            int targetMip,
                            bool allowFp16Compute);

    // Mode 2 (NTC-Transcode): Decode one material at a time into a tiny 1-layer scratch and online GPU
    // compress into native hardware-compressed 2D_ARRAY (Mobile ETC2+EAC / Desktop BC1+BC5 -> 5x less VRAM!).
    bool TranscodeAllMaterials(VulkanContext& ctx,
                               const NeuralRuntimeManager* runtimeMgr,
                               NeuralJobScheduler* scheduler,
                               int backendPref,
                               int targetMip,
                               bool allowFp16Compute);

    // Mode 3 (NTC-Inline): Release ALL physical decoded caches so only active latent/weight SSBOs (~7.17 MiB) remain.
    bool ActivateInlineMode(VulkanContext& ctx, bool useFast32, bool allowFp16);

    // Production Budget Mode (Route 2 post-bake): release NPU runtime, tile slots, and .mntc/weight SSBOs
    // while keeping the persistent HW-compressed 2D_ARRAY (ETC2/EAC or BC1/BC5) intact -> zero residual VRAM!
    void ReleasePostBakeTransientResources(VulkanContext& ctx);

    // Release decoded/transcoded caches & NPU runtime when switching away from NTC to Raw/ASTC.
    void ReleaseDecodedCaches(VulkanContext& ctx);

    void Destroy(VulkanContext& ctx);

    bool IsInitialized() const { return mInitialized; }
    bool HasLatentsResident() const { return mLatentsResident && mAllLatentsBuf.IsValid(); }
    bool HasDecodedCache() const { return mCacheValid; }
    bool HasTranscodedCache() const { return mTranscodeValid; }
    bool HasFastWeights() const { return mFastWeightsBuf.IsValid(); }
    NtcBitrateTier GetBitrateTier() const { return mBitrateTier; }
    size_t GetActiveLatentWeightsBytes() const;
    size_t GetResidentCacheVramBytes() const;
    size_t GetResidentNpuSlotBytes() const;

    const GpuImage& GetAlbedoArray() const { return mTranscodeValid ? mTranscodeAlbedo : mCacheAlbedo; }
    const GpuImage& GetNormalArray() const { return mTranscodeValid ? mTranscodeNormal : mCacheNormal; }
    const GpuImage& GetOrmArray() const { return mTranscodeValid ? mTranscodeOrm : mCacheOrm; }

    const GpuBuffer& GetAllLatentsBuffer() const { return mAllLatentsBuf; }
    const GpuBuffer& GetSharedWeightsBuffer() const { return mSharedWeightsBuf; }
    const GpuBuffer& GetFastWeightsBuffer() const { return mFastWeightsBuf; }
    const GpuBuffer& GetMatMetaBuffer() const { return mMatMetaBuf; }
    const NtcDecodeStats& GetStats() const { return mStats; }

private:
    struct MaterialEntry {
        std::string slot;
        uint32_t g0ByteOffset = 0;
        uint32_t g1ByteOffset = 0;
        uint32_t g2ByteOffset = 0;
        uint32_t gridConfig = 0; // g0Shift | (g1Shift<<4) | (g2Shift<<8) | (isInt8<<12)
        uint32_t fileBytes = 0;
        std::array<float, 8> outScale{};
        std::array<float, 8> outBias{};
    };

    struct alignas(16) MaterialMetaGpu {
        uint32_t gridOffsets[4];
        float outScale0[4];
        float outScale1[4];
        float outBias0[4];
        float outBias1[4];
    };

    struct alignas(16) DecodeTileUbo {
        uint32_t tileRect[4];
        uint32_t mipAndLayer[4];
        uint32_t gridOffsets[4];
        float outScale0[4];
        float outScale1[4];
        float outBias0[4];
        float outBias1[4];
    };

    struct alignas(16) PackTileUbo {
        uint32_t tileRect[4];
        uint32_t mipAndFormat[4];
        uint32_t gridOffsets[4];
    };

    struct alignas(16) UnpackTileUbo {
        uint32_t tileRect[4];
        uint32_t mipAndLayer[4];
        float outScale0[4];
        float outScale1[4];
        float outBias0[4];
        float outBias1[4];
    };

    struct alignas(16) TranscodeUbo {
        uint32_t mipInfo[4]; // x=mipW, y=mipH, z=blocksX, w=blocksY
        uint32_t offsets[4]; // x=mipLevel, y=albBlkOff(uvec2), z=norBlkOff(uvec4), w=ormBlkOff(uvec2)
    };

    struct NpuTileSlot {
        GpuBuffer inBuf;
        GpuBuffer outBuf;
        void* inNativeHandle = nullptr;
        void* outNativeHandle = nullptr;
        NeuralTensorDesc inDesc;
        NeuralTensorDesc outDesc;
        bool isZeroCopy = false;
        bool inReleasedToForeign = false;
        bool outReleasedToForeign = false;
    };

    struct ScratchMaterialTarget {
        GpuImage albedo;
        GpuImage normal;
        GpuImage orm;
        VkImageView albUnormSampleView = VK_NULL_HANDLE;
        VkImageView albStorageView = VK_NULL_HANDLE;
        VkImageView norStorageView = VK_NULL_HANDLE;
        VkImageView ormStorageView = VK_NULL_HANDLE;
    };

    bool CreateComputePipelines(VulkanContext& ctx);
    void DestroyComputePipelines(VulkanContext& ctx);
    VkPipeline EnsureGpuDecodePipeline(VulkanContext& ctx, bool wantFp16, bool& outActualFp16);
    bool EnsurePackUnpackPipelines(VulkanContext& ctx);
    VkPipeline EnsureTranscodePipeline(VulkanContext& ctx, bool& outUseEtc2);
    bool AllocateCacheArrays(VulkanContext& ctx, uint32_t outRes, uint32_t layerCount);
    void DestroyCacheArrays(VulkanContext& ctx);
    void DestroyTranscodeArrays(VulkanContext& ctx);
    void UpdateDecodeOutputViews(VulkanContext& ctx, VkImageView albView, VkImageView norView, VkImageView ormView);
    void UpdateUnpackScratchViews(VulkanContext& ctx, int scratchIdx,
                                  VkImageView albView, VkImageView norView, VkImageView ormView);

    bool CreateScratchTarget(VulkanContext& ctx, uint32_t outRes, ScratchMaterialTarget& out);
    void DestroyScratchTarget(VulkanContext& ctx, ScratchMaterialTarget& s);

    bool EnsureNpuRuntime(VulkanContext& ctx, const NeuralRuntimeManager* runtimeMgr,
                          int backendPref, std::string& outReason);
    void DestroyNpuRuntime(VulkanContext& ctx);
    bool AllocateNpuTileSlots(VulkanContext& ctx, const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec);
    void DestroyNpuTileSlots(VulkanContext& ctx);
    void UpdateNpuSlotDescriptors(VulkanContext& ctx);

    bool DecodeViaGpuCompute(VulkanContext& ctx, uint32_t outRes, uint32_t mipLevel, bool useFp16);
    bool DecodeViaNpuTiles(VulkanContext& ctx, NeuralJobScheduler* scheduler, uint32_t outRes, uint32_t mipLevel);
    void GenerateCacheMipmaps(VulkanContext& ctx, VkCommandBuffer cmd);

    bool mInitialized = false;
    bool mLatentsResident = false;
    bool mHasRg8Storage = false;
    NtcBitrateTier mBitrateTier = NtcBitrateTier::Medium;
    float mAssetInitMs = 0.0f;
    float mGpuDecFp16CompileMs = 0.0f;
    float mGpuDecFp32CompileMs = 0.0f;
    float mPackUnpackCompileMs = 0.0f;
    float mTranscodeEtc2CompileMs = 0.0f;
    float mTranscodeBcCompileMs = 0.0f;
    float mNpuRuntimeInitMs = 0.0f;
    bool mCacheValid = false;
    uint32_t mCacheRes = 0;
    uint32_t mCacheLayers = 0;
    bool mTranscodeValid = false;
    uint32_t mTranscodeRes = 0;
    uint32_t mTranscodeLayers = 0;
    bool mSupportsForeignQueue = false;
    uint32_t mGraphicsQueueFamily = 0;

    std::vector<MaterialEntry> mMaterials;
    size_t mTotalDiskBytes = 0;
    size_t mSharedWeightsFileBytes = 0;
    size_t mFastWeightsFileBytes = 0;
    GpuBuffer mAllLatentsBuf;
    GpuBuffer mSharedWeightsBuf;
    GpuBuffer mFastWeightsBuf;
    GpuBuffer mMatMetaBuf;

    // Dynamic UBO rings
    VkDeviceSize mUboStride = 256;
    GpuBuffer mDecodeUboBuf;
    GpuBuffer mPackUboBuf;
    GpuBuffer mUnpackUboBuf;
    GpuBuffer mTranscodeUboBuf;

    // Mode 1: Uncompressed physical 2D_ARRAY cache + mip-0 storage views
    GpuImage mCacheAlbedo;
    GpuImage mCacheNormal;
    GpuImage mCacheOrm;
    VkImageView mStorageAlbedoView = VK_NULL_HANDLE;
    VkImageView mStorageNormalView = VK_NULL_HANDLE;
    VkImageView mStorageOrmView = VK_NULL_HANDLE;

    // Mode 2: Native hardware block-compressed 2D_ARRAY cache (ETC2+EAC on Mobile / BC1+BC5 on PC)
    GpuImage mTranscodeAlbedo;
    GpuImage mTranscodeNormal;
    GpuImage mTranscodeOrm;
    VkSampler mNearestClampSampler = VK_NULL_HANDLE;

    // Compute pipelines & descriptors
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout mDecodeDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout mDecodePipeLayout = VK_NULL_HANDLE;
    VkPipeline mDecodeFp32Pipe = VK_NULL_HANDLE;
    VkPipeline mDecodeFp16Pipe = VK_NULL_HANDLE;
    bool mCanDecodeFp16 = false;
    bool mCanTranscodeEtc2 = false;
    bool mCanTranscodeBc = false;
    VkDescriptorSet mDecodeDescSet = VK_NULL_HANDLE;

    VkDescriptorSetLayout mPackDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout mPackPipeLayout = VK_NULL_HANDLE;
    VkPipeline mPackPipe = VK_NULL_HANDLE;
    VkDescriptorSet mPackDescSets[2]{};

    VkDescriptorSetLayout mUnpackDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout mUnpackPipeLayout = VK_NULL_HANDLE;
    VkPipeline mUnpackPipe = VK_NULL_HANDLE;
    VkDescriptorSet mUnpackDescSets[2][2]{}; // [scratchIdx][npuSlot]

    VkDescriptorSetLayout mTranscodeDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout mTranscodePipeLayout = VK_NULL_HANDLE;
    VkPipeline mTranscodeEtc2Pipe = VK_NULL_HANDLE;
    VkPipeline mTranscodeBcPipe = VK_NULL_HANDLE;
    VkDescriptorSet mTranscodeDescSets[2]{}; // [scratchIdx]

    // Single-Graph NPU runtime (compiled ONCE for 256x256 tile across all materials!)
    std::unique_ptr<INeuralRuntime> mNpuRuntime;
    int mLoadedNpuBackendPref = -1;
    bool mNpuZeroCopyBound = false;
    NpuTileSlot mNpuSlots[2];

    NtcDecodeStats mStats;
};

} // namespace mnr
