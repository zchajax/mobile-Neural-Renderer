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
    bool usingNpu = false;
    bool usingZeroCopy = false;
    bool usingFp16Compute = false;
    uint32_t materialCount = 0;
    uint32_t decodedRes = 0;
    uint32_t targetMip = 0;
    uint32_t totalTiles = 0;
    size_t diskBytes = 0;
    size_t sharedWeightsBytes = 0;
    size_t cacheVramBytes = 0;
    float totalDecodeMs = 0.0f;
    float avgPerMaterialMs = 0.0f;
    float avgPerTileMs = 0.0f;
    float npuInferMs = 0.0f;
    float throughputMPixPerSec = 0.0f;
    std::string activeBackendName;
    std::string activeDeviceDetail;
    std::string tensorMemoryPath;
    std::string fallbackReason;
};

// Mobile Neural Texture Compression (Scheme A: Unified .mntc + Single-Graph NPU / GPU FP16 Tile Decoder)
// Decodes 12+ multi-channel PBR materials (Albedo sRGB + Normal RG8 + ORM) from a SINGLE unified .mntc
// asset format across Flagship (1024px Mip 0), Low-End Mobile (512px Mip 1 = 1/4 cost/VRAM), and
// Ultra-Low-End (256px Mip 2 = 1/16 cost/VRAM), accelerating through:
//   - Mobile Hardware NPU (Android NNAPI Zero-Copy AHB / QNN HTP / CoreML ANE) or PC DirectML Single-Graph
//   - Automatic Vulkan 1.1 Compute FP16 (f16vec4) / FP32 fallback on devices without NPU
class NtcDecoder {
public:
    static constexpr uint32_t kTileSize = 256;
    static constexpr uint32_t kSharedWeightFloats = 10952; // 64*32+64 + 64*64+64 + 64*64+64 + 8*64+8

    ~NtcDecoder() = default;

    // Load shared decoder weights (.mnrw) and all .mntc material latent pyramids into GPU SSBOs.
    bool Initialize(VulkanContext& ctx, const std::vector<std::string>& materialSlots);

    // Cold-start decode ALL loaded materials into physical 2D_ARRAY cache at (1024 >> targetMip).
    // backendPref: 0=Auto(NPU->GPU FP16), 1=GPU FP16(No-NPU), 2=NPU Single-Graph, 3=GPU FP32
    bool DecodeAllMaterials(VulkanContext& ctx,
                            const NeuralRuntimeManager* runtimeMgr,
                            NeuralJobScheduler* scheduler,
                            int backendPref,
                            int targetMip,
                            bool allowFp16Compute);

    void Destroy(VulkanContext& ctx);

    bool IsInitialized() const { return mInitialized; }
    bool HasDecodedCache() const { return mCacheValid; }
    const GpuImage& GetAlbedoArray() const { return mCacheAlbedo; }
    const GpuImage& GetNormalArray() const { return mCacheNormal; }
    const GpuImage& GetOrmArray() const { return mCacheOrm; }
    const NtcDecodeStats& GetStats() const { return mStats; }

private:
    struct MaterialEntry {
        std::string slot;
        uint32_t g0ByteOffset = 0;
        uint32_t g1ByteOffset = 0;
        uint32_t g2ByteOffset = 0;
        uint32_t fileBytes = 0;
        std::array<float, 8> outScale{};
        std::array<float, 8> outBias{};
    };

    struct alignas(16) DecodeTileUbo {
        uint32_t tileRect[4];     // xy = origin, zw = size
        uint32_t mipAndLayer[4];  // x = outRes, y = mipLevel, z = layer, w = g0Off
        uint32_t gridOffsets[4];  // x = g1Off, y = g2Off, z = 0, w = 0
        float outScale0[4];
        float outScale1[4];
        float outBias0[4];
        float outBias1[4];
    };

    struct alignas(16) PackTileUbo {
        uint32_t tileRect[4];
        uint32_t mipAndFormat[4]; // x = outRes, y = mipLevel, z = tensorFmt (0=FP32_NCHW,1=FP16_NHWC,2=FP16_NCHW), w = g0Off
        uint32_t gridOffsets[4];
    };

    struct alignas(16) UnpackTileUbo {
        uint32_t tileRect[4];
        uint32_t mipAndLayer[4];  // x = outRes, y = tensorFmt, z = layer, w = 0
        float outScale0[4];
        float outScale1[4];
        float outBias0[4];
        float outBias1[4];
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

    bool CreateComputePipelines(VulkanContext& ctx);
    void DestroyComputePipelines(VulkanContext& ctx);
    bool AllocateCacheArrays(VulkanContext& ctx, uint32_t outRes, uint32_t layerCount);
    void DestroyCacheArrays(VulkanContext& ctx);
    void UpdateCacheDescriptors(VulkanContext& ctx);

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
    bool mCacheValid = false;
    uint32_t mCacheRes = 0;
    uint32_t mCacheLayers = 0;
    bool mSupportsForeignQueue = false;
    uint32_t mGraphicsQueueFamily = 0;

    std::vector<MaterialEntry> mMaterials;
    size_t mTotalDiskBytes = 0;
    size_t mSharedWeightsFileBytes = 0;
    GpuBuffer mAllLatentsBuf;
    GpuBuffer mSharedWeightsBuf;

    // Dynamic UBO buffers
    VkDeviceSize mUboStride = 256;
    GpuBuffer mDecodeUboBuf;
    GpuBuffer mPackUboBuf;
    GpuBuffer mUnpackUboBuf;

    // Decoded physical 2D_ARRAY cache + mip-0 compute storage views
    GpuImage mCacheAlbedo;
    GpuImage mCacheNormal;
    GpuImage mCacheOrm;
    VkImageView mStorageAlbedoView = VK_NULL_HANDLE;
    VkImageView mStorageNormalView = VK_NULL_HANDLE;
    VkImageView mStorageOrmView = VK_NULL_HANDLE;

    // Compute pipelines & descriptors
    VkDescriptorPool mDescPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout mDecodeDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout mDecodePipeLayout = VK_NULL_HANDLE;
    VkPipeline mDecodeFp32Pipe = VK_NULL_HANDLE;
    VkPipeline mDecodeFp16Pipe = VK_NULL_HANDLE;
    VkDescriptorSet mDecodeDescSet = VK_NULL_HANDLE;

    VkDescriptorSetLayout mPackDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout mPackPipeLayout = VK_NULL_HANDLE;
    VkPipeline mPackPipe = VK_NULL_HANDLE;
    VkDescriptorSet mPackDescSets[2]{};

    VkDescriptorSetLayout mUnpackDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout mUnpackPipeLayout = VK_NULL_HANDLE;
    VkPipeline mUnpackPipe = VK_NULL_HANDLE;
    VkDescriptorSet mUnpackDescSets[2]{};

    // Single-Graph NPU runtime (compiled ONCE for 256x256 tile across all materials!)
    std::unique_ptr<INeuralRuntime> mNpuRuntime;
    int mLoadedNpuBackendPref = -1;
    bool mNpuZeroCopyBound = false;
    NpuTileSlot mNpuSlots[2];

    NtcDecodeStats mStats;
};

} // namespace mnr
