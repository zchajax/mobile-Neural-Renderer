#pragma once

#include "core/Types.h"
#include "neural/INeuralRuntime.h"
#include "neural/NeuralJobScheduler.h"
#include "rhi/Rhi.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mnr {

struct NtcDecodeStats {
    bool valid = false;
    rhi::BackendType graphicsBackend = rhi::BackendType::Vulkan;
    NeuralExecutorKind executor = NeuralExecutorKind::GpuCompute;
    NeuralActualHardware actualHardware = NeuralActualHardware::Gpu;
    int requestedBackendPref = 0;
    bool usingNpu = false;                // Any external INeuralRuntime (NNAPI/QNN/CoreML/DirectML/CPU)
    bool usingHardwareNpu = false;        // Strictly confirmed dedicated hardware NPU/APU (excludes unconfirmed CoreML/DirectML/CPU)
    bool usingZeroCopy = false;
    bool usingFp16Compute = false;
    bool usingFast32 = false;
    bool hasFast32Weights = false;
    bool fellBackFromRequest = false;
    bool isHardwareCompressedCache = false;
    bool isInlineZeroCache = false;
    bool hasStageBreakdown = false;
    bool stageTimingFromGpuTimestamps = false;
    bool npuGpuOverlapped = false;
    bool postBakeLatentsReleased = false;
    NtcBitrateTier bitrateTier = NtcBitrateTier::Medium;
    uint32_t materialCount = 0;
    uint32_t decodedRes = 0;
    uint32_t targetMip = 0;
    uint32_t totalTiles = 0;
    size_t diskBytes = 0;
    size_t sharedWeightsBytes = 0;
    size_t activeLatentWeightsBytes = 0;
    size_t cacheVramBytes = 0;
    size_t transientPeakVramBytes = 0;
    float assetInitMs = 0.0f;
    float totalDecodeMs = 0.0f;
    float decodeOnlyMs = -1.0f;
    float mipGenOnlyMs = -1.0f;
    float transcodeOnlyMs = -1.0f;
    float overlappedGpuWorkMs = -1.0f;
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

// Unified Mobile Neural Texture Compression Runtime (100% backend-agnostic over rhi::IRhiDevice)
class NtcDecoder {
public:
    static constexpr uint32_t kTileSize = 256;
    static constexpr uint32_t kSharedWeightFloats = 10952;
    static constexpr uint32_t kFast32WeightFloats = 2376;

    ~NtcDecoder() = default;

    bool Initialize(rhi::IRhiDevice& device,
                    const std::vector<std::string>& materialSlots,
                    NtcBitrateTier tier = NtcBitrateTier::Medium);

    bool DecodeAllMaterials(rhi::IRhiDevice& device,
                            const NeuralRuntimeManager* runtimeMgr,
                            NeuralJobScheduler* scheduler,
                            int backendPref,
                            int targetMip,
                            bool allowFp16Compute);

    bool TranscodeAllMaterials(rhi::IRhiDevice& device,
                               const NeuralRuntimeManager* runtimeMgr,
                               NeuralJobScheduler* scheduler,
                               int backendPref,
                               int targetMip,
                               bool allowFp16Compute);

    bool ActivateInlineMode(rhi::IRhiDevice& device, bool useFast32, bool allowFp16);

    void ReleasePostBakeTransientResources(rhi::IRhiDevice& device);
    void ReleaseDecodedCaches(rhi::IRhiDevice& device);
    void Destroy(rhi::IRhiDevice& device);

    bool IsInitialized() const { return mInitialized; }
    size_t GetMaterialCount() const { return mMaterials.size(); }
    bool HasLatentsResident() const { return mLatentsResident && mAllLatentsBuf.IsValid(); }
    bool HasDecodedCache() const { return mCacheValid; }
    bool HasTranscodedCache() const { return mTranscodeValid; }
    bool HasFastWeights() const { return mFastWeightsBuf.IsValid(); }
    NtcBitrateTier GetBitrateTier() const { return mBitrateTier; }
    size_t GetActiveLatentWeightsBytes() const;
    size_t GetResidentCacheVramBytes() const;
    size_t GetResidentNpuSlotBytes() const;

    rhi::TextureHandle GetAlbedoArray() const { return mTranscodeValid ? mTranscodeAlbedo : mCacheAlbedo; }
    rhi::TextureHandle GetNormalArray() const { return mTranscodeValid ? mTranscodeNormal : mCacheNormal; }
    rhi::TextureHandle GetOrmArray() const { return mTranscodeValid ? mTranscodeOrm : mCacheOrm; }

    rhi::BufferHandle GetAllLatentsBuffer() const { return mAllLatentsBuf; }
    rhi::BufferHandle GetSharedWeightsBuffer() const { return mSharedWeightsBuf; }
    rhi::BufferHandle GetFastWeightsBuffer() const { return mFastWeightsBuf; }
    rhi::BufferHandle GetMatMetaBuffer() const { return mMatMetaBuf; }
    const NtcDecodeStats& GetStats() const { return mStats; }

private:
    struct MaterialEntry {
        std::string slot;
        uint32_t g0ByteOffset = 0;
        uint32_t g1ByteOffset = 0;
        uint32_t g2ByteOffset = 0;
        uint32_t gridConfig = 0;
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
        uint32_t mipInfo[4];
        uint32_t offsets[4];
    };

    struct NpuTileSlot {
        rhi::BufferHandle inBuf;
        rhi::BufferHandle outBuf;
        void* inMapped = nullptr;
        void* outMapped = nullptr;
        uint64_t inBytes = 0;
        uint64_t outBytes = 0;
        void* inNativeHandle = nullptr;
        void* outNativeHandle = nullptr;
        bool inUsesForeignQueue = false;
        bool outUsesForeignQueue = false;
        NeuralTensorDesc inDesc;
        NeuralTensorDesc outDesc;
        bool isZeroCopy = false;
        bool inReleasedToForeign = false;
        bool outReleasedToForeign = false;
    };

    struct ScratchMaterialTarget {
        rhi::TextureHandle albedo;
        rhi::TextureHandle normal;
        rhi::TextureHandle orm;
        rhi::TextureViewHandle albUnormSampleView;
        rhi::TextureViewHandle albStorageView;
        rhi::TextureViewHandle norStorageView;
        rhi::TextureViewHandle ormStorageView;
    };

    bool CreateComputePipelines(rhi::IRhiDevice& device);
    void DestroyComputePipelines(rhi::IRhiDevice& device);
    rhi::PipelineHandle EnsureGpuDecodePipeline(rhi::IRhiDevice& device, bool wantFp16, bool& outActualFp16);
    bool EnsurePackUnpackPipelines(rhi::IRhiDevice& device);
    rhi::PipelineHandle EnsureTranscodePipeline(rhi::IRhiDevice& device, bool& outUseEtc2);
    bool AllocateCacheArrays(rhi::IRhiDevice& device, uint32_t outRes, uint32_t layerCount);
    void DestroyCacheArrays(rhi::IRhiDevice& device);
    void DestroyTranscodeArrays(rhi::IRhiDevice& device);
    void ResetBindGroups(rhi::IRhiDevice& device);
    void UpdateDecodeOutputViews(rhi::IRhiDevice& device,
                                 rhi::TextureViewHandle albView,
                                 rhi::TextureViewHandle norView,
                                 rhi::TextureViewHandle ormView);
    void UpdateUnpackScratchViews(rhi::IRhiDevice& device, int scratchIdx,
                                  rhi::TextureViewHandle albView,
                                  rhi::TextureViewHandle norView,
                                  rhi::TextureViewHandle ormView);

    bool CreateScratchTarget(rhi::IRhiDevice& device, uint32_t outRes, ScratchMaterialTarget& out);
    void DestroyScratchTarget(rhi::IRhiDevice& device, ScratchMaterialTarget& s);

    bool EnsureNpuRuntime(rhi::IRhiDevice& device, const NeuralRuntimeManager* runtimeMgr,
                          int backendPref, std::string& outReason);
    void DestroyNpuRuntime(rhi::IRhiDevice& device);
    bool AllocateNpuTileSlots(rhi::IRhiDevice& device, const NeuralTensorSpec& inSpec, const NeuralTensorSpec& outSpec);
    void DestroyNpuTileSlots(rhi::IRhiDevice& device);
    void UpdateNpuSlotDescriptors(rhi::IRhiDevice& device);

    bool DecodeViaGpuCompute(rhi::IRhiDevice& device, uint32_t outRes, uint32_t mipLevel, bool useFp16);
    bool DecodeViaNpuTiles(rhi::IRhiDevice& device, NeuralJobScheduler* scheduler, uint32_t outRes, uint32_t mipLevel);
    void GenerateCacheMipmaps(rhi::ICommandList& cmd);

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

    std::vector<MaterialEntry> mMaterials;
    size_t mTotalDiskBytes = 0;
    size_t mSharedWeightsFileBytes = 0;
    size_t mFastWeightsFileBytes = 0;
    rhi::BufferHandle mAllLatentsBuf;
    rhi::BufferHandle mSharedWeightsBuf;
    rhi::BufferHandle mFastWeightsBuf;
    rhi::BufferHandle mMatMetaBuf;
    uint64_t mAllLatentsBytes = 0;
    uint64_t mSharedWeightsBytes = 0;
    uint64_t mFastWeightsBytes = 0;
    uint64_t mMatMetaBytes = 0;

    // Dynamic UBO rings
    uint64_t mUboStride = 256;
    rhi::BufferHandle mDecodeUboBuf;
    rhi::BufferHandle mPackUboBuf;
    rhi::BufferHandle mUnpackUboBuf;
    rhi::BufferHandle mTranscodeUboBuf;

    // Mode 1: Uncompressed physical 2D_ARRAY cache + mip-0 storage views
    rhi::TextureHandle mCacheAlbedo;
    rhi::TextureHandle mCacheNormal;
    rhi::TextureHandle mCacheOrm;
    rhi::TextureViewHandle mStorageAlbedoView;
    rhi::TextureViewHandle mStorageNormalView;
    rhi::TextureViewHandle mStorageOrmView;

    // Mode 2: Native hardware block-compressed 2D_ARRAY cache (ETC2+EAC / BC1+BC5)
    rhi::TextureHandle mTranscodeAlbedo;
    rhi::TextureHandle mTranscodeNormal;
    rhi::TextureHandle mTranscodeOrm;

    // Compute pipelines & bind groups
    rhi::BindGroupLayoutHandle mDecodeLayout;
    rhi::PipelineHandle mDecodeFp32Pipe;
    rhi::PipelineHandle mDecodeFp16Pipe;
    bool mCanDecodeFp16 = false;
    bool mCanTranscodeEtc2 = false;
    bool mCanTranscodeBc = false;
    rhi::BindGroupHandle mDecodeGroup;

    rhi::BindGroupLayoutHandle mPackLayout;
    rhi::PipelineHandle mPackPipe;
    rhi::BindGroupHandle mPackGroups[2]{};

    rhi::BindGroupLayoutHandle mUnpackLayout;
    rhi::PipelineHandle mUnpackPipe;
    rhi::BindGroupHandle mUnpackGroups[2][2]{}; // [scratchIdx][npuSlot]

    rhi::BindGroupLayoutHandle mTranscodeLayout;
    rhi::PipelineHandle mTranscodeEtc2Pipe;
    rhi::PipelineHandle mTranscodeBcPipe;
    rhi::BindGroupHandle mTranscodeGroups[2]{}; // [scratchIdx]

    // Single-Graph NPU runtime
    std::unique_ptr<INeuralRuntime> mNpuRuntime;
    int mLoadedNpuBackendPref = -1;
    bool mNpuZeroCopyBound = false;
    NpuTileSlot mNpuSlots[2];

    NtcDecodeStats mStats;
};

} // namespace mnr
