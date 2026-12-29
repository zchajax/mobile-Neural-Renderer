#pragma once

#include "rhi/MetalRhi.h"
#include "rhi/RhiResourcePool.h"

#if defined(MNR_ENABLE_METAL)

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <mach/kern_return.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mnr::rhi {

constexpr uint32_t kMetalMaxFramesInFlight = 2;
constexpr uint32_t kMetalMaxTimestampScopes = 64;
constexpr uint64_t kMetalDynamicArgRingBytes = 256ull * 1024ull;

inline uint32_t MetalVertexBufferIndex(uint32_t slot) {
    return (slot == 0u) ? kMetalVertexBufferBaseIndex : (kMetalPushConstantBufferIndex - slot);
}

inline uint64_t MetalAlignUp(uint64_t val, uint64_t align) {
    return (val + align - 1ull) & ~(align - 1ull);
}

// Internal Metal format & enum conversions (MetalRhiDevice.mm)
bool CheckMetalCommandBufferCompleted(id<MTLCommandBuffer> cb, const char* context);
API_AVAILABLE(ios(14.0), macos(11.0))
id<MTLCounterSet> FindMetalTimestampCounterSet(id<MTLDevice> device);
MTLPixelFormat ToMtlPixelFormat(Format fmt);
MTLVertexFormat ToMtlVertexFormat(Format fmt);
MTLTextureType ToMtlTextureType(TextureType t);
MTLSamplerMinMagFilter ToMtlFilter(Filter f);
MTLSamplerMipFilter ToMtlMipFilter(Filter f);
MTLSamplerAddressMode ToMtlAddressMode(AddressMode m);
MTLCompareFunction ToMtlCompare(CompareOp op);
MTLCullMode ToMtlCullMode(CullMode c);
MTLWinding ToMtlWinding(FrontFace f);
MTLLoadAction ToMtlLoadOp(LoadOp op);
MTLStoreAction ToMtlStoreOp(StoreOp op);
void GetMetalFormatLayoutMetrics(Format fmt, uint32_t width, uint32_t height,
                                 uint32_t& outBytesPerRow, uint32_t& outBytesPerImage);

class MetalRhiDevice;

// ============================================================================
// Metal Command List (switches cleanly between Render / Compute / Blit encoders)
// ============================================================================
class MetalCommandList final : public ICommandList {
public:
    explicit MetalCommandList(MetalRhiDevice& dev) : mDev(dev) {}

    void Reset(id<MTLCommandBuffer> cmdBuf, uint32_t frameIdx);
    void EndActiveEncoder();

    void TransitionTexture(TextureHandle tex, ResourceState newState) override;
    void BufferBarrier(BufferHandle buf, BufferBarrierKind kind) override;
    void TransitionBatch(const TextureBarrierDesc* texBarriers, uint32_t texCount,
                         const BufferBarrierDesc* bufBarriers = nullptr, uint32_t bufCount = 0) override;
    void TransitionBufferForExternalRuntime(BufferHandle buf, bool gpuWrote = true) override;
    void TransitionBufferForGpu(BufferHandle buf, bool hostWrote = true) override;

    void BeginRenderPass(const RenderPassBeginDesc& desc) override;
    void EndRenderPass() override;

    void SetViewport(const Viewport& vp) override;
    void SetScissor(const Rect2D& scissor) override;

    void BindGraphicsPipeline(PipelineHandle pipeline) override;
    void BindComputePipeline(PipelineHandle pipeline) override;
    void BindGroup(uint32_t setIndex, BindGroupHandle group,
                   const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount) override;
    void PushConstants(ShaderStage stages, uint32_t offset, uint32_t size, const void* data) override;

    void BindVertexBuffer(uint32_t slot, BufferHandle buffer, uint64_t offset) override;
    void BindIndexBuffer(BufferHandle buffer, uint64_t offset, IndexType indexType) override;
    void Draw(uint32_t vertexCount, uint32_t instanceCount,
              uint32_t firstVertex, uint32_t firstInstance) override;
    void DrawIndexed(uint32_t indexCount, uint32_t instanceCount,
                     uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) override;

    void Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override;
    void DispatchIndirect(BufferHandle indirectBuffer, uint64_t offset) override;

    void ClearColorTexture(TextureHandle tex, const glm::vec4& color) override;
    void ClearDepthTexture(TextureHandle tex, float depth) override;
    void FillBuffer(BufferHandle buf, uint64_t offset, uint64_t size, uint32_t value) override;
    void UpdateBufferInline(BufferHandle buf, uint64_t offset, uint64_t size, const void* data) override;
    void CopyTexture(TextureHandle src, TextureHandle dst, Extent2D extent) override;
    void CopyBuffer(BufferHandle src, BufferHandle dst, uint64_t size,
                    uint64_t srcOffset, uint64_t dstOffset) override;
    void CopyBufferToTexture(BufferHandle src, TextureHandle dst,
                             uint32_t width, uint32_t height,
                             uint32_t mipLevel, uint32_t arrayLayer,
                             uint64_t bufferOffset) override;
    void BlitTexture(TextureHandle src, uint32_t srcMip, uint32_t srcLayer, Extent2D srcExtent,
                     TextureHandle dst, uint32_t dstMip, uint32_t dstLayer, Extent2D dstExtent,
                     Filter filter) override;
    void GenerateMipmaps(TextureHandle tex) override;

    void BeginDebugLabel(const char* label, const glm::vec4& color) override;
    void EndDebugLabel() override;

    void ResetTimestamps(uint32_t frameIndex, uint64_t frameNumber = 0) override;
    uint32_t BeginTimestampScope(uint32_t frameIndex, const std::string& name) override;
    void EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) override;

    id<MTLCommandBuffer> GetCmdBuf() const { return mCmdBuf; }
    id<MTLRenderCommandEncoder> GetRenderEnc() const { return mRenderEnc; }

private:
    struct CachedComputeBindGroup {
        BindGroupHandle group{};
        std::vector<uint32_t> dynamicOffsets;
    };

    id<MTLComputeCommandEncoder> EnsureComputeEncoder();
    id<MTLBlitCommandEncoder> EnsureBlitEncoder();
    MTLSize ActiveComputeThreadgroupSize() const;
    id<MTLBuffer> ResolveArgBuffer(BindGroupHandle group,
                                   const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount,
                                   uint64_t& outOffset);
    void ApplyComputeBindGroup(uint32_t setIndex, BindGroupHandle group,
                               const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount);
    void FlushPendingPushConstants();

    MetalRhiDevice& mDev;
    id<MTLCommandBuffer> mCmdBuf = nil;
    id<MTLRenderCommandEncoder> mRenderEnc = nil;
    id<MTLComputeCommandEncoder> mComputeEnc = nil;
    id<MTLBlitCommandEncoder> mBlitEnc = nil;
    uint32_t mFrameIdx = 0;
    Extent2D mActiveRenderExtent{1, 1};

    PipelineHandle mBoundGraphicsPipe{};
    PipelineHandle mBoundComputePipe{};
    std::array<CachedComputeBindGroup, 4> mBoundComputeGroups{};
    BufferHandle mBoundIndexBuf{};
    uint64_t mBoundIndexOffset = 0;
    IndexType mBoundIndexType = IndexType::Uint32;

    uint8_t mPushConstBuf[128]{};
    uint32_t mPushConstSize = 0;
    ShaderStage mPushConstStages = ShaderStage::None;
    bool mPushConstDirty = false;
};

// ============================================================================
// Metal RHI Device
// ============================================================================
class MetalRhiDevice final : public IRhiDevice {
public:
    friend class MetalCommandList;

    struct BufferSlot {
        id<MTLBuffer> buffer = nil;
        uint64_t size = 0;
        BufferUsage usage = BufferUsage::None;
        MemoryUsage memory = MemoryUsage::GpuOnly;
        void* mapped = nullptr;
        bool ownedByExternalRuntime = false;
    };

    struct TextureSlot {
        id<MTLTexture> texture = nil;
        id<MTLTexture> defaultView = nil;
        TextureDesc desc{};
        ResourceState state = ResourceState::Undefined;
        bool ownedByDrawable = false;
    };

    struct TextureViewSlot {
        id<MTLTexture> view = nil;
        TextureHandle parentTex{};
        TextureViewDesc desc{};
    };

    struct SamplerSlot {
        id<MTLSamplerState> sampler = nil;
    };

    struct BindGroupLayoutSlot {
        BindGroupLayoutDesc desc{};
        id<MTLArgumentEncoder> argEncoder = nil;
        uint64_t encodedLength = 0;
        std::vector<uint32_t> dynamicUboBindings;
    };

    // Non-owning RHI handles only (zero strong ARC references -> Destroy* frees Metal memory immediately!)
    struct BoundResource {
        uint32_t binding = 0;
        uint32_t arrayElement = 0;
        BindingType type = BindingType::UniformBuffer;
        ShaderStage stages = ShaderStage::All;
        BufferHandle bufferHandle{};
        TextureHandle textureHandle{};
        TextureViewHandle textureViewHandle{};
        uint64_t bufferOffset = 0;
        bool writable = false;
    };

    struct BindGroupSlot {
        BindGroupLayoutHandle layout{};
        id<MTLBuffer> argBuffer = nil;
        std::vector<BoundResource> resources;
    };

    struct PipelineSlot {
        bool isCompute = false;
        id<MTLRenderPipelineState> renderPipe = nil;
        id<MTLDepthStencilState> depthStencil = nil;
        id<MTLComputePipelineState> computePipe = nil;
        std::vector<BindGroupLayoutHandle> layouts;
        CullMode cullMode = CullMode::Back;
        FrontFace frontFace = FrontFace::CounterClockwise;
        MTLSize threadsPerThreadgroup = {8, 8, 1};
    };

    MetalRhiDevice();
    ~MetalRhiDevice() override;

    // Lifecycle & Capabilities (MetalRhiDevice.mm)
    bool Initialize(const DeviceInitParams& params) override;
    void Shutdown() override;
    void WaitIdle() override;

    BackendType GetBackend() const override { return BackendType::Metal; }
    const HardwareCapabilities& GetCaps() const override { return mCaps; }
    bool IsHeadless() const override { return mHeadless; }
    FormatSupportFlags QueryFormatSupport(Format fmt) const override;

    // Presentation & Frame Lifecycle (MetalRhiPresentation.mm)
    FrameStatus ResizeSwapchain(uint32_t width, uint32_t height) override;
    Format GetSwapchainFormat() const override { return mOutputFormat; }
    Extent2D GetSwapchainExtent() const override { return mOutputExtent; }
    uint32_t GetSwapchainImageCount() const override { return kMetalMaxFramesInFlight; }
    bool NeedsSwapchainRecreate() const override { return false; }
    TextureHandle GetHeadlessBackbuffer() const override { return mHeadlessBackbuffer; }

    FrameStatus BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                           TextureHandle& outBackbufferTex, ICommandList*& outCmd) override;
    bool FlushAndRestartCommandList(ICommandList* cmd, bool* outPreBatchCompleted = nullptr) override;
    void AbortFrame(uint32_t frameIndex) override;
    FrameStatus EndFrameAndPresent(uint32_t frameIndex, uint32_t backbufferIndex) override;

    // Immediate Submissions (MetalRhiDevice.mm)
    bool ImmediateSubmit(const std::function<void(ICommandList&)>& fn) override;
    ImmediateSubmitResult ImmediateSubmitWithTimestamps(
        uint32_t markerCount,
        const std::function<void(ICommandList&, const std::function<void(uint32_t)>& writeTimestamp)>& fn,
        std::vector<double>& outMarkerMsFromZero) override;

    // Buffers, Textures, Views & Samplers (MetalRhiResources.mm)
    BufferHandle CreateBuffer(const BufferDesc& desc) override;
    BufferHandle CreateBufferWithData(const void* data, uint64_t size,
                                      BufferUsage usage, const char* debugName) override;
    void UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset) override;
    void* GetBufferMappedPtr(BufferHandle buf) const override;
    uint64_t GetBufferSize(BufferHandle buf) const override;
    void FlushMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) override;
    void InvalidateMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) override;
    void DestroyBuffer(BufferHandle& buf) override;

    TextureHandle CreateTexture(const TextureDesc& desc) override;
    TextureViewHandle CreateTextureView(const TextureViewDesc& desc) override;
    void DestroyTextureView(TextureViewHandle& view) override;
    void DestroyTexture(TextureHandle& tex) override;
    TextureDesc GetTextureDesc(TextureHandle tex) const override;
    ResourceState GetTextureState(TextureHandle tex) const override;
    SamplerHandle CreateSampler(const SamplerDesc& desc) override;
    void DestroySampler(SamplerHandle& sampler) override;

    // Bind Groups & Pipelines (MetalRhiPipeline.mm)
    BindGroupLayoutHandle CreateBindGroupLayout(const BindGroupLayoutDesc& desc) override;
    void DestroyBindGroupLayout(BindGroupLayoutHandle& layout) override;
    BindGroupHandle CreateBindGroup(const BindGroupDesc& desc) override;
    void UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) override;
    void DestroyBindGroup(BindGroupHandle& group) override;

    PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) override;
    PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) override;
    void DestroyPipeline(PipelineHandle& pipeline) override;

    // Focused Subsystems
    IRhiUploadUtils& GetUploadUtils() override { return mUploadUtils; }
    IRhiInterop& GetInterop() override { return mInterop; }
    IRhiUiBackend& GetUiBackend() override { return mUiBackend; }
    const IRhiProfiler& GetProfiler() const override { return mProfilerAdapter; }

private:
    class UploadUtilsAdapter final : public IRhiUploadUtils {
    public:
        explicit UploadUtilsAdapter(MetalRhiDevice& d) : mDev(d) {}
        TextureHandle CreateTexture2DFromRGBA8(const uint8_t* pixels, uint32_t width, uint32_t height,
                                               bool srgb, const char* debugName) override {
            return mDev.CreateTexture2DFromRGBA8Impl(pixels, width, height, srgb, debugName);
        }
        TextureHandle CreateTexture2DArrayFromRGBA8(const std::vector<const uint8_t*>& layerPixels,
                                                    uint32_t width, uint32_t height, bool srgb,
                                                    const char* debugName) override {
            return mDev.CreateTexture2DArrayFromRGBA8Impl(layerPixels, width, height, srgb, debugName);
        }
        TextureHandle CreateTexture2DArrayCompressed(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                     uint32_t width, uint32_t height, Format fmt,
                                                     const char* debugName) override {
            return mDev.CreateTexture2DArrayCompressedImpl(layerMips, width, height, fmt, debugName);
        }
        void UploadTexture2DRGBA16F(TextureHandle dst, const float* rgbaFloats) override {
            mDev.UploadTexture2DRGBA16FImpl(dst, rgbaFloats);
        }
        void UploadTexture2DRGBA8(TextureHandle dst, const uint8_t* rgbaBytes) override {
            mDev.UploadTexture2DRGBA8Impl(dst, rgbaBytes);
        }
        bool ReadbackTextureRaw(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) override {
            return mDev.ReadbackTextureRawImpl(tex, bytesPerPixel, outBytes);
        }
    private:
        MetalRhiDevice& mDev;
    };

    class InteropAdapter final : public IRhiInterop {
    public:
        explicit InteropAdapter(MetalRhiDevice& d) : mDev(d) {}
        bool CreateExternalSharedBuffer(uint64_t byteSize, BufferUsage usage,
                                        ExternalSharedBufferInfo& outInfo,
                                        const char* debugName) override {
            return mDev.CreateExternalSharedBufferImpl(byteSize, usage, outInfo, debugName);
        }
        void DestroyExternalSharedBuffer(ExternalSharedBufferInfo& info) override {
            mDev.DestroyExternalSharedBufferImpl(info);
        }
        bool IsBufferOwnedByExternalRuntime(BufferHandle buf) const override {
            return mDev.IsBufferOwnedByExternalRuntimeImpl(buf);
        }
        void SetBufferExternalOwnership(BufferHandle buf, bool ownedByExternal) override {
            mDev.SetBufferExternalOwnershipImpl(buf, ownedByExternal);
        }
    private:
        MetalRhiDevice& mDev;
    };

    class UiBackendAdapter final : public IRhiUiBackend {
    public:
        explicit UiBackendAdapter(MetalRhiDevice& d) : mDev(d) {}
        bool Init(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle) override {
            return mDev.InitImGuiBackendImpl(outputFormat, imageCount, nativeWindowHandle);
        }
        void BeginFrame() override { mDev.BeginImGuiBackendFrameImpl(); }
        void Render(ICommandList& cmd) override { mDev.RenderImGuiImpl(cmd); }
        void Shutdown() override { mDev.ShutdownImGuiBackendImpl(); }
    private:
        MetalRhiDevice& mDev;
    };

    class ProfilerAdapter final : public IRhiProfiler {
    public:
        explicit ProfilerAdapter(const MetalRhiDevice& d) : mDev(d) {}
        const std::vector<ScopeTiming>& GetLastTimings() const override { return mDev.mLastTimings; }
        float GetTotalGpuMs() const override { return mDev.mTotalGpuMs; }
        float GetLastFrameGpuMs() const override { return mDev.mLastFrameTopSumMs; }
        float GetLastFrameGpuSpanMs() const override { return mDev.mLastFrameGpuSpanMs; }
        uint64_t GetLastResolvedFrameNumber() const override { return mDev.mLastResolvedFrameNumber; }
        bool HasResolvedFrame() const override { return mDev.mHasResolvedFrame; }
    private:
        const MetalRhiDevice& mDev;
    };

    // Subsystem implementations
    TextureHandle CreateTexture2DFromRGBA8Impl(const uint8_t* pixels, uint32_t width, uint32_t height,
                                               bool srgb, const char* debugName);
    TextureHandle CreateTexture2DArrayFromRGBA8Impl(const std::vector<const uint8_t*>& layerPixels,
                                                    uint32_t width, uint32_t height, bool srgb,
                                                    const char* debugName);
    TextureHandle CreateTexture2DArrayCompressedImpl(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                     uint32_t width, uint32_t height, Format fmt,
                                                     const char* debugName);
    void UploadTexture2DRGBA16FImpl(TextureHandle dst, const float* rgbaFloats);
    void UploadTexture2DRGBA8Impl(TextureHandle dst, const uint8_t* rgbaBytes);
    bool ReadbackTextureRawImpl(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes);

    bool CreateExternalSharedBufferImpl(uint64_t byteSize, BufferUsage usage,
                                        ExternalSharedBufferInfo& outInfo,
                                        const char* debugName);
    void DestroyExternalSharedBufferImpl(ExternalSharedBufferInfo& info);
    bool IsBufferOwnedByExternalRuntimeImpl(BufferHandle buf) const;
    void SetBufferExternalOwnershipImpl(BufferHandle buf, bool ownedByExternal);

    bool InitImGuiBackendImpl(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle);
    void BeginImGuiBackendFrameImpl();
    void RenderImGuiImpl(ICommandList& cmd);
    void ShutdownImGuiBackendImpl();

    // Internal lookups & helpers
    BufferSlot* GetBuffer(BufferHandle h);
    const BufferSlot* GetBuffer(BufferHandle h) const;
    TextureSlot* GetTexture(TextureHandle h);
    const TextureSlot* GetTexture(TextureHandle h) const;
    TextureViewSlot* GetTextureView(TextureViewHandle h);
    const TextureViewSlot* GetTextureView(TextureViewHandle h) const;
    SamplerSlot* GetSampler(SamplerHandle h);
    BindGroupLayoutSlot* GetBindGroupLayout(BindGroupLayoutHandle h);
    BindGroupSlot* GetBindGroup(BindGroupHandle h);
    PipelineSlot* GetPipeline(PipelineHandle h);

    id<MTLResource> ResolveBoundResource(const BoundResource& br) const;
    id<MTLBuffer> ResolveBoundBuffer(const BoundResource& br) const;
    id<MTLFunction> LoadMetalFunction(const std::string& logicalStem);
    id<MTLRenderPipelineState> GetOrCreateBlitPipeline(MTLPixelFormat dstFmt);
    id<MTLBuffer> AllocDynamicArgSlice(uint32_t frameIdx, uint64_t bytes, uint64_t& outOffset);
    TextureHandle CreateMipmappedRgba8Texture(const std::vector<const uint8_t*>& layerPixels,
                                              uint32_t width, uint32_t height, TextureType type,
                                              bool srgb, const char* debugName);
    void UploadTexture2DRaw(TextureHandle dst, const void* bytes, uint64_t byteSize, const char* stageName);
    void ProbeCapabilities();
    void ResolveFrameTimestamps(uint32_t frameIndex);
    void ClearDrawableProxy();

    id<MTLDevice> mDevice = nil;
    id<MTLCommandQueue> mQueue = nil;
    CAMetalLayer* mMetalLayer = nil;
    id<CAMetalDrawable> mCurrentDrawable = nil;
    dispatch_semaphore_t mInFlightSem = nil;
    bool mFrameSemaphoreAcquired = false;

    HardwareCapabilities mCaps{};
    bool mHeadless = false;
    bool mVsync = true;
    Format mOutputFormat = Format::B8G8R8A8_Unorm;
    Extent2D mOutputExtent{1280, 720};
    TextureHandle mDrawableProxyTex{};
    TextureHandle mHeadlessBackbuffer{};

    uint32_t mCurrentFrame = 0;
    id<MTLCommandBuffer> mActiveFrameCmdBuf = nil;
    std::unique_ptr<MetalCommandList> mFrameCmdList;

    id<MTLBuffer> mDynamicArgRing[kMetalMaxFramesInFlight]{nil, nil};
    uint64_t mDynamicArgCursor[kMetalMaxFramesInFlight]{0, 0};

    std::unordered_map<std::string, id<MTLLibrary>> mShaderLibraries;
    id<MTLLibrary> mBlitLibrary = nil;
    id<MTLSamplerState> mBlitLinearSampler = nil;
    id<MTLSamplerState> mBlitNearestSampler = nil;
    std::unordered_map<uint32_t, id<MTLRenderPipelineState>> mBlitPipelines;

    bool mSupportsBlitCounterSampling = false;
    id<MTLCounterSampleBuffer> mTimestampBufs[kMetalMaxFramesInFlight]{nil, nil};
    struct FrameScopeRec {
        std::string name;
        uint32_t startIdx = 0;
        uint32_t endIdx = 0;
        bool nested = false;
    };
    std::vector<FrameScopeRec> mFrameScopes[kMetalMaxFramesInFlight];
    uint32_t mFrameScopeDepth[kMetalMaxFramesInFlight]{0, 0};
    uint64_t mFrameTimestampNumber[kMetalMaxFramesInFlight]{0, 0};
    bool mFrameRecorded[kMetalMaxFramesInFlight]{false, false};
    std::vector<ScopeTiming> mLastTimings;
    std::unordered_map<std::string, float> mSmoothedTimings;
    float mTotalGpuMs = 0.0f;
    float mLastFrameTopSumMs = 0.0f;
    float mLastFrameGpuSpanMs = 0.0f;
    uint64_t mLastResolvedFrameNumber = 0;
    bool mHasResolvedFrame = false;
    float mPendingFrameGpuMs = 0.0f;
    std::shared_ptr<std::array<std::atomic<float>, kMetalMaxFramesInFlight>> mSlotGpuMs =
        std::make_shared<std::array<std::atomic<float>, kMetalMaxFramesInFlight>>();
    std::mutex mTimingMutex;

    UploadUtilsAdapter mUploadUtils{*this};
    InteropAdapter mInterop{*this};
    UiBackendAdapter mUiBackend{*this};
    ProfilerAdapter mProfilerAdapter{*this};

    ResourcePool<BufferSlot, BufferHandle> mBuffers;
    ResourcePool<TextureSlot, TextureHandle> mTextures;
    ResourcePool<TextureViewSlot, TextureViewHandle> mTextureViews;
    ResourcePool<SamplerSlot, SamplerHandle> mSamplers;
    ResourcePool<BindGroupLayoutSlot, BindGroupLayoutHandle> mBindGroupLayouts;
    ResourcePool<BindGroupSlot, BindGroupHandle> mBindGroups;
    ResourcePool<PipelineSlot, PipelineHandle> mPipelines;

#if defined(MNR_ENABLE_IMGUI)
    bool mImGuiInitialized = false;
    MTLRenderPassDescriptor* mImGuiPassDesc = nil;
    id<MTLTexture> mImGuiDummyTex = nil;
#endif
};

} // namespace mnr::rhi

#endif // MNR_ENABLE_METAL
