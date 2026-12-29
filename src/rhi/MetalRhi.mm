#include "rhi/MetalRhi.h"
#include "rhi/RhiResourcePool.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <glm/gtc/packing.hpp>

#if defined(MNR_ENABLE_METAL)

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <mach/kern_return.h>

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#include <imgui_impl_metal.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace mnr::rhi {

namespace {

constexpr uint32_t kMaxFramesInFlight = 2;
constexpr uint32_t kMaxTimestampScopes = 64;
constexpr uint64_t kDynamicArgRingBytes = 256ull * 1024ull;

inline uint32_t MetalVertexBufferIndex(uint32_t slot) {
    return (slot == 0u) ? kMetalVertexBufferBaseIndex : (kMetalPushConstantBufferIndex - slot);
}

inline uint64_t AlignUp(uint64_t val, uint64_t align) {
    return (val + align - 1ull) & ~(align - 1ull);
}

bool CheckCommandBufferCompleted(id<MTLCommandBuffer> cb, const char* context) {
    if (!cb) {
        MNR_LOG_ERROR("MetalRhiDevice::%s: nil MTLCommandBuffer!", context);
        return false;
    }
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        NSError* err = cb.error;
        MNR_LOG_ERROR("MetalRhiDevice::%s: GPU execution failed (status=%lu, error=%s)",
                      context,
                      static_cast<unsigned long>(cb.status),
                      err ? [[err localizedDescription] UTF8String] : "none");
        return false;
    }
    return true;
}

API_AVAILABLE(ios(14.0), macos(11.0))
id<MTLCounterSet> FindTimestampCounterSet(id<MTLDevice> device) {
    for (id<MTLCounterSet> cs in device.counterSets) {
        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) return cs;
    }
    return nil;
}

MTLPixelFormat ToMtlPixelFormat(Format fmt) {
    switch (fmt) {
        case Format::R8_Unorm:            return MTLPixelFormatR8Unorm;
        case Format::R8G8_Unorm:          return MTLPixelFormatRG8Unorm;
        case Format::R8G8B8A8_Unorm:      return MTLPixelFormatRGBA8Unorm;
        case Format::R8G8B8A8_Srgb:       return MTLPixelFormatRGBA8Unorm_sRGB;
        case Format::B8G8R8A8_Unorm:      return MTLPixelFormatBGRA8Unorm;
        case Format::B8G8R8A8_Srgb:       return MTLPixelFormatBGRA8Unorm_sRGB;
        case Format::R16_Float:           return MTLPixelFormatR16Float;
        case Format::R16G16_Float:        return MTLPixelFormatRG16Float;
        case Format::R16G16B16A16_Float:  return MTLPixelFormatRGBA16Float;
        case Format::R32_Uint:            return MTLPixelFormatR32Uint;
        case Format::R32_Float:           return MTLPixelFormatR32Float;
        case Format::R32G32_Float:        return MTLPixelFormatRG32Float;
        case Format::R32G32B32A32_Float:  return MTLPixelFormatRGBA32Float;
        case Format::D16_Unorm:           return MTLPixelFormatDepth16Unorm;
        case Format::D32_Float:           return MTLPixelFormatDepth32Float;
#if !TARGET_OS_IPHONE
        case Format::BC1_Unorm:           return MTLPixelFormatBC1_RGBA;
        case Format::BC1_Srgb:            return MTLPixelFormatBC1_RGBA_sRGB;
        case Format::BC3_Unorm:           return MTLPixelFormatBC3_RGBA;
        case Format::BC3_Srgb:            return MTLPixelFormatBC3_RGBA_sRGB;
        case Format::BC5_Unorm:           return MTLPixelFormatBC5_RGUnorm;
        case Format::BC7_Unorm:           return MTLPixelFormatBC7_RGBAUnorm;
        case Format::BC7_Srgb:            return MTLPixelFormatBC7_RGBAUnorm_sRGB;
#endif
#if TARGET_OS_IPHONE || defined(__arm64__)
        case Format::ETC2_RGB8_Unorm:     return MTLPixelFormatETC2_RGB8;
        case Format::ETC2_RGB8_Srgb:      return MTLPixelFormatETC2_RGB8_sRGB;
        case Format::ETC2_RGBA8_Unorm:    return MTLPixelFormatEAC_RGBA8;
        case Format::ETC2_RGBA8_Srgb:     return MTLPixelFormatEAC_RGBA8_sRGB;
        case Format::EAC_RG11_Unorm:      return MTLPixelFormatEAC_RG11Unorm;
        case Format::ASTC_4x4_Unorm:      return MTLPixelFormatASTC_4x4_LDR;
        case Format::ASTC_4x4_Srgb:       return MTLPixelFormatASTC_4x4_sRGB;
        case Format::ASTC_6x6_Unorm:      return MTLPixelFormatASTC_6x6_LDR;
        case Format::ASTC_6x6_Srgb:       return MTLPixelFormatASTC_6x6_sRGB;
        case Format::ASTC_8x8_Unorm:      return MTLPixelFormatASTC_8x8_LDR;
        case Format::ASTC_8x8_Srgb:       return MTLPixelFormatASTC_8x8_sRGB;
#endif
        default:                          return MTLPixelFormatInvalid;
    }
}

MTLVertexFormat ToMtlVertexFormat(Format fmt) {
    switch (fmt) {
        case Format::R32_Float:          return MTLVertexFormatFloat;
        case Format::R32G32_Float:       return MTLVertexFormatFloat2;
        case Format::R32G32B32_Float:    return MTLVertexFormatFloat3;
        case Format::R32G32B32A32_Float: return MTLVertexFormatFloat4;
        case Format::R32_Uint:           return MTLVertexFormatUInt;
        case Format::R8G8B8A8_Unorm:     return MTLVertexFormatUChar4Normalized;
        default:                         return MTLVertexFormatFloat4;
    }
}

MTLTextureType ToMtlTextureType(TextureType t) {
    switch (t) {
        case TextureType::Tex2DArray: return MTLTextureType2DArray;
        case TextureType::TexCube:    return MTLTextureTypeCube;
        case TextureType::Tex2D:
        default:                      return MTLTextureType2D;
    }
}

MTLSamplerMinMagFilter ToMtlFilter(Filter f) {
    return (f == Filter::Nearest) ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
}

MTLSamplerMipFilter ToMtlMipFilter(Filter f) {
    return (f == Filter::Nearest) ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterLinear;
}

MTLSamplerAddressMode ToMtlAddressMode(AddressMode m) {
    switch (m) {
        case AddressMode::Repeat:         return MTLSamplerAddressModeRepeat;
        case AddressMode::MirroredRepeat: return MTLSamplerAddressModeMirrorRepeat;
        case AddressMode::ClampToEdge:
        default:                          return MTLSamplerAddressModeClampToEdge;
    }
}

MTLCompareFunction ToMtlCompare(CompareOp op) {
    switch (op) {
        case CompareOp::Never:          return MTLCompareFunctionNever;
        case CompareOp::Less:           return MTLCompareFunctionLess;
        case CompareOp::Equal:          return MTLCompareFunctionEqual;
        case CompareOp::LessOrEqual:    return MTLCompareFunctionLessEqual;
        case CompareOp::Greater:        return MTLCompareFunctionGreater;
        case CompareOp::NotEqual:       return MTLCompareFunctionNotEqual;
        case CompareOp::GreaterOrEqual: return MTLCompareFunctionGreaterEqual;
        case CompareOp::Always:
        default:                        return MTLCompareFunctionAlways;
    }
}

MTLCullMode ToMtlCullMode(CullMode c) {
    switch (c) {
        case CullMode::Front: return MTLCullModeFront;
        case CullMode::Back:  return MTLCullModeBack;
        case CullMode::None:
        default:              return MTLCullModeNone;
    }
}

MTLWinding ToMtlWinding(FrontFace f) {
    return (f == FrontFace::Clockwise) ? MTLWindingClockwise : MTLWindingCounterClockwise;
}

MTLLoadAction ToMtlLoadOp(LoadOp op) {
    switch (op) {
        case LoadOp::Load:     return MTLLoadActionLoad;
        case LoadOp::Clear:    return MTLLoadActionClear;
        case LoadOp::DontCare:
        default:               return MTLLoadActionDontCare;
    }
}

MTLStoreAction ToMtlStoreOp(StoreOp op) {
    return (op == StoreOp::Store) ? MTLStoreActionStore : MTLStoreActionDontCare;
}

void GetFormatLayoutMetrics(Format fmt, uint32_t width, uint32_t height,
                            uint32_t& outBytesPerRow, uint32_t& outBytesPerImage) {
    uint32_t bw = 1, bh = 1, bpb = 4;
    switch (fmt) {
        case Format::R8_Unorm:            bpb = 1; break;
        case Format::R8G8_Unorm:
        case Format::R16_Float:
        case Format::D16_Unorm:           bpb = 2; break;
        case Format::R8G8B8A8_Unorm:
        case Format::R8G8B8A8_Srgb:
        case Format::B8G8R8A8_Unorm:
        case Format::B8G8R8A8_Srgb:
        case Format::R16G16_Float:
        case Format::R32_Uint:
        case Format::R32_Float:
        case Format::D32_Float:           bpb = 4; break;
        case Format::R16G16B16A16_Float:
        case Format::R32G32_Float:        bpb = 8; break;
        case Format::R32G32B32A32_Float:  bpb = 16; break;
        case Format::BC1_Unorm:
        case Format::BC1_Srgb:
        case Format::ETC2_RGB8_Unorm:
        case Format::ETC2_RGB8_Srgb:      bw = 4; bh = 4; bpb = 8; break;
        case Format::BC3_Unorm:
        case Format::BC3_Srgb:
        case Format::BC5_Unorm:
        case Format::BC7_Unorm:
        case Format::BC7_Srgb:
        case Format::ETC2_RGBA8_Unorm:
        case Format::ETC2_RGBA8_Srgb:
        case Format::EAC_RG11_Unorm:
        case Format::ASTC_4x4_Unorm:
        case Format::ASTC_4x4_Srgb:       bw = 4; bh = 4; bpb = 16; break;
        case Format::ASTC_6x6_Unorm:
        case Format::ASTC_6x6_Srgb:       bw = 6; bh = 6; bpb = 16; break;
        case Format::ASTC_8x8_Unorm:
        case Format::ASTC_8x8_Srgb:       bw = 8; bh = 8; bpb = 16; break;
        default:                          bpb = 4; break;
    }
    const uint32_t blocksX = std::max(1u, (width + bw - 1u) / bw);
    const uint32_t blocksY = std::max(1u, (height + bh - 1u) / bh);
    outBytesPerRow = blocksX * bpb;
    outBytesPerImage = outBytesPerRow * blocksY;
}

// Inline minimal MSL blit shader for scaled BlitTexture() calls
const char* kMtlBlitShaderSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct BlitOut { float4 pos [[position]]; float2 uv; };
vertex BlitOut mnr_blit_vs(uint vid [[vertex_id]]) {
    BlitOut o;
    float2 p = float2((vid << 1) & 2, vid & 2);
    o.uv = p;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.pos.y = -o.pos.y;
    return o;
}
fragment float4 mnr_blit_fs(BlitOut in [[stage_in]], texture2d<float> src [[texture(0)]], sampler smp [[sampler(0)]]) {
    return src.sample(smp, in.uv);
}
)";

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
    void ReleaseBufferToForeignQueue(BufferHandle buf, bool& releasedFlag, bool gpuWrote) override;
    void AcquireBufferFromForeignQueue(BufferHandle buf, bool& releasedFlag) override;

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

    void ResetTimestamps(uint32_t frameIndex) override;
    uint32_t BeginTimestampScope(uint32_t frameIndex, const std::string& name) override;
    void EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) override;

    void RenderImGui() override;

    id<MTLCommandBuffer> GetCmdBuf() const { return mCmdBuf; }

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
    };

    struct TextureSlot {
        id<MTLTexture> texture = nil;     // Backing texture (unorm if sRGB+MutableFormat+Storage)
        id<MTLTexture> defaultView = nil; // Default sampled/attachment view (equals texture unless aliased)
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
        std::vector<uint32_t> dynamicUboBindings; // Sorted ascending by binding index (Vulkan spec parity)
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

    bool Initialize(const DeviceInitParams& params) override;
    void Shutdown() override;
    void WaitIdle() override;

    BackendType GetBackend() const override { return BackendType::Metal; }
    const HardwareCapabilities& GetCaps() const override { return mCaps; }
    bool IsHeadless() const override { return mHeadless; }

    FrameStatus ResizeSwapchain(uint32_t width, uint32_t height) override;
    Format GetSwapchainFormat() const override { return mOutputFormat; }
    Extent2D GetSwapchainExtent() const override { return mOutputExtent; }
    uint32_t GetSwapchainImageCount() const override { return kMaxFramesInFlight; }
    bool NeedsSwapchainRecreate() const override { return false; }
    TextureHandle GetHeadlessBackbuffer() const override { return mHeadlessBackbuffer; }

    FrameStatus BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                           TextureHandle& outBackbufferTex, ICommandList*& outCmd) override;
    bool FlushAndRestartCommandList(ICommandList* cmd) override;
    void AbortFrame(uint32_t frameIndex) override;
    FrameStatus EndFrameAndPresent(uint32_t frameIndex, uint32_t backbufferIndex) override;

    bool ImmediateSubmit(const std::function<void(ICommandList&)>& fn) override;
    ImmediateSubmitResult ImmediateSubmitWithTimestamps(
        uint32_t markerCount,
        const std::function<void(ICommandList&, const std::function<void(uint32_t)>& writeTimestamp)>& fn,
        std::vector<double>& outMarkerMsFromZero) override;

    const std::vector<ScopeTiming>& GetLastGpuTimings() const override { return mLastTimings; }
    float GetTotalGpuMs() const override { return mTotalGpuMs; }
    float GetLastFrameGpuMs() const override {
        return mLastFrameGpuMs ? mLastFrameGpuMs->load(std::memory_order_relaxed) : 0.0f;
    }

    BufferHandle CreateBuffer(const BufferDesc& desc) override;
    BufferHandle CreateBufferWithData(const void* data, uint64_t size,
                                      BufferUsage usage, const char* debugName) override;
    void UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset) override;
    void* GetBufferMappedPtr(BufferHandle buf) const override;
    uint64_t GetBufferSize(BufferHandle buf) const override;
    void FlushMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) override;
    void InvalidateMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) override;
    void DestroyBuffer(BufferHandle& buf) override;

    bool CreateExternalSharedBuffer(uint64_t byteSize, BufferUsage usage,
                                    ExternalSharedBufferInfo& outInfo,
                                    const char* debugName) override;
    void DestroyExternalSharedBuffer(ExternalSharedBufferInfo& info) override;

    TextureHandle CreateTexture(const TextureDesc& desc) override;
    TextureViewHandle CreateTextureView(const TextureViewDesc& desc) override;
    void DestroyTextureView(TextureViewHandle& view) override;
    void DestroyTexture(TextureHandle& tex) override;
    TextureDesc GetTextureDesc(TextureHandle tex) const override;
    ResourceState GetTextureState(TextureHandle tex) const override;

    TextureHandle CreateTexture2DFromRGBA8(const uint8_t* pixels, uint32_t width, uint32_t height,
                                           bool srgb, const char* debugName) override;
    TextureHandle CreateTexture2DArrayFromRGBA8(const std::vector<const uint8_t*>& layerPixels,
                                                uint32_t width, uint32_t height, bool srgb,
                                                const char* debugName) override;
    TextureHandle CreateTexture2DArrayCompressed(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                 uint32_t width, uint32_t height, Format fmt,
                                                 const char* debugName) override;
    void UploadTexture2DRGBA16F(TextureHandle dst, const float* rgbaFloats) override;
    void UploadTexture2DRGBA8(TextureHandle dst, const uint8_t* rgbaBytes) override;
    bool ReadbackTextureRaw(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) override;

    SamplerHandle CreateSampler(const SamplerDesc& desc) override;
    void DestroySampler(SamplerHandle& sampler) override;

    BindGroupLayoutHandle CreateBindGroupLayout(const BindGroupLayoutDesc& desc) override;
    void DestroyBindGroupLayout(BindGroupLayoutHandle& layout) override;
    BindGroupHandle CreateBindGroup(const BindGroupDesc& desc) override;
    void UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) override;
    void DestroyBindGroup(BindGroupHandle& group) override;

    PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) override;
    PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) override;
    void DestroyPipeline(PipelineHandle& pipeline) override;

    FormatSupportFlags QueryFormatSupport(Format fmt) const override;

    bool InitImGuiBackend(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle) override;
    void BeginImGuiBackendFrame() override;
    void ShutdownImGuiBackend() override;

private:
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

    // Per-frame transient dynamic-UBO argument buffer ring (race-free back-to-back dispatches!)
    id<MTLBuffer> mDynamicArgRing[kMaxFramesInFlight]{nil, nil};
    uint64_t mDynamicArgCursor[kMaxFramesInFlight]{0, 0};

    // Cached shader libraries & internal blit resources
    std::unordered_map<std::string, id<MTLLibrary>> mShaderLibraries;
    id<MTLLibrary> mBlitLibrary = nil;
    id<MTLSamplerState> mBlitLinearSampler = nil;
    id<MTLSamplerState> mBlitNearestSampler = nil;
    std::unordered_map<uint32_t, id<MTLRenderPipelineState>> mBlitPipelines;

    // GPU Timestamps (MTLCounterSampleBuffer when blit-boundary sampling is supported + GPUStartTime/GPUEndTime fallback)
    bool mSupportsBlitCounterSampling = false;
    id<MTLCounterSampleBuffer> mTimestampBufs[kMaxFramesInFlight]{nil, nil};
    struct FrameScopeRec {
        std::string name;
        uint32_t startIdx = 0;
        uint32_t endIdx = 0;
    };
    std::vector<FrameScopeRec> mFrameScopes[kMaxFramesInFlight];
    std::vector<ScopeTiming> mLastTimings;
    std::unordered_map<std::string, float> mSmoothedTimings;
    float mTotalGpuMs = 0.0f;
    float mPendingFrameGpuMs = 0.0f;
    std::shared_ptr<std::atomic<float>> mLastFrameGpuMs = std::make_shared<std::atomic<float>>(0.0f);
    std::mutex mTimingMutex;

    id<MTLResource> ResolveBoundResource(const BoundResource& br) const;
    id<MTLBuffer> ResolveBoundBuffer(const BoundResource& br) const;

    // Generational resource pools with free-list slot reuse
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

// ============================================================================
// MetalCommandList Implementation
// ============================================================================

void MetalCommandList::Reset(id<MTLCommandBuffer> cmdBuf, uint32_t frameIdx) {
    EndActiveEncoder();
    mCmdBuf = cmdBuf;
    mFrameIdx = frameIdx;
    mBoundGraphicsPipe = {};
    mBoundComputePipe = {};
    for (auto& cg : mBoundComputeGroups) {
        cg.group = {};
        cg.dynamicOffsets.clear();
    }
    mBoundIndexBuf = {};
    mBoundIndexOffset = 0;
    mPushConstSize = 0;
    mPushConstStages = ShaderStage::None;
    mPushConstDirty = false;
}

void MetalCommandList::EndActiveEncoder() {
    if (mRenderEnc) {
        [mRenderEnc endEncoding];
        mRenderEnc = nil;
    }
    if (mComputeEnc) {
        [mComputeEnc endEncoding];
        mComputeEnc = nil;
    }
    if (mBlitEnc) {
        [mBlitEnc endEncoding];
        mBlitEnc = nil;
    }
}

id<MTLComputeCommandEncoder> MetalCommandList::EnsureComputeEncoder() {
    if (mComputeEnc) return mComputeEnc;
    EndActiveEncoder();
    mComputeEnc = [mCmdBuf computeCommandEncoder];
    // Restore active compute pipeline & bind groups if a blit/timestamp encoder interrupted compute
    if (mComputeEnc && mBoundComputePipe.IsValid()) {
        if (auto* p = mDev.GetPipeline(mBoundComputePipe)) {
            if (p->isCompute && p->computePipe) {
                [mComputeEnc setComputePipelineState:p->computePipe];
            }
        }
        for (uint32_t s = 0; s < mBoundComputeGroups.size(); ++s) {
            const auto& cg = mBoundComputeGroups[s];
            if (cg.group.IsValid()) {
                ApplyComputeBindGroup(s, cg.group,
                                      cg.dynamicOffsets.empty() ? nullptr : cg.dynamicOffsets.data(),
                                      static_cast<uint32_t>(cg.dynamicOffsets.size()));
            }
        }
    }
    return mComputeEnc;
}

id<MTLBlitCommandEncoder> MetalCommandList::EnsureBlitEncoder() {
    if (mBlitEnc) return mBlitEnc;
    EndActiveEncoder();
    mBlitEnc = [mCmdBuf blitCommandEncoder];
    return mBlitEnc;
}

void MetalCommandList::TransitionTexture(TextureHandle tex, ResourceState newState) {
    if (auto* t = mDev.GetTexture(tex)) {
        t->state = newState;
    }
    // Argument-buffer-referenced textures require an explicit memory barrier between
    // compute write -> compute read/write within the same MTLComputeCommandEncoder.
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeTextures];
    }
}

void MetalCommandList::BufferBarrier(BufferHandle /*buf*/, BufferBarrierKind /*kind*/) {
    // Emit barrier for argument-buffer-referenced SSBOs / indirect buffers
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void MetalCommandList::ReleaseBufferToForeignQueue(BufferHandle /*buf*/, bool& releasedFlag, bool /*gpuWrote*/) {
    // Metal IOSurface MTLBuffer shares unified Apple Silicon memory directly with CoreML ANE
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    releasedFlag = true;
}

void MetalCommandList::AcquireBufferFromForeignQueue(BufferHandle /*buf*/, bool& releasedFlag) {
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    releasedFlag = false;
}

void MetalCommandList::BeginRenderPass(const RenderPassBeginDesc& desc) {
    EndActiveEncoder();
    if (!mCmdBuf) return;
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];

    mActiveRenderExtent = {std::max(1u, desc.extent.width), std::max(1u, desc.extent.height)};
    bool capturedExtent = false;

    for (size_t i = 0; i < desc.colorAttachments.size(); ++i) {
        const auto& ca = desc.colorAttachments[i];
        id<MTLTexture> tex = nil;
        if (ca.textureView.IsValid()) {
            if (auto* v = mDev.GetTextureView(ca.textureView)) tex = v->view;
        } else if (auto* t = mDev.GetTexture(ca.texture)) {
            tex = t->defaultView ? t->defaultView : t->texture;
            t->state = ca.finalState;
        }
        if (!tex) continue;
        if (!capturedExtent) {
            mActiveRenderExtent = {static_cast<uint32_t>(tex.width), static_cast<uint32_t>(tex.height)};
            capturedExtent = true;
        }
        MTLRenderPassColorAttachmentDescriptor* att = rpd.colorAttachments[i];
        att.texture = tex;
        att.loadAction = ToMtlLoadOp(ca.loadOp);
        att.storeAction = ToMtlStoreOp(ca.storeOp);
        att.clearColor = MTLClearColorMake(ca.clearColor.r, ca.clearColor.g, ca.clearColor.b, ca.clearColor.a);
    }

    if (desc.hasDepth) {
        const auto& da = desc.depthAttachment;
        LoadOp depthLoadOp = da.loadOp;
        StoreOp depthStoreOp = da.storeOp;
        if (da.readOnly && depthLoadOp == LoadOp::Clear) {
            MNR_LOG_ERROR("MetalCommandList::BeginRenderPass: illegal read-only depth attachment with LoadOp::Clear; coercing to LoadOp::Load.");
            assert(false && "Read-only depth attachment cannot use LoadOp::Clear");
            depthLoadOp = LoadOp::Load;
        }
        id<MTLTexture> dTex = nil;
        if (da.textureView.IsValid()) {
            if (auto* v = mDev.GetTextureView(da.textureView)) dTex = v->view;
        } else if (auto* t = mDev.GetTexture(da.texture)) {
            dTex = t->defaultView ? t->defaultView : t->texture;
            t->state = da.finalState;
        }
        if (dTex) {
            if (!capturedExtent) {
                mActiveRenderExtent = {static_cast<uint32_t>(dTex.width), static_cast<uint32_t>(dTex.height)};
                capturedExtent = true;
            }
            rpd.depthAttachment.texture = dTex;
            rpd.depthAttachment.loadAction = ToMtlLoadOp(depthLoadOp);
            rpd.depthAttachment.storeAction = ToMtlStoreOp(depthStoreOp);
            rpd.depthAttachment.clearDepth = static_cast<double>(da.clearDepth);
        }
    }

    mRenderEnc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    if (desc.debugName && mRenderEnc) {
        mRenderEnc.label = [NSString stringWithUTF8String:desc.debugName];
    }
    mBoundGraphicsPipe = {};
    mBoundComputePipe = {};
    for (auto& cg : mBoundComputeGroups) {
        cg.group = {};
        cg.dynamicOffsets.clear();
    }
    mPushConstDirty = false;
}

void MetalCommandList::EndRenderPass() {
    if (mRenderEnc) {
        [mRenderEnc endEncoding];
        mRenderEnc = nil;
    }
    mBoundGraphicsPipe = {};
}

void MetalCommandList::SetViewport(const Viewport& vp) {
    if (!mRenderEnc) return;
    MTLViewport mvp{};
    mvp.originX = vp.x;
    mvp.originY = vp.y;
    mvp.width = std::max(1.0, static_cast<double>(vp.width));
    mvp.height = std::max(1.0, static_cast<double>(vp.height));
    mvp.znear = vp.minDepth;
    mvp.zfar = vp.maxDepth;
    [mRenderEnc setViewport:mvp];
}

void MetalCommandList::SetScissor(const Rect2D& scissor) {
    if (!mRenderEnc) return;
    const NSUInteger maxW = std::max<NSUInteger>(1, mActiveRenderExtent.width);
    const NSUInteger maxH = std::max<NSUInteger>(1, mActiveRenderExtent.height);
    const NSUInteger x = std::min<NSUInteger>(static_cast<NSUInteger>(std::max(0, scissor.offset.x)), maxW - 1);
    const NSUInteger y = std::min<NSUInteger>(static_cast<NSUInteger>(std::max(0, scissor.offset.y)), maxH - 1);
    const NSUInteger w = std::min<NSUInteger>(std::max<NSUInteger>(1, scissor.extent.width), maxW - x);
    const NSUInteger h = std::min<NSUInteger>(std::max<NSUInteger>(1, scissor.extent.height), maxH - y);
    MTLScissorRect sr{x, y, w, h};
    [mRenderEnc setScissorRect:sr];
}

void MetalCommandList::BindGraphicsPipeline(PipelineHandle pipeline) {
    auto* p = mDev.GetPipeline(pipeline);
    if (!mRenderEnc || !p || p->isCompute || !p->renderPipe) {
        mBoundGraphicsPipe = {};
        MNR_LOG_ERROR("MetalCommandList::BindGraphicsPipeline: invalid pipeline handle (id=%llu); subsequent draws skipped.",
                      static_cast<unsigned long long>(pipeline.id));
        return;
    }
    mBoundGraphicsPipe = pipeline;
    [mRenderEnc setRenderPipelineState:p->renderPipe];
    if (p->depthStencil) {
        [mRenderEnc setDepthStencilState:p->depthStencil];
    }
    [mRenderEnc setCullMode:ToMtlCullMode(p->cullMode)];
    [mRenderEnc setFrontFacingWinding:ToMtlWinding(p->frontFace)];
}

void MetalCommandList::BindComputePipeline(PipelineHandle pipeline) {
    auto* p = mDev.GetPipeline(pipeline);
    if (!p || !p->isCompute || !p->computePipe) {
        mBoundComputePipe = {};
        MNR_LOG_ERROR("MetalCommandList::BindComputePipeline: invalid pipeline handle (id=%llu); subsequent dispatches skipped.",
                      static_cast<unsigned long long>(pipeline.id));
        return;
    }
    mBoundComputePipe = pipeline;
    auto enc = EnsureComputeEncoder();
    if (enc) {
        [enc setComputePipelineState:p->computePipe];
    }
}

MTLSize MetalCommandList::ActiveComputeThreadgroupSize() const {
    if (auto* p = mDev.GetPipeline(mBoundComputePipe)) {
        return p->threadsPerThreadgroup;
    }
    return MTLSizeMake(8, 8, 1);
}

id<MTLBuffer> MetalCommandList::ResolveArgBuffer(BindGroupHandle group,
                                                 const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount,
                                                 uint64_t& outOffset) {
    outOffset = 0;
    auto* g = mDev.GetBindGroup(group);
    if (!g || !g->argBuffer) return nil;
    auto* layout = mDev.GetBindGroupLayout(g->layout);
    if (!layout || !dynamicOffsets || dynamicOffsetCount == 0 || !layout->argEncoder || layout->encodedLength == 0) {
        return g->argBuffer;
    }
    // Race-free transient copy into per-frame ring buffer when dynamic UBO offsets are supplied
    uint64_t sliceOff = 0;
    id<MTLBuffer> ringBuf = mDev.AllocDynamicArgSlice(mFrameIdx, layout->encodedLength, sliceOff);
    if (!ringBuf) return g->argBuffer;

    std::memcpy(static_cast<uint8_t*>([ringBuf contents]) + sliceOff,
                [g->argBuffer contents],
                static_cast<size_t>(layout->encodedLength));
    [layout->argEncoder setArgumentBuffer:ringBuf offset:sliceOff];
    const uint32_t count = std::min<uint32_t>(
        dynamicOffsetCount, static_cast<uint32_t>(layout->dynamicUboBindings.size()));
    for (uint32_t dynIdx = 0; dynIdx < count; ++dynIdx) {
        const uint32_t binding = layout->dynamicUboBindings[dynIdx];
        for (const auto& r : g->resources) {
            if (r.binding == binding) {
                id<MTLBuffer> liveBuf = mDev.ResolveBoundBuffer(r);
                if (liveBuf) {
                    [layout->argEncoder setBuffer:liveBuf
                                           offset:r.bufferOffset + dynamicOffsets[dynIdx]
                                          atIndex:r.binding];
                }
                break;
            }
        }
    }
    outOffset = sliceOff;
    return ringBuf;
}

void MetalCommandList::ApplyComputeBindGroup(uint32_t setIndex, BindGroupHandle group,
                                             const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount) {
    if (!mComputeEnc || !mBoundComputePipe.IsValid()) return;
    auto* g = mDev.GetBindGroup(group);
    if (!g || !g->argBuffer) return;

    uint64_t boundArgOff = 0;
    id<MTLBuffer> boundArgBuf = ResolveArgBuffer(group, dynamicOffsets, dynamicOffsetCount, boundArgOff);
    if (!boundArgBuf) return;

    [mComputeEnc setBuffer:boundArgBuf offset:boundArgOff atIndex:setIndex];
    for (const auto& r : g->resources) {
        id<MTLResource> liveRes = mDev.ResolveBoundResource(r);
        if (!liveRes) continue;
        MTLResourceUsage usage = r.writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        [mComputeEnc useResource:liveRes usage:usage];
    }
}

void MetalCommandList::BindGroup(uint32_t setIndex, BindGroupHandle group,
                                 const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount) {
    const PipelineHandle activePipe = mRenderEnc ? mBoundGraphicsPipe : mBoundComputePipe;
    auto* p = mDev.GetPipeline(activePipe);
    auto* g = mDev.GetBindGroup(group);
    if (!p || !g || !g->argBuffer) return;
    auto* layoutSlot = mDev.GetBindGroupLayout(g->layout);
    if (!layoutSlot) return;

#if !defined(NDEBUG)
    if (setIndex >= p->layouts.size() || p->layouts[setIndex] != g->layout) {
        MNR_LOG_ERROR("MetalCommandList::BindGroup: BindGroup layout mismatch at set %u (group layout=%llu, pipe expects=%llu)",
                      setIndex,
                      static_cast<unsigned long long>(g->layout.id),
                      static_cast<unsigned long long>(setIndex < p->layouts.size() ? p->layouts[setIndex].id : 0ull));
        assert(false && "BindGroup layout does not match bound pipeline layout");
        return;
    }
#endif

    if (!mRenderEnc) {
        if (setIndex < mBoundComputeGroups.size()) {
            mBoundComputeGroups[setIndex].group = group;
            if (dynamicOffsets && dynamicOffsetCount > 0) {
                mBoundComputeGroups[setIndex].dynamicOffsets.assign(dynamicOffsets, dynamicOffsets + dynamicOffsetCount);
            } else {
                mBoundComputeGroups[setIndex].dynamicOffsets.clear();
            }
        }
        const bool hadEnc = (mComputeEnc != nil);
        EnsureComputeEncoder();
        if (hadEnc) {
            ApplyComputeBindGroup(setIndex, group, dynamicOffsets, dynamicOffsetCount);
        }
        return;
    }

    uint64_t boundArgOff = 0;
    id<MTLBuffer> boundArgBuf = ResolveArgBuffer(group, dynamicOffsets, dynamicOffsetCount, boundArgOff);
    if (!boundArgBuf) return;

    bool usedVert = false;
    bool usedFrag = false;
    for (const auto& e : layoutSlot->desc.entries) {
        if (HasFlag(e.stages, ShaderStage::Vertex)) usedVert = true;
        if (HasFlag(e.stages, ShaderStage::Fragment)) usedFrag = true;
    }
    if (usedVert) [mRenderEnc setVertexBuffer:boundArgBuf offset:boundArgOff atIndex:setIndex];
    if (usedFrag) [mRenderEnc setFragmentBuffer:boundArgBuf offset:boundArgOff atIndex:setIndex];

    for (const auto& r : g->resources) {
        id<MTLResource> liveRes = mDev.ResolveBoundResource(r);
        if (!liveRes) continue;
        MTLResourceUsage usage = r.writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        MTLRenderStages stages = 0;
        if (HasFlag(r.stages, ShaderStage::Vertex)) stages |= MTLRenderStageVertex;
        if (HasFlag(r.stages, ShaderStage::Fragment)) stages |= MTLRenderStageFragment;
        if (stages == 0) stages = MTLRenderStageVertex | MTLRenderStageFragment;
        [mRenderEnc useResource:liveRes usage:usage stages:stages];
    }
}

void MetalCommandList::PushConstants(ShaderStage stages, uint32_t offset, uint32_t size, const void* data) {
    if (!data || size == 0 || offset + size > sizeof(mPushConstBuf)) return;
    if (offset == 0) {
        mPushConstSize = 0;
        mPushConstStages = ShaderStage::None;
    }
    std::memcpy(mPushConstBuf + offset, data, size);
    mPushConstSize = std::max(mPushConstSize, offset + size);
    mPushConstStages = mPushConstStages | stages;
    mPushConstDirty = true;
    FlushPendingPushConstants();
}

void MetalCommandList::FlushPendingPushConstants() {
    if (!mPushConstDirty || mPushConstSize == 0) return;
    if (mRenderEnc) {
        if (HasFlag(mPushConstStages, ShaderStage::Vertex)) {
            [mRenderEnc setVertexBytes:mPushConstBuf length:mPushConstSize atIndex:kMetalPushConstantBufferIndex];
        }
        if (HasFlag(mPushConstStages, ShaderStage::Fragment)) {
            [mRenderEnc setFragmentBytes:mPushConstBuf length:mPushConstSize atIndex:kMetalPushConstantBufferIndex];
        }
        mPushConstDirty = false;
    } else if (mComputeEnc) {
        [mComputeEnc setBytes:mPushConstBuf length:mPushConstSize atIndex:kMetalPushConstantBufferIndex];
        mPushConstDirty = false;
    }
}

void MetalCommandList::BindVertexBuffer(uint32_t slot, BufferHandle buffer, uint64_t offset) {
    auto* b = mDev.GetBuffer(buffer);
    if (!mRenderEnc || !b || !b->buffer) return;
    [mRenderEnc setVertexBuffer:b->buffer offset:offset atIndex:MetalVertexBufferIndex(slot)];
}

void MetalCommandList::BindIndexBuffer(BufferHandle buffer, uint64_t offset, IndexType indexType) {
    mBoundIndexBuf = buffer;
    mBoundIndexOffset = offset;
    mBoundIndexType = indexType;
}

void MetalCommandList::Draw(uint32_t vertexCount, uint32_t instanceCount,
                            uint32_t firstVertex, uint32_t firstInstance) {
    if (!mRenderEnc || !mBoundGraphicsPipe.IsValid()) return;
    FlushPendingPushConstants();
    [mRenderEnc drawPrimitives:MTLPrimitiveTypeTriangle
                   vertexStart:firstVertex
                   vertexCount:vertexCount
                 instanceCount:instanceCount
                  baseInstance:firstInstance];
}

void MetalCommandList::DrawIndexed(uint32_t indexCount, uint32_t instanceCount,
                                   uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    auto* ib = mDev.GetBuffer(mBoundIndexBuf);
    if (!mRenderEnc || !mBoundGraphicsPipe.IsValid() || !ib || !ib->buffer) return;
    FlushPendingPushConstants();
    const MTLIndexType mtlIdxType = (mBoundIndexType == IndexType::Uint16) ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
    const uint64_t elemBytes = (mBoundIndexType == IndexType::Uint16) ? 2ull : 4ull;
    [mRenderEnc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                           indexCount:indexCount
                            indexType:mtlIdxType
                          indexBuffer:ib->buffer
                    indexBufferOffset:mBoundIndexOffset + static_cast<uint64_t>(firstIndex) * elemBytes
                        instanceCount:instanceCount
                           baseVertex:vertexOffset
                         baseInstance:firstInstance];
}

void MetalCommandList::Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
    if (!mBoundComputePipe.IsValid() || groupCountX == 0 || groupCountY == 0 || groupCountZ == 0) return;
    auto enc = EnsureComputeEncoder();
    if (!enc) return;
    FlushPendingPushConstants();
    [enc dispatchThreadgroups:MTLSizeMake(groupCountX, groupCountY, groupCountZ)
        threadsPerThreadgroup:ActiveComputeThreadgroupSize()];
}

void MetalCommandList::DispatchIndirect(BufferHandle indirectBuffer, uint64_t offset) {
    if (!mBoundComputePipe.IsValid()) return;
    auto* b = mDev.GetBuffer(indirectBuffer);
    if (!b || !b->buffer) return;
    auto enc = EnsureComputeEncoder();
    if (!enc) return;
    FlushPendingPushConstants();
    [enc dispatchThreadgroupsWithIndirectBuffer:b->buffer
                           indirectBufferOffset:offset
                          threadsPerThreadgroup:ActiveComputeThreadgroupSize()];
}

void MetalCommandList::ClearColorTexture(TextureHandle tex, const glm::vec4& color) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->texture) return;
    EndActiveEncoder();
    id<MTLTexture> target = t->defaultView ? t->defaultView : t->texture;
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = target;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(color.r, color.g, color.b, color.a);
    id<MTLRenderCommandEncoder> enc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    [enc endEncoding];
    t->state = ResourceState::ColorAttachment;
}

void MetalCommandList::ClearDepthTexture(TextureHandle tex, float depth) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->texture) return;
    EndActiveEncoder();
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.depthAttachment.texture = t->texture;
    rpd.depthAttachment.loadAction = MTLLoadActionClear;
    rpd.depthAttachment.storeAction = MTLStoreActionStore;
    rpd.depthAttachment.clearDepth = static_cast<double>(depth);
    id<MTLRenderCommandEncoder> enc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    [enc endEncoding];
    t->state = ResourceState::DepthWrite;
}

void MetalCommandList::FillBuffer(BufferHandle buf, uint64_t offset, uint64_t size, uint32_t value) {
    auto* b = mDev.GetBuffer(buf);
    if (!b || !b->buffer || offset >= b->size) return;
    const uint64_t fillBytes = (size == 0) ? (b->size - offset) : std::min(size, b->size - offset);
    if (fillBytes == 0) return;

    auto blit = EnsureBlitEncoder();
    const uint8_t b0 = static_cast<uint8_t>(value & 0xFFu);
    const uint32_t uniformPattern = static_cast<uint32_t>(b0) * 0x01010101u;
    if (value == uniformPattern) {
        [blit fillBuffer:b->buffer range:NSMakeRange(offset, fillBytes) value:b0];
    } else {
        std::vector<uint32_t> tmp(static_cast<size_t>((fillBytes + 3ull) / 4ull), value);
        id<MTLBuffer> stage = [mDev.mDevice newBufferWithBytes:tmp.data()
                                                        length:fillBytes
                                                       options:MTLResourceStorageModeShared];
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:b->buffer destinationOffset:offset size:fillBytes];
    }
}

void MetalCommandList::UpdateBufferInline(BufferHandle buf, uint64_t offset, uint64_t size, const void* data) {
    auto* b = mDev.GetBuffer(buf);
    if (!b || !b->buffer || !data || size == 0 || offset + size > b->size) return;
    auto blit = EnsureBlitEncoder();
    id<MTLBuffer> stage = [mDev.mDevice newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];
    [blit copyFromBuffer:stage sourceOffset:0 toBuffer:b->buffer destinationOffset:offset size:size];
}

void MetalCommandList::CopyTexture(TextureHandle src, TextureHandle dst, Extent2D extent) {
    auto* s = mDev.GetTexture(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d || !s->texture || !d->texture) return;
    auto blit = EnsureBlitEncoder();
    const uint32_t w = std::min({extent.width, s->desc.width, d->desc.width});
    const uint32_t h = std::min({extent.height, s->desc.height, d->desc.height});
    [blit copyFromTexture:s->texture
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(std::max(1u, w), std::max(1u, h), 1)
                toTexture:d->texture
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    d->state = ResourceState::TransferDst;
}

void MetalCommandList::CopyBuffer(BufferHandle src, BufferHandle dst, uint64_t size,
                                  uint64_t srcOffset, uint64_t dstOffset) {
    auto* s = mDev.GetBuffer(src);
    auto* d = mDev.GetBuffer(dst);
    if (!s || !d || !s->buffer || !d->buffer || size == 0) return;
    auto blit = EnsureBlitEncoder();
    [blit copyFromBuffer:s->buffer
            sourceOffset:srcOffset
                toBuffer:d->buffer
       destinationOffset:dstOffset
                    size:size];
}

void MetalCommandList::CopyBufferToTexture(BufferHandle src, TextureHandle dst,
                                           uint32_t width, uint32_t height,
                                           uint32_t mipLevel, uint32_t arrayLayer,
                                           uint64_t bufferOffset) {
    auto* s = mDev.GetBuffer(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d || !s->buffer || !d->texture) return;
    uint32_t bpr = 0, bpi = 0;
    GetFormatLayoutMetrics(d->desc.format, width, height, bpr, bpi);
    auto blit = EnsureBlitEncoder();
    [blit copyFromBuffer:s->buffer
            sourceOffset:bufferOffset
       sourceBytesPerRow:bpr
     sourceBytesPerImage:bpi
              sourceSize:MTLSizeMake(std::max(1u, width), std::max(1u, height), 1)
               toTexture:d->texture
        destinationSlice:arrayLayer
        destinationLevel:mipLevel
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    d->state = ResourceState::TransferDst;
}

void MetalCommandList::BlitTexture(TextureHandle src, uint32_t srcMip, uint32_t srcLayer, Extent2D srcExtent,
                                   TextureHandle dst, uint32_t dstMip, uint32_t dstLayer, Extent2D dstExtent,
                                   Filter filter) {
    auto* s = mDev.GetTexture(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d || !s->texture || !d->texture) return;

    if (srcExtent == dstExtent && s->desc.format == d->desc.format) {
        auto blit = EnsureBlitEncoder();
        [blit copyFromTexture:s->texture
                  sourceSlice:srcLayer
                  sourceLevel:srcMip
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(std::max(1u, srcExtent.width), std::max(1u, srcExtent.height), 1)
                    toTexture:d->texture
             destinationSlice:dstLayer
             destinationLevel:dstMip
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        return;
    }

    // Scaled / format-converting blit via lightweight fullscreen triangle render pass
    EndActiveEncoder();
    id<MTLTexture> srcTex = s->defaultView ? s->defaultView : s->texture;
    id<MTLTexture> srcView = [srcTex newTextureViewWithPixelFormat:srcTex.pixelFormat
                                                       textureType:MTLTextureType2D
                                                            levels:NSMakeRange(srcMip, 1)
                                                            slices:NSMakeRange(srcLayer, 1)];
    id<MTLTexture> dstTex = d->defaultView ? d->defaultView : d->texture;
    id<MTLRenderPipelineState> pipe = mDev.GetOrCreateBlitPipeline(dstTex.pixelFormat);
    if (!srcView || !pipe) return;

    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = dstTex;
    rpd.colorAttachments[0].level = dstMip;
    rpd.colorAttachments[0].slice = dstLayer;
    rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLRenderCommandEncoder> enc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    [enc setRenderPipelineState:pipe];
    [enc setViewport:{0.0, 0.0, static_cast<double>(dstExtent.width), static_cast<double>(dstExtent.height), 0.0, 1.0}];
    [enc setFragmentTexture:srcView atIndex:0];
    [enc setFragmentSamplerState:(filter == Filter::Nearest ? mDev.mBlitNearestSampler : mDev.mBlitLinearSampler) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

void MetalCommandList::GenerateMipmaps(TextureHandle tex) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->texture || t->desc.mipLevels <= 1) return;
    id<MTLTexture> target = t->defaultView ? t->defaultView : t->texture;
    auto blit = EnsureBlitEncoder();
    [blit generateMipmapsForTexture:target];
    t->state = ResourceState::ShaderRead;
}

void MetalCommandList::BeginDebugLabel(const char* label, const glm::vec4& /*color*/) {
    if (!label || !mCmdBuf) return;
    [mCmdBuf pushDebugGroup:[NSString stringWithUTF8String:label]];
}

void MetalCommandList::EndDebugLabel() {
    if (!mCmdBuf) return;
    [mCmdBuf popDebugGroup];
}

void MetalCommandList::ResetTimestamps(uint32_t frameIndex) {
    const uint32_t fi = frameIndex % kMaxFramesInFlight;
    mDev.mFrameScopes[fi].clear();
}

uint32_t MetalCommandList::BeginTimestampScope(uint32_t frameIndex, const std::string& name) {
    const uint32_t fi = frameIndex % kMaxFramesInFlight;
    if (mDev.mFrameScopes[fi].size() >= kMaxTimestampScopes) return UINT32_MAX;
    const uint32_t id = static_cast<uint32_t>(mDev.mFrameScopes[fi].size());
    const uint32_t startIdx = id * 2u;
    mDev.mFrameScopes[fi].push_back({name, startIdx, startIdx + 1u});
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (mDev.mSupportsBlitCounterSampling && mDev.mTimestampBufs[fi]) {
            auto blit = EnsureBlitEncoder();
            [blit sampleCountersInBuffer:mDev.mTimestampBufs[fi] atSampleIndex:startIdx withBarrier:YES];
        }
    }
    return id;
}

void MetalCommandList::EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) {
    const uint32_t fi = frameIndex % kMaxFramesInFlight;
    if (scopeId >= mDev.mFrameScopes[fi].size()) return;
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (mDev.mSupportsBlitCounterSampling && mDev.mTimestampBufs[fi]) {
            auto blit = EnsureBlitEncoder();
            [blit sampleCountersInBuffer:mDev.mTimestampBufs[fi]
                           atSampleIndex:mDev.mFrameScopes[fi][scopeId].endIdx
                             withBarrier:YES];
        }
    }
}

void MetalCommandList::RenderImGui() {
#if defined(MNR_ENABLE_IMGUI)
    if (mDev.mImGuiInitialized && mRenderEnc && mCmdBuf) {
        if (ImDrawData* drawData = ImGui::GetDrawData()) {
            ImGui_ImplMetal_RenderDrawData(drawData, mCmdBuf, mRenderEnc);
        }
    }
#endif
}

// ============================================================================
// MetalRhiDevice Implementation
// ============================================================================

MetalRhiDevice::MetalRhiDevice() {
    mFrameCmdList = std::make_unique<MetalCommandList>(*this);
}

MetalRhiDevice::~MetalRhiDevice() {
    Shutdown();
}

MetalRhiDevice::BufferSlot* MetalRhiDevice::GetBuffer(BufferHandle h) { return mBuffers.Get(h); }
const MetalRhiDevice::BufferSlot* MetalRhiDevice::GetBuffer(BufferHandle h) const { return mBuffers.Get(h); }
MetalRhiDevice::TextureSlot* MetalRhiDevice::GetTexture(TextureHandle h) { return mTextures.Get(h); }
const MetalRhiDevice::TextureSlot* MetalRhiDevice::GetTexture(TextureHandle h) const { return mTextures.Get(h); }
MetalRhiDevice::TextureViewSlot* MetalRhiDevice::GetTextureView(TextureViewHandle h) { return mTextureViews.Get(h); }
const MetalRhiDevice::TextureViewSlot* MetalRhiDevice::GetTextureView(TextureViewHandle h) const { return mTextureViews.Get(h); }
MetalRhiDevice::SamplerSlot* MetalRhiDevice::GetSampler(SamplerHandle h) { return mSamplers.Get(h); }
MetalRhiDevice::BindGroupLayoutSlot* MetalRhiDevice::GetBindGroupLayout(BindGroupLayoutHandle h) { return mBindGroupLayouts.Get(h); }
MetalRhiDevice::BindGroupSlot* MetalRhiDevice::GetBindGroup(BindGroupHandle h) { return mBindGroups.Get(h); }
MetalRhiDevice::PipelineSlot* MetalRhiDevice::GetPipeline(PipelineHandle h) { return mPipelines.Get(h); }

id<MTLBuffer> MetalRhiDevice::ResolveBoundBuffer(const BoundResource& br) const {
    if (!br.bufferHandle.IsValid()) return nil;
    const auto* b = GetBuffer(br.bufferHandle);
    return b ? b->buffer : nil;
}

id<MTLResource> MetalRhiDevice::ResolveBoundResource(const BoundResource& br) const {
    if (br.type == BindingType::UniformBuffer ||
        br.type == BindingType::UniformBufferDynamic ||
        br.type == BindingType::StorageBuffer) {
        return ResolveBoundBuffer(br);
    }
    if (br.textureViewHandle.IsValid()) {
        const auto* v = GetTextureView(br.textureViewHandle);
        return v ? v->view : nil;
    }
    if (br.textureHandle.IsValid()) {
        const auto* t = GetTexture(br.textureHandle);
        if (!t) return nil;
        return (br.type == BindingType::StorageTexture)
                   ? t->texture
                   : (t->defaultView ? t->defaultView : t->texture);
    }
    return nil;
}

void MetalRhiDevice::ProbeCapabilities() {
    mCaps = HardwareCapabilities{};
    mCaps.backend = BackendType::Metal;
    mCaps.deviceName = mDevice.name ? std::string([mDevice.name UTF8String]) : "Apple Metal GPU";
    mCaps.vendorName = "Apple";
    mCaps.vendorId = 0x106Bu;
    mCaps.apiVersion = (2u << 22u) | (4u << 12u); // Metal 2.4

    bool isAppleFamily = false;
    if (@available(iOS 13.0, macOS 10.15, *)) {
        isAppleFamily = [mDevice supportsFamily:MTLGPUFamilyApple4];
    }
    mCaps.isMobileTileBased = isAppleFamily;
    mCaps.supportsFloat16 = true;
    mCaps.supportsInt8 = true;
    mCaps.supportsStorage16Bit = true;
    mCaps.supportsStorage8Bit = true;
    mCaps.supportsSubgroupArithmetic = true;
    mCaps.supportsSubgroupShuffle = true;
    mCaps.supportsExternalMemoryHost = true; // Native IOSurface zero-copy MTLBuffer
    mCaps.supportsStorageImageExtendedFormats = true;
#if TARGET_OS_IPHONE
    mCaps.supportsAstcLdr = true;
    mCaps.supportsEtc2 = true;
    mCaps.supportsBc = false;
#else
    mCaps.supportsAstcLdr = isAppleFamily;
    mCaps.supportsEtc2 = isAppleFamily;
    mCaps.supportsBc = true;
#endif
    mCaps.subgroupSize = 32;
    mCaps.maxComputeSharedMemorySize = static_cast<uint32_t>(mDevice.maxThreadgroupMemoryLength);
    mCaps.maxComputeWorkGroupInvocations = static_cast<uint32_t>(mDevice.maxThreadsPerThreadgroup.width);
    mCaps.minUniformBufferOffsetAlignment = 256u;
    mCaps.maxStorageBufferRange = static_cast<uint64_t>(mDevice.maxBufferLength);
    mCaps.timestampPeriodNs = 1.0f;

    // Runtime MetalFX capability check (iOS 16+ / macOS 13+ without hard-linking MetalFX)
    mCaps.supportsMetalFX = (NSClassFromString(@"MTLFXSpatialScalerDescriptor") != nil);

    mSupportsBlitCounterSampling = false;
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (FindTimestampCounterSet(mDevice) != nil) {
            // Apple Silicon TBDR GPUs advertise timestamp counters for stage boundaries but return NO
            // for MTLCounterSamplingPointAtBlitBoundary; gate blit-encoder sampling strictly on support.
            mSupportsBlitCounterSampling = [mDevice supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];
            mCaps.supportsTimestampQueries = mSupportsBlitCounterSampling;
        }
    }

    mCaps.LogSummary();
}

bool MetalRhiDevice::Initialize(const DeviceInitParams& params) {
    mHeadless = params.headless;
    mVsync = params.vsync;
    mOutputExtent = {std::max(1u, params.width), std::max(1u, params.height)};

    mDevice = MTLCreateSystemDefaultDevice();
    if (!mDevice) {
        MNR_LOG_ERROR("MetalRhiDevice: MTLCreateSystemDefaultDevice() returned nil!");
        return false;
    }
    if (mDevice.argumentBuffersSupport < MTLArgumentBuffersTier2) {
        MNR_LOG_ERROR("MetalRhiDevice: GPU lacks required Metal Tier-2 Argument Buffers!");
        return false;
    }

    mQueue = [mDevice newCommandQueue];
    if (!mQueue) {
        MNR_LOG_ERROR("MetalRhiDevice: failed to create MTLCommandQueue!");
        return false;
    }

    ProbeCapabilities();

    mInFlightSem = dispatch_semaphore_create(kMaxFramesInFlight);

    // Per-frame transient ring buffers for dynamic-UBO argument buffer patching
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mDynamicArgRing[i] = [mDevice newBufferWithLength:kDynamicArgRingBytes
                                                  options:MTLResourceStorageModeShared];
        if (!mDynamicArgRing[i]) {
            MNR_LOG_ERROR("MetalRhiDevice: failed to allocate dynamic argument ring buffer!");
            Shutdown();
            return false;
        }
        mDynamicArgCursor[i] = 0;
    }

    // Optional GPU counter sample buffers for per-pass timestamps (only when blit-boundary sampling is supported)
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (mSupportsBlitCounterSampling) {
            if (id<MTLCounterSet> tsSet = FindTimestampCounterSet(mDevice)) {
                MTLCounterSampleBufferDescriptor* csbDesc = [[MTLCounterSampleBufferDescriptor alloc] init];
                csbDesc.counterSet = tsSet;
                csbDesc.storageMode = MTLStorageModeShared;
                csbDesc.sampleCount = kMaxTimestampScopes * 2u;
                for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
                    NSError* err = nil;
                    mTimestampBufs[i] = [mDevice newCounterSampleBufferWithDescriptor:csbDesc error:&err];
                    if (err) mTimestampBufs[i] = nil;
                }
            }
        }
    }

    // Configure CAMetalLayer swapchain or headless offscreen backbuffer
    if (!mHeadless) {
        mMetalLayer = (__bridge CAMetalLayer*)params.nativeWindowHandle;
        if (!mMetalLayer) {
            MNR_LOG_ERROR("MetalRhiDevice: nativeWindowHandle (CAMetalLayer*) is null in windowed mode!");
            Shutdown();
            return false;
        }
        mMetalLayer.device = mDevice;
        mMetalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        mMetalLayer.framebufferOnly = YES;
        mMetalLayer.drawableSize = CGSizeMake(mOutputExtent.width, mOutputExtent.height);
        mOutputFormat = Format::B8G8R8A8_Unorm;

        // Allocate proxy TextureSlot updated each BeginFrame with nextDrawable.texture
        TextureSlot proxy{};
        proxy.desc = {mOutputExtent.width, mOutputExtent.height, 1, 1, TextureType::Tex2D,
                      mOutputFormat, TextureUsage::ColorAttachment, "MetalSwapchainDrawable"};
        proxy.ownedByDrawable = true;
        mDrawableProxyTex = mTextures.Allocate(std::move(proxy), "MetalSwapchainDrawable");
    } else {
        mOutputFormat = Format::R8G8B8A8_Unorm;
        mHeadlessBackbuffer = CreateTexture({
            mOutputExtent.width, mOutputExtent.height, 1, 1, TextureType::Tex2D, mOutputFormat,
            TextureUsage::ColorAttachment | TextureUsage::TransferSrc | TextureUsage::Sampled,
            "MetalHeadlessBackbuffer"
        });
        if (!mHeadlessBackbuffer.IsValid()) {
            MNR_LOG_ERROR("MetalRhiDevice: failed to create headless backbuffer!");
            Shutdown();
            return false;
        }
    }

    // Internal blit samplers
    MTLSamplerDescriptor* linSd = [[MTLSamplerDescriptor alloc] init];
    linSd.minFilter = MTLSamplerMinMagFilterLinear;
    linSd.magFilter = MTLSamplerMinMagFilterLinear;
    linSd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    linSd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    mBlitLinearSampler = [mDevice newSamplerStateWithDescriptor:linSd];

    MTLSamplerDescriptor* nearSd = [[MTLSamplerDescriptor alloc] init];
    nearSd.minFilter = MTLSamplerMinMagFilterNearest;
    nearSd.magFilter = MTLSamplerMinMagFilterNearest;
    nearSd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    nearSd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    mBlitNearestSampler = [mDevice newSamplerStateWithDescriptor:nearSd];

    MNR_LOG_INFO("MetalRhiDevice initialized (%ux%u, headless=%d, Tier-2 Argument Buffers, MetalFX=%d)",
                 mOutputExtent.width, mOutputExtent.height, mHeadless ? 1 : 0, mCaps.supportsMetalFX ? 1 : 0);
    return true;
}

void MetalRhiDevice::ClearDrawableProxy() {
    if (auto* t = GetTexture(mDrawableProxyTex)) {
        t->texture = nil;
        t->defaultView = nil;
    }
}

void MetalRhiDevice::Shutdown() {
    if (mActiveFrameCmdBuf || mFrameSemaphoreAcquired) {
        AbortFrame(mCurrentFrame);
    }
    ClearDrawableProxy();
    WaitIdle();
    if (mInFlightSem) {
        // Wait for all in-flight command buffer completion handlers to signal, then restore initial count
        // before releasing the semaphore (prevents libdispatch EXC_BAD_INSTRUCTION on dealloc).
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            dispatch_semaphore_wait(mInFlightSem, DISPATCH_TIME_FOREVER);
        }
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            dispatch_semaphore_signal(mInFlightSem);
        }
        mInFlightSem = nil;
    }
    ShutdownImGuiBackend();

    mPipelines.Clear();
    mBindGroups.Clear();
    mBindGroupLayouts.Clear();
    mSamplers.Clear();
    mTextureViews.Clear();
    mTextures.Clear();
    mBuffers.Clear();

    mBlitPipelines.clear();
    mShaderLibraries.clear();
    mBlitLibrary = nil;
    mBlitLinearSampler = nil;
    mBlitNearestSampler = nil;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        mDynamicArgRing[i] = nil;
        mTimestampBufs[i] = nil;
    }
    mCurrentDrawable = nil;
    mActiveFrameCmdBuf = nil;
    mQueue = nil;
    mDevice = nil;
    mMetalLayer = nil;
}

void MetalRhiDevice::WaitIdle() {
    if (!mQueue) return;
    id<MTLCommandBuffer> barrier = [mQueue commandBuffer];
    [barrier commit];
    [barrier waitUntilCompleted];
}

FrameStatus MetalRhiDevice::ResizeSwapchain(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return FrameStatus::Retry;
    WaitIdle();
    mOutputExtent = {width, height};
    if (!mHeadless) {
        if (!mMetalLayer) return FrameStatus::SurfaceLost;
        mMetalLayer.drawableSize = CGSizeMake(width, height);
        if (auto* t = GetTexture(mDrawableProxyTex)) {
            t->desc.width = width;
            t->desc.height = height;
        }
    } else {
        DestroyTexture(mHeadlessBackbuffer);
        mHeadlessBackbuffer = CreateTexture({
            width, height, 1, 1, TextureType::Tex2D, mOutputFormat,
            TextureUsage::ColorAttachment | TextureUsage::TransferSrc | TextureUsage::Sampled,
            "MetalHeadlessBackbuffer"
        });
        if (!mHeadlessBackbuffer.IsValid()) return FrameStatus::Fatal;
    }
    return FrameStatus::Ready;
}

void MetalRhiDevice::ResolveFrameTimestamps(uint32_t frameIndex) {
    const uint32_t fi = frameIndex % kMaxFramesInFlight;
    if (!mSupportsBlitCounterSampling) {
        mTotalGpuMs = GetLastFrameGpuMs();
        return;
    }
    if (@available(iOS 14.0, macOS 11.0, *)) {
        id<MTLCounterSampleBuffer> buf = mTimestampBufs[fi];
        const auto& scopes = mFrameScopes[fi];
        if (!buf || scopes.empty()) return;

        NSData* data = [buf resolveCounterRange:NSMakeRange(0, scopes.size() * 2u)];
        if (!data || data.length < scopes.size() * 2u * sizeof(MTLCounterResultTimestamp)) return;
        const auto* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);

        std::lock_guard<std::mutex> lk(mTimingMutex);
        mLastTimings.clear();
        float total = 0.0f;
        for (const auto& s : scopes) {
            const uint64_t t0 = ts[s.startIdx].timestamp;
            const uint64_t t1 = ts[s.endIdx].timestamp;
            float ms = 0.0f;
            if (t0 != MTLCounterErrorValue && t1 != MTLCounterErrorValue && t1 > t0) {
                ms = static_cast<float>(t1 - t0) * 1e-6f; // Apple Metal counter timestamps are in nanoseconds
            }
            float& avg = mSmoothedTimings[s.name];
            avg = (avg <= 0.0f) ? ms : (avg * 0.9f + ms * 0.1f);
            mLastTimings.push_back({s.name, ms, avg});
            total += ms;
        }
        mTotalGpuMs = total;
    }
}

FrameStatus MetalRhiDevice::BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                                       TextureHandle& outBackbufferTex, ICommandList*& outCmd) {
    outBackbufferTex = {};
    outCmd = nullptr;
    if (!mQueue || !mInFlightSem) return FrameStatus::Fatal;

    // Bounded wait on main-thread CADisplayLink avoids freezing iOS touch & lifecycle events under GPU backlog
    const dispatch_time_t waitTimeout = mHeadless
                                            ? DISPATCH_TIME_FOREVER
                                            : dispatch_time(DISPATCH_TIME_NOW, 16ll * NSEC_PER_MSEC);
    if (dispatch_semaphore_wait(mInFlightSem, waitTimeout) != 0) {
        return FrameStatus::Retry;
    }
    mFrameSemaphoreAcquired = true;

    const uint32_t fi = mCurrentFrame;
    mDynamicArgCursor[fi] = 0;
    mPendingFrameGpuMs = 0.0f;
    ResolveFrameTimestamps(fi);

    if (!mHeadless) {
        if (!mMetalLayer) {
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
            return FrameStatus::SurfaceLost;
        }
        mCurrentDrawable = [mMetalLayer nextDrawable];
        if (!mCurrentDrawable || !mCurrentDrawable.texture) {
            ClearDrawableProxy();
            mCurrentDrawable = nil;
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
            return FrameStatus::Retry;
        }
        if (auto* t = GetTexture(mDrawableProxyTex)) {
            t->texture = mCurrentDrawable.texture;
            t->defaultView = mCurrentDrawable.texture;
            t->desc.width = static_cast<uint32_t>(mCurrentDrawable.texture.width);
            t->desc.height = static_cast<uint32_t>(mCurrentDrawable.texture.height);
        }
        outBackbufferTex = mDrawableProxyTex;
    } else {
        if (!mHeadlessBackbuffer.IsValid()) {
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
            return FrameStatus::Fatal;
        }
        outBackbufferTex = mHeadlessBackbuffer;
    }

    mActiveFrameCmdBuf = [mQueue commandBuffer];
    if (!mActiveFrameCmdBuf) {
        MNR_LOG_ERROR("MetalRhiDevice::BeginFrame: [mQueue commandBuffer] returned nil!");
        ClearDrawableProxy();
        mCurrentDrawable = nil;
        mFrameSemaphoreAcquired = false;
        dispatch_semaphore_signal(mInFlightSem);
        return FrameStatus::Retry;
    }
    mFrameCmdList->Reset(mActiveFrameCmdBuf, fi);

    outFrameIndex = fi;
    outBackbufferIndex = fi;
    outCmd = mFrameCmdList.get();
    return FrameStatus::Ready;
}

bool MetalRhiDevice::FlushAndRestartCommandList(ICommandList* cmd) {
    if (!cmd || !mActiveFrameCmdBuf || !mQueue) return false;
    mFrameCmdList->EndActiveEncoder();
    [mActiveFrameCmdBuf commit];
    [mActiveFrameCmdBuf waitUntilCompleted];
    const bool ok = CheckCommandBufferCompleted(mActiveFrameCmdBuf, "FlushAndRestartCommandList");
    if (ok) {
        const CFTimeInterval dt = mActiveFrameCmdBuf.GPUEndTime - mActiveFrameCmdBuf.GPUStartTime;
        if (dt > 0.0 && dt < 10.0) {
            mPendingFrameGpuMs += static_cast<float>(dt * 1000.0);
        }
    }
    mDynamicArgCursor[mCurrentFrame] = 0;
    mActiveFrameCmdBuf = [mQueue commandBuffer];
    if (!mActiveFrameCmdBuf) {
        MNR_LOG_ERROR("MetalRhiDevice::FlushAndRestartCommandList: failed to allocate continuation command buffer!");
        mFrameCmdList->Reset(nil, mCurrentFrame);
        ClearDrawableProxy();
        mCurrentDrawable = nil;
        if (mFrameSemaphoreAcquired && mInFlightSem) {
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
        }
        return false;
    }
    mFrameCmdList->Reset(mActiveFrameCmdBuf, mCurrentFrame);
    return ok;
}

void MetalRhiDevice::AbortFrame(uint32_t frameIndex) {
    if (mFrameCmdList) {
        mFrameCmdList->Reset(nil, frameIndex % kMaxFramesInFlight);
    }
    ClearDrawableProxy();
    mCurrentDrawable = nil;
    mActiveFrameCmdBuf = nil;
    mPendingFrameGpuMs = 0.0f;
    if (mFrameSemaphoreAcquired && mInFlightSem) {
        mFrameSemaphoreAcquired = false;
        dispatch_semaphore_signal(mInFlightSem);
    }
}

FrameStatus MetalRhiDevice::EndFrameAndPresent(uint32_t /*frameIndex*/, uint32_t /*backbufferIndex*/) {
    if (!mActiveFrameCmdBuf) {
        AbortFrame(mCurrentFrame);
        return FrameStatus::Fatal;
    }
    mFrameCmdList->EndActiveEncoder();

    if (!mHeadless && mCurrentDrawable) {
        [mActiveFrameCmdBuf presentDrawable:mCurrentDrawable];
    }

    dispatch_semaphore_t sem = mInFlightSem;
    mFrameSemaphoreAcquired = false; // Ownership transferred to command buffer completedHandler
    std::shared_ptr<std::atomic<float>> frameGpuMs = mLastFrameGpuMs;
    const float priorMs = mPendingFrameGpuMs;
    mPendingFrameGpuMs = 0.0f;
    [mActiveFrameCmdBuf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if (cb.status == MTLCommandBufferStatusCompleted && cb.error == nil) {
            const CFTimeInterval dt = cb.GPUEndTime - cb.GPUStartTime;
            const float partMs = (dt > 0.0 && dt < 10.0) ? static_cast<float>(dt * 1000.0) : 0.0f;
            const float totalMs = priorMs + partMs;
            if (totalMs > 0.0f && frameGpuMs) {
                frameGpuMs->store(totalMs, std::memory_order_relaxed);
            }
        } else {
            NSError* err = cb.error;
            MNR_LOG_ERROR("MetalRhiDevice::EndFrameAndPresent: command buffer error (status=%lu, error=%s)",
                          static_cast<unsigned long>(cb.status),
                          err ? [[err localizedDescription] UTF8String] : "none");
        }
        if (sem) dispatch_semaphore_signal(sem);
    }];

    id<MTLCommandBuffer> submitted = mActiveFrameCmdBuf;
    [submitted commit];
    FrameStatus status = FrameStatus::Ready;
    if (mHeadless) {
        [submitted waitUntilCompleted];
        if (!CheckCommandBufferCompleted(submitted, "EndFrameAndPresent(headless)")) {
            status = FrameStatus::DeviceLost;
        } else {
            ResolveFrameTimestamps(mCurrentFrame);
        }
    }

    mFrameCmdList->Reset(nil, mCurrentFrame);
    ClearDrawableProxy();
    mCurrentDrawable = nil;
    mActiveFrameCmdBuf = nil;
    mCurrentFrame = (mCurrentFrame + 1u) % kMaxFramesInFlight;
    return status;
}

bool MetalRhiDevice::ImmediateSubmit(const std::function<void(ICommandList&)>& fn) {
    if (!mQueue) return false;
    id<MTLCommandBuffer> cb = [mQueue commandBuffer];
    if (!cb) {
        MNR_LOG_ERROR("MetalRhiDevice::ImmediateSubmit: [mQueue commandBuffer] returned nil!");
        return false;
    }
    MetalCommandList tmp(*this);
    tmp.Reset(cb, mCurrentFrame);
    fn(tmp);
    tmp.EndActiveEncoder();
    [cb commit];
    [cb waitUntilCompleted];
    return CheckCommandBufferCompleted(cb, "ImmediateSubmit");
}

ImmediateSubmitResult MetalRhiDevice::ImmediateSubmitWithTimestamps(
    uint32_t markerCount,
    const std::function<void(ICommandList&, const std::function<void(uint32_t)>& writeTimestamp)>& fn,
    std::vector<double>& outMarkerMsFromZero) {
    ImmediateSubmitResult res{};
    outMarkerMsFromZero.clear();
    if (!mQueue) return res;

    id<MTLCounterSampleBuffer> sampleBuf = nil;
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (mSupportsBlitCounterSampling && markerCount >= 2) {
            if (id<MTLCounterSet> tsSet = FindTimestampCounterSet(mDevice)) {
                MTLCounterSampleBufferDescriptor* d = [[MTLCounterSampleBufferDescriptor alloc] init];
                d.counterSet = tsSet;
                d.storageMode = MTLStorageModeShared;
                d.sampleCount = markerCount;
                NSError* err = nil;
                sampleBuf = [mDevice newCounterSampleBufferWithDescriptor:d error:&err];
                if (err) sampleBuf = nil;
            }
        }
    }

    id<MTLCommandBuffer> cb = [mQueue commandBuffer];
    if (!cb) {
        MNR_LOG_ERROR("MetalRhiDevice::ImmediateSubmitWithTimestamps: [mQueue commandBuffer] returned nil!");
        return res;
    }
    MetalCommandList tmp(*this);
    tmp.Reset(cb, mCurrentFrame);
    auto writeTs = [&](uint32_t idx) {
        if (@available(iOS 14.0, macOS 11.0, *)) {
            if (sampleBuf && idx < markerCount) {
                tmp.EndActiveEncoder();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit sampleCountersInBuffer:sampleBuf atSampleIndex:idx withBarrier:YES];
                [blit endEncoding];
            }
        }
    };
    fn(tmp, writeTs);
    tmp.EndActiveEncoder();
    [cb commit];
    [cb waitUntilCompleted];

    res.executedOk = CheckCommandBufferCompleted(cb, "ImmediateSubmitWithTimestamps");
    if (!res.executedOk) {
        return res;
    }

    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (sampleBuf) {
            NSData* data = [sampleBuf resolveCounterRange:NSMakeRange(0, markerCount)];
            if (data && data.length >= markerCount * sizeof(MTLCounterResultTimestamp)) {
                const auto* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
                const uint64_t t0 = ts[0].timestamp;
                if (t0 != MTLCounterErrorValue) {
                    outMarkerMsFromZero.resize(markerCount, 0.0);
                    for (uint32_t i = 0; i < markerCount; ++i) {
                        outMarkerMsFromZero[i] = (ts[i].timestamp != MTLCounterErrorValue && ts[i].timestamp >= t0)
                            ? static_cast<double>(ts[i].timestamp - t0) * 1e-6
                            : 0.0;
                    }
                    res.timestampsValid = true;
                }
            }
        }
    }
    return res;
}

id<MTLBuffer> MetalRhiDevice::AllocDynamicArgSlice(uint32_t frameIdx, uint64_t bytes, uint64_t& outOffset) {
    const uint32_t fi = frameIdx % kMaxFramesInFlight;
    const uint64_t aligned = AlignUp(bytes, 256ull);
    if (mDynamicArgCursor[fi] + aligned > kDynamicArgRingBytes) {
        // Overflow fallback: dedicated shared buffer (ARC-retained by command buffer)
        outOffset = 0;
        return [mDevice newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    }
    outOffset = mDynamicArgCursor[fi];
    mDynamicArgCursor[fi] += aligned;
    return mDynamicArgRing[fi];
}

// ============================================================================
// Buffers & Zero-Copy IOSurface Shared Buffers (Apple CoreML ANE)
// ============================================================================

BufferHandle MetalRhiDevice::CreateBuffer(const BufferDesc& desc) {
    const uint64_t sz = std::max<uint64_t>(desc.size, 16ull);
    MTLResourceOptions opts = (desc.memory == MemoryUsage::GpuOnly)
                                  ? MTLResourceStorageModePrivate
                                  : MTLResourceStorageModeShared;
    id<MTLBuffer> buf = [mDevice newBufferWithLength:sz options:opts];
    if (!buf) return {};
    if (desc.debugName) buf.label = [NSString stringWithUTF8String:desc.debugName];

    BufferSlot slot{};
    slot.buffer = buf;
    slot.size = sz;
    slot.usage = desc.usage;
    slot.memory = desc.memory;
    slot.mapped = (desc.memory != MemoryUsage::GpuOnly) ? [buf contents] : nullptr;
    return mBuffers.Allocate(std::move(slot), desc.debugName);
}

BufferHandle MetalRhiDevice::CreateBufferWithData(const void* data, uint64_t size,
                                                  BufferUsage usage, const char* debugName) {
    if (!data || size == 0) return {};
    BufferHandle dst = CreateBuffer({size, usage | BufferUsage::TransferDst, MemoryUsage::GpuOnly, false, debugName});
    if (!dst.IsValid()) return {};
    auto* b = GetBuffer(dst);
    id<MTLBuffer> stage = [mDevice newBufferWithBytes:data length:size options:MTLResourceStorageModeShared];
    if (!b || !b->buffer || !stage) {
        DestroyBuffer(dst);
        return {};
    }
    const bool ok = ImmediateSubmit([&](ICommandList& cmd) {
        auto& mc = static_cast<MetalCommandList&>(cmd);
        mc.EndActiveEncoder();
        id<MTLBlitCommandEncoder> blit = [mc.GetCmdBuf() blitCommandEncoder];
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:b->buffer destinationOffset:0 size:size];
        [blit endEncoding];
    });
    if (!ok) {
        DestroyBuffer(dst);
        return {};
    }
    return dst;
}

void MetalRhiDevice::UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset) {
    auto* b = GetBuffer(buf);
    if (!b || !b->buffer || !data || size == 0 || offset + size > b->size) return;
    if (b->mapped) {
        std::memcpy(static_cast<uint8_t*>(b->mapped) + offset, data, static_cast<size_t>(size));
    } else {
        id<MTLBuffer> stage = [mDevice newBufferWithBytes:data length:size options:MTLResourceStorageModeShared];
        if (!stage) return;
        ImmediateSubmit([&](ICommandList& cmd) {
            auto& mc = static_cast<MetalCommandList&>(cmd);
            mc.EndActiveEncoder();
            id<MTLBlitCommandEncoder> blit = [mc.GetCmdBuf() blitCommandEncoder];
            [blit copyFromBuffer:stage sourceOffset:0 toBuffer:b->buffer destinationOffset:offset size:size];
            [blit endEncoding];
        });
    }
}

void* MetalRhiDevice::GetBufferMappedPtr(BufferHandle buf) const {
    const auto* b = GetBuffer(buf);
    return b ? b->mapped : nullptr;
}

uint64_t MetalRhiDevice::GetBufferSize(BufferHandle buf) const {
    const auto* b = GetBuffer(buf);
    return b ? b->size : 0;
}

void MetalRhiDevice::FlushMappedBuffer(BufferHandle /*buf*/, uint64_t /*offset*/, uint64_t /*size*/) {
    // Apple Silicon MTLResourceStorageModeShared is hardware cache-coherent between CPU & GPU
}

void MetalRhiDevice::InvalidateMappedBuffer(BufferHandle /*buf*/, uint64_t /*offset*/, uint64_t /*size*/) {
    // Apple Silicon MTLResourceStorageModeShared is hardware cache-coherent
}

void MetalRhiDevice::DestroyBuffer(BufferHandle& buf) {
    mBuffers.Release(buf);
    buf = {};
}

bool MetalRhiDevice::CreateExternalSharedBuffer(uint64_t byteSize, BufferUsage usage,
                                                ExternalSharedBufferInfo& outInfo,
                                                const char* debugName) {
    outInfo = {};
    if (byteSize == 0) return false;

    // 16 KB page alignment matching Apple Silicon VM pages + 4096 B linear stride (compatible with CoreML IOSurface)
    constexpr uint64_t kRowBytes = 4096ull;
    constexpr uint64_t kAlign = 16384ull;
    const uint64_t alignedBytes = AlignUp(byteSize, kAlign);
    if (alignedBytes > 0x7FFFFFFFull) return false;

    const int64_t rowWidth = static_cast<int64_t>(kRowBytes);
    const int64_t rowHeight = static_cast<int64_t>(alignedBytes / kRowBytes);
    const int64_t allocSize = static_cast<int64_t>(alignedBytes);
    const int64_t bpe = 1;

    NSDictionary* props = @{
        (__bridge id)kIOSurfaceWidth           : @(rowWidth),
        (__bridge id)kIOSurfaceHeight          : @(rowHeight),
        (__bridge id)kIOSurfaceBytesPerElement : @(bpe),
        (__bridge id)kIOSurfaceBytesPerRow     : @(rowWidth),
        (__bridge id)kIOSurfaceAllocSize       : @(allocSize),
    };
    IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!surface) return false;

    if (IOSurfaceLock(surface, 0, nullptr) != KERN_SUCCESS) {
        CFRelease(surface);
        return false;
    }
    void* basePtr = IOSurfaceGetBaseAddress(surface);
    if (!basePtr || IOSurfaceGetAllocSize(surface) < alignedBytes) {
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        return false;
    }
    std::memset(basePtr, 0, static_cast<size_t>(alignedBytes));

    // Zero-copy wrap of IOSurface backing pages directly into a native Metal MTLBuffer!
    // Retain surface for the MTLBuffer deallocator so IOSurface backing stays locked & alive until
    // all in-flight GPU command buffers referencing mtlBuf have finished executing.
    CFRetain(surface);
    id<MTLBuffer> mtlBuf = [mDevice newBufferWithBytesNoCopy:basePtr
                                                      length:alignedBytes
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:^(void* /*ptr*/, NSUInteger /*len*/) {
                                                     IOSurfaceUnlock(surface, 0, nullptr);
                                                     CFRelease(surface);
                                                 }];
    if (!mtlBuf) {
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface); // Release deallocator's reference
        CFRelease(surface); // Release creator's reference
        return false;
    }
    if (debugName) mtlBuf.label = [NSString stringWithUTF8String:debugName];

    BufferSlot slot{};
    slot.buffer = mtlBuf;
    slot.size = alignedBytes;
    slot.usage = usage;
    slot.memory = MemoryUsage::CpuToGpu;
    slot.mapped = basePtr;

    outInfo.buffer = mBuffers.Allocate(std::move(slot), debugName);
    outInfo.nativeHandle = surface;
    outInfo.mappedPtr = basePtr;
    outInfo.size = alignedBytes;
    outInfo.usesForeignQueue = false;
    return true;
}

void MetalRhiDevice::DestroyExternalSharedBuffer(ExternalSharedBufferInfo& info) {
    DestroyBuffer(info.buffer);
    if (info.nativeHandle) {
        // Release only the caller's handle ref; mtlBuf's deallocator unlocks + releases its ref once GPU work ends.
        CFRelease(static_cast<IOSurfaceRef>(info.nativeHandle));
    }
    info = {};
}

// ============================================================================
// Textures, Views & Uploads
// ============================================================================

TextureHandle MetalRhiDevice::CreateTexture(const TextureDesc& desc) {
    const MTLPixelFormat reqFmt = ToMtlPixelFormat(desc.format);
    if (reqFmt == MTLPixelFormatInvalid) return {};

    const bool isSrgbStorageAlias =
        HasFlag(desc.usage, TextureUsage::MutableFormat) &&
        HasFlag(desc.usage, TextureUsage::Storage) &&
        (desc.format == Format::R8G8B8A8_Srgb || desc.format == Format::B8G8R8A8_Srgb);

    MTLPixelFormat backingFmt = reqFmt;
    if (isSrgbStorageAlias) {
        backingFmt = (desc.format == Format::R8G8B8A8_Srgb) ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatBGRA8Unorm;
    }

    MTLTextureDescriptor* td = [[MTLTextureDescriptor alloc] init];
    td.textureType = ToMtlTextureType(desc.type);
    td.pixelFormat = backingFmt;
    td.width = std::max(1u, desc.width);
    td.height = std::max(1u, desc.height);
    td.mipmapLevelCount = std::max(1u, desc.mipLevels);
    td.arrayLength = (desc.type == TextureType::Tex2DArray) ? std::max(1u, desc.arrayLayers) : 1u;
    td.storageMode = MTLStorageModePrivate;

    MTLTextureUsage u = 0;
    if (HasFlag(desc.usage, TextureUsage::Sampled))         u |= MTLTextureUsageShaderRead;
    if (HasFlag(desc.usage, TextureUsage::Storage))         u |= MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    if (HasFlag(desc.usage, TextureUsage::ColorAttachment)) u |= MTLTextureUsageRenderTarget;
    if (HasFlag(desc.usage, TextureUsage::DepthStencil))    u |= MTLTextureUsageRenderTarget;
    // Allow ClearColorTexture() & scaled BlitTexture() render-pass writes on non-compressed TransferDst color targets
    if (HasFlag(desc.usage, TextureUsage::TransferDst) &&
        !IsCompressedFormat(desc.format) && !IsDepthFormat(desc.format)) {
        u |= MTLTextureUsageRenderTarget;
    }
    if (HasFlag(desc.usage, TextureUsage::MutableFormat) || desc.type == TextureType::TexCube) {
        u |= MTLTextureUsagePixelFormatView;
    }
    td.usage = u;

    id<MTLTexture> tex = [mDevice newTextureWithDescriptor:td];
    if (!tex) return {};
    if (desc.debugName) tex.label = [NSString stringWithUTF8String:desc.debugName];

    id<MTLTexture> defaultView = tex;
    if (isSrgbStorageAlias) {
        defaultView = [tex newTextureViewWithPixelFormat:reqFmt];
    }

    TextureSlot slot{};
    slot.texture = tex;
    slot.defaultView = defaultView;
    slot.desc = desc;
    slot.desc.mipLevels = static_cast<uint32_t>(td.mipmapLevelCount);
    slot.desc.arrayLayers = (desc.type == TextureType::TexCube) ? 6u : static_cast<uint32_t>(td.arrayLength);
    slot.state = ResourceState::Undefined;
    return mTextures.Allocate(std::move(slot), desc.debugName);
}

TextureViewHandle MetalRhiDevice::CreateTextureView(const TextureViewDesc& desc) {
    auto* parent = GetTexture(desc.texture);
    if (!parent || !parent->texture) return {};

    const MTLPixelFormat fmt = (desc.format == Format::Undefined)
                                   ? parent->texture.pixelFormat
                                   : ToMtlPixelFormat(desc.format);
    if (fmt == MTLPixelFormatInvalid) return {};
    const MTLTextureType mtlType = ToMtlTextureType(desc.viewType);
    const NSUInteger levelCount = std::max(1u, desc.levelCount);
    const NSUInteger layerCount = std::max(1u, desc.layerCount);

    id<MTLTexture> view = [parent->texture newTextureViewWithPixelFormat:fmt
                                                             textureType:mtlType
                                                                  levels:NSMakeRange(desc.baseMipLevel, levelCount)
                                                                  slices:NSMakeRange(desc.baseArrayLayer, layerCount)];
    if (!view) return {};
    if (desc.debugName) view.label = [NSString stringWithUTF8String:desc.debugName];

    TextureViewSlot slot{};
    slot.view = view;
    slot.parentTex = desc.texture;
    slot.desc = desc;
    return mTextureViews.Allocate(std::move(slot), desc.debugName);
}

void MetalRhiDevice::DestroyTextureView(TextureViewHandle& view) {
    mTextureViews.Release(view);
    view = {};
}

void MetalRhiDevice::DestroyTexture(TextureHandle& tex) {
    if (auto* t = GetTexture(tex)) {
        if (t->ownedByDrawable) {
            t->defaultView = nil;
            t->texture = nil;
        }
    }
    mTextures.Release(tex);
    tex = {};
}

TextureDesc MetalRhiDevice::GetTextureDesc(TextureHandle tex) const {
    const auto* t = GetTexture(tex);
    return t ? t->desc : TextureDesc{};
}

ResourceState MetalRhiDevice::GetTextureState(TextureHandle tex) const {
    const auto* t = GetTexture(tex);
    return t ? t->state : ResourceState::Undefined;
}

TextureHandle MetalRhiDevice::CreateMipmappedRgba8Texture(const std::vector<const uint8_t*>& layerPixels,
                                                          uint32_t width, uint32_t height, TextureType type,
                                                          bool srgb, const char* debugName) {
    if (layerPixels.empty() || width == 0 || height == 0) return {};
    const uint32_t layers = static_cast<uint32_t>(layerPixels.size());
    const uint32_t mips = static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(width, height))))) + 1u;
    TextureHandle tex = CreateTexture({
        width, height, mips, layers, type,
        srgb ? Format::R8G8B8A8_Srgb : Format::R8G8B8A8_Unorm,
        TextureUsage::Sampled | TextureUsage::TransferSrc | TextureUsage::TransferDst, debugName
    });
    if (!tex.IsValid()) return {};

    const uint64_t layerBytes = static_cast<uint64_t>(width) * height * 4ull;
    BufferHandle stage = CreateBuffer({layerBytes * layers, BufferUsage::TransferSrc, MemoryUsage::CpuToGpu, true, "TexRgba8Stage"});
    if (!stage.IsValid() || !GetBufferMappedPtr(stage)) {
        DestroyBuffer(stage);
        DestroyTexture(tex);
        return {};
    }
    for (uint32_t l = 0; l < layers; ++l) {
        if (layerPixels[l]) UpdateBuffer(stage, layerPixels[l], layerBytes, layerBytes * l);
    }
    const bool ok = ImmediateSubmit([&](ICommandList& cmd) {
        for (uint32_t l = 0; l < layers; ++l) {
            cmd.CopyBufferToTexture(stage, tex, width, height, 0, l, layerBytes * l);
        }
        if (mips > 1) cmd.GenerateMipmaps(tex);
    });
    DestroyBuffer(stage);
    if (!ok) {
        DestroyTexture(tex);
        return {};
    }
    return tex;
}

TextureHandle MetalRhiDevice::CreateTexture2DFromRGBA8(const uint8_t* pixels, uint32_t width, uint32_t height,
                                                       bool srgb, const char* debugName) {
    if (!pixels) return {};
    return CreateMipmappedRgba8Texture({pixels}, width, height, TextureType::Tex2D, srgb, debugName);
}

TextureHandle MetalRhiDevice::CreateTexture2DArrayFromRGBA8(const std::vector<const uint8_t*>& layerPixels,
                                                            uint32_t width, uint32_t height, bool srgb,
                                                            const char* debugName) {
    return CreateMipmappedRgba8Texture(layerPixels, width, height, TextureType::Tex2DArray, srgb, debugName);
}

TextureHandle MetalRhiDevice::CreateTexture2DArrayCompressed(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                             uint32_t width, uint32_t height, Format fmt,
                                                             const char* debugName) {
    uint64_t totalBytes = 0;
    std::string valErr;
    if (!ValidateCompressedTexture2DArrayUpload(layerMips, width, height, fmt, 16u, totalBytes, &valErr)) {
        MNR_LOG_ERROR("MetalRhiDevice::CreateTexture2DArrayCompressed('%s'): validation failed: %s",
                      debugName ? debugName : "?", valErr.c_str());
        return {};
    }
    const uint32_t layers = static_cast<uint32_t>(layerMips.size());
    const uint32_t mips = static_cast<uint32_t>(layerMips[0].size());

    TextureHandle tex = CreateTexture({
        width, height, mips, layers, TextureType::Tex2DArray, fmt,
        TextureUsage::Sampled | TextureUsage::TransferDst, debugName
    });
    if (!tex.IsValid()) return {};

    BufferHandle stage = CreateBuffer({totalBytes, BufferUsage::TransferSrc, MemoryUsage::CpuToGpu, true, "TexCompStage"});
    if (!stage.IsValid() || !GetBufferMappedPtr(stage)) {
        DestroyBuffer(stage);
        DestroyTexture(tex);
        return {};
    }
    uint64_t cursor = 0;
    struct UploadOp { uint32_t layer, mip, w, h; uint64_t off; };
    std::vector<UploadOp> ops;
    ops.reserve(static_cast<size_t>(layers) * mips);
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t m = 0; m < mips; ++m) {
            cursor = AlignUp(cursor, 16ull);
            const auto& u = layerMips[l][m];
            UpdateBuffer(stage, u.bytes, u.byteSize, cursor);
            ops.push_back({l, m, u.width, u.height, cursor});
            cursor += u.byteSize;
        }
    }
    const bool ok = ImmediateSubmit([&](ICommandList& cmd) {
        for (const auto& op : ops) {
            cmd.CopyBufferToTexture(stage, tex, op.w, op.h, op.mip, op.layer, op.off);
        }
    });
    DestroyBuffer(stage);
    if (!ok) {
        DestroyTexture(tex);
        return {};
    }
    return tex;
}

void MetalRhiDevice::UploadTexture2DRaw(TextureHandle dst, const void* bytes, uint64_t byteSize, const char* stageName) {
    auto* t = GetTexture(dst);
    if (!t || !bytes || byteSize == 0) return;
    BufferHandle stage = CreateBuffer({byteSize, BufferUsage::TransferSrc, MemoryUsage::CpuToGpu, true, stageName});
    if (!stage.IsValid() || !GetBufferMappedPtr(stage)) {
        DestroyBuffer(stage);
        return;
    }
    UpdateBuffer(stage, bytes, byteSize, 0);
    const bool ok = ImmediateSubmit([&](ICommandList& cmd) {
        cmd.CopyBufferToTexture(stage, dst, t->desc.width, t->desc.height, 0, 0, 0);
    });
    DestroyBuffer(stage);
    if (ok) {
        t->state = ResourceState::ShaderRead;
    }
}

void MetalRhiDevice::UploadTexture2DRGBA16F(TextureHandle dst, const float* rgbaFloats) {
    auto* t = GetTexture(dst);
    if (!t || !rgbaFloats) return;
    const size_t count = static_cast<size_t>(t->desc.width) * t->desc.height * 4u;
    std::vector<uint16_t> halfs(count);
    for (size_t i = 0; i < count; ++i) halfs[i] = glm::packHalf1x16(rgbaFloats[i]);
    UploadTexture2DRaw(dst, halfs.data(), count * sizeof(uint16_t), "Tex16FStage");
}

void MetalRhiDevice::UploadTexture2DRGBA8(TextureHandle dst, const uint8_t* rgbaBytes) {
    auto* t = GetTexture(dst);
    if (!t || !rgbaBytes) return;
    UploadTexture2DRaw(dst, rgbaBytes, static_cast<uint64_t>(t->desc.width) * t->desc.height * 4ull, "Tex8Stage");
}

bool MetalRhiDevice::ReadbackTextureRaw(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) {
    outBytes.clear();
    auto* t = GetTexture(tex);
    if (!t || !t->texture) return false;
    const uint32_t w = t->desc.width;
    const uint32_t h = t->desc.height;
    const uint32_t bpr = w * bytesPerPixel;
    const uint64_t total = static_cast<uint64_t>(bpr) * h;
    id<MTLBuffer> readBuf = [mDevice newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!readBuf || ![readBuf contents]) return false;

    const bool ok = ImmediateSubmit([&](ICommandList& cmd) {
        auto& mc = static_cast<MetalCommandList&>(cmd);
        mc.EndActiveEncoder();
        id<MTLBlitCommandEncoder> blit = [mc.GetCmdBuf() blitCommandEncoder];
        [blit copyFromTexture:t->texture
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(w, h, 1)
                     toBuffer:readBuf
            destinationOffset:0
       destinationBytesPerRow:bpr
     destinationBytesPerImage:total];
        [blit endEncoding];
    });
    if (!ok) return false;
    outBytes.resize(static_cast<size_t>(total));
    std::memcpy(outBytes.data(), [readBuf contents], static_cast<size_t>(total));
    return true;
}

// ============================================================================
// Samplers & Tier-2 Argument Buffer BindGroups
// ============================================================================

SamplerHandle MetalRhiDevice::CreateSampler(const SamplerDesc& desc) {
    MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = ToMtlFilter(desc.minFilter);
    sd.magFilter = ToMtlFilter(desc.magFilter);
    sd.mipFilter = ToMtlMipFilter(desc.mipFilter);
    sd.sAddressMode = ToMtlAddressMode(desc.addressU);
    sd.tAddressMode = ToMtlAddressMode(desc.addressV);
    sd.rAddressMode = ToMtlAddressMode(desc.addressW);
    sd.lodMinClamp = 0.0f;
    sd.lodMaxClamp = desc.maxLod;
    sd.maxAnisotropy = std::clamp<NSUInteger>(
        static_cast<NSUInteger>(std::lround(desc.maxAnisotropy)), 1u, 16u);
    sd.supportArgumentBuffers = YES;
    if (desc.compareEnable) {
        sd.compareFunction = ToMtlCompare(desc.compareOp);
    }
    id<MTLSamplerState> smp = [mDevice newSamplerStateWithDescriptor:sd];
    if (!smp) return {};
    return mSamplers.Allocate(SamplerSlot{smp}, desc.debugName);
}

void MetalRhiDevice::DestroySampler(SamplerHandle& sampler) {
    mSamplers.Release(sampler);
    sampler = {};
}

BindGroupLayoutHandle MetalRhiDevice::CreateBindGroupLayout(const BindGroupLayoutDesc& desc) {
    NSMutableArray<MTLArgumentDescriptor*>* args = [NSMutableArray arrayWithCapacity:desc.entries.size()];
    for (const auto& e : desc.entries) {
        MTLArgumentDescriptor* ad = [MTLArgumentDescriptor argumentDescriptor];
        ad.index = e.binding;
        ad.arrayLength = (e.count > 1u) ? e.count : 0u;
        switch (e.type) {
            case BindingType::UniformBuffer:
            case BindingType::UniformBufferDynamic:
                ad.dataType = MTLDataTypePointer;
                ad.access = MTLArgumentAccessReadOnly;
                break;
            case BindingType::StorageBuffer:
                ad.dataType = MTLDataTypePointer;
                ad.access = MTLArgumentAccessReadWrite;
                break;
            case BindingType::SampledTexture:
                ad.dataType = MTLDataTypeTexture;
                ad.textureType = ToMtlTextureType(e.textureType);
                ad.access = MTLArgumentAccessReadOnly;
                break;
            case BindingType::StorageTexture:
                ad.dataType = MTLDataTypeTexture;
                ad.textureType = ToMtlTextureType(e.textureType);
                ad.access = MTLArgumentAccessReadWrite;
                break;
            case BindingType::Sampler:
                ad.dataType = MTLDataTypeSampler;
                ad.access = MTLArgumentAccessReadOnly;
                break;
        }
        [args addObject:ad];
    }

    id<MTLArgumentEncoder> enc = (args.count > 0) ? [mDevice newArgumentEncoderWithArguments:args] : nil;
    if (args.count > 0 && !enc) return {};
    const uint64_t encLen = enc ? static_cast<uint64_t>(enc.encodedLength) : 0ull;
    if (enc && desc.debugName) enc.label = [NSString stringWithUTF8String:desc.debugName];

    std::vector<uint32_t> dynBindings;
    for (const auto& e : desc.entries) {
        if (e.type == BindingType::UniformBufferDynamic) {
            dynBindings.push_back(e.binding);
        }
    }
    std::sort(dynBindings.begin(), dynBindings.end());

    return mBindGroupLayouts.Allocate(
        BindGroupLayoutSlot{desc, enc, encLen, std::move(dynBindings)}, desc.debugName);
}

void MetalRhiDevice::DestroyBindGroupLayout(BindGroupLayoutHandle& layout) {
    mBindGroupLayouts.Release(layout);
    layout = {};
}

BindGroupHandle MetalRhiDevice::CreateBindGroup(const BindGroupDesc& desc) {
    auto* l = GetBindGroupLayout(desc.layout);
    if (!l) return {};

    id<MTLBuffer> argBuf = nil;
    if (l->encodedLength > 0) {
        argBuf = [mDevice newBufferWithLength:l->encodedLength options:MTLResourceStorageModeShared];
        if (!argBuf) return {};
    }
    if (argBuf && desc.debugName) argBuf.label = [NSString stringWithUTF8String:desc.debugName];

    BindGroupSlot slot{};
    slot.layout = desc.layout;
    slot.argBuffer = argBuf;
    BindGroupHandle handle = mBindGroups.Allocate(std::move(slot), desc.debugName);
    if (!desc.entries.empty()) {
        UpdateBindGroup(handle, desc.entries);
    }
    return handle;
}

void MetalRhiDevice::UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) {
    auto* g = GetBindGroup(group);
    if (!g || !g->argBuffer) return;
    auto* l = GetBindGroupLayout(g->layout);
    if (!l || !l->argEncoder) return;

    [l->argEncoder setArgumentBuffer:g->argBuffer offset:0];

    auto findStages = [&](uint32_t binding) -> ShaderStage {
        for (const auto& le : l->desc.entries) {
            if (le.binding == binding) return le.stages;
        }
        return ShaderStage::All;
    };

    auto upsertRes = [&](const BoundResource& br) {
        for (auto& existing : g->resources) {
            if (existing.binding == br.binding && existing.arrayElement == br.arrayElement) {
                existing = br;
                return;
            }
        }
        g->resources.push_back(br);
    };

    for (const auto& e : entries) {
        const NSUInteger slotIdx = e.binding + e.arrayElement;
        const ShaderStage st = findStages(e.binding);
        if (e.type == BindingType::UniformBuffer ||
            e.type == BindingType::UniformBufferDynamic ||
            e.type == BindingType::StorageBuffer) {
            auto* b = GetBuffer(e.buffer);
            if (!b || !b->buffer) continue;
            [l->argEncoder setBuffer:b->buffer offset:e.bufferOffset atIndex:slotIdx];
            upsertRes({e.binding, e.arrayElement, e.type, st, e.buffer, {}, {}, e.bufferOffset,
                       e.type == BindingType::StorageBuffer});
        } else if (e.type == BindingType::Sampler) {
            auto* s = GetSampler(e.sampler);
            if (!s || !s->sampler) continue;
            [l->argEncoder setSamplerState:s->sampler atIndex:slotIdx];
        } else {
            id<MTLTexture> tex = nil;
            if (e.textureView.IsValid()) {
                if (auto* v = GetTextureView(e.textureView)) tex = v->view;
            } else if (auto* t = GetTexture(e.texture)) {
                tex = (e.type == BindingType::StorageTexture)
                          ? t->texture
                          : (t->defaultView ? t->defaultView : t->texture);
            }
            if (!tex) continue;
            [l->argEncoder setTexture:tex atIndex:slotIdx];
            upsertRes({e.binding, e.arrayElement, e.type, st, {}, e.texture, e.textureView, 0,
                       e.type == BindingType::StorageTexture});
        }
    }
}

void MetalRhiDevice::DestroyBindGroup(BindGroupHandle& group) {
    mBindGroups.Release(group);
    group = {};
}

// ============================================================================
// Shader Loading (.metal / precompiled metallib) & Pipelines
// ============================================================================

id<MTLFunction> MetalRhiDevice::LoadMetalFunction(const std::string& logicalStem) {
    if (logicalStem.empty()) return nil;
    auto it = mShaderLibraries.find(logicalStem);
    id<MTLLibrary> lib = (it != mShaderLibraries.end()) ? it->second : nil;

    if (!lib) {
        std::vector<uint8_t> bytes;
        const std::string candidates[3] = {
            "shaders_msl/" + logicalStem + ".metal",
            "shaders/" + logicalStem + ".metal",
            logicalStem + ".metal"
        };
        bool found = false;
        for (const auto& c : candidates) {
            if (FileSystem::ReadBinary(c, bytes) && !bytes.empty()) {
                found = true;
                break;
            }
        }
        if (!found) {
            MNR_LOG_ERROR("MetalRhiDevice: missing MSL shader '%s.metal'", logicalStem.c_str());
            return nil;
        }
        NSString* src = [[NSString alloc] initWithBytes:bytes.data()
                                                 length:bytes.size()
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        if (@available(iOS 15.0, macOS 12.0, *)) {
            opts.languageVersion = MTLLanguageVersion2_4;
        }
        NSError* err = nil;
        lib = [mDevice newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            MNR_LOG_ERROR("MetalRhiDevice: MSL compile failed for '%s': %s",
                          logicalStem.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        mShaderLibraries[logicalStem] = lib;
    }

    // SPIRV-Cross names the entry point "main0"
    id<MTLFunction> fn = [lib newFunctionWithName:@"main0"];
    if (!fn) fn = [lib newFunctionWithName:@"main"];
    return fn;
}

id<MTLRenderPipelineState> MetalRhiDevice::GetOrCreateBlitPipeline(MTLPixelFormat dstFmt) {
    const uint32_t key = static_cast<uint32_t>(dstFmt);
    auto it = mBlitPipelines.find(key);
    if (it != mBlitPipelines.end()) return it->second;

    if (!mBlitLibrary) {
        NSError* err = nil;
        mBlitLibrary = [mDevice newLibraryWithSource:[NSString stringWithUTF8String:kMtlBlitShaderSrc]
                                             options:nil
                                               error:&err];
        if (!mBlitLibrary) return nil;
    }
    MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.vertexFunction = [mBlitLibrary newFunctionWithName:@"mnr_blit_vs"];
    rpd.fragmentFunction = [mBlitLibrary newFunctionWithName:@"mnr_blit_fs"];
    rpd.colorAttachments[0].pixelFormat = dstFmt;
    NSError* err = nil;
    id<MTLRenderPipelineState> pipe = [mDevice newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (pipe) mBlitPipelines[key] = pipe;
    return pipe;
}

PipelineHandle MetalRhiDevice::CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    id<MTLFunction> vs = LoadMetalFunction(desc.vertShader);
    if (!vs) return {};
    id<MTLFunction> fs = nil;
    if (!desc.fragShader.empty()) {
        fs = LoadMetalFunction(desc.fragShader);
        if (!fs) {
            MNR_LOG_ERROR("MetalRhiDevice: CreateGraphicsPipeline '%s' failed to load fragment shader '%s'!",
                          desc.debugName ? desc.debugName : "?", desc.fragShader.c_str());
            return {};
        }
    }

    MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
    if (desc.debugName) rpd.label = [NSString stringWithUTF8String:desc.debugName];
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;

    if (!desc.vertexBindings.empty() || !desc.vertexAttributes.empty()) {
        MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
        for (const auto& vb : desc.vertexBindings) {
            const uint32_t bufIdx = MetalVertexBufferIndex(vb.binding);
            vd.layouts[bufIdx].stride = vb.stride;
            vd.layouts[bufIdx].stepFunction = MTLVertexStepFunctionPerVertex;
            vd.layouts[bufIdx].stepRate = 1;
        }
        for (const auto& va : desc.vertexAttributes) {
            vd.attributes[va.location].format = ToMtlVertexFormat(va.format);
            vd.attributes[va.location].offset = va.offset;
            vd.attributes[va.location].bufferIndex = MetalVertexBufferIndex(va.binding);
        }
        rpd.vertexDescriptor = vd;
    }

    for (size_t i = 0; i < desc.colorFormats.size(); ++i) {
        MTLRenderPipelineColorAttachmentDescriptor* ca = rpd.colorAttachments[i];
        ca.pixelFormat = ToMtlPixelFormat(desc.colorFormats[i]);
        if (desc.alphaBlend) {
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
    }

    if (desc.depthFormat != Format::Undefined) {
        rpd.depthAttachmentPixelFormat = ToMtlPixelFormat(desc.depthFormat);
    }

    NSError* err = nil;
    id<MTLRenderPipelineState> pipe = [mDevice newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!pipe) {
        MNR_LOG_ERROR("MetalRhiDevice: CreateGraphicsPipeline '%s' failed: %s",
                      desc.debugName ? desc.debugName : "?",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        return {};
    }

    MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = desc.depthTest ? ToMtlCompare(desc.depthCompare) : MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = desc.depthWrite ? YES : NO;
    id<MTLDepthStencilState> dsState = [mDevice newDepthStencilStateWithDescriptor:dsd];

    PipelineSlot slot{};
    slot.isCompute = false;
    slot.renderPipe = pipe;
    slot.depthStencil = dsState;
    slot.layouts = desc.bindGroupLayouts;
    slot.cullMode = desc.cullMode;
    slot.frontFace = desc.frontFace;
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

PipelineHandle MetalRhiDevice::CreateComputePipeline(const ComputePipelineDesc& desc) {
    id<MTLFunction> cs = LoadMetalFunction(desc.compShader);
    if (!cs) return {};

    NSError* err = nil;
    id<MTLComputePipelineState> pipe = [mDevice newComputePipelineStateWithFunction:cs error:&err];
    if (!pipe) {
        MNR_LOG_ERROR("MetalRhiDevice: CreateComputePipeline '%s' failed: %s",
                      desc.debugName ? desc.debugName : "?",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        return {};
    }

    PipelineSlot slot{};
    slot.isCompute = true;
    slot.computePipe = pipe;
    slot.layouts = desc.bindGroupLayouts;
    slot.threadsPerThreadgroup = MTLSizeMake(
        std::max(1u, desc.workgroupSizeX),
        std::max(1u, desc.workgroupSizeY),
        std::max(1u, desc.workgroupSizeZ));
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

void MetalRhiDevice::DestroyPipeline(PipelineHandle& pipeline) {
    mPipelines.Release(pipeline);
    pipeline = {};
}

FormatSupportFlags MetalRhiDevice::QueryFormatSupport(Format fmt) const {
    FormatSupportFlags out{};
    const MTLPixelFormat mf = ToMtlPixelFormat(fmt);
    if (mf == MTLPixelFormatInvalid) return out;

    out.sampled = true;
    out.transferDst = true;
    if (IsDepthFormat(fmt)) {
        out.depthStencil = true;
        return out;
    }
    if (!IsCompressedFormat(fmt)) {
        out.colorAttachment = true;
        out.storageImage = (fmt != Format::R8G8B8A8_Srgb && fmt != Format::B8G8R8A8_Srgb);
        out.linearBlit = (fmt != Format::R32_Uint);
    }
    return out;
}

// ============================================================================
// ImGui Native Metal Integration
// ============================================================================

bool MetalRhiDevice::InitImGuiBackend(Format outputFormat, uint32_t /*imageCount*/, void* /*nativeWindowHandle*/) {
#if defined(MNR_ENABLE_IMGUI)
    if (mImGuiInitialized || !mDevice) return mImGuiInitialized;
    if (!ImGui_ImplMetal_Init(mDevice)) {
        MNR_LOG_ERROR("MetalRhiDevice: ImGui_ImplMetal_Init failed!");
        return false;
    }
    mImGuiPassDesc = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLTextureDescriptor* dummyTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:ToMtlPixelFormat(outputFormat)
                                                                                       width:1
                                                                                      height:1
                                                                                   mipmapped:NO];
    dummyTd.usage = MTLTextureUsageRenderTarget;
    dummyTd.storageMode = MTLStorageModePrivate;
    mImGuiDummyTex = [mDevice newTextureWithDescriptor:dummyTd];
    mImGuiInitialized = true;
    return true;
#else
    (void)outputFormat;
    return false;
#endif
}

void MetalRhiDevice::BeginImGuiBackendFrame() {
#if defined(MNR_ENABLE_IMGUI)
    if (mImGuiInitialized && mImGuiPassDesc) {
        id<MTLTexture> targetTex = nil;
        if (!mHeadless && mCurrentDrawable) {
            targetTex = mCurrentDrawable.texture;
        } else if (mHeadless) {
            if (auto* t = GetTexture(mHeadlessBackbuffer)) {
                targetTex = t->defaultView ? t->defaultView : t->texture;
            }
        }
        if (!targetTex) targetTex = mImGuiDummyTex;
        mImGuiPassDesc.colorAttachments[0].texture = targetTex;
        ImGui_ImplMetal_NewFrame(mImGuiPassDesc);
        // Clear texture reference immediately so we never retain a CAMetalDrawable across frames!
        mImGuiPassDesc.colorAttachments[0].texture = nil;
    }
#endif
}

void MetalRhiDevice::ShutdownImGuiBackend() {
#if defined(MNR_ENABLE_IMGUI)
    if (mImGuiInitialized) {
        ImGui_ImplMetal_Shutdown();
        mImGuiPassDesc = nil;
        mImGuiDummyTex = nil;
        mImGuiInitialized = false;
    }
#endif
}

} // namespace

std::unique_ptr<IRhiDevice> CreateMetalRhiDevice() {
    return std::make_unique<MetalRhiDevice>();
}

} // namespace mnr::rhi

#endif // MNR_ENABLE_METAL
