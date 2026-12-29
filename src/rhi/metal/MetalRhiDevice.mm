#include "rhi/metal/MetalRhiInternal.h"
#include "core/Log.h"

#if defined(MNR_ENABLE_METAL)

#include <algorithm>

namespace mnr::rhi {

// ============================================================================
// Internal Metal Format & Enum Conversion Helpers
// ============================================================================

bool CheckMetalCommandBufferCompleted(id<MTLCommandBuffer> cb, const char* context) {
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
id<MTLCounterSet> FindMetalTimestampCounterSet(id<MTLDevice> device) {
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

void GetMetalFormatLayoutMetrics(Format fmt, uint32_t width, uint32_t height,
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

// ============================================================================
// MetalRhiDevice Lifecycle, Lookups, Capabilities & Immediate Submissions
// ============================================================================

MetalRhiDevice::MetalRhiDevice() {
    mFrameCmdList = std::make_unique<MetalCommandList>(*this);
    for (auto& slot : *mSlotGpuMs) {
        slot.store(0.0f, std::memory_order_relaxed);
    }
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
    mCaps.supportsMetalFX = (NSClassFromString(@"MTLFXSpatialScalerDescriptor") != nil);

    mSupportsBlitCounterSampling = false;
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (FindMetalTimestampCounterSet(mDevice) != nil) {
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

    mInFlightSem = dispatch_semaphore_create(kMetalMaxFramesInFlight);

    for (uint32_t i = 0; i < kMetalMaxFramesInFlight; ++i) {
        mDynamicArgRing[i] = [mDevice newBufferWithLength:kMetalDynamicArgRingBytes
                                                  options:MTLResourceStorageModeShared];
        if (!mDynamicArgRing[i]) {
            MNR_LOG_ERROR("MetalRhiDevice: failed to allocate dynamic argument ring buffer!");
            Shutdown();
            return false;
        }
        mDynamicArgCursor[i] = 0;
    }

    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (mSupportsBlitCounterSampling) {
            if (id<MTLCounterSet> tsSet = FindMetalTimestampCounterSet(mDevice)) {
                MTLCounterSampleBufferDescriptor* csbDesc = [[MTLCounterSampleBufferDescriptor alloc] init];
                csbDesc.counterSet = tsSet;
                csbDesc.storageMode = MTLStorageModeShared;
                csbDesc.sampleCount = kMetalMaxTimestampScopes * 2u;
                for (uint32_t i = 0; i < kMetalMaxFramesInFlight; ++i) {
                    NSError* err = nil;
                    mTimestampBufs[i] = [mDevice newCounterSampleBufferWithDescriptor:csbDesc error:&err];
                    if (err) mTimestampBufs[i] = nil;
                }
            }
        }
    }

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

void MetalRhiDevice::Shutdown() {
    if (mActiveFrameCmdBuf || mFrameSemaphoreAcquired) {
        AbortFrame(mCurrentFrame);
    }
    ClearDrawableProxy();
    WaitIdle();
    if (mInFlightSem) {
        for (uint32_t i = 0; i < kMetalMaxFramesInFlight; ++i) {
            dispatch_semaphore_wait(mInFlightSem, DISPATCH_TIME_FOREVER);
        }
        for (uint32_t i = 0; i < kMetalMaxFramesInFlight; ++i) {
            dispatch_semaphore_signal(mInFlightSem);
        }
        mInFlightSem = nil;
    }
    ShutdownImGuiBackendImpl();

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
    for (uint32_t i = 0; i < kMetalMaxFramesInFlight; ++i) {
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

void MetalRhiDevice::ResolveFrameTimestamps(uint32_t frameIndex) {
    const uint32_t fi = frameIndex % kMetalMaxFramesInFlight;
    if (!mFrameRecorded[fi]) return;
    if (!mSupportsBlitCounterSampling) {
        const float ms = mSlotGpuMs ? (*mSlotGpuMs)[fi].load(std::memory_order_acquire) : 0.0f;
        mLastFrameTopSumMs = ms;
        mLastFrameGpuSpanMs = ms;
        mTotalGpuMs = (mTotalGpuMs <= 0.0f) ? ms : (mTotalGpuMs * 0.9f + ms * 0.1f);
        mLastResolvedFrameNumber = mFrameTimestampNumber[fi];
        mHasResolvedFrame = (ms > 0.0f);
        mFrameRecorded[fi] = false;
        return;
    }
    if (@available(iOS 14.0, macOS 11.0, *)) {
        id<MTLCounterSampleBuffer> buf = mTimestampBufs[fi];
        const auto& scopes = mFrameScopes[fi];
        if (!buf || scopes.empty()) {
            mFrameRecorded[fi] = false;
            return;
        }

        NSData* data = [buf resolveCounterRange:NSMakeRange(0, scopes.size() * 2u)];
        if (!data || data.length < scopes.size() * 2u * sizeof(MTLCounterResultTimestamp)) {
            mFrameRecorded[fi] = false;
            return;
        }
        const auto* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);

        std::lock_guard<std::mutex> lk(mTimingMutex);
        mLastTimings.clear();
        float rawTopSum = 0.0f;
        float emaTopSum = 0.0f;
        uint64_t minStart = UINT64_MAX;
        uint64_t maxEnd = 0;
        bool anyValid = false;
        for (const auto& s : scopes) {
            const uint64_t t0 = ts[s.startIdx].timestamp;
            const uint64_t t1 = ts[s.endIdx].timestamp;
            float ms = 0.0f;
            if (t0 != MTLCounterErrorValue && t1 != MTLCounterErrorValue && t1 >= t0) {
                ms = static_cast<float>(t1 - t0) * 1e-6f;
                if (t0 < minStart) minStart = t0;
                if (t1 > maxEnd) maxEnd = t1;
                anyValid = true;
            }
            float& avg = mSmoothedTimings[s.name];
            avg = (avg <= 0.0f) ? ms : (avg * 0.9f + ms * 0.1f);
            mLastTimings.push_back({s.name, ms, avg});
            if (!s.nested) {
                rawTopSum += ms;
                emaTopSum += avg;
            }
        }
        mLastFrameTopSumMs = rawTopSum;
        mTotalGpuMs = emaTopSum;
        mLastFrameGpuSpanMs = (anyValid && maxEnd >= minStart) ? static_cast<float>(maxEnd - minStart) * 1e-6f : 0.0f;
        mLastResolvedFrameNumber = mFrameTimestampNumber[fi];
        mHasResolvedFrame = true;
        mFrameRecorded[fi] = false;
    }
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
    return CheckMetalCommandBufferCompleted(cb, "ImmediateSubmit");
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
            if (id<MTLCounterSet> tsSet = FindMetalTimestampCounterSet(mDevice)) {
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

    res.executedOk = CheckMetalCommandBufferCompleted(cb, "ImmediateSubmitWithTimestamps");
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
    const uint32_t fi = frameIdx % kMetalMaxFramesInFlight;
    const uint64_t aligned = MetalAlignUp(bytes, 256ull);
    if (mDynamicArgCursor[fi] + aligned > kMetalDynamicArgRingBytes) {
        outOffset = 0;
        return [mDevice newBufferWithLength:aligned options:MTLResourceStorageModeShared];
    }
    outOffset = mDynamicArgCursor[fi];
    mDynamicArgCursor[fi] += aligned;
    return mDynamicArgRing[fi];
}

std::unique_ptr<IRhiDevice> CreateMetalRhiDevice() {
    return std::make_unique<MetalRhiDevice>();
}

} // namespace mnr::rhi

#endif // MNR_ENABLE_METAL
