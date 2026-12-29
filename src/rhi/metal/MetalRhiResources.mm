#include "rhi/metal/MetalRhiInternal.h"
#include "core/Log.h"

#include <glm/gtc/packing.hpp>

#if defined(MNR_ENABLE_METAL)

#include <algorithm>
#include <cmath>
#include <cstring>

namespace mnr::rhi {

// ============================================================================
// Buffers & Zero-Copy IOSurface Shared Buffers (IRhiInterop)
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

bool MetalRhiDevice::CreateExternalSharedBufferImpl(uint64_t byteSize, BufferUsage usage,
                                                    ExternalSharedBufferInfo& outInfo,
                                                    const char* debugName) {
    outInfo = {};
    if (byteSize == 0) return false;

    constexpr uint64_t kRowBytes = 4096ull;
    constexpr uint64_t kAlign = 16384ull;
    const uint64_t alignedBytes = MetalAlignUp(byteSize, kAlign);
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
        CFRelease(surface);
        CFRelease(surface);
        return false;
    }
    if (debugName) mtlBuf.label = [NSString stringWithUTF8String:debugName];

    BufferSlot slot{};
    slot.buffer = mtlBuf;
    slot.size = alignedBytes;
    slot.usage = usage;
    slot.memory = MemoryUsage::CpuToGpu;
    slot.mapped = basePtr;
    slot.ownedByExternalRuntime = false;

    outInfo.buffer = mBuffers.Allocate(std::move(slot), debugName);
    outInfo.nativeHandle = surface;
    outInfo.mappedPtr = basePtr;
    outInfo.size = alignedBytes;
    outInfo.usesForeignQueue = false;
    return true;
}

void MetalRhiDevice::DestroyExternalSharedBufferImpl(ExternalSharedBufferInfo& info) {
    DestroyBuffer(info.buffer);
    if (info.nativeHandle) {
        CFRelease(static_cast<IOSurfaceRef>(info.nativeHandle));
    }
    info = {};
}

bool MetalRhiDevice::IsBufferOwnedByExternalRuntimeImpl(BufferHandle buf) const {
    const auto* b = GetBuffer(buf);
    return b ? b->ownedByExternalRuntime : false;
}

void MetalRhiDevice::SetBufferExternalOwnershipImpl(BufferHandle buf, bool ownedByExternal) {
    if (auto* b = GetBuffer(buf)) {
        b->ownedByExternalRuntime = ownedByExternal;
    }
}

// ============================================================================
// Textures, Views & Samplers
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
    return t ? t->desc : TextureDesc{0, 0, 0, 0, TextureType::Tex2D, Format::Undefined, TextureUsage::None, nullptr};
}

ResourceState MetalRhiDevice::GetTextureState(TextureHandle tex) const {
    const auto* t = GetTexture(tex);
    return t ? t->state : ResourceState::Undefined;
}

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

// ============================================================================
// Texture Upload & Readback Utilities (IRhiUploadUtils)
// ============================================================================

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
        else cmd.TransitionTexture(tex, ResourceState::ShaderRead);
    });
    DestroyBuffer(stage);
    if (!ok) {
        DestroyTexture(tex);
        return {};
    }
    return tex;
}

TextureHandle MetalRhiDevice::CreateTexture2DFromRGBA8Impl(const uint8_t* pixels, uint32_t width, uint32_t height,
                                                           bool srgb, const char* debugName) {
    if (!pixels) return {};
    return CreateMipmappedRgba8Texture({pixels}, width, height, TextureType::Tex2D, srgb, debugName);
}

TextureHandle MetalRhiDevice::CreateTexture2DArrayFromRGBA8Impl(const std::vector<const uint8_t*>& layerPixels,
                                                                uint32_t width, uint32_t height, bool srgb,
                                                                const char* debugName) {
    return CreateMipmappedRgba8Texture(layerPixels, width, height, TextureType::Tex2DArray, srgb, debugName);
}

TextureHandle MetalRhiDevice::CreateTexture2DArrayCompressedImpl(const std::vector<std::vector<MipLevelUpload>>& layerMips,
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
            cursor = MetalAlignUp(cursor, 16ull);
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
        cmd.TransitionTexture(tex, ResourceState::ShaderRead);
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
        cmd.TransitionTexture(dst, ResourceState::ShaderRead);
    });
    DestroyBuffer(stage);
    if (ok) {
        t->state = ResourceState::ShaderRead;
    }
}

void MetalRhiDevice::UploadTexture2DRGBA16FImpl(TextureHandle dst, const float* rgbaFloats) {
    auto* t = GetTexture(dst);
    if (!t || !rgbaFloats) return;
    const size_t count = static_cast<size_t>(t->desc.width) * t->desc.height * 4u;
    std::vector<uint16_t> halfs(count);
    for (size_t i = 0; i < count; ++i) halfs[i] = glm::packHalf1x16(rgbaFloats[i]);
    UploadTexture2DRaw(dst, halfs.data(), count * sizeof(uint16_t), "Tex16FStage");
}

void MetalRhiDevice::UploadTexture2DRGBA8Impl(TextureHandle dst, const uint8_t* rgbaBytes) {
    auto* t = GetTexture(dst);
    if (!t || !rgbaBytes) return;
    UploadTexture2DRaw(dst, rgbaBytes, static_cast<uint64_t>(t->desc.width) * t->desc.height * 4ull, "Tex8Stage");
}

bool MetalRhiDevice::ReadbackTextureRawImpl(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) {
    outBytes.clear();
    auto* t = GetTexture(tex);
    if (!t || !t->texture || bytesPerPixel == 0) return false;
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

} // namespace mnr::rhi

#endif // MNR_ENABLE_METAL
