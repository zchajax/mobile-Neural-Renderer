#include "rhi/vulkan/VulkanRhiInternal.h"
#include "core/Log.h"

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cstring>

namespace mnr::rhi {

// ============================================================================
// Buffers & External Shared Buffers (IRhiInterop)
// ============================================================================

BufferHandle VulkanRhiDevice::CreateBuffer(const BufferDesc& desc) {
    BufferSlot slot{};
    slot.desc = desc;
    slot.gpu = mnr::rhi::CreateBuffer(
        mCtx, desc.size, ToVkBufferUsage(desc.usage),
        ToVmaMemoryUsage(desc.memory), desc.persistentlyMapped, desc.debugName);
    if (!slot.gpu.IsValid()) return {};
    return mBuffers.Allocate(std::move(slot), desc.debugName);
}

BufferHandle VulkanRhiDevice::CreateBufferWithData(const void* data, uint64_t size,
                                                   BufferUsage usage, const char* debugName) {
    BufferSlot slot{};
    slot.desc.size = size;
    slot.desc.usage = usage;
    slot.desc.memory = MemoryUsage::GpuOnly;
    slot.desc.debugName = debugName;
    slot.gpu = mnr::rhi::CreateDeviceBufferWithData(mCtx, data, size, ToVkBufferUsage(usage), debugName);
    if (!slot.gpu.IsValid()) return {};
    return mBuffers.Allocate(std::move(slot), debugName);
}

void VulkanRhiDevice::UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset) {
    auto* s = GetBuffer(buf);
    if (!s || !data || size == 0 || offset + size > s->gpu.size) return;
    if (s->gpu.mapped) {
        std::memcpy(static_cast<uint8_t*>(s->gpu.mapped) + offset, data, static_cast<size_t>(size));
        if (s->gpu.allocation != VK_NULL_HANDLE) {
            vmaFlushAllocation(mCtx.GetAllocator(), s->gpu.allocation, offset, size);
        }
    } else if (offset == 0) {
        mnr::rhi::UpdateBuffer(mCtx, s->gpu, data, size);
    } else {
        GpuBuffer staging = mnr::rhi::CreateBuffer(mCtx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                   VMA_MEMORY_USAGE_CPU_ONLY, true, "UpdateBufOffsetStaging");
        if (!staging.IsValid() || !staging.mapped) {
            MNR_LOG_ERROR("VulkanRhiDevice::UpdateBuffer: staging buffer allocation failed");
            mnr::rhi::DestroyBuffer(mCtx, staging);
            return;
        }
        std::memcpy(staging.mapped, data, static_cast<size_t>(size));
        vmaFlushAllocation(mCtx.GetAllocator(), staging.allocation, 0, size);
        if (!mCtx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                VkBufferCopy region{0, offset, size};
                vkCmdCopyBuffer(cmd, staging.handle, s->gpu.handle, 1, &region);
            })) {
            MNR_LOG_ERROR("VulkanRhiDevice::UpdateBuffer: GPU upload submission failed");
        }
        mnr::rhi::DestroyBuffer(mCtx, staging);
    }
}

void* VulkanRhiDevice::GetBufferMappedPtr(BufferHandle buf) const {
    auto* s = GetBuffer(buf);
    return s ? s->gpu.mapped : nullptr;
}

uint64_t VulkanRhiDevice::GetBufferSize(BufferHandle buf) const {
    auto* s = GetBuffer(buf);
    return s ? s->gpu.size : 0;
}

void VulkanRhiDevice::FlushMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) {
    auto* s = GetBuffer(buf);
    if (!s || !s->gpu.allocation) return;
    vmaFlushAllocation(mCtx.GetAllocator(), s->gpu.allocation, offset, size == 0 ? VK_WHOLE_SIZE : size);
}

void VulkanRhiDevice::InvalidateMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) {
    auto* s = GetBuffer(buf);
    if (!s || !s->gpu.allocation) return;
    vmaInvalidateAllocation(mCtx.GetAllocator(), s->gpu.allocation, offset, size == 0 ? VK_WHOLE_SIZE : size);
}

void VulkanRhiDevice::DestroyBuffer(BufferHandle& buf) {
    if (auto* s = GetBuffer(buf)) {
        mnr::rhi::DestroyBuffer(mCtx, s->gpu);
    }
    mBuffers.Release(buf);
    buf = {};
}

bool VulkanRhiDevice::CreateExternalSharedBufferImpl(uint64_t byteSize, BufferUsage usage,
                                                     ExternalSharedBufferInfo& outInfo,
                                                     const char* debugName) {
    outInfo = {};
    GpuBuffer gpu{};
    void* nativeHandle = nullptr;
    const VkBufferUsageFlags vkUsage = ToVkBufferUsage(usage);
#if defined(MNR_PLATFORM_ANDROID)
    bool ok = mnr::rhi::CreateExternalAhbBuffer(mCtx, byteSize, vkUsage, gpu, &nativeHandle, debugName);
#else
    (void)byteSize; (void)vkUsage; (void)debugName;
    bool ok = false;
#endif
    if (!ok || !gpu.IsValid()) return false;

    BufferSlot slot{};
    slot.gpu = gpu;
    slot.desc.size = gpu.size;
    slot.desc.usage = usage;
    slot.ownedByExternalRuntime = false;
    outInfo.buffer = mBuffers.Allocate(std::move(slot), debugName);
    outInfo.nativeHandle = nativeHandle;
    outInfo.mappedPtr = gpu.mapped;
    outInfo.size = gpu.size;
    outInfo.usesForeignQueue = gpu.usesForeignQueue;
    return true;
}

void VulkanRhiDevice::DestroyExternalSharedBufferImpl(ExternalSharedBufferInfo& info) {
    if (info.buffer.IsValid()) {
        DestroyBuffer(info.buffer);
    }
    if (info.nativeHandle) {
#if defined(MNR_PLATFORM_ANDROID)
        mnr::rhi::ReleaseExternalAhbHandle(info.nativeHandle);
#endif
        info.nativeHandle = nullptr;
    }
    info = {};
}

bool VulkanRhiDevice::IsBufferOwnedByExternalRuntimeImpl(BufferHandle buf) const {
    const auto* s = GetBuffer(buf);
    return s ? s->ownedByExternalRuntime : false;
}

void VulkanRhiDevice::SetBufferExternalOwnershipImpl(BufferHandle buf, bool ownedByExternal) {
    if (auto* s = GetBuffer(buf)) {
        s->ownedByExternalRuntime = ownedByExternal;
    }
}

// ============================================================================
// Textures, Views & Samplers
// ============================================================================

TextureHandle VulkanRhiDevice::CreateTexture(const TextureDesc& desc) {
    VkFormat vkFmt = ToVkFormat(desc.format);
    if (vkFmt == VK_FORMAT_UNDEFINED) return {};
    VkImageAspectFlags aspect = IsDepthFormat(desc.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t layers = (desc.type == TextureType::TexCube) ? 6u : std::max(desc.arrayLayers, 1u);
    uint32_t mips = std::max(desc.mipLevels, 1u);

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = 0;
    if (desc.type == TextureType::TexCube) ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (HasFlag(desc.usage, TextureUsage::MutableFormat)) {
        ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    }
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = vkFmt;
    ici.extent = {std::max(desc.width, 1u), std::max(desc.height, 1u), 1};
    ici.mipLevels = mips;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = ToVkImageUsage(desc.usage);
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    GpuImage gpu{};
    gpu.format = vkFmt;
    gpu.extent = {ici.extent.width, ici.extent.height};
    gpu.mipLevels = mips;
    gpu.arrayLayers = layers;
    gpu.aspect = aspect;

    VkResult imgRc = vmaCreateImage(mCtx.GetAllocator(), &ici, &aci, &gpu.handle, &gpu.allocation, nullptr);
    if (imgRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateTexture('%s'): vmaCreateImage failed (%s)",
                      desc.debugName ? desc.debugName : "?", VkResultToString(imgRc));
        return {};
    }

    VkImageViewUsageCreateInfo defaultViewUsage{};
    const bool isSrgbFmt = (desc.format == Format::R8G8B8A8_Srgb || desc.format == Format::B8G8R8A8_Srgb);
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    if (isSrgbFmt && HasFlag(desc.usage, TextureUsage::Storage)) {
        defaultViewUsage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        defaultViewUsage.usage = ToVkImageUsage(desc.usage) & ~VK_IMAGE_USAGE_STORAGE_BIT;
        ivci.pNext = &defaultViewUsage;
    }
    ivci.image = gpu.handle;
    ivci.viewType = ToVkImageViewType(desc.type);
    ivci.format = vkFmt;
    ivci.subresourceRange = {aspect, 0, mips, 0, layers};
    VkResult viewRc = vkCreateImageView(mCtx.GetDevice(), &ivci, nullptr, &gpu.view);
    if (viewRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateTexture('%s'): vkCreateImageView failed (%s)",
                      desc.debugName ? desc.debugName : "?", VkResultToString(viewRc));
        mnr::rhi::DestroyImage(mCtx, gpu);
        return {};
    }

    if (desc.debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(gpu.handle), desc.debugName);
    }

    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc = desc;
    slot.desc.mipLevels = mips;
    slot.desc.arrayLayers = layers;
    slot.state = ResourceState::Undefined;
    return mTextures.Allocate(std::move(slot), desc.debugName);
}

TextureViewHandle VulkanRhiDevice::CreateTextureView(const TextureViewDesc& desc) {
    auto* parent = GetTexture(desc.texture);
    if (!parent || !parent->gpu.IsValid()) return {};

    VkFormat fmt = (desc.format == Format::Undefined) ? parent->gpu.format : ToVkFormat(desc.format);
    VkImageViewUsageCreateInfo viewUsage{};
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    if (desc.usageOverride != TextureUsage::None) {
        viewUsage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        viewUsage.usage = ToVkImageUsage(desc.usageOverride);
        ivci.pNext = &viewUsage;
    }
    ivci.image = parent->gpu.handle;
    ivci.viewType = ToVkImageViewType(desc.viewType);
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = parent->gpu.aspect;
    ivci.subresourceRange.baseMipLevel = desc.baseMipLevel;
    ivci.subresourceRange.levelCount = std::max(desc.levelCount, 1u);
    ivci.subresourceRange.baseArrayLayer = desc.baseArrayLayer;
    ivci.subresourceRange.layerCount = std::max(desc.layerCount, 1u);

    VkImageView view = VK_NULL_HANDLE;
    VkResult rc = vkCreateImageView(mCtx.GetDevice(), &ivci, nullptr, &view);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateTextureView('%s'): vkCreateImageView failed (%s)",
                      desc.debugName ? desc.debugName : "?", VkResultToString(rc));
        return {};
    }
    if (desc.debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<uint64_t>(view), desc.debugName);
    }

    TextureViewSlot slot{};
    slot.view = view;
    slot.parentTex = desc.texture;
    slot.desc = desc;
    return mTextureViews.Allocate(std::move(slot), desc.debugName);
}

void VulkanRhiDevice::DestroyTextureView(TextureViewHandle& view) {
    if (auto* v = GetTextureView(view)) {
        PurgeFramebuffersUsingView(v->view);
        if (v->view) vkDestroyImageView(mCtx.GetDevice(), v->view, nullptr);
    }
    mTextureViews.Release(view);
    view = {};
}

void VulkanRhiDevice::DestroyTexture(TextureHandle& tex) {
    if (auto* s = GetTexture(tex)) {
        if (!s->ownedBySwapchain) {
            PurgeFramebuffersUsingView(s->gpu.view);
            mnr::rhi::DestroyImage(mCtx, s->gpu);
        }
    }
    mTextures.Release(tex);
    tex = {};
}

TextureDesc VulkanRhiDevice::GetTextureDesc(TextureHandle tex) const {
    auto* s = GetTexture(tex);
    return s ? s->desc : TextureDesc{0, 0, 0, 0, TextureType::Tex2D, Format::Undefined, TextureUsage::None, nullptr};
}

ResourceState VulkanRhiDevice::GetTextureState(TextureHandle tex) const {
    auto* s = GetTexture(tex);
    return s ? s->state : ResourceState::Undefined;
}

SamplerHandle VulkanRhiDevice::CreateSampler(const SamplerDesc& desc) {
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = ToVkFilter(desc.magFilter);
    sci.minFilter = ToVkFilter(desc.minFilter);
    sci.mipmapMode = ToVkMipFilter(desc.mipFilter);
    sci.addressModeU = ToVkAddressMode(desc.addressU);
    sci.addressModeV = ToVkAddressMode(desc.addressV);
    sci.addressModeW = ToVkAddressMode(desc.addressW);
    sci.compareEnable = desc.compareEnable ? VK_TRUE : VK_FALSE;
    sci.compareOp = ToVkCompareOp(desc.compareOp);
    VkPhysicalDeviceFeatures feats{};
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceFeatures(mCtx.GetPhysicalDevice(), &feats);
    vkGetPhysicalDeviceProperties(mCtx.GetPhysicalDevice(), &props);
    if (desc.maxAnisotropy > 1.0f && feats.samplerAnisotropy) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = std::min(desc.maxAnisotropy, props.limits.maxSamplerAnisotropy);
    } else {
        sci.anisotropyEnable = VK_FALSE;
        sci.maxAnisotropy = 1.0f;
    }
    sci.minLod = 0.0f;
    sci.maxLod = desc.maxLod;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;

    VkSampler smp = VK_NULL_HANDLE;
    VkResult rc = vkCreateSampler(mCtx.GetDevice(), &sci, nullptr, &smp);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateSampler('%s'): vkCreateSampler failed (%s)",
                      desc.debugName ? desc.debugName : "?", VkResultToString(rc));
        return {};
    }
    return mSamplers.Allocate(SamplerSlot{smp}, desc.debugName);
}

void VulkanRhiDevice::DestroySampler(SamplerHandle& sampler) {
    if (auto* s = GetSampler(sampler)) {
        if (s->sampler) vkDestroySampler(mCtx.GetDevice(), s->sampler, nullptr);
    }
    mSamplers.Release(sampler);
    sampler = {};
}

// ============================================================================
// Upload & Readback Utilities (IRhiUploadUtils — Unified State Tracking)
// ============================================================================

TextureHandle VulkanRhiDevice::CreateTexture2DFromRGBA8Impl(const uint8_t* pixels, uint32_t width, uint32_t height,
                                                            bool srgb, const char* debugName) {
    GpuImage gpu = mnr::rhi::CreateTexture2DFromRGBA8(mCtx, pixels, width, height, srgb, debugName);
    if (!gpu.IsValid()) return {};
    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc.width = width;
    slot.desc.height = height;
    slot.desc.mipLevels = gpu.mipLevels;
    slot.desc.arrayLayers = 1;
    slot.desc.type = TextureType::Tex2D;
    slot.desc.format = srgb ? Format::R8G8B8A8_Srgb : Format::R8G8B8A8_Unorm;
    slot.desc.usage = TextureUsage::Sampled | TextureUsage::TransferDst | TextureUsage::TransferSrc;
    slot.state = ResourceState::ShaderRead;
    return mTextures.Allocate(std::move(slot), debugName);
}

TextureHandle VulkanRhiDevice::CreateTexture2DArrayFromRGBA8Impl(const std::vector<const uint8_t*>& layerPixels,
                                                                 uint32_t width, uint32_t height, bool srgb,
                                                                 const char* debugName) {
    GpuImage gpu = mnr::rhi::CreateTexture2DArrayFromRGBA8(mCtx, layerPixels, width, height, srgb, debugName);
    if (!gpu.IsValid()) return {};
    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc.width = width;
    slot.desc.height = height;
    slot.desc.mipLevels = gpu.mipLevels;
    slot.desc.arrayLayers = gpu.arrayLayers;
    slot.desc.type = TextureType::Tex2DArray;
    slot.desc.format = srgb ? Format::R8G8B8A8_Srgb : Format::R8G8B8A8_Unorm;
    slot.desc.usage = TextureUsage::Sampled | TextureUsage::TransferDst | TextureUsage::TransferSrc;
    slot.state = ResourceState::ShaderRead;
    return mTextures.Allocate(std::move(slot), debugName);
}

TextureHandle VulkanRhiDevice::CreateTexture2DArrayCompressedImpl(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                                  uint32_t width, uint32_t height, Format fmt,
                                                                  const char* debugName) {
    uint64_t totalBytesU64 = 0;
    std::string valErr;
    if (!ValidateCompressedTexture2DArrayUpload(layerMips, width, height, fmt, 16u, totalBytesU64, &valErr)) {
        MNR_LOG_ERROR("CreateTexture2DArrayCompressed('%s'): validation failed: %s",
                      debugName ? debugName : "?", valErr.c_str());
        return {};
    }
    const VkFormat vkFmt = ToVkFormat(fmt);
    if (vkFmt == VK_FORMAT_UNDEFINED) return {};

    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(mCtx.GetPhysicalDevice(), vkFmt, &fp);
    if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
        MNR_LOG_ERROR("CreateTexture2DArrayCompressed: format %u unsupported for sampled optimal tiling.",
                      static_cast<uint32_t>(fmt));
        return {};
    }

    const uint32_t layers = static_cast<uint32_t>(layerMips.size());
    const uint32_t mipLevels = static_cast<uint32_t>(layerMips[0].size());
    const VkDeviceSize totalBytes = static_cast<VkDeviceSize>(totalBytesU64);

    GpuImage gpu{};
    gpu.format = vkFmt;
    gpu.extent = {width, height};
    gpu.mipLevels = mipLevels;
    gpu.arrayLayers = layers;
    gpu.aspect = VK_IMAGE_ASPECT_COLOR_BIT;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = vkFmt;
    ici.extent = {width, height, 1};
    ici.mipLevels = mipLevels;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    VkResult imgRc = vmaCreateImage(mCtx.GetAllocator(), &ici, &aci, &gpu.handle, &gpu.allocation, nullptr);
    if (imgRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateTexture2DArrayCompressed: vmaCreateImage failed (%s)", VkResultToString(imgRc));
        return {};
    }

    VkImageViewCreateInfo iv{};
    iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv.image = gpu.handle;
    iv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    iv.format = vkFmt;
    iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, layers};
    VkResult viewRc = vkCreateImageView(mCtx.GetDevice(), &iv, nullptr, &gpu.view);
    if (viewRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateTexture2DArrayCompressed: vkCreateImageView failed (%s)", VkResultToString(viewRc));
        mnr::rhi::DestroyImage(mCtx, gpu);
        return {};
    }
    if (debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(gpu.handle), debugName);
    }

    GpuBuffer staging = mnr::rhi::CreateBuffer(mCtx, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                               VMA_MEMORY_USAGE_CPU_ONLY, true, "CompressedArrayStaging");
    if (!staging.IsValid() || !staging.mapped) {
        mnr::rhi::DestroyBuffer(mCtx, staging);
        mnr::rhi::DestroyImage(mCtx, gpu);
        return {};
    }
    auto* dstPtr = static_cast<uint8_t*>(staging.mapped);
    std::vector<VkBufferImageCopy> copies;
    copies.reserve(static_cast<size_t>(layers) * mipLevels);
    VkDeviceSize offset = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t m = 0; m < mipLevels; ++m) {
            offset = (offset + 15u) & ~static_cast<VkDeviceSize>(15u);
            const auto& md = layerMips[l][m];
            std::memcpy(dstPtr + offset, md.bytes, md.byteSize);
            VkBufferImageCopy c{};
            c.bufferOffset = offset;
            c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, 1};
            c.imageExtent = {std::max(1u, md.width), std::max(1u, md.height), 1};
            copies.push_back(c);
            offset += md.byteSize;
        }
    }
    vmaFlushAllocation(mCtx.GetAllocator(), staging.allocation, 0, totalBytes);

    const bool uploadOk = mCtx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        mnr::rhi::TransitionRawImage(cmd, gpu.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                     mipLevels, layers);

        vkCmdCopyBufferToImage(cmd, staging.handle, gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(copies.size()), copies.data());

        mnr::rhi::TransitionRawImage(cmd, gpu.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_SHADER_READ_BIT,
                                     mipLevels, layers);
    });
    mnr::rhi::DestroyBuffer(mCtx, staging);
    if (!uploadOk) {
        mnr::rhi::DestroyImage(mCtx, gpu);
        return {};
    }

    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc.width = width;
    slot.desc.height = height;
    slot.desc.mipLevels = gpu.mipLevels;
    slot.desc.arrayLayers = gpu.arrayLayers;
    slot.desc.type = TextureType::Tex2DArray;
    slot.desc.format = fmt;
    slot.desc.usage = TextureUsage::Sampled | TextureUsage::TransferDst;
    slot.state = ResourceState::ShaderRead;
    return mTextures.Allocate(std::move(slot), debugName);
}

void VulkanRhiDevice::UploadTexture2DRawImpl(TextureHandle dst, const void* bytes, uint64_t byteSize, const char* stageName) {
    auto* s = GetTexture(dst);
    if (!s || !s->gpu.IsValid() || !bytes || byteSize == 0) return;

    GpuBuffer staging = mnr::rhi::CreateBuffer(mCtx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                               VMA_MEMORY_USAGE_CPU_ONLY, true, stageName);
    if (!staging.IsValid() || !staging.mapped) {
        mnr::rhi::DestroyBuffer(mCtx, staging);
        return;
    }
    std::memcpy(staging.mapped, bytes, static_cast<size_t>(byteSize));
    vmaFlushAllocation(mCtx.GetAllocator(), staging.allocation, 0, byteSize);

    const ResourceState prevState = s->state;
    const bool ok = ImmediateSubmit([&](ICommandList& cmd) {
        cmd.TransitionTexture(dst, ResourceState::TransferDst);
        VkBufferImageCopy region{};
        region.imageSubresource = {s->gpu.aspect, 0, 0, 1};
        region.imageExtent = {s->desc.width, s->desc.height, 1};
        vkCmdCopyBufferToImage(static_cast<VulkanCommandList&>(cmd).GetVkCommandBuffer(),
                               staging.handle, s->gpu.handle,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        cmd.TransitionTexture(dst, ResourceState::ShaderRead);
    });
    mnr::rhi::DestroyBuffer(mCtx, staging);
    if (!ok) {
        s->state = prevState;
        MNR_LOG_ERROR("VulkanRhiDevice::UploadTexture2DRaw(%s): GPU upload submission failed",
                      stageName ? stageName : "?");
    }
}

void VulkanRhiDevice::UploadTexture2DRGBA16FImpl(TextureHandle dst, const float* rgbaFloats) {
    auto* s = GetTexture(dst);
    if (!s || !s->gpu.IsValid() || !rgbaFloats) return;
    const size_t numFloats = static_cast<size_t>(s->desc.width) * s->desc.height * 4u;
    std::vector<uint16_t> halfData(numFloats);
    for (size_t i = 0; i < numFloats; ++i) {
        halfData[i] = glm::packHalf1x16(rgbaFloats[i]);
    }
    UploadTexture2DRawImpl(dst, halfData.data(), numFloats * sizeof(uint16_t), "TriPlaneStaging16F");
}

void VulkanRhiDevice::UploadTexture2DRGBA8Impl(TextureHandle dst, const uint8_t* rgbaBytes) {
    auto* s = GetTexture(dst);
    if (!s || !s->gpu.IsValid() || !rgbaBytes) return;
    const uint64_t byteSize = static_cast<uint64_t>(s->desc.width) * s->desc.height * 4ull;
    UploadTexture2DRawImpl(dst, rgbaBytes, byteSize, "LightmapStaging8U");
}

bool VulkanRhiDevice::ReadbackTextureRawImpl(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) {
    outBytes.clear();
    auto* s = GetTexture(tex);
    if (!s || !s->gpu.IsValid() || bytesPerPixel == 0) return false;

    const VkDeviceSize totalBytes = static_cast<VkDeviceSize>(s->desc.width) * s->desc.height * bytesPerPixel;
    GpuBuffer staging = mnr::rhi::CreateBuffer(mCtx, totalBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                               VMA_MEMORY_USAGE_GPU_TO_CPU, true, "ReadbackStaging");
    if (!staging.IsValid() || !staging.mapped) {
        mnr::rhi::DestroyBuffer(mCtx, staging);
        return false;
    }

    const ResourceState prevState = s->state;
    const bool ok = ImmediateSubmit([&](ICommandList& cmd) {
        cmd.TransitionTexture(tex, ResourceState::TransferSrc);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = s->gpu.aspect;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {s->desc.width, s->desc.height, 1};
        VkCommandBuffer rawCmd = static_cast<VulkanCommandList&>(cmd).GetVkCommandBuffer();
        vkCmdCopyImageToBuffer(rawCmd, s->gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               staging.handle, 1, &region);

        VkBufferMemoryBarrier hostBarrier{};
        hostBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        hostBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        hostBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hostBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hostBarrier.buffer = staging.handle;
        hostBarrier.offset = 0;
        hostBarrier.size = totalBytes;
        vkCmdPipelineBarrier(rawCmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &hostBarrier, 0, nullptr);

        if (prevState != ResourceState::Undefined) {
            cmd.TransitionTexture(tex, prevState);
        }
    });

    if (!ok) {
        s->state = prevState;
        MNR_LOG_ERROR("VulkanRhiDevice::ReadbackTextureRaw: GPU readback submission failed");
        mnr::rhi::DestroyBuffer(mCtx, staging);
        return false;
    }

    outBytes.resize(static_cast<size_t>(totalBytes));
    vmaInvalidateAllocation(mCtx.GetAllocator(), staging.allocation, 0, totalBytes);
    std::memcpy(outBytes.data(), staging.mapped, static_cast<size_t>(totalBytes));
    mnr::rhi::DestroyBuffer(mCtx, staging);
    return true;
}

} // namespace mnr::rhi
