#include "rhi/VulkanResources.h"
#include "core/Log.h"

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(MNR_PLATFORM_ANDROID)
#include <android/hardware_buffer.h>
#endif

namespace mnr::rhi {

GpuBuffer CreateBuffer(VulkanContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                       VmaMemoryUsage memUsage, bool persistentlyMapped, const char* debugName) {
    GpuBuffer buf{};
    buf.size = size;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = memUsage;
    if (persistentlyMapped) {
        if (memUsage == VMA_MEMORY_USAGE_GPU_TO_CPU) {
            // Host-readback tensor buffers MUST use RANDOM access so VMA selects cached memory (avoids slow WC reads!)
            aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        } else {
            aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        }
    }

    VmaAllocationInfo allocInfo{};
    VkResult rc = vmaCreateBuffer(ctx.GetAllocator(), &bci, &aci, &buf.handle, &buf.allocation, &allocInfo);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("CreateBuffer(%s, %llu B) failed: %s",
                      debugName ? debugName : "?", static_cast<unsigned long long>(size), VkResultToString(rc));
        return GpuBuffer{};
    }
    if (persistentlyMapped) {
        buf.mapped = allocInfo.pMappedData;
    }
    if (debugName) {
        ctx.SetObjectName(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<uint64_t>(buf.handle), debugName);
    }
    return buf;
}

GpuBuffer CreateDeviceBufferWithData(VulkanContext& ctx, const void* data, VkDeviceSize size,
                                     VkBufferUsageFlags usage, const char* debugName) {
    if (!data || size == 0) return GpuBuffer{};
    GpuBuffer staging = CreateBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_CPU_ONLY, true, "StagingUpload");
    if (!staging.IsValid() || !staging.mapped) {
        DestroyBuffer(ctx, staging);
        return GpuBuffer{};
    }
    std::memcpy(staging.mapped, data, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.GetAllocator(), staging.allocation, 0, size);

    GpuBuffer deviceBuf = CreateBuffer(ctx, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VMA_MEMORY_USAGE_GPU_ONLY, false, debugName);
    if (!deviceBuf.IsValid()) {
        DestroyBuffer(ctx, staging);
        return GpuBuffer{};
    }

    const bool ok = ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{};
        copy.size = size;
        vkCmdCopyBuffer(cmd, staging.handle, deviceBuf.handle, 1, &copy);
    });

    DestroyBuffer(ctx, staging);
    if (!ok) {
        MNR_LOG_ERROR("CreateDeviceBufferWithData(%s): GPU upload submission failed", debugName ? debugName : "?");
        DestroyBuffer(ctx, deviceBuf);
        return GpuBuffer{};
    }
    return deviceBuf;
}

void UpdateBuffer(VulkanContext& ctx, GpuBuffer& dst, const void* data, VkDeviceSize size) {
    if (!dst.IsValid() || !data || size == 0) return;
    if (dst.mapped) {
        std::memcpy(dst.mapped, data, static_cast<size_t>(size));
        if (dst.allocation != VK_NULL_HANDLE) {
            vmaFlushAllocation(ctx.GetAllocator(), dst.allocation, 0, size);
        }
        return;
    }
    GpuBuffer staging = CreateBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_CPU_ONLY, true, "StagingUpdate");
    if (!staging.IsValid() || !staging.mapped) {
        DestroyBuffer(ctx, staging);
        return;
    }
    std::memcpy(staging.mapped, data, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.GetAllocator(), staging.allocation, 0, size);

    if (!ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            VkBufferCopy copy{};
            copy.size = size;
            vkCmdCopyBuffer(cmd, staging.handle, dst.handle, 1, &copy);
        })) {
        MNR_LOG_ERROR("UpdateBuffer: GPU upload submission failed");
    }

    DestroyBuffer(ctx, staging);
}

void DestroyBuffer(VulkanContext& ctx, GpuBuffer& buf) {
    if (buf.handle != VK_NULL_HANDLE) {
        if (buf.externalMemory != VK_NULL_HANDLE) {
            VkDevice dev = ctx.GetDevice();
            if (buf.mapped) {
                // External memory buffers created via VK_EXT_external_memory_host keep host ownership
                // outside Vulkan (unmapped on IOSurface release); only unmap if VMA/Vk mapped it.
                // (No vkMapMemory is called on AHB/host-imported buffers, so mapped is either null or external ptr.)
                buf.mapped = nullptr;
            }
            vkDestroyBuffer(dev, buf.handle, nullptr);
            vkFreeMemory(dev, buf.externalMemory, nullptr);
        } else {
            vmaDestroyBuffer(ctx.GetAllocator(), buf.handle, buf.allocation);
        }
        buf = GpuBuffer{};
    }
}

bool CreateExternalAhbBuffer(VulkanContext& ctx, VkDeviceSize byteSize, VkBufferUsageFlags usage,
                             GpuBuffer& outBuf, void** outAhbHandle, const char* debugName) {
    outBuf = GpuBuffer{};
    if (outAhbHandle) *outAhbHandle = nullptr;
#if defined(MNR_PLATFORM_ANDROID) && defined(VK_USE_PLATFORM_ANDROID_KHR)
    if (!ctx.GetCaps().supportsAndroidHardwareBuffer || !ctx.GetPfnGetAhbProperties() || byteSize == 0) {
        return false;
    }

    const VkBufferUsageFlags finalUsage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    // Vulkan spec VUID-VkBufferCreateInfo-pNext-00920: verify AHB buffer import is supported for this usage
    VkPhysicalDeviceExternalBufferInfo extQuery{};
    extQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
    extQuery.usage = finalUsage;
    extQuery.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    VkExternalBufferProperties extProps{};
    extProps.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
    vkGetPhysicalDeviceExternalBufferProperties(ctx.GetPhysicalDevice(), &extQuery, &extProps);
    if ((extProps.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0) {
        MNR_LOG_WARN("Driver does not advertise IMPORTABLE support for AHardwareBuffer VkBuffer (features=0x%x)",
                     extProps.externalMemoryProperties.externalMemoryFeatures);
        return false;
    }

    // Page-align BLOB width (4096 B) for ION/DMA-BUF & NPU hardware burst alignment
    const VkDeviceSize alignedBytes = (byteSize + 4095ull) & ~4095ull;
    if (alignedBytes > 0x7FFFFFFFull) {
        return false;
    }

    // Try GPU_DATA_BUFFER + CPU flags first (broadest compatibility with NNAPI/QNN/Mali/Adreno);
    // fall back to GPU_DATA_BUFFER-only if vendor gralloc restricts combined flags.
    const uint64_t usageCandidates[2] = {
        AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER |
            AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
            AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
        AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER
    };

    VkDevice dev = ctx.GetDevice();
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(ctx.GetPhysicalDevice(), &memProps);
    auto pfnGetAhbProps = ctx.GetPfnGetAhbProperties();

    for (uint64_t ahbUsage : usageCandidates) {
        AHardwareBuffer_Desc ahbDesc{};
        ahbDesc.width = static_cast<uint32_t>(alignedBytes);
        ahbDesc.height = 1;
        ahbDesc.layers = 1;
        ahbDesc.format = AHARDWAREBUFFER_FORMAT_BLOB;
        ahbDesc.usage = ahbUsage;

        AHardwareBuffer* ahb = nullptr;
        if (AHardwareBuffer_allocate(&ahbDesc, &ahb) != 0 || !ahb) {
            continue;
        }

        VkAndroidHardwareBufferPropertiesANDROID ahbProps{};
        ahbProps.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
        if (pfnGetAhbProps(dev, ahb, &ahbProps) != VK_SUCCESS ||
            ahbProps.allocationSize < byteSize || ahbProps.memoryTypeBits == 0) {
            AHardwareBuffer_release(ahb);
            continue;
        }

        VkExternalMemoryBufferCreateInfo extBufInfo{};
        extBufInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        extBufInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &extBufInfo;
        bci.size = alignedBytes;
        bci.usage = finalUsage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkBuffer vkBuf = VK_NULL_HANDLE;
        if (vkCreateBuffer(dev, &bci, nullptr, &vkBuf) != VK_SUCCESS) {
            AHardwareBuffer_release(ahb);
            continue;
        }

        VkBufferMemoryRequirementsInfo2 reqInfo{};
        reqInfo.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
        reqInfo.buffer = vkBuf;
        VkMemoryDedicatedRequirements dedReqs{};
        dedReqs.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
        VkMemoryRequirements2 memReqs2{};
        memReqs2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        memReqs2.pNext = &dedReqs;
        vkGetBufferMemoryRequirements2(dev, &reqInfo, &memReqs2);

        // If driver requires dedicated allocation and padded ahbProps.allocationSize > memReqs2.size,
        // recreate VkBuffer at ahbProps.allocationSize so VUID-VkMemoryDedicatedAllocateInfo-buffer-01436 holds.
        if (dedReqs.requiresDedicatedAllocation && ahbProps.allocationSize != memReqs2.memoryRequirements.size) {
            vkDestroyBuffer(dev, vkBuf, nullptr);
            vkBuf = VK_NULL_HANDLE;
            bci.size = ahbProps.allocationSize;
            if (vkCreateBuffer(dev, &bci, nullptr, &vkBuf) != VK_SUCCESS) {
                AHardwareBuffer_release(ahb);
                continue;
            }
            reqInfo.buffer = vkBuf;
            vkGetBufferMemoryRequirements2(dev, &reqInfo, &memReqs2);
        }

        if (ahbProps.allocationSize < memReqs2.memoryRequirements.size) {
            vkDestroyBuffer(dev, vkBuf, nullptr);
            AHardwareBuffer_release(ahb);
            continue;
        }

        const uint32_t validTypeBits = ahbProps.memoryTypeBits & memReqs2.memoryRequirements.memoryTypeBits;
        uint32_t chosenType = UINT32_MAX;
        // Prefer DEVICE_LOCAL (unified SoC DRAM) with HOST_COHERENT when available
        for (uint32_t pass = 0; pass < 3 && chosenType == UINT32_MAX; ++pass) {
            for (uint32_t t = 0; t < memProps.memoryTypeCount; ++t) {
                if ((validTypeBits & (1u << t)) == 0) continue;
                const VkMemoryPropertyFlags pf = memProps.memoryTypes[t].propertyFlags;
                if (pass == 0 && (pf & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                                     (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
                    chosenType = t;
                    break;
                }
                if (pass == 1 && (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                    chosenType = t;
                    break;
                }
                if (pass == 2) {
                    chosenType = t;
                    break;
                }
            }
        }
        if (chosenType == UINT32_MAX) {
            vkDestroyBuffer(dev, vkBuf, nullptr);
            AHardwareBuffer_release(ahb);
            continue;
        }

        VkImportAndroidHardwareBufferInfoANDROID importInfo{};
        importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
        importInfo.buffer = ahb;

        VkMemoryDedicatedAllocateInfo dedAlloc{};
        dedAlloc.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedAlloc.buffer = vkBuf;
        if (dedReqs.requiresDedicatedAllocation) {
            // VUID-vkBindBufferMemory-buffer-01444 & VUID-VkMemoryDedicatedAllocateInfo-buffer-01436
            if (ahbProps.allocationSize != memReqs2.memoryRequirements.size) {
                vkDestroyBuffer(dev, vkBuf, nullptr);
                AHardwareBuffer_release(ahb);
                continue;
            }
            importInfo.pNext = &dedAlloc;
        }

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.pNext = &importInfo;
        allocInfo.allocationSize = ahbProps.allocationSize;
        allocInfo.memoryTypeIndex = chosenType;

        VkDeviceMemory devMem = VK_NULL_HANDLE;
        if (vkAllocateMemory(dev, &allocInfo, nullptr, &devMem) != VK_SUCCESS) {
            vkDestroyBuffer(dev, vkBuf, nullptr);
            AHardwareBuffer_release(ahb);
            continue;
        }

        if (vkBindBufferMemory(dev, vkBuf, devMem, 0) != VK_SUCCESS) {
            vkDestroyBuffer(dev, vkBuf, nullptr);
            vkFreeMemory(dev, devMem, nullptr);
            AHardwareBuffer_release(ahb);
            continue;
        }

        outBuf.handle = vkBuf;
        outBuf.allocation = VK_NULL_HANDLE;
        outBuf.externalMemory = devMem;
        outBuf.size = bci.size;
        outBuf.mapped = nullptr;
        outBuf.usesForeignQueue = ctx.GetCaps().supportsExternalMemoryForeign;
        if (debugName) {
            ctx.SetObjectName(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<uint64_t>(vkBuf), debugName);
        }
        if (outAhbHandle) {
            *outAhbHandle = ahb; // Caller owns this reference and releases via ReleaseExternalAhbHandle()
        } else {
            AHardwareBuffer_release(ahb);
        }
        return true;
    }
    return false;
#else
    (void)ctx; (void)byteSize; (void)usage; (void)debugName;
    return false;
#endif
}

void ReleaseExternalAhbHandle(void*& ahbHandle) {
#if defined(MNR_PLATFORM_ANDROID)
    if (ahbHandle) {
        AHardwareBuffer_release(static_cast<AHardwareBuffer*>(ahbHandle));
        ahbHandle = nullptr;
    }
#else
    ahbHandle = nullptr;
#endif
}

namespace {

GpuImage CreateMipmappedRgba8Image(VulkanContext& ctx, const std::vector<const uint8_t*>& layerPixels,
                                   uint32_t width, uint32_t height, bool isArray, bool srgb,
                                   const char* debugName) {
    GpuImage img{};
    if (layerPixels.empty() || width == 0 || height == 0) return img;

    const uint32_t layers = static_cast<uint32_t>(layerPixels.size());
    const VkFormat fmt = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;

    VkFormatProperties fmtProps{};
    vkGetPhysicalDeviceFormatProperties(ctx.GetPhysicalDevice(), fmt, &fmtProps);
    const bool canBlitMips = (fmtProps.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
                             (fmtProps.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                             (fmtProps.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT);
    const uint32_t mipLevels = (canBlitMips && width > 1 && height > 1)
                                   ? (static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(width, height))))) + 1u)
                                   : 1u;

    img.format = fmt;
    img.extent = {width, height};
    img.mipLevels = mipLevels;
    img.arrayLayers = layers;
    img.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    img.layout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {width, height, 1};
    ici.mipLevels = mipLevels;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    VkResult imgRc = vmaCreateImage(ctx.GetAllocator(), &ici, &aci, &img.handle, &img.allocation, nullptr);
    if (imgRc != VK_SUCCESS) {
        MNR_LOG_ERROR("CreateMipmappedRgba8Image(%s): vmaCreateImage failed (%s)", debugName ? debugName : "?", VkResultToString(imgRc));
        return GpuImage{};
    }

    VkImageViewCreateInfo iv{};
    iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv.image = img.handle;
    iv.viewType = isArray ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    iv.format = fmt;
    iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, layers};
    VkResult viewRc = vkCreateImageView(ctx.GetDevice(), &iv, nullptr, &img.view);
    if (viewRc != VK_SUCCESS) {
        MNR_LOG_ERROR("CreateMipmappedRgba8Image(%s): vkCreateImageView failed (%s)", debugName ? debugName : "?", VkResultToString(viewRc));
        DestroyImage(ctx, img);
        return GpuImage{};
    }
    if (debugName) {
        ctx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(img.handle), debugName);
    }

    const VkDeviceSize layerBytes = static_cast<VkDeviceSize>(width) * height * 4;
    const VkDeviceSize totalBytes = layerBytes * layers;
    GpuBuffer staging = CreateBuffer(ctx, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_CPU_ONLY, true, isArray ? "TexArrayStaging" : "TexStaging");
    if (!staging.IsValid() || !staging.mapped) {
        DestroyBuffer(ctx, staging);
        DestroyImage(ctx, img);
        return GpuImage{};
    }
    auto* dstPtr = static_cast<uint8_t*>(staging.mapped);
    for (uint32_t l = 0; l < layers; ++l) {
        std::memcpy(dstPtr + layerBytes * l, layerPixels[l], static_cast<size_t>(layerBytes));
    }
    vmaFlushAllocation(ctx.GetAllocator(), staging.allocation, 0, totalBytes);

    const bool uploadOk = ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        TransitionRawImage(cmd, img.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           mipLevels, layers);

        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
        region.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(cmd, staging.handle, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = img.handle;

        int32_t mipW = static_cast<int32_t>(width);
        int32_t mipH = static_cast<int32_t>(height);
        for (uint32_t m = 1; m < mipLevels; ++m) {
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1, 0, layers};
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);

            const int32_t nextW = std::max(1, mipW / 2);
            const int32_t nextH = std::max(1, mipH / 2);
            VkImageBlit blit{};
            blit.srcOffsets[1] = {mipW, mipH, 1};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, layers};
            blit.dstOffsets[1] = {nextW, nextH, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
            vkCmdBlitImage(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &barrier);

            mipW = nextW;
            mipH = nextH;
        }

        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mipLevels - 1, 1, 0, layers};
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
    });

    DestroyBuffer(ctx, staging);
    if (!uploadOk) {
        MNR_LOG_ERROR("CreateMipmappedRgba8Image(%s): GPU upload/mipmap submission failed", debugName ? debugName : "?");
        DestroyImage(ctx, img);
        return GpuImage{};
    }
    img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return img;
}

void UploadImage2DFromBytes(VulkanContext& ctx, GpuImage& dst, const void* bytes, VkDeviceSize byteSize,
                            const char* debugName) {
    if (!dst.IsValid() || !bytes || byteSize == 0) return;
    GpuBuffer staging = CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_CPU_ONLY, true, debugName);
    if (!staging.IsValid() || !staging.mapped) {
        DestroyBuffer(ctx, staging);
        return;
    }
    std::memcpy(staging.mapped, bytes, static_cast<size_t>(byteSize));
    vmaFlushAllocation(ctx.GetAllocator(), staging.allocation, 0, byteSize);

    if (!ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            TransitionImage(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {dst.extent.width, dst.extent.height, 1};
            vkCmdCopyBufferToImage(cmd, staging.handle, dst.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            TransitionImage(cmd, dst, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_ACCESS_SHADER_READ_BIT);
        })) {
        MNR_LOG_ERROR("UploadImage2DFromBytes(%s): GPU upload submission failed", debugName ? debugName : "?");
    }
    DestroyBuffer(ctx, staging);
}

} // namespace

GpuImage CreateTexture2DFromRGBA8(VulkanContext& ctx, const uint8_t* pixels, uint32_t width, uint32_t height,
                                  bool srgb, const char* debugName) {
    if (!pixels) return GpuImage{};
    return CreateMipmappedRgba8Image(ctx, {pixels}, width, height, false, srgb, debugName);
}

GpuImage CreateTexture2DArrayFromRGBA8(VulkanContext& ctx, const std::vector<const uint8_t*>& layerPixels,
                                       uint32_t width, uint32_t height, bool srgb, const char* debugName) {
    return CreateMipmappedRgba8Image(ctx, layerPixels, width, height, true, srgb, debugName);
}

void UploadImage2DRGBA16F(VulkanContext& ctx, GpuImage& dst, const float* rgbaFloats) {
    if (!dst.IsValid() || !rgbaFloats) return;
    const size_t numFloats = static_cast<size_t>(dst.extent.width) * dst.extent.height * 4;
    std::vector<uint16_t> halfData(numFloats);
    for (size_t i = 0; i < numFloats; ++i) {
        halfData[i] = glm::packHalf1x16(rgbaFloats[i]);
    }
    UploadImage2DFromBytes(ctx, dst, halfData.data(), numFloats * sizeof(uint16_t), "TriPlaneStaging16F");
}

void UploadImage2DRGBA8(VulkanContext& ctx, GpuImage& dst, const uint8_t* rgbaBytes) {
    if (!dst.IsValid() || !rgbaBytes) return;
    const VkDeviceSize byteSize = static_cast<VkDeviceSize>(dst.extent.width) * dst.extent.height * 4;
    UploadImage2DFromBytes(ctx, dst, rgbaBytes, byteSize, "LightmapStaging8U");
}

void DestroyImage(VulkanContext& ctx, GpuImage& img) {
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(ctx.GetDevice(), img.view, nullptr);
    }
    if (img.handle != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx.GetAllocator(), img.handle, img.allocation);
    }
    img = GpuImage{};
}

void TransitionRawImage(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                        VkImageLayout oldLayout, VkImageLayout newLayout,
                        VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                        VkPipelineStageFlags dstStage, VkAccessFlags dstAccess,
                        uint32_t mipLevels, uint32_t arrayLayers) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = aspect;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = mipLevels;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = arrayLayers;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;

    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void TransitionImage(VkCommandBuffer cmd, GpuImage& img, VkImageLayout newLayout,
                     VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    // Never elide GENERAL -> GENERAL transitions: consecutive storage compute/copy passes
    // still require an execution + memory barrier even when the layout stays GENERAL.
    if (img.layout == newLayout && newLayout != VK_IMAGE_LAYOUT_GENERAL) return;

    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkAccessFlags srcAccess = VK_ACCESS_MEMORY_WRITE_BIT;

    if (img.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        srcAccess = 0;
    } else if (img.layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        srcAccess = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    } else if (img.layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        srcAccess = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    } else if (img.layout == VK_IMAGE_LAYOUT_GENERAL) {
        srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
    } else if (img.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        srcAccess = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else if (img.layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        srcAccess = VK_ACCESS_TRANSFER_READ_BIT;
    } else if (img.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        srcStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        srcAccess = VK_ACCESS_SHADER_READ_BIT;
    }

    TransitionRawImage(cmd, img.handle, img.aspect, img.layout, newLayout,
                       srcStage, srcAccess, dstStage, dstAccess,
                       img.mipLevels, img.arrayLayers);
    img.layout = newLayout;
}

bool ReadbackImageRaw(VulkanContext& ctx, GpuImage& img, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) {
    outBytes.clear();
    if (!img.IsValid()) return false;
    VkDeviceSize totalBytes = static_cast<VkDeviceSize>(img.extent.width) * img.extent.height * bytesPerPixel;
    GpuBuffer staging = CreateBuffer(ctx, totalBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VMA_MEMORY_USAGE_GPU_TO_CPU, true, "ReadbackStaging");
    if (!staging.IsValid() || !staging.mapped) {
        DestroyBuffer(ctx, staging);
        return false;
    }

    VkImageLayout prevLayout = img.layout;
    const bool ok = ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        TransitionImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = img.aspect;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {img.extent.width, img.extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.handle, 1, &region);

        if (prevLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
            TransitionImage(cmd, img, prevLayout,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    });

    if (!ok) {
        MNR_LOG_ERROR("ReadbackImageRaw: GPU readback submission failed");
        DestroyBuffer(ctx, staging);
        return false;
    }

    outBytes.resize(static_cast<size_t>(totalBytes));
    vmaInvalidateAllocation(ctx.GetAllocator(), staging.allocation, 0, totalBytes);
    std::memcpy(outBytes.data(), staging.mapped, static_cast<size_t>(totalBytes));
    DestroyBuffer(ctx, staging);
    return true;
}

} // namespace mnr::rhi
