#include "rhi/VulkanResources.h"
#include "core/Log.h"

#include <cstring>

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
        aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    }

    VmaAllocationInfo allocInfo{};
    MNR_VK_CHECK(vmaCreateBuffer(ctx.GetAllocator(), &bci, &aci, &buf.handle, &buf.allocation, &allocInfo));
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
    GpuBuffer staging = CreateBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_CPU_ONLY, true, "StagingUpload");
    std::memcpy(staging.mapped, data, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.GetAllocator(), staging.allocation, 0, size);

    GpuBuffer deviceBuf = CreateBuffer(ctx, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VMA_MEMORY_USAGE_GPU_ONLY, false, debugName);

    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{};
        copy.size = size;
        vkCmdCopyBuffer(cmd, staging.handle, deviceBuf.handle, 1, &copy);
    });

    DestroyBuffer(ctx, staging);
    return deviceBuf;
}

void UpdateBuffer(VulkanContext& ctx, GpuBuffer& dst, const void* data, VkDeviceSize size) {
    if (dst.mapped) {
        std::memcpy(dst.mapped, data, static_cast<size_t>(size));
        vmaFlushAllocation(ctx.GetAllocator(), dst.allocation, 0, size);
        return;
    }
    GpuBuffer staging = CreateBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_CPU_ONLY, true, "StagingUpdate");
    std::memcpy(staging.mapped, data, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.GetAllocator(), staging.allocation, 0, size);

    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{};
        copy.size = size;
        vkCmdCopyBuffer(cmd, staging.handle, dst.handle, 1, &copy);
    });

    DestroyBuffer(ctx, staging);
}

void DestroyBuffer(VulkanContext& ctx, GpuBuffer& buf) {
    if (buf.handle != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.GetAllocator(), buf.handle, buf.allocation);
        buf = GpuBuffer{};
    }
}

GpuImage CreateImage2D(VulkanContext& ctx, uint32_t width, uint32_t height, VkFormat format,
                       VkImageUsageFlags usage, VkImageAspectFlags aspect, const char* debugName) {
    GpuImage img{};
    img.format = format;
    img.extent = {width, height};
    img.aspect = aspect;
    img.layout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    MNR_VK_CHECK(vmaCreateImage(ctx.GetAllocator(), &ici, &aci, &img.handle, &img.allocation, nullptr));

    VkImageViewCreateInfo iv{};
    iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv.image = img.handle;
    iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
    iv.format = format;
    iv.subresourceRange.aspectMask = aspect;
    iv.subresourceRange.baseMipLevel = 0;
    iv.subresourceRange.levelCount = 1;
    iv.subresourceRange.baseArrayLayer = 0;
    iv.subresourceRange.layerCount = 1;
    MNR_VK_CHECK(vkCreateImageView(ctx.GetDevice(), &iv, nullptr, &img.view));

    if (debugName) {
        ctx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(img.handle), debugName);
    }
    return img;
}

GpuImage CreateTexture2DFromRGBA8(VulkanContext& ctx, const uint8_t* pixels, uint32_t width, uint32_t height,
                                  bool srgb, const char* debugName) {
    VkFormat fmt = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    GpuImage img = CreateImage2D(ctx, width, height, fmt,
                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT, debugName);

    VkDeviceSize byteSize = static_cast<VkDeviceSize>(width) * height * 4;
    GpuBuffer staging = CreateBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                     VMA_MEMORY_USAGE_CPU_ONLY, true, "TexStaging");
    std::memcpy(staging.mapped, pixels, static_cast<size_t>(byteSize));
    vmaFlushAllocation(ctx.GetAllocator(), staging.allocation, 0, byteSize);

    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        TransitionImage(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(cmd, staging.handle, img.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        TransitionImage(cmd, img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_SHADER_READ_BIT);
    });

    DestroyBuffer(ctx, staging);
    return img;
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
                        VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = aspect;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;

    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void TransitionImage(VkCommandBuffer cmd, GpuImage& img, VkImageLayout newLayout,
                     VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    if (img.layout == newLayout) return;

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
                       srcStage, srcAccess, dstStage, dstAccess);
    img.layout = newLayout;
}

VkSampler CreateSampler(VulkanContext& ctx, VkFilter filter, VkSamplerAddressMode addressMode) {
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = filter;
    sci.minFilter = filter;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = addressMode;
    sci.addressModeV = addressMode;
    sci.addressModeW = addressMode;
    sci.maxLod = 1.0f;

    VkSampler sampler = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateSampler(ctx.GetDevice(), &sci, nullptr, &sampler));
    return sampler;
}

bool ReadbackImageRaw(VulkanContext& ctx, GpuImage& img, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) {
    if (!img.IsValid()) return false;
    VkDeviceSize totalBytes = static_cast<VkDeviceSize>(img.extent.width) * img.extent.height * bytesPerPixel;
    outBytes.resize(static_cast<size_t>(totalBytes));

    GpuBuffer staging = CreateBuffer(ctx, totalBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VMA_MEMORY_USAGE_GPU_TO_CPU, true, "ReadbackStaging");

    VkImageLayout prevLayout = img.layout;
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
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

    vmaInvalidateAllocation(ctx.GetAllocator(), staging.allocation, 0, totalBytes);
    std::memcpy(outBytes.data(), staging.mapped, static_cast<size_t>(totalBytes));
    DestroyBuffer(ctx, staging);
    return true;
}

} // namespace mnr::rhi
