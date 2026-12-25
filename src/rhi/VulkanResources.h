#pragma once

#include "rhi/VulkanContext.h"
#include <vector>

namespace mnr {

struct GpuBuffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;

    bool IsValid() const { return handle != VK_NULL_HANDLE; }
};

struct GpuImage {
    VkImage handle = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{0, 0};
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;

    bool IsValid() const { return handle != VK_NULL_HANDLE; }
};

namespace rhi {

GpuBuffer CreateBuffer(VulkanContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                       VmaMemoryUsage memUsage, bool persistentlyMapped = false, const char* debugName = nullptr);

GpuBuffer CreateDeviceBufferWithData(VulkanContext& ctx, const void* data, VkDeviceSize size,
                                     VkBufferUsageFlags usage, const char* debugName = nullptr);

void UpdateBuffer(VulkanContext& ctx, GpuBuffer& dst, const void* data, VkDeviceSize size);

void DestroyBuffer(VulkanContext& ctx, GpuBuffer& buf);

GpuImage CreateImage2D(VulkanContext& ctx, uint32_t width, uint32_t height, VkFormat format,
                       VkImageUsageFlags usage, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                       const char* debugName = nullptr);

GpuImage CreateCubemap(VulkanContext& ctx, uint32_t size, uint32_t mipLevels, VkFormat format,
                       VkImageUsageFlags usage, const char* debugName = nullptr);

GpuImage CreateTexture2DFromRGBA8(VulkanContext& ctx, const uint8_t* pixels, uint32_t width, uint32_t height,
                                  bool srgb = true, const char* debugName = nullptr);

// Upload interleaved float32 RGBA data (size = width * height * 4) as compact FP16 (RGBA16F) into an existing 2D image
void UploadImage2DRGBA16F(VulkanContext& ctx, GpuImage& dst, const float* rgbaFloats);

// Upload interleaved uint8 RGBA data (size = width * height * 4) into an existing RGBA8_UNORM 2D image
void UploadImage2DRGBA8(VulkanContext& ctx, GpuImage& dst, const uint8_t* rgbaBytes);

void DestroyImage(VulkanContext& ctx, GpuImage& img);

void TransitionImage(VkCommandBuffer cmd, GpuImage& img, VkImageLayout newLayout,
                     VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                     VkAccessFlags dstAccess = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);

void TransitionRawImage(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                        VkImageLayout oldLayout, VkImageLayout newLayout,
                        VkPipelineStageFlags srcStage, VkAccessFlags srcAccess,
                        VkPipelineStageFlags dstStage, VkAccessFlags dstAccess,
                        uint32_t mipLevels = 1, uint32_t arrayLayers = 1);

VkSampler CreateSampler(VulkanContext& ctx, VkFilter filter = VK_FILTER_LINEAR,
                        VkSamplerAddressMode addressMode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

VkSampler CreateShadowSampler(VulkanContext& ctx);

// GPU -> CPU readback helpers for DatasetDumper and headless screenshots
bool ReadbackImageRaw(VulkanContext& ctx, GpuImage& img, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes);

} // namespace rhi
} // namespace mnr
