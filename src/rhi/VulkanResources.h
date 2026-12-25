#pragma once

#include "rhi/VulkanContext.h"
#include <vector>

namespace mnr {

struct GpuBuffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceMemory externalMemory = VK_NULL_HANDLE; // Non-null for AHardwareBuffer / IOSurface zero-copy buffers
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool usesForeignQueue = false; // True only for AHB buffers requiring VK_QUEUE_FAMILY_FOREIGN_EXT ownership transfer

    bool IsValid() const { return handle != VK_NULL_HANDLE; }
    bool IsExternalMemory() const { return externalMemory != VK_NULL_HANDLE; }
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

// Zero-copy cross-accelerator shared neural tensor buffers:
// - Android: allocates AHARDWAREBUFFER_FORMAT_BLOB and imports it into a Vulkan SSBO via
//            VK_ANDROID_external_memory_android_hardware_buffer (shared directly with NNAPI / QNN / Neuron).
// - iOS:     allocates a 64-byte-aligned IOSurface imported into MoltenVK via VK_EXT_external_memory_host
//            (shared directly with CoreML ANE CVPixelBuffer / MLMultiArray).
// Returns false if unsupported on this platform/driver (caller falls back to VMA host-mapped SSBO).
bool CreateExternalAhbBuffer(VulkanContext& ctx, VkDeviceSize byteSize, VkBufferUsageFlags usage,
                             GpuBuffer& outBuf, void** outAhbHandle, const char* debugName = nullptr);
void ReleaseExternalAhbHandle(void*& ahbHandle);

bool CreateExternalIosSurfaceBuffer(VulkanContext& ctx, VkDeviceSize byteSize, VkBufferUsageFlags usage,
                                    GpuBuffer& outBuf, void** outIoSurfaceHandle, const char* debugName = nullptr);
void ReleaseExternalIosSurfaceHandle(void*& ioSurfaceHandle);

GpuImage CreateImage2D(VulkanContext& ctx, uint32_t width, uint32_t height, VkFormat format,
                       VkImageUsageFlags usage, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                       const char* debugName = nullptr);

GpuImage CreateCubemap(VulkanContext& ctx, uint32_t size, uint32_t mipLevels, VkFormat format,
                       VkImageUsageFlags usage, const char* debugName = nullptr);

GpuImage CreateTexture2DFromRGBA8(VulkanContext& ctx, const uint8_t* pixels, uint32_t width, uint32_t height,
                                  bool srgb = true, const char* debugName = nullptr);

struct AstcMipLevelData {
    uint32_t width = 0;
    uint32_t height = 0;
    const uint8_t* bytes = nullptr;
    size_t byteSize = 0;
};

// Create a mipmapped 2D Texture Array from N layers of RGBA8 pixels (used for multi-channel PBR arrays & NTC cache)
GpuImage CreateTexture2DArrayFromRGBA8(VulkanContext& ctx, const std::vector<const uint8_t*>& layerPixels,
                                       uint32_t width, uint32_t height, bool srgb = true,
                                       const char* debugName = nullptr);

// Create a native hardware-compressed ASTC 4x4 or 6x6 mipmapped 2D Texture Array (mobile Mali/Adreno/Apple)
GpuImage CreateTexture2DArrayFromAstc(VulkanContext& ctx,
                                      const std::vector<std::vector<AstcMipLevelData>>& layerMips,
                                      uint32_t width, uint32_t height, uint32_t blockW, uint32_t blockH,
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
