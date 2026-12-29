#pragma once

#include "rhi/VulkanContext.h"
#include <vector>

namespace mnr {

class VulkanSwapchain {
public:
    bool Create(VulkanContext& ctx, uint32_t requestedWidth, uint32_t requestedHeight,
                bool vsync = true, VkResult* outResult = nullptr);
    void Destroy(VulkanContext& ctx);

    VkSwapchainKHR GetHandle() const { return mSwapchain; }
    VkFormat GetFormat() const { return mFormat; }
    VkExtent2D GetExtent() const { return mExtent; }
    uint32_t GetImageCount() const { return static_cast<uint32_t>(mImages.size()); }
    VkImage GetImage(uint32_t index) const { return mImages[index]; }
    VkImageView GetImageView(uint32_t index) const { return mImageViews[index]; }
    VkSurfaceTransformFlagBitsKHR GetPreTransform() const { return mPreTransform; }

private:
    VkSwapchainKHR mSwapchain = VK_NULL_HANDLE;
    VkFormat mFormat = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D mExtent{1280, 720};
    VkSurfaceTransformFlagBitsKHR mPreTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    std::vector<VkImage> mImages;
    std::vector<VkImageView> mImageViews;
};

} // namespace mnr
