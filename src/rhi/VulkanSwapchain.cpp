#include "rhi/VulkanSwapchain.h"
#include "core/Log.h"

#include <algorithm>

namespace mnr {

bool VulkanSwapchain::Create(VulkanContext& ctx, uint32_t requestedWidth, uint32_t requestedHeight,
                             bool vsync, VkResult* outResult) {
    if (outResult) *outResult = VK_SUCCESS;
    VkPhysicalDevice phys = ctx.GetPhysicalDevice();
    VkSurfaceKHR surface = ctx.GetSurface();
    if (surface == VK_NULL_HANDLE) {
        if (outResult) *outResult = VK_ERROR_SURFACE_LOST_KHR;
        return false;
    }

    VkSurfaceCapabilitiesKHR caps{};
    VkResult capsRc = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps);
    if (capsRc != VK_SUCCESS) {
        MNR_LOG_ERROR("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed: %s", VkResultToString(capsRc));
        if (outResult) *outResult = capsRc;
        return false;
    }

    uint32_t fmtCount = 0;
    VkResult fmtRc = vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, nullptr);
    if (fmtRc != VK_SUCCESS || fmtCount == 0) {
        MNR_LOG_ERROR("vkGetPhysicalDeviceSurfaceFormatsKHR failed or returned 0 formats (%s)", VkResultToString(fmtRc));
        if (outResult) *outResult = (fmtRc != VK_SUCCESS) ? fmtRc : VK_ERROR_INITIALIZATION_FAILED;
        return false;
    }
    std::vector<VkSurfaceFormatKHR> formats(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fmtCount, formats.data());

    // Prefer UNORM swapchain so CompositePass controls exact sRGB encoding consistently across Desktop/Android/iOS
    VkSurfaceFormatKHR chosenFmt = formats[0];
    for (const auto& f : formats) {
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFmt = f;
            break;
        }
    }

    uint32_t pmCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &pmCount, nullptr);
    std::vector<VkPresentModeKHR> presentModes(pmCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surface, &pmCount, presentModes.data());

    VkPresentModeKHR chosenPM = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync) {
        for (auto pm : presentModes) {
            if (pm == VK_PRESENT_MODE_MAILBOX_KHR) {
                chosenPM = pm;
                break;
            }
            if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) {
                chosenPM = pm;
            }
        }
    }

    VkExtent2D extent{};
    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0) {
        extent = caps.currentExtent;
    } else {
        extent.width = std::clamp(requestedWidth, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(requestedHeight, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) return false;

    uint32_t imgCount = std::max(caps.minImageCount + 1, 3u);
    if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) {
        imgCount = caps.maxImageCount;
    }

    // Mobile-friendly composite alpha selection (Android often requires INHERIT_BIT)
    VkCompositeAlphaFlagBitsKHR compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)) {
        if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
            compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
        } else if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR) {
            compositeAlpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
        }
    }

    // Use IDENTITY if supported; on mobile handle currentTransform gracefully
    mPreTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                        ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                        : caps.currentTransform;

    VkSwapchainKHR oldSwapchain = mSwapchain;

    VkSwapchainCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = surface;
    sci.minImageCount = imgCount;
    sci.imageFormat = chosenFmt.format;
    sci.imageColorSpace = chosenFmt.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    VkImageUsageFlags swapUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) {
        swapUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    sci.imageUsage = swapUsage;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = mPreTransform;
    sci.compositeAlpha = compositeAlpha;
    sci.presentMode = chosenPM;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = oldSwapchain;

    VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
    VkResult res = vkCreateSwapchainKHR(ctx.GetDevice(), &sci, nullptr, &newSwapchain);
    if (res != VK_SUCCESS) {
        MNR_LOG_ERROR("vkCreateSwapchainKHR failed: %s", VkResultToString(res));
        if (outResult) *outResult = res;
        // Vulkan spec: passing oldSwapchain retires it even on failure; destroy it so no acquire runs on a retired handle
        if (oldSwapchain != VK_NULL_HANDLE) {
            Destroy(ctx);
        }
        return false;
    }

    // Clean up old views & swapchain
    for (VkImageView v : mImageViews) {
        vkDestroyImageView(ctx.GetDevice(), v, nullptr);
    }
    mImageViews.clear();
    if (oldSwapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(ctx.GetDevice(), oldSwapchain, nullptr);
    }

    mSwapchain = newSwapchain;
    mFormat = chosenFmt.format;
    mExtent = extent;

    uint32_t actualCount = 0;
    VkResult imgRc = vkGetSwapchainImagesKHR(ctx.GetDevice(), mSwapchain, &actualCount, nullptr);
    if (imgRc != VK_SUCCESS || actualCount == 0) {
        MNR_LOG_ERROR("vkGetSwapchainImagesKHR failed: %s", VkResultToString(imgRc));
        if (outResult) *outResult = (imgRc != VK_SUCCESS) ? imgRc : VK_ERROR_INITIALIZATION_FAILED;
        Destroy(ctx);
        return false;
    }
    mImages.resize(actualCount);
    imgRc = vkGetSwapchainImagesKHR(ctx.GetDevice(), mSwapchain, &actualCount, mImages.data());
    if (imgRc != VK_SUCCESS) {
        MNR_LOG_ERROR("vkGetSwapchainImagesKHR data fetch failed: %s", VkResultToString(imgRc));
        if (outResult) *outResult = imgRc;
        Destroy(ctx);
        return false;
    }

    mImageViews.resize(actualCount, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < actualCount; ++i) {
        VkImageViewCreateInfo iv{};
        iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.image = mImages[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = mFormat;
        iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        iv.subresourceRange.baseMipLevel = 0;
        iv.subresourceRange.levelCount = 1;
        iv.subresourceRange.baseArrayLayer = 0;
        iv.subresourceRange.layerCount = 1;
        VkResult viewRc = vkCreateImageView(ctx.GetDevice(), &iv, nullptr, &mImageViews[i]);
        if (viewRc != VK_SUCCESS) {
            MNR_LOG_ERROR("vkCreateImageView for swapchain image %u failed: %s", i, VkResultToString(viewRc));
            if (outResult) *outResult = viewRc;
            Destroy(ctx);
            return false;
        }
    }

    MNR_LOG_INFO("Swapchain created: %ux%u (%u images, fmt=%d)", mExtent.width, mExtent.height, actualCount, mFormat);
    return true;
}

void VulkanSwapchain::Destroy(VulkanContext& ctx) {
    for (VkImageView v : mImageViews) {
        vkDestroyImageView(ctx.GetDevice(), v, nullptr);
    }
    mImageViews.clear();
    mImages.clear();
    if (mSwapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(ctx.GetDevice(), mSwapchain, nullptr);
        mSwapchain = VK_NULL_HANDLE;
    }
}

} // namespace mnr
