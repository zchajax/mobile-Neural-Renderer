#pragma once

#include "core/Types.h"
#include "rhi/RhiTypes.h"
#include "rhi/VulkanCommon.h"

#include <vk_mem_alloc.h>
#include <functional>
#include <string>
#include <vector>

namespace mnr {

using HardwareCapabilities = rhi::HardwareCapabilities;

struct VulkanInitParams {
    std::string appName = "MobileNeuralRenderer";
    bool headless = false;
    bool enableValidation = true;
    std::vector<const char*> extraInstanceExtensions;
    // Factory to create VkSurfaceKHR after VkInstance creation (null if headless)
    std::function<VkSurfaceKHR(VkInstance)> createSurfaceFn;
};

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    bool Initialize(const VulkanInitParams& params);
    void Shutdown();
    void WaitIdle() const;

    // Immediate one-shot command submission (staging uploads, layout transitions, readbacks); returns false on GPU error
    bool ImmediateSubmit(const std::function<void(VkCommandBuffer)>& fn) const;

    // RenderDoc / Nsight / Snapdragon Profiler debug markers
    void BeginDebugLabel(VkCommandBuffer cmd, const char* label, const glm::vec4& color = {0.2f, 0.7f, 0.9f, 1.0f}) const;
    void EndDebugLabel(VkCommandBuffer cmd) const;
    void SetObjectName(VkObjectType type, uint64_t handle, const char* name) const;

    VkInstance GetInstance() const { return mInstance; }
    VkPhysicalDevice GetPhysicalDevice() const { return mPhysicalDevice; }
    VkDevice GetDevice() const { return mDevice; }
    VkSurfaceKHR GetSurface() const { return mSurface; }
    VkQueue GetGraphicsQueue() const { return mGraphicsQueue; }
    uint32_t GetGraphicsQueueFamily() const { return mGraphicsQueueFamily; }
    VmaAllocator GetAllocator() const { return mAllocator; }
    const HardwareCapabilities& GetCaps() const { return mCaps; }
    bool IsHeadless() const { return mHeadless; }
    bool HasDebugUtils() const { return mHasDebugUtils; }

#if defined(VK_USE_PLATFORM_ANDROID_KHR)
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID GetPfnGetAhbProperties() const { return mPfnGetAhbProperties; }
    PFN_vkGetMemoryAndroidHardwareBufferANDROID GetPfnGetMemoryAhb() const { return mPfnGetMemoryAhb; }
#endif

    // Recreate surface on Android resume (APP_CMD_INIT_WINDOW)
    void SetSurface(VkSurfaceKHR newSurface);

private:
    bool CreateInstance(const VulkanInitParams& params);
    bool PickPhysicalDevice();
    bool CreateDevice();
    bool CreateAllocator();
    bool CreateUploadContext();

    VkInstance mInstance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT mDebugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR mSurface = VK_NULL_HANDLE;
    VkPhysicalDevice mPhysicalDevice = VK_NULL_HANDLE;
    VkDevice mDevice = VK_NULL_HANDLE;
    VkQueue mGraphicsQueue = VK_NULL_HANDLE;
    uint32_t mGraphicsQueueFamily = 0;
    VmaAllocator mAllocator = VK_NULL_HANDLE;

    VkCommandPool mUploadPool = VK_NULL_HANDLE;
    VkFence mUploadFence = VK_NULL_HANDLE;

    bool mHeadless = false;
    bool mHasDebugUtils = false;
    PFN_vkCreateDebugUtilsMessengerEXT mPfnCreateDebugUtilsMessenger = nullptr;
    PFN_vkDestroyDebugUtilsMessengerEXT mPfnDestroyDebugUtilsMessenger = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT mPfnCmdBeginDebugUtilsLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT mPfnCmdEndDebugUtilsLabel = nullptr;
    PFN_vkSetDebugUtilsObjectNameEXT mPfnSetDebugUtilsObjectName = nullptr;
#if defined(VK_USE_PLATFORM_ANDROID_KHR)
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID mPfnGetAhbProperties = nullptr;
    PFN_vkGetMemoryAndroidHardwareBufferANDROID mPfnGetMemoryAhb = nullptr;
#endif
    HardwareCapabilities mCaps;
};

} // namespace mnr
