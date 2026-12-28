#pragma once

#include "core/Types.h"

#include <vk_mem_alloc.h>
#include <functional>
#include <string>
#include <vector>

namespace mnr {

struct HardwareCapabilities {
    std::string deviceName;
    std::string vendorName;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t apiVersion = 0;
    uint32_t driverVersion = 0;

    bool isMobileTileBased = false;
    bool supportsPortabilitySubset = false;
    bool supportsFloat16 = false;
    bool supportsInt8 = false;
    bool supportsStorage16Bit = false;
    bool supportsStorage8Bit = false;
    bool supportsSubgroupArithmetic = false;
    bool supportsSubgroupShuffle = false;
    bool supportsCooperativeMatrix = false;
    bool supportsCooperativeVector = false;
    bool supportsArmTensors = false;
    bool supportsArmDataGraph = false;
    bool supportsAndroidHardwareBuffer = false;
    bool supportsExternalMemoryForeign = false;
    bool supportsExternalMemoryHost = false;
    bool supportsAstcLdr = false;
    bool supportsEtc2 = false;
    bool supportsBc = false;
    bool supportsStorageImageExtendedFormats = false;
    bool supportsTimestampQueries = false;

    uint32_t subgroupSize = 32;
    uint32_t maxComputeSharedMemorySize = 16384;
    uint32_t maxComputeWorkGroupInvocations = 128;
    float timestampPeriodNs = 1.0f;

    std::string ToJson() const;
    void LogSummary() const;
};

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

    // Immediate one-shot command submission (staging uploads, layout transitions, readbacks)
    void ImmediateSubmit(const std::function<void(VkCommandBuffer)>& fn) const;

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
#if defined(MNR_PLATFORM_IOS)
    PFN_vkGetMemoryHostPointerPropertiesEXT GetPfnGetMemoryHostPointerProperties() const { return mPfnGetMemoryHostPointerProperties; }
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
#if defined(MNR_PLATFORM_IOS)
    PFN_vkGetMemoryHostPointerPropertiesEXT mPfnGetMemoryHostPointerProperties = nullptr;
#endif
    HardwareCapabilities mCaps;
};

} // namespace mnr
