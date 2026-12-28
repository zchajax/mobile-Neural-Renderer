#define VMA_IMPLEMENTATION
#include "rhi/VulkanContext.h"
#include "core/Log.h"

#include <algorithm>
#include <cstring>
#include <sstream>

namespace mnr {

namespace {

const char* VendorIdToName(uint32_t vendorId) {
    switch (vendorId) {
        case 0x10DE: return "NVIDIA";
        case 0x1002: return "AMD";
        case 0x8086: return "Intel";
        case 0x5143: return "Qualcomm (Adreno)";
        case 0x13B5: return "ARM (Mali/Immortalis)";
        case 0x106B: return "Apple (Metal/MoltenVK)";
        case 0x1010: return "Imagination (PowerVR)";
        case 0x14E4: return "Broadcom";
        default: return "Unknown";
    }
}

bool IsMobileVendor(uint32_t vendorId) {
    return vendorId == 0x5143 || vendorId == 0x13B5 || vendorId == 0x106B || vendorId == 0x1010;
}

bool HasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

bool HasLayer(const std::vector<VkLayerProperties>& layers, const char* name) {
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) return true;
    }
    return false;
}

VKAPI_ATTR VkBool32 VKAPI_CALL DebugMessengerCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* /*userData*/) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        MNR_LOG_ERROR("[Vulkan Validation] %s", data->pMessage);
    } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        MNR_LOG_WARN("[Vulkan Validation] %s", data->pMessage);
    }
    return VK_FALSE;
}

} // namespace

std::string HardwareCapabilities::ToJson() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"deviceName\": \"" << deviceName << "\",\n"
        << "  \"vendorName\": \"" << vendorName << "\",\n"
        << "  \"vendorId\": " << vendorId << ",\n"
        << "  \"deviceId\": " << deviceId << ",\n"
        << "  \"vulkanApi\": \"" << VK_API_VERSION_MAJOR(apiVersion) << "."
        << VK_API_VERSION_MINOR(apiVersion) << "." << VK_API_VERSION_PATCH(apiVersion) << "\",\n"
        << "  \"isMobileTileBased\": " << (isMobileTileBased ? "true" : "false") << ",\n"
        << "  \"supportsPortabilitySubset\": " << (supportsPortabilitySubset ? "true" : "false") << ",\n"
        << "  \"supportsFloat16\": " << (supportsFloat16 ? "true" : "false") << ",\n"
        << "  \"supportsInt8\": " << (supportsInt8 ? "true" : "false") << ",\n"
        << "  \"supportsStorage16Bit\": " << (supportsStorage16Bit ? "true" : "false") << ",\n"
        << "  \"supportsStorage8Bit\": " << (supportsStorage8Bit ? "true" : "false") << ",\n"
        << "  \"supportsSubgroupArithmetic\": " << (supportsSubgroupArithmetic ? "true" : "false") << ",\n"
        << "  \"supportsSubgroupShuffle\": " << (supportsSubgroupShuffle ? "true" : "false") << ",\n"
        << "  \"supportsCooperativeMatrix\": " << (supportsCooperativeMatrix ? "true" : "false") << ",\n"
        << "  \"supportsCooperativeVector\": " << (supportsCooperativeVector ? "true" : "false") << ",\n"
        << "  \"supportsArmTensors\": " << (supportsArmTensors ? "true" : "false") << ",\n"
        << "  \"supportsArmDataGraph\": " << (supportsArmDataGraph ? "true" : "false") << ",\n"
        << "  \"supportsAndroidHardwareBuffer\": " << (supportsAndroidHardwareBuffer ? "true" : "false") << ",\n"
        << "  \"supportsExternalMemoryForeign\": " << (supportsExternalMemoryForeign ? "true" : "false") << ",\n"
        << "  \"supportsExternalMemoryHost\": " << (supportsExternalMemoryHost ? "true" : "false") << ",\n"
        << "  \"supportsAstcLdr\": " << (supportsAstcLdr ? "true" : "false") << ",\n"
        << "  \"supportsEtc2\": " << (supportsEtc2 ? "true" : "false") << ",\n"
        << "  \"supportsBc\": " << (supportsBc ? "true" : "false") << ",\n"
        << "  \"subgroupSize\": " << subgroupSize << ",\n"
        << "  \"maxComputeSharedMemorySize\": " << maxComputeSharedMemorySize << ",\n"
        << "  \"maxComputeWorkGroupInvocations\": " << maxComputeWorkGroupInvocations << ",\n"
        << "  \"timestampPeriodNs\": " << timestampPeriodNs << "\n"
        << "}\n";
    return oss.str();
}

void HardwareCapabilities::LogSummary() const {
    MNR_LOG_INFO("================ GPU & Neural Capability Report ================");
    MNR_LOG_INFO("GPU Device        : %s [%s] (TBDR=%s)",
                 deviceName.c_str(), vendorName.c_str(), isMobileTileBased ? "YES" : "NO");
    MNR_LOG_INFO("Vulkan API        : %u.%u.%u | SubgroupSize=%u | SharedMem=%u B",
                 VK_API_VERSION_MAJOR(apiVersion), VK_API_VERSION_MINOR(apiVersion),
                 VK_API_VERSION_PATCH(apiVersion), subgroupSize, maxComputeSharedMemorySize);
    MNR_LOG_INFO("Neural / ML Exts  : FP16=%d INT8=%d 16BitStorage=%d SubgroupArith=%d",
                 supportsFloat16, supportsInt8, supportsStorage16Bit, supportsSubgroupArithmetic);
    MNR_LOG_INFO("Advanced ML Exts  : CoopMatrix=%d CoopVector=%d ARM_Tensors=%d ARM_DataGraph=%d",
                 supportsCooperativeMatrix, supportsCooperativeVector,
                 supportsArmTensors, supportsArmDataGraph);
    MNR_LOG_INFO("Zero-Copy Interop : AHB=%d ForeignQueue=%d HostExtMem=%d | ASTC=%d ETC2=%d BC=%d",
                 supportsAndroidHardwareBuffer, supportsExternalMemoryForeign, supportsExternalMemoryHost,
                 supportsAstcLdr, supportsEtc2, supportsBc);
    MNR_LOG_INFO("================================================================");
}

VulkanContext::~VulkanContext() {
    Shutdown();
}

bool VulkanContext::Initialize(const VulkanInitParams& params) {
    mHeadless = params.headless;

    if (volkInitialize() != VK_SUCCESS) {
        MNR_LOG_ERROR("Failed to initialize volk (Vulkan loader not found).");
        return false;
    }

    if (!CreateInstance(params)) return false;

    if (!mHeadless && params.createSurfaceFn) {
        mSurface = params.createSurfaceFn(mInstance);
        if (mSurface == VK_NULL_HANDLE) {
            MNR_LOG_ERROR("Failed to create Vulkan window surface.");
            return false;
        }
    }

    if (!PickPhysicalDevice()) return false;
    if (!CreateDevice()) return false;
    if (!CreateAllocator()) return false;
    if (!CreateUploadContext()) return false;

    mCaps.LogSummary();
    return true;
}

bool VulkanContext::CreateInstance(const VulkanInitParams& params) {
    uint32_t extCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> availExts(extCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availExts.data());

    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availLayers.data());

    std::vector<const char*> enabledExts = params.extraInstanceExtensions;
    std::vector<const char*> enabledLayers;

    auto addExtIfAvailable = [&](const char* name) -> bool {
        if (HasExtension(availExts, name)) {
            if (std::find_if(enabledExts.begin(), enabledExts.end(),
                             [&](const char* s) { return std::strcmp(s, name) == 0; }) == enabledExts.end()) {
                enabledExts.push_back(name);
            }
            return true;
        }
        return false;
    };

    // Portability enumeration is required for MoltenVK on iOS / macOS
    VkInstanceCreateFlags flags = 0;
    if (addExtIfAvailable(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    addExtIfAvailable(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);

    if (addExtIfAvailable(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        mHasDebugUtils = true;
    }

#if defined(MNR_ENABLE_VALIDATION) && !defined(NDEBUG)
    if (params.enableValidation && HasLayer(availLayers, "VK_LAYER_KHRONOS_validation")) {
        enabledLayers.push_back("VK_LAYER_KHRONOS_validation");
        MNR_LOG_INFO("Vulkan validation layer enabled.");
    }
#endif

    // Check if Arm ML Emulation Layer is installed on desktop
    if (HasLayer(availLayers, "VK_LAYER_ARM_NG")) {
        MNR_LOG_INFO("Detected VK_LAYER_ARM_NG (Arm Neural Graphics ML Emulation Layer).");
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = params.appName.c_str();
    appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.pEngineName = "MobileNeuralRenderer";
    appInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    // Vulkan 1.1 baseline ensures broad Qualcomm Adreno, MediaTek Mali, and iOS MoltenVK compatibility
    appInfo.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.flags = flags;
    ci.pApplicationInfo = &appInfo;
    ci.enabledExtensionCount = static_cast<uint32_t>(enabledExts.size());
    ci.ppEnabledExtensionNames = enabledExts.data();
    ci.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
    ci.ppEnabledLayerNames = enabledLayers.data();

    VkResult res = vkCreateInstance(&ci, nullptr, &mInstance);
    if (res != VK_SUCCESS) {
        MNR_LOG_ERROR("vkCreateInstance failed: %s", VkResultToString(res));
        return false;
    }

    volkLoadInstance(mInstance);

    if (mHasDebugUtils) {
        mPfnCreateDebugUtilsMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(mInstance, "vkCreateDebugUtilsMessengerEXT"));
        mPfnDestroyDebugUtilsMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(mInstance, "vkDestroyDebugUtilsMessengerEXT"));
        mPfnCmdBeginDebugUtilsLabel = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
            vkGetInstanceProcAddr(mInstance, "vkCmdBeginDebugUtilsLabelEXT"));
        mPfnCmdEndDebugUtilsLabel = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
            vkGetInstanceProcAddr(mInstance, "vkCmdEndDebugUtilsLabelEXT"));
        mPfnSetDebugUtilsObjectName = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
            vkGetInstanceProcAddr(mInstance, "vkSetDebugUtilsObjectNameEXT"));
    }

    if (mHasDebugUtils && !enabledLayers.empty() && mPfnCreateDebugUtilsMessenger) {
        VkDebugUtilsMessengerCreateInfoEXT dbg{};
        dbg.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        dbg.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dbg.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                          VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dbg.pfnUserCallback = DebugMessengerCallback;
        mPfnCreateDebugUtilsMessenger(mInstance, &dbg, nullptr, &mDebugMessenger);
    }

    return true;
}

bool VulkanContext::PickPhysicalDevice() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(mInstance, &count, nullptr);
    if (count == 0) {
        MNR_LOG_ERROR("No Vulkan physical devices found.");
        return false;
    }

    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(mInstance, &count, devices.data());

    int bestScore = -1;
    VkPhysicalDevice bestDevice = VK_NULL_HANDLE;
    uint32_t bestQueueFamily = 0;

    for (VkPhysicalDevice dev : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(dev, &props);

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, queues.data());

        int chosenFamily = -1;
        for (uint32_t i = 0; i < qCount; ++i) {
            bool hasGfxCompute = (queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                                 (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT);
            if (!hasGfxCompute) continue;
            if (!mHeadless && mSurface != VK_NULL_HANDLE) {
                VkBool32 presentSupport = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, mSurface, &presentSupport);
                if (!presentSupport) continue;
            }
            chosenFamily = static_cast<int>(i);
            break;
        }
        if (chosenFamily < 0) continue;

        int score = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 500;
        else score += 100;

        if (score > bestScore) {
            bestScore = score;
            bestDevice = dev;
            bestQueueFamily = static_cast<uint32_t>(chosenFamily);
        }
    }

    if (bestDevice == VK_NULL_HANDLE) {
        MNR_LOG_ERROR("No suitable Vulkan physical device with Graphics+Compute support.");
        return false;
    }

    mPhysicalDevice = bestDevice;
    mGraphicsQueueFamily = bestQueueFamily;

    // Populate HardwareCapabilities
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(mPhysicalDevice, &props);

    mCaps.deviceName = props.deviceName;
    mCaps.vendorId = props.vendorID;
    mCaps.deviceId = props.deviceID;
    mCaps.vendorName = VendorIdToName(props.vendorID);
    mCaps.apiVersion = props.apiVersion;
    mCaps.driverVersion = props.driverVersion;
    mCaps.isMobileTileBased = IsMobileVendor(props.vendorID);
    mCaps.maxComputeSharedMemorySize = props.limits.maxComputeSharedMemorySize;
    mCaps.maxComputeWorkGroupInvocations = props.limits.maxComputeWorkGroupInvocations;
    mCaps.timestampPeriodNs = props.limits.timestampPeriod;

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(mPhysicalDevice, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> queues(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(mPhysicalDevice, &qCount, queues.data());
    mCaps.supportsTimestampQueries = (queues[mGraphicsQueueFamily].timestampValidBits > 0 &&
                                      props.limits.timestampPeriod > 0.0f);

    // Subgroup properties (Vulkan 1.1 core)
    VkPhysicalDeviceSubgroupProperties subgroupProps{};
    subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(mPhysicalDevice, &props2);

    mCaps.subgroupSize = subgroupProps.subgroupSize;
    mCaps.supportsSubgroupArithmetic = (subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
    mCaps.supportsSubgroupShuffle = (subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;

    // Enumerate device extensions for Mobile & Neural ML features
    uint32_t devExtCount = 0;
    vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &devExtCount, nullptr);
    std::vector<VkExtensionProperties> devExts(devExtCount);
    vkEnumerateDeviceExtensionProperties(mPhysicalDevice, nullptr, &devExtCount, devExts.data());

    mCaps.supportsPortabilitySubset = HasExtension(devExts, "VK_KHR_portability_subset");
    mCaps.supportsCooperativeMatrix = HasExtension(devExts, "VK_KHR_cooperative_matrix");
    mCaps.supportsCooperativeVector = HasExtension(devExts, "VK_NV_cooperative_vector") ||
                                      HasExtension(devExts, "VK_KHR_cooperative_vector");
    mCaps.supportsArmTensors = HasExtension(devExts, "VK_ARM_tensors");
    mCaps.supportsArmDataGraph = HasExtension(devExts, "VK_ARM_data_graph");
    // Only advertise external memory caps that CreateDevice() will actually enable on this platform
#if defined(VK_USE_PLATFORM_ANDROID_KHR)
    const bool hasForeignExt = HasExtension(devExts, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
    const bool hasAhbExt = HasExtension(devExts, VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
    mCaps.supportsAndroidHardwareBuffer = hasAhbExt && hasForeignExt;
    mCaps.supportsExternalMemoryForeign = mCaps.supportsAndroidHardwareBuffer;
#else
    mCaps.supportsAndroidHardwareBuffer = false;
    mCaps.supportsExternalMemoryForeign = false;
#endif
#if defined(MNR_PLATFORM_IOS)
    mCaps.supportsExternalMemoryHost = HasExtension(devExts, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
#else
    mCaps.supportsExternalMemoryHost = false;
#endif

    bool hasF16Int8Ext = HasExtension(devExts, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
    bool has16BitStorageExt = HasExtension(devExts, VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
    bool has8BitStorageExt = HasExtension(devExts, VK_KHR_8BIT_STORAGE_EXTENSION_NAME);

    VkPhysicalDeviceFloat16Int8FeaturesKHR f16Features{};
    f16Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT16_INT8_FEATURES_KHR;
    VkPhysicalDevice16BitStorageFeatures s16Features{};
    s16Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDevice8BitStorageFeatures s8Features{};
    s8Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;

    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    void** nextPtr = &feats2.pNext;
    if (hasF16Int8Ext) { *nextPtr = &f16Features; nextPtr = &f16Features.pNext; }
    if (has16BitStorageExt) { *nextPtr = &s16Features; nextPtr = &s16Features.pNext; }
    if (has8BitStorageExt) { *nextPtr = &s8Features; nextPtr = &s8Features.pNext; }
    vkGetPhysicalDeviceFeatures2(mPhysicalDevice, &feats2);

    mCaps.supportsFloat16 = hasF16Int8Ext && (f16Features.shaderFloat16 == VK_TRUE);
    mCaps.supportsInt8 = hasF16Int8Ext && (f16Features.shaderInt8 == VK_TRUE);
    mCaps.supportsStorage16Bit = has16BitStorageExt && (s16Features.storageBuffer16BitAccess == VK_TRUE);
    mCaps.supportsStorage8Bit = has8BitStorageExt && (s8Features.storageBuffer8BitAccess == VK_TRUE);
    mCaps.supportsAstcLdr = (feats2.features.textureCompressionASTC_LDR == VK_TRUE);
    mCaps.supportsEtc2 = (feats2.features.textureCompressionETC2 == VK_TRUE);
    mCaps.supportsBc = (feats2.features.textureCompressionBC == VK_TRUE);

    return true;
}

bool VulkanContext::CreateDevice() {
    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = mGraphicsQueueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &queuePriority;

    std::vector<const char*> enabledExts;
    if (!mHeadless) {
        enabledExts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    if (mCaps.supportsPortabilitySubset) {
        enabledExts.push_back("VK_KHR_portability_subset");
    }
#if defined(VK_USE_PLATFORM_ANDROID_KHR)
    if (mCaps.supportsAndroidHardwareBuffer) {
        enabledExts.push_back(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
        enabledExts.push_back(VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME);
    }
#endif
#if defined(MNR_PLATFORM_IOS)
    if (mCaps.supportsExternalMemoryHost) {
        enabledExts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    }
#endif

    VkPhysicalDeviceFloat16Int8FeaturesKHR f16Features{};
    f16Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT16_INT8_FEATURES_KHR;
    VkPhysicalDevice16BitStorageFeatures s16Features{};
    s16Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

    VkPhysicalDeviceFeatures2 enabledFeatures2{};
    enabledFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

    VkPhysicalDeviceFeatures supportedFeatures{};
    vkGetPhysicalDeviceFeatures(mPhysicalDevice, &supportedFeatures);
    if (supportedFeatures.samplerAnisotropy) {
        enabledFeatures2.features.samplerAnisotropy = VK_TRUE;
    }
    if (supportedFeatures.textureCompressionASTC_LDR) {
        enabledFeatures2.features.textureCompressionASTC_LDR = VK_TRUE;
        mCaps.supportsAstcLdr = true;
    } else {
        mCaps.supportsAstcLdr = false;
    }
    if (supportedFeatures.textureCompressionETC2) {
        enabledFeatures2.features.textureCompressionETC2 = VK_TRUE;
        mCaps.supportsEtc2 = true;
    } else {
        mCaps.supportsEtc2 = false;
    }
    if (supportedFeatures.textureCompressionBC) {
        enabledFeatures2.features.textureCompressionBC = VK_TRUE;
        mCaps.supportsBc = true;
    } else {
        mCaps.supportsBc = false;
    }
    if (supportedFeatures.shaderStorageImageExtendedFormats) {
        enabledFeatures2.features.shaderStorageImageExtendedFormats = VK_TRUE;
        mCaps.supportsStorageImageExtendedFormats = true;
    } else {
        mCaps.supportsStorageImageExtendedFormats = false;
    }

    void** nextPtr = &enabledFeatures2.pNext;
    if (mCaps.supportsFloat16 || mCaps.supportsInt8) {
        enabledExts.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        f16Features.shaderFloat16 = mCaps.supportsFloat16 ? VK_TRUE : VK_FALSE;
        f16Features.shaderInt8 = mCaps.supportsInt8 ? VK_TRUE : VK_FALSE;
        *nextPtr = &f16Features;
        nextPtr = &f16Features.pNext;
    }
    if (mCaps.supportsStorage16Bit) {
        enabledExts.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
        s16Features.storageBuffer16BitAccess = VK_TRUE;
        *nextPtr = &s16Features;
        nextPtr = &s16Features.pNext;
    }

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &enabledFeatures2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enabledExts.size());
    dci.ppEnabledExtensionNames = enabledExts.data();

    VkResult res = vkCreateDevice(mPhysicalDevice, &dci, nullptr, &mDevice);
    if (res != VK_SUCCESS) {
        MNR_LOG_ERROR("vkCreateDevice failed: %s", VkResultToString(res));
        return false;
    }

    volkLoadDevice(mDevice);
#if defined(VK_USE_PLATFORM_ANDROID_KHR)
    if (mCaps.supportsAndroidHardwareBuffer) {
        mPfnGetAhbProperties = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
            vkGetDeviceProcAddr(mDevice, "vkGetAndroidHardwareBufferPropertiesANDROID"));
        mPfnGetMemoryAhb = reinterpret_cast<PFN_vkGetMemoryAndroidHardwareBufferANDROID>(
            vkGetDeviceProcAddr(mDevice, "vkGetMemoryAndroidHardwareBufferANDROID"));
        if (!mPfnGetAhbProperties) {
            MNR_LOG_WARN("VK_ANDROID_external_memory_android_hardware_buffer enabled but vkGetAndroidHardwareBufferPropertiesANDROID unavailable; disabling AHB path.");
            mCaps.supportsAndroidHardwareBuffer = false;
            mCaps.supportsExternalMemoryForeign = false;
        }
    }
#endif
#if defined(MNR_PLATFORM_IOS)
    if (mCaps.supportsExternalMemoryHost) {
        mPfnGetMemoryHostPointerProperties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            vkGetDeviceProcAddr(mDevice, "vkGetMemoryHostPointerPropertiesEXT"));
        if (!mPfnGetMemoryHostPointerProperties) {
            mCaps.supportsExternalMemoryHost = false;
        }
    }
#endif
    vkGetDeviceQueue(mDevice, mGraphicsQueueFamily, 0, &mGraphicsQueue);
    return true;
}

bool VulkanContext::CreateAllocator() {
    VmaVulkanFunctions vmaFuncs{};
    vmaFuncs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vmaFuncs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    vmaFuncs.vkGetPhysicalDeviceProperties = vkGetPhysicalDeviceProperties;
    vmaFuncs.vkGetPhysicalDeviceMemoryProperties = vkGetPhysicalDeviceMemoryProperties;
    vmaFuncs.vkAllocateMemory = vkAllocateMemory;
    vmaFuncs.vkFreeMemory = vkFreeMemory;
    vmaFuncs.vkMapMemory = vkMapMemory;
    vmaFuncs.vkUnmapMemory = vkUnmapMemory;
    vmaFuncs.vkFlushMappedMemoryRanges = vkFlushMappedMemoryRanges;
    vmaFuncs.vkInvalidateMappedMemoryRanges = vkInvalidateMappedMemoryRanges;
    vmaFuncs.vkBindBufferMemory = vkBindBufferMemory;
    vmaFuncs.vkBindImageMemory = vkBindImageMemory;
    vmaFuncs.vkGetBufferMemoryRequirements = vkGetBufferMemoryRequirements;
    vmaFuncs.vkGetImageMemoryRequirements = vkGetImageMemoryRequirements;
    vmaFuncs.vkCreateBuffer = vkCreateBuffer;
    vmaFuncs.vkDestroyBuffer = vkDestroyBuffer;
    vmaFuncs.vkCreateImage = vkCreateImage;
    vmaFuncs.vkDestroyImage = vkDestroyImage;
    vmaFuncs.vkCmdCopyBuffer = vkCmdCopyBuffer;
    vmaFuncs.vkGetBufferMemoryRequirements2KHR = vkGetBufferMemoryRequirements2;
    vmaFuncs.vkGetImageMemoryRequirements2KHR = vkGetImageMemoryRequirements2;
    vmaFuncs.vkBindBufferMemory2KHR = vkBindBufferMemory2;
    vmaFuncs.vkBindImageMemory2KHR = vkBindImageMemory2;
    vmaFuncs.vkGetPhysicalDeviceMemoryProperties2KHR = vkGetPhysicalDeviceMemoryProperties2;

    VmaAllocatorCreateInfo aci{};
    aci.physicalDevice = mPhysicalDevice;
    aci.device = mDevice;
    aci.instance = mInstance;
    aci.vulkanApiVersion = VK_API_VERSION_1_1;
    aci.pVulkanFunctions = &vmaFuncs;

    VkResult res = vmaCreateAllocator(&aci, &mAllocator);
    if (res != VK_SUCCESS) {
        MNR_LOG_ERROR("vmaCreateAllocator failed: %s", VkResultToString(res));
        return false;
    }
    return true;
}

bool VulkanContext::CreateUploadContext() {
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = mGraphicsQueueFamily;
    MNR_VK_CHECK(vkCreateCommandPool(mDevice, &pci, nullptr, &mUploadPool));

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    MNR_VK_CHECK(vkCreateFence(mDevice, &fci, nullptr, &mUploadFence));
    return true;
}

void VulkanContext::ImmediateSubmit(const std::function<void(VkCommandBuffer)>& fn) const {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = mUploadPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkAllocateCommandBuffers(mDevice, &ai, &cmd));

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    MNR_VK_CHECK(vkBeginCommandBuffer(cmd, &bi));

    fn(cmd);

    MNR_VK_CHECK(vkEndCommandBuffer(cmd));

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    MNR_VK_CHECK(vkQueueSubmit(mGraphicsQueue, 1, &si, mUploadFence));
    MNR_VK_CHECK(vkWaitForFences(mDevice, 1, &mUploadFence, VK_TRUE, UINT64_MAX));
    MNR_VK_CHECK(vkResetFences(mDevice, 1, &mUploadFence));

    vkFreeCommandBuffers(mDevice, mUploadPool, 1, &cmd);
}

void VulkanContext::BeginDebugLabel(VkCommandBuffer cmd, const char* label, const glm::vec4& color) const {
    if (!mHasDebugUtils || !mPfnCmdBeginDebugUtilsLabel) return;
    VkDebugUtilsLabelEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    info.pLabelName = label;
    info.color[0] = color.r;
    info.color[1] = color.g;
    info.color[2] = color.b;
    info.color[3] = color.a;
    mPfnCmdBeginDebugUtilsLabel(cmd, &info);
}

void VulkanContext::EndDebugLabel(VkCommandBuffer cmd) const {
    if (!mHasDebugUtils || !mPfnCmdEndDebugUtilsLabel) return;
    mPfnCmdEndDebugUtilsLabel(cmd);
}

void VulkanContext::SetObjectName(VkObjectType type, uint64_t handle, const char* name) const {
    if (!mHasDebugUtils || !mPfnSetDebugUtilsObjectName || !name) return;
    VkDebugUtilsObjectNameInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = name;
    mPfnSetDebugUtilsObjectName(mDevice, &info);
}

void VulkanContext::SetSurface(VkSurfaceKHR newSurface) {
    if (mSurface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(mInstance, mSurface, nullptr);
    }
    mSurface = newSurface;
}

void VulkanContext::WaitIdle() const {
    if (mDevice != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(mDevice);
    }
}

void VulkanContext::Shutdown() {
    if (mDevice != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(mDevice);
    }
    if (mUploadFence != VK_NULL_HANDLE) {
        vkDestroyFence(mDevice, mUploadFence, nullptr);
        mUploadFence = VK_NULL_HANDLE;
    }
    if (mUploadPool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(mDevice, mUploadPool, nullptr);
        mUploadPool = VK_NULL_HANDLE;
    }
    if (mAllocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(mAllocator);
        mAllocator = VK_NULL_HANDLE;
    }
    if (mDevice != VK_NULL_HANDLE) {
        vkDestroyDevice(mDevice, nullptr);
        mDevice = VK_NULL_HANDLE;
    }
    if (mSurface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(mInstance, mSurface, nullptr);
        mSurface = VK_NULL_HANDLE;
    }
    if (mDebugMessenger != VK_NULL_HANDLE && mPfnDestroyDebugUtilsMessenger) {
        mPfnDestroyDebugUtilsMessenger(mInstance, mDebugMessenger, nullptr);
        mDebugMessenger = VK_NULL_HANDLE;
    }
    mPfnCreateDebugUtilsMessenger = nullptr;
    mPfnDestroyDebugUtilsMessenger = nullptr;
    mPfnCmdBeginDebugUtilsLabel = nullptr;
    mPfnCmdEndDebugUtilsLabel = nullptr;
    mPfnSetDebugUtilsObjectName = nullptr;
#if defined(VK_USE_PLATFORM_ANDROID_KHR)
    mPfnGetAhbProperties = nullptr;
    mPfnGetMemoryAhb = nullptr;
#endif
#if defined(MNR_PLATFORM_IOS)
    mPfnGetMemoryHostPointerProperties = nullptr;
#endif
    if (mInstance != VK_NULL_HANDLE) {
        vkDestroyInstance(mInstance, nullptr);
        mInstance = VK_NULL_HANDLE;
    }
}

} // namespace mnr
