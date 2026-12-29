#pragma once

#include <cstdlib>
#include <volk.h>
#include "core/Log.h"

namespace mnr {

inline const char* VkResultToString(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
        case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
        default: return "VK_RESULT_UNKNOWN";
    }
}

} // namespace mnr

#define MNR_VK_CHECK(expr)                                                                 \
    do {                                                                                   \
        VkResult _mnr_res = (expr);                                                        \
        if (_mnr_res != VK_SUCCESS) {                                                      \
            mnr::LogError("Vulkan error %s (%d) at %s:%d in %s",                           \
                          mnr::VkResultToString(_mnr_res), static_cast<int>(_mnr_res),     \
                          __FILE__, __LINE__, #expr);                                      \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)
