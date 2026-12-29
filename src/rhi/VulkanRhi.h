#pragma once

#include "rhi/Rhi.h"

#include <memory>

namespace mnr::rhi {

// Native Vulkan 1.1+ RHI backend factory (Desktop Windows/Linux & Android).
// Internal implementation is modularized under src/rhi/vulkan/.
std::unique_ptr<IRhiDevice> CreateVulkanRhiDevice();

} // namespace mnr::rhi
