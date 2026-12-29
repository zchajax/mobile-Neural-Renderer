#pragma once

#include "rhi/Rhi.h"

#include <memory>

namespace mnr::rhi {

// Native Apple Metal 2.4+ (iOS 15+ / Apple Silicon) RHI Backend
// - Uses Tier-2 Argument Buffers ([[buffer(0..3)]], [[id(b)]]) matching SPIRV-Cross MSL 2.4 ABI
// - PushConstants via setBytes at kMetalPushConstantBufferIndex (29)
// - VertexBuffers at kMetalVertexBufferBaseIndex (30)
// - True zero-copy IOSurface -> MTLBuffer for Apple CoreML ANE neural inference
// - Zero MoltenVK or Vulkan SDK dependency!
std::unique_ptr<IRhiDevice> CreateMetalRhiDevice();

} // namespace mnr::rhi
