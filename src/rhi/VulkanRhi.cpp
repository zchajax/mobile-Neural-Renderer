#include "rhi/VulkanRhi.h"
#include "rhi/VulkanPipeline.h"
#include "core/Log.h"

#if defined(MNR_PLATFORM_DESKTOP)
#include <GLFW/glfw3.h>
#endif

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#include <imgui_impl_vulkan.h>
#if defined(MNR_PLATFORM_DESKTOP)
#include <imgui_impl_glfw.h>
#elif defined(MNR_PLATFORM_ANDROID)
#include <imgui_impl_android.h>
#endif
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>

namespace mnr::rhi {

namespace {

inline size_t HashCombine(size_t h, size_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

FrameStatus VkResultToFrameStatus(VkResult rc) {
    if (rc == VK_SUCCESS || rc == VK_SUBOPTIMAL_KHR) return FrameStatus::Ready;
    if (rc == VK_ERROR_SURFACE_LOST_KHR) return FrameStatus::SurfaceLost;
    if (rc == VK_ERROR_DEVICE_LOST) return FrameStatus::DeviceLost;
    if (rc == VK_ERROR_OUT_OF_DATE_KHR) return FrameStatus::Retry;
    return FrameStatus::Retry;
}

VkImageMemoryBarrier MakeImageBarrier(VkImage img, VkImageAspectFlags aspect,
                                      uint32_t baseMip, uint32_t mipCount, uint32_t layerCount,
                                      VkImageLayout oldLayout, VkImageLayout newLayout,
                                      VkAccessFlags srcAccess, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspect, baseMip, mipCount, 0, layerCount};
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    return b;
}

VkBufferUsageFlags ToVkBufferUsage(BufferUsage u) {
    VkBufferUsageFlags f = 0;
    if (HasFlag(u, BufferUsage::Vertex))      f |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (HasFlag(u, BufferUsage::Index))       f |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (HasFlag(u, BufferUsage::Uniform))     f |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (HasFlag(u, BufferUsage::Storage))     f |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (HasFlag(u, BufferUsage::TransferSrc)) f |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (HasFlag(u, BufferUsage::TransferDst)) f |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (HasFlag(u, BufferUsage::Indirect))    f |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    return f;
}

VmaMemoryUsage ToVmaMemoryUsage(MemoryUsage m) {
    switch (m) {
        case MemoryUsage::CpuToGpu: return VMA_MEMORY_USAGE_CPU_TO_GPU;
        case MemoryUsage::GpuToCpu: return VMA_MEMORY_USAGE_GPU_TO_CPU;
        case MemoryUsage::GpuOnly:
        default:                    return VMA_MEMORY_USAGE_GPU_ONLY;
    }
}

VkImageUsageFlags ToVkImageUsage(TextureUsage u) {
    VkImageUsageFlags f = 0;
    if (HasFlag(u, TextureUsage::Sampled))         f |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (HasFlag(u, TextureUsage::Storage))         f |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (HasFlag(u, TextureUsage::ColorAttachment)) f |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (HasFlag(u, TextureUsage::DepthStencil))    f |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (HasFlag(u, TextureUsage::TransferSrc))     f |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (HasFlag(u, TextureUsage::TransferDst))     f |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return f;
}

VkImageViewType ToVkImageViewType(TextureType t) {
    switch (t) {
        case TextureType::Tex2DArray: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        case TextureType::TexCube:    return VK_IMAGE_VIEW_TYPE_CUBE;
        case TextureType::Tex2D:
        default:                      return VK_IMAGE_VIEW_TYPE_2D;
    }
}

VkFilter ToVkFilter(Filter f) {
    return (f == Filter::Nearest) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
}

VkSamplerMipmapMode ToVkMipFilter(Filter f) {
    return (f == Filter::Nearest) ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR;
}

VkSamplerAddressMode ToVkAddressMode(AddressMode m) {
    switch (m) {
        case AddressMode::Repeat:         return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        case AddressMode::MirroredRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case AddressMode::ClampToEdge:
        default:                          return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

VkCompareOp ToVkCompareOp(CompareOp op) {
    switch (op) {
        case CompareOp::Never:          return VK_COMPARE_OP_NEVER;
        case CompareOp::Less:           return VK_COMPARE_OP_LESS;
        case CompareOp::Equal:          return VK_COMPARE_OP_EQUAL;
        case CompareOp::LessOrEqual:    return VK_COMPARE_OP_LESS_OR_EQUAL;
        case CompareOp::Greater:        return VK_COMPARE_OP_GREATER;
        case CompareOp::NotEqual:       return VK_COMPARE_OP_NOT_EQUAL;
        case CompareOp::GreaterOrEqual: return VK_COMPARE_OP_GREATER_OR_EQUAL;
        case CompareOp::Always:
        default:                        return VK_COMPARE_OP_ALWAYS;
    }
}

VkCullModeFlags ToVkCullMode(CullMode c) {
    switch (c) {
        case CullMode::None:  return VK_CULL_MODE_NONE;
        case CullMode::Front: return VK_CULL_MODE_FRONT_BIT;
        case CullMode::Back:
        default:              return VK_CULL_MODE_BACK_BIT;
    }
}

VkFrontFace ToVkFrontFace(FrontFace ff) {
    return (ff == FrontFace::Clockwise) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
}

VkAttachmentLoadOp ToVkLoadOp(LoadOp op) {
    switch (op) {
        case LoadOp::Load:     return VK_ATTACHMENT_LOAD_OP_LOAD;
        case LoadOp::Clear:    return VK_ATTACHMENT_LOAD_OP_CLEAR;
        case LoadOp::DontCare:
        default:               return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
}

VkAttachmentStoreOp ToVkStoreOp(StoreOp op) {
    return (op == StoreOp::DontCare) ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
}

void GetStageAccessForState(ResourceState state, bool isDepth,
                            VkPipelineStageFlags& outStage, VkAccessFlags& outAccess) {
    switch (state) {
        case ResourceState::Undefined:
            outStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            outAccess = 0;
            break;
        case ResourceState::ShaderRead:
            outStage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            outAccess = VK_ACCESS_SHADER_READ_BIT;
            break;
        case ResourceState::StorageReadWrite:
            outStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            outAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            break;
        case ResourceState::ColorAttachment:
            outStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            outAccess = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case ResourceState::DepthWrite:
            outStage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            outAccess = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            break;
        case ResourceState::DepthRead:
            outStage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            outAccess = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
            break;
        case ResourceState::TransferSrc:
            outStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            outAccess = VK_ACCESS_TRANSFER_READ_BIT;
            break;
        case ResourceState::TransferDst:
            outStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            outAccess = VK_ACCESS_TRANSFER_WRITE_BIT;
            break;
        case ResourceState::Present:
            outStage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
            outAccess = 0;
            break;
        default:
            outStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            outAccess = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            break;
    }
    (void)isDepth;
}

std::string ResolveSpvPath(const std::string& logicalStem) {
    if (logicalStem.empty()) return {};
    if (logicalStem.size() >= 4 && logicalStem.compare(logicalStem.size() - 4, 4, ".spv") == 0) {
        return logicalStem;
    }
    if (logicalStem.rfind("shaders/", 0) == 0) {
        return logicalStem + ".spv";
    }
    return "shaders/" + logicalStem + ".spv";
}

#if defined(MNR_ENABLE_IMGUI)
PFN_vkVoidFunction VolkImGuiLoader(const char* name, void* userData) {
    VkInstance instance = static_cast<VkInstance>(userData);
    return vkGetInstanceProcAddr(instance, name);
}
#endif

} // namespace

VkFormat ToVkFormat(Format fmt) {
    switch (fmt) {
        case Format::R8_Unorm:            return VK_FORMAT_R8_UNORM;
        case Format::R8G8_Unorm:          return VK_FORMAT_R8G8_UNORM;
        case Format::R8G8B8A8_Unorm:      return VK_FORMAT_R8G8B8A8_UNORM;
        case Format::R8G8B8A8_Srgb:       return VK_FORMAT_R8G8B8A8_SRGB;
        case Format::B8G8R8A8_Unorm:      return VK_FORMAT_B8G8R8A8_UNORM;
        case Format::B8G8R8A8_Srgb:       return VK_FORMAT_B8G8R8A8_SRGB;
        case Format::R16_Float:           return VK_FORMAT_R16_SFLOAT;
        case Format::R16G16_Float:        return VK_FORMAT_R16G16_SFLOAT;
        case Format::R16G16B16A16_Float:  return VK_FORMAT_R16G16B16A16_SFLOAT;
        case Format::R32_Uint:            return VK_FORMAT_R32_UINT;
        case Format::R32_Float:           return VK_FORMAT_R32_SFLOAT;
        case Format::R32G32_Float:        return VK_FORMAT_R32G32_SFLOAT;
        case Format::R32G32B32_Float:     return VK_FORMAT_R32G32B32_SFLOAT;
        case Format::R32G32B32A32_Float:  return VK_FORMAT_R32G32B32A32_SFLOAT;
        case Format::D16_Unorm:           return VK_FORMAT_D16_UNORM;
        case Format::D32_Float:           return VK_FORMAT_D32_SFLOAT;
        case Format::BC1_Unorm:           return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
        case Format::BC1_Srgb:            return VK_FORMAT_BC1_RGB_SRGB_BLOCK;
        case Format::BC3_Unorm:           return VK_FORMAT_BC3_UNORM_BLOCK;
        case Format::BC3_Srgb:            return VK_FORMAT_BC3_SRGB_BLOCK;
        case Format::BC5_Unorm:           return VK_FORMAT_BC5_UNORM_BLOCK;
        case Format::BC7_Unorm:           return VK_FORMAT_BC7_UNORM_BLOCK;
        case Format::BC7_Srgb:            return VK_FORMAT_BC7_SRGB_BLOCK;
        case Format::ETC2_RGB8_Unorm:     return VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
        case Format::ETC2_RGB8_Srgb:      return VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK;
        case Format::ETC2_RGBA8_Unorm:    return VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK;
        case Format::ETC2_RGBA8_Srgb:     return VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK;
        case Format::EAC_RG11_Unorm:      return VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
        case Format::ASTC_4x4_Unorm:      return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
        case Format::ASTC_4x4_Srgb:       return VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
        case Format::ASTC_6x6_Unorm:      return VK_FORMAT_ASTC_6x6_UNORM_BLOCK;
        case Format::ASTC_6x6_Srgb:       return VK_FORMAT_ASTC_6x6_SRGB_BLOCK;
        case Format::ASTC_8x8_Unorm:      return VK_FORMAT_ASTC_8x8_UNORM_BLOCK;
        case Format::ASTC_8x8_Srgb:       return VK_FORMAT_ASTC_8x8_SRGB_BLOCK;
        case Format::Undefined:
        default:                          return VK_FORMAT_UNDEFINED;
    }
}

Format FromVkFormat(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8_UNORM:               return Format::R8_Unorm;
        case VK_FORMAT_R8G8_UNORM:             return Format::R8G8_Unorm;
        case VK_FORMAT_R8G8B8A8_UNORM:         return Format::R8G8B8A8_Unorm;
        case VK_FORMAT_R8G8B8A8_SRGB:          return Format::R8G8B8A8_Srgb;
        case VK_FORMAT_B8G8R8A8_UNORM:         return Format::B8G8R8A8_Unorm;
        case VK_FORMAT_B8G8R8A8_SRGB:          return Format::B8G8R8A8_Srgb;
        case VK_FORMAT_R16_SFLOAT:             return Format::R16_Float;
        case VK_FORMAT_R16G16_SFLOAT:          return Format::R16G16_Float;
        case VK_FORMAT_R16G16B16A16_SFLOAT:    return Format::R16G16B16A16_Float;
        case VK_FORMAT_R32_UINT:               return Format::R32_Uint;
        case VK_FORMAT_R32_SFLOAT:             return Format::R32_Float;
        case VK_FORMAT_R32G32_SFLOAT:          return Format::R32G32_Float;
        case VK_FORMAT_R32G32B32_SFLOAT:       return Format::R32G32B32_Float;
        case VK_FORMAT_R32G32B32A32_SFLOAT:    return Format::R32G32B32A32_Float;
        case VK_FORMAT_D16_UNORM:              return Format::D16_Unorm;
        case VK_FORMAT_D32_SFLOAT:             return Format::D32_Float;
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:   return Format::BC1_Unorm;
        case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:    return Format::BC1_Srgb;
        case VK_FORMAT_BC3_UNORM_BLOCK:        return Format::BC3_Unorm;
        case VK_FORMAT_BC3_SRGB_BLOCK:         return Format::BC3_Srgb;
        case VK_FORMAT_BC5_UNORM_BLOCK:        return Format::BC5_Unorm;
        case VK_FORMAT_BC7_UNORM_BLOCK:        return Format::BC7_Unorm;
        case VK_FORMAT_BC7_SRGB_BLOCK:         return Format::BC7_Srgb;
        case VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK:return Format::ETC2_RGB8_Unorm;
        case VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK: return Format::ETC2_RGB8_Srgb;
        case VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK: return Format::ETC2_RGBA8_Unorm;
        case VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK:  return Format::ETC2_RGBA8_Srgb;
        case VK_FORMAT_EAC_R11G11_UNORM_BLOCK: return Format::EAC_RG11_Unorm;
        case VK_FORMAT_ASTC_4x4_UNORM_BLOCK:   return Format::ASTC_4x4_Unorm;
        case VK_FORMAT_ASTC_4x4_SRGB_BLOCK:    return Format::ASTC_4x4_Srgb;
        case VK_FORMAT_ASTC_6x6_UNORM_BLOCK:   return Format::ASTC_6x6_Unorm;
        case VK_FORMAT_ASTC_6x6_SRGB_BLOCK:    return Format::ASTC_6x6_Srgb;
        case VK_FORMAT_ASTC_8x8_UNORM_BLOCK:   return Format::ASTC_8x8_Unorm;
        case VK_FORMAT_ASTC_8x8_SRGB_BLOCK:    return Format::ASTC_8x8_Srgb;
        default:                               return Format::Undefined;
    }
}

VkImageLayout ToVkLayout(ResourceState state, bool isDepth) {
    switch (state) {
        case ResourceState::Undefined:        return VK_IMAGE_LAYOUT_UNDEFINED;
        case ResourceState::ShaderRead:
            return isDepth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                           : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        case ResourceState::StorageReadWrite: return VK_IMAGE_LAYOUT_GENERAL;
        case ResourceState::ColorAttachment:  return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        case ResourceState::DepthWrite:       return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        case ResourceState::DepthRead:        return VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        case ResourceState::TransferSrc:      return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        case ResourceState::TransferDst:      return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        case ResourceState::Present:          return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        default:                              return VK_IMAGE_LAYOUT_GENERAL;
    }
}

VkShaderStageFlags ToVkShaderStages(ShaderStage stages) {
    VkShaderStageFlags f = 0;
    if (HasFlag(stages, ShaderStage::Vertex))   f |= VK_SHADER_STAGE_VERTEX_BIT;
    if (HasFlag(stages, ShaderStage::Fragment)) f |= VK_SHADER_STAGE_FRAGMENT_BIT;
    if (HasFlag(stages, ShaderStage::Compute))  f |= VK_SHADER_STAGE_COMPUTE_BIT;
    return f ? f : VK_SHADER_STAGE_ALL;
}

VkDescriptorType ToVkDescriptorType(BindingType type) {
    switch (type) {
        case BindingType::UniformBuffer:        return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case BindingType::UniformBufferDynamic: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        case BindingType::StorageBuffer:        return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case BindingType::SampledTexture:       return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        case BindingType::StorageTexture:       return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case BindingType::Sampler:              return VK_DESCRIPTOR_TYPE_SAMPLER;
        default:                                return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    }
}

// ============================================================================
// VulkanCommandList
// ============================================================================

void VulkanCommandList::Reset(VkCommandBuffer cmd) {
    mCmd = cmd;
    mBoundPipelineLayout = VK_NULL_HANDLE;
    mBoundBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    mBoundGraphicsPipe = {};
    mBoundComputePipe = {};
    mInRenderPass = false;
    mPendingFinalStates.clear();
}

void VulkanCommandList::TransitionTexture(TextureHandle tex, ResourceState newState) {
    auto* slot = mDev.GetTexture(tex);
    if (!slot || !slot->gpu.IsValid()) return;

    const bool isDepth = IsDepthFormat(slot->desc.format);
    const VkImageLayout oldLayout = slot->gpu.layout;
    const VkImageLayout newLayout = ToVkLayout(newState, isDepth);

    // Skip redundant read-only transitions, but always emit RAW/WAW barrier for GENERAL/Storage/TransferDst
    const bool needsSameLayoutBarrier =
        (newLayout == VK_IMAGE_LAYOUT_GENERAL) ||
        (newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ||
        (newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) ||
        (newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    if (oldLayout == newLayout && !needsSameLayoutBarrier) {
        slot->state = newState;
        return;
    }

    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkAccessFlags srcAccess = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        srcAccess = 0;
    } else {
        GetStageAccessForState(slot->state, isDepth, srcStage, srcAccess);
    }

    VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkAccessFlags dstAccess = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    GetStageAccessForState(newState, isDepth, dstStage, dstAccess);

    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = srcAccess;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = slot->gpu.handle;
    barrier.subresourceRange.aspectMask = slot->gpu.aspect;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = slot->gpu.mipLevels;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = slot->gpu.arrayLayers;

    vkCmdPipelineBarrier(mCmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    slot->gpu.layout = newLayout;
    slot->state = newState;
}

void VulkanCommandList::BufferBarrier(BufferHandle buf, BufferBarrierKind kind) {
    VulkanRhiDevice::BufferSlot* slot = buf.IsValid() ? mDev.GetBuffer(buf) : nullptr;
    if (buf.IsValid() && (!slot || !slot->gpu.IsValid())) return;

    VkPipelineStageFlags srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkAccessFlags srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
    VkPipelineStageFlags dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkAccessFlags dstAccess = VK_ACCESS_SHADER_READ_BIT;

    switch (kind) {
        case BufferBarrierKind::ComputeWriteToComputeRead:
            srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
            dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            dstAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            break;
        case BufferBarrierKind::ComputeWriteToIndirectRead:
            srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
            dstStage = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            dstAccess = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
            break;
        case BufferBarrierKind::ComputeWriteToHostRead:
            srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
            dstStage = VK_PIPELINE_STAGE_HOST_BIT;
            dstAccess = VK_ACCESS_HOST_READ_BIT;
            break;
        case BufferBarrierKind::HostWriteToComputeRead:
            srcStage = VK_PIPELINE_STAGE_HOST_BIT;
            srcAccess = VK_ACCESS_HOST_WRITE_BIT;
            dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            dstAccess = VK_ACCESS_SHADER_READ_BIT;
            break;
        case BufferBarrierKind::TransferWriteToComputeRead:
            srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            srcAccess = VK_ACCESS_TRANSFER_WRITE_BIT;
            dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            dstAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            break;
        case BufferBarrierKind::TransferWriteToComputeAndIndirect:
            srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            srcAccess = VK_ACCESS_TRANSFER_WRITE_BIT;
            dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
            dstAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            break;
        case BufferBarrierKind::ComputeWriteToTransferRead:
            srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
            dstStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            dstAccess = VK_ACCESS_TRANSFER_READ_BIT;
            break;
        case BufferBarrierKind::TransferReadToComputeWrite:
            srcStage = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            srcAccess = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
            dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            dstAccess = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            break;
    }

    if (!buf.IsValid()) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = srcAccess;
        mb.dstAccessMask = dstAccess;
        vkCmdPipelineBarrier(mCmd, srcStage, dstStage, 0, 1, &mb, 0, nullptr, 0, nullptr);
        return;
    }

    VkBufferMemoryBarrier bb{};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bb.srcAccessMask = srcAccess;
    bb.dstAccessMask = dstAccess;
    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bb.buffer = slot->gpu.handle;
    bb.offset = 0;
    bb.size = slot->gpu.size;
    vkCmdPipelineBarrier(mCmd, srcStage, dstStage, 0, 0, nullptr, 1, &bb, 0, nullptr);
}

void VulkanCommandList::ReleaseBufferToForeignQueue(BufferHandle buf, bool& releasedFlag, bool gpuWrote) {
    auto* slot = mDev.GetBuffer(buf);
    if (!slot || !slot->gpu.IsValid()) return;

    VkBufferMemoryBarrier bb{};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bb.buffer = slot->gpu.handle;
    bb.offset = 0;
    bb.size = slot->gpu.size;

    if (slot->gpu.usesForeignQueue && mDev.mCtx.GetCaps().supportsExternalMemoryForeign) {
        if (releasedFlag) return;
        bb.srcAccessMask = gpuWrote ? (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                    : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        bb.dstAccessMask = 0;
        bb.srcQueueFamilyIndex = mDev.mCtx.GetGraphicsQueueFamily();
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        vkCmdPipelineBarrier(mCmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        releasedFlag = true;
    } else if (gpuWrote) {
        bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        releasedFlag = true;
    }
}

void VulkanCommandList::AcquireBufferFromForeignQueue(BufferHandle buf, bool& releasedFlag) {
    auto* slot = mDev.GetBuffer(buf);
    if (!slot || !slot->gpu.IsValid()) return;

    VkBufferMemoryBarrier bb{};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bb.buffer = slot->gpu.handle;
    bb.offset = 0;
    bb.size = slot->gpu.size;

    if (slot->gpu.usesForeignQueue && mDev.mCtx.GetCaps().supportsExternalMemoryForeign) {
        if (!releasedFlag) return;
        bb.srcAccessMask = 0;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        bb.dstQueueFamilyIndex = mDev.mCtx.GetGraphicsQueueFamily();
        vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        releasedFlag = false;
    } else {
        bb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        releasedFlag = false;
    }
}

void VulkanCommandList::BeginRenderPass(const RenderPassBeginDesc& desc) {
    VulkanRhiDevice::RenderPassKey rpKey{};
    VulkanRhiDevice::FramebufferKey fbKey{};
    std::array<VkClearValue, 9> clearValues{};
    mPendingFinalStates.clear();

    Extent2D ext = desc.extent;
    rpKey.colorCount = static_cast<uint32_t>(std::min<size_t>(desc.colorAttachments.size(), 8));

    for (uint32_t i = 0; i < rpKey.colorCount; ++i) {
        const auto& ca = desc.colorAttachments[i];
        auto* tSlot = mDev.GetTexture(ca.texture);
        if (!tSlot || !tSlot->gpu.IsValid()) continue;
        if (ext.width == 0 || ext.height == 0) {
            ext = {tSlot->desc.width, tSlot->desc.height};
        }

        // If preserving previous color content, ensure valid attachment layout before render pass
        if (ca.loadOp == LoadOp::Load && tSlot->gpu.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            TransitionTexture(ca.texture, ResourceState::ColorAttachment);
        }

        rpKey.colorFormats[i] = tSlot->gpu.format;
        rpKey.colorLoads[i] = ToVkLoadOp(ca.loadOp);
        rpKey.colorStores[i] = ToVkStoreOp(ca.storeOp);
        rpKey.colorInitLayouts[i] = (ca.loadOp == LoadOp::Load) ? tSlot->gpu.layout : VK_IMAGE_LAYOUT_UNDEFINED;
        rpKey.colorFinalLayouts[i] = ToVkLayout(ca.finalState, false);

        VkImageView view = tSlot->gpu.view;
        if (ca.textureView.IsValid()) {
            if (auto* vSlot = mDev.GetTextureView(ca.textureView)) view = vSlot->view;
        }
        fbKey.views[fbKey.viewCount++] = view;

        clearValues[i].color = {{ca.clearColor.r, ca.clearColor.g, ca.clearColor.b, ca.clearColor.a}};
        mPendingFinalStates.push_back({ca.texture, ca.finalState});
    }

    if (desc.hasDepth) {
        const auto& da = desc.depthAttachment;
        if (auto* dSlot = mDev.GetTexture(da.texture); dSlot && dSlot->gpu.IsValid()) {
            if (ext.width == 0 || ext.height == 0) {
                ext = {dSlot->desc.width, dSlot->desc.height};
            }
            LoadOp depthLoadOp = da.loadOp;
            StoreOp depthStoreOp = da.storeOp;
            if (da.readOnly && depthLoadOp == LoadOp::Clear) {
                MNR_LOG_ERROR("VulkanCommandList::BeginRenderPass: illegal read-only depth attachment with LoadOp::Clear; coercing to LoadOp::Load.");
                assert(false && "Read-only depth attachment cannot use LoadOp::Clear");
                depthLoadOp = LoadOp::Load;
            }
            if (depthLoadOp == LoadOp::Load || da.readOnly) {
                const ResourceState reqState = da.readOnly ? ResourceState::DepthRead : ResourceState::DepthWrite;
                const VkImageLayout reqLayout = ToVkLayout(reqState, true);
                if (dSlot->gpu.layout != reqLayout) {
                    TransitionTexture(da.texture, reqState);
                }
            }
            rpKey.hasDepth = true;
            rpKey.depthFormat = dSlot->gpu.format;
            rpKey.depthLoad = ToVkLoadOp(depthLoadOp);
            rpKey.depthStore = ToVkStoreOp(depthStoreOp);
            rpKey.depthInitLayout = (depthLoadOp == LoadOp::Load || da.readOnly) ? dSlot->gpu.layout : VK_IMAGE_LAYOUT_UNDEFINED;
            rpKey.depthFinalLayout = ToVkLayout(da.finalState, true);
            rpKey.depthReadOnly = da.readOnly;

            VkImageView dView = dSlot->gpu.view;
            if (da.textureView.IsValid()) {
                if (auto* vSlot = mDev.GetTextureView(da.textureView)) dView = vSlot->view;
            }
            fbKey.views[fbKey.viewCount++] = dView;
            clearValues[rpKey.colorCount].depthStencil = {da.clearDepth, 0};
            mPendingFinalStates.push_back({da.texture, da.finalState});
        }
    }

    VkRenderPass rp = mDev.GetOrCreateRenderPass(rpKey);
    if (rp == VK_NULL_HANDLE) {
        mPendingFinalStates.clear();
        mBoundGraphicsPipe = {};
        mBoundComputePipe = {};
        mBoundPipelineLayout = VK_NULL_HANDLE;
        return;
    }
    fbKey.rp = rp;
    fbKey.width = std::max(ext.width, 1u);
    fbKey.height = std::max(ext.height, 1u);
    VkFramebuffer fb = mDev.GetOrCreateFramebuffer(fbKey);
    if (fb == VK_NULL_HANDLE) {
        mPendingFinalStates.clear();
        mBoundGraphicsPipe = {};
        mBoundComputePipe = {};
        mBoundPipelineLayout = VK_NULL_HANDLE;
        return;
    }

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = rp;
    rpbi.framebuffer = fb;
    rpbi.renderArea = {{0, 0}, {fbKey.width, fbKey.height}};
    rpbi.clearValueCount = fbKey.viewCount;
    rpbi.pClearValues = clearValues.data();

    vkCmdBeginRenderPass(mCmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    mInRenderPass = true;
    mBoundGraphicsPipe = {};
    mBoundComputePipe = {};
    mBoundPipelineLayout = VK_NULL_HANDLE;
}

void VulkanCommandList::EndRenderPass() {
    if (!mInRenderPass) return;
    vkCmdEndRenderPass(mCmd);
    mInRenderPass = false;
    mBoundGraphicsPipe = {};
    mBoundPipelineLayout = VK_NULL_HANDLE;
    for (const auto& [tex, finalState] : mPendingFinalStates) {
        if (auto* tSlot = mDev.GetTexture(tex)) {
            tSlot->state = finalState;
            tSlot->gpu.layout = ToVkLayout(finalState, IsDepthFormat(tSlot->desc.format));
        }
    }
    mPendingFinalStates.clear();
}

void VulkanCommandList::SetViewport(const Viewport& vp) {
    VkViewport v{vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth};
    vkCmdSetViewport(mCmd, 0, 1, &v);
}

void VulkanCommandList::SetScissor(const Rect2D& scissor) {
    VkRect2D r{{scissor.offset.x, scissor.offset.y}, {scissor.extent.width, scissor.extent.height}};
    vkCmdSetScissor(mCmd, 0, 1, &r);
}

void VulkanCommandList::BindGraphicsPipeline(PipelineHandle pipeline) {
    auto* p = mDev.GetPipeline(pipeline);
    if (!mInRenderPass || !p || p->isCompute || p->pipeline == VK_NULL_HANDLE) {
        mBoundGraphicsPipe = {};
        mBoundPipelineLayout = VK_NULL_HANDLE;
        mBoundBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        MNR_LOG_ERROR("VulkanCommandList::BindGraphicsPipeline: invalid pipeline handle (id=%llu); subsequent draws skipped.",
                      static_cast<unsigned long long>(pipeline.id));
        return;
    }
    vkCmdBindPipeline(mCmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeline);
    mBoundGraphicsPipe = pipeline;
    mBoundPipelineLayout = p->layout;
    mBoundBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
}

void VulkanCommandList::BindComputePipeline(PipelineHandle pipeline) {
    auto* p = mDev.GetPipeline(pipeline);
    if (!p || !p->isCompute || p->pipeline == VK_NULL_HANDLE) {
        mBoundComputePipe = {};
        mBoundPipelineLayout = VK_NULL_HANDLE;
        mBoundBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
        MNR_LOG_ERROR("VulkanCommandList::BindComputePipeline: invalid pipeline handle (id=%llu); subsequent dispatches skipped.",
                      static_cast<unsigned long long>(pipeline.id));
        return;
    }
    vkCmdBindPipeline(mCmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipeline);
    mBoundComputePipe = pipeline;
    mBoundPipelineLayout = p->layout;
    mBoundBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
}

void VulkanCommandList::BindGroup(uint32_t setIndex, BindGroupHandle group,
                                  const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount) {
    const PipelineHandle activePipe =
        (mBoundBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) ? mBoundGraphicsPipe : mBoundComputePipe;
    auto* p = mDev.GetPipeline(activePipe);
    auto* g = mDev.GetBindGroup(group);
    if (!p || !g || mBoundPipelineLayout == VK_NULL_HANDLE) return;
#if !defined(NDEBUG)
    if (setIndex >= p->layouts.size() || p->layouts[setIndex] != g->layout) {
        MNR_LOG_ERROR("VulkanCommandList::BindGroup: BindGroup layout mismatch at set %u (group layout=%llu, pipe expects=%llu)",
                      setIndex,
                      static_cast<unsigned long long>(g->layout.id),
                      static_cast<unsigned long long>(setIndex < p->layouts.size() ? p->layouts[setIndex].id : 0ull));
        assert(false && "BindGroup layout does not match bound pipeline layout");
        return;
    }
#endif
    vkCmdBindDescriptorSets(mCmd, mBoundBindPoint, mBoundPipelineLayout, setIndex, 1,
                            &g->set, dynamicOffsetCount, dynamicOffsets);
}

void VulkanCommandList::PushConstants(ShaderStage stages, uint32_t offset, uint32_t size, const void* data) {
    if (mBoundPipelineLayout == VK_NULL_HANDLE || !data || size == 0) return;
    vkCmdPushConstants(mCmd, mBoundPipelineLayout, ToVkShaderStages(stages), offset, size, data);
}

void VulkanCommandList::BindVertexBuffer(uint32_t slot, BufferHandle buffer, uint64_t offset) {
    auto* b = mDev.GetBuffer(buffer);
    if (!b || !b->gpu.IsValid()) return;
    VkDeviceSize off = offset;
    vkCmdBindVertexBuffers(mCmd, slot, 1, &b->gpu.handle, &off);
}

void VulkanCommandList::BindIndexBuffer(BufferHandle buffer, uint64_t offset, IndexType indexType) {
    auto* b = mDev.GetBuffer(buffer);
    if (!b || !b->gpu.IsValid()) return;
    vkCmdBindIndexBuffer(mCmd, b->gpu.handle, offset,
                         indexType == IndexType::Uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
}

void VulkanCommandList::Draw(uint32_t vertexCount, uint32_t instanceCount,
                             uint32_t firstVertex, uint32_t firstInstance) {
    if (!mInRenderPass || !mBoundGraphicsPipe.IsValid() || mBoundPipelineLayout == VK_NULL_HANDLE) return;
    vkCmdDraw(mCmd, vertexCount, instanceCount, firstVertex, firstInstance);
}

void VulkanCommandList::DrawIndexed(uint32_t indexCount, uint32_t instanceCount,
                                    uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    if (!mInRenderPass || !mBoundGraphicsPipe.IsValid() || mBoundPipelineLayout == VK_NULL_HANDLE) return;
    vkCmdDrawIndexed(mCmd, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
}

void VulkanCommandList::Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
    if (!mBoundComputePipe.IsValid() || mBoundPipelineLayout == VK_NULL_HANDLE) return;
    vkCmdDispatch(mCmd, groupCountX, groupCountY, groupCountZ);
}

void VulkanCommandList::DispatchIndirect(BufferHandle indirectBuffer, uint64_t offset) {
    if (!mBoundComputePipe.IsValid() || mBoundPipelineLayout == VK_NULL_HANDLE) return;
    auto* b = mDev.GetBuffer(indirectBuffer);
    if (!b || !b->gpu.IsValid()) return;
    vkCmdDispatchIndirect(mCmd, b->gpu.handle, offset);
}

void VulkanCommandList::ClearColorTexture(TextureHandle tex, const glm::vec4& color) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->gpu.IsValid()) return;
    TransitionTexture(tex, ResourceState::TransferDst);
    VkClearColorValue cv{{color.r, color.g, color.b, color.a}};
    VkImageSubresourceRange range{t->gpu.aspect, 0, t->gpu.mipLevels, 0, t->gpu.arrayLayers};
    vkCmdClearColorImage(mCmd, t->gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &range);
}

void VulkanCommandList::ClearDepthTexture(TextureHandle tex, float depth) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->gpu.IsValid()) return;
    TransitionTexture(tex, ResourceState::TransferDst);
    VkClearDepthStencilValue dv{depth, 0};
    VkImageSubresourceRange range{t->gpu.aspect, 0, t->gpu.mipLevels, 0, t->gpu.arrayLayers};
    vkCmdClearDepthStencilImage(mCmd, t->gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dv, 1, &range);
}

void VulkanCommandList::FillBuffer(BufferHandle buf, uint64_t offset, uint64_t size, uint32_t value) {
    auto* b = mDev.GetBuffer(buf);
    if (!b || !b->gpu.IsValid()) return;
    vkCmdFillBuffer(mCmd, b->gpu.handle, offset, (size == 0) ? VK_WHOLE_SIZE : size, value);
}

void VulkanCommandList::UpdateBufferInline(BufferHandle buf, uint64_t offset, uint64_t size, const void* data) {
    auto* b = mDev.GetBuffer(buf);
    if (!b || !b->gpu.IsValid() || !data || size == 0) return;
    vkCmdUpdateBuffer(mCmd, b->gpu.handle, offset, size, data);
}

void VulkanCommandList::CopyTexture(TextureHandle src, TextureHandle dst, Extent2D extent) {
    auto* s = mDev.GetTexture(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d) return;
    TransitionTexture(src, ResourceState::TransferSrc);
    TransitionTexture(dst, ResourceState::TransferDst);
    VkImageCopy region{};
    region.srcSubresource = {s->gpu.aspect, 0, 0, 1};
    region.dstSubresource = {d->gpu.aspect, 0, 0, 1};
    region.extent = {extent.width, extent.height, 1};
    vkCmdCopyImage(mCmd, s->gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   d->gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

void VulkanCommandList::CopyBuffer(BufferHandle src, BufferHandle dst, uint64_t size,
                                   uint64_t srcOffset, uint64_t dstOffset) {
    auto* s = mDev.GetBuffer(src);
    auto* d = mDev.GetBuffer(dst);
    if (!s || !d || size == 0) return;
    VkBufferCopy region{srcOffset, dstOffset, size};
    vkCmdCopyBuffer(mCmd, s->gpu.handle, d->gpu.handle, 1, &region);
}

void VulkanCommandList::CopyBufferToTexture(BufferHandle src, TextureHandle dst,
                                            uint32_t width, uint32_t height,
                                            uint32_t mipLevel, uint32_t arrayLayer,
                                            uint64_t bufferOffset) {
    auto* s = mDev.GetBuffer(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d) return;
    VkBufferImageCopy region{};
    region.bufferOffset = bufferOffset;
    region.imageSubresource.aspectMask = d->gpu.aspect;
    region.imageSubresource.mipLevel = mipLevel;
    region.imageSubresource.baseArrayLayer = arrayLayer;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {width, height, 1};
    vkCmdCopyBufferToImage(mCmd, s->gpu.handle, d->gpu.handle,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

void VulkanCommandList::BlitTexture(TextureHandle src, uint32_t srcMip, uint32_t srcLayer, Extent2D srcExtent,
                                    TextureHandle dst, uint32_t dstMip, uint32_t dstLayer, Extent2D dstExtent,
                                    Filter filter) {
    auto* s = mDev.GetTexture(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d) return;
    VkImageBlit blit{};
    blit.srcSubresource = {s->gpu.aspect, srcMip, srcLayer, 1};
    blit.srcOffsets[0] = {0, 0, 0};
    blit.srcOffsets[1] = {static_cast<int32_t>(srcExtent.width), static_cast<int32_t>(srcExtent.height), 1};
    blit.dstSubresource = {d->gpu.aspect, dstMip, dstLayer, 1};
    blit.dstOffsets[0] = {0, 0, 0};
    blit.dstOffsets[1] = {static_cast<int32_t>(dstExtent.width), static_cast<int32_t>(dstExtent.height), 1};
    vkCmdBlitImage(mCmd, s->gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   d->gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, ToVkFilter(filter));
}

void VulkanCommandList::GenerateMipmaps(TextureHandle tex) {
    auto* slot = mDev.GetTexture(tex);
    if (!slot || !slot->gpu.IsValid()) return;
    if (slot->gpu.mipLevels <= 1) {
        TransitionTexture(tex, ResourceState::ShaderRead);
        return;
    }

    VkImage img = slot->gpu.handle;
    const uint32_t mipLevels = slot->gpu.mipLevels;
    const uint32_t layers = slot->gpu.arrayLayers;
    const VkImageAspectFlags aspect = slot->gpu.aspect;

    // Transition mip 0 to TRANSFER_SRC, mips 1..N-1 to TRANSFER_DST
    const VkImageMemoryBarrier initBarriers[2] = {
        MakeImageBarrier(img, aspect, 0, 1, layers, slot->gpu.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT),
        MakeImageBarrier(img, aspect, 1, mipLevels - 1, layers, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         0, VK_ACCESS_TRANSFER_WRITE_BIT),
    };
    vkCmdPipelineBarrier(mCmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, initBarriers);

    int32_t mipW = static_cast<int32_t>(slot->desc.width);
    int32_t mipH = static_cast<int32_t>(slot->desc.height);
    for (uint32_t m = 1; m < mipLevels; ++m) {
        const int32_t nextW = std::max(1, mipW / 2);
        const int32_t nextH = std::max(1, mipH / 2);

        VkImageBlit blit{};
        blit.srcSubresource = {aspect, m - 1, 0, layers};
        blit.srcOffsets[1] = {mipW, mipH, 1};
        blit.dstSubresource = {aspect, m, 0, layers};
        blit.dstOffsets[1] = {nextW, nextH, 1};
        vkCmdBlitImage(mCmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

        const VkImageMemoryBarrier stepB = MakeImageBarrier(
            img, aspect, m, 1, layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &stepB);

        mipW = nextW;
        mipH = nextH;
    }

    const VkImageMemoryBarrier finalB = MakeImageBarrier(
        img, aspect, 0, mipLevels, layers, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &finalB);

    slot->gpu.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    slot->state = ResourceState::ShaderRead;
}

void VulkanCommandList::BeginDebugLabel(const char* label, const glm::vec4& color) {
    mDev.mCtx.BeginDebugLabel(mCmd, label, color);
}

void VulkanCommandList::EndDebugLabel() {
    mDev.mCtx.EndDebugLabel(mCmd);
}

void VulkanCommandList::ResetTimestamps(uint32_t frameIndex) {
    mDev.mProfiler.BeginFrame(mCmd, frameIndex);
}

uint32_t VulkanCommandList::BeginTimestampScope(uint32_t frameIndex, const std::string& name) {
    return mDev.mProfiler.BeginScope(mCmd, frameIndex, name);
}

void VulkanCommandList::EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) {
    mDev.mProfiler.EndScope(mCmd, frameIndex, scopeId);
}

void VulkanCommandList::RenderImGui() {
#if defined(MNR_ENABLE_IMGUI)
    if (mDev.mImGuiInitialized) {
        if (ImDrawData* drawData = ImGui::GetDrawData()) {
            ImGui_ImplVulkan_RenderDrawData(drawData, mCmd);
        }
    }
#endif
}

// ============================================================================
// VulkanRhiDevice Keys & Lookups
// ============================================================================

bool VulkanRhiDevice::RenderPassKey::operator==(const RenderPassKey& o) const {
    if (colorCount != o.colorCount || hasDepth != o.hasDepth) return false;
    for (uint32_t i = 0; i < colorCount; ++i) {
        if (colorFormats[i] != o.colorFormats[i] || colorLoads[i] != o.colorLoads[i] ||
            colorStores[i] != o.colorStores[i] || colorInitLayouts[i] != o.colorInitLayouts[i] ||
            colorFinalLayouts[i] != o.colorFinalLayouts[i]) {
            return false;
        }
    }
    if (hasDepth) {
        if (depthFormat != o.depthFormat || depthLoad != o.depthLoad || depthStore != o.depthStore ||
            depthInitLayout != o.depthInitLayout || depthFinalLayout != o.depthFinalLayout ||
            depthReadOnly != o.depthReadOnly) {
            return false;
        }
    }
    return true;
}

size_t VulkanRhiDevice::RenderPassKeyHash::operator()(const RenderPassKey& k) const {
    size_t h = HashCombine(0, k.colorCount);
    for (uint32_t i = 0; i < k.colorCount; ++i) {
        h = HashCombine(h, static_cast<size_t>(k.colorFormats[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorLoads[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorStores[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorInitLayouts[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorFinalLayouts[i]));
    }
    h = HashCombine(h, k.hasDepth ? 1 : 0);
    if (k.hasDepth) {
        h = HashCombine(h, static_cast<size_t>(k.depthFormat));
        h = HashCombine(h, static_cast<size_t>(k.depthLoad));
        h = HashCombine(h, static_cast<size_t>(k.depthStore));
        h = HashCombine(h, static_cast<size_t>(k.depthInitLayout));
        h = HashCombine(h, static_cast<size_t>(k.depthFinalLayout));
        h = HashCombine(h, k.depthReadOnly ? 1 : 0);
    }
    return h;
}

bool VulkanRhiDevice::FramebufferKey::operator==(const FramebufferKey& o) const {
    if (rp != o.rp || width != o.width || height != o.height || viewCount != o.viewCount) return false;
    for (uint32_t i = 0; i < viewCount; ++i) {
        if (views[i] != o.views[i]) return false;
    }
    return true;
}

size_t VulkanRhiDevice::FramebufferKeyHash::operator()(const FramebufferKey& k) const {
    size_t h = HashCombine(0, reinterpret_cast<size_t>(k.rp));
    h = HashCombine(h, k.width);
    h = HashCombine(h, k.height);
    h = HashCombine(h, k.viewCount);
    for (uint32_t i = 0; i < k.viewCount; ++i) {
        h = HashCombine(h, reinterpret_cast<size_t>(k.views[i]));
    }
    return h;
}

VulkanRhiDevice::VulkanRhiDevice() {
    mFrameCmdList = std::make_unique<VulkanCommandList>(*this);
}

VulkanRhiDevice::~VulkanRhiDevice() {
    Shutdown();
}

VulkanRhiDevice::BufferSlot* VulkanRhiDevice::GetBuffer(BufferHandle h) { return mBuffers.Get(h); }
const VulkanRhiDevice::BufferSlot* VulkanRhiDevice::GetBuffer(BufferHandle h) const { return mBuffers.Get(h); }
VulkanRhiDevice::TextureSlot* VulkanRhiDevice::GetTexture(TextureHandle h) { return mTextures.Get(h); }
const VulkanRhiDevice::TextureSlot* VulkanRhiDevice::GetTexture(TextureHandle h) const { return mTextures.Get(h); }
VulkanRhiDevice::TextureViewSlot* VulkanRhiDevice::GetTextureView(TextureViewHandle h) { return mTextureViews.Get(h); }
const VulkanRhiDevice::TextureViewSlot* VulkanRhiDevice::GetTextureView(TextureViewHandle h) const { return mTextureViews.Get(h); }
VulkanRhiDevice::SamplerSlot* VulkanRhiDevice::GetSampler(SamplerHandle h) { return mSamplers.Get(h); }
VulkanRhiDevice::BindGroupLayoutSlot* VulkanRhiDevice::GetBindGroupLayout(BindGroupLayoutHandle h) { return mBindGroupLayouts.Get(h); }
VulkanRhiDevice::BindGroupSlot* VulkanRhiDevice::GetBindGroup(BindGroupHandle h) { return mBindGroups.Get(h); }
VulkanRhiDevice::PipelineSlot* VulkanRhiDevice::GetPipeline(PipelineHandle h) { return mPipelines.Get(h); }

// ============================================================================
// Device Lifecycle & Swapchain
// ============================================================================

bool VulkanRhiDevice::Initialize(const DeviceInitParams& params) {
    mVsync = params.vsync;
    mSwapchainReady = false;
    mNeedsSwapchainRecreate = false;
    VulkanInitParams vp{};
    vp.appName = params.appName;
    vp.headless = params.headless;
    vp.enableValidation = params.enableValidation;
    vp.extraInstanceExtensions = params.extraPlatformExtensions;
    if (params.createVulkanSurfaceFn) {
        auto fn = params.createVulkanSurfaceFn;
        vp.createSurfaceFn = [fn](VkInstance inst) -> VkSurfaceKHR {
            uint64_t raw = fn(static_cast<void*>(inst));
            VkSurfaceKHR surf = VK_NULL_HANDLE;
            std::memcpy(&surf, &raw, sizeof(surf));
            return surf;
        };
    }

    if (!mCtx.Initialize(vp)) {
        return false;
    }

    mProfiler.Initialize(mCtx);
    CreateSyncObjects();

    if (!params.headless) {
        if (!mSwapchain.Create(mCtx, params.width, params.height, params.vsync)) {
            MNR_LOG_ERROR("VulkanRhiDevice::Initialize: initial swapchain creation failed; rolling back device resources.");
            CleanupResources();
            return false;
        }
        mOutputFormat = FromVkFormat(mSwapchain.GetFormat());
        mOutputExtent = {mSwapchain.GetExtent().width, mSwapchain.GetExtent().height};
        mSwapchainImageCount = mSwapchain.GetImageCount();
        RecreateRenderFinishedSemaphores();
        RegisterSwapchainTextures();
        mSwapchainReady = (mSwapchain.GetHandle() != VK_NULL_HANDLE && !mSwapchainTextures.empty());
    } else {
        mOutputFormat = Format::R8G8B8A8_Unorm;
        mOutputExtent = {std::max(params.width, 1u), std::max(params.height, 1u)};
        mSwapchainImageCount = 1;
        TextureDesc hd{};
        hd.width = mOutputExtent.width;
        hd.height = mOutputExtent.height;
        hd.format = mOutputFormat;
        hd.usage = TextureUsage::ColorAttachment | TextureUsage::TransferSrc | TextureUsage::Sampled;
        hd.debugName = "HeadlessBackbuffer";
        mHeadlessBackbuffer = CreateTexture(hd);
        if (!mHeadlessBackbuffer.IsValid()) {
            MNR_LOG_ERROR("VulkanRhiDevice::Initialize: headless backbuffer creation failed; rolling back.");
            CleanupResources();
            return false;
        }
        mSwapchainReady = true;
    }

    mInitialized = true;
    return true;
}

void VulkanRhiDevice::CleanupResources() {
    VkDevice dev = mCtx.GetDevice();
    if (dev != VK_NULL_HANDLE) {
        mCtx.WaitIdle();
    }

    ShutdownImGuiBackend();
    UnregisterSwapchainTextures();
    if (mHeadlessBackbuffer.IsValid()) {
        DestroyTexture(mHeadlessBackbuffer);
    }

    if (dev != VK_NULL_HANDLE) {
        for (auto& [k, fb] : mFramebufferCache) {
            if (fb) vkDestroyFramebuffer(dev, fb, nullptr);
        }
        mFramebufferCache.clear();
        for (auto& [k, rp] : mRenderPassCache) {
            if (rp) vkDestroyRenderPass(dev, rp, nullptr);
        }
        mRenderPassCache.clear();

        mPipelines.ForEachLive([dev](PipelineSlot& p) {
            if (p.pipeline) vkDestroyPipeline(dev, p.pipeline, nullptr);
            if (p.layout) vkDestroyPipelineLayout(dev, p.layout, nullptr);
        });
        mPipelines.Clear();

        mBindGroups.Clear();
        for (VkDescriptorPool pool : mDescriptorPools) {
            if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
        }
        mDescriptorPools.clear();

        mBindGroupLayouts.ForEachLive([dev](BindGroupLayoutSlot& l) {
            if (l.layout) vkDestroyDescriptorSetLayout(dev, l.layout, nullptr);
        });
        mBindGroupLayouts.Clear();

        mSamplers.ForEachLive([dev](SamplerSlot& s) {
            if (s.sampler) vkDestroySampler(dev, s.sampler, nullptr);
        });
        mSamplers.Clear();

        mTextureViews.ForEachLive([dev](TextureViewSlot& v) {
            if (v.view) vkDestroyImageView(dev, v.view, nullptr);
        });
        mTextureViews.Clear();

        mTextures.ForEachLive([this](TextureSlot& t) {
            if (!t.ownedBySwapchain) {
                mnr::rhi::DestroyImage(mCtx, t.gpu);
            }
        });
        mTextures.Clear();

        mBuffers.ForEachLive([this](BufferSlot& b) {
            mnr::rhi::DestroyBuffer(mCtx, b.gpu);
        });
        mBuffers.Clear();

        mSwapchain.Destroy(mCtx);
        mProfiler.Destroy(mCtx);
        DestroySyncObjects();
    }
    mCtx.Shutdown();
    mSwapchainReady = false;
    mNeedsSwapchainRecreate = false;
    mInitialized = false;
}

void VulkanRhiDevice::Shutdown() {
    if (!mInitialized) return;
    CleanupResources();
}

void VulkanRhiDevice::WaitIdle() {
    mCtx.WaitIdle();
}

void VulkanRhiDevice::CreateSyncObjects() {
    VkDevice dev = mCtx.GetDevice();
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = mCtx.GetGraphicsQueueFamily();
    MNR_VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &mCmdPool));

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = mCmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = kMaxFramesInFlight;
    MNR_VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, mCmdBuffers));

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        MNR_VK_CHECK(vkCreateSemaphore(dev, &sci, nullptr, &mImageAvailableSems[i]));
        MNR_VK_CHECK(vkCreateFence(dev, &fci, nullptr, &mInFlightFences[i]));
    }
    VkFenceCreateInfo unsignaledFci{};
    unsignaledFci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    MNR_VK_CHECK(vkCreateFence(dev, &unsignaledFci, nullptr, &mHostSyncFence));
}

void VulkanRhiDevice::DestroySyncObjects() {
    VkDevice dev = mCtx.GetDevice();
    DestroyRenderFinishedSemaphores();
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (mImageAvailableSems[i]) { vkDestroySemaphore(dev, mImageAvailableSems[i], nullptr); mImageAvailableSems[i] = VK_NULL_HANDLE; }
        if (mInFlightFences[i]) { vkDestroyFence(dev, mInFlightFences[i], nullptr); mInFlightFences[i] = VK_NULL_HANDLE; }
    }
    if (mHostSyncFence) { vkDestroyFence(dev, mHostSyncFence, nullptr); mHostSyncFence = VK_NULL_HANDLE; }
    if (mCmdPool) { vkDestroyCommandPool(dev, mCmdPool, nullptr); mCmdPool = VK_NULL_HANDLE; }
}

void VulkanRhiDevice::RecreateRenderFinishedSemaphores() {
    DestroyRenderFinishedSemaphores();
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    mRenderFinishedSems.resize(mSwapchainImageCount, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < mSwapchainImageCount; ++i) {
        MNR_VK_CHECK(vkCreateSemaphore(mCtx.GetDevice(), &sci, nullptr, &mRenderFinishedSems[i]));
    }
}

void VulkanRhiDevice::DestroyRenderFinishedSemaphores() {
    for (VkSemaphore s : mRenderFinishedSems) {
        if (s) vkDestroySemaphore(mCtx.GetDevice(), s, nullptr);
    }
    mRenderFinishedSems.clear();
}

void VulkanRhiDevice::RegisterSwapchainTextures() {
    UnregisterSwapchainTextures();
    mSwapchainTextures.reserve(mSwapchain.GetImageCount());
    for (uint32_t i = 0; i < mSwapchain.GetImageCount(); ++i) {
        TextureSlot slot{};
        slot.gpu.handle = mSwapchain.GetImage(i);
        slot.gpu.view = mSwapchain.GetImageView(i);
        slot.gpu.format = mSwapchain.GetFormat();
        slot.gpu.extent = mSwapchain.GetExtent();
        slot.gpu.mipLevels = 1;
        slot.gpu.arrayLayers = 1;
        slot.gpu.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        slot.gpu.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        slot.desc.width = mSwapchain.GetExtent().width;
        slot.desc.height = mSwapchain.GetExtent().height;
        slot.desc.format = mOutputFormat;
        slot.desc.usage = TextureUsage::ColorAttachment;
        slot.ownedBySwapchain = true;
        mSwapchainTextures.push_back(mTextures.Allocate(std::move(slot), "SwapchainImage"));
    }
}

void VulkanRhiDevice::UnregisterSwapchainTextures() {
    for (TextureHandle h : mSwapchainTextures) {
        if (auto* s = GetTexture(h)) {
            PurgeFramebuffersUsingView(s->gpu.view);
        }
        mTextures.Release(h);
    }
    mSwapchainTextures.clear();
}

FrameStatus VulkanRhiDevice::ResizeSwapchain(uint32_t width, uint32_t height) {
    mCtx.WaitIdle();
    mSwapchainReady = false;
    mNeedsSwapchainRecreate = true;
    if (width == 0 || height == 0) {
        return FrameStatus::Retry;
    }

    if (!mCtx.IsHeadless()) {
        UnregisterSwapchainTextures();
        VkResult vkRc = VK_SUCCESS;
        if (!mSwapchain.Create(mCtx, width, height, mVsync, &vkRc)) {
            return (vkRc == VK_ERROR_SURFACE_LOST_KHR) ? FrameStatus::SurfaceLost
                 : (vkRc == VK_ERROR_DEVICE_LOST)      ? FrameStatus::DeviceLost
                                                       : FrameStatus::Retry;
        }
        mOutputFormat = FromVkFormat(mSwapchain.GetFormat());
        mOutputExtent = {mSwapchain.GetExtent().width, mSwapchain.GetExtent().height};
        mSwapchainImageCount = mSwapchain.GetImageCount();
        RecreateRenderFinishedSemaphores();
        RegisterSwapchainTextures();
        if (mSwapchain.GetHandle() == VK_NULL_HANDLE || mSwapchainTextures.empty()) {
            return FrameStatus::Retry;
        }
    } else {
        if (mHeadlessBackbuffer.IsValid()) {
            DestroyTexture(mHeadlessBackbuffer);
        }
        mOutputExtent = {width, height};
        TextureDesc hd{};
        hd.width = width;
        hd.height = height;
        hd.format = mOutputFormat;
        hd.usage = TextureUsage::ColorAttachment | TextureUsage::TransferSrc | TextureUsage::Sampled;
        hd.debugName = "HeadlessBackbuffer";
        mHeadlessBackbuffer = CreateTexture(hd);
        if (!mHeadlessBackbuffer.IsValid()) {
            return FrameStatus::Fatal;
        }
    }

    mSwapchainReady = true;
    mNeedsSwapchainRecreate = false;
    return FrameStatus::Ready;
}

FrameStatus VulkanRhiDevice::BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                                        TextureHandle& outBackbufferTex, ICommandList*& outCmd) {
    outBackbufferTex = {};
    outCmd = nullptr;

    if (!mCtx.IsHeadless() &&
        (!mSwapchainReady || mSwapchain.GetHandle() == VK_NULL_HANDLE || mSwapchainTextures.empty())) {
        mNeedsSwapchainRecreate = true;
        return FrameStatus::Retry;
    }

    const uint32_t fi = mCurrentFrameIndex % kMaxFramesInFlight;
    VkDevice dev = mCtx.GetDevice();
    VkResult waitRc = vkWaitForFences(dev, 1, &mInFlightFences[fi], VK_TRUE, UINT64_MAX);
    if (waitRc != VK_SUCCESS) {
        return VkResultToFrameStatus(waitRc);
    }

    // Resolve GPU profiler timestamps from this frame slot's previous execution
    mProfiler.Resolve(mCtx, fi);
    mCachedTimings.clear();
    for (const auto& t : mProfiler.GetTimings()) {
        mCachedTimings.push_back({t.name, t.gpuMs, t.avgGpuMs});
    }

    uint32_t imgIdx = 0;
    if (!mCtx.IsHeadless()) {
        VkResult acq = vkAcquireNextImageKHR(dev, mSwapchain.GetHandle(), UINT64_MAX,
                                             mImageAvailableSems[fi], VK_NULL_HANDLE, &imgIdx);
        if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
            mSwapchainReady = false;
            mNeedsSwapchainRecreate = true;
            return FrameStatus::Retry;
        }
        if (acq == VK_ERROR_SURFACE_LOST_KHR) {
            mSwapchainReady = false;
            mNeedsSwapchainRecreate = true;
            return FrameStatus::SurfaceLost;
        }
        if (acq == VK_ERROR_DEVICE_LOST) {
            mSwapchainReady = false;
            return FrameStatus::DeviceLost;
        }
        if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
            mSwapchainReady = false;
            mNeedsSwapchainRecreate = true;
            return FrameStatus::Retry;
        }
#if !defined(MNR_PLATFORM_ANDROID)
        if (acq == VK_SUBOPTIMAL_KHR) {
            mNeedsSwapchainRecreate = true;
        }
#endif
        if (imgIdx >= mSwapchainTextures.size()) {
            MNR_LOG_ERROR("VulkanRhiDevice::BeginFrame: acquired image index %u out of bounds (count=%zu)",
                          imgIdx, mSwapchainTextures.size());
            mSwapchainReady = false;
            mNeedsSwapchainRecreate = true;
            return FrameStatus::Retry;
        }
        outBackbufferTex = mSwapchainTextures[imgIdx];
        if (auto* s = GetTexture(outBackbufferTex)) {
            s->gpu.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            s->state = ResourceState::Undefined;
        }
    } else {
        if (!mHeadlessBackbuffer.IsValid()) {
            return FrameStatus::Fatal;
        }
        imgIdx = 0;
        outBackbufferTex = mHeadlessBackbuffer;
    }

    // Keep mInFlightFences[fi] signaled until EndFrameAndPresent actually submits; any earlier failure never deadlocks.
    VkCommandBuffer cmd = mCmdBuffers[fi];
    VkResult resetCmdRc = vkResetCommandBuffer(cmd, 0);
    if (resetCmdRc != VK_SUCCESS) {
        AbortFrame(fi);
        return VkResultToFrameStatus(resetCmdRc);
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult beginRc = vkBeginCommandBuffer(cmd, &bi);
    if (beginRc != VK_SUCCESS) {
        AbortFrame(fi);
        return VkResultToFrameStatus(beginRc);
    }

    mFrameCmdList->Reset(cmd);
    outFrameIndex = fi;
    outBackbufferIndex = imgIdx;
    outCmd = mFrameCmdList.get();
    return FrameStatus::Ready;
}

bool VulkanRhiDevice::FlushAndRestartCommandList(ICommandList* cmdBase) {
    if (!cmdBase) return false;
    auto* vcmd = static_cast<VulkanCommandList*>(cmdBase);
    VkCommandBuffer cmd = vcmd->GetVkCommandBuffer();
    if (cmd == VK_NULL_HANDLE || vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        vcmd->Reset(VK_NULL_HANDLE);
        return false;
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    if (vkResetFences(mCtx.GetDevice(), 1, &mHostSyncFence) != VK_SUCCESS ||
        vkQueueSubmit(mCtx.GetGraphicsQueue(), 1, &si, mHostSyncFence) != VK_SUCCESS ||
        vkWaitForFences(mCtx.GetDevice(), 1, &mHostSyncFence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        vcmd->Reset(VK_NULL_HANDLE);
        return false;
    }

    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) {
        vcmd->Reset(VK_NULL_HANDLE);
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        vcmd->Reset(VK_NULL_HANDLE);
        return false;
    }
    vcmd->Reset(cmd);
    return true;
}

void VulkanRhiDevice::AbortFrame(uint32_t frameIndex) {
    const uint32_t fi = frameIndex % kMaxFramesInFlight;
    VkDevice dev = mCtx.GetDevice();
    if (mFrameCmdList) {
        mFrameCmdList->Reset(VK_NULL_HANDLE);
    }
    if (dev != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev);
        // Recreate image-available semaphore so an unconsumed acquire never stays signaled for the next frame
        if (!mCtx.IsHeadless() && mImageAvailableSems[fi] != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, mImageAvailableSems[fi], nullptr);
            mImageAvailableSems[fi] = VK_NULL_HANDLE;
            VkSemaphoreCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            if (vkCreateSemaphore(dev, &sci, nullptr, &mImageAvailableSems[fi]) != VK_SUCCESS) {
                MNR_LOG_ERROR("VulkanRhiDevice::AbortFrame: failed to recreate image-available semaphore");
            }
            mSwapchainReady = false;
            mNeedsSwapchainRecreate = true;
        }
    }
}

FrameStatus VulkanRhiDevice::EndFrameAndPresent(uint32_t frameIndex, uint32_t backbufferIndex) {
    const uint32_t fi = frameIndex % kMaxFramesInFlight;
    VkDevice dev = mCtx.GetDevice();
    VkCommandBuffer cmd = mCmdBuffers[fi];
    VkResult endRc = vkEndCommandBuffer(cmd);
    if (endRc != VK_SUCCESS) {
        AbortFrame(fi);
        return VkResultToFrameStatus(endRc);
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphore renderDone = VK_NULL_HANDLE;
    if (!mCtx.IsHeadless()) {
        if (backbufferIndex >= mRenderFinishedSems.size()) {
            AbortFrame(fi);
            return FrameStatus::Retry;
        }
        renderDone = mRenderFinishedSems[backbufferIndex];
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &mImageAvailableSems[fi];
        si.pWaitDstStageMask = &waitStage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &renderDone;
    }

    VkResult resetFenceRc = vkResetFences(dev, 1, &mInFlightFences[fi]);
    if (resetFenceRc != VK_SUCCESS) {
        AbortFrame(fi);
        return VkResultToFrameStatus(resetFenceRc);
    }
    VkResult subRc = vkQueueSubmit(mCtx.GetGraphicsQueue(), 1, &si, mInFlightFences[fi]);
    if (subRc != VK_SUCCESS) {
        // Restore fence to signaled state so a subsequent BeginFrame never deadlocks on vkWaitForFences
        vkDeviceWaitIdle(dev);
        vkDestroyFence(dev, mInFlightFences[fi], nullptr);
        mInFlightFences[fi] = VK_NULL_HANDLE;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (vkCreateFence(dev, &fci, nullptr, &mInFlightFences[fi]) != VK_SUCCESS) {
            MNR_LOG_ERROR("VulkanRhiDevice::EndFrameAndPresent: failed to restore signaled fence after submit error");
        }
        AbortFrame(fi);
        return VkResultToFrameStatus(subRc);
    }

    FrameStatus status = FrameStatus::Ready;
    if (!mCtx.IsHeadless()) {
        VkSwapchainKHR sc = mSwapchain.GetHandle();
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &renderDone;
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc;
        pi.pImageIndices = &backbufferIndex;
        VkResult pres = vkQueuePresentKHR(mCtx.GetGraphicsQueue(), &pi);
        if (pres == VK_ERROR_SURFACE_LOST_KHR) {
            mSwapchainReady = false;
            mNeedsSwapchainRecreate = true;
            status = FrameStatus::SurfaceLost;
        } else if (pres == VK_ERROR_DEVICE_LOST) {
            mSwapchainReady = false;
            status = FrameStatus::DeviceLost;
        } else if (pres == VK_ERROR_OUT_OF_DATE_KHR) {
            mSwapchainReady = false;
            mNeedsSwapchainRecreate = true;
            status = FrameStatus::Retry;
        }
#if !defined(MNR_PLATFORM_ANDROID)
        else if (pres == VK_SUBOPTIMAL_KHR) {
            mNeedsSwapchainRecreate = true;
        }
#endif
    } else {
        VkResult waitRc = vkWaitForFences(mCtx.GetDevice(), 1, &mInFlightFences[fi], VK_TRUE, UINT64_MAX);
        if (waitRc != VK_SUCCESS) {
            return VkResultToFrameStatus(waitRc);
        }
        mProfiler.Resolve(mCtx, fi);
        mCachedTimings.clear();
        for (const auto& t : mProfiler.GetTimings()) {
            mCachedTimings.push_back({t.name, t.gpuMs, t.avgGpuMs});
        }
    }

    mCurrentFrameIndex = (mCurrentFrameIndex + 1) % kMaxFramesInFlight;
    return status;
}

bool VulkanRhiDevice::ImmediateSubmit(const std::function<void(ICommandList&)>& fn) {
    return mCtx.ImmediateSubmit([&](VkCommandBuffer rawCmd) {
        VulkanCommandList immCmd(*this);
        immCmd.Reset(rawCmd);
        fn(immCmd);
    });
}

ImmediateSubmitResult VulkanRhiDevice::ImmediateSubmitWithTimestamps(
    uint32_t markerCount,
    const std::function<void(ICommandList&, const std::function<void(uint32_t)>& writeTimestamp)>& fn,
    std::vector<double>& outMarkerMsFromZero) {
    ImmediateSubmitResult res{};
    outMarkerMsFromZero.clear();
    VkQueryPool tsPool = VK_NULL_HANDLE;
    if (markerCount >= 2u && mCtx.GetCaps().supportsTimestampQueries) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                  VK_QUERY_TYPE_TIMESTAMP, markerCount, 0};
        if (vkCreateQueryPool(mCtx.GetDevice(), &qci, nullptr, &tsPool) != VK_SUCCESS) {
            tsPool = VK_NULL_HANDLE;
        }
    }

    res.executedOk = mCtx.ImmediateSubmit([&](VkCommandBuffer rawCmd) {
        if (tsPool != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(rawCmd, tsPool, 0, markerCount);
        }
        VulkanCommandList immCmd(*this);
        immCmd.Reset(rawCmd);
        auto writeMarker = [rawCmd, tsPool, markerCount](uint32_t idx) {
            if (tsPool != VK_NULL_HANDLE && idx < markerCount) {
                vkCmdWriteTimestamp(rawCmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsPool, idx);
            }
        };
        fn(immCmd, writeMarker);
    });

    if (tsPool != VK_NULL_HANDLE) {
        if (res.executedOk) {
            std::vector<uint64_t> ts(markerCount, 0u);
            if (vkGetQueryPoolResults(mCtx.GetDevice(), tsPool, 0, markerCount,
                                      ts.size() * sizeof(uint64_t), ts.data(),
                                      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                bool monotonic = true;
                for (uint32_t i = 1; i < markerCount; ++i) {
                    if (ts[i] < ts[i - 1]) { monotonic = false; break; }
                }
                if (monotonic) {
                    const double nsToMs = static_cast<double>(mCtx.GetCaps().timestampPeriodNs) * 1e-6;
                    outMarkerMsFromZero.resize(markerCount, 0.0);
                    for (uint32_t i = 0; i < markerCount; ++i) {
                        outMarkerMsFromZero[i] = static_cast<double>(ts[i] - ts[0]) * nsToMs;
                    }
                    res.timestampsValid = true;
                }
            }
        }
        vkDestroyQueryPool(mCtx.GetDevice(), tsPool, nullptr);
    }
    return res;
}

// ============================================================================
// Buffers
// ============================================================================

BufferHandle VulkanRhiDevice::CreateBuffer(const BufferDesc& desc) {
    BufferSlot slot{};
    slot.desc = desc;
    slot.gpu = mnr::rhi::CreateBuffer(
        mCtx, desc.size, ToVkBufferUsage(desc.usage),
        ToVmaMemoryUsage(desc.memory), desc.persistentlyMapped, desc.debugName);
    if (!slot.gpu.IsValid()) return {};
    return mBuffers.Allocate(std::move(slot), desc.debugName);
}

BufferHandle VulkanRhiDevice::CreateBufferWithData(const void* data, uint64_t size,
                                                   BufferUsage usage, const char* debugName) {
    BufferSlot slot{};
    slot.desc.size = size;
    slot.desc.usage = usage;
    slot.desc.memory = MemoryUsage::GpuOnly;
    slot.desc.debugName = debugName;
    slot.gpu = mnr::rhi::CreateDeviceBufferWithData(mCtx, data, size, ToVkBufferUsage(usage), debugName);
    if (!slot.gpu.IsValid()) return {};
    return mBuffers.Allocate(std::move(slot), debugName);
}

void VulkanRhiDevice::UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset) {
    auto* s = GetBuffer(buf);
    if (!s || !data || size == 0 || offset + size > s->gpu.size) return;
    if (s->gpu.mapped) {
        std::memcpy(static_cast<uint8_t*>(s->gpu.mapped) + offset, data, static_cast<size_t>(size));
        if (s->gpu.allocation != VK_NULL_HANDLE) {
            vmaFlushAllocation(mCtx.GetAllocator(), s->gpu.allocation, offset, size);
        }
    } else if (offset == 0) {
        mnr::rhi::UpdateBuffer(mCtx, s->gpu, data, size);
    } else {
        GpuBuffer staging = mnr::rhi::CreateBuffer(mCtx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                   VMA_MEMORY_USAGE_CPU_ONLY, true, "UpdateBufOffsetStaging");
        if (!staging.IsValid() || !staging.mapped) {
            MNR_LOG_ERROR("VulkanRhiDevice::UpdateBuffer: staging buffer allocation failed");
            mnr::rhi::DestroyBuffer(mCtx, staging);
            return;
        }
        std::memcpy(staging.mapped, data, static_cast<size_t>(size));
        vmaFlushAllocation(mCtx.GetAllocator(), staging.allocation, 0, size);
        if (!mCtx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                VkBufferCopy region{0, offset, size};
                vkCmdCopyBuffer(cmd, staging.handle, s->gpu.handle, 1, &region);
            })) {
            MNR_LOG_ERROR("VulkanRhiDevice::UpdateBuffer: GPU upload submission failed");
        }
        mnr::rhi::DestroyBuffer(mCtx, staging);
    }
}

void* VulkanRhiDevice::GetBufferMappedPtr(BufferHandle buf) const {
    auto* s = GetBuffer(buf);
    return s ? s->gpu.mapped : nullptr;
}

uint64_t VulkanRhiDevice::GetBufferSize(BufferHandle buf) const {
    auto* s = GetBuffer(buf);
    return s ? s->gpu.size : 0;
}

void VulkanRhiDevice::FlushMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) {
    auto* s = GetBuffer(buf);
    if (!s || !s->gpu.allocation) return;
    vmaFlushAllocation(mCtx.GetAllocator(), s->gpu.allocation, offset, size == 0 ? VK_WHOLE_SIZE : size);
}

void VulkanRhiDevice::InvalidateMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) {
    auto* s = GetBuffer(buf);
    if (!s || !s->gpu.allocation) return;
    vmaInvalidateAllocation(mCtx.GetAllocator(), s->gpu.allocation, offset, size == 0 ? VK_WHOLE_SIZE : size);
}

void VulkanRhiDevice::DestroyBuffer(BufferHandle& buf) {
    if (auto* s = GetBuffer(buf)) {
        mnr::rhi::DestroyBuffer(mCtx, s->gpu);
    }
    mBuffers.Release(buf);
    buf = {};
}

bool VulkanRhiDevice::CreateExternalSharedBuffer(uint64_t byteSize, BufferUsage usage,
                                                 ExternalSharedBufferInfo& outInfo,
                                                 const char* debugName) {
    outInfo = {};
    GpuBuffer gpu{};
    void* nativeHandle = nullptr;
    const VkBufferUsageFlags vkUsage = ToVkBufferUsage(usage);
#if defined(MNR_PLATFORM_ANDROID)
    bool ok = mnr::rhi::CreateExternalAhbBuffer(mCtx, byteSize, vkUsage, gpu, &nativeHandle, debugName);
#else
    (void)byteSize; (void)vkUsage; (void)debugName;
    bool ok = false;
#endif
    if (!ok || !gpu.IsValid()) return false;

    BufferSlot slot{};
    slot.gpu = gpu;
    slot.desc.size = gpu.size;
    slot.desc.usage = usage;
    outInfo.buffer = mBuffers.Allocate(std::move(slot), debugName);
    outInfo.nativeHandle = nativeHandle;
    outInfo.mappedPtr = gpu.mapped;
    outInfo.size = gpu.size;
    outInfo.usesForeignQueue = gpu.usesForeignQueue;
    return true;
}

void VulkanRhiDevice::DestroyExternalSharedBuffer(ExternalSharedBufferInfo& info) {
    if (info.buffer.IsValid()) {
        DestroyBuffer(info.buffer);
    }
    if (info.nativeHandle) {
#if defined(MNR_PLATFORM_ANDROID)
        mnr::rhi::ReleaseExternalAhbHandle(info.nativeHandle);
#endif
        info.nativeHandle = nullptr;
    }
    info = {};
}

// ============================================================================
// Textures & Views
// ============================================================================

TextureHandle VulkanRhiDevice::CreateTexture(const TextureDesc& desc) {
    VkFormat vkFmt = ToVkFormat(desc.format);
    VkImageAspectFlags aspect = IsDepthFormat(desc.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t layers = (desc.type == TextureType::TexCube) ? 6u : std::max(desc.arrayLayers, 1u);
    uint32_t mips = std::max(desc.mipLevels, 1u);

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = 0;
    if (desc.type == TextureType::TexCube) ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (HasFlag(desc.usage, TextureUsage::MutableFormat)) {
        ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    }
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = vkFmt;
    ici.extent = {std::max(desc.width, 1u), std::max(desc.height, 1u), 1};
    ici.mipLevels = mips;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = ToVkImageUsage(desc.usage);
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    GpuImage gpu{};
    gpu.format = vkFmt;
    gpu.extent = {ici.extent.width, ici.extent.height};
    gpu.mipLevels = mips;
    gpu.arrayLayers = layers;
    gpu.aspect = aspect;
    gpu.layout = VK_IMAGE_LAYOUT_UNDEFINED;

    MNR_VK_CHECK(vmaCreateImage(mCtx.GetAllocator(), &ici, &aci, &gpu.handle, &gpu.allocation, nullptr));

    VkImageViewUsageCreateInfo defaultViewUsage{};
    const bool isSrgbFmt = (desc.format == Format::R8G8B8A8_Srgb || desc.format == Format::B8G8R8A8_Srgb);
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    if (isSrgbFmt && HasFlag(desc.usage, TextureUsage::Storage)) {
        defaultViewUsage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        defaultViewUsage.usage = ToVkImageUsage(desc.usage) & ~VK_IMAGE_USAGE_STORAGE_BIT;
        ivci.pNext = &defaultViewUsage;
    }
    ivci.image = gpu.handle;
    ivci.viewType = ToVkImageViewType(desc.type);
    ivci.format = vkFmt;
    ivci.subresourceRange = {aspect, 0, mips, 0, layers};
    MNR_VK_CHECK(vkCreateImageView(mCtx.GetDevice(), &ivci, nullptr, &gpu.view));

    if (desc.debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(gpu.handle), desc.debugName);
    }

    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc = desc;
    slot.desc.mipLevels = mips;
    slot.desc.arrayLayers = layers;
    slot.state = ResourceState::Undefined;
    return mTextures.Allocate(std::move(slot), desc.debugName);
}

TextureViewHandle VulkanRhiDevice::CreateTextureView(const TextureViewDesc& desc) {
    auto* parent = GetTexture(desc.texture);
    if (!parent || !parent->gpu.IsValid()) return {};

    VkFormat fmt = (desc.format == Format::Undefined) ? parent->gpu.format : ToVkFormat(desc.format);
    VkImageViewUsageCreateInfo viewUsage{};
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    if (desc.usageOverride != TextureUsage::None) {
        viewUsage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        viewUsage.usage = ToVkImageUsage(desc.usageOverride);
        ivci.pNext = &viewUsage;
    }
    ivci.image = parent->gpu.handle;
    ivci.viewType = ToVkImageViewType(desc.viewType);
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = parent->gpu.aspect;
    ivci.subresourceRange.baseMipLevel = desc.baseMipLevel;
    ivci.subresourceRange.levelCount = std::max(desc.levelCount, 1u);
    ivci.subresourceRange.baseArrayLayer = desc.baseArrayLayer;
    ivci.subresourceRange.layerCount = std::max(desc.layerCount, 1u);

    VkImageView view = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateImageView(mCtx.GetDevice(), &ivci, nullptr, &view));
    if (desc.debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, reinterpret_cast<uint64_t>(view), desc.debugName);
    }

    TextureViewSlot slot{};
    slot.view = view;
    slot.parentTex = desc.texture;
    slot.desc = desc;
    return mTextureViews.Allocate(std::move(slot), desc.debugName);
}

void VulkanRhiDevice::DestroyTextureView(TextureViewHandle& view) {
    if (auto* v = GetTextureView(view)) {
        PurgeFramebuffersUsingView(v->view);
        if (v->view) vkDestroyImageView(mCtx.GetDevice(), v->view, nullptr);
    }
    mTextureViews.Release(view);
    view = {};
}

void VulkanRhiDevice::DestroyTexture(TextureHandle& tex) {
    if (auto* s = GetTexture(tex)) {
        if (!s->ownedBySwapchain) {
            PurgeFramebuffersUsingView(s->gpu.view);
            mnr::rhi::DestroyImage(mCtx, s->gpu);
        }
    }
    mTextures.Release(tex);
    tex = {};
}

TextureDesc VulkanRhiDevice::GetTextureDesc(TextureHandle tex) const {
    auto* s = GetTexture(tex);
    return s ? s->desc : TextureDesc{};
}

ResourceState VulkanRhiDevice::GetTextureState(TextureHandle tex) const {
    auto* s = GetTexture(tex);
    return s ? s->state : ResourceState::Undefined;
}

TextureHandle VulkanRhiDevice::CreateTexture2DFromRGBA8(const uint8_t* pixels, uint32_t width, uint32_t height,
                                                        bool srgb, const char* debugName) {
    GpuImage gpu = mnr::rhi::CreateTexture2DFromRGBA8(mCtx, pixels, width, height, srgb, debugName);
    if (!gpu.IsValid()) return {};
    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc.width = width;
    slot.desc.height = height;
    slot.desc.mipLevels = gpu.mipLevels;
    slot.desc.arrayLayers = 1;
    slot.desc.type = TextureType::Tex2D;
    slot.desc.format = srgb ? Format::R8G8B8A8_Srgb : Format::R8G8B8A8_Unorm;
    slot.desc.usage = TextureUsage::Sampled | TextureUsage::TransferDst | TextureUsage::TransferSrc;
    slot.state = ResourceState::ShaderRead;
    return mTextures.Allocate(std::move(slot), debugName);
}

TextureHandle VulkanRhiDevice::CreateTexture2DArrayFromRGBA8(const std::vector<const uint8_t*>& layerPixels,
                                                             uint32_t width, uint32_t height, bool srgb,
                                                             const char* debugName) {
    GpuImage gpu = mnr::rhi::CreateTexture2DArrayFromRGBA8(mCtx, layerPixels, width, height, srgb, debugName);
    if (!gpu.IsValid()) return {};
    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc.width = width;
    slot.desc.height = height;
    slot.desc.mipLevels = gpu.mipLevels;
    slot.desc.arrayLayers = gpu.arrayLayers;
    slot.desc.type = TextureType::Tex2DArray;
    slot.desc.format = srgb ? Format::R8G8B8A8_Srgb : Format::R8G8B8A8_Unorm;
    slot.desc.usage = TextureUsage::Sampled | TextureUsage::TransferDst | TextureUsage::TransferSrc;
    slot.state = ResourceState::ShaderRead;
    return mTextures.Allocate(std::move(slot), debugName);
}

TextureHandle VulkanRhiDevice::CreateTexture2DArrayCompressed(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                              uint32_t width, uint32_t height, Format fmt,
                                                              const char* debugName) {
    uint64_t totalBytesU64 = 0;
    std::string valErr;
    if (!ValidateCompressedTexture2DArrayUpload(layerMips, width, height, fmt, 16u, totalBytesU64, &valErr)) {
        MNR_LOG_ERROR("CreateTexture2DArrayCompressed('%s'): validation failed: %s",
                      debugName ? debugName : "?", valErr.c_str());
        return {};
    }
    const VkFormat vkFmt = ToVkFormat(fmt);
    if (vkFmt == VK_FORMAT_UNDEFINED) return {};

    // Verify hardware compressed format support before allocating
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(mCtx.GetPhysicalDevice(), vkFmt, &fp);
    if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0) {
        MNR_LOG_ERROR("CreateTexture2DArrayCompressed: format %u unsupported for sampled optimal tiling.",
                      static_cast<uint32_t>(fmt));
        return {};
    }

    const uint32_t layers = static_cast<uint32_t>(layerMips.size());
    const uint32_t mipLevels = static_cast<uint32_t>(layerMips[0].size());
    const VkDeviceSize totalBytes = static_cast<VkDeviceSize>(totalBytesU64);

    GpuImage gpu{};
    gpu.format = vkFmt;
    gpu.extent = {width, height};
    gpu.mipLevels = mipLevels;
    gpu.arrayLayers = layers;
    gpu.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    gpu.layout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = vkFmt;
    ici.extent = {width, height, 1};
    ici.mipLevels = mipLevels;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    VkResult imgRc = vmaCreateImage(mCtx.GetAllocator(), &ici, &aci, &gpu.handle, &gpu.allocation, nullptr);
    if (imgRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateTexture2DArrayCompressed: vmaCreateImage failed (%s)", VkResultToString(imgRc));
        return {};
    }

    VkImageViewCreateInfo iv{};
    iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    iv.image = gpu.handle;
    iv.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    iv.format = vkFmt;
    iv.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, layers};
    VkResult viewRc = vkCreateImageView(mCtx.GetDevice(), &iv, nullptr, &gpu.view);
    if (viewRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateTexture2DArrayCompressed: vkCreateImageView failed (%s)", VkResultToString(viewRc));
        mnr::rhi::DestroyImage(mCtx, gpu);
        return {};
    }
    if (debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(gpu.handle), debugName);
    }

    GpuBuffer staging = mnr::rhi::CreateBuffer(mCtx, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                               VMA_MEMORY_USAGE_CPU_ONLY, true, "CompressedArrayStaging");
    if (!staging.IsValid() || !staging.mapped) {
        mnr::rhi::DestroyBuffer(mCtx, staging);
        mnr::rhi::DestroyImage(mCtx, gpu);
        return {};
    }
    auto* dstPtr = static_cast<uint8_t*>(staging.mapped);
    std::vector<VkBufferImageCopy> copies;
    copies.reserve(static_cast<size_t>(layers) * mipLevels);
    VkDeviceSize offset = 0;
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t m = 0; m < mipLevels; ++m) {
            offset = (offset + 15u) & ~static_cast<VkDeviceSize>(15u);
            const auto& md = layerMips[l][m];
            std::memcpy(dstPtr + offset, md.bytes, md.byteSize);
            VkBufferImageCopy c{};
            c.bufferOffset = offset;
            c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, 1};
            c.imageExtent = {std::max(1u, md.width), std::max(1u, md.height), 1};
            copies.push_back(c);
            offset += md.byteSize;
        }
    }
    vmaFlushAllocation(mCtx.GetAllocator(), staging.allocation, 0, totalBytes);

    const bool uploadOk = mCtx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        mnr::rhi::TransitionRawImage(cmd, gpu.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                     mipLevels, layers);

        vkCmdCopyBufferToImage(cmd, staging.handle, gpu.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(copies.size()), copies.data());

        mnr::rhi::TransitionRawImage(cmd, gpu.handle, VK_IMAGE_ASPECT_COLOR_BIT,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_ACCESS_SHADER_READ_BIT,
                                     mipLevels, layers);
    });
    mnr::rhi::DestroyBuffer(mCtx, staging);
    if (!uploadOk) {
        mnr::rhi::DestroyImage(mCtx, gpu);
        return {};
    }
    gpu.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    TextureSlot slot{};
    slot.gpu = gpu;
    slot.desc.width = width;
    slot.desc.height = height;
    slot.desc.mipLevels = gpu.mipLevels;
    slot.desc.arrayLayers = gpu.arrayLayers;
    slot.desc.type = TextureType::Tex2DArray;
    slot.desc.format = fmt;
    slot.desc.usage = TextureUsage::Sampled | TextureUsage::TransferDst;
    slot.state = ResourceState::ShaderRead;
    return mTextures.Allocate(std::move(slot), debugName);
}

void VulkanRhiDevice::UploadTexture2DRGBA16F(TextureHandle dst, const float* rgbaFloats) {
    auto* s = GetTexture(dst);
    if (!s || !rgbaFloats) return;
    mnr::rhi::UploadImage2DRGBA16F(mCtx, s->gpu, rgbaFloats);
    s->state = ResourceState::ShaderRead;
}

void VulkanRhiDevice::UploadTexture2DRGBA8(TextureHandle dst, const uint8_t* rgbaBytes) {
    auto* s = GetTexture(dst);
    if (!s || !rgbaBytes) return;
    mnr::rhi::UploadImage2DRGBA8(mCtx, s->gpu, rgbaBytes);
    s->state = ResourceState::ShaderRead;
}

bool VulkanRhiDevice::ReadbackTextureRaw(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) {
    auto* s = GetTexture(tex);
    if (!s || !s->gpu.IsValid()) return false;
    bool ok = mnr::rhi::ReadbackImageRaw(mCtx, s->gpu, bytesPerPixel, outBytes);
    // ReadbackImageRaw restores original layout
    return ok;
}

// ============================================================================
// Samplers, BindGroupLayouts & BindGroups
// ============================================================================

SamplerHandle VulkanRhiDevice::CreateSampler(const SamplerDesc& desc) {
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = ToVkFilter(desc.magFilter);
    sci.minFilter = ToVkFilter(desc.minFilter);
    sci.mipmapMode = ToVkMipFilter(desc.mipFilter);
    sci.addressModeU = ToVkAddressMode(desc.addressU);
    sci.addressModeV = ToVkAddressMode(desc.addressV);
    sci.addressModeW = ToVkAddressMode(desc.addressW);
    sci.compareEnable = desc.compareEnable ? VK_TRUE : VK_FALSE;
    sci.compareOp = ToVkCompareOp(desc.compareOp);
    VkPhysicalDeviceFeatures feats{};
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceFeatures(mCtx.GetPhysicalDevice(), &feats);
    vkGetPhysicalDeviceProperties(mCtx.GetPhysicalDevice(), &props);
    if (desc.maxAnisotropy > 1.0f && feats.samplerAnisotropy) {
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy = std::min(desc.maxAnisotropy, props.limits.maxSamplerAnisotropy);
    } else {
        sci.anisotropyEnable = VK_FALSE;
        sci.maxAnisotropy = 1.0f;
    }
    sci.minLod = 0.0f;
    sci.maxLod = desc.maxLod;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;

    VkSampler smp = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateSampler(mCtx.GetDevice(), &sci, nullptr, &smp));
    return mSamplers.Allocate(SamplerSlot{smp}, desc.debugName);
}

void VulkanRhiDevice::DestroySampler(SamplerHandle& sampler) {
    if (auto* s = GetSampler(sampler)) {
        if (s->sampler) vkDestroySampler(mCtx.GetDevice(), s->sampler, nullptr);
    }
    mSamplers.Release(sampler);
    sampler = {};
}

BindGroupLayoutHandle VulkanRhiDevice::CreateBindGroupLayout(const BindGroupLayoutDesc& desc) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(desc.entries.size());
    for (const auto& e : desc.entries) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = e.binding;
        b.descriptorType = ToVkDescriptorType(e.type);
        b.descriptorCount = std::max(e.count, 1u);
        b.stageFlags = ToVkShaderStages(e.stages);
        bindings.push_back(b);
    }

    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();

    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateDescriptorSetLayout(mCtx.GetDevice(), &ci, nullptr, &layout));
    if (desc.debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, reinterpret_cast<uint64_t>(layout), desc.debugName);
    }
    return mBindGroupLayouts.Allocate(BindGroupLayoutSlot{layout}, desc.debugName);
}

void VulkanRhiDevice::DestroyBindGroupLayout(BindGroupLayoutHandle& layout) {
    if (auto* l = GetBindGroupLayout(layout)) {
        if (l->layout) vkDestroyDescriptorSetLayout(mCtx.GetDevice(), l->layout, nullptr);
    }
    mBindGroupLayouts.Release(layout);
    layout = {};
}

VkDescriptorPool VulkanRhiDevice::AllocateDescriptorPoolChunk() {
    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         256},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,  64},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         512},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,         2048},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          256},
        {VK_DESCRIPTOR_TYPE_SAMPLER,                512},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 256;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
    dpci.pPoolSizes = poolSizes;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    MNR_VK_CHECK(vkCreateDescriptorPool(mCtx.GetDevice(), &dpci, nullptr, &pool));
    mDescriptorPools.push_back(pool);
    return pool;
}

BindGroupHandle VulkanRhiDevice::CreateBindGroup(const BindGroupDesc& desc) {
    auto* layoutSlot = GetBindGroupLayout(desc.layout);
    if (!layoutSlot) return {};

    if (mDescriptorPools.empty()) {
        AllocateDescriptorPoolChunk();
    }

    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorPool ownerPool = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &layoutSlot->layout;

    VkResult rc = VK_ERROR_OUT_OF_POOL_MEMORY;
    for (auto it = mDescriptorPools.rbegin(); it != mDescriptorPools.rend(); ++it) {
        dsai.descriptorPool = *it;
        rc = vkAllocateDescriptorSets(mCtx.GetDevice(), &dsai, &set);
        if (rc == VK_SUCCESS) {
            ownerPool = *it;
            break;
        }
        if (rc != VK_ERROR_OUT_OF_POOL_MEMORY && rc != VK_ERROR_FRAGMENTED_POOL) {
            MNR_VK_CHECK(rc);
        }
    }
    if (rc != VK_SUCCESS) {
        ownerPool = AllocateDescriptorPoolChunk();
        dsai.descriptorPool = ownerPool;
        MNR_VK_CHECK(vkAllocateDescriptorSets(mCtx.GetDevice(), &dsai, &set));
    }

    BindGroupHandle handle = mBindGroups.Allocate(BindGroupSlot{set, ownerPool, desc.layout}, desc.debugName);
    if (!desc.entries.empty()) {
        UpdateBindGroup(handle, desc.entries);
    }
    return handle;
}

void VulkanRhiDevice::UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) {
    auto* g = GetBindGroup(group);
    if (!g || entries.empty()) return;

    std::vector<VkDescriptorBufferInfo> bufInfos;
    std::vector<VkDescriptorImageInfo> imgInfos;
    bufInfos.reserve(entries.size());
    imgInfos.reserve(entries.size());
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(entries.size());

    for (const auto& e : entries) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = g->set;
        w.dstBinding = e.binding;
        w.dstArrayElement = e.arrayElement;
        w.descriptorCount = 1;
        w.descriptorType = ToVkDescriptorType(e.type);

        if (e.type == BindingType::UniformBuffer ||
            e.type == BindingType::UniformBufferDynamic ||
            e.type == BindingType::StorageBuffer) {
            auto* b = GetBuffer(e.buffer);
            if (!b) continue;
            VkDescriptorBufferInfo bi{};
            bi.buffer = b->gpu.handle;
            bi.offset = e.bufferOffset;
            bi.range = (e.bufferRange == 0) ? VK_WHOLE_SIZE : e.bufferRange;
            bufInfos.push_back(bi);
            w.pBufferInfo = &bufInfos.back();
        } else if (e.type == BindingType::Sampler) {
            auto* smp = GetSampler(e.sampler);
            if (!smp) continue;
            VkDescriptorImageInfo ii{};
            ii.sampler = smp->sampler;
            imgInfos.push_back(ii);
            w.pImageInfo = &imgInfos.back();
        } else {
            VkImageView view = VK_NULL_HANDLE;
            bool isDepth = false;
            if (e.textureView.IsValid()) {
                if (auto* v = GetTextureView(e.textureView)) {
                    view = v->view;
                    if (auto* p = GetTexture(v->parentTex)) isDepth = IsDepthFormat(p->desc.format);
                }
            } else if (e.texture.IsValid()) {
                if (auto* t = GetTexture(e.texture)) {
                    view = t->gpu.view;
                    isDepth = IsDepthFormat(t->desc.format);
                }
            }
            if (view == VK_NULL_HANDLE) continue;

            VkDescriptorImageInfo ii{};
            ii.imageView = view;
            ii.imageLayout = (e.type == BindingType::StorageTexture)
                ? VK_IMAGE_LAYOUT_GENERAL
                : ToVkLayout(e.textureState, isDepth);
            imgInfos.push_back(ii);
            w.pImageInfo = &imgInfos.back();
        }
        writes.push_back(w);
    }

    if (!writes.empty()) {
        vkUpdateDescriptorSets(mCtx.GetDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void VulkanRhiDevice::DestroyBindGroup(BindGroupHandle& group) {
    if (auto* g = GetBindGroup(group)) {
        if (g->set && g->ownerPool) {
            vkFreeDescriptorSets(mCtx.GetDevice(), g->ownerPool, 1, &g->set);
        }
    }
    mBindGroups.Release(group);
    group = {};
}

// ============================================================================
// Pipelines & RenderPass/Framebuffer Cache
// ============================================================================

VkRenderPass VulkanRhiDevice::GetOrCreateRenderPass(const RenderPassKey& key) {
    auto it = mRenderPassCache.find(key);
    if (it != mRenderPassCache.end()) return it->second;

    std::array<VkAttachmentDescription, 9> atts{};
    std::array<VkAttachmentReference, 8> colorRefs{};
    uint32_t attCount = 0;

    for (uint32_t i = 0; i < key.colorCount; ++i) {
        auto& a = atts[attCount];
        a.format = key.colorFormats[i];
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = key.colorLoads[i];
        a.storeOp = key.colorStores[i];
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = key.colorInitLayouts[i];
        a.finalLayout = key.colorFinalLayouts[i];
        colorRefs[i] = {attCount, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        ++attCount;
    }

    VkAttachmentReference depthRef{};
    if (key.hasDepth) {
        auto& d = atts[attCount];
        d.format = key.depthFormat;
        d.samples = VK_SAMPLE_COUNT_1_BIT;
        d.loadOp = key.depthLoad;
        d.storeOp = key.depthStore;
        d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        d.initialLayout = key.depthInitLayout;
        d.finalLayout = key.depthFinalLayout;
        depthRef = {attCount, key.depthReadOnly ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        ++attCount;
    }

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = key.colorCount;
    subpass.pColorAttachments = key.colorCount ? colorRefs.data() : nullptr;
    subpass.pDepthStencilAttachment = key.hasDepth ? &depthRef : nullptr;

    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = attCount;
    rpci.pAttachments = atts.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;

    VkRenderPass rp = VK_NULL_HANDLE;
    VkResult rpRc = vkCreateRenderPass(mCtx.GetDevice(), &rpci, nullptr, &rp);
    if (rpRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::GetOrCreateRenderPass: vkCreateRenderPass failed (%s)", VkResultToString(rpRc));
        return VK_NULL_HANDLE;
    }
    mRenderPassCache.emplace(key, rp);
    return rp;
}

VkFramebuffer VulkanRhiDevice::GetOrCreateFramebuffer(const FramebufferKey& key) {
    auto it = mFramebufferCache.find(key);
    if (it != mFramebufferCache.end()) return it->second;

    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = key.rp;
    fbci.attachmentCount = key.viewCount;
    fbci.pAttachments = key.views.data();
    fbci.width = key.width;
    fbci.height = key.height;
    fbci.layers = 1;

    VkFramebuffer fb = VK_NULL_HANDLE;
    VkResult fbRc = vkCreateFramebuffer(mCtx.GetDevice(), &fbci, nullptr, &fb);
    if (fbRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::GetOrCreateFramebuffer: vkCreateFramebuffer failed (%s)", VkResultToString(fbRc));
        return VK_NULL_HANDLE;
    }
    mFramebufferCache.emplace(key, fb);
    return fb;
}

void VulkanRhiDevice::PurgeFramebuffersUsingView(VkImageView view) {
    if (view == VK_NULL_HANDLE) return;
    VkDevice dev = mCtx.GetDevice();
    for (auto it = mFramebufferCache.begin(); it != mFramebufferCache.end(); ) {
        bool uses = false;
        for (uint32_t i = 0; i < it->first.viewCount; ++i) {
            if (it->first.views[i] == view) { uses = true; break; }
        }
        if (uses) {
            if (it->second) vkDestroyFramebuffer(dev, it->second, nullptr);
            it = mFramebufferCache.erase(it);
        } else {
            ++it;
        }
    }
}

VulkanRhiDevice::RenderPassKey VulkanRhiDevice::BuildCompatibleRenderPassKey(const GraphicsPipelineDesc& desc) const {
    RenderPassKey rpKey{};
    rpKey.colorCount = static_cast<uint32_t>(std::min<size_t>(desc.colorFormats.size(), 8));
    for (uint32_t i = 0; i < rpKey.colorCount; ++i) {
        rpKey.colorFormats[i] = ToVkFormat(desc.colorFormats[i]);
        rpKey.colorLoads[i] = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        rpKey.colorStores[i] = VK_ATTACHMENT_STORE_OP_STORE;
        rpKey.colorInitLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        rpKey.colorFinalLayouts[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    if (desc.depthFormat != Format::Undefined) {
        rpKey.hasDepth = true;
        rpKey.depthFormat = ToVkFormat(desc.depthFormat);
        rpKey.depthReadOnly = !desc.depthWrite;
        if (rpKey.depthReadOnly) {
            // VUID-VkRenderPassCreateInfo-pAttachments-00836: read-only depth must NOT use LOAD_OP_CLEAR!
            rpKey.depthLoad = VK_ATTACHMENT_LOAD_OP_LOAD;
            rpKey.depthStore = VK_ATTACHMENT_STORE_OP_STORE;
            rpKey.depthInitLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            rpKey.depthFinalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        } else {
            rpKey.depthLoad = VK_ATTACHMENT_LOAD_OP_CLEAR;
            rpKey.depthStore = VK_ATTACHMENT_STORE_OP_STORE;
            rpKey.depthInitLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            rpKey.depthFinalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        }
    }
    return rpKey;
}

PipelineHandle VulkanRhiDevice::CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    std::vector<VkDescriptorSetLayout> setLayouts;
    setLayouts.reserve(desc.bindGroupLayouts.size());
    for (BindGroupLayoutHandle lh : desc.bindGroupLayouts) {
        auto* l = GetBindGroupLayout(lh);
        if (!l) {
            MNR_LOG_ERROR("VulkanRhiDevice::CreateGraphicsPipeline('%s'): invalid BindGroupLayoutHandle!",
                          desc.debugName ? desc.debugName : "?");
            return {};
        }
        setLayouts.push_back(l->layout);
    }

    std::vector<VkPushConstantRange> pcRanges;
    if (desc.pushConstantSize > 0) {
        pcRanges.push_back({ToVkShaderStages(desc.pushConstantStages), 0, desc.pushConstantSize});
    }
    VkPipelineLayout pipeLayout = mnr::rhi::CreatePipelineLayout(mCtx, setLayouts, pcRanges);
    if (pipeLayout == VK_NULL_HANDLE) return {};

    // Build compatible VkRenderPass from attachment formats (decoupled from per-pass execution LoadOp/StoreOp)
    const RenderPassKey rpKey = BuildCompatibleRenderPassKey(desc);
    VkRenderPass compatRp = GetOrCreateRenderPass(rpKey);
    if (compatRp == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(mCtx.GetDevice(), pipeLayout, nullptr);
        return {};
    }

    mnr::rhi::VkGraphicsPipelineDesc vkDesc{};
    vkDesc.vertSpvPath = ResolveSpvPath(desc.vertShader);
    vkDesc.fragSpvPath = ResolveSpvPath(desc.fragShader);
    vkDesc.renderPass = compatRp;
    vkDesc.layout = pipeLayout;
    vkDesc.colorAttachmentCount = rpKey.colorCount;
    vkDesc.depthTest = desc.depthTest;
    vkDesc.depthWrite = desc.depthWrite;
    vkDesc.alphaBlend = desc.alphaBlend;
    vkDesc.depthCompareOp = ToVkCompareOp(desc.depthCompare);
    vkDesc.cullMode = ToVkCullMode(desc.cullMode);
    vkDesc.frontFace = ToVkFrontFace(desc.frontFace);
    for (const auto& vb : desc.vertexBindings) {
        vkDesc.vertexBindings.push_back({vb.binding, vb.stride, VK_VERTEX_INPUT_RATE_VERTEX});
    }
    for (const auto& va : desc.vertexAttributes) {
        vkDesc.vertexAttributes.push_back({va.location, va.binding, ToVkFormat(va.format), va.offset});
    }

    VkPipeline pipe = mnr::rhi::CreateGraphicsPipeline(mCtx, vkDesc);
    if (pipe == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(mCtx.GetDevice(), pipeLayout, nullptr);
        return {};
    }
    PipelineSlot slot{};
    slot.pipeline = pipe;
    slot.layout = pipeLayout;
    slot.layouts = desc.bindGroupLayouts;
    slot.isCompute = false;
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

PipelineHandle VulkanRhiDevice::CreateComputePipeline(const ComputePipelineDesc& desc) {
    std::vector<VkDescriptorSetLayout> setLayouts;
    setLayouts.reserve(desc.bindGroupLayouts.size());
    for (BindGroupLayoutHandle lh : desc.bindGroupLayouts) {
        auto* l = GetBindGroupLayout(lh);
        if (!l) {
            MNR_LOG_ERROR("VulkanRhiDevice::CreateComputePipeline('%s'): invalid BindGroupLayoutHandle!",
                          desc.debugName ? desc.debugName : "?");
            return {};
        }
        setLayouts.push_back(l->layout);
    }

    std::vector<VkPushConstantRange> pcRanges;
    if (desc.pushConstantSize > 0) {
        pcRanges.push_back({VK_SHADER_STAGE_COMPUTE_BIT, 0, desc.pushConstantSize});
    }
    VkPipelineLayout pipeLayout = mnr::rhi::CreatePipelineLayout(mCtx, setLayouts, pcRanges);
    if (pipeLayout == VK_NULL_HANDLE) return {};
    VkPipeline pipe = mnr::rhi::CreateComputePipeline(mCtx, ResolveSpvPath(desc.compShader), pipeLayout);
    if (pipe == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(mCtx.GetDevice(), pipeLayout, nullptr);
        return {};
    }
    PipelineSlot slot{};
    slot.pipeline = pipe;
    slot.layout = pipeLayout;
    slot.layouts = desc.bindGroupLayouts;
    slot.isCompute = true;
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

void VulkanRhiDevice::DestroyPipeline(PipelineHandle& pipeline) {
    if (auto* p = GetPipeline(pipeline)) {
        VkDevice dev = mCtx.GetDevice();
        if (p->pipeline) vkDestroyPipeline(dev, p->pipeline, nullptr);
        if (p->layout) vkDestroyPipelineLayout(dev, p->layout, nullptr);
    }
    mPipelines.Release(pipeline);
    pipeline = {};
}

FormatSupportFlags VulkanRhiDevice::QueryFormatSupport(Format fmt) const {
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(mCtx.GetPhysicalDevice(), ToVkFormat(fmt), &fp);
    FormatSupportFlags out{};
    out.sampled = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    out.colorAttachment = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    out.depthStencil = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
    out.storageImage = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    out.transferDst = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0;
    out.linearBlit = ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0) &&
                     ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0) &&
                     ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0);
    return out;
}

// ============================================================================
// ImGui Vulkan Backend Encapsulation
// ============================================================================

bool VulkanRhiDevice::InitImGuiBackend(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle) {
#if !defined(MNR_ENABLE_IMGUI)
    (void)outputFormat; (void)imageCount; (void)nativeWindowHandle;
    return false;
#else
    if (mCtx.IsHeadless()) return false;
    if (mImGuiInitialized) ShutdownImGuiBackend();

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64}
    };
    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pci.maxSets = 64;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = poolSizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(mCtx.GetDevice(), &pci, nullptr, &mImGuiPool));

#if defined(MNR_PLATFORM_DESKTOP)
    if (nativeWindowHandle) {
        ImGui_ImplGlfw_InitForVulkan(static_cast<GLFWwindow*>(nativeWindowHandle), true);
        mImGuiHasPlatformBackend = true;
    }
#elif defined(MNR_PLATFORM_ANDROID)
    if (nativeWindowHandle) {
        ImGui_ImplAndroid_Init(static_cast<ANativeWindow*>(nativeWindowHandle));
        mImGuiHasPlatformBackend = true;
    }
#else
    (void)nativeWindowHandle;
#endif

    RenderPassKey rpKey{};
    rpKey.colorCount = 1;
    rpKey.colorFormats[0] = ToVkFormat(outputFormat);
    rpKey.colorLoads[0] = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    rpKey.colorStores[0] = VK_ATTACHMENT_STORE_OP_STORE;
    rpKey.colorInitLayouts[0] = VK_IMAGE_LAYOUT_UNDEFINED;
    rpKey.colorFinalLayouts[0] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    VkRenderPass compatRp = GetOrCreateRenderPass(rpKey);

    ImGui_ImplVulkan_LoadFunctions(VolkImGuiLoader, mCtx.GetInstance());
    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = mCtx.GetInstance();
    initInfo.PhysicalDevice = mCtx.GetPhysicalDevice();
    initInfo.Device = mCtx.GetDevice();
    initInfo.QueueFamily = mCtx.GetGraphicsQueueFamily();
    initInfo.Queue = mCtx.GetGraphicsQueue();
    initInfo.DescriptorPool = mImGuiPool;
    initInfo.RenderPass = compatRp;
    initInfo.MinImageCount = imageCount > 1 ? imageCount : 2;
    initInfo.ImageCount = imageCount > 1 ? imageCount : 2;
    initInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ImGui_ImplVulkan_Init(&initInfo);

    mImGuiInitialized = true;
    return true;
#endif
}

void VulkanRhiDevice::BeginImGuiBackendFrame() {
#if defined(MNR_ENABLE_IMGUI)
    if (!mImGuiInitialized) return;
    ImGui_ImplVulkan_NewFrame();
    if (mImGuiHasPlatformBackend) {
#if defined(MNR_PLATFORM_DESKTOP)
        ImGui_ImplGlfw_NewFrame();
#elif defined(MNR_PLATFORM_ANDROID)
        ImGui_ImplAndroid_NewFrame();
#endif
    }
#endif
}

void VulkanRhiDevice::ShutdownImGuiBackend() {
#if defined(MNR_ENABLE_IMGUI)
    if (!mImGuiInitialized) return;
    mCtx.WaitIdle();
    ImGui_ImplVulkan_Shutdown();
    if (mImGuiHasPlatformBackend) {
#if defined(MNR_PLATFORM_DESKTOP)
        ImGui_ImplGlfw_Shutdown();
#elif defined(MNR_PLATFORM_ANDROID)
        ImGui_ImplAndroid_Shutdown();
#endif
    }
    if (mImGuiPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(mCtx.GetDevice(), mImGuiPool, nullptr);
        mImGuiPool = VK_NULL_HANDLE;
    }
    mImGuiHasPlatformBackend = false;
    mImGuiInitialized = false;
#endif
}

std::unique_ptr<IRhiDevice> CreateVulkanRhiDevice() {
    return std::make_unique<VulkanRhiDevice>();
}

#if defined(MNR_PLATFORM_DESKTOP)
std::function<uint64_t(void*)> CreateGlfwVulkanSurfaceCallback(void* glfwWindow) {
    return [glfwWindow](void* rawInst) -> uint64_t {
        if (!glfwWindow || !rawInst) return 0u;
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        auto inst = static_cast<VkInstance>(rawInst);
        if (glfwCreateWindowSurface(inst, static_cast<GLFWwindow*>(glfwWindow), nullptr, &surf) != VK_SUCCESS) {
            return 0u;
        }
        uint64_t out = 0u;
        std::memcpy(&out, &surf, sizeof(surf));
        return out;
    };
}
#endif

} // namespace mnr::rhi
