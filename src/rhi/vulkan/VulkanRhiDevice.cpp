#include "rhi/vulkan/VulkanRhiInternal.h"
#include "core/Log.h"

#if defined(MNR_PLATFORM_DESKTOP)
#include <GLFW/glfw3.h>
#endif

#include <algorithm>
#include <cstring>

namespace mnr::rhi {

// ============================================================================
// Internal Vulkan Format, Layout & Stage Conversion Helpers
// ============================================================================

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
// VulkanRhiDevice Lifecycle, Lookups, Capabilities & Immediate Submissions
// ============================================================================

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

    ShutdownImGuiBackendImpl();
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

void VulkanRhiDevice::RefreshCachedTimings() {
    mCachedTimings.clear();
    for (const auto& t : mProfiler.GetTimings()) {
        mCachedTimings.push_back({t.name, t.gpuMs, t.avgGpuMs});
    }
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
