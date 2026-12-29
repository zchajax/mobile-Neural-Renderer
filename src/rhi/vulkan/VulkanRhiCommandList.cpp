#include "rhi/vulkan/VulkanRhiInternal.h"
#include "core/Log.h"

#include <algorithm>
#include <array>
#include <cassert>

namespace mnr::rhi {

// ============================================================================
// VulkanCommandList — Single-Source State Tracking & Command Recording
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
    if (newState == ResourceState::Undefined) return;
    auto* slot = mDev.GetTexture(tex);
    if (!slot || !slot->gpu.IsValid()) return;

    const bool isDepth = IsDepthFormat(slot->desc.format);
    const VkImageLayout oldLayout = VulkanRhiDevice::GetTextureVkLayout(*slot);
    const VkImageLayout newLayout = ToVkLayout(newState, isDepth);

    // Skip redundant read-only transitions, but always emit RAW/WAW barrier for GENERAL/Storage/TransferDst/Attachments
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
    slot->state = newState;
}

namespace {

void GetBufferBarrierStageAccess(BufferBarrierKind kind,
                                 VkPipelineStageFlags& srcStage, VkAccessFlags& srcAccess,
                                 VkPipelineStageFlags& dstStage, VkAccessFlags& dstAccess) {
    srcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    srcAccess = VK_ACCESS_SHADER_WRITE_BIT;
    dstStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dstAccess = VK_ACCESS_SHADER_READ_BIT;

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
}

} // namespace

void VulkanCommandList::BufferBarrier(BufferHandle buf, BufferBarrierKind kind) {
    VulkanRhiDevice::BufferSlot* slot = buf.IsValid() ? mDev.GetBuffer(buf) : nullptr;
    if (buf.IsValid() && (!slot || !slot->gpu.IsValid())) return;

    VkPipelineStageFlags srcStage = 0, dstStage = 0;
    VkAccessFlags srcAccess = 0, dstAccess = 0;
    GetBufferBarrierStageAccess(kind, srcStage, srcAccess, dstStage, dstAccess);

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

void VulkanCommandList::TransitionBatch(const TextureBarrierDesc* texBarriers, uint32_t texCount,
                                        const BufferBarrierDesc* bufBarriers, uint32_t bufCount) {
    if (!texBarriers) texCount = 0;
    if (!bufBarriers) bufCount = 0;
    if (texCount == 0 && bufCount == 0) return;

    if (mInRenderPass) {
        MNR_LOG_ERROR("VulkanCommandList::TransitionBatch called inside an active render pass; ignored.");
        return;
    }

    std::vector<VkImageMemoryBarrier> imgBarriers;
    std::vector<std::pair<VulkanRhiDevice::TextureSlot*, ResourceState>> pendingStates;
    std::vector<TextureHandle> queuedHandles;
    std::vector<VkBufferMemoryBarrier> vkBufBarriers;
    std::vector<VkMemoryBarrier> memBarriers;
    imgBarriers.reserve(texCount);
    pendingStates.reserve(texCount);
    queuedHandles.reserve(texCount);
    vkBufBarriers.reserve(bufCount);

    VkPipelineStageFlags combinedSrc = 0;
    VkPipelineStageFlags combinedDst = 0;

    auto flushPending = [&]() {
        if (imgBarriers.empty() && vkBufBarriers.empty() && memBarriers.empty()) return;
        vkCmdPipelineBarrier(
            mCmd, combinedSrc, combinedDst, 0,
            static_cast<uint32_t>(memBarriers.size()), memBarriers.empty() ? nullptr : memBarriers.data(),
            static_cast<uint32_t>(vkBufBarriers.size()), vkBufBarriers.empty() ? nullptr : vkBufBarriers.data(),
            static_cast<uint32_t>(imgBarriers.size()), imgBarriers.empty() ? nullptr : imgBarriers.data());
        for (auto& ps : pendingStates) {
            ps.first->state = ps.second;
        }
        imgBarriers.clear();
        pendingStates.clear();
        queuedHandles.clear();
        vkBufBarriers.clear();
        memBarriers.clear();
        combinedSrc = 0;
        combinedDst = 0;
    };

    for (uint32_t i = 0; i < texCount; ++i) {
        const auto& tb = texBarriers[i];
        if (tb.newState == ResourceState::Undefined) continue;
        auto* slot = mDev.GetTexture(tb.texture);
        if (!slot || !slot->gpu.IsValid()) continue;

        // If the same texture appears twice in one batch, flush first so oldLayout -> newLayout chains legally
        if (std::find(queuedHandles.begin(), queuedHandles.end(), tb.texture) != queuedHandles.end()) {
            flushPending();
        }

        const bool isDepth = IsDepthFormat(slot->desc.format);
        const VkImageLayout oldLayout = VulkanRhiDevice::GetTextureVkLayout(*slot);
        const VkImageLayout newLayout = ToVkLayout(tb.newState, isDepth);

        const bool needsSameLayoutBarrier =
            (newLayout == VK_IMAGE_LAYOUT_GENERAL) ||
            (newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ||
            (newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) ||
            (newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        if (oldLayout == newLayout && !needsSameLayoutBarrier) {
            slot->state = tb.newState;
            continue;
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
        GetStageAccessForState(tb.newState, isDepth, dstStage, dstAccess);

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

        imgBarriers.push_back(barrier);
        pendingStates.emplace_back(slot, tb.newState);
        queuedHandles.push_back(tb.texture);
        combinedSrc |= srcStage;
        combinedDst |= dstStage;
    }

    for (uint32_t i = 0; i < bufCount; ++i) {
        const auto& bbDesc = bufBarriers[i];
        VkPipelineStageFlags srcStage = 0, dstStage = 0;
        VkAccessFlags srcAccess = 0, dstAccess = 0;
        GetBufferBarrierStageAccess(bbDesc.kind, srcStage, srcAccess, dstStage, dstAccess);

        if (!bbDesc.buffer.IsValid()) {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = srcAccess;
            mb.dstAccessMask = dstAccess;
            memBarriers.push_back(mb);
            combinedSrc |= srcStage;
            combinedDst |= dstStage;
            continue;
        }
        auto* slot = mDev.GetBuffer(bbDesc.buffer);
        if (!slot || !slot->gpu.IsValid()) continue;

        VkBufferMemoryBarrier bb{};
        bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        bb.srcAccessMask = srcAccess;
        bb.dstAccessMask = dstAccess;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = slot->gpu.handle;
        bb.offset = 0;
        bb.size = slot->gpu.size;
        vkBufBarriers.push_back(bb);
        combinedSrc |= srcStage;
        combinedDst |= dstStage;
    }

    flushPending();
}

void VulkanCommandList::TransitionBufferForExternalRuntime(BufferHandle buf, bool gpuWrote) {
    auto* slot = mDev.GetBuffer(buf);
    if (!slot || !slot->gpu.IsValid()) return;

    VkBufferMemoryBarrier bb{};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bb.buffer = slot->gpu.handle;
    bb.offset = 0;
    bb.size = slot->gpu.size;

    if (slot->gpu.usesForeignQueue && mDev.mCtx.GetCaps().supportsExternalMemoryForeign) {
        if (slot->ownedByExternalRuntime) return;
        bb.srcAccessMask = gpuWrote ? (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                    : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        bb.dstAccessMask = 0;
        bb.srcQueueFamilyIndex = mDev.mCtx.GetGraphicsQueueFamily();
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        vkCmdPipelineBarrier(mCmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        slot->ownedByExternalRuntime = true;
    } else if (gpuWrote) {
        bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        slot->ownedByExternalRuntime = true;
    }
}

void VulkanCommandList::TransitionBufferForGpu(BufferHandle buf, bool hostWrote) {
    auto* slot = mDev.GetBuffer(buf);
    if (!slot || !slot->gpu.IsValid()) return;

    VkBufferMemoryBarrier bb{};
    bb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bb.buffer = slot->gpu.handle;
    bb.offset = 0;
    bb.size = slot->gpu.size;

    if (slot->gpu.usesForeignQueue && mDev.mCtx.GetCaps().supportsExternalMemoryForeign) {
        if (!slot->ownedByExternalRuntime) return;
        bb.srcAccessMask = 0;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        bb.dstQueueFamilyIndex = mDev.mCtx.GetGraphicsQueueFamily();
        vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 1, &bb, 0, nullptr);
        slot->ownedByExternalRuntime = false;
    } else {
        if (hostWrote) {
            bb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            vkCmdPipelineBarrier(mCmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &bb, 0, nullptr);
        }
        slot->ownedByExternalRuntime = false;
    }
}

void VulkanCommandList::BeginRenderPass(const RenderPassBeginDesc& desc) {
    VulkanRhiDevice::RenderPassKey rpKey{};
    VulkanRhiDevice::FramebufferKey fbKey{};
    std::array<VkClearValue, 9> clearValues{};
    mPendingFinalStates.clear();

    Extent2D ext = desc.extent;
    const uint32_t requestedColors = static_cast<uint32_t>(std::min<size_t>(desc.colorAttachments.size(), 8));
    for (uint32_t i = 0; i < requestedColors; ++i) {
        auto* tSlot = mDev.GetTexture(desc.colorAttachments[i].texture);
        if (!tSlot || !tSlot->gpu.IsValid()) {
            MNR_LOG_ERROR("VulkanCommandList::BeginRenderPass: invalid color attachment %u; aborting render pass.", i);
            return;
        }
    }
    rpKey.colorCount = requestedColors;

    for (uint32_t i = 0; i < rpKey.colorCount; ++i) {
        const auto& ca = desc.colorAttachments[i];
        auto* tSlot = mDev.GetTexture(ca.texture);
        if (ext.width == 0 || ext.height == 0) {
            ext = {tSlot->desc.width, tSlot->desc.height};
        }

        // If preserving previous color content, ensure valid attachment layout before render pass
        if (ca.loadOp == LoadOp::Load && tSlot->state == ResourceState::Undefined) {
            TransitionTexture(ca.texture, ResourceState::ColorAttachment);
        }

        rpKey.colorFormats[i] = tSlot->gpu.format;
        rpKey.colorLoads[i] = ToVkLoadOp(ca.loadOp);
        rpKey.colorStores[i] = ToVkStoreOp(ca.storeOp);
        rpKey.colorInitLayouts[i] = (ca.loadOp == LoadOp::Load)
                                        ? VulkanRhiDevice::GetTextureVkLayout(*tSlot)
                                        : VK_IMAGE_LAYOUT_UNDEFINED;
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
                if (VulkanRhiDevice::GetTextureVkLayout(*dSlot) != reqLayout) {
                    TransitionTexture(da.texture, reqState);
                }
            }
            rpKey.hasDepth = true;
            rpKey.depthFormat = dSlot->gpu.format;
            rpKey.depthLoad = ToVkLoadOp(depthLoadOp);
            rpKey.depthStore = ToVkStoreOp(depthStoreOp);
            rpKey.depthInitLayout = (depthLoadOp == LoadOp::Load || da.readOnly)
                                        ? VulkanRhiDevice::GetTextureVkLayout(*dSlot)
                                        : VK_IMAGE_LAYOUT_UNDEFINED;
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
    const VkImageLayout curLayout = VulkanRhiDevice::GetTextureVkLayout(*slot);
    VkPipelineStageFlags initSrcStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkAccessFlags initSrcAccess = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (slot->state != ResourceState::Undefined) {
        GetStageAccessForState(slot->state, IsDepthFormat(slot->desc.format), initSrcStage, initSrcAccess);
    }

    // Transition mip 0 to TRANSFER_SRC, mips 1..N-1 to TRANSFER_DST
    const VkImageMemoryBarrier initBarriers[2] = {
        MakeImageBarrier(img, aspect, 0, 1, layers, curLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         initSrcAccess, VK_ACCESS_TRANSFER_READ_BIT),
        MakeImageBarrier(img, aspect, 1, mipLevels - 1, layers, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         0, VK_ACCESS_TRANSFER_WRITE_BIT),
    };
    vkCmdPipelineBarrier(mCmd,
                         initSrcStage | VK_PIPELINE_STAGE_TRANSFER_BIT,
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

    slot->state = ResourceState::ShaderRead;
}

void VulkanCommandList::BeginDebugLabel(const char* label, const glm::vec4& color) {
    mDev.mCtx.BeginDebugLabel(mCmd, label, color);
}

void VulkanCommandList::EndDebugLabel() {
    mDev.mCtx.EndDebugLabel(mCmd);
}

void VulkanCommandList::ResetTimestamps(uint32_t frameIndex, uint64_t frameNumber) {
    mDev.mProfiler.BeginFrame(mCmd, frameIndex, frameNumber);
}

uint32_t VulkanCommandList::BeginTimestampScope(uint32_t frameIndex, const std::string& name) {
    return mDev.mProfiler.BeginScope(mCmd, frameIndex, name);
}

void VulkanCommandList::EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) {
    mDev.mProfiler.EndScope(mCmd, frameIndex, scopeId);
}

} // namespace mnr::rhi
