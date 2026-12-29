#include "rhi/vulkan/VulkanRhiInternal.h"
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

namespace mnr::rhi {

namespace {

#if defined(MNR_ENABLE_IMGUI)
PFN_vkVoidFunction VolkImGuiLoader(const char* name, void* userData) {
    VkInstance instance = static_cast<VkInstance>(userData);
    return vkGetInstanceProcAddr(instance, name);
}
#endif

} // namespace

// ============================================================================
// Sync Objects, Swapchain Registration & Frame Presentation
// ============================================================================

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
        slot.desc.width = mSwapchain.GetExtent().width;
        slot.desc.height = mSwapchain.GetExtent().height;
        slot.desc.format = mOutputFormat;
        slot.desc.usage = TextureUsage::ColorAttachment;
        slot.state = ResourceState::Undefined;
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

    mProfiler.Resolve(mCtx, fi);
    RefreshCachedTimings();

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

bool VulkanRhiDevice::FlushAndRestartCommandList(ICommandList* cmdBase, bool* outPreBatchCompleted) {
    if (outPreBatchCompleted) *outPreBatchCompleted = false;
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
    if (outPreBatchCompleted) *outPreBatchCompleted = true;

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
    mProfiler.DiscardFrame(fi);
    VkDevice dev = mCtx.GetDevice();
    if (mFrameCmdList) {
        mFrameCmdList->Reset(VK_NULL_HANDLE);
    }
    if (dev != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(dev);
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
        RefreshCachedTimings();
    }

    mCurrentFrameIndex = (mCurrentFrameIndex + 1) % kMaxFramesInFlight;
    return status;
}

// ============================================================================
// ImGui Vulkan Backend (IRhiUiBackend)
// ============================================================================

bool VulkanRhiDevice::InitImGuiBackendImpl(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle) {
#if !defined(MNR_ENABLE_IMGUI)
    (void)outputFormat; (void)imageCount; (void)nativeWindowHandle;
    return false;
#else
    if (mCtx.IsHeadless()) return false;
    if (mImGuiInitialized) ShutdownImGuiBackendImpl();

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64}
    };
    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pci.maxSets = 64;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = poolSizes;
    VkResult poolRc = vkCreateDescriptorPool(mCtx.GetDevice(), &pci, nullptr, &mImGuiPool);
    if (poolRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::InitImGuiBackend: vkCreateDescriptorPool failed (%s)", VkResultToString(poolRc));
        return false;
    }

#if defined(MNR_PLATFORM_DESKTOP)
    if (nativeWindowHandle) {
        if (!ImGui_ImplGlfw_InitForVulkan(static_cast<GLFWwindow*>(nativeWindowHandle), true)) {
            MNR_LOG_ERROR("VulkanRhiDevice::InitImGuiBackend: ImGui_ImplGlfw_InitForVulkan failed");
            ShutdownImGuiBackendImpl();
            return false;
        }
        mImGuiHasPlatformBackend = true;
    }
#elif defined(MNR_PLATFORM_ANDROID)
    if (nativeWindowHandle) {
        if (!ImGui_ImplAndroid_Init(static_cast<ANativeWindow*>(nativeWindowHandle))) {
            MNR_LOG_ERROR("VulkanRhiDevice::InitImGuiBackend: ImGui_ImplAndroid_Init failed");
            ShutdownImGuiBackendImpl();
            return false;
        }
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
    if (compatRp == VK_NULL_HANDLE) {
        ShutdownImGuiBackendImpl();
        return false;
    }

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
    if (!ImGui_ImplVulkan_Init(&initInfo)) {
        MNR_LOG_ERROR("VulkanRhiDevice::InitImGuiBackend: ImGui_ImplVulkan_Init failed");
        ShutdownImGuiBackendImpl();
        return false;
    }

    mImGuiInitialized = true;
    return true;
#endif
}

void VulkanRhiDevice::BeginImGuiBackendFrameImpl() {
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

void VulkanRhiDevice::RenderImGuiImpl(ICommandList& cmd) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mImGuiInitialized) return;
    if (ImDrawData* drawData = ImGui::GetDrawData()) {
        VkCommandBuffer rawCmd = static_cast<VulkanCommandList&>(cmd).GetVkCommandBuffer();
        if (rawCmd != VK_NULL_HANDLE) {
            ImGui_ImplVulkan_RenderDrawData(drawData, rawCmd);
        }
    }
#else
    (void)cmd;
#endif
}

void VulkanRhiDevice::ShutdownImGuiBackendImpl() {
#if defined(MNR_ENABLE_IMGUI)
    if (mImGuiInitialized) {
        mCtx.WaitIdle();
        ImGui_ImplVulkan_Shutdown();
        mImGuiInitialized = false;
    }
    if (mImGuiHasPlatformBackend) {
#if defined(MNR_PLATFORM_DESKTOP)
        ImGui_ImplGlfw_Shutdown();
#elif defined(MNR_PLATFORM_ANDROID)
        ImGui_ImplAndroid_Shutdown();
#endif
        mImGuiHasPlatformBackend = false;
    }
    if (mImGuiPool != VK_NULL_HANDLE && mCtx.GetDevice() != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(mCtx.GetDevice(), mImGuiPool, nullptr);
        mImGuiPool = VK_NULL_HANDLE;
    }
#endif
}

} // namespace mnr::rhi
