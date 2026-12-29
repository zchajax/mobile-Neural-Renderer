#include "rhi/metal/MetalRhiInternal.h"
#include "core/Log.h"

#if defined(MNR_ENABLE_METAL)

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#include <imgui_impl_metal.h>
#endif

namespace mnr::rhi {

// ============================================================================
// CAMetalLayer Presentation & Frame Lifecycle
// ============================================================================

void MetalRhiDevice::ClearDrawableProxy() {
    if (auto* t = GetTexture(mDrawableProxyTex)) {
        t->texture = nil;
        t->defaultView = nil;
    }
}

FrameStatus MetalRhiDevice::ResizeSwapchain(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return FrameStatus::Retry;
    WaitIdle();
    mOutputExtent = {width, height};
    if (!mHeadless) {
        if (!mMetalLayer) return FrameStatus::SurfaceLost;
        mMetalLayer.drawableSize = CGSizeMake(width, height);
        if (auto* t = GetTexture(mDrawableProxyTex)) {
            t->desc.width = width;
            t->desc.height = height;
        }
    } else {
        DestroyTexture(mHeadlessBackbuffer);
        mHeadlessBackbuffer = CreateTexture({
            width, height, 1, 1, TextureType::Tex2D, mOutputFormat,
            TextureUsage::ColorAttachment | TextureUsage::TransferSrc | TextureUsage::Sampled,
            "MetalHeadlessBackbuffer"
        });
        if (!mHeadlessBackbuffer.IsValid()) return FrameStatus::Fatal;
    }
    return FrameStatus::Ready;
}

FrameStatus MetalRhiDevice::BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                                       TextureHandle& outBackbufferTex, ICommandList*& outCmd) {
    outBackbufferTex = {};
    outCmd = nullptr;
    if (!mQueue || !mInFlightSem) return FrameStatus::Fatal;

    const dispatch_time_t waitTimeout = mHeadless
                                            ? DISPATCH_TIME_FOREVER
                                            : dispatch_time(DISPATCH_TIME_NOW, 16ll * NSEC_PER_MSEC);
    if (dispatch_semaphore_wait(mInFlightSem, waitTimeout) != 0) {
        return FrameStatus::Retry;
    }
    mFrameSemaphoreAcquired = true;

    const uint32_t fi = mCurrentFrame;
    mDynamicArgCursor[fi] = 0;
    mPendingFrameGpuMs = 0.0f;
    ResolveFrameTimestamps(fi);

    if (!mHeadless) {
        if (!mMetalLayer) {
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
            return FrameStatus::SurfaceLost;
        }
        mCurrentDrawable = [mMetalLayer nextDrawable];
        if (!mCurrentDrawable || !mCurrentDrawable.texture) {
            ClearDrawableProxy();
            mCurrentDrawable = nil;
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
            return FrameStatus::Retry;
        }
        if (auto* t = GetTexture(mDrawableProxyTex)) {
            t->texture = mCurrentDrawable.texture;
            t->defaultView = mCurrentDrawable.texture;
            t->desc.width = static_cast<uint32_t>(mCurrentDrawable.texture.width);
            t->desc.height = static_cast<uint32_t>(mCurrentDrawable.texture.height);
        }
        outBackbufferTex = mDrawableProxyTex;
    } else {
        if (!mHeadlessBackbuffer.IsValid()) {
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
            return FrameStatus::Fatal;
        }
        outBackbufferTex = mHeadlessBackbuffer;
    }

    mActiveFrameCmdBuf = [mQueue commandBuffer];
    if (!mActiveFrameCmdBuf) {
        MNR_LOG_ERROR("MetalRhiDevice::BeginFrame: [mQueue commandBuffer] returned nil!");
        ClearDrawableProxy();
        mCurrentDrawable = nil;
        mFrameSemaphoreAcquired = false;
        dispatch_semaphore_signal(mInFlightSem);
        return FrameStatus::Retry;
    }
    mFrameCmdList->Reset(mActiveFrameCmdBuf, fi);

    outFrameIndex = fi;
    outBackbufferIndex = fi;
    outCmd = mFrameCmdList.get();
    return FrameStatus::Ready;
}

bool MetalRhiDevice::FlushAndRestartCommandList(ICommandList* cmd, bool* outPreBatchCompleted) {
    if (outPreBatchCompleted) *outPreBatchCompleted = false;
    if (!cmd || !mActiveFrameCmdBuf || !mQueue) return false;
    mFrameCmdList->EndActiveEncoder();
    [mActiveFrameCmdBuf commit];
    [mActiveFrameCmdBuf waitUntilCompleted];
    const bool ok = CheckMetalCommandBufferCompleted(mActiveFrameCmdBuf, "FlushAndRestartCommandList");
    if (outPreBatchCompleted) *outPreBatchCompleted = ok;
    if (ok) {
        const CFTimeInterval dt = mActiveFrameCmdBuf.GPUEndTime - mActiveFrameCmdBuf.GPUStartTime;
        if (dt > 0.0 && dt < 10.0) {
            mPendingFrameGpuMs += static_cast<float>(dt * 1000.0);
        }
    }
    mDynamicArgCursor[mCurrentFrame] = 0;
    mActiveFrameCmdBuf = [mQueue commandBuffer];
    if (!mActiveFrameCmdBuf) {
        MNR_LOG_ERROR("MetalRhiDevice::FlushAndRestartCommandList: failed to allocate continuation command buffer!");
        mFrameCmdList->Reset(nil, mCurrentFrame);
        ClearDrawableProxy();
        mCurrentDrawable = nil;
        if (mFrameSemaphoreAcquired && mInFlightSem) {
            mFrameSemaphoreAcquired = false;
            dispatch_semaphore_signal(mInFlightSem);
        }
        return false;
    }
    mFrameCmdList->Reset(mActiveFrameCmdBuf, mCurrentFrame);
    return ok;
}

void MetalRhiDevice::AbortFrame(uint32_t frameIndex) {
    const uint32_t fi = frameIndex % kMetalMaxFramesInFlight;
    mFrameScopes[fi].clear();
    mFrameScopeDepth[fi] = 0;
    mFrameRecorded[fi] = false;
    if (mFrameCmdList) {
        mFrameCmdList->Reset(nil, fi);
    }
    ClearDrawableProxy();
    mCurrentDrawable = nil;
    mActiveFrameCmdBuf = nil;
    mPendingFrameGpuMs = 0.0f;
    if (mFrameSemaphoreAcquired && mInFlightSem) {
        mFrameSemaphoreAcquired = false;
        dispatch_semaphore_signal(mInFlightSem);
    }
}

FrameStatus MetalRhiDevice::EndFrameAndPresent(uint32_t /*frameIndex*/, uint32_t /*backbufferIndex*/) {
    if (!mActiveFrameCmdBuf) {
        AbortFrame(mCurrentFrame);
        return FrameStatus::Fatal;
    }
    mFrameCmdList->EndActiveEncoder();

    if (!mHeadless && mCurrentDrawable) {
        [mActiveFrameCmdBuf presentDrawable:mCurrentDrawable];
    }

    dispatch_semaphore_t sem = mInFlightSem;
    mFrameSemaphoreAcquired = false;
    const uint32_t slotIdx = mCurrentFrame % kMetalMaxFramesInFlight;
    auto slotGpuMs = mSlotGpuMs;
    const float priorMs = mPendingFrameGpuMs;
    mPendingFrameGpuMs = 0.0f;
    [mActiveFrameCmdBuf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if (cb.status == MTLCommandBufferStatusCompleted && cb.error == nil) {
            const CFTimeInterval dt = cb.GPUEndTime - cb.GPUStartTime;
            const float partMs = (dt > 0.0 && dt < 10.0) ? static_cast<float>(dt * 1000.0) : 0.0f;
            const float totalMs = priorMs + partMs;
            if (slotGpuMs) {
                (*slotGpuMs)[slotIdx].store(totalMs, std::memory_order_release);
            }
        } else {
            NSError* err = cb.error;
            MNR_LOG_ERROR("MetalRhiDevice::EndFrameAndPresent: command buffer error (status=%lu, error=%s)",
                          static_cast<unsigned long>(cb.status),
                          err ? [[err localizedDescription] UTF8String] : "none");
        }
        if (sem) dispatch_semaphore_signal(sem);
    }];

    id<MTLCommandBuffer> submitted = mActiveFrameCmdBuf;
    [submitted commit];
    FrameStatus status = FrameStatus::Ready;
    if (mHeadless) {
        [submitted waitUntilCompleted];
        if (!CheckMetalCommandBufferCompleted(submitted, "EndFrameAndPresent(headless)")) {
            status = FrameStatus::DeviceLost;
        } else {
            // Store synchronously before ResolveFrameTimestamps so headless never races with addCompletedHandler.
            const CFTimeInterval dt = submitted.GPUEndTime - submitted.GPUStartTime;
            const float partMs = (dt > 0.0 && dt < 10.0) ? static_cast<float>(dt * 1000.0) : 0.0f;
            if (mSlotGpuMs) {
                (*mSlotGpuMs)[slotIdx].store(priorMs + partMs, std::memory_order_release);
            }
            ResolveFrameTimestamps(slotIdx);
        }
    }

    mFrameCmdList->Reset(nil, mCurrentFrame);
    ClearDrawableProxy();
    mCurrentDrawable = nil;
    mActiveFrameCmdBuf = nil;
    mCurrentFrame = (mCurrentFrame + 1u) % kMetalMaxFramesInFlight;
    return status;
}

// ============================================================================
// ImGui Native Metal Backend (IRhiUiBackend)
// ============================================================================

bool MetalRhiDevice::InitImGuiBackendImpl(Format outputFormat, uint32_t /*imageCount*/, void* /*nativeWindowHandle*/) {
#if defined(MNR_ENABLE_IMGUI)
    if (mImGuiInitialized || !mDevice) return mImGuiInitialized;
    if (!ImGui_ImplMetal_Init(mDevice)) {
        MNR_LOG_ERROR("MetalRhiDevice: ImGui_ImplMetal_Init failed!");
        return false;
    }
    mImGuiPassDesc = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLTextureDescriptor* dummyTd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:ToMtlPixelFormat(outputFormat)
                                                                                       width:1
                                                                                      height:1
                                                                                   mipmapped:NO];
    dummyTd.usage = MTLTextureUsageRenderTarget;
    dummyTd.storageMode = MTLStorageModePrivate;
    mImGuiDummyTex = [mDevice newTextureWithDescriptor:dummyTd];
    mImGuiInitialized = true;
    return true;
#else
    (void)outputFormat;
    return false;
#endif
}

void MetalRhiDevice::BeginImGuiBackendFrameImpl() {
#if defined(MNR_ENABLE_IMGUI)
    if (mImGuiInitialized && mImGuiPassDesc) {
        id<MTLTexture> targetTex = nil;
        if (!mHeadless && mCurrentDrawable) {
            targetTex = mCurrentDrawable.texture;
        } else if (mHeadless) {
            if (auto* t = GetTexture(mHeadlessBackbuffer)) {
                targetTex = t->defaultView ? t->defaultView : t->texture;
            }
        }
        if (!targetTex) targetTex = mImGuiDummyTex;
        mImGuiPassDesc.colorAttachments[0].texture = targetTex;
        ImGui_ImplMetal_NewFrame(mImGuiPassDesc);
        mImGuiPassDesc.colorAttachments[0].texture = nil;
    }
#endif
}

void MetalRhiDevice::RenderImGuiImpl(ICommandList& cmd) {
#if defined(MNR_ENABLE_IMGUI)
    auto& mc = static_cast<MetalCommandList&>(cmd);
    if (mImGuiInitialized && mc.GetRenderEnc() && mc.GetCmdBuf()) {
        if (ImDrawData* drawData = ImGui::GetDrawData()) {
            ImGui_ImplMetal_RenderDrawData(drawData, mc.GetCmdBuf(), mc.GetRenderEnc());
        }
    }
#else
    (void)cmd;
#endif
}

void MetalRhiDevice::ShutdownImGuiBackendImpl() {
#if defined(MNR_ENABLE_IMGUI)
    if (mImGuiInitialized) {
        ImGui_ImplMetal_Shutdown();
        mImGuiPassDesc = nil;
        mImGuiDummyTex = nil;
        mImGuiInitialized = false;
    }
#endif
}

} // namespace mnr::rhi

#endif // MNR_ENABLE_METAL
