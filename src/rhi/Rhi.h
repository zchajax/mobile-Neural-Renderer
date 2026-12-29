#pragma once

#include "rhi/RhiTypes.h"
#include "rhi/RhiUploadUtils.h"
#include "rhi/RhiInterop.h"
#include "rhi/RhiUiBackend.h"
#include "rhi/RhiProfiler.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mnr::rhi {

// ============================================================================
// Abstract Command List (recorded per-frame by RenderGraph & IRenderPass)
// ============================================================================
class ICommandList {
public:
    virtual ~ICommandList() = default;

    // Resource transitions & barriers (Vulkan emits explicit pipeline barriers; Metal handles hazards/barriers)
    virtual void TransitionTexture(TextureHandle tex, ResourceState newState) = 0;
    virtual void BufferBarrier(BufferHandle buf, BufferBarrierKind kind) = 0;
    virtual void TransitionBatch(const TextureBarrierDesc* texBarriers, uint32_t texCount,
                                 const BufferBarrierDesc* bufBarriers = nullptr, uint32_t bufCount = 0) = 0;

    // Intent-based GPU <-> external NPU/host runtime ownership handoff (ownership state tracked inside RHI resource)
    virtual void TransitionBufferForExternalRuntime(BufferHandle buf, bool gpuWrote = true) = 0;
    virtual void TransitionBufferForGpu(BufferHandle buf, bool hostWrote = true) = 0;

    // Render pass scope (dynamic rendering over cached VkRenderPass/VkFramebuffer on Vulkan, MTLRenderCommandEncoder on Metal)
    virtual void BeginRenderPass(const RenderPassBeginDesc& desc) = 0;
    virtual void EndRenderPass() = 0;

    // Viewport & Scissor
    virtual void SetViewport(const Viewport& vp) = 0;
    virtual void SetScissor(const Rect2D& scissor) = 0;

    // Pipeline & Resource Binding
    virtual void BindGraphicsPipeline(PipelineHandle pipeline) = 0;
    virtual void BindComputePipeline(PipelineHandle pipeline) = 0;
    virtual void BindGroup(uint32_t setIndex, BindGroupHandle group,
                           const uint32_t* dynamicOffsets = nullptr,
                           uint32_t dynamicOffsetCount = 0) = 0;
    virtual void PushConstants(ShaderStage stages, uint32_t offset, uint32_t size, const void* data) = 0;

    // Geometry Binding & Draws
    virtual void BindVertexBuffer(uint32_t slot, BufferHandle buffer, uint64_t offset = 0) = 0;
    virtual void BindIndexBuffer(BufferHandle buffer, uint64_t offset = 0, IndexType indexType = IndexType::Uint32) = 0;
    virtual void Draw(uint32_t vertexCount, uint32_t instanceCount = 1,
                      uint32_t firstVertex = 0, uint32_t firstInstance = 0) = 0;
    virtual void DrawIndexed(uint32_t indexCount, uint32_t instanceCount = 1,
                             uint32_t firstIndex = 0, int32_t vertexOffset = 0,
                             uint32_t firstInstance = 0) = 0;

    // Compute Dispatches
    virtual void Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) = 0;
    virtual void DispatchIndirect(BufferHandle indirectBuffer, uint64_t offset = 0) = 0;

    // Copy / Blit / Clear / Mipmap helpers
    virtual void ClearColorTexture(TextureHandle tex, const glm::vec4& color) = 0;
    virtual void ClearDepthTexture(TextureHandle tex, float depth) = 0;
    virtual void FillBuffer(BufferHandle buf, uint64_t offset, uint64_t size, uint32_t value) = 0;
    virtual void UpdateBufferInline(BufferHandle buf, uint64_t offset, uint64_t size, const void* data) = 0;
    virtual void CopyTexture(TextureHandle src, TextureHandle dst, Extent2D extent) = 0;
    virtual void CopyBuffer(BufferHandle src, BufferHandle dst, uint64_t size,
                            uint64_t srcOffset = 0, uint64_t dstOffset = 0) = 0;
    virtual void CopyBufferToTexture(BufferHandle src, TextureHandle dst,
                                     uint32_t width, uint32_t height,
                                     uint32_t mipLevel = 0, uint32_t arrayLayer = 0,
                                     uint64_t bufferOffset = 0) = 0;
    virtual void BlitTexture(TextureHandle src, uint32_t srcMip, uint32_t srcLayer, Extent2D srcExtent,
                             TextureHandle dst, uint32_t dstMip, uint32_t dstLayer, Extent2D dstExtent,
                             Filter filter = Filter::Linear) = 0;
    virtual void GenerateMipmaps(TextureHandle tex) = 0;

    // Debug Markers (RenderDoc / Nsight / Xcode Metal Frame Capture / Snapdragon Profiler)
    virtual void BeginDebugLabel(const char* label, const glm::vec4& color = {0.2f, 0.7f, 0.9f, 1.0f}) = 0;
    virtual void EndDebugLabel() = 0;

    // GPU Profiler Timestamp Scopes
    virtual void ResetTimestamps(uint32_t frameIndex, uint64_t frameNumber = 0) = 0;
    virtual uint32_t BeginTimestampScope(uint32_t frameIndex, const std::string& name) = 0;
    virtual void EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) = 0;
};

// ============================================================================
// Core Abstract RHI Device (Vulkan 1.1 on Win/Android; Native Metal on iOS/macOS)
// Independent responsibilities (uploads/readbacks, external NPU interop, UI
// backend, GPU profiler) are accessed via focused sub-interfaces.
// ============================================================================
class IRhiDevice {
public:
    virtual ~IRhiDevice() = default;

    virtual bool Initialize(const DeviceInitParams& params) = 0;
    virtual void Shutdown() = 0;
    virtual void WaitIdle() = 0;

    virtual BackendType GetBackend() const = 0;
    virtual const HardwareCapabilities& GetCaps() const = 0;
    virtual bool IsHeadless() const = 0;
    virtual FormatSupportFlags QueryFormatSupport(Format fmt) const = 0;

    // Swapchain / Surface & Frame Lifecycle
    virtual FrameStatus ResizeSwapchain(uint32_t width, uint32_t height) = 0;
    virtual Format GetSwapchainFormat() const = 0;
    virtual Extent2D GetSwapchainExtent() const = 0;
    virtual uint32_t GetSwapchainImageCount() const = 0;
    virtual bool NeedsSwapchainRecreate() const = 0;
    virtual TextureHandle GetHeadlessBackbuffer() const = 0;

    virtual FrameStatus BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                                   TextureHandle& outBackbufferTex, ICommandList*& outCmd) = 0;
    virtual bool FlushAndRestartCommandList(ICommandList* cmd, bool* outPreBatchCompleted = nullptr) = 0;
    virtual void AbortFrame(uint32_t frameIndex) = 0;
    virtual FrameStatus EndFrameAndPresent(uint32_t frameIndex, uint32_t backbufferIndex) = 0;

    virtual bool ImmediateSubmit(const std::function<void(ICommandList&)>& fn) = 0;
    virtual ImmediateSubmitResult ImmediateSubmitWithTimestamps(
        uint32_t markerCount,
        const std::function<void(ICommandList&, const std::function<void(uint32_t)>& writeTimestamp)>& fn,
        std::vector<double>& outMarkerMsFromZero) = 0;

    // Core Buffers
    virtual BufferHandle CreateBuffer(const BufferDesc& desc) = 0;
    virtual BufferHandle CreateBufferWithData(const void* data, uint64_t size,
                                              BufferUsage usage, const char* debugName = nullptr) = 0;
    virtual void UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset = 0) = 0;
    virtual void* GetBufferMappedPtr(BufferHandle buf) const = 0;
    virtual uint64_t GetBufferSize(BufferHandle buf) const = 0;
    virtual void FlushMappedBuffer(BufferHandle buf, uint64_t offset = 0, uint64_t size = 0) = 0;
    virtual void InvalidateMappedBuffer(BufferHandle buf, uint64_t offset = 0, uint64_t size = 0) = 0;
    virtual void DestroyBuffer(BufferHandle& buf) = 0;

    // Core Textures, Views & Samplers
    virtual TextureHandle CreateTexture(const TextureDesc& desc) = 0;
    virtual TextureViewHandle CreateTextureView(const TextureViewDesc& desc) = 0;
    virtual void DestroyTextureView(TextureViewHandle& view) = 0;
    virtual void DestroyTexture(TextureHandle& tex) = 0;
    virtual TextureDesc GetTextureDesc(TextureHandle tex) const = 0;
    virtual ResourceState GetTextureState(TextureHandle tex) const = 0;
    virtual SamplerHandle CreateSampler(const SamplerDesc& desc) = 0;
    virtual void DestroySampler(SamplerHandle& sampler) = 0;

    // Bind Groups & Pipelines
    virtual BindGroupLayoutHandle CreateBindGroupLayout(const BindGroupLayoutDesc& desc) = 0;
    virtual void DestroyBindGroupLayout(BindGroupLayoutHandle& layout) = 0;
    virtual BindGroupHandle CreateBindGroup(const BindGroupDesc& desc) = 0;
    virtual void UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) = 0;
    virtual void DestroyBindGroup(BindGroupHandle& group) = 0;

    virtual PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) = 0;
    virtual PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) = 0;
    virtual void DestroyPipeline(PipelineHandle& pipeline) = 0;

    // Focused Subsystems
    virtual IRhiUploadUtils& GetUploadUtils() = 0;
    virtual IRhiInterop& GetInterop() = 0;
    virtual IRhiUiBackend& GetUiBackend() = 0;
    virtual const IRhiProfiler& GetProfiler() const = 0;
};

// Factory for creating the requested RHI backend
std::unique_ptr<IRhiDevice> CreateDevice(BackendType backend);

#if defined(MNR_PLATFORM_DESKTOP)
// Encapsulates GLFW Vulkan window surface creation inside src/rhi/ so desktop_main.cpp stays 100% Vulkan-free
std::function<uint64_t(void*)> CreateGlfwVulkanSurfaceCallback(void* glfwWindow);
#endif

} // namespace mnr::rhi
