#pragma once

#include "rhi/RhiTypes.h"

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
    virtual void ReleaseBufferToForeignQueue(BufferHandle buf, bool& releasedFlag, bool gpuWrote = true) = 0;
    virtual void AcquireBufferFromForeignQueue(BufferHandle buf, bool& releasedFlag) = 0;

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
    virtual void ResetTimestamps(uint32_t frameIndex) = 0;
    virtual uint32_t BeginTimestampScope(uint32_t frameIndex, const std::string& name) = 0;
    virtual void EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) = 0;

    // Platform UI Draw Hook (executes ImGui inside current render pass without exposing backend types)
    virtual void RenderImGui() = 0;
};

// ============================================================================
// Abstract RHI Device (Vulkan 1.1 on Win/Android; Native Metal on iOS/macOS)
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

    // Swapchain / Surface Management
    virtual FrameStatus ResizeSwapchain(uint32_t width, uint32_t height) = 0;
    virtual Format GetSwapchainFormat() const = 0;
    virtual Extent2D GetSwapchainExtent() const = 0;
    virtual uint32_t GetSwapchainImageCount() const = 0;
    virtual bool NeedsSwapchainRecreate() const = 0;
    virtual TextureHandle GetHeadlessBackbuffer() const = 0;

    // Frame Lifecycle
    // BeginFrame waits for frame fence, resolves GPU timestamps, acquires backbuffer, opens command list.
    virtual FrameStatus BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                                   TextureHandle& outBackbufferTex, ICommandList*& outCmd) = 0;
    // Mid-frame synchronous flush (used by SyncZeroFrame NPU mode); returns false on GPU/cmdbuf failure
    virtual bool FlushAndRestartCommandList(ICommandList* cmd) = 0;
    // Abort an in-progress frame after a mid-frame failure (releases drawable/semaphore/fence cleanly)
    virtual void AbortFrame(uint32_t frameIndex) = 0;
    // Submit command list and present backbuffer (or signal headless fence)
    virtual FrameStatus EndFrameAndPresent(uint32_t frameIndex, uint32_t backbufferIndex) = 0;

    // One-shot immediate GPU command execution (uploads, LUT baking, readbacks); returns true on GPU completion
    virtual bool ImmediateSubmit(const std::function<void(ICommandList&)>& fn) = 0;
    // One-shot immediate GPU command execution with optional GPU timestamp markers (separates execution vs timestamp status)
    virtual ImmediateSubmitResult ImmediateSubmitWithTimestamps(
        uint32_t markerCount,
        const std::function<void(ICommandList&, const std::function<void(uint32_t)>& writeTimestamp)>& fn,
        std::vector<double>& outMarkerMsFromZero) = 0;

    // GPU Profiler Timings (resolved automatically at BeginFrame)
    struct ScopeTiming {
        std::string name;
        float gpuMs = 0.0f;
        float avgGpuMs = 0.0f;
    };
    virtual const std::vector<ScopeTiming>& GetLastGpuTimings() const = 0;
    virtual float GetTotalGpuMs() const = 0;
    virtual float GetLastFrameGpuMs() const = 0;

    // Buffers
    virtual BufferHandle CreateBuffer(const BufferDesc& desc) = 0;
    virtual BufferHandle CreateBufferWithData(const void* data, uint64_t size,
                                              BufferUsage usage, const char* debugName = nullptr) = 0;
    virtual void UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset = 0) = 0;
    virtual void* GetBufferMappedPtr(BufferHandle buf) const = 0;
    virtual uint64_t GetBufferSize(BufferHandle buf) const = 0;
    virtual void FlushMappedBuffer(BufferHandle buf, uint64_t offset = 0, uint64_t size = 0) = 0;
    virtual void InvalidateMappedBuffer(BufferHandle buf, uint64_t offset = 0, uint64_t size = 0) = 0;
    virtual void DestroyBuffer(BufferHandle& buf) = 0;

    // Zero-Copy Cross-Accelerator Shared Buffer (Android AHardwareBuffer / iOS IOSurface MTLBuffer)
    virtual bool CreateExternalSharedBuffer(uint64_t byteSize, BufferUsage usage,
                                            ExternalSharedBufferInfo& outInfo,
                                            const char* debugName = nullptr) = 0;
    virtual void DestroyExternalSharedBuffer(ExternalSharedBufferInfo& info) = 0;

    // Textures & Views
    virtual TextureHandle CreateTexture(const TextureDesc& desc) = 0;
    virtual TextureViewHandle CreateTextureView(const TextureViewDesc& desc) = 0;
    virtual void DestroyTextureView(TextureViewHandle& view) = 0;
    virtual void DestroyTexture(TextureHandle& tex) = 0;
    virtual TextureDesc GetTextureDesc(TextureHandle tex) const = 0;
    virtual ResourceState GetTextureState(TextureHandle tex) const = 0;

    // Texture Uploads & Readbacks
    virtual TextureHandle CreateTexture2DFromRGBA8(const uint8_t* pixels, uint32_t width, uint32_t height,
                                                   bool srgb = true, const char* debugName = nullptr) = 0;
    virtual TextureHandle CreateTexture2DArrayFromRGBA8(const std::vector<const uint8_t*>& layerPixels,
                                                        uint32_t width, uint32_t height, bool srgb = true,
                                                        const char* debugName = nullptr) = 0;
    virtual TextureHandle CreateTexture2DArrayCompressed(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                         uint32_t width, uint32_t height, Format fmt,
                                                         const char* debugName = nullptr) = 0;
    virtual void UploadTexture2DRGBA16F(TextureHandle dst, const float* rgbaFloats) = 0;
    virtual void UploadTexture2DRGBA8(TextureHandle dst, const uint8_t* rgbaBytes) = 0;
    virtual bool ReadbackTextureRaw(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) = 0;

    // Samplers
    virtual SamplerHandle CreateSampler(const SamplerDesc& desc) = 0;
    virtual void DestroySampler(SamplerHandle& sampler) = 0;

    // Bind Groups (Descriptor Sets on Vulkan, Tier-2 Argument Buffers on Metal)
    virtual BindGroupLayoutHandle CreateBindGroupLayout(const BindGroupLayoutDesc& desc) = 0;
    virtual void DestroyBindGroupLayout(BindGroupLayoutHandle& layout) = 0;
    virtual BindGroupHandle CreateBindGroup(const BindGroupDesc& desc) = 0;
    virtual void UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) = 0;
    virtual void DestroyBindGroup(BindGroupHandle& group) = 0;

    // Pipelines
    virtual PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) = 0;
    virtual PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) = 0;
    virtual void DestroyPipeline(PipelineHandle& pipeline) = 0;

    // Format Capability Queries
    virtual FormatSupportFlags QueryFormatSupport(Format fmt) const = 0;

    // ImGui Backend Integration (encapsulates ImGui_ImplVulkan / ImGui_ImplMetal inside the RHI)
    virtual bool InitImGuiBackend(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle) = 0;
    virtual void BeginImGuiBackendFrame() = 0;
    virtual void ShutdownImGuiBackend() = 0;
};

// Factory for creating the requested RHI backend
std::unique_ptr<IRhiDevice> CreateDevice(BackendType backend);

#if defined(MNR_PLATFORM_DESKTOP)
// Encapsulates GLFW Vulkan window surface creation inside src/rhi/ so desktop_main.cpp stays 100% Vulkan-free
std::function<uint64_t(void*)> CreateGlfwVulkanSurfaceCallback(void* glfwWindow);
#endif

} // namespace mnr::rhi
