#pragma once

#include "rhi/VulkanRhi.h"
#include "rhi/RhiResourcePool.h"
#include "rhi/VulkanCommon.h"
#include "rhi/VulkanContext.h"
#include "rhi/VulkanSwapchain.h"
#include "rhi/VulkanResources.h"
#include "rhi/GpuProfiler.h"

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mnr::rhi {

// Internal format, state, and descriptor enum conversions (VulkanRhiDevice.cpp)
FrameStatus VkResultToFrameStatus(VkResult rc);
VkFormat ToVkFormat(Format fmt);
Format FromVkFormat(VkFormat fmt);
VkImageLayout ToVkLayout(ResourceState state, bool isDepth);
VkShaderStageFlags ToVkShaderStages(ShaderStage stages);
VkDescriptorType ToVkDescriptorType(BindingType type);
VkBufferUsageFlags ToVkBufferUsage(BufferUsage u);
VmaMemoryUsage ToVmaMemoryUsage(MemoryUsage m);
VkImageUsageFlags ToVkImageUsage(TextureUsage u);
VkImageViewType ToVkImageViewType(TextureType t);
VkFilter ToVkFilter(Filter f);
VkSamplerMipmapMode ToVkMipFilter(Filter f);
VkSamplerAddressMode ToVkAddressMode(AddressMode m);
VkCompareOp ToVkCompareOp(CompareOp op);
VkCullModeFlags ToVkCullMode(CullMode c);
VkFrontFace ToVkFrontFace(FrontFace ff);
VkAttachmentLoadOp ToVkLoadOp(LoadOp op);
VkAttachmentStoreOp ToVkStoreOp(StoreOp op);
void GetStageAccessForState(ResourceState state, bool isDepth,
                            VkPipelineStageFlags& outStage, VkAccessFlags& outAccess);
VkImageMemoryBarrier MakeImageBarrier(VkImage img, VkImageAspectFlags aspect,
                                      uint32_t baseMip, uint32_t mipCount, uint32_t layerCount,
                                      VkImageLayout oldLayout, VkImageLayout newLayout,
                                      VkAccessFlags srcAccess, VkAccessFlags dstAccess);
std::string ResolveSpvPath(const std::string& logicalStem);

class VulkanRhiDevice;

class VulkanCommandList final : public ICommandList {
public:
    explicit VulkanCommandList(VulkanRhiDevice& dev) : mDev(dev) {}

    void Reset(VkCommandBuffer cmd);
    VkCommandBuffer GetVkCommandBuffer() const { return mCmd; }

    void TransitionTexture(TextureHandle tex, ResourceState newState) override;
    void BufferBarrier(BufferHandle buf, BufferBarrierKind kind) override;
    void TransitionBatch(const TextureBarrierDesc* texBarriers, uint32_t texCount,
                         const BufferBarrierDesc* bufBarriers = nullptr, uint32_t bufCount = 0) override;
    void TransitionBufferForExternalRuntime(BufferHandle buf, bool gpuWrote = true) override;
    void TransitionBufferForGpu(BufferHandle buf, bool hostWrote = true) override;

    void BeginRenderPass(const RenderPassBeginDesc& desc) override;
    void EndRenderPass() override;

    void SetViewport(const Viewport& vp) override;
    void SetScissor(const Rect2D& scissor) override;

    void BindGraphicsPipeline(PipelineHandle pipeline) override;
    void BindComputePipeline(PipelineHandle pipeline) override;
    void BindGroup(uint32_t setIndex, BindGroupHandle group,
                   const uint32_t* dynamicOffsets = nullptr,
                   uint32_t dynamicOffsetCount = 0) override;
    void PushConstants(ShaderStage stages, uint32_t offset, uint32_t size, const void* data) override;

    void BindVertexBuffer(uint32_t slot, BufferHandle buffer, uint64_t offset = 0) override;
    void BindIndexBuffer(BufferHandle buffer, uint64_t offset = 0, IndexType indexType = IndexType::Uint32) override;
    void Draw(uint32_t vertexCount, uint32_t instanceCount = 1,
              uint32_t firstVertex = 0, uint32_t firstInstance = 0) override;
    void DrawIndexed(uint32_t indexCount, uint32_t instanceCount = 1,
                     uint32_t firstIndex = 0, int32_t vertexOffset = 0,
                     uint32_t firstInstance = 0) override;

    void Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) override;
    void DispatchIndirect(BufferHandle indirectBuffer, uint64_t offset = 0) override;

    void ClearColorTexture(TextureHandle tex, const glm::vec4& color) override;
    void ClearDepthTexture(TextureHandle tex, float depth) override;
    void FillBuffer(BufferHandle buf, uint64_t offset, uint64_t size, uint32_t value) override;
    void UpdateBufferInline(BufferHandle buf, uint64_t offset, uint64_t size, const void* data) override;
    void CopyTexture(TextureHandle src, TextureHandle dst, Extent2D extent) override;
    void CopyBuffer(BufferHandle src, BufferHandle dst, uint64_t size,
                    uint64_t srcOffset = 0, uint64_t dstOffset = 0) override;
    void CopyBufferToTexture(BufferHandle src, TextureHandle dst,
                             uint32_t width, uint32_t height,
                             uint32_t mipLevel = 0, uint32_t arrayLayer = 0,
                             uint64_t bufferOffset = 0) override;
    void BlitTexture(TextureHandle src, uint32_t srcMip, uint32_t srcLayer, Extent2D srcExtent,
                     TextureHandle dst, uint32_t dstMip, uint32_t dstLayer, Extent2D dstExtent,
                     Filter filter = Filter::Linear) override;
    void GenerateMipmaps(TextureHandle tex) override;

    void BeginDebugLabel(const char* label, const glm::vec4& color) override;
    void EndDebugLabel() override;

    void ResetTimestamps(uint32_t frameIndex, uint64_t frameNumber = 0) override;
    uint32_t BeginTimestampScope(uint32_t frameIndex, const std::string& name) override;
    void EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) override;

private:
    VulkanRhiDevice& mDev;
    VkCommandBuffer mCmd = VK_NULL_HANDLE;
    VkPipelineLayout mBoundPipelineLayout = VK_NULL_HANDLE;
    VkPipelineBindPoint mBoundBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    PipelineHandle mBoundGraphicsPipe{};
    PipelineHandle mBoundComputePipe{};
    bool mInRenderPass = false;
    std::vector<std::pair<TextureHandle, ResourceState>> mPendingFinalStates;
};

class VulkanRhiDevice final : public IRhiDevice {
public:
    friend class VulkanCommandList;

    VulkanRhiDevice();
    ~VulkanRhiDevice() override;

    // Lifecycle & Capabilities (VulkanRhiDevice.cpp)
    bool Initialize(const DeviceInitParams& params) override;
    void Shutdown() override;
    void WaitIdle() override;

    BackendType GetBackend() const override { return BackendType::Vulkan; }
    const HardwareCapabilities& GetCaps() const override { return mCtx.GetCaps(); }
    bool IsHeadless() const override { return mCtx.IsHeadless(); }
    FormatSupportFlags QueryFormatSupport(Format fmt) const override;

    // Presentation & Frame Lifecycle (VulkanRhiPresentation.cpp)
    FrameStatus ResizeSwapchain(uint32_t width, uint32_t height) override;
    Format GetSwapchainFormat() const override { return mOutputFormat; }
    Extent2D GetSwapchainExtent() const override { return mOutputExtent; }
    uint32_t GetSwapchainImageCount() const override { return mSwapchainImageCount; }
    bool NeedsSwapchainRecreate() const override { return mNeedsSwapchainRecreate; }
    TextureHandle GetHeadlessBackbuffer() const override { return mHeadlessBackbuffer; }

    FrameStatus BeginFrame(uint32_t& outFrameIndex, uint32_t& outBackbufferIndex,
                           TextureHandle& outBackbufferTex, ICommandList*& outCmd) override;
    bool FlushAndRestartCommandList(ICommandList* cmd, bool* outPreBatchCompleted = nullptr) override;
    void AbortFrame(uint32_t frameIndex) override;
    FrameStatus EndFrameAndPresent(uint32_t frameIndex, uint32_t backbufferIndex) override;

    // Immediate Submissions (VulkanRhiDevice.cpp)
    bool ImmediateSubmit(const std::function<void(ICommandList&)>& fn) override;
    ImmediateSubmitResult ImmediateSubmitWithTimestamps(
        uint32_t markerCount,
        const std::function<void(ICommandList&, const std::function<void(uint32_t)>& writeTimestamp)>& fn,
        std::vector<double>& outMarkerMsFromZero) override;

    // Buffers, Textures, Views & Samplers (VulkanRhiResources.cpp)
    BufferHandle CreateBuffer(const BufferDesc& desc) override;
    BufferHandle CreateBufferWithData(const void* data, uint64_t size,
                                      BufferUsage usage, const char* debugName) override;
    void UpdateBuffer(BufferHandle buf, const void* data, uint64_t size, uint64_t offset) override;
    void* GetBufferMappedPtr(BufferHandle buf) const override;
    uint64_t GetBufferSize(BufferHandle buf) const override;
    void FlushMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) override;
    void InvalidateMappedBuffer(BufferHandle buf, uint64_t offset, uint64_t size) override;
    void DestroyBuffer(BufferHandle& buf) override;

    TextureHandle CreateTexture(const TextureDesc& desc) override;
    TextureViewHandle CreateTextureView(const TextureViewDesc& desc) override;
    void DestroyTextureView(TextureViewHandle& view) override;
    void DestroyTexture(TextureHandle& tex) override;
    TextureDesc GetTextureDesc(TextureHandle tex) const override;
    ResourceState GetTextureState(TextureHandle tex) const override;
    SamplerHandle CreateSampler(const SamplerDesc& desc) override;
    void DestroySampler(SamplerHandle& sampler) override;

    // Bind Groups & Pipelines (VulkanRhiPipeline.cpp)
    BindGroupLayoutHandle CreateBindGroupLayout(const BindGroupLayoutDesc& desc) override;
    void DestroyBindGroupLayout(BindGroupLayoutHandle& layout) override;
    BindGroupHandle CreateBindGroup(const BindGroupDesc& desc) override;
    void UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) override;
    void DestroyBindGroup(BindGroupHandle& group) override;

    PipelineHandle CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) override;
    PipelineHandle CreateComputePipeline(const ComputePipelineDesc& desc) override;
    void DestroyPipeline(PipelineHandle& pipeline) override;

    // Focused Subsystems
    IRhiUploadUtils& GetUploadUtils() override { return mUploadUtils; }
    IRhiInterop& GetInterop() override { return mInterop; }
    IRhiUiBackend& GetUiBackend() override { return mUiBackend; }
    const IRhiProfiler& GetProfiler() const override { return mProfilerAdapter; }

private:
    struct BufferSlot {
        GpuBuffer gpu;
        BufferDesc desc;
        bool ownedByExternalRuntime = false;
    };

    struct TextureSlot {
        GpuImage gpu;
        TextureDesc desc;
        ResourceState state = ResourceState::Undefined; // Single source of truth for Vulkan layout
        bool ownedBySwapchain = false;
    };

    struct TextureViewSlot {
        VkImageView view = VK_NULL_HANDLE;
        TextureHandle parentTex;
        TextureViewDesc desc;
    };

    struct SamplerSlot {
        VkSampler sampler = VK_NULL_HANDLE;
    };

    struct BindGroupLayoutSlot {
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    };

    struct BindGroupSlot {
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkDescriptorPool ownerPool = VK_NULL_HANDLE;
        BindGroupLayoutHandle layout{};
    };

    struct PipelineSlot {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        std::vector<BindGroupLayoutHandle> layouts;
        bool isCompute = false;
    };

    struct RenderPassKey {
        uint32_t colorCount = 0;
        std::array<VkFormat, 8> colorFormats{};
        std::array<VkAttachmentLoadOp, 8> colorLoads{};
        std::array<VkAttachmentStoreOp, 8> colorStores{};
        std::array<VkImageLayout, 8> colorInitLayouts{};
        std::array<VkImageLayout, 8> colorFinalLayouts{};
        bool hasDepth = false;
        VkFormat depthFormat = VK_FORMAT_UNDEFINED;
        VkAttachmentLoadOp depthLoad = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        VkAttachmentStoreOp depthStore = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        VkImageLayout depthInitLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImageLayout depthFinalLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool depthReadOnly = false;
        bool operator==(const RenderPassKey& o) const;
    };

    struct RenderPassKeyHash {
        size_t operator()(const RenderPassKey& k) const;
    };

    struct FramebufferKey {
        VkRenderPass rp = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t viewCount = 0;
        std::array<VkImageView, 9> views{};
        bool operator==(const FramebufferKey& o) const;
    };

    struct FramebufferKeyHash {
        size_t operator()(const FramebufferKey& k) const;
    };

    class UploadUtilsAdapter final : public IRhiUploadUtils {
    public:
        explicit UploadUtilsAdapter(VulkanRhiDevice& d) : mDev(d) {}
        TextureHandle CreateTexture2DFromRGBA8(const uint8_t* pixels, uint32_t width, uint32_t height,
                                               bool srgb, const char* debugName) override {
            return mDev.CreateTexture2DFromRGBA8Impl(pixels, width, height, srgb, debugName);
        }
        TextureHandle CreateTexture2DArrayFromRGBA8(const std::vector<const uint8_t*>& layerPixels,
                                                    uint32_t width, uint32_t height, bool srgb,
                                                    const char* debugName) override {
            return mDev.CreateTexture2DArrayFromRGBA8Impl(layerPixels, width, height, srgb, debugName);
        }
        TextureHandle CreateTexture2DArrayCompressed(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                     uint32_t width, uint32_t height, Format fmt,
                                                     const char* debugName) override {
            return mDev.CreateTexture2DArrayCompressedImpl(layerMips, width, height, fmt, debugName);
        }
        void UploadTexture2DRGBA16F(TextureHandle dst, const float* rgbaFloats) override {
            mDev.UploadTexture2DRGBA16FImpl(dst, rgbaFloats);
        }
        void UploadTexture2DRGBA8(TextureHandle dst, const uint8_t* rgbaBytes) override {
            mDev.UploadTexture2DRGBA8Impl(dst, rgbaBytes);
        }
        bool ReadbackTextureRaw(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) override {
            return mDev.ReadbackTextureRawImpl(tex, bytesPerPixel, outBytes);
        }
    private:
        VulkanRhiDevice& mDev;
    };

    class InteropAdapter final : public IRhiInterop {
    public:
        explicit InteropAdapter(VulkanRhiDevice& d) : mDev(d) {}
        bool CreateExternalSharedBuffer(uint64_t byteSize, BufferUsage usage,
                                        ExternalSharedBufferInfo& outInfo,
                                        const char* debugName) override {
            return mDev.CreateExternalSharedBufferImpl(byteSize, usage, outInfo, debugName);
        }
        void DestroyExternalSharedBuffer(ExternalSharedBufferInfo& info) override {
            mDev.DestroyExternalSharedBufferImpl(info);
        }
        bool IsBufferOwnedByExternalRuntime(BufferHandle buf) const override {
            return mDev.IsBufferOwnedByExternalRuntimeImpl(buf);
        }
        void SetBufferExternalOwnership(BufferHandle buf, bool ownedByExternal) override {
            mDev.SetBufferExternalOwnershipImpl(buf, ownedByExternal);
        }
    private:
        VulkanRhiDevice& mDev;
    };

    class UiBackendAdapter final : public IRhiUiBackend {
    public:
        explicit UiBackendAdapter(VulkanRhiDevice& d) : mDev(d) {}
        bool Init(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle) override {
            return mDev.InitImGuiBackendImpl(outputFormat, imageCount, nativeWindowHandle);
        }
        void BeginFrame() override { mDev.BeginImGuiBackendFrameImpl(); }
        void Render(ICommandList& cmd) override { mDev.RenderImGuiImpl(cmd); }
        void Shutdown() override { mDev.ShutdownImGuiBackendImpl(); }
    private:
        VulkanRhiDevice& mDev;
    };

    class ProfilerAdapter final : public IRhiProfiler {
    public:
        explicit ProfilerAdapter(const VulkanRhiDevice& d) : mDev(d) {}
        const std::vector<ScopeTiming>& GetLastTimings() const override { return mDev.mCachedTimings; }
        float GetTotalGpuMs() const override { return mDev.mProfiler.GetTotalGpuMs(); }
        float GetLastFrameGpuMs() const override { return mDev.mProfiler.GetLastFrameGpuMs(); }
        float GetLastFrameGpuSpanMs() const override { return mDev.mProfiler.GetLastFrameGpuSpanMs(); }
        uint64_t GetLastResolvedFrameNumber() const override { return mDev.mProfiler.GetLastResolvedFrameNumber(); }
        bool HasResolvedFrame() const override { return mDev.mProfiler.HasResolvedFrame(); }
    private:
        const VulkanRhiDevice& mDev;
    };

    // Subsystem implementations (VulkanRhiResources.cpp & VulkanRhiPresentation.cpp)
    TextureHandle CreateTexture2DFromRGBA8Impl(const uint8_t* pixels, uint32_t width, uint32_t height,
                                               bool srgb, const char* debugName);
    TextureHandle CreateTexture2DArrayFromRGBA8Impl(const std::vector<const uint8_t*>& layerPixels,
                                                    uint32_t width, uint32_t height, bool srgb,
                                                    const char* debugName);
    TextureHandle CreateTexture2DArrayCompressedImpl(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                     uint32_t width, uint32_t height, Format fmt,
                                                     const char* debugName);
    void UploadTexture2DRawImpl(TextureHandle dst, const void* bytes, uint64_t byteSize, const char* stageName);
    void UploadTexture2DRGBA16FImpl(TextureHandle dst, const float* rgbaFloats);
    void UploadTexture2DRGBA8Impl(TextureHandle dst, const uint8_t* rgbaBytes);
    bool ReadbackTextureRawImpl(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes);

    bool CreateExternalSharedBufferImpl(uint64_t byteSize, BufferUsage usage,
                                        ExternalSharedBufferInfo& outInfo,
                                        const char* debugName);
    void DestroyExternalSharedBufferImpl(ExternalSharedBufferInfo& info);
    bool IsBufferOwnedByExternalRuntimeImpl(BufferHandle buf) const;
    void SetBufferExternalOwnershipImpl(BufferHandle buf, bool ownedByExternal);

    bool InitImGuiBackendImpl(Format outputFormat, uint32_t imageCount, void* nativeWindowHandle);
    void BeginImGuiBackendFrameImpl();
    void RenderImGuiImpl(ICommandList& cmd);
    void ShutdownImGuiBackendImpl();

    // Internal slot lookups & helpers
    BufferSlot* GetBuffer(BufferHandle h);
    const BufferSlot* GetBuffer(BufferHandle h) const;
    TextureSlot* GetTexture(TextureHandle h);
    const TextureSlot* GetTexture(TextureHandle h) const;
    TextureViewSlot* GetTextureView(TextureViewHandle h);
    const TextureViewSlot* GetTextureView(TextureViewHandle h) const;
    SamplerSlot* GetSampler(SamplerHandle h);
    BindGroupLayoutSlot* GetBindGroupLayout(BindGroupLayoutHandle h);
    BindGroupSlot* GetBindGroup(BindGroupHandle h);
    PipelineSlot* GetPipeline(PipelineHandle h);

    static VkImageLayout GetTextureVkLayout(const TextureSlot& slot) {
        return ToVkLayout(slot.state, IsDepthFormat(slot.desc.format));
    }

    VkRenderPass GetOrCreateRenderPass(const RenderPassKey& key);
    RenderPassKey BuildCompatibleRenderPassKey(const GraphicsPipelineDesc& desc) const;
    VkFramebuffer GetOrCreateFramebuffer(const FramebufferKey& key);
    void PurgeFramebuffersUsingView(VkImageView view);
    VkDescriptorPool AllocateDescriptorPoolChunk();
    void RegisterSwapchainTextures();
    void UnregisterSwapchainTextures();
    void CreateSyncObjects();
    void DestroySyncObjects();
    void RecreateRenderFinishedSemaphores();
    void DestroyRenderFinishedSemaphores();
    void RefreshCachedTimings();
    void CleanupResources();

    VulkanContext mCtx;
    VulkanSwapchain mSwapchain;
    GpuProfiler mProfiler;
    std::vector<ScopeTiming> mCachedTimings;

    UploadUtilsAdapter mUploadUtils{*this};
    InteropAdapter mInterop{*this};
    UiBackendAdapter mUiBackend{*this};
    ProfilerAdapter mProfilerAdapter{*this};

    bool mInitialized = false;
    bool mVsync = true;
    bool mSwapchainReady = false;
    bool mNeedsSwapchainRecreate = false;
    Format mOutputFormat = Format::B8G8R8A8_Unorm;
    Extent2D mOutputExtent{1280, 720};
    uint32_t mSwapchainImageCount = 1;
    std::vector<TextureHandle> mSwapchainTextures;
    TextureHandle mHeadlessBackbuffer;

    VkCommandPool mCmdPool = VK_NULL_HANDLE;
    VkCommandBuffer mCmdBuffers[kMaxFramesInFlight]{};
    VkSemaphore mImageAvailableSems[kMaxFramesInFlight]{};
    std::vector<VkSemaphore> mRenderFinishedSems;
    VkFence mInFlightFences[kMaxFramesInFlight]{};
    VkFence mHostSyncFence = VK_NULL_HANDLE;
    uint32_t mCurrentFrameIndex = 0;
    std::unique_ptr<VulkanCommandList> mFrameCmdList;

    ResourcePool<BufferSlot, BufferHandle> mBuffers;
    ResourcePool<TextureSlot, TextureHandle> mTextures;
    ResourcePool<TextureViewSlot, TextureViewHandle> mTextureViews;
    ResourcePool<SamplerSlot, SamplerHandle> mSamplers;
    ResourcePool<BindGroupLayoutSlot, BindGroupLayoutHandle> mBindGroupLayouts;
    ResourcePool<BindGroupSlot, BindGroupHandle> mBindGroups;
    ResourcePool<PipelineSlot, PipelineHandle> mPipelines;

    std::vector<VkDescriptorPool> mDescriptorPools;
    std::unordered_map<RenderPassKey, VkRenderPass, RenderPassKeyHash> mRenderPassCache;
    std::unordered_map<FramebufferKey, VkFramebuffer, FramebufferKeyHash> mFramebufferCache;

    bool mImGuiInitialized = false;
    bool mImGuiHasPlatformBackend = false;
    VkDescriptorPool mImGuiPool = VK_NULL_HANDLE;
};

} // namespace mnr::rhi
