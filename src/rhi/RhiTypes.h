#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace mnr::rhi {

// ============================================================================
// Backend-Agnostic Rendering Hardware Interface (RHI) Types
// Zero Vulkan / Metal / D3D12 headers allowed in this file!
// ============================================================================

enum class BackendType : uint8_t {
    Vulkan = 0,
    Metal = 1,
};

inline const char* BackendTypeName(BackendType b) {
    return (b == BackendType::Metal) ? "Metal" : "Vulkan";
}

// Explicit swapchain / frame lifecycle status (replaces ambiguous bool returns)
enum class FrameStatus : uint8_t {
    Ready = 0,   // Frame or resize succeeded
    Retry,       // Transiently unavailable (minimized, OOD swapchain, drawable/semaphore timeout)
    SurfaceLost, // Native surface lost and must be recreated
    DeviceLost,  // Unrecoverable GPU device lost / fault
    Fatal,       // Unrecoverable initialization or submission error
};

// Separates GPU command buffer execution success from optional GPU timestamp availability
struct ImmediateSubmitResult {
    bool executedOk = false;
    bool timestampsValid = false;
};

struct Extent2D {
    uint32_t width = 0;
    uint32_t height = 0;
    bool operator==(const Extent2D& o) const { return width == o.width && height == o.height; }
    bool operator!=(const Extent2D& o) const { return !(*this == o); }
};

struct Offset2D {
    int32_t x = 0;
    int32_t y = 0;
};

struct Rect2D {
    Offset2D offset{0, 0};
    Extent2D extent{0, 0};
};

struct Viewport {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float minDepth = 0.0f;
    float maxDepth = 1.0f;
};

enum class Format : uint16_t {
    Undefined = 0,
    R8_Unorm,
    R8G8_Unorm,
    R8G8B8A8_Unorm,
    R8G8B8A8_Srgb,
    B8G8R8A8_Unorm,
    B8G8R8A8_Srgb,
    R16_Float,
    R16G16_Float,
    R16G16B16A16_Float,
    R32_Uint,
    R32_Float,
    R32G32_Float,
    R32G32B32_Float,
    R32G32B32A32_Float,
    D16_Unorm,
    D32_Float,
    // Hardware block-compressed formats (Desktop BC / Mobile ETC2 / Arm+Apple ASTC)
    BC1_Unorm,
    BC1_Srgb,
    BC3_Unorm,
    BC3_Srgb,
    BC5_Unorm,
    BC7_Unorm,
    BC7_Srgb,
    ETC2_RGB8_Unorm,
    ETC2_RGB8_Srgb,
    ETC2_RGBA8_Unorm,
    ETC2_RGBA8_Srgb,
    EAC_RG11_Unorm,
    ASTC_4x4_Unorm,
    ASTC_4x4_Srgb,
    ASTC_6x6_Unorm,
    ASTC_6x6_Srgb,
    ASTC_8x8_Unorm,
    ASTC_8x8_Srgb,
};

inline bool IsDepthFormat(Format fmt) {
    return fmt == Format::D16_Unorm || fmt == Format::D32_Float;
}

inline bool IsCompressedFormat(Format fmt) {
    return static_cast<uint16_t>(fmt) >= static_cast<uint16_t>(Format::BC1_Unorm);
}

enum class TextureType : uint8_t {
    Tex2D = 0,
    Tex2DArray = 1,
    TexCube = 2,
};

enum class TextureUsage : uint32_t {
    None            = 0,
    Sampled         = 1u << 0,
    Storage         = 1u << 1,
    ColorAttachment = 1u << 2,
    DepthStencil    = 1u << 3,
    TransferSrc     = 1u << 4,
    TransferDst     = 1u << 5,
    MutableFormat   = 1u << 6, // Allows sRGB <-> UNORM view aliasing (e.g., NTC storage write into sRGB cache)
};
inline TextureUsage operator|(TextureUsage a, TextureUsage b) {
    return static_cast<TextureUsage>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline TextureUsage operator&(TextureUsage a, TextureUsage b) {
    return static_cast<TextureUsage>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}
inline bool HasFlag(TextureUsage mask, TextureUsage bit) {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0;
}

enum class BufferUsage : uint32_t {
    None        = 0,
    Vertex      = 1u << 0,
    Index       = 1u << 1,
    Uniform     = 1u << 2,
    Storage     = 1u << 3,
    TransferSrc = 1u << 4,
    TransferDst = 1u << 5,
    Indirect    = 1u << 6,
};
inline BufferUsage operator|(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline BufferUsage operator&(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}
inline bool HasFlag(BufferUsage mask, BufferUsage bit) {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0;
}

enum class MemoryUsage : uint8_t {
    GpuOnly = 0,
    CpuToGpu = 1,
    GpuToCpu = 2,
};

enum class ResourceState : uint8_t {
    Undefined = 0,
    ShaderRead,        // Sampled in vertex/fragment/compute
    StorageReadWrite,  // Compute storage image read/write (GENERAL)
    ColorAttachment,   // Render pass color target
    DepthWrite,        // Render pass depth write
    DepthRead,         // Render pass read-only depth (also sampleable)
    TransferSrc,
    TransferDst,
    Present,
};

enum class ShaderStage : uint32_t {
    None        = 0,
    Vertex      = 1u << 0,
    Fragment    = 1u << 1,
    Compute     = 1u << 2,
    AllGraphics = Vertex | Fragment,
    All         = Vertex | Fragment | Compute,
};
inline ShaderStage operator|(ShaderStage a, ShaderStage b) {
    return static_cast<ShaderStage>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline bool HasFlag(ShaderStage mask, ShaderStage bit) {
    return (static_cast<uint32_t>(mask) & static_cast<uint32_t>(bit)) != 0;
}

enum class Filter : uint8_t {
    Nearest = 0,
    Linear = 1,
};

enum class AddressMode : uint8_t {
    Repeat = 0,
    ClampToEdge = 1,
    MirroredRepeat = 2,
};

enum class CompareOp : uint8_t {
    Never = 0,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
};

enum class CullMode : uint8_t {
    None = 0,
    Front = 1,
    Back = 2,
};

enum class FrontFace : uint8_t {
    CounterClockwise = 0,
    Clockwise = 1,
};

enum class LoadOp : uint8_t {
    Load = 0,
    Clear = 1,
    DontCare = 2,
};

enum class StoreOp : uint8_t {
    Store = 0,
    DontCare = 1,
};

enum class BindingType : uint8_t {
    UniformBuffer = 0,
    UniformBufferDynamic,
    StorageBuffer,
    SampledTexture,
    StorageTexture,
    Sampler,
};

enum class IndexType : uint8_t {
    Uint16 = 0,
    Uint32 = 1,
};

enum class BufferBarrierKind : uint8_t {
    ComputeWriteToComputeRead = 0,
    ComputeWriteToIndirectRead,
    ComputeWriteToHostRead,
    HostWriteToComputeRead,
    TransferWriteToComputeRead,
    TransferWriteToComputeAndIndirect,
    ComputeWriteToTransferRead,
    TransferReadToComputeWrite,
};

// ============================================================================
// Strongly-Typed Opaque Handles (zero raw API types in client code)
// ============================================================================

template <typename Tag>
struct Handle {
    uint64_t id = 0;
    bool IsValid() const { return id != 0; }
    explicit operator bool() const { return id != 0; }
    bool operator==(const Handle& o) const { return id == o.id; }
    bool operator!=(const Handle& o) const { return id != o.id; }
};

struct BufferTag {};
struct TextureTag {};
struct TextureViewTag {};
struct SamplerTag {};
struct BindGroupLayoutTag {};
struct BindGroupTag {};
struct PipelineTag {};

using BufferHandle          = Handle<BufferTag>;
using TextureHandle         = Handle<TextureTag>;
using TextureViewHandle     = Handle<TextureViewTag>;
using SamplerHandle         = Handle<SamplerTag>;
using BindGroupLayoutHandle = Handle<BindGroupLayoutTag>;
using BindGroupHandle       = Handle<BindGroupTag>;
using PipelineHandle        = Handle<PipelineTag>;

// Batched barrier descriptors for ICommandList::TransitionBatch (Vulkan single vkCmdPipelineBarrier / Metal parity)
struct TextureBarrierDesc {
    TextureHandle texture;
    ResourceState newState = ResourceState::ShaderRead;
};

struct BufferBarrierDesc {
    BufferHandle buffer;
    BufferBarrierKind kind = BufferBarrierKind::ComputeWriteToComputeRead;
};

// ============================================================================
// Resource & Pipeline Descriptors
// ============================================================================

struct BufferDesc {
    uint64_t size = 0;
    BufferUsage usage = BufferUsage::Storage;
    MemoryUsage memory = MemoryUsage::GpuOnly;
    bool persistentlyMapped = false;
    const char* debugName = nullptr;
};

struct TextureDesc {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    TextureType type = TextureType::Tex2D;
    Format format = Format::R8G8B8A8_Unorm;
    TextureUsage usage = TextureUsage::Sampled;
    const char* debugName = nullptr;
};

struct TextureViewDesc {
    TextureHandle texture;
    TextureType viewType = TextureType::Tex2D;
    Format format = Format::Undefined; // Undefined -> inherit texture format
    TextureUsage usageOverride = TextureUsage::None; // Optional subset usage (e.g., Storage or Sampled on MutableFormat sRGB)
    uint32_t baseMipLevel = 0;
    uint32_t levelCount = 1;
    uint32_t baseArrayLayer = 0;
    uint32_t layerCount = 1;
    const char* debugName = nullptr;
};

struct SamplerDesc {
    Filter minFilter = Filter::Linear;
    Filter magFilter = Filter::Linear;
    Filter mipFilter = Filter::Linear;
    AddressMode addressU = AddressMode::ClampToEdge;
    AddressMode addressV = AddressMode::ClampToEdge;
    AddressMode addressW = AddressMode::ClampToEdge;
    bool compareEnable = false;
    CompareOp compareOp = CompareOp::LessOrEqual;
    float maxAnisotropy = 1.0f;
    float maxLod = 12.0f;
    const char* debugName = nullptr;
};

struct BindGroupLayoutEntry {
    uint32_t binding = 0;
    BindingType type = BindingType::UniformBuffer;
    uint32_t count = 1;
    ShaderStage stages = ShaderStage::All;
    TextureType textureType = TextureType::Tex2D; // Used by Metal Tier-2 MTLArgumentDescriptor
};

struct BindGroupLayoutDesc {
    std::vector<BindGroupLayoutEntry> entries;
    const char* debugName = nullptr;
};

struct BindGroupEntry {
    uint32_t binding = 0;
    uint32_t arrayElement = 0;
    BindingType type = BindingType::UniformBuffer;

    // Buffer payload
    BufferHandle buffer;
    uint64_t bufferOffset = 0;
    uint64_t bufferRange = 0; // 0 = whole buffer

    // Texture / View payload (if textureView is valid it overrides texture's default view)
    TextureHandle texture;
    TextureViewHandle textureView;
    ResourceState textureState = ResourceState::ShaderRead;

    // Sampler payload (used for Sampler)
    SamplerHandle sampler;

    // Concise factory helpers for readable pass descriptor setup
    static BindGroupEntry Uniform(uint32_t b, BufferHandle buf, uint64_t range = 0, uint64_t off = 0) {
        return {b, 0, BindingType::UniformBuffer, buf, off, range, {}, {}, ResourceState::ShaderRead, {}};
    }
    static BindGroupEntry UniformDynamic(uint32_t b, BufferHandle buf, uint64_t range, uint64_t off = 0) {
        return {b, 0, BindingType::UniformBufferDynamic, buf, off, range, {}, {}, ResourceState::ShaderRead, {}};
    }
    static BindGroupEntry StorageBuf(uint32_t b, BufferHandle buf, uint64_t range = 0, uint64_t off = 0) {
        return {b, 0, BindingType::StorageBuffer, buf, off, range, {}, {}, ResourceState::ShaderRead, {}};
    }
    static BindGroupEntry Texture(uint32_t b, TextureHandle tex, uint32_t elem = 0) {
        return {b, elem, BindingType::SampledTexture, {}, 0, 0, tex, {}, ResourceState::ShaderRead, {}};
    }
    static BindGroupEntry TextureView(uint32_t b, TextureViewHandle view, uint32_t elem = 0) {
        return {b, elem, BindingType::SampledTexture, {}, 0, 0, {}, view, ResourceState::ShaderRead, {}};
    }
    static BindGroupEntry StorageTex(uint32_t b, TextureHandle tex) {
        return {b, 0, BindingType::StorageTexture, {}, 0, 0, tex, {}, ResourceState::StorageReadWrite, {}};
    }
    static BindGroupEntry StorageTexView(uint32_t b, TextureViewHandle view) {
        return {b, 0, BindingType::StorageTexture, {}, 0, 0, {}, view, ResourceState::StorageReadWrite, {}};
    }
    static BindGroupEntry Sampler(uint32_t b, SamplerHandle smp) {
        return {b, 0, BindingType::Sampler, {}, 0, 0, {}, {}, ResourceState::Undefined, smp};
    }
};

struct BindGroupDesc {
    BindGroupLayoutHandle layout;
    std::vector<BindGroupEntry> entries;
    const char* debugName = nullptr;
};

struct VertexAttributeDesc {
    uint32_t location = 0;
    uint32_t binding = 0;
    Format format = Format::R32G32B32_Float;
    uint32_t offset = 0;
};

struct VertexBindingDesc {
    uint32_t binding = 0;
    uint32_t stride = 0;
};

struct GraphicsPipelineDesc {
    std::string vertShader; // Logical shader stem, e.g. "gbuffer_pbr.vert" (backend resolves .spv / .metal)
    std::string fragShader; // Logical shader stem, e.g. "gbuffer_pbr.frag"
    std::vector<Format> colorFormats;
    Format depthFormat = Format::Undefined;
    bool depthTest = true;
    bool depthWrite = true;
    bool alphaBlend = false;
    CompareOp depthCompare = CompareOp::GreaterOrEqual; // Reversed-Z default (UE standard)
    CullMode cullMode = CullMode::Back;
    FrontFace frontFace = FrontFace::CounterClockwise;
    std::vector<VertexBindingDesc> vertexBindings;
    std::vector<VertexAttributeDesc> vertexAttributes;
    std::vector<BindGroupLayoutHandle> bindGroupLayouts;
    uint32_t pushConstantSize = 0;
    ShaderStage pushConstantStages = ShaderStage::AllGraphics;
    const char* debugName = nullptr;
};

struct ComputePipelineDesc {
    std::string compShader; // Logical shader stem, e.g. "gi_pack.comp"
    std::vector<BindGroupLayoutHandle> bindGroupLayouts;
    uint32_t pushConstantSize = 0;
    const char* debugName = nullptr;
    uint32_t workgroupSizeX = 8; // Required by Metal dispatchThreadgroups (matched to [numthreads(X,Y,Z)])
    uint32_t workgroupSizeY = 8;
    uint32_t workgroupSizeZ = 1;
};

struct ColorAttachmentDesc {
    TextureHandle texture;
    TextureViewHandle textureView; // Optional override view
    LoadOp loadOp = LoadOp::Clear;
    StoreOp storeOp = StoreOp::Store;
    glm::vec4 clearColor{0.0f, 0.0f, 0.0f, 1.0f};
    ResourceState finalState = ResourceState::ShaderRead;
};

struct DepthAttachmentDesc {
    TextureHandle texture;
    TextureViewHandle textureView;
    LoadOp loadOp = LoadOp::Clear;
    StoreOp storeOp = StoreOp::Store;
    float clearDepth = 0.0f; // Reversed-Z far = 0.0
    bool readOnly = false;
    ResourceState finalState = ResourceState::ShaderRead;
};

struct RenderPassBeginDesc {
    Extent2D extent{0, 0};
    std::vector<ColorAttachmentDesc> colorAttachments;
    bool hasDepth = false;
    DepthAttachmentDesc depthAttachment;
    const char* debugName = nullptr;
};

struct MipLevelUpload {
    uint32_t width = 0;
    uint32_t height = 0;
    const uint8_t* bytes = nullptr;
    size_t byteSize = 0;
};

// Shared block-compressed format metrics & upload validation (enforces identical Vulkan/Metal contracts)
bool GetFormatBlockMetrics(Format fmt, uint32_t& outBlockW, uint32_t& outBlockH, uint32_t& outBytesPerBlock);
bool ValidateCompressedTexture2DArrayUpload(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                            uint32_t width, uint32_t height, Format fmt,
                                            uint64_t alignment, uint64_t& outTotalAlignedBytes,
                                            std::string* outError = nullptr);

struct ExternalSharedBufferInfo {
    BufferHandle buffer;
    void* nativeHandle = nullptr;    // AHardwareBuffer* on Android, IOSurfaceRef on iOS
    void* mappedPtr = nullptr;
    uint64_t size = 0;
    bool usesForeignQueue = false;   // True on Android AHB Vulkan buffers needing foreign queue transfer
};

// ============================================================================
// Device Capabilities & Init Parameters (Backend-Agnostic)
// ============================================================================

struct HardwareCapabilities {
    BackendType backend = BackendType::Vulkan;
    std::string deviceName;
    std::string vendorName;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t apiVersion = 0;
    uint32_t driverVersion = 0;

    bool isMobileTileBased = false;
    bool supportsPortabilitySubset = false;
    bool supportsFloat16 = false;
    bool supportsInt8 = false;
    bool supportsStorage16Bit = false;
    bool supportsStorage8Bit = false;
    bool supportsSubgroupArithmetic = false;
    bool supportsSubgroupShuffle = false;
    bool supportsCooperativeMatrix = false;
    bool supportsCooperativeVector = false;
    bool supportsArmTensors = false;
    bool supportsArmDataGraph = false;
    bool supportsAndroidHardwareBuffer = false;
    bool supportsExternalMemoryForeign = false;
    bool supportsExternalMemoryHost = false;
    bool supportsAstcLdr = false;
    bool supportsEtc2 = false;
    bool supportsBc = false;
    bool supportsStorageImageExtendedFormats = false;
    bool supportsTimestampQueries = false;
    bool supportsMetalFX = false; // Native Apple MetalFX spatial/temporal upscaling

    uint32_t subgroupSize = 32;
    uint32_t maxComputeSharedMemorySize = 16384;
    uint32_t maxComputeWorkGroupInvocations = 128;
    uint32_t minUniformBufferOffsetAlignment = 256;
    uint64_t maxStorageBufferRange = 128ull * 1024ull * 1024ull;
    float timestampPeriodNs = 1.0f;

    std::string ToJson() const;
    void LogSummary() const;
};

struct DeviceInitParams {
    BackendType backend = BackendType::Vulkan;
    std::string appName = "MobileNeuralRenderer";
    uint32_t width = 1280;
    uint32_t height = 720;
    bool headless = false;
    bool vsync = true;
    bool enableValidation = true;
    void* nativeWindowHandle = nullptr; // GLFWwindow*, ANativeWindow*, or CAMetalLayer*
    std::vector<const char*> extraPlatformExtensions;
    // Optional Vulkan-specific surface callback (type-erased: void*(void* vkInstance) -> VkSurfaceKHR)
    std::function<uint64_t(void*)> createVulkanSurfaceFn;
};

struct FormatSupportFlags {
    bool sampled = false;
    bool colorAttachment = false;
    bool depthStencil = false;
    bool storageImage = false;
    bool transferDst = false;
    bool linearBlit = false;
};

// Well-known Metal ABI slots (matched by SPIRV-Cross --msl flags in cmake/Shaders.cmake)
constexpr uint32_t kMetalPushConstantBufferIndex = 29;
constexpr uint32_t kMetalVertexBufferBaseIndex   = 30; // Slot 0 -> buffer(30), slot 1 -> buffer(28) if needed

} // namespace mnr::rhi
