#pragma once

#include "core/Types.h"
#include "rhi/Rhi.h"

#include <functional>
#include <string>
#include <unordered_set>

namespace mnr {

class Scene;
class Camera;
class NeuralWeightBank;
class NeuralRuntimeManager;
class NeuralJobScheduler;
class DebugViewRegistry;
class ResourceBlackboard;
class RenderGraphBuilder;
class FrameUniformArena;
class TransientBindGroupCache;

// Validate the full descriptor range. A valid allocation need not be mapped, and
// UpdateBuffer's staging fallback requires TransferDst, which upload buffers lack.
template <typename T>
T* GetMappedPassBuffer(const rhi::IRhiDevice& device, rhi::BufferHandle buffer, uint64_t count = 1) {
    if (!buffer.IsValid() || device.GetBufferSize(buffer) / sizeof(T) < count) return nullptr;
    return static_cast<T*>(device.GetBufferMappedPtr(buffer));
}

// Shared inter-pass textures (UE RDG-style blackboard — 100% backend-agnostic RHI handles!)
struct RenderTargets {
    // Low/scaled internal resolution targets (e.g., 540p when renderScale = 0.5)
    rhi::Extent2D renderExtent{640, 360};
    rhi::TextureHandle sceneColor;      // R16G16B16A16_Float (Linear HDR lit color; storage-enabled for GI fusion)
    rhi::TextureHandle indirectGi;      // R16G16B16A16_Float (Upsampled indirect GI irradiance ONLY)
    rhi::TextureHandle referenceColor;  // R16G16B16A16_Float (Logical Reference View output for TexCompare A/B; 4x4 dummy outside TexLab)
    rhi::TextureHandle albedo;          // R8G8B8A8_Unorm     (BaseColor + Metallic in A)
    rhi::TextureHandle normalRoughness; // R16G16B16A16_Float (WorldNormal.xyz + Roughness in A)
    rhi::TextureHandle motionVectors;   // R16G16B16A16_Float (.xy = prevUV - currUV, .zw = Lightmap UV2 or (-1,-1))
    rhi::TextureHandle depth;           // D32_Float          (Reversed-Z: 1.0 near, 0.0 far)
    rhi::TextureHandle aoRaw;           // R8_Unorm           (Raw 2-slice Mobile GTAO visibility)
    rhi::TextureHandle aoBuffer;        // R8_Unorm           (Spatio-temporally denoised Mobile GTAO visibility)
    rhi::TextureHandle aoHistory;       // R8_Unorm           (Previous-frame GTAO history for zero-flicker reprojection)

    // Full display resolution targets (e.g., 1080p)
    rhi::Extent2D displayExtent{1280, 720};
    rhi::TextureHandle neuralHistory[2]; // R16G16B16A16_Float (Ping-pong temporal history for NSS / Mobile TAA)
    rhi::TextureHandle neuralOutput;     // R16G16B16A16_Float (Active neural pass output)
    rhi::TextureHandle backbufferCopy;   // Valid in headless mode (points to RHI headless backbuffer)

    // Mobile Directional Shadow Map (D16_Unorm cuts mobile shadow bandwidth in half!)
    rhi::Extent2D shadowExtent{1024, 1024};
    rhi::TextureHandle shadowMap;
    glm::mat4 lightViewProj{1.0f};
    glm::vec3 lightDir{0.42f, 0.74f, 0.52f};
    glm::vec3 sunRadiance{3.2f, 2.88f, 2.38f};
    glm::vec3 skyRadiance{0.20f, 0.31f, 0.48f};
    glm::vec3 skyClearColor{0.055f, 0.085f, 0.145f};
    float effectiveTodHour = 10.2f;

    // Mobile Quarter-Resolution Bloom Ping-Pong Buffers
    rhi::Extent2D bloomExtent{320, 180};
    rhi::TextureHandle bloomPing;        // Non-owning cached handle from TransientTexturePool ("Bloom.Ping")
    rhi::TextureHandle bloomPong;        // Non-owning cached handle from TransientTexturePool ("Bloom.Pong")

    // Always-valid 4x4 RGBA16F black fallback texture (128 B) for disabled optional pass bindings
    rhi::TextureHandle dummyBlack;

    // Shared samplers
    rhi::SamplerHandle linearSampler;
    rhi::SamplerHandle nearestSampler;
    rhi::SamplerHandle repeatSampler;
    rhi::SamplerHandle shadowSampler;    // Hardware PCF compare sampler

    uint32_t historyIndex = 0;  // Toggles 0/1 each frame
    bool historyValid = false;  // Reset on resize / camera cut / mode switch
    bool aoHistoryValid = false;

    rhi::TextureHandle CurrentHistoryWrite() const { return neuralHistory[historyIndex]; }
    rhi::TextureHandle CurrentHistoryRead() const { return neuralHistory[1 - historyIndex]; }
};

// Explicit execution role for multi-view passes within the same frame
enum class RenderViewRole : uint8_t {
    Main = 0,          // Primary scene view (owns temporal history updates)
    TexCompareRef = 1, // Uncompressed PBR reference view for A/B comparison (read-only history)
};

struct FrameContext {
    rhi::IRhiDevice* device = nullptr;
    rhi::ICommandList* cmd = nullptr;
    uint32_t frameIndex = 0;
    uint64_t frameNumber = 0;
    uint32_t backbufferIndex = 0;
    rhi::TextureHandle backbufferTexture;
    rhi::Format outputFormat = rhi::Format::B8G8R8A8_Unorm;

    RenderTargets* targets = nullptr;
    Scene* scene = nullptr;
    Camera* camera = nullptr;
    RenderSettings* settings = nullptr;
    NeuralWeightBank* weights = nullptr;
    NeuralRuntimeManager* neuralRuntime = nullptr;
    NeuralJobScheduler* neuralScheduler = nullptr;
    DebugViewRegistry* debugViews = nullptr;
    ResourceBlackboard* blackboard = nullptr;
    FrameUniformArena* uniforms = nullptr;
    TransientBindGroupCache* bindGroupCache = nullptr;

    // Semantic inter-pass frame flags (eliminates cross-pass #include coupling, e.g. "IndirectGI.Active")
    std::unordered_set<std::string> semanticFlags;
    void SetFlag(const std::string& key, bool active = true) {
        if (active) semanticFlags.insert(key);
        else semanticFlags.erase(key);
    }
    bool HasFlag(const std::string& key) const {
        return semanticFlags.find(key) != semanticFlags.end();
    }

    // Explicit view semantics & temporal history write ownership
    RenderViewRole viewRole = RenderViewRole::Main;
    bool allowHistoryWrite = true;

    // Optional UI render callback invoked inside CompositePass render pass
    std::function<void(rhi::ICommandList&)> drawUiFn;
    // Optional mid-frame host-sync split callback (only invoked if a pass implements IHostSyncPass)
    // Returns false if GPU flush/restart failed; sets outPreBatchCompleted=true if the pre-sync GPU batch finished before restart failed.
    std::function<bool(bool* outPreBatchCompleted)> flushAndRestartCmdFn;

    // First failure wins. Passes close their own scopes and return; the graph closes its scopes.
    std::string failureReason;
    bool Failed() const { return !failureReason.empty(); }
    void Fail(const std::string& reason) {
        if (!Failed()) failureReason = reason.empty() ? "unspecified failure" : reason;
    }
};

// Optional interface for passes requiring GPU -> Host/NPU -> GPU synchronization stages.
// Standard GPU passes (Shadow, GBuffer, GTAO, Bloom, etc.) do NOT inherit this.
class IHostSyncPass {
public:
    virtual ~IHostSyncPass() = default;
    virtual void OnPreFrame(FrameContext& fc) = 0;
    virtual bool NeedsHostSync(const FrameContext& fc) const = 0;
    virtual void RecordPreHostSync(FrameContext& fc) = 0;
    virtual void ExecuteHostSync(FrameContext& fc) = 0;
    virtual void RecordPostHostSync(FrameContext& fc) = 0;
    virtual void OnHostSyncFlushFailed(FrameContext& fc, bool preBatchGpuCompleted) = 0;
};

// Base interface for every standard or experimental rendering pass (100% backend-agnostic!)
class IRenderPass {
public:
    virtual ~IRenderPass() = default;
    virtual const char* GetName() const = 0;
    virtual glm::vec4 GetDebugColor() const { return {0.25f, 0.65f, 0.95f, 1.0f}; }
    virtual bool IsEnabled(const FrameContext& /*fc*/) const { return true; }

    // Non-intrusive opt-in for passes that require pre-frame / mid-frame host/NPU synchronization (zero-RTTI)
    virtual IHostSyncPass* GetHostSyncInterface() { return nullptr; }

    // Returns false if any mandatory GPU pipeline or resource failed to initialize.
    virtual bool Initialize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) = 0;
    virtual void OnResize(rhi::IRhiDevice& device, const RenderTargets& targets, rhi::Format outputFormat) = 0;

    // Optional declarative RenderGraph v2 setup phase (transient/persistent resource & barrier declarations).
    // Legacy passes leave this empty and continue operating with zero changes.
    virtual void Setup(RenderGraphBuilder& /*builder*/, const FrameContext& /*fc*/) {}

    virtual void Execute(FrameContext& fc) = 0;
    virtual void Destroy(rhi::IRhiDevice& device) = 0;
};

} // namespace mnr
