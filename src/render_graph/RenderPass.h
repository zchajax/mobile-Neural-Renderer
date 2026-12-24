#pragma once

#include "core/Types.h"
#include "rhi/VulkanResources.h"

#include <functional>

namespace mnr {

class VulkanContext;
class Scene;
class Camera;
class NeuralWeightBank;
class NeuralRuntimeManager;
class NeuralJobScheduler;

// Shared inter-pass textures (UE RDG-style blackboards for research passes)
struct RenderTargets {
    // Low/scaled internal resolution targets (e.g., 540p when renderScale = 0.5)
    VkExtent2D renderExtent{640, 360};
    GpuImage sceneColor;       // R16G16B16A16_SFLOAT (Linear HDR lit color; storage-enabled for Neural GI fusion)
    GpuImage indirectGi;       // R16G16B16A16_SFLOAT (Upsampled indirect GI irradiance for debug & A/B split)
    GpuImage albedo;           // R8G8B8A8_UNORM      (BaseColor + Metallic in A)
    GpuImage normalRoughness;  // R16G16B16A16_SFLOAT (WorldNormal.xyz + Roughness in A)
    GpuImage motionVectors;    // R16G16B16A16_SFLOAT (.xy = prevUV - currUV, .zw = Lightmap UV2 or (-1,-1))
    GpuImage depth;            // D32_SFLOAT          (Reversed-Z: 1.0 near, 0.0 far)
    GpuImage aoRaw;            // R8_UNORM            (Raw 2-slice Mobile GTAO visibility)
    GpuImage aoBuffer;         // R8_UNORM            (Spatio-temporally denoised Mobile GTAO visibility)
    GpuImage aoHistory;        // R8_UNORM            (Previous-frame GTAO history for zero-flicker reprojection)

    // Full display resolution targets (e.g., 1080p)
    VkExtent2D displayExtent{1280, 720};
    GpuImage neuralHistory[2]; // R16G16B16A16_SFLOAT (Ping-pong temporal history for NSS / Mobile TAA)
    GpuImage neuralOutput;     // R16G16B16A16_SFLOAT (Active neural pass output)
    GpuImage headlessColor;    // R8G8B8A8_UNORM      (Used when rendering offscreen/headless)

    // Mobile Directional Shadow Map (D16_UNORM cuts mobile shadow bandwidth in half!)
    VkExtent2D shadowExtent{1024, 1024};
    GpuImage shadowMap;
    glm::mat4 lightViewProj{1.0f};
    glm::vec3 lightDir{0.42f, 0.74f, 0.52f};
    glm::vec3 sunRadiance{3.2f, 2.88f, 2.38f};
    glm::vec3 skyRadiance{0.20f, 0.31f, 0.48f};
    glm::vec3 skyClearColor{0.055f, 0.085f, 0.145f};
    float effectiveTodHour = 10.2f;

    // Mobile Quarter-Resolution Bloom Ping-Pong Buffers
    VkExtent2D bloomExtent{320, 180};
    GpuImage bloomPing;        // R16G16B16A16_SFLOAT
    GpuImage bloomPong;        // R16G16B16A16_SFLOAT

    // Shared samplers
    VkSampler linearSampler = VK_NULL_HANDLE;
    VkSampler nearestSampler = VK_NULL_HANDLE;
    VkSampler repeatSampler = VK_NULL_HANDLE;
    VkSampler shadowSampler = VK_NULL_HANDLE; // Hardware PCF compare sampler (sampler2DShadow)

    uint32_t historyIndex = 0;  // Toggles 0/1 each frame
    bool historyValid = false;  // Reset on resize / camera cut / mode switch
    bool aoHistoryValid = false; // Independent GTAO history flag (works even when NSS & TAA are off!)

    GpuImage& CurrentHistoryWrite() { return neuralHistory[historyIndex]; }
    GpuImage& CurrentHistoryRead() { return neuralHistory[1 - historyIndex]; }
};

struct FrameContext {
    VulkanContext* ctx = nullptr;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t frameIndex = 0;
    uint64_t frameNumber = 0;
    uint32_t swapchainImageIndex = 0;
    VkImage swapchainImage = VK_NULL_HANDLE;
    VkImageView swapchainImageView = VK_NULL_HANDLE;
    VkFormat outputFormat = VK_FORMAT_B8G8R8A8_UNORM;

    RenderTargets* targets = nullptr;
    Scene* scene = nullptr;
    Camera* camera = nullptr;
    RenderSettings* settings = nullptr;
    NeuralWeightBank* weights = nullptr;
    NeuralRuntimeManager* neuralRuntime = nullptr;
    NeuralJobScheduler* neuralScheduler = nullptr;

    // Optional ImGui draw callback invoked inside CompositePass render pass
    std::function<void(VkCommandBuffer)> drawUiFn;
    // Optional mid-frame host-sync split callback (only invoked if a pass requests SyncZeroFrame NPU mode)
    std::function<void()> flushAndRestartCmdFn;
};

// Base interface for every standard or experimental Neural Rendering pass
class IRenderPass {
public:
    virtual ~IRenderPass() = default;
    virtual const char* GetName() const = 0;
    virtual glm::vec4 GetDebugColor() const { return {0.25f, 0.65f, 0.95f, 1.0f}; }
    virtual bool IsEnabled(const FrameContext& /*fc*/) const { return true; }

    virtual void Initialize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) = 0;
    virtual void OnResize(VulkanContext& ctx, const RenderTargets& targets, VkFormat outputFormat) = 0;

    // Optional non-intrusive async NPU / host-sync hooks (no-op for standard GPU passes)
    virtual void OnPreFrame(FrameContext& /*fc*/) {}
    virtual bool NeedsHostSync(const FrameContext& /*fc*/) const { return false; }
    virtual void RecordPreHostSync(FrameContext& /*fc*/) {}
    virtual void ExecuteHostSync(FrameContext& /*fc*/) {}
    virtual void RecordPostHostSync(FrameContext& /*fc*/) {}

    virtual void Execute(FrameContext& fc) = 0;
    virtual void Destroy(VulkanContext& ctx) = 0;
};

} // namespace mnr
