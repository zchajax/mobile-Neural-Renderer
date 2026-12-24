#pragma once

#include "core/Types.h"
#include "rhi/VulkanResources.h"

#include <functional>

namespace mnr {

class VulkanContext;
class Scene;
class Camera;
class NeuralWeightBank;

// Shared inter-pass textures (UE RDG-style blackboards for research passes)
struct RenderTargets {
    // Low/scaled internal resolution targets (e.g., 540p when renderScale = 0.5)
    VkExtent2D renderExtent{640, 360};
    GpuImage sceneColor;       // R16G16B16A16_SFLOAT (Linear HDR lit color)
    GpuImage albedo;           // R8G8B8A8_UNORM      (BaseColor + Metallic in A)
    GpuImage normalRoughness;  // R16G16B16A16_SFLOAT (WorldNormal.xyz + Roughness in A)
    GpuImage motionVectors;    // R16G16_SFLOAT       (Screen-space UV velocity: prevUV - currUV)
    GpuImage depth;            // D32_SFLOAT          (Reversed-Z: 1.0 near, 0.0 far)

    // Full display resolution targets (e.g., 1080p)
    VkExtent2D displayExtent{1280, 720};
    GpuImage neuralHistory[2]; // R16G16B16A16_SFLOAT (Ping-pong temporal history for NSS / Mobile TAA)
    GpuImage neuralOutput;     // R16G16B16A16_SFLOAT (Active neural pass output)
    GpuImage headlessColor;    // R8G8B8A8_UNORM      (Used when rendering offscreen/headless)

    // Mobile Directional Shadow Map (D16_UNORM cuts mobile shadow bandwidth in half!)
    VkExtent2D shadowExtent{1024, 1024};
    GpuImage shadowMap;
    glm::mat4 lightViewProj{1.0f};
    glm::vec3 lightDir{0.55f, 0.82f, 0.45f};

    // Mobile Quarter-Resolution Bloom Ping-Pong Buffers
    VkExtent2D bloomExtent{320, 180};
    GpuImage bloomPing;        // R16G16B16A16_SFLOAT
    GpuImage bloomPong;        // R16G16B16A16_SFLOAT

    // Shared samplers
    VkSampler linearSampler = VK_NULL_HANDLE;
    VkSampler nearestSampler = VK_NULL_HANDLE;
    VkSampler repeatSampler = VK_NULL_HANDLE;
    VkSampler shadowSampler = VK_NULL_HANDLE; // Hardware PCF compare sampler (sampler2DShadow)

    uint32_t historyIndex = 0; // Toggles 0/1 each frame
    bool historyValid = false; // Reset on resize / camera cut / mode switch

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

    // Optional ImGui draw callback invoked inside CompositePass render pass
    std::function<void(VkCommandBuffer)> drawUiFn;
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
    virtual void Execute(FrameContext& fc) = 0;
    virtual void Destroy(VulkanContext& ctx) = 0;
};

} // namespace mnr
