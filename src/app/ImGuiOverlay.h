#pragma once

#include "core/Types.h"
#include "rhi/VulkanContext.h"
#include <string>
#include <vector>

struct GLFWwindow;
struct ANativeWindow;

namespace mnr {

class NeuralWeightBank;

struct UiTelemetry {
    float fps = 0.0f;
    float cpuFrameMs = 0.0f;
    float gpuTotalMs = 0.0f;
    VkExtent2D renderExtent{0, 0};
    VkExtent2D displayExtent{0, 0};
    std::string sceneName;
    std::string statusBanner;
    std::vector<PassTiming> passTimings;
};

class ImGuiOverlay {
public:
    bool Initialize(VulkanContext& ctx, VkRenderPass renderPass, uint32_t imageCount,
                    void* nativeWindowHandle, VkExtent2D displayExtent, bool isMobileUi = false);
    void Shutdown(VulkanContext& ctx);

    void BeginFrame(VkExtent2D displayExtent, float dt);
    void BuildResearchPanel(const VulkanContext& ctx, RenderSettings& settings,
                            const NeuralWeightBank& weights, const UiTelemetry& telemetry);
    void EndFrameAndRender(VkCommandBuffer cmd);

    bool WantCaptureMouse() const;
    bool WantCaptureKeyboard() const;

private:
    bool mInitialized = false;
    bool mHasPlatformBackend = false;
    float mUiScale = 1.0f;
    VkDescriptorPool mPool = VK_NULL_HANDLE;
};

} // namespace mnr
