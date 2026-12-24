#pragma once

#include "render_graph/RenderPass.h"
#include <string>

namespace mnr {

class Camera;

class DatasetDumper {
public:
    // Exports synchronized G-Buffer + HDR Color + Neural Output + Camera/Jitter meta.json for PyTorch
    static bool DumpFrameBundle(VulkanContext& ctx, RenderTargets& targets,
                                const Camera& camera, const RenderSettings& settings,
                                uint64_t frameNumber, const std::string& outputDir);

    // Saves a PNG screenshot (from headlessColor in headless mode, or tonemapped active output in windowed mode)
    static bool SaveScreenshotPng(VulkanContext& ctx, RenderTargets& targets,
                                  const RenderSettings& settings, const std::string& pngPath);
};

} // namespace mnr
