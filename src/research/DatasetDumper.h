#pragma once

#include "render_graph/RenderPass.h"
#include <string>

namespace mnr {

class Camera;

class DatasetDumper {
public:
    // Exports synchronized G-Buffer + HDR Color + Neural Output + Camera/Jitter meta.json for PyTorch
    static bool DumpFrameBundle(rhi::IRhiDevice& device, RenderTargets& targets,
                                const Camera& camera, const RenderSettings& settings,
                                uint64_t frameNumber, const std::string& outputDir);

    // Saves a PNG screenshot (from backbufferCopy in headless mode, or tonemapped active output in windowed mode)
    static bool SaveScreenshotPng(rhi::IRhiDevice& device, RenderTargets& targets,
                                  const RenderSettings& settings, const std::string& pngPath);
};

} // namespace mnr
