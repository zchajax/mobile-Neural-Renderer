#pragma once

#include "core/Types.h"
#include "passes/LabDirectPass.h"
#include "render_graph/RenderPass.h"
#include "rhi/Rhi.h"
#include "scene/Camera.h"
#include "scene/DynamicGiLab.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

struct LabCapturedFrameEntry {
    uint32_t logicalFrame = 0;
    uint32_t previousLogicalFrame = 0;
    bool hasImages = false;
    bool historyReset = true;
    uint64_t worldKey = 0;
    uint64_t viewKey = 0;
    std::string relDir;
};

struct LabFrozenFrameMeta {
    LabState state;
    glm::mat4 view{1.0f};
    glm::mat4 projUnjittered{1.0f};
    glm::mat4 projJittered{1.0f};
    glm::mat4 viewProjUnjittered{1.0f};
    glm::mat4 viewProjJittered{1.0f};
    glm::mat4 invViewProjUnjittered{1.0f};
    glm::mat4 invViewProjJittered{1.0f};
    glm::mat4 prevViewProjUnjittered{1.0f};
    glm::vec2 jitterPixels{0.0f};
    rhi::Extent2D renderExtent{0, 0};
    rhi::Extent2D displayExtent{0, 0};
    RenderSettings appliedSettings;
    bool calibrateMode = true;
    bool useExactAlbedoById = true;
};

class LabCapture {
public:
    static constexpr uint32_t kSchemaVersion = 1;

    // Captures state.json + probes.json (always) and optional full GPU image bundle
    // (depth.pfm, normal.pfm, albedo.pfm, motion.pfm, id.u32, direct.pfm, indirect_raw.pfm, lit_linear.pfm).
    // Returns false on any GPU readback or atomic write failure.
    static bool CaptureFrame(rhi::IRhiDevice& device,
                             RenderTargets& targets,
                             LabDirectPass& labPass,
                             const LabFrozenFrameMeta& meta,
                             const std::string& runDir,
                             bool captureImages,
                             LabCapturedFrameEntry* outEntry = nullptr);

    // Atomically writes <runDir>/manifest.json with full frame index and completion marker.
    static bool WriteManifest(const std::string& runDir,
                              const LabFrozenFrameMeta& lastMeta,
                              const std::vector<LabCapturedFrameEntry>& entries,
                              const std::string& cliSummary);
};

} // namespace mnr
