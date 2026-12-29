#pragma once

#include "app/RendererApp.h"
#include "core/OptionRegistry.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

struct ScheduledTodJump {
    uint32_t frame = 0;
    float hour = 12.0f;
};

struct LaunchCameraOverride {
    bool hasCustomCam = false;
    glm::vec3 target{0.0f};
    float dist = 6.0f;
    float yaw = 0.0f;
    float pitch = 0.0f;
};

struct LaunchExtras {
    uint32_t maxFrames = 0;
    bool hasExplicitFrames = false;
    bool hasZeroDimRequest = false;
    bool runLabSelfTest = false;
    bool runCoreSelfTest = false;
    std::string modelSelfTestPath;
    bool hasLabScript = false;
    std::string benchmarkDir;
    std::string dumpDatasetDir;
    std::string exportGiLayoutPath;
    std::string screenshotPath;
    LaunchCameraOverride camera;
    std::vector<ScheduledTodJump> todJumps;
};

struct LaunchOptionPolicy {
    bool isAndroid = false;
    std::string androidExternalDataDir; // When isAndroid==true, file options must be local filenames under this dir
};

// Registers all runtime rendering, lighting, GTAO, IBL, NeuralGI, TexLab/NTC, NSS, and DynamicGI_Lab controls.
// Used identically by desktop_main.cpp, android_main.cpp, and RendererApp::Initialize().
void RegisterRuntimeOptions(OptionRegistry& reg, RenderSettings& settings, LabControls& labControls);

// Registers launch-time options (window, scene paths, snapshot, transport, capture, perf CSV, camera override).
void RegisterLaunchOptions(OptionRegistry& reg,
                           AppConfig& cfg,
                           LaunchExtras& extras,
                           const LaunchOptionPolicy& policy);

// Cross-option fail-closed validation shared across Desktop CLI and Android Intent entry points.
bool ValidateLaunchConfig(AppConfig& cfg,
                          LaunchExtras& extras,
                          const OptionRegistry& reg,
                          bool isAndroid,
                          std::string& outError);

// Pure-CPU deterministic unit self-test for R1 core infrastructure (OptionRegistry, CoreOptions, TelemetrySink, FramePerfRecorder)
bool RunCoreInfraSelfTest(std::string* outReport = nullptr);

} // namespace mnr
