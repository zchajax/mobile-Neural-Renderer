#pragma once

#include "core/OptionRegistry.h"
#include "core/TelemetrySink.h"
#include "render_graph/RenderGraph.h"
#include "rhi/Rhi.h"

#include <cstdint>
#include <string>

namespace mnr {

class Scene;
class Camera;
struct RenderSettings;
class DebugViewRegistry;

struct ModuleInitContext {
    rhi::IRhiDevice* device = nullptr;
    RenderTargets* targets = nullptr;
    Scene* scene = nullptr;
    RenderSettings* settings = nullptr;
    OptionRegistry* options = nullptr;
    DebugViewRegistry* debugViews = nullptr;
};

struct ModuleUiContext {
    const rhi::IRhiDevice* device = nullptr;
    RenderSettings* settings = nullptr;
    DebugViewRegistry* debugViews = nullptr;
    const TelemetrySink* telemetry = nullptr;
    float uiScale = 1.0f;
};

// Lightweight pluggable research extension interface (inspired by UE ISceneViewExtension).
// Add a new traditional or neural rendering direction by creating one self-contained module
// under src/features/ and adding 1 registration line in src/app/BuiltinModules.cpp —
// zero edits required to RendererApp, ImGuiOverlay, CompositePass, desktop_main, or android_main.
class IResearchModule {
public:
    virtual ~IResearchModule() = default;

    virtual const char* GetId() const = 0;
    virtual const char* GetDisplayName() const = 0;

    // Register module-owned options (automatically wired to CLI --set and Android Intent set.*)
    virtual void RegisterOptions(OptionRegistry& /*opts*/) {}

    // Insert one or more IRenderPass instances into RenderGraph at desired RenderStage slots
    virtual bool RegisterPasses(RenderGraph& /*graph*/, const ModuleInitContext& /*ctx*/) { return true; }

    // Optional lifecycle hooks
    virtual void OnSceneChanged(Scene& /*scene*/, rhi::IRhiDevice& /*device*/) {}
    virtual void OnPreFrame(FrameContext& /*fc*/) {}
    virtual void OnShutdown(rhi::IRhiDevice& /*device*/) {}

    // Optional ImGui section rendered automatically inside the "Modules" tab
    virtual void DrawUi(const ModuleUiContext& /*ui*/) {}

    // Optional structured telemetry & memory accounting (feeds HUD / MNR_PERF / TelemetrySink)
    virtual void ReportTelemetry(TelemetrySink& /*sink*/) const {}
};

} // namespace mnr
