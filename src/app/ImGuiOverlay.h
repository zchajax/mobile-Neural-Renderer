#pragma once

#include "core/Types.h"
#include "neural/INeuralRuntime.h"
#include "neural/NeuralBackend.h"
#include "neural/NtcDecoder.h"
#include "rhi/Rhi.h"
#include "scene/DynamicGiLab.h"
#include "scene/Scene.h"
#include <string>
#include <vector>

struct GLFWwindow;
struct ANativeWindow;

namespace mnr {

class NeuralWeightBank;
class DebugViewRegistry;
class ModuleRegistry;
class TelemetrySink;

struct VirtualJoystickVisual {
    bool showRestingPad = false;
    bool active = false;
    glm::vec2 originPx{160.0f, 540.0f};
    glm::vec2 knobPx{160.0f, 540.0f};
    float radiusPx = 85.0f;
};

struct TexLabMaterialStat {
    std::string displayName;
    std::string category;
    float albedoPsnrDb = 0.0f;
    float normalAngErrDeg = 0.0f;
    float ormPsnrDb = 0.0f;
    float bppWithMips = 0.0f;
    float sizeKb = 0.0f;
};

struct TexLabTelemetry {
    bool active = false;
    uint32_t materialCount = 0;
    uint32_t resolution = 0;
    float diskMb = 0.0f;
    float vramMb = 0.0f;
    float avgBppWithMips = 0.0f;
    float loadTimeMs = 0.0f;
    bool metricsMeasured = true;
    std::string metricsLabel;
    float avgAlbedoPsnrDb = 0.0f;
    float avgNormalAngErrDeg = 0.0f;
    float avgOrmPsnrDb = 0.0f;
    bool hasPreTranscodeSourceMetrics = false;
    float preTranscodeAlbPsnrDb = 0.0f;
    float preTranscodeNorAngDeg = 0.0f;
    float preTranscodeOrmPsnrDb = 0.0f;
    bool hasAstc10x10Ref = false;
    float astc10AlbPsnrDb = 0.0f;
    float astc10NorAngDeg = 0.0f;
    float astc10OrmPsnrDb = 0.0f;
    bool nativeHardwareCompressed = false;
    Scene::TexLabMemoryBreakdown memBreakdown;
    NtcDecodeStats ntcStats;
    std::vector<TexLabMaterialStat> materials;
};

struct UiTelemetry {
    float fps = 0.0f;
    float cpuFrameMs = 0.0f;
    float gpuTotalMs = 0.0f;
    rhi::Extent2D renderExtent{0, 0};
    rhi::Extent2D displayExtent{0, 0};
    std::string sceneName;
    std::string statusBanner;
    std::vector<PassTiming> passTimings;
    VirtualJoystickVisual joystick;
    NeuralFeatureStats giStats;
    bool giSceneSupported = false;
    bool giHasUv2Lightmap = false;
    uint32_t giLightmapRes = 0;
    bool giUsingInt8Lightmap = false;
    float giLightmapVramKb = 0.0f;
    TexLabTelemetry texLab;
    std::vector<RuntimeProbeEntry> runtimeProbes;
    const LabState* labState = nullptr;
};

class ImGuiOverlay {
public:
    bool Initialize(rhi::IRhiDevice& device, rhi::Format outputFormat, uint32_t imageCount,
                    void* nativeWindowHandle, rhi::Extent2D displayExtent, bool isMobileUi = false);
    void Shutdown(rhi::IRhiDevice& device);

    void BeginFrame(rhi::IRhiDevice& device, rhi::Extent2D displayExtent, float dt);
    void BuildResearchPanel(const rhi::IRhiDevice& device, RenderSettings& settings,
                            const NeuralWeightBank& weights, const UiTelemetry& telemetry,
                            LabControls* labControls = nullptr,
                            DebugViewRegistry* debugViews = nullptr,
                            ModuleRegistry* modules = nullptr,
                            const TelemetrySink* frameTelemetry = nullptr);
    void EndFrameAndRender(rhi::IRhiDevice& device, rhi::ICommandList& cmd);
    void CancelFrame();

    // Direct pointer forwarding for iOS (or custom touch platforms without built-in ImGui backend)
    void InjectTouchPointer(float x, float y, bool down);

    bool WantCaptureMouse() const;
    bool IsPointOverUi(float xPx, float yPx) const;
    bool WantCaptureKeyboard() const;
    bool WantTextInput() const;
    void ClearFocus();
    void SetViewportMouseCaptured(bool captured);
    float GetUiScale() const { return mUiScale; }

private:
    struct UiRect {
        float x0 = 0.0f;
        float y0 = 0.0f;
        float x1 = 0.0f;
        float y1 = 0.0f;
    };

    bool mInitialized = false;
    bool mHasPlatformBackend = false;
    bool mIsMobileUi = false;
    bool mDrawerOpen = true; // Starts open on Desktop, collapsed on Mobile (opened via compact top HUD bar)
    bool mRequestClearFocus = false;
    bool mWasInLabScene = false;
    float mUiScale = 1.0f;
    std::vector<UiRect> mWindowRects;
};

} // namespace mnr
