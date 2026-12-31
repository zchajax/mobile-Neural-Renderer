#include "app/ImGuiOverlay.h"
#include "app/ModuleRegistry.h"
#include "core/Log.h"
#include "core/TelemetrySink.h"
#include "render_graph/DebugViewRegistry.h"
#include "scene/TodLighting.h"
#include "neural/NeuralWeightBank.h"

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#if defined(MNR_PLATFORM_DESKTOP)
#include <GLFW/glfw3.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mnr {

#if defined(MNR_ENABLE_IMGUI)
#if defined(_WIN32)
static bool FileExistsSimple(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}
#endif
#endif

bool ImGuiOverlay::Initialize(rhi::IRhiDevice& device, rhi::Format outputFormat, uint32_t imageCount,
                              void* nativeWindowHandle, rhi::Extent2D displayExtent, bool isMobileUi) {
#if !defined(MNR_ENABLE_IMGUI)
    (void)device; (void)outputFormat; (void)imageCount; (void)nativeWindowHandle; (void)displayExtent; (void)isMobileUi;
    return false;
#else
    if (device.IsHeadless()) return false;

    mIsMobileUi = isMobileUi;
    mDrawerOpen = !isMobileUi;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    // Do NOT enable ImGuiConfigFlags_NavEnableKeyboard: clicking any ImGui widget would keep
    // io.WantCaptureKeyboard=true until an LMB click outside the panel, blocking RMB+WASD fly!
    (void)io;
    ImGui::StyleColorsDark();

    // HiDPI scaling across 1080p / 1440p / 4K Desktop and high-DPI Phones
    mUiScale = isMobileUi ? std::clamp(static_cast<float>(displayExtent.height) / 540.0f, 1.6f, 2.6f) : 1.0f;
#if defined(MNR_PLATFORM_DESKTOP)
    if (nativeWindowHandle) {
        auto* win = static_cast<GLFWwindow*>(nativeWindowHandle);
        float sx = 1.0f, sy = 1.0f;
        glfwGetWindowContentScale(win, &sx, &sy);
        mUiScale = std::max(sx, sy);

        GLFWmonitor* mon = glfwGetPrimaryMonitor();
        if (mon) {
            if (const GLFWvidmode* vm = glfwGetVideoMode(mon)) {
                if (vm->height >= 2000) mUiScale = std::max(mUiScale, 1.85f);
                else if (vm->height >= 1400) mUiScale = std::max(mUiScale, 1.35f);
            }
        }
    }
    if (displayExtent.height >= 1800) {
        mUiScale = std::max(mUiScale, 1.85f);
    }
    mUiScale = std::clamp(mUiScale, 1.0f, 3.0f);
#endif

    bool loadedTtf = false;
#if defined(_WIN32)
    float fontPx = std::round(15.5f * mUiScale);
    const char* winFonts[] = {
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consola.ttf"
    };
    for (const char* path : winFonts) {
        if (FileExistsSimple(path)) {
            ImFontConfig fc{};
            fc.OversampleH = 2;
            fc.OversampleV = 2;
            if (io.Fonts->AddFontFromFileTTF(path, fontPx, &fc)) {
                loadedTtf = true;
                MNR_LOG_INFO("ImGui loaded HiDPI font '%s' at %.0f px (scale=%.2fx)", path, fontPx, mUiScale);
                break;
            }
        }
    }
#endif
    if (!loadedTtf) {
        ImFontConfig fc{};
        fc.SizePixels = std::round(13.0f * mUiScale);
        io.Fonts->AddFontDefault(&fc);
    }

    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 8.0f;
    style.FrameRounding = 5.0f;
    style.TabRounding = 5.0f;
    style.GrabRounding = 4.0f;
    style.WindowBorderSize = 1.0f;
    style.Colors[ImGuiCol_WindowBg] = ImVec4(0.07f, 0.09f, 0.12f, 0.88f);
    style.Colors[ImGuiCol_Tab] = ImVec4(0.14f, 0.18f, 0.24f, 0.90f);
    style.Colors[ImGuiCol_TabActive] = ImVec4(0.20f, 0.45f, 0.72f, 1.00f);
    style.ScaleAllSizes(mUiScale);

    if (!device.GetUiBackend().Init(outputFormat, imageCount, nativeWindowHandle)) {
        ImGui::DestroyContext();
        return false;
    }
#if defined(MNR_PLATFORM_DESKTOP)
    mHasPlatformBackend = (nativeWindowHandle != nullptr);
#else
    // On Android/iOS, nativeWindowHandle is ANativeWindow*/CAMetalLayer* (not GLFW), so BeginFrame feeds DisplaySize/DeltaTime
    mHasPlatformBackend = false;
#endif
    mInitialized = true;
    return true;
#endif
}

void ImGuiOverlay::Shutdown(rhi::IRhiDevice& device) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    device.GetUiBackend().Shutdown();
    ImGui::DestroyContext();
    mHasPlatformBackend = false;
    mWindowRects.clear();
    mInitialized = false;
#else
    (void)device;
#endif
}

void ImGuiOverlay::InjectTouchPointer(float x, float y, bool down) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(x, y);
    io.AddMouseButtonEvent(0, down);
#else
    (void)x; (void)y; (void)down;
#endif
}

void ImGuiOverlay::BeginFrame(rhi::IRhiDevice& device, rhi::Extent2D displayExtent, float dt) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    device.GetUiBackend().BeginFrame();
    if (!mHasPlatformBackend) {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(static_cast<float>(displayExtent.width), static_cast<float>(displayExtent.height));
        io.DeltaTime = dt > 0.0f ? dt : (1.0f / 60.0f);
    }
    ImGui::NewFrame();
    if (mRequestClearFocus) {
        ImGui::SetWindowFocus(nullptr);
        mRequestClearFocus = false;
    }
#else
    (void)displayExtent; (void)dt;
#endif
}

void ImGuiOverlay::BuildResearchPanel(const rhi::IRhiDevice& device, RenderSettings& settings,
                                      const NeuralWeightBank& weights, const UiTelemetry& t,
                                      LabControls* labControls,
                                      DebugViewRegistry* debugViews,
                                      ModuleRegistry* modules,
                                      const TelemetrySink* frameTelemetry) {
#if defined(MNR_ENABLE_IMGUI)
    mWindowRects.clear();
    if (!mInitialized || !settings.showImGui) return;

    const float pad = 10.0f * mUiScale;
    const float w = static_cast<float>(t.displayExtent.width);
    const float h = static_cast<float>(t.displayExtent.height);

    // Unified built-in scene list shared by Top HUD cycle button and Scene dropdown (skips CustomGltf in cycle)
    struct SceneMenuEntry {
        ScenePreset preset;
        const char* shortName;
        const char* displayName;
    };
    static const SceneMenuEntry kBuiltInScenes[] = {
        {ScenePreset::SubPixelStress_NSS,      "NSS",     "1: SubPixel Stress (NSS / Siemens Star)"},
        {ScenePreset::CornellBox_GI,           "Cornell", "2: Cornell Box (GI / Area Light / Glass)"},
        {ScenePreset::SponzaAtrium_MultiLight, "Sponza",  "3: Sponza Atrium (Multi-Light / Occlusion)"},
        {ScenePreset::MaterialGallery_NTC,     "PBR",     "4: Material Gallery (5x5 PBR Spheres)"},
        {ScenePreset::TextureCompressionLab,   "TexLab",  "5: Texture Compression Lab (12x CC0 PBR)"},
        {ScenePreset::DynamicGiLab,            "GILab",   "6: DynamicGI_Lab (Calibrated Dynamic GI)"},
    };
    constexpr int kBuiltInSceneCount = static_cast<int>(sizeof(kBuiltInScenes) / sizeof(kBuiltInScenes[0]));
    int curBuiltInIdx = -1;
    const char* curShort = "glTF";
    for (int i = 0; i < kBuiltInSceneCount; ++i) {
        if (kBuiltInScenes[i].preset == settings.scenePreset) {
            curBuiltInIdx = i;
            curShort = kBuiltInScenes[i].shortName;
            break;
        }
    }

    // =========================================================================
    // 1. Compact Top Floating HUD Bar (Thumb-friendly on Mobile, clean on 4K)
    // =========================================================================
    ImGui::SetNextWindowPos(ImVec2(pad, pad), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.82f);
    ImGuiWindowFlags barFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove;
    if (ImGui::Begin("##TopHudBar", nullptr, barFlags)) {
        if (ImGui::Button(mDrawerOpen ? "Hide Menu" : "Menu")) {
            mDrawerOpen = !mDrawerOpen;
        }
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.35f, 0.90f, 1.0f, 1.0f), "%.0f FPS", t.fps);
        ImGui::SameLine();
        ImGui::Text("| GPU %.2f ms | %.2fx", t.gpuTotalMs, settings.renderScale);

        ImGui::SameLine();
        const bool inGiLab = (settings.scenePreset == ScenePreset::DynamicGiLab && labControls != nullptr);
        bool isSplit = inGiLab
            ? (labControls->inspectMode == LabInspectMode::SplitDirectGi)
            : (settings.debugView == DebugViewMode::SplitCompare);
        if (ImGui::Button(isSplit ? "Split: ON" : "Split")) {
            if (inGiLab) {
                labControls->inspectMode = isSplit ? LabInspectMode::LitFinal : LabInspectMode::SplitDirectGi;
            } else {
                settings.debugView = isSplit ? DebugViewMode::FinalComposite : DebugViewMode::SplitCompare;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button(settings.enableLoupe ? "Loupe: ON" : "Loupe")) {
            settings.enableLoupe = !settings.enableLoupe;
        }
        ImGui::SameLine();
        char sceneBtn[48];
        std::snprintf(sceneBtn, sizeof(sceneBtn), "Scene: %s", curShort);
        if (ImGui::Button(sceneBtn)) {
            int nextIdx = (curBuiltInIdx >= 0) ? ((curBuiltInIdx + 1) % kBuiltInSceneCount) : 0;
            settings.scenePreset = kBuiltInScenes[nextIdx].preset;
            settings.requestSceneSwitch = true;
        }
        if (!inGiLab) {
            ImGui::SameLine();
            if (settings.enableTod) {
                char todBar[48];
                int hh = static_cast<int>(settings.todHour);
                int mm = static_cast<int>(std::round((settings.todHour - static_cast<float>(hh)) * 60.0f));
                if (mm >= 60) { mm = 0; hh = (hh + 1) % 24; }
                std::snprintf(todBar, sizeof(todBar), "TOD %02d:%02d%s", hh, mm, settings.todAutoAdvance ? " [Auto]" : "");
                if (ImGui::Button(todBar)) {
                    settings.todAutoAdvance = !settings.todAutoAdvance;
                }
            } else {
                if (ImGui::Button("TOD: OFF")) {
                    settings.enableTod = true;
                }
            }
        }
    }
    ImVec2 barPos = ImGui::GetWindowPos();
    ImVec2 barSize = ImGui::GetWindowSize();
    mWindowRects.push_back({barPos.x, barPos.y, barPos.x + barSize.x, barPos.y + barSize.y});
    ImGui::End();

    // =========================================================================
    // 2. Collapsible Tabbed Settings Drawer (Organized Sub-Menus)
    // =========================================================================
    if (mDrawerOpen) {
        const float drawerW = std::min(360.0f * mUiScale, w * 0.48f);
        const float drawerMaxH = std::max(220.0f * mUiScale, h - barSize.y - pad * 3.0f);
        ImGui::SetNextWindowPos(ImVec2(pad, pad + barSize.y + 6.0f * mUiScale), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSizeConstraints(ImVec2(280.0f * mUiScale, 180.0f * mUiScale),
                                            ImVec2(w * 0.65f, drawerMaxH));
        ImGui::SetNextWindowSize(ImVec2(drawerW, std::min(470.0f * mUiScale, drawerMaxH)), ImGuiCond_FirstUseEver);

        if (ImGui::Begin("MNR Lab Controls", &mDrawerOpen, ImGuiWindowFlags_NoCollapse)) {
            auto drawTodSection = [&](const char* suffix, bool showPresets) {
                ImGui::PushID(suffix);
                ImGui::Checkbox("Enable TOD", &settings.enableTod);
                ImGui::SameLine();
                if (ImGui::Checkbox("Auto Time", &settings.todAutoAdvance) && settings.todAutoAdvance) {
                    settings.enableTod = true;
                }
                char clockLabel[48];
                FormatTodClock(settings.todHour, clockLabel, sizeof(clockLabel));
                if (ImGui::SliderFloat("TOD Time", &settings.todHour, 5.0f, 20.0f, clockLabel)) {
                    settings.enableTod = true;
                }
                if (settings.todAutoAdvance) {
                    ImGui::SliderFloat("TOD Speed", &settings.todSpeed, 0.1f, 3.0f, "%.1f hr/s");
                }
                if (showPresets) {
                    if (ImGui::SmallButton("Dawn"))   { settings.enableTod = true; settings.todHour = 6.4f;  settings.todAutoAdvance = false; }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Noon"))   { settings.enableTod = true; settings.todHour = 12.0f; settings.todAutoAdvance = false; }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Sunset")) { settings.enableTod = true; settings.todHour = 17.4f; settings.todAutoAdvance = false; }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Night"))  { settings.enableTod = true; settings.todHour = 19.5f; settings.todAutoAdvance = false; }
                    if (settings.enableTod && settings.scenePreset == ScenePreset::CornellBox_GI) {
                        ImGui::TextDisabled("Cornell is indoor; switch to Sponza for TOD GI.");
                    }
                }
                ImGui::PopID();
            };

            if (ImGui::BeginTabBar("##MainTabs")) {
                // ---------------- TAB 1: RENDER (Mobile Pipeline Toggles) ----------------
                if (ImGui::BeginTabItem("Render")) {
                    // Mobile Scalability Presets (UE5 Mobile style: Low / Medium / High / Ultra)
                    auto presetButton = [&](const char* label, MobileQualityPreset p) {
                        const bool active = (settings.qualityPreset == p);
                        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.50f, 0.82f, 1.0f));
                        if (ImGui::SmallButton(label)) ApplyMobileQualityPreset(settings, p);
                        if (active) ImGui::PopStyleColor();
                    };
                    ImGui::TextDisabled("Mobile Quality Preset:");
                    presetButton("Low", MobileQualityPreset::Low);
                    ImGui::SameLine();
                    presetButton("Medium", MobileQualityPreset::Medium);
                    ImGui::SameLine();
                    presetButton("High", MobileQualityPreset::High);
                    ImGui::SameLine();
                    presetButton("Ultra", MobileQualityPreset::Ultra);

                    auto fpsButton = [&](const char* label, int cap) {
                        const bool active = (settings.targetFpsCap == cap);
                        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.50f, 0.82f, 1.0f));
                        if (ImGui::SmallButton(label)) settings.targetFpsCap = cap;
                        if (active) ImGui::PopStyleColor();
                    };
                    ImGui::TextDisabled("FPS Cap:");
                    ImGui::SameLine();
                    fpsButton("Max", 0);
                    ImGui::SameLine();
                    fpsButton("60", 60);
                    ImGui::SameLine();
                    fpsButton("90", 90);
                    ImGui::SameLine();
                    fpsButton("120", 120);

                    ImGui::Separator();
                    ImGui::TextDisabled("Internal %ux%u -> Display %ux%u",
                                        t.renderExtent.width, t.renderExtent.height,
                                        t.displayExtent.width, t.displayExtent.height);
                    if (ImGui::SliderFloat("Render Scale", &settings.renderScale, 0.25f, 1.0f, "%.2fx")) {
                        settings.qualityPreset = MobileQualityPreset::Custom;
                    }
                    if (ImGui::SmallButton("0.25x")) { settings.renderScale = 0.25f; settings.qualityPreset = MobileQualityPreset::Custom; }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("0.33x")) { settings.renderScale = 0.33f; settings.qualityPreset = MobileQualityPreset::Custom; }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("0.50x")) { settings.renderScale = 0.50f; settings.qualityPreset = MobileQualityPreset::Custom; }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("0.67x")) { settings.renderScale = 0.67f; settings.qualityPreset = MobileQualityPreset::Custom; }
                    ImGui::SameLine();
                    if (ImGui::SmallButton("1.00x")) { settings.renderScale = 1.00f; settings.qualityPreset = MobileQualityPreset::Custom; }

                    ImGui::Separator();
                    // Time-Of-Day (TOD) Dynamic Sun, Shadows, Sky & Relightable Neural GI
                    drawTodSection("RenderTod", true);

                    ImGui::Separator();
                    // Core feature switches
                    if (ImGui::Checkbox("Shadows (D16 PCF)", &settings.enableShadows)) {
                        settings.qualityPreset = MobileQualityPreset::Custom;
                    }
                    if (settings.enableShadows && ImGui::TreeNode("Shadow Settings")) {
                        if (ImGui::SmallButton("512"))  { settings.shadowResolution = 512;  settings.requestShadowResize = true; }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("1024")) { settings.shadowResolution = 1024; settings.requestShadowResize = true; }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("2048")) { settings.shadowResolution = 2048; settings.requestShadowResize = true; }
                        ImGui::SameLine();
                        ImGui::Text("(%dpx)", settings.shadowResolution);
                        ImGui::SliderFloat("Depth Bias", &settings.shadowBias, 0.0005f, 0.01f, "%.4f");
                        ImGui::TreePop();
                    }

                    if (ImGui::Checkbox("Mobile GTAO (Contact AO)", &settings.enableGtao)) {
                        settings.qualityPreset = MobileQualityPreset::Custom;
                    }
                    if (settings.enableGtao && ImGui::TreeNode("GTAO Settings")) {
                        if (ImGui::Checkbox("Half-Res GTAO (Mobile 1/4 Cost)", &settings.gtaoHalfRes)) {
                            settings.qualityPreset = MobileQualityPreset::Custom;
                        }
                        ImGui::SliderFloat("AO Radius (m)", &settings.gtaoRadius, 0.15f, 1.80f, "%.2f");
                        ImGui::SliderFloat("AO Intensity", &settings.gtaoIntensity, 0.25f, 2.50f, "%.2f");
                        ImGui::TreePop();
                    }

                    ImGui::Checkbox("Mobile IBL (Specular GI)", &settings.enableIbl);
                    if (settings.enableIbl && ImGui::TreeNode("IBL Settings")) {
                        ImGui::SliderFloat("IBL Intensity", &settings.iblIntensity, 0.0f, 2.50f, "%.2f");
                        ImGui::TreePop();
                    }

                    ImGui::Checkbox("Translucency (Forward Glass)", &settings.enableTranslucency);

                    if (settings.neuralMode == NeuralMode::TemporalUpscale) {
                        ImGui::BeginDisabled();
                        bool dummy = true;
                        ImGui::Checkbox("Mobile TAA (Handled by NSS)", &dummy);
                        ImGui::EndDisabled();
                    } else {
                        ImGui::Checkbox("Mobile TAA (YCoCg + Karis)", &settings.enableTaa);
                    }

                    ImGui::Separator();
                    ImGui::Checkbox("Post-Processing", &settings.enablePostProcess);
                    if (settings.enablePostProcess && ImGui::TreeNodeEx("Post-Process Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
                        ImGui::Checkbox("Mobile Bloom (1/4 Res)", &settings.enableBloom);
                        if (settings.enableBloom) {
                            ImGui::SliderFloat("Bloom Thresh", &settings.bloomThreshold, 0.5f, 3.0f, "%.2f");
                            ImGui::SliderFloat("Bloom Gain", &settings.bloomIntensity, 0.0f, 1.5f, "%.2f");
                        }
                        const char* tmNames[] = {"ACES Filmic (UE)", "Khronos Neutral (URP)", "Reinhard", "None (Linear)"};
                        int tm = static_cast<int>(settings.tonemapMode);
                        if (ImGui::Combo("Tonemap", &tm, tmNames, 4)) {
                            settings.tonemapMode = static_cast<TonemapMode>(tm);
                        }
                        ImGui::SliderFloat("Exposure", &settings.exposure, 0.25f, 2.5f, "%.2f");
                        ImGui::Checkbox("Vignette", &settings.enableVignette);
                        ImGui::TreePop();
                    }
                    ImGui::EndTabItem();
                }

                // ---------------- TAB 2: NEURAL (NPU GI, Upscale & Weights) ----------------
                if (ImGui::BeginTabItem("Neural")) {
                    // 1. NPU-Accelerated Neural Global Illumination (with GPU Fallback)
                    if (ImGui::CollapsingHeader("Neural GI (NPU + GPU Fallback)", ImGuiTreeNodeFlags_DefaultOpen)) {
                        const char* giModes[] = {"Off (Direct Light Only)", "Analytic Ambient (Baseline)", "Neural GI (Multi-Bounce)"};
                        int gMode = static_cast<int>(settings.giMode);
                        if (ImGui::Combo("GI Mode", &gMode, giModes, 3)) {
                            settings.giMode = static_cast<GiMode>(gMode);
                            settings.qualityPreset = MobileQualityPreset::Custom;
                        }
                        if (settings.giMode == GiMode::NeuralGi) {
                            ImGui::SliderFloat("GI Intensity", &settings.giIntensity, 0.0f, 2.5f, "%.2f");
                            const char* backendItems[] = {
                                "Auto (NPU -> GPU Fallback)",
                                "Force GPU Compute Fallback",
                                "ONNX DirectML (PC NPU/GPU)",
                                "ONNX CPU (PC Reference)",
                                "Qualcomm QNN HTP (Android)",
                                "MediaTek NeuroPilot (Android)",
                                "Apple CoreML (iOS)",
                                "Android NNAPI (Hardware NPU)"
                            };
                            ImGui::Combo("GI Backend", &settings.giBackendPref, backendItems, 8);
                            const char* giScaleItems[] = {
                                "High (1/2 Res, max 320w)",
                                "Medium (1/3 Res, max 224w)",
                                "Low (1/4 Res, max 160w)"
                            };
                            if (ImGui::Combo("GI Grid Scale", &settings.giGridScaleMode, giScaleItems, 3)) {
                                settings.qualityPreset = MobileQualityPreset::Custom;
                            }
                            if (ImGui::Checkbox("INT8 UV2 Lightmap (50% VRAM)", &settings.giUseInt8Lightmap)) {
                                settings.qualityPreset = MobileQualityPreset::Custom;
                            }
                            ImGui::Checkbox("Async Pipelined NPU", &settings.giAsyncPipelined);
                            ImGui::SameLine();
                            ImGui::Checkbox("A/B: Direct vs GI", &settings.giShowBaselineSplit);
                            if (device.GetCaps().supportsFloat16) {
                                ImGui::Checkbox("FP16 GPU Compute (f16vec4)", &settings.useFp16Hint);
                            }

                            if (settings.scenePreset == ScenePreset::SponzaAtrium_MultiLight) {
                                drawTodSection("NeuralTod", false);
                            }

                            if (!t.giSceneSupported) {
                                ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f),
                                                   "Scene uses Studio IBL (switch to Cornell / Sponza for Neural GI)");
                            } else {
                                ImVec4 badgeCol = t.giStats.usingHardwareNpu
                                                      ? ImVec4(0.35f, 0.95f, 0.55f, 1.0f)
                                                      : (t.giStats.usingExternalRuntime
                                                             ? ImVec4(0.95f, 0.85f, 0.40f, 1.0f)
                                                             : ImVec4(0.45f, 0.80f, 1.00f, 1.0f));
                                ImGui::TextColored(badgeCol, "Active: %s%s",
                                                   NeuralBackendNameForGraphics(t.giStats.activeBackend, device.GetBackend()),
                                                   t.giStats.usingHardwareNpu ? " [HW NPU]" : (t.giStats.usingExternalRuntime ? " [Ext RT]" : ""));
                                if (!t.giStats.activeDeviceDetail.empty()) {
                                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.55f, 0.98f, 0.72f, 1.0f));
                                    ImGui::TextWrapped("Device: %s", t.giStats.activeDeviceDetail.c_str());
                                    ImGui::PopStyleColor();
                                }
                                if (t.giStats.usingExternalRuntime) {
                                    ImGui::Text("Ext Infer: %.2f ms (avg %.2f ms) | Grid %ux%u | Ver %llu",
                                                t.giStats.lastInferMs, t.giStats.avgInferMs,
                                                t.giStats.gridWidth, t.giStats.gridHeight,
                                                static_cast<unsigned long long>(t.giStats.lightingVersion));
                                } else {
                                    ImGui::Text("GPU %s Grid %ux%u | Ver %llu",
                                                t.giStats.usingFp16Compute ? "FP16" : "FP32",
                                                t.giStats.gridWidth, t.giStats.gridHeight,
                                                static_cast<unsigned long long>(t.giStats.lightingVersion));
                                }
                                if (!t.giStats.tensorMemoryPath.empty()) {
                                    ImVec4 memCol = t.giStats.usingZeroCopy
                                                        ? ImVec4(0.35f, 0.98f, 0.65f, 1.0f)
                                                        : ImVec4(0.70f, 0.76f, 0.84f, 1.0f);
                                    ImGui::PushStyleColor(ImGuiCol_Text, memCol);
                                    ImGui::TextWrapped("Tensor I/O: %s", t.giStats.tensorMemoryPath.c_str());
                                    ImGui::PopStyleColor();
                                }
                                if (t.giHasUv2Lightmap && t.giLightmapRes > 0) {
                                    ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.85f, 1.0f),
                                                       "Spatial: UV2 %ux%u %s (%.0f KiB) + Probe",
                                                       t.giLightmapRes, t.giLightmapRes,
                                                       t.giUsingInt8Lightmap ? "INT8" : "FP16",
                                                       t.giLightmapVramKb);
                                } else {
                                    ImGui::TextDisabled("Spatial: 3D Tri-Plane 64x64");
                                }
                                if (!t.giStats.fallbackReason.empty()) {
                                    ImGui::TextDisabled("%s", t.giStats.fallbackReason.c_str());
                                }
                            }
                        }
                    }

                    ImGui::Separator();
                    ImGuiTreeNodeFlags texFlags = t.texLab.active ? ImGuiTreeNodeFlags_DefaultOpen : 0;
                    if (ImGui::CollapsingHeader("Texture Compression (ASTC vs NTC)", texFlags)) {
                        if (!t.texLab.active) {
                            ImGui::TextDisabled("12x CC0 PBR Lab (Metal/Plastic/Wood/Brick/Fabric/Leather)");
                            if (ImGui::Button("Open Texture Compression Lab (Key 5)")) {
                                settings.scenePreset = ScenePreset::TextureCompressionLab;
                                settings.requestSceneSwitch = true;
                            }
                        } else {
                            const char* texModes[] = {
                                "Uncompressed RGBA8 (128 bpp Ref)",
                                "ASTC 4x4 (HW Mobile | 32.0 bpp)",
                                "ASTC 6x6 (HW Mobile | 14.3 bpp)",
                                "ASTC 8x8 (HW Mobile | 8.0 bpp)",
                                "NTC-Streaming (Raw Cache | 160 MiB)",
                                "NTC-Transcode (HW ETC2/BC | 32 MiB)",
                                "NTC-Inline (Zero-Cache | 7.17 MiB Act)"
                            };
                            int tmIdx = std::clamp(static_cast<int>(settings.texCompressionMode), 0, 6);
                            if (ImGui::Combo("Tex Mode", &tmIdx, texModes, 7)) {
                                settings.texCompressionMode = static_cast<TextureCompressionMode>(tmIdx);
                            }
                            ImGui::Checkbox("Production Budget Mode (Zero-Residual VRAM)", &settings.texBudgetMode);
                            const bool isNtcAny =
                                (settings.texCompressionMode == TextureCompressionMode::NtcStreaming ||
                                 settings.texCompressionMode == TextureCompressionMode::NtcTranscode ||
                                 settings.texCompressionMode == TextureCompressionMode::NtcInline);
                            if (isNtcAny) {
                                const char* bitrateTiers[] = {
                                    "Medium (4.78 bpp INT4 | Balanced 7.2 MiB)",
                                    "High   (9.53 bpp INT8 | Hero HQ 14.3 MiB)",
                                    "Low    (2.40 bpp INT8 | Props 3.6 MiB)",
                                    "Mixed  (MOBA: 4 HQ + 4 Med + 4 Low, 1 NPU)"
                                };
                                int btIdx = std::clamp(static_cast<int>(settings.ntcBitrateTier), 0, 3);
                                if (ImGui::Combo("Bitrate Tier", &btIdx, bitrateTiers, 4)) {
                                    settings.ntcBitrateTier = static_cast<NtcBitrateTier>(btIdx);
                                }
                            }
                            const bool isNtcCacheMode =
                                (settings.texCompressionMode == TextureCompressionMode::NtcStreaming ||
                                 settings.texCompressionMode == TextureCompressionMode::NtcTranscode);
                            if (isNtcCacheMode) {
                                const char* ntcBackends[] = {
                                    "Auto (NPU -> GPU FP16 Fallback)",
                                    "GPU Compute FP16 (No-NPU Mobile)",
                                    "NPU Single-Graph (NNAPI/DirectML)",
                                    "GPU Compute FP32 (Reference)"
                                };
                                ImGui::Combo("NTC Backend", &settings.ntcBackendPref, ntcBackends, 4);

                                const bool isTranscode = (settings.texCompressionMode == TextureCompressionMode::NtcTranscode);
                                const char* ntcTiersStream[] = {
                                    "Flagship (1024px Mip0 | 160 MiB Cache)",
                                    "Low-End  (512px Mip1  |  40 MiB, 4x Fast)",
                                    "UltraLow (256px Mip2  |  10 MiB, 16x Fast)"
                                };
                                const char* ntcTiersTrans[] = {
                                    "Flagship (1024px Mip0 |  32 MiB HW Cache)",
                                    "Low-End  (512px Mip1  |   8 MiB, 4x Fast)",
                                    "UltraLow (256px Mip2  |   2 MiB, 16x Fast)"
                                };
                                if (ImGui::Combo("Unified Mip Cap", &settings.ntcTargetMip,
                                                 isTranscode ? ntcTiersTrans : ntcTiersStream, 3)) {
                                    settings.qualityPreset = MobileQualityPreset::Custom;
                                }
                                if (ImGui::Button(isTranscode ? "Benchmark Decode + HW Transcode (12 Mats)"
                                                              : "Benchmark Pre-Decode (12 Mats)")) {
                                    settings.requestNtcBenchmark = true;
                                }
                            } else if (settings.texCompressionMode == TextureCompressionMode::NtcInline) {
                                const bool fast32Avail = device.GetCaps().supportsFloat16 && settings.useFp16Hint &&
                                                         t.texLab.ntcStats.hasFast32Weights;
                                if (!fast32Avail) ImGui::BeginDisabled();
                                ImGui::Checkbox("Fast 32-Wide Mobile MLP (4.67x Fewer MACs)", &settings.ntcInlineFast32);
                                if (!fast32Avail) {
                                    ImGui::EndDisabled();
                                    ImGui::TextDisabled("Requires FP16 + ntc_shared_decoder_fast32.mnrw");
                                }
                            }
                            if (settings.renderScale < 0.99f) {
                                ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.25f, 1.0f),
                                                   "Note: %.2fx scale blurs fine ASTC/NTC detail!", settings.renderScale);
                                if (ImGui::Button("Switch to 1.00x Native for Pixel Inspection")) {
                                    settings.renderScale = 1.0f;
                                }
                            }
                            bool splitOn = (settings.debugView == DebugViewMode::SplitCompare);
                            if (ImGui::Checkbox("A/B Split: Raw Left vs Compressed Right", &splitOn)) {
                                settings.texSplitCompare = splitOn;
                                settings.debugView = splitOn ? DebugViewMode::SplitCompare : DebugViewMode::FinalComposite;
                            }
                            bool errOn = (settings.debugView == DebugViewMode::CompressionError);
                            if (ImGui::Checkbox("Compression Error Heatmap (10x)", &errOn)) {
                                settings.debugView = errOn ? DebugViewMode::CompressionError : DebugViewMode::FinalComposite;
                            }
                            ImGui::SliderFloat("Normal Map Strength", &settings.normalMapStrength, 0.0f, 2.0f, "%.2f");

                            const auto& mb = t.texLab.memBreakdown;
                            const double toMiB = 1.0 / (1024.0 * 1024.0);
                            ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.85f, 1.0f),
                                               "%u/%u %upx PBR | Dist %.2f MiB | %.2f bpp",
                                               mb.loadedMaterialCount, mb.expectedMaterialCount,
                                               t.texLab.resolution, t.texLab.diskMb, t.texLab.avgBppWithMips);
                            if (mb.residentNpuSlotsBytes > 0) {
                                ImGui::Text("Resident VRAM: %.2f MiB (Lat %.2f + Cache %.2f + Npu %.2f + RefRaw %.2f)",
                                            mb.totalResidentTexLabVramBytes * toMiB,
                                            mb.activeLatentWeightsBytes * toMiB,
                                            mb.decodedCacheVramBytes * toMiB,
                                            mb.residentNpuSlotsBytes * toMiB,
                                            mb.referenceRawVramBytes * toMiB);
                            } else {
                                ImGui::Text("Resident VRAM: %.2f MiB (Lat %.2f + Cache %.2f + RefRaw %.2f)",
                                            mb.totalResidentTexLabVramBytes * toMiB,
                                            mb.activeLatentWeightsBytes * toMiB,
                                            mb.decodedCacheVramBytes * toMiB,
                                            mb.referenceRawVramBytes * toMiB);
                            }
                            const bool isAnyNtc =
                                (settings.texCompressionMode == TextureCompressionMode::NtcStreaming ||
                                 settings.texCompressionMode == TextureCompressionMode::NtcTranscode ||
                                 settings.texCompressionMode == TextureCompressionMode::NtcInline);
                            if (isAnyNtc && t.texLab.ntcStats.valid) {
                                const auto& ntc = t.texLab.ntcStats;
                                ImVec4 bCol = (ntc.usingHardwareNpu || ntc.isInlineZeroCache)
                                                  ? ImVec4(0.35f, 0.95f, 0.55f, 1.0f)
                                                  : ImVec4(0.45f, 0.82f, 1.00f, 1.0f);
                                ImGui::TextColored(bCol, "Backend: %s", ntc.activeBackendName.c_str());
                                if (ntc.isInlineZeroCache) {
                                    ImGui::Text("Pre-Decode: N/A (Zero-Cache) | Asset Init: %.1f ms", ntc.assetInitMs);
                                    ImGui::Text("Active NTC SSBOs: %.2f MiB | %s",
                                                mb.activeLatentWeightsBytes * toMiB, ntc.transcodeFormatName.c_str());
                                } else if (ntc.isHardwareCompressedCache) {
                                    if (ntc.hasStageBreakdown && ntc.stageTimingFromGpuTimestamps) {
                                        ImGui::Text("Pre-Bake: %.1f ms wall (GPU-TS Dec %.1f + Mip %.1f + HW %.1f ms)",
                                                    ntc.totalDecodeMs, ntc.decodeOnlyMs, ntc.mipGenOnlyMs, ntc.transcodeOnlyMs);
                                    } else if (ntc.hasStageBreakdown && ntc.npuGpuOverlapped) {
                                        ImGui::Text("Pre-Bake: %.1f ms wall (NPU+GPU Overlapped | NPU %.1f + Tail %.1f ms)",
                                                    ntc.totalDecodeMs, ntc.npuInferMs, ntc.transcodeOnlyMs);
                                    } else if (ntc.hasStageBreakdown) {
                                        ImGui::Text("Pre-Bake: %.1f ms wall (NPU %.1f + Tail %.1f ms)",
                                                    ntc.totalDecodeMs, ntc.decodeOnlyMs, ntc.transcodeOnlyMs);
                                    } else {
                                        ImGui::Text("Pre-Bake: %.1f ms wall (stage breakdown N/A: fused batch)",
                                                    ntc.totalDecodeMs);
                                    }
                                    if (ntc.usingNpu) {
                                        ImGui::Text("Ext Infer (%u tiles): %.1f ms | %s",
                                                    ntc.totalTiles, ntc.npuInferMs, ntc.tensorMemoryPath.c_str());
                                    }
                                    ImGui::Text("HW Cache: %.2f MiB (%s) | PeakTmp: %.1f MiB%s",
                                                mb.decodedCacheVramBytes * toMiB, ntc.transcodeFormatName.c_str(),
                                                mb.transientPeakVramBytes * toMiB,
                                                ntc.postBakeLatentsReleased ? " | Latents Freed" : "");
                                } else {
                                    if (ntc.hasStageBreakdown && ntc.stageTimingFromGpuTimestamps) {
                                        ImGui::Text("Pre-Decode: %.1f ms wall (GPU-TS Dec %.1f + Mip %.1f ms)",
                                                    ntc.totalDecodeMs, ntc.decodeOnlyMs, ntc.mipGenOnlyMs);
                                    } else {
                                        ImGui::Text("Pre-Decode (12 mats): %.1f ms (%.2f ms/mat | %.0f MPix/s)",
                                                    ntc.totalDecodeMs, ntc.avgPerMaterialMs, ntc.throughputMPixPerSec);
                                    }
                                    if (ntc.usingNpu) {
                                        ImGui::Text("Ext Infer (%u tiles): %.1f ms | %s",
                                                    ntc.totalTiles, ntc.npuInferMs, ntc.tensorMemoryPath.c_str());
                                    }
                                }
                                if (!ntc.fallbackReason.empty()) {
                                    ImGui::TextDisabled("%s", ntc.fallbackReason.c_str());
                                }
                            } else {
                                ImGui::Text("Format: %s | Load: %.1f ms",
                                            t.texLab.nativeHardwareCompressed ? "Native HW ASTC" : "RGBA8 / Bit-Exact Preview",
                                            t.texLab.loadTimeMs);
                            }
                            if (settings.texCompressionMode == TextureCompressionMode::Uncompressed) {
                                ImGui::TextDisabled("Ground Truth: Lossless CC0 Reference");
                            } else if (t.texLab.metricsMeasured) {
                                ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.40f, 1.0f),
                                                   "%s: Alb %.2f dB | Nor %.2f deg | ORM %.2f dB",
                                                   t.texLab.metricsLabel.c_str(),
                                                   t.texLab.avgAlbedoPsnrDb, t.texLab.avgNormalAngErrDeg, t.texLab.avgOrmPsnrDb);
                            } else {
                                ImGui::TextColored(ImVec4(1.0f, 0.72f, 0.35f, 1.0f),
                                                   "%s: Offline PSNR Unmeasured (use Split/Heatmap)",
                                                   t.texLab.metricsLabel.c_str());
                                if (t.texLab.hasPreTranscodeSourceMetrics) {
                                    ImGui::TextDisabled("Pre-Transcode Src: Alb %.2f dB | Nor %.2f deg | ORM %.2f dB",
                                                        t.texLab.preTranscodeAlbPsnrDb, t.texLab.preTranscodeNorAngDeg, t.texLab.preTranscodeOrmPsnrDb);
                                }
                            }
                            if (isAnyNtc && t.texLab.hasAstc10x10Ref) {
                                ImGui::TextDisabled("Near-Bitrate Ref [ASTC 10x10 5.21 bpp]: Alb %.2f | Nor %.2f | ORM %.2f",
                                                    t.texLab.astc10AlbPsnrDb, t.texLab.astc10NorAngDeg, t.texLab.astc10OrmPsnrDb);
                            }
                            if (ImGui::TreeNode("12-Material Quality Breakdown")) {
                                if (!t.texLab.metricsMeasured) {
                                    if (t.texLab.hasPreTranscodeSourceMetrics) {
                                        ImGui::TextDisabled("Showing pre-transcode NTC-64 source metrics (post-HW block loss unmeasured offline):");
                                    } else {
                                        ImGui::TextDisabled("Offline metrics unavailable for this path:");
                                    }
                                }
                                for (size_t mi = 0; mi < t.texLab.materials.size(); ++mi) {
                                    const auto& ms = t.texLab.materials[mi];
                                    ImGui::Text("%02zu %-17s [%-7s] Alb%.1f Nor%.2f ORM%.1f",
                                                mi, ms.displayName.substr(0, 17).c_str(), ms.category.c_str(),
                                                ms.albedoPsnrDb, ms.normalAngErrDeg, ms.ormPsnrDb);
                                }
                                ImGui::TreePop();
                            }
                        }
                    }

                    ImGui::Separator();
                    const char* neuralModes[] = {
                        "Off (Standard Hardware Upscale)",
                        "Temporal Neural Upscale (NSS)",
                        "Inline Material / Post MLP"
                    };
                    int nMode = static_cast<int>(settings.neuralMode);
                    if (ImGui::Combo("Upscale / Post", &nMode, neuralModes, 3)) {
                        settings.neuralMode = static_cast<NeuralMode>(nMode);
                    }

                    ImGui::Checkbox("Halton(2,3) Jitter", &settings.enableJitter);
                    ImGui::Checkbox("Negative Mip Bias (log2)", &settings.enableNegativeMipBias);
                    ImGui::SliderFloat("Neural Strength", &settings.neuralStrength, 0.0f, 2.0f, "%.2f");
                    ImGui::SliderFloat("Temporal Blend", &settings.temporalBlend, 0.0f, 0.96f, "%.2f");

                    ImGui::Separator();
                    if (ImGui::Button("Hot-Reload .onnx / .mnrw Models")) {
                        settings.requestWeightReload = true;
                    }
                    ImGui::EndTabItem();
                }

                // ---------------- TAB 3: SCENE & CAMERA ----------------
                if (ImGui::BeginTabItem("Scene")) {
                    const char* sceneLabels[6] = {
                        kBuiltInScenes[0].displayName,
                        kBuiltInScenes[1].displayName,
                        kBuiltInScenes[2].displayName,
                        kBuiltInScenes[3].displayName,
                        kBuiltInScenes[4].displayName,
                        kBuiltInScenes[5].displayName
                    };
                    int sIdx = (curBuiltInIdx >= 0) ? curBuiltInIdx : 0;
                    if (ImGui::Combo("Scene Preset", &sIdx, sceneLabels, kBuiltInSceneCount)) {
                        settings.scenePreset = kBuiltInScenes[std::clamp(sIdx, 0, kBuiltInSceneCount - 1)].preset;
                        settings.requestSceneSwitch = true;
                    }
                    if (settings.scenePreset == ScenePreset::CustomGltf) {
                        ImGui::TextDisabled("Active Custom glTF: %s", t.sceneName.c_str());
                    }

                    ImGui::Separator();
                    drawTodSection("SceneTod", true);

                    ImGui::Separator();
                    const char* camModes[] = {"UE FreeFly (RMB/LMB Look + WASD)", "Orbit (LMB Orbit / RMB Look)"};
                    int cMode = static_cast<int>(settings.cameraMode);
                    if (ImGui::Combo("Camera Mode", &cMode, camModes, 2)) {
                        settings.cameraMode = static_cast<CameraMode>(cMode);
                    }
                    if (ImGui::Button("Reset / Focus View (F)")) {
                        settings.requestCameraReset = true;
                    }
                    ImGui::Checkbox("Animate Scene", &settings.animateScene);
                    ImGui::SameLine();
                    ImGui::Checkbox("Auto-Orbit", &settings.autoOrbitCamera);

                    if (!mIsMobileUi) {
                        ImGui::Separator();
                        ImGui::TextWrapped("UE Controls: RMB/LMB Look | Alt+LMB Orbit | Alt+RMB Zoom | MMB Pan | WASD+QE Fly (Shift Fast) | RMB+Wheel Speed | F Focus");
                        ImGui::TextDisabled("Hotkeys: 1-6 Scene | V Split | Z Loupe | H HUD");
                    } else {
                        ImGui::Separator();
                        ImGui::TextDisabled("Touch: Left Pad = Walk | Right Screen = Look");
                    }
                    ImGui::EndTabItem();
                }

                // ---------------- TAB 4: DEBUG, PROFILER & EXPORT ----------------
                if (ImGui::BeginTabItem("Debug")) {
                    const char* debugViewLabels[] = {
                        "Final Composite",
                        "A/B Split (Baseline | Resolved)",
                        "Low-Res Scene Color",
                        "G-Buffer: Albedo",
                        "G-Buffer: World Normal",
                        "G-Buffer: Roughness",
                        "G-Buffer: Motion Vectors",
                        "G-Buffer: Reversed-Z Depth",
                        "Error Heatmap (|Resolved - Base|)",
                        "Indirect GI Only (Neural GI)",
                        "Ambient Occlusion (Mobile GTAO)",
                        "Specular IBL (Mobile Split-Sum)",
                        "Compression Error Heatmap (TexLab)"
                    };
                    int dView = static_cast<int>(settings.debugView);
                    if (ImGui::Combo("View Mode", &dView, debugViewLabels, 13)) {
                        settings.debugView = static_cast<DebugViewMode>(dView);
                        if (debugViews) debugViews->ClearSelection();
                    }
                    if (debugViews) {
                        const auto& names = debugViews->GetKnownViewNames();
                        if (!names.empty()) {
                            const std::string& curSel = debugViews->GetSelectedName();
                            const char* preview = curSel.empty() ? "<Built-in View>" : curSel.c_str();
                            if (ImGui::BeginCombo("Custom View", preview)) {
                                if (ImGui::Selectable("<Built-in View>", curSel.empty())) {
                                    debugViews->ClearSelection();
                                }
                                for (const auto& n : names) {
                                    const bool sel = (curSel == n);
                                    if (ImGui::Selectable(n.c_str(), sel)) {
                                        debugViews->Select(n);
                                    }
                                    if (sel) ImGui::SetItemDefaultFocus();
                                }
                                ImGui::EndCombo();
                            }
                        }
                    }
                    if (settings.debugView == DebugViewMode::SplitCompare) {
                        ImGui::SliderFloat("Split Wipe", &settings.splitPosition, 0.0f, 1.0f);
                    }
                    ImGui::Checkbox("Zoom Loupe (Z)", &settings.enableLoupe);
                    if (settings.enableLoupe) {
                        if (!mIsMobileUi) {
                            ImGui::SameLine();
                            ImGui::Checkbox("Follow Mouse", &settings.loupeFollowMouse);
                        }
                        ImGui::SliderFloat("Loupe Zoom", &settings.loupeZoom, 2.0f, 8.0f, "%.1fx");
                    }

                    if (ImGui::CollapsingHeader("Per-Pass GPU Timings", ImGuiTreeNodeFlags_DefaultOpen)) {
                        ImGui::Text("Total GPU: %.3f ms (CPU %.2f ms)", t.gpuTotalMs, t.cpuFrameMs);
                        for (const auto& p : t.passTimings) {
                            ImGui::Text("  %-26s %.3f ms", p.name.c_str(), p.avgGpuMs);
                        }
                    }

                    if (ImGui::CollapsingHeader("Hardware & NPU Capabilities")) {
                        const auto& caps = device.GetCaps();
                        ImGui::TextWrapped("%s [%s]", caps.deviceName.c_str(), caps.vendorName.c_str());
                        ImGui::Text("TBDR=%s | Subgroup=%u", caps.isMobileTileBased ? "YES" : "NO", caps.subgroupSize);
                        ImGui::Text("FP16=%d INT8=%d 16BitBuf=%d", caps.supportsFloat16, caps.supportsInt8, caps.supportsStorage16Bit);
                        ImGui::Text("CoopMat=%d CoopVec=%d ARM_Graph=%d",
                                    caps.supportsCooperativeMatrix, caps.supportsCooperativeVector, caps.supportsArmDataGraph);
                        ImGui::Text("ZeroCopy: AHB=%d ForeignQ=%d HostExt=%d | ASTC=%d ETC2=%d BC=%d",
                                    caps.supportsAndroidHardwareBuffer, caps.supportsExternalMemoryForeign,
                                    caps.supportsExternalMemoryHost, caps.supportsAstcLdr,
                                    caps.supportsEtc2, caps.supportsBc);
                        if (!t.runtimeProbes.empty()) {
                            ImGui::Separator();
                            ImGui::TextDisabled("NPU / Neural Runtimes:");
                            for (const auto& rp : t.runtimeProbes) {
                                ImGui::TextColored(rp.available ? ImVec4(0.35f, 0.92f, 0.55f, 1.0f) : ImVec4(0.65f, 0.65f, 0.68f, 1.0f),
                                                   "  [%s] %s", rp.available ? "OK" : "--", rp.name.c_str());
                            }
                        }
                    }

                    ImGui::Separator();
                    if (ImGui::Button("Dump G-Buffer Dataset")) settings.requestDatasetDump = true;
                    ImGui::SameLine();
                    if (ImGui::Button("Screenshot PNG")) settings.requestScreenshot = true;
                    ImGui::EndTabItem();
                }

                // ---------------- TAB 5: DYNAMIC GI LAB (Streamlined Controls + Collapsed Research Drawer) ----------------
                const bool isInLabNow = (labControls != nullptr && settings.scenePreset == ScenePreset::DynamicGiLab);
                const ImGuiTabItemFlags labTabFlags = (!mWasInLabScene && isInLabNow) ? ImGuiTabItemFlags_SetSelected : 0;
                if (isInLabNow && ImGui::BeginTabItem("GI Lab", nullptr, labTabFlags)) {
                    auto pillBtn = [](const char* label, bool active) -> bool {
                        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.52f, 0.86f, 1.0f));
                        const bool clicked = ImGui::Button(label);
                        if (active) ImGui::PopStyleColor();
                        return clicked;
                    };

                    // 1. GI Solver (3 clean one-tap pills)
                    ImGui::TextDisabled("GI Solver");
                    if (pillBtn("Off", labControls->solver == LabSolverMode::None))     labControls->solver = LabSolverMode::None;
                    ImGui::SameLine();
                    if (pillBtn("B3", labControls->solver == LabSolverMode::B3))        labControls->solver = LabSolverMode::B3;
                    ImGui::SameLine();
                    if (pillBtn("N3_GNN", labControls->solver == LabSolverMode::N3Gnn)) labControls->solver = LabSolverMode::N3Gnn;

                    // 2. View Mode (4 clean one-tap pills)
                    ImGui::TextDisabled("View");
                    if (pillBtn("Final", labControls->inspectMode == LabInspectMode::LitFinal))           labControls->inspectMode = LabInspectMode::LitFinal;
                    ImGui::SameLine();
                    if (pillBtn("Direct", labControls->inspectMode == LabInspectMode::DirectD))           labControls->inspectMode = LabInspectMode::DirectD;
                    ImGui::SameLine();
                    if (pillBtn("GI Only", labControls->inspectMode == LabInspectMode::IndirectG))        labControls->inspectMode = LabInspectMode::IndirectG;
                    ImGui::SameLine();
                    if (pillBtn("Split", labControls->inspectMode == LabInspectMode::SplitDirectGi))      labControls->inspectMode = LabInspectMode::SplitDirectGi;
                    if (labControls->inspectMode == LabInspectMode::SplitDirectGi) {
                        ImGui::SliderFloat("Split Wipe", &settings.splitPosition, 0.0f, 1.0f);
                    }

                    // 3. Curated Demo Presets (6 signature showcases instead of 22 raw benchmark IDs)
                    struct QuickLabPreset { const char* id; const char* label; };
                    static constexpr QuickLabPreset kQuickPresets[] = {
                        {"door",     "Sliding Door"},
                        {"color",    "Color Bleed (Red/Green)"},
                        {"mix",      "Dual Light + Props"},
                        {"spot",     "Spot Light"},
                        {"maze",     "Maze Partition"},
                        {"off-open", "Indirect Room (No Direct)"},
                    };
                    const char* curPresetLabel = labControls->caseName.c_str();
                    for (const auto& qp : kQuickPresets) {
                        if (labControls->caseName == qp.id) { curPresetLabel = qp.label; break; }
                    }
                    if (ImGui::BeginCombo("Demo", curPresetLabel)) {
                        for (const auto& qp : kQuickPresets) {
                            const bool sel = (labControls->caseName == qp.id);
                            if (ImGui::Selectable(qp.label, sel)) {
                                labControls->caseName = qp.id;
                                labControls->manualOverride = false;
                                labControls->playing = true;
                                labControls->requestReset = true;
                            }
                            if (sel) ImGui::SetItemDefaultFocus();
                        }
                        ImGui::EndCombo();
                    }

                    // 4. Playback + Direct Door Slider + Free Camera
                    if (ImGui::Button(labControls->playing ? "Pause" : "Play")) {
                        labControls->playing = !labControls->playing;
                        if (labControls->playing) labControls->manualOverride = false;
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Reset")) {
                        labControls->requestReset = true;
                    }
                    ImGui::SameLine();
                    bool freeCam = !labControls->lockCamera;
                    if (ImGui::Checkbox("Free Cam", &freeCam)) {
                        labControls->lockCamera = !freeCam;
                    }
                    if (labControls->solver != LabSolverMode::None) {
                        ImGui::SameLine();
                        ImGui::Checkbox("Glossy GI", &labControls->glossyIndirect);
                        if (labControls->glossyIndirect) {
                            ImGui::SliderFloat("Roughness", &labControls->glossyRoughness, 0.06f, 0.95f, "%.2f");
                        }
                    }

                    float doorVal = labControls->manualOverride
                        ? labControls->manualDoorOpen
                        : (t.labState ? static_cast<float>(t.labState->doorOpen) : labControls->manualDoorOpen);
                    if (ImGui::SliderFloat("Door Open", &doorVal, 0.0f, 1.0f, "%.2f")) {
                        labControls->manualDoorOpen = doorVal;
                        labControls->manualOverride = true;
                        labControls->playing = false;
                    }

                    ImGui::Separator();

                    // 5. All Calibration / Debug / Benchmark Controls tucked cleanly into 1 collapsed drawer
                    if (ImGui::CollapsingHeader("Advanced / Research")) {
                        const auto& allCases = GetSupportedLabCaseNames();
                        if (ImGui::BeginCombo("All Cases", labControls->caseName.c_str())) {
                            for (const auto& cname : allCases) {
                                const bool sel = (cname == labControls->caseName);
                                if (ImGui::Selectable(cname.c_str(), sel)) {
                                    labControls->caseName = cname;
                                    labControls->manualOverride = false;
                                    labControls->requestReset = true;
                                }
                                if (sel) ImGui::SetItemDefaultFocus();
                            }
                            ImGui::EndCombo();
                        }

                        int lf = static_cast<int>(labControls->logicalFrame);
                        if (ImGui::SliderInt("Frame", &lf, 0, static_cast<int>(LabControls::kSequenceLength - 1))) {
                            labControls->playing = false;
                            labControls->logicalFrame = static_cast<uint32_t>(std::clamp(lf, 0, static_cast<int>(LabControls::kSequenceLength - 1)));
                        }
                        if (ImGui::SmallButton("-1")) { labControls->playing = false; labControls->requestStepDelta = -1; }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("+1")) { labControls->playing = false; labControls->requestStepDelta = +1; }
                        ImGui::SameLine();
                        if (ImGui::SmallButton("Script Mode")) { labControls->manualOverride = false; }

                        if (labControls->solver != LabSolverMode::None) {
                            int anc = static_cast<int>(labControls->giAnchorCount);
                            if (ImGui::SliderInt("Live Anchors", &anc, 16, 256)) {
                                labControls->giAnchorCount = static_cast<uint32_t>(std::clamp(anc, 16, 256));
                            }
                            ImGui::Checkbox("Per-Stage GI Timings", &labControls->giDetailTimings);
                        }

                        if (ImGui::Checkbox("Maze Partition", &labControls->manualPartition)) labControls->manualOverride = true;
                        ImGui::SameLine();
                        if (ImGui::Checkbox("L0 Light", &labControls->manualLight0Enabled)) labControls->manualOverride = true;
                        if (labControls->manualLight0Enabled) {
                            if (ImGui::SliderFloat("L0 Scale", &labControls->manualLight0Scale, 0.0f, 3.0f, "%.2f")) labControls->manualOverride = true;
                            if (ImGui::DragFloat3("L0 Pos", &labControls->manualLight0Pos.x, 0.05f, -3.8f, 6.2f, "%.2f")) labControls->manualOverride = true;
                        }

                        const char* allInspNames[] = {
                            "Final rho*(D+G)", "Direct D", "Indirect G",
                            "Object ID", "World Normal", "Depth", "Albedo", "A/B Split",
                            "Indirect Dir (L1-SH)"
                        };
                        int im = static_cast<int>(labControls->inspectMode);
                        if (ImGui::Combo("Debug View", &im, allInspNames, 9)) {
                            labControls->inspectMode = static_cast<LabInspectMode>(std::clamp(im, 0, 8));
                        }
                        ImGui::Checkbox("Calibrate (Pure D)", &labControls->calibrateMode);
                        ImGui::SameLine();
                        ImGui::Checkbox("Cold History", &labControls->forceColdHistory);

                        if (ImGui::Button("Capture Frame")) {
                            labControls->requestCaptureFrame = true;
                        }
                        if (t.labState) {
                            ImGui::TextDisabled("f=%u u=%.2f objs=%zu lights=%zu key=0x%08llx",
                                                t.labState->logicalFrame, t.labState->doorOpen,
                                                t.labState->objects.size(), t.labState->lights.size(),
                                                static_cast<unsigned long long>(t.labState->worldKey & 0xFFFFFFFFull));
                        }
                    }
                    ImGui::EndTabItem();
                }
                mWasInLabScene = isInLabNow;

                // ---------------- TAB 6: PLUGGABLE RESEARCH MODULES & MEMORY LEDGER ----------------
                if (modules && !modules->GetModules().empty() && ImGui::BeginTabItem("Modules")) {
                    ModuleUiContext mCtx{};
                    mCtx.device = &device;
                    mCtx.settings = &settings;
                    mCtx.debugViews = debugViews;
                    mCtx.telemetry = frameTelemetry;
                    mCtx.uiScale = mUiScale;
                    modules->DrawAllUi(mCtx);

                    if (frameTelemetry && !frameTelemetry->GetMemoryEntries().empty()) {
                        ImGui::Separator();
                        if (ImGui::CollapsingHeader("Memory Ledger", ImGuiTreeNodeFlags_DefaultOpen)) {
                            for (const auto& me : frameTelemetry->GetMemoryEntries()) {
                                ImGui::Text("  %-18s [%-9s] %.2f MiB",
                                            me.owner.c_str(), me.category.c_str(),
                                            static_cast<double>(me.bytes) / (1024.0 * 1024.0));
                            }
                            ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.85f, 1.0f),
                                               "Tracked Total: %.2f MiB",
                                               static_cast<double>(frameTelemetry->GetTotalMemoryBytes()) / (1024.0 * 1024.0));
                        }
                    }
                    ImGui::EndTabItem();
                }

                ImGui::EndTabBar();
            }

            if (!t.statusBanner.empty()) {
                ImGui::Separator();
                ImGui::TextColored(ImVec4(0.55f, 0.95f, 0.65f, 1.0f), "%s", t.statusBanner.c_str());
            }
        }
        ImVec2 drawerPos = ImGui::GetWindowPos();
        ImVec2 drawerSize = ImGui::GetWindowSize();
        mWindowRects.push_back({drawerPos.x, drawerPos.y, drawerPos.x + drawerSize.x, drawerPos.y + drawerSize.y});
        ImGui::End();
    }
    if (settings.scenePreset != ScenePreset::DynamicGiLab || labControls == nullptr) {
        mWasInLabScene = false;
    }

    // =========================================================================
    // 3. Viewport Overlays (A/B Split Badges, Loupe Caption, Mobile Virtual Joystick)
    // =========================================================================
    ImDrawList* bg = ImGui::GetBackgroundDrawList();

    const bool labSplitActive = (settings.scenePreset == ScenePreset::DynamicGiLab && labControls != nullptr &&
                                 labControls->inspectMode == LabInspectMode::SplitDirectGi);

    auto getCompareLabels = [&](const char*& outLeft, const char*& outRight) {
        if (labSplitActive) {
            outLeft = "Direct Only";
            outRight = (labControls->solver == LabSolverMode::N3Gnn)
                           ? "Direct + N3_GNN GI"
                           : (labControls->solver == LabSolverMode::B3 ? "Direct + B3 GI" : "Direct Only (GI Off)");
            return;
        }
        const bool texCompare = t.texLab.active &&
                                (settings.texCompressionMode != TextureCompressionMode::Uncompressed);
        const bool giSplitActive = !texCompare && settings.giShowBaselineSplit &&
                                   settings.giMode == GiMode::NeuralGi;
        if (texCompare) {
            outLeft = "Uncompressed (128 bpp)";
            if (settings.texCompressionMode == TextureCompressionMode::Astc4x4) outRight = "ASTC 4x4 (32 bpp)";
            else if (settings.texCompressionMode == TextureCompressionMode::Astc6x6) outRight = "ASTC 6x6 (14.3 bpp)";
            else if (settings.texCompressionMode == TextureCompressionMode::Astc8x8) outRight = "ASTC 8x8 (8.0 bpp)";
            else if (settings.texCompressionMode == TextureCompressionMode::NtcStreaming) {
                if (settings.ntcTargetMip == 1) outRight = "NTC-Streaming 512px (40 MB)";
                else if (settings.ntcTargetMip == 2) outRight = "NTC-Streaming 256px (10 MB)";
                else outRight = "NTC-Streaming 1K (160 MB)";
            } else if (settings.texCompressionMode == TextureCompressionMode::NtcTranscode) {
                if (settings.ntcTargetMip == 1) outRight = "NTC-Transcode 512px (8 MB HW)";
                else if (settings.ntcTargetMip == 2) outRight = "NTC-Transcode 256px (2 MB HW)";
                else outRight = "NTC-Transcode 1K (32 MB HW)";
            } else if (settings.texCompressionMode == TextureCompressionMode::NtcInline) {
                outRight = t.texLab.ntcStats.usingFast32 ? "NTC-Inline 32w (7.1 MB)" : "NTC-Inline 64w (7.2 MB)";
            } else outRight = "NTC Compressed";
        } else if (giSplitActive) {
            outLeft = "Direct Only (No GI)";
            outRight = "With Neural GI";
        } else {
            outLeft = "Low-Res Input";
            outRight = (settings.neuralMode == NeuralMode::TemporalUpscale)
                           ? "Neural Upscale (NSS)"
                           : (settings.neuralMode == NeuralMode::InlineMaterialMlp
                                  ? "Inline Material / GI MLP"
                                  : (settings.enableTaa ? "Mobile TAA" : "Same (Select Compressed/NSS)"));
        }
    };

    if (settings.debugView == DebugViewMode::SplitCompare || labSplitActive) {
        const float splitX = w * settings.splitPosition;
        const float yTop = pad + barSize.y + 8.0f * mUiScale;

        const char* leftLabel = "";
        const char* rightLabel = "";
        getCompareLabels(leftLabel, rightLabel);

        ImVec2 lSz = ImGui::CalcTextSize(leftLabel);
        ImVec2 rSz = ImGui::CalcTextSize(rightLabel);
        ImU32 pillBg = IM_COL32(15, 20, 28, 195);

        ImVec2 lPos(splitX - lSz.x - pad * 1.6f, yTop);
        bg->AddRectFilled(ImVec2(lPos.x - pad * 0.5f, lPos.y - pad * 0.35f),
                          ImVec2(lPos.x + lSz.x + pad * 0.5f, lPos.y + lSz.y + pad * 0.35f), pillBg, 4.0f * mUiScale);
        bg->AddText(lPos, IM_COL32(235, 245, 255, 255), leftLabel);

        ImVec2 rPos(splitX + pad * 1.1f, yTop);
        bg->AddRectFilled(ImVec2(rPos.x - pad * 0.5f, rPos.y - pad * 0.35f),
                          ImVec2(rPos.x + rSz.x + pad * 0.5f, rPos.y + rSz.y + pad * 0.35f), pillBg, 4.0f * mUiScale);
        bg->AddText(rPos, IM_COL32(110, 235, 255, 255), rightLabel);
    }

    if (settings.enableLoupe) {
        const char* leftLabel = "";
        const char* rightLabel = "";
        getCompareLabels(leftLabel, rightLabel);
        char title[128];
        std::snprintf(title, sizeof(title), "%.0fx Twin Loupe:  LEFT = %s  |  RIGHT = %s",
                      settings.loupeZoom, leftLabel, rightLabel);
        ImVec2 sz = ImGui::CalcTextSize(title);
        ImVec2 pos(std::min(w * 0.64f, w - sz.x - pad), h * 0.58f - sz.y - pad * 1.1f);
        bg->AddRectFilled(ImVec2(pos.x - pad * 0.5f, pos.y - pad * 0.35f),
                          ImVec2(pos.x + sz.x + pad * 0.5f, pos.y + sz.y + pad * 0.35f),
                          IM_COL32(15, 20, 28, 215), 4.0f * mUiScale);
        bg->AddText(pos, IM_COL32(125, 240, 255, 255), title);
    }

    // Mobile Virtual Joystick visual pad (bottom-left resting ring or active floating thumb ring)
    if (t.joystick.showRestingPad || t.joystick.active) {
        ImVec2 center = t.joystick.active
                            ? ImVec2(t.joystick.originPx.x, t.joystick.originPx.y)
                            : ImVec2(w * 0.13f, h * 0.78f);
        ImVec2 knob = t.joystick.active
                          ? ImVec2(t.joystick.knobPx.x, t.joystick.knobPx.y)
                          : center;
        float radius = t.joystick.radiusPx > 10.0f ? t.joystick.radiusPx : (68.0f * mUiScale);

        bg->AddCircleFilled(center, radius, IM_COL32(20, 28, 38, t.joystick.active ? 110 : 65), 36);
        bg->AddCircle(center, radius, IM_COL32(150, 210, 240, t.joystick.active ? 190 : 100), 36, 2.0f * mUiScale);
        bg->AddCircleFilled(knob, radius * 0.38f, IM_COL32(120, 225, 255, t.joystick.active ? 210 : 120), 28);
    }
#else
    (void)device; (void)settings; (void)weights; (void)t; (void)labControls;
    (void)debugViews; (void)modules; (void)frameTelemetry;
#endif
}

void ImGuiOverlay::EndFrameAndRender(rhi::IRhiDevice& device, rhi::ICommandList& cmd) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    ImGui::Render();
    device.GetUiBackend().Render(cmd);
#else
    (void)device; (void)cmd;
#endif
}

void ImGuiOverlay::CancelFrame() {
#if defined(MNR_ENABLE_IMGUI)
    if (mInitialized) ImGui::EndFrame();
#endif
}

bool ImGuiOverlay::WantCaptureMouse() const {
#if defined(MNR_ENABLE_IMGUI)
    return mInitialized && ImGui::GetIO().WantCaptureMouse;
#else
    return false;
#endif
}

bool ImGuiOverlay::IsPointOverUi(float xPx, float yPx) const {
    if (!mInitialized) return false;
    for (const auto& r : mWindowRects) {
        if (xPx >= r.x0 && xPx <= r.x1 && yPx >= r.y0 && yPx <= r.y1) {
            return true;
        }
    }
    return false;
}

bool ImGuiOverlay::WantCaptureKeyboard() const {
#if defined(MNR_ENABLE_IMGUI)
    return mInitialized && ImGui::GetIO().WantCaptureKeyboard;
#else
    return false;
#endif
}

bool ImGuiOverlay::WantTextInput() const {
#if defined(MNR_ENABLE_IMGUI)
    return mInitialized && ImGui::GetIO().WantTextInput;
#else
    return false;
#endif
}

void ImGuiOverlay::ClearFocus() {
#if defined(MNR_ENABLE_IMGUI)
    if (mInitialized) {
        mRequestClearFocus = true;
    }
#endif
}

void ImGuiOverlay::SetViewportMouseCaptured(bool captured) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    ImGuiIO& io = ImGui::GetIO();
    if (captured) {
        io.ConfigFlags |= ImGuiConfigFlags_NoMouse;
    } else {
        io.ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
    }
#else
    (void)captured;
#endif
}

} // namespace mnr
