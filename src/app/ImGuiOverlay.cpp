#include "app/ImGuiOverlay.h"
#include "core/Log.h"
#include "neural/NeuralWeightBank.h"

#if defined(MNR_ENABLE_IMGUI)
#include <imgui.h>
#include <imgui_impl_vulkan.h>
#if defined(MNR_PLATFORM_DESKTOP)
#include <imgui_impl_glfw.h>
#include <GLFW/glfw3.h>
#elif defined(MNR_PLATFORM_ANDROID)
#include <imgui_impl_android.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace mnr {

#if defined(MNR_ENABLE_IMGUI)
static PFN_vkVoidFunction VolkImGuiLoader(const char* name, void* userData) {
    VkInstance instance = static_cast<VkInstance>(userData);
    return vkGetInstanceProcAddr(instance, name);
}

#if defined(MNR_ENABLE_IMGUI) && defined(_WIN32)
static bool FileExistsSimple(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}
#endif
#endif

bool ImGuiOverlay::Initialize(VulkanContext& ctx, VkRenderPass renderPass, uint32_t imageCount,
                              void* nativeWindowHandle, VkExtent2D displayExtent, bool isMobileUi) {
#if !defined(MNR_ENABLE_IMGUI)
    (void)ctx; (void)renderPass; (void)imageCount; (void)nativeWindowHandle; (void)displayExtent; (void)isMobileUi;
    return false;
#else
    if (ctx.IsHeadless()) return false;

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64}
    };
    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pci.maxSets = 64;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = poolSizes;
    MNR_VK_CHECK(vkCreateDescriptorPool(ctx.GetDevice(), &pci, nullptr, &mPool));

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    // Determine HiDPI UI scale cleanly for 1080p / 1440p / 4K Desktop and Mobile
    mUiScale = isMobileUi ? 2.2f : 1.0f;
#if defined(MNR_PLATFORM_DESKTOP)
    if (nativeWindowHandle) {
        auto* win = static_cast<GLFWwindow*>(nativeWindowHandle);
        float sx = 1.0f, sy = 1.0f;
        glfwGetWindowContentScale(win, &sx, &sy);
        mUiScale = std::max(sx, sy);

        // Also handle 4K monitors configured at 100% OS scaling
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
#else
    (void)displayExtent;
#endif

    // Rasterize crisp TrueType font at native DPI size (avoid blurry FontGlobalScale upscaling)
    bool loadedTtf = false;
#if defined(_WIN32)
    float fontPx = std::round(16.0f * mUiScale);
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
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.Colors[ImGuiCol_WindowBg].w = 0.90f;
    style.ScaleAllSizes(mUiScale);

#if defined(MNR_PLATFORM_DESKTOP)
    if (nativeWindowHandle) {
        // User callbacks are registered BEFORE Initialize(), so install_callbacks=true chains cleanly!
        ImGui_ImplGlfw_InitForVulkan(static_cast<GLFWwindow*>(nativeWindowHandle), true);
        mHasPlatformBackend = true;
    }
#elif defined(MNR_PLATFORM_ANDROID)
    if (nativeWindowHandle) {
        ImGui_ImplAndroid_Init(static_cast<ANativeWindow*>(nativeWindowHandle));
        mHasPlatformBackend = true;
    }
#endif

    ImGui_ImplVulkan_LoadFunctions(VolkImGuiLoader, ctx.GetInstance());

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = ctx.GetInstance();
    initInfo.PhysicalDevice = ctx.GetPhysicalDevice();
    initInfo.Device = ctx.GetDevice();
    initInfo.QueueFamily = ctx.GetGraphicsQueueFamily();
    initInfo.Queue = ctx.GetGraphicsQueue();
    initInfo.DescriptorPool = mPool;
    initInfo.RenderPass = renderPass;
    initInfo.MinImageCount = imageCount > 1 ? imageCount : 2;
    initInfo.ImageCount = imageCount > 1 ? imageCount : 2;
    initInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;

    ImGui_ImplVulkan_Init(&initInfo);
    mInitialized = true;
    return true;
#endif
}

void ImGuiOverlay::Shutdown(VulkanContext& ctx) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    ctx.WaitIdle();
    ImGui_ImplVulkan_Shutdown();
    if (mHasPlatformBackend) {
#if defined(MNR_PLATFORM_DESKTOP)
        ImGui_ImplGlfw_Shutdown();
#elif defined(MNR_PLATFORM_ANDROID)
        ImGui_ImplAndroid_Shutdown();
#endif
    }
    ImGui::DestroyContext();
    if (mPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(ctx.GetDevice(), mPool, nullptr);
        mPool = VK_NULL_HANDLE;
    }
    mInitialized = false;
#else
    (void)ctx;
#endif
}

void ImGuiOverlay::BeginFrame(VkExtent2D displayExtent, float dt) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    ImGui_ImplVulkan_NewFrame();
    if (mHasPlatformBackend) {
#if defined(MNR_PLATFORM_DESKTOP)
        ImGui_ImplGlfw_NewFrame();
#elif defined(MNR_PLATFORM_ANDROID)
        ImGui_ImplAndroid_NewFrame();
#endif
    } else {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(static_cast<float>(displayExtent.width), static_cast<float>(displayExtent.height));
        io.DeltaTime = dt > 0.0f ? dt : (1.0f / 60.0f);
    }
    ImGui::NewFrame();
#else
    (void)displayExtent; (void)dt;
#endif
}

void ImGuiOverlay::BuildResearchPanel(const VulkanContext& ctx, RenderSettings& settings,
                                      const NeuralWeightBank& weights, const UiTelemetry& t) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized || !settings.showImGui) return;

    ImGui::SetNextWindowPos(ImVec2(14.0f * mUiScale, 14.0f * mUiScale), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(410.0f * mUiScale, 630.0f * mUiScale), ImGuiCond_FirstUseEver);

    if (ImGui::Begin("Mobile Neural Renderer (MNR Lab)", nullptr, ImGuiWindowFlags_NoCollapse)) {
        const auto& caps = ctx.GetCaps();
        ImGui::TextColored(ImVec4(0.35f, 0.85f, 1.0f, 1.0f), "%s", caps.deviceName.c_str());
        ImGui::Text("Vendor: %s | TBDR: %s", caps.vendorName.c_str(), caps.isMobileTileBased ? "YES" : "NO");
        ImGui::Text("ML Exts: FP16=%d INT8=%d CoopMat=%d ARM_Graph=%d",
                    caps.supportsFloat16, caps.supportsInt8,
                    caps.supportsCooperativeMatrix, caps.supportsArmDataGraph);
        ImGui::Separator();

        ImGui::Text("FPS: %.1f (CPU %.2f ms | GPU %.2f ms)", t.fps, t.cpuFrameMs, t.gpuTotalMs);
        ImGui::Text("Internal: %ux%u -> Display: %ux%u (%.2fx)",
                    t.renderExtent.width, t.renderExtent.height,
                    t.displayExtent.width, t.displayExtent.height, settings.renderScale);

        if (ImGui::CollapsingHeader("Per-Pass GPU Timings", ImGuiTreeNodeFlags_DefaultOpen)) {
            for (const auto& p : t.passTimings) {
                ImGui::Text("  %-28s : %.3f ms", p.name.c_str(), p.avgGpuMs);
            }
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.25f, 1.0f), "Neural Rendering Pipeline");

        const char* neuralModes[] = {
            "Off (Bilinear Baseline)",
            "Temporal Neural Upscale (NSS MLP)",
            "Inline Material/GI MLP (3-Layer)"
        };
        int nMode = static_cast<int>(settings.neuralMode);
        if (ImGui::Combo("Neural Pass", &nMode, neuralModes, 3)) {
            settings.neuralMode = static_cast<NeuralMode>(nMode);
        }

        ImGui::SliderFloat("Render Scale", &settings.renderScale, 0.25f, 1.0f, "%.2fx");
        if (ImGui::SmallButton("0.25x")) settings.renderScale = 0.25f;
        ImGui::SameLine();
        if (ImGui::SmallButton("0.33x")) settings.renderScale = 0.33f;
        ImGui::SameLine();
        if (ImGui::SmallButton("0.50x")) settings.renderScale = 0.50f;
        ImGui::SameLine();
        if (ImGui::SmallButton("0.67x")) settings.renderScale = 0.67f;
        ImGui::SameLine();
        if (ImGui::SmallButton("1.00x")) settings.renderScale = 1.00f;
        ImGui::Checkbox("Halton(2,3) Sub-Pixel Jitter", &settings.enableJitter);
        ImGui::Checkbox("Negative Mip Bias (log2 scale)", &settings.enableNegativeMipBias);
        ImGui::SliderFloat("Neural Strength", &settings.neuralStrength, 0.0f, 2.0f);
        ImGui::SliderFloat("Temporal Blend", &settings.temporalBlend, 0.0f, 0.96f);
        ImGui::SliderFloat("Exposure", &settings.exposure, 0.25f, 2.5f);

        const char* activeWeightSrc = (settings.neuralMode == NeuralMode::InlineMaterialMlp)
                                          ? weights.GetInlineMlpSource().c_str()
                                          : weights.GetUpscalerSource().c_str();
        ImGui::TextWrapped("Weights: %s", activeWeightSrc);
        if (ImGui::Button("Hot-Reload .mnrw Weights")) {
            settings.requestWeightReload = true;
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.55f, 1.0f), "Inspection & Debug View");
        const char* debugViews[] = {
            "Final Composite",
            "A/B Split (Baseline | Neural)",
            "Low-Res Scene Color",
            "G-Buffer: Albedo",
            "G-Buffer: World Normal",
            "G-Buffer: Roughness",
            "G-Buffer: Motion Vectors",
            "G-Buffer: Reversed-Z Depth",
            "Error Heatmap (|Neural - Base|)"
        };
        int dView = static_cast<int>(settings.debugView);
        if (ImGui::Combo("Debug View", &dView, debugViews, 9)) {
            settings.debugView = static_cast<DebugViewMode>(dView);
        }
        if (settings.debugView == DebugViewMode::SplitCompare) {
            ImGui::SliderFloat("Split Wipe", &settings.splitPosition, 0.0f, 1.0f);
        }
        ImGui::Checkbox("4x Zoom Loupe (Z)", &settings.enableLoupe);
        if (settings.enableLoupe) {
            ImGui::SameLine();
            ImGui::Checkbox("Follow Mouse", &settings.loupeFollowMouse);
            ImGui::SliderFloat("Loupe Zoom", &settings.loupeZoom, 2.0f, 8.0f, "%.1fx");
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "Benchmark Scene Suite (Keys 1-4)");
        const char* scenePresets[] = {
            "1: SubPixel Stress (NSS / TSR / Siemens Star)",
            "2: Cornell Box (GI / NRC / Denoise)",
            "3: Sponza Atrium (Multi-Light / Occlusion)",
            "4: Material Gallery (5x5 PBR / NTC Swatches)"
        };
        int sIdx = static_cast<int>(settings.scenePreset);
        if (ImGui::Combo("Scene Preset", &sIdx, scenePresets, 4)) {
            settings.scenePreset = static_cast<ScenePreset>(sIdx);
            settings.requestSceneSwitch = true;
        }
        ImGui::Checkbox("Animate Scene", &settings.animateScene);
        ImGui::SameLine();
        ImGui::Checkbox("Auto-Orbit", &settings.autoOrbitCamera);

        if (ImGui::Button("Dump G-Buffer Dataset (PyTorch)")) {
            settings.requestDatasetDump = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Screenshot PNG")) {
            settings.requestScreenshot = true;
        }

        if (!t.statusBanner.empty()) {
            ImGui::Separator();
            ImGui::TextWrapped("%s", t.statusBanner.c_str());
        }
        ImGui::Separator();
        ImGui::TextDisabled("LMB: Orbit | RMB: Pan | Wheel: Zoom | V: Split | Z: 4x Loupe | H: UI");
    }
    ImGui::End();

    // Draw Loupe corner caption when 4x Zoom Loupe is active
    if (settings.enableLoupe) {
        ImDrawList* bg = ImGui::GetBackgroundDrawList();
        const float w = static_cast<float>(t.displayExtent.width);
        const float h = static_cast<float>(t.displayExtent.height);
        char title[96];
        std::snprintf(title, sizeof(title), "%.0fx Loupe:  LEFT = Baseline  |  RIGHT = Neural", settings.loupeZoom);
        ImVec2 sz = ImGui::CalcTextSize(title);
        float pad = 8.0f * mUiScale;
        ImVec2 pos(w * 0.68f, h * 0.61f - sz.y - pad * 1.4f);
        bg->AddRectFilled(ImVec2(pos.x - pad * 0.5f, pos.y - pad * 0.4f),
                          ImVec2(pos.x + sz.x + pad * 0.5f, pos.y + sz.y + pad * 0.4f),
                          IM_COL32(15, 20, 28, 210), 4.0f * mUiScale);
        bg->AddText(pos, IM_COL32(125, 240, 255, 255), title);
    }

    // Draw clear Left / Right badges near the divider when A/B SplitCompare is active
    if (settings.debugView == DebugViewMode::SplitCompare) {
        ImDrawList* bg = ImGui::GetBackgroundDrawList();
        const float w = static_cast<float>(t.displayExtent.width);
        const float splitX = w * settings.splitPosition;
        const float pad = 10.0f * mUiScale;
        const float yTop = 18.0f * mUiScale;

        const char* leftLabel = "Baseline (Low-Res)";
        const char* rightLabel = (settings.neuralMode == NeuralMode::TemporalUpscale)
                                     ? "Neural Upscale (NSS)"
                                     : (settings.neuralMode == NeuralMode::InlineMaterialMlp
                                            ? "Inline Material MLP"
                                            : "Baseline (Neural Off)");

        ImVec2 lSz = ImGui::CalcTextSize(leftLabel);
        ImVec2 rSz = ImGui::CalcTextSize(rightLabel);
        ImU32 pillBg = IM_COL32(15, 20, 28, 195);
        ImU32 txtCol = IM_COL32(235, 245, 255, 255);

        ImVec2 lPos(splitX - lSz.x - pad * 2.0f, yTop);
        bg->AddRectFilled(ImVec2(lPos.x - pad * 0.6f, lPos.y - pad * 0.4f),
                          ImVec2(lPos.x + lSz.x + pad * 0.6f, lPos.y + lSz.y + pad * 0.4f), pillBg, 4.0f * mUiScale);
        bg->AddText(lPos, txtCol, leftLabel);

        ImVec2 rPos(splitX + pad * 1.4f, yTop);
        bg->AddRectFilled(ImVec2(rPos.x - pad * 0.6f, rPos.y - pad * 0.4f),
                          ImVec2(rPos.x + rSz.x + pad * 0.6f, rPos.y + rSz.y + pad * 0.4f), pillBg, 4.0f * mUiScale);
        bg->AddText(rPos, IM_COL32(110, 235, 255, 255), rightLabel);
    }
#else
    (void)ctx; (void)settings; (void)weights; (void)t;
#endif
}

void ImGuiOverlay::EndFrameAndRender(VkCommandBuffer cmd) {
#if defined(MNR_ENABLE_IMGUI)
    if (!mInitialized) return;
    ImGui::Render();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
#else
    (void)cmd;
#endif
}

bool ImGuiOverlay::WantCaptureMouse() const {
#if defined(MNR_ENABLE_IMGUI)
    return mInitialized && ImGui::GetIO().WantCaptureMouse;
#else
    return false;
#endif
}

bool ImGuiOverlay::WantCaptureKeyboard() const {
#if defined(MNR_ENABLE_IMGUI)
    return mInitialized && ImGui::GetIO().WantCaptureKeyboard;
#else
    return false;
#endif
}

} // namespace mnr
