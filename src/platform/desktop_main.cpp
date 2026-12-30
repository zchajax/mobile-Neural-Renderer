#include "app/CoreOptions.h"
#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "neural/ModelBundle.h"

#include <GLFW/glfw3.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <imm.h>
#endif

#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

struct DesktopInputState {
    mnr::RendererApp* app = nullptr;
    bool leftDragging = false;
    bool rightDragging = false;
    bool middleDragging = false;
    bool cursorCaptured = false;
    bool skipNextCursorDelta = false;
    double lastX = 0.0;
    double lastY = 0.0;
};

static void DisableWindowIme(GLFWwindow* window) {
#if defined(_WIN32)
    if (!window) return;
    if (HWND hwnd = glfwGetWin32Window(window)) {
        // Detach Win32/TSF IME context from the 3D viewport HWND so WASD/QE/Shift
        // never pop up CJK candidate bars or hijack keys via VK_PROCESSKEY.
        ImmAssociateContextEx(hwnd, nullptr, 0);
    }
#else
    (void)window;
#endif
}

static void SetViewportCursorCapture(GLFWwindow* window, DesktopInputState* st, bool capture) {
    if (!window || !st || st->cursorCaptured == capture) return;
    st->cursorCaptured = capture;
    glfwSetInputMode(window, GLFW_CURSOR, capture ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    if (st->app) {
        st->app->GetUi().SetViewportMouseCaptured(capture);
    }
    glfwGetCursorPos(window, &st->lastX, &st->lastY);
    st->skipNextCursorDelta = true;
}

} // namespace

int main(int argc, char** argv) {
    // Set executable directory as base search path for shaders/assets
    std::string exePath = (argc > 0 && argv[0]) ? argv[0] : ".";
    size_t slash = exePath.find_last_of("/\\");
    std::string exeDir = (slash != std::string::npos) ? exePath.substr(0, slash) : ".";
    mnr::FileSystem::SetBaseDir(exeDir);
    mnr::FileSystem::SetWritableDir(".");

    mnr::AppConfig cfg{};
    mnr::LaunchExtras extras{};
    {
        std::string cliJoined;
        for (int ci = 1; ci < argc; ++ci) {
            if (ci > 1) cliJoined.push_back(' ');
            cliJoined += argv[ci];
        }
        cfg.labCliSummary = std::move(cliJoined);
    }

    mnr::OptionRegistry cliOpts;
    mnr::RegisterRuntimeOptions(cliOpts, cfg.initialSettings, cfg.initialLabControls);
    mnr::RegisterLaunchOptions(cliOpts, cfg, extras, {false, {}});

    bool helpRequested = false;
    std::string parseErr;
    if (!cliOpts.ParseCliArgv(argc, argv, cfg.optionOverrides, helpRequested, parseErr, true)) {
        MNR_LOG_ERROR("CLI error: %s. Run --help for valid arguments.", parseErr.c_str());
        return 1;
    }
    if (helpRequested) {
        std::string helpText = cliOpts.FormatHelp("MobileNeuralRenderer Desktop CLI:");
        std::printf("%s", helpText.c_str());
        std::fflush(stdout);
        return 0;
    }

    std::string valErr;
    if (!mnr::ValidateLaunchConfig(cfg, extras, cliOpts, false, valErr)) {
        MNR_LOG_ERROR("%s", valErr.c_str());
        return 1;
    }

    if (extras.runCoreSelfTest || extras.runLabSelfTest || !extras.modelSelfTestPath.empty()) {
        bool ok = true;
        if (extras.runCoreSelfTest) {
            std::string report;
            ok = mnr::RunCoreInfraSelfTest(&report) && ok;
            std::printf("%s", report.c_str());
            std::fflush(stdout);
        }
        if (extras.runLabSelfTest) {
            std::string report;
            ok = mnr::RunDynamicGiLabCpuSelfTest(&report) && ok;
            std::printf("%s", report.c_str());
            std::fflush(stdout);
        }
        if (!extras.modelSelfTestPath.empty()) {
            std::string report;
            const auto pref = mnr::BackendPrefIndexToKind(cfg.initialSettings.giBackendPref);
            ok = mnr::RunModelBundleSelfTest(extras.modelSelfTestPath, pref, &report) && ok;
            std::printf("%s", report.c_str());
            std::fflush(stdout);
        }
        std::fflush(stdout);
        return ok ? 0 : 1;
    }

    const uint32_t maxFrames = extras.maxFrames;
    const std::string& benchmarkDir = extras.benchmarkDir;
    const std::string& dumpDatasetDir = extras.dumpDatasetDir;
    const std::string& exportGiLayoutPath = extras.exportGiLayoutPath;
    const std::string& screenshotPath = extras.screenshotPath;
    const bool hasCustomCam = extras.camera.hasCustomCam;
    const glm::vec3 camTarget = extras.camera.target;
    const float camDist = extras.camera.dist;
    const float camYaw = extras.camera.yaw;
    const float camPitch = extras.camera.pitch;
    const auto& todJumps = extras.todJumps;

    GLFWwindow* window = nullptr;
    DesktopInputState input{};
    if (!cfg.headless) {
        if (!glfwInit()) {
            MNR_LOG_ERROR("glfwInit failed.");
            return 1;
        }
#if defined(_WIN32)
        // Must be called BEFORE creating the top-level window so Windows 10/11 TSF
        // (e.g. Microsoft Pinyin) never attaches an IME context to this UI thread.
        ImmDisableIME(0);
#endif
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
        window = glfwCreateWindow(static_cast<int>(cfg.width), static_cast<int>(cfg.height),
                                  "Mobile Neural Renderer (Vulkan Desktop / Mobile Testbed)", nullptr, nullptr);
        if (!window) {
            MNR_LOG_ERROR("glfwCreateWindow failed.");
            glfwTerminate();
            return 1;
        }
        DisableWindowIme(window);

        // Register GLFW callbacks BEFORE RendererApp::Initialize() so ImGui_ImplGlfw_InitForVulkan(..., true)
        // chains cleanly to them instead of having its own mouse/key callbacks overwritten!
        glfwSetWindowUserPointer(window, &input);
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* w, int width, int height) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (st && st->app && width > 0 && height > 0) {
                st->app->OnWindowResized(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
            }
        });
        glfwSetWindowFocusCallback(window, [](GLFWwindow* w, int focused) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (focused) {
                DisableWindowIme(w);
            } else if (st) {
                st->leftDragging = st->rightDragging = st->middleDragging = false;
                SetViewportCursorCapture(w, st, false);
            }
        });
        glfwSetMouseButtonCallback(window, [](GLFWwindow* w, int button, int action, int /*mods*/) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app) return;
            if (action == GLFW_RELEASE) {
                if (button == GLFW_MOUSE_BUTTON_LEFT) st->leftDragging = false;
                if (button == GLFW_MOUSE_BUTTON_RIGHT) {
                    st->rightDragging = false;
                    SetViewportCursorCapture(w, st, false);
                }
                if (button == GLFW_MOUSE_BUTTON_MIDDLE) st->middleDragging = false;
                return;
            }
            if (!st->cursorCaptured && st->app->GetUi().WantCaptureMouse()) {
                return;
            }
            // Release any stale ImGui window/input focus on RMB/LMB/MMB viewport press
            st->app->GetUi().ClearFocus();
            if (button == GLFW_MOUSE_BUTTON_LEFT) st->leftDragging = true;
            if (button == GLFW_MOUSE_BUTTON_RIGHT) {
                st->rightDragging = true;
                SetViewportCursorCapture(w, st, true);
            }
            if (button == GLFW_MOUSE_BUTTON_MIDDLE) st->middleDragging = true;
            glfwGetCursorPos(w, &st->lastX, &st->lastY);
        });
        glfwSetCursorPosCallback(window, [](GLFWwindow* w, double x, double y) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app) return;
            if (st->skipNextCursorDelta) {
                st->lastX = x;
                st->lastY = y;
                st->skipNextCursorDelta = false;
                return;
            }
            double dx = x - st->lastX;
            double dy = y - st->lastY;
            st->lastX = x;
            st->lastY = y;

            const bool anyDrag = st->leftDragging || st->rightDragging || st->middleDragging;
            if (!anyDrag && st->app->GetUi().WantCaptureMouse()) {
                return;
            }
            if (!anyDrag && st->app->GetSettings().enableLoupe && st->app->GetSettings().loupeFollowMouse) {
                int winW = 1, winH = 1;
                glfwGetWindowSize(w, &winW, &winH);
                if (winW > 0 && winH > 0) {
                    st->app->GetSettings().loupeCenterUv = {
                        static_cast<float>(x / static_cast<double>(winW)),
                        static_cast<float>(y / static_cast<double>(winH))
                    };
                }
            }

            const bool altHeld = (glfwGetKey(w, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
                                 (glfwGetKey(w, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);
            const float sens = 0.20f;

            // Unreal Engine Viewport controls:
            // - RMB drag: in-place Free-Look (+dx looks right, -dy looks up)
            // - Alt + LMB drag (or LMB in Orbit mode): UE Orbit around focus pivot
            // - Alt + RMB drag: UE Smooth Dolly/Zoom around focus pivot
            // - Plain LMB drag in UEFreeFly mode: in-place Free-Look (consistent direction with RMB)
            // - MMB drag (or LMB+RMB chord): Pan
            if (st->middleDragging || (st->leftDragging && st->rightDragging)) {
                st->app->GetCamera().Pan(static_cast<float>(dx), static_cast<float>(dy));
            } else if (st->rightDragging) {
                if (altHeld) {
                    st->app->GetCamera().Dolly(static_cast<float>((dx + dy) * 0.03), true);
                } else {
                    st->app->GetCamera().RotateLook(static_cast<float>(dx * sens), static_cast<float>(-dy * sens));
                }
            } else if (st->leftDragging) {
                if (altHeld || st->app->GetSettings().cameraMode == mnr::CameraMode::Orbit) {
                    st->app->GetCamera().Orbit(static_cast<float>(dx * sens), static_cast<float>(-dy * sens));
                } else {
                    st->app->GetCamera().RotateLook(static_cast<float>(dx * sens), static_cast<float>(-dy * sens));
                }
            }
        });
        glfwSetScrollCallback(window, [](GLFWwindow* w, double /*xoff*/, double yoff) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app) return;
            if (!st->rightDragging && st->app->GetUi().WantCaptureMouse()) return;
            if (st->rightDragging) {
                // UE5 convention: RMB + Scroll Wheel adjusts camera fly speed
                st->app->GetCamera().AdjustFlySpeed(static_cast<float>(yoff));
            } else {
                bool orbitMode = (st->app->GetSettings().cameraMode == mnr::CameraMode::Orbit);
                st->app->GetCamera().Dolly(static_cast<float>(yoff), orbitMode);
            }
        });
        glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int /*scancode*/, int action, int /*mods*/) {
            if (action != GLFW_PRESS) return;
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app || st->app->GetUi().WantTextInput()) return;
            if (key == GLFW_KEY_V) {
                auto& dv = st->app->GetSettings().debugView;
                dv = (dv == mnr::DebugViewMode::SplitCompare)
                         ? mnr::DebugViewMode::FinalComposite
                         : mnr::DebugViewMode::SplitCompare;
            } else if (key == GLFW_KEY_Z) {
                st->app->GetSettings().enableLoupe = !st->app->GetSettings().enableLoupe;
            } else if (key == GLFW_KEY_H) {
                st->app->GetSettings().showImGui = !st->app->GetSettings().showImGui;
            } else if (key == GLFW_KEY_F) {
                st->app->GetSettings().requestCameraReset = true;
            } else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_5) {
                auto& s = st->app->GetSettings();
                s.scenePreset = static_cast<mnr::ScenePreset>(key - GLFW_KEY_1);
                s.requestSceneSwitch = true;
            } else if (key == GLFW_KEY_6) {
                auto& s = st->app->GetSettings();
                s.scenePreset = mnr::ScenePreset::DynamicGiLab;
                s.requestSceneSwitch = true;
            }
        });

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW > 0 && fbH > 0) {
            cfg.width = static_cast<uint32_t>(fbW);
            cfg.height = static_cast<uint32_t>(fbH);
        }

        uint32_t extCount = 0;
        const char** exts = glfwGetRequiredInstanceExtensions(&extCount);
        for (uint32_t i = 0; i < extCount; ++i) {
            cfg.extraPlatformExtensions.push_back(exts[i]);
        }
        cfg.createVulkanSurfaceFn = mnr::rhi::CreateGlfwVulkanSurfaceCallback(window);
        cfg.nativeWindowHandle = window;
    }

    mnr::RendererApp app;
    if (!app.Initialize(cfg)) {
        MNR_LOG_ERROR("RendererApp initialization failed.");
        if (window) { glfwDestroyWindow(window); glfwTerminate(); }
        return 1;
    }
    input.app = &app;
    if (hasCustomCam) {
        app.GetLabControls().hasCustomCamOverride = true;
        app.GetLabControls().lockCamera = false;
        app.GetCamera().SetTarget(camTarget, camDist, camYaw, camPitch);
    }

    if (!exportGiLayoutPath.empty()) {
        bool ok = app.GetScene().ExportGiLayoutJson(exportGiLayoutPath);
        app.Shutdown();
        if (window) { glfwDestroyWindow(window); glfwTerminate(); }
        return ok ? 0 : 1;
    }

    if (!benchmarkDir.empty()) {
        app.StartBenchmark(maxFrames > 0 ? maxFrames : 120, benchmarkDir);
    }

    auto nextFrameDeadline = std::chrono::steady_clock::now();
    bool hasFrameDeadline = false;
    uint32_t renderedFrames = 0;
    while (true) {
        if (window) {
            const int fpsCap = app.GetSettings().targetFpsCap;
            if (fpsCap > 0) {
                const auto framePeriod = std::chrono::microseconds(1000000 / fpsCap);
                auto now = std::chrono::steady_clock::now();
                if (!hasFrameDeadline) {
                    nextFrameDeadline = now;
                    hasFrameDeadline = true;
                }
                while (now < nextFrameDeadline) {
                    const auto remUs = std::chrono::duration_cast<std::chrono::microseconds>(nextFrameDeadline - now).count();
                    if (remUs > 1500) {
                        glfwWaitEventsTimeout(static_cast<double>(remUs - 1000) * 1e-6);
                    } else {
                        glfwPollEvents();
                        std::this_thread::yield();
                    }
                    if (glfwWindowShouldClose(window) || glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
                        break;
                    }
                    if (app.GetSettings().targetFpsCap <= 0) {
                        break;
                    }
                    now = std::chrono::steady_clock::now();
                }
                nextFrameDeadline = (now > nextFrameDeadline + framePeriod)
                                        ? (now + framePeriod)
                                        : (nextFrameDeadline + framePeriod);
            } else {
                hasFrameDeadline = false;
            }

            glfwPollEvents();
            if (glfwWindowShouldClose(window)) break;
            if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) break;

            const bool viewportDragging = input.leftDragging || input.rightDragging || input.middleDragging;
            if (viewportDragging || !app.GetUi().WantTextInput()) {
                float f = (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS ? 1.0f : 0.0f) -
                          (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS ? 1.0f : 0.0f);
                float r = (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS ? 1.0f : 0.0f) -
                          (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS ? 1.0f : 0.0f);
                float u = (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS ? 1.0f : 0.0f) -
                          (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS ? 1.0f : 0.0f);
                bool boost = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ||
                             (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
                if (f != 0.0f || r != 0.0f || u != 0.0f) {
                    app.GetCamera().FlyMove(f, r, u, app.GetLastDeltaSeconds(), boost);
                }
            }
        }

        for (const auto& j : todJumps) {
            if (j.frame == renderedFrames) {
                app.GetSettings().enableTod = true;
                app.GetSettings().todAutoAdvance = false;
                app.GetSettings().todHour = j.hour;
                MNR_LOG_INFO("Applied scheduled --tod-jump at frame %u -> %.2fh", renderedFrames, j.hour);
            }
        }

        app.RenderFrame();
        if (app.HasRenderError() || app.HasLabCaptureError()) break;
        ++renderedFrames;

        if (!benchmarkDir.empty() && app.IsBenchmarkFinished()) break;
        if (maxFrames > 0 && renderedFrames >= maxFrames) break;
    }

    bool exitOk = !app.HasRenderError() && !app.HasLabCaptureError() && !app.HasLabPerfError();
    if (exitOk && !cfg.labDumpDir.empty()) {
        if (maxFrames && renderedFrames != maxFrames) exitOk = false;
        else if (!app.FinalizeLabCapture()) {
            exitOk = false;
        }
    }
    if (exitOk && !cfg.labGnnDumpPath.empty()) {
        if (!app.FinalizeLabGnnDump()) {
            exitOk = false;
        }
    }
    if (exitOk && !cfg.labPerfCsvPath.empty()) {
        if (!app.FlushLabPerfCsv()) {
            exitOk = false;
        }
    }
    if (exitOk && !dumpDatasetDir.empty()) {
        if (!app.DumpDataset(dumpDatasetDir)) {
            exitOk = false;
        }
    }
    if (exitOk && !screenshotPath.empty()) {
        if (!app.SaveScreenshot(screenshotPath)) {
            exitOk = false;
        }
    }

    app.Shutdown();
    if (window) {
        glfwDestroyWindow(window);
        glfwTerminate();
    }
    return exitOk ? 0 : 1;
}
