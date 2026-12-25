#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <android_native_app_glue.h>
#include <android/input.h>

#if defined(MNR_ENABLE_IMGUI)
#include <imgui_impl_android.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

namespace {

// Mobile game-style dual-zone multi-touch controller:
// - Left 45% of screen: Floating Virtual Joystick (simultaneous walk movement)
// - Right 55% of screen: Swipe to rotate look camera (simultaneous with left thumb walking!)
struct AndroidAppState {
    std::unique_ptr<mnr::RendererApp> app;
    bool initialized = false;
    uint32_t winWidth = 1920;
    uint32_t winHeight = 1080;

    int32_t joyPointerId = -1;
    glm::vec2 joyOrigin{0.0f};
    float joyRadius = 110.0f;

    int32_t lookPointerId = -1;
    glm::vec2 lookLast{0.0f};
};

int32_t HandleInputEvent(android_app* androidApp, AInputEvent* event) {
    auto* state = static_cast<AndroidAppState*>(androidApp->userData);
    if (!state || !state->initialized || !state->app) return 0;

#if defined(MNR_ENABLE_IMGUI)
    ImGui_ImplAndroid_HandleInputEvent(event);
#endif

    if (AInputEvent_getType(event) != AINPUT_EVENT_TYPE_MOTION) return 0;

    int32_t fullAction = AMotionEvent_getAction(event);
    int32_t action = fullAction & AMOTION_EVENT_ACTION_MASK;
    int32_t actionIdx = (fullAction & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    size_t ptrCount = AMotionEvent_getPointerCount(event);
    const float splitX = static_cast<float>(state->winWidth) * 0.45f;
    state->joyRadius = std::clamp(static_cast<float>(state->winHeight) * 0.11f, 70.0f, 160.0f);

    if (action == AMOTION_EVENT_ACTION_DOWN || action == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        int32_t pid = AMotionEvent_getPointerId(event, actionIdx);
        float x = AMotionEvent_getX(event, actionIdx);
        float y = AMotionEvent_getY(event, actionIdx);
        if (state->app->GetUi().WantCaptureMouse() || state->app->GetUi().IsPointOverUi(x, y)) {
            return 1;
        }

        if (x < splitX && state->joyPointerId < 0 &&
            state->app->GetSettings().cameraMode == mnr::CameraMode::UEFreeFly) {
            state->joyPointerId = pid;
            state->joyOrigin = {x, y};
            state->app->SetVirtualJoystick(true, state->joyOrigin, state->joyOrigin, state->joyRadius, {0.0f, 0.0f});
        } else if (state->lookPointerId < 0) {
            state->lookPointerId = pid;
            state->lookLast = {x, y};
        }
    } else if (action == AMOTION_EVENT_ACTION_MOVE) {
        for (size_t i = 0; i < ptrCount; ++i) {
            int32_t pid = AMotionEvent_getPointerId(event, i);
            float x = AMotionEvent_getX(event, i);
            float y = AMotionEvent_getY(event, i);

            if (pid == state->joyPointerId) {
                glm::vec2 delta = glm::vec2(x, y) - state->joyOrigin;
                float len = glm::length(delta);
                if (len > state->joyRadius) {
                    delta = delta * (state->joyRadius / len);
                }
                glm::vec2 knob = state->joyOrigin + delta;
                // Screen Y-down -> forward is -delta.y
                glm::vec2 axis(delta.x / state->joyRadius, -delta.y / state->joyRadius);
                state->app->SetVirtualJoystick(true, state->joyOrigin, knob, state->joyRadius, axis);
            } else if (pid == state->lookPointerId) {
                float dx = x - state->lookLast.x;
                float dy = y - state->lookLast.y;
                state->lookLast = {x, y};
                state->app->HandleMobileLookDrag(dx, dy);
            }
        }
    } else if (action == AMOTION_EVENT_ACTION_UP || action == AMOTION_EVENT_ACTION_POINTER_UP ||
               action == AMOTION_EVENT_ACTION_CANCEL) {
        int32_t pid = AMotionEvent_getPointerId(event, actionIdx);
        if (action == AMOTION_EVENT_ACTION_CANCEL || pid == state->joyPointerId) {
            state->joyPointerId = -1;
            state->app->SetVirtualJoystick(false, state->joyOrigin, state->joyOrigin, state->joyRadius, {0.0f, 0.0f});
        }
        if (action == AMOTION_EVENT_ACTION_CANCEL || pid == state->lookPointerId) {
            state->lookPointerId = -1;
        }
    }

    return 1;
}

void InitWindowIfReady(android_app* androidApp, AndroidAppState* state) {
    if (!androidApp->window) return;
    if (state->app) {
        state->app->Shutdown();
        state->app.reset();
        state->initialized = false;
        state->joyPointerId = -1;
        state->lookPointerId = -1;
    }
    const int32_t rawW = ANativeWindow_getWidth(androidApp->window);
    const int32_t rawH = ANativeWindow_getHeight(androidApp->window);
    if (rawW <= 0 || rawH <= 0) {
        MNR_LOG_WARN("Window extent not ready (%dx%d); deferring renderer init until resize", rawW, rawH);
        return;
    }
    mnr::FileSystem::SetAndroidAssetManager(androidApp->activity->assetManager);
    if (androidApp->activity->externalDataPath) {
        mnr::FileSystem::SetWritableDir(androidApp->activity->externalDataPath);
    } else if (androidApp->activity->internalDataPath) {
        mnr::FileSystem::SetWritableDir(androidApp->activity->internalDataPath);
    }

    state->winWidth = static_cast<uint32_t>(rawW);
    state->winHeight = static_cast<uint32_t>(rawH);

    state->app = std::make_unique<mnr::RendererApp>();
    mnr::AppConfig cfg{};
    cfg.width = state->winWidth;
    cfg.height = state->winHeight;
    cfg.isMobileUi = true;
    cfg.nativeWindowHandle = androidApp->window;
    cfg.extraInstanceExtensions = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME
    };
    ANativeWindow* win = androidApp->window;
    cfg.createSurfaceFn = [win](VkInstance inst) -> VkSurfaceKHR {
        VkAndroidSurfaceCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
        ci.window = win;
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        if (vkCreateAndroidSurfaceKHR(inst, &ci, nullptr, &surf) != VK_SUCCESS) return VK_NULL_HANDLE;
        return surf;
    };
    state->initialized = state->app->Initialize(cfg);
}

void HandleAppCmd(android_app* androidApp, int32_t cmd) {
    auto* state = static_cast<AndroidAppState*>(androidApp->userData);
    switch (cmd) {
        case APP_CMD_INIT_WINDOW: {
            InitWindowIfReady(androidApp, state);
            break;
        }
        case APP_CMD_TERM_WINDOW: {
            if (state->app) {
                state->app->Shutdown();
                state->app.reset();
            }
            state->initialized = false;
            state->joyPointerId = -1;
            state->lookPointerId = -1;
            break;
        }
        case APP_CMD_WINDOW_RESIZED: {
            if (!androidApp->window) break;
            if (!state->initialized) {
                InitWindowIfReady(androidApp, state);
            } else {
                const int32_t rawW = ANativeWindow_getWidth(androidApp->window);
                const int32_t rawH = ANativeWindow_getHeight(androidApp->window);
                if (rawW > 0 && rawH > 0) {
                    state->winWidth = static_cast<uint32_t>(rawW);
                    state->winHeight = static_cast<uint32_t>(rawH);
                    state->app->OnWindowResized(state->winWidth, state->winHeight);
                }
            }
            break;
        }
        default:
            break;
    }
}

} // namespace

void android_main(android_app* androidApp) {
    AndroidAppState state{};
    androidApp->userData = &state;
    androidApp->onAppCmd = HandleAppCmd;
    androidApp->onInputEvent = HandleInputEvent;

    auto nextFrameTime = std::chrono::steady_clock::now();
    bool hasPaceAnchor = false;

    while (true) {
        int events = 0;
        android_poll_source* source = nullptr;

        // Non-blocking event-loop frame pacing via ALooper_pollOnce timeout:
        // wakes immediately on touch input, resize, or APP_CMD_TERM_WINDOW!
        int timeout = state.initialized ? 0 : -1;
        if (state.initialized && state.app) {
            const int fpsCap = state.app->GetSettings().targetFpsCap;
            if (fpsCap > 0 && hasPaceAnchor) {
                const auto now = std::chrono::steady_clock::now();
                if (now < nextFrameTime) {
                    const auto remUs = std::chrono::duration_cast<std::chrono::microseconds>(nextFrameTime - now).count();
                    if (remUs > 500) {
                        timeout = static_cast<int>(std::max<int64_t>(1, remUs / 1000));
                    }
                }
            } else {
                hasPaceAnchor = false;
            }
        }

        while (ALooper_pollOnce(timeout, nullptr, &events, reinterpret_cast<void**>(&source)) >= 0) {
            if (source) source->process(androidApp, source);
            if (androidApp->destroyRequested != 0) {
                if (state.app) state.app->Shutdown();
                return;
            }
            timeout = 0;
        }

        if (state.initialized && state.app) {
            const int preFpsCap = state.app->GetSettings().targetFpsCap;
            const auto frameStart = std::chrono::steady_clock::now();
            if (preFpsCap > 0 && hasPaceAnchor && frameStart < nextFrameTime) {
                const auto remUs = std::chrono::duration_cast<std::chrono::microseconds>(nextFrameTime - frameStart).count();
                if (remUs > 500) {
                    // Woke early on an input/lifecycle event; keep servicing ALooper until next frame slot
                    continue;
                }
            }
            state.app->RenderFrame();
            const int postFpsCap = state.app->GetSettings().targetFpsCap;
            if (postFpsCap > 0) {
                const auto period = std::chrono::nanoseconds(1000000000LL / postFpsCap);
                if (!hasPaceAnchor || frameStart > nextFrameTime + period) {
                    nextFrameTime = frameStart + period;
                } else {
                    nextFrameTime += period;
                }
                hasPaceAnchor = true;
            } else {
                hasPaceAnchor = false;
            }
        } else {
            hasPaceAnchor = false;
        }
    }
}
