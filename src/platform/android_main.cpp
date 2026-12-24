#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <android_native_app_glue.h>
#include <android/input.h>

#if defined(MNR_ENABLE_IMGUI)
#include <imgui_impl_android.h>
#endif

#include <cmath>
#include <memory>

namespace {

struct AndroidAppState {
    std::unique_ptr<mnr::RendererApp> app;
    bool initialized = false;
    bool dragging = false;
    float lastX = 0.0f;
    float lastY = 0.0f;
    float lastPinchDist = 0.0f;
};

int32_t HandleInputEvent(android_app* androidApp, AInputEvent* event) {
#if defined(MNR_ENABLE_IMGUI)
    ImGui_ImplAndroid_HandleInputEvent(event);
#endif
    auto* state = static_cast<AndroidAppState*>(androidApp->userData);
    if (!state || !state->initialized || !state->app) return 0;

    if (AInputEvent_getType(event) == AINPUT_EVENT_TYPE_MOTION) {
        if (state->app->GetUi().WantCaptureMouse()) {
            state->dragging = false;
            return 1;
        }
        int32_t action = AMotionEvent_getAction(event) & AMOTION_EVENT_ACTION_MASK;
        size_t ptrCount = AMotionEvent_getPointerCount(event);

        if (ptrCount == 1) {
            float x = AMotionEvent_getX(event, 0);
            float y = AMotionEvent_getY(event, 0);
            if (action == AMOTION_EVENT_ACTION_DOWN) {
                state->dragging = true;
                state->lastX = x;
                state->lastY = y;
            } else if (action == AMOTION_EVENT_ACTION_MOVE && state->dragging) {
                float dx = x - state->lastX;
                float dy = y - state->lastY;
                state->lastX = x;
                state->lastY = y;
                state->app->GetCamera().Orbit(-dx * 0.2f, dy * 0.2f);
            } else if (action == AMOTION_EVENT_ACTION_UP || action == AMOTION_EVENT_ACTION_CANCEL) {
                state->dragging = false;
            }
        } else if (ptrCount >= 2) {
            float dx = AMotionEvent_getX(event, 1) - AMotionEvent_getX(event, 0);
            float dy = AMotionEvent_getY(event, 1) - AMotionEvent_getY(event, 0);
            float dist = std::sqrt(dx * dx + dy * dy);
            if (action == AMOTION_EVENT_ACTION_POINTER_DOWN) {
                state->lastPinchDist = dist;
            } else if (action == AMOTION_EVENT_ACTION_MOVE && state->lastPinchDist > 1.0f) {
                float delta = (dist - state->lastPinchDist) * 0.02f;
                state->app->GetCamera().Zoom(delta);
                state->lastPinchDist = dist;
            }
        }
        return 1;
    }
    return 0;
}

void HandleAppCmd(android_app* androidApp, int32_t cmd) {
    auto* state = static_cast<AndroidAppState*>(androidApp->userData);
    switch (cmd) {
        case APP_CMD_INIT_WINDOW: {
            if (!androidApp->window) break;
            mnr::FileSystem::SetAndroidAssetManager(androidApp->activity->assetManager);
            if (androidApp->activity->externalDataPath) {
                mnr::FileSystem::SetWritableDir(androidApp->activity->externalDataPath);
            } else if (androidApp->activity->internalDataPath) {
                mnr::FileSystem::SetWritableDir(androidApp->activity->internalDataPath);
            }

            state->app = std::make_unique<mnr::RendererApp>();
            mnr::AppConfig cfg{};
            cfg.width = static_cast<uint32_t>(ANativeWindow_getWidth(androidApp->window));
            cfg.height = static_cast<uint32_t>(ANativeWindow_getHeight(androidApp->window));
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
            break;
        }
        case APP_CMD_TERM_WINDOW: {
            if (state->app) {
                state->app->Shutdown();
                state->app.reset();
            }
            state->initialized = false;
            break;
        }
        case APP_CMD_WINDOW_RESIZED: {
            if (state->initialized && androidApp->window) {
                state->app->OnWindowResized(
                    static_cast<uint32_t>(ANativeWindow_getWidth(androidApp->window)),
                    static_cast<uint32_t>(ANativeWindow_getHeight(androidApp->window)));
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

    while (true) {
        int events = 0;
        android_poll_source* source = nullptr;
        int timeout = state.initialized ? 0 : -1;
        while (ALooper_pollAll(timeout, nullptr, &events, reinterpret_cast<void**>(&source)) >= 0) {
            if (source) source->process(androidApp, source);
            if (androidApp->destroyRequested != 0) {
                if (state.app) state.app->Shutdown();
                return;
            }
            timeout = 0;
        }
        if (state.initialized && state.app) {
            state.app->RenderFrame();
        }
    }
}
