#include "app/CoreOptions.h"
#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "rhi/VulkanCommon.h"

#include <android_native_app_glue.h>
#include <android/input.h>
#include <jni.h>

#if defined(MNR_ENABLE_IMGUI)
#include <imgui_impl_android.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace {

// Mobile game-style dual-zone multi-touch controller:
// - Left 45% of screen: Floating Virtual Joystick (simultaneous walk movement)
// - Right 55% of screen: Swipe to rotate look camera (simultaneous with left thumb walking!)
struct AndroidAppState {
    std::unique_ptr<mnr::RendererApp> app;
    bool initialized = false;
    bool finishing = false;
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

struct AndroidLaunchOverrides {
    bool valid = true;
    mnr::LaunchCameraOverride camera;
};

void CollectIntentStringExtras(android_app* androidApp,
                               std::vector<std::pair<std::string, std::string>>& outExtras) {
    if (!androidApp || !androidApp->activity || !androidApp->activity->vm || !androidApp->activity->clazz) return;
    JavaVM* vm = androidApp->activity->vm;
    JNIEnv* env = nullptr;
    bool attached = false;
    jint envRc = vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
    if (envRc == JNI_EDETACHED) {
        if (vm->AttachCurrentThread(&env, nullptr) != JNI_OK || !env) return;
        attached = true;
    } else if (envRc != JNI_OK || !env) {
        return;
    }

    auto clearJniExc = [&]() {
        if (env->ExceptionCheck()) env->ExceptionClear();
    };
    auto findClassSafe = [&](const char* name) -> jclass {
        jclass cls = env->FindClass(name);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            if (cls) env->DeleteLocalRef(cls);
            return nullptr;
        }
        return cls;
    };
    auto getMethodSafe = [&](jclass cls, const char* name, const char* sig) -> jmethodID {
        if (!cls) return nullptr;
        jmethodID mid = env->GetMethodID(cls, name, sig);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return nullptr;
        }
        return mid;
    };
    auto callObjSafe = [&](jobject obj, jmethodID mid) -> jobject {
        if (!obj || !mid) return nullptr;
        jobject res = env->CallObjectMethod(obj, mid);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            if (res) env->DeleteLocalRef(res);
            return nullptr;
        }
        return res;
    };
    auto jstrToStd = [&](jstring js) -> std::string {
        if (!js) return {};
        const char* chars = env->GetStringUTFChars(js, nullptr);
        if (!chars) {
            clearJniExc();
            return {};
        }
        std::string res(chars);
        env->ReleaseStringUTFChars(js, chars);
        return res;
    };

    jclass actCls = env->GetObjectClass(androidApp->activity->clazz);
    jmethodID midGetIntent = getMethodSafe(actCls, "getIntent", "()Landroid/content/Intent;");
    jobject intent = callObjSafe(androidApp->activity->clazz, midGetIntent);

    if (intent) {
        jclass intCls = env->GetObjectClass(intent);
        jmethodID midGetExtras = getMethodSafe(intCls, "getExtras", "()Landroid/os/Bundle;");
        jobject bundle = callObjSafe(intent, midGetExtras);

        if (bundle) {
            jclass bundleCls = env->GetObjectClass(bundle);
            jclass setCls = findClassSafe("java/util/Set");
            jclass iterCls = findClassSafe("java/util/Iterator");
            jclass strCls = findClassSafe("java/lang/String");

            jmethodID midKeySet = getMethodSafe(bundleCls, "keySet", "()Ljava/util/Set;");
            jmethodID midGetObj = getMethodSafe(bundleCls, "get", "(Ljava/lang/String;)Ljava/lang/Object;");
            jmethodID midIter = getMethodSafe(setCls, "iterator", "()Ljava/util/Iterator;");
            jmethodID midHasNext = getMethodSafe(iterCls, "hasNext", "()Z");
            jmethodID midNext = getMethodSafe(iterCls, "next", "()Ljava/lang/Object;");

            if (midKeySet && midGetObj && midIter && midHasNext && midNext && strCls) {
                jobject keySet = callObjSafe(bundle, midKeySet);
                jobject iter = callObjSafe(keySet, midIter);

                while (iter) {
                    const jboolean hasNext = env->CallBooleanMethod(iter, midHasNext);
                    if (env->ExceptionCheck()) { env->ExceptionClear(); break; }
                    if (!hasNext) break;
                    jobject rawKey = callObjSafe(iter, midNext);
                    if (!rawKey) break;
                    if (env->IsInstanceOf(rawKey, strCls)) {
                        auto jKey = static_cast<jstring>(rawKey);
                        jobject rawVal = env->CallObjectMethod(bundle, midGetObj, jKey);
                        if (env->ExceptionCheck()) {
                            env->ExceptionClear();
                            if (rawVal) env->DeleteLocalRef(rawVal);
                        } else if (rawVal) {
                            if (env->IsInstanceOf(rawVal, strCls)) {
                                outExtras.emplace_back(jstrToStd(jKey), jstrToStd(static_cast<jstring>(rawVal)));
                            }
                            env->DeleteLocalRef(rawVal);
                        }
                    }
                    env->DeleteLocalRef(rawKey);
                }
                clearJniExc();
                if (iter) env->DeleteLocalRef(iter);
                if (keySet) env->DeleteLocalRef(keySet);
            }
            if (strCls) env->DeleteLocalRef(strCls);
            if (iterCls) env->DeleteLocalRef(iterCls);
            if (setCls) env->DeleteLocalRef(setCls);
            if (bundleCls) env->DeleteLocalRef(bundleCls);
            env->DeleteLocalRef(bundle);
        }
        if (intCls) env->DeleteLocalRef(intCls);
        env->DeleteLocalRef(intent);
    }
    if (actCls) env->DeleteLocalRef(actCls);
    if (attached) vm->DetachCurrentThread();
}

void ApplyIntentLaunchOverrides(android_app* androidApp, mnr::AppConfig& cfg, AndroidLaunchOverrides& outCam) {
    std::vector<std::pair<std::string, std::string>> rawExtras;
    CollectIntentStringExtras(androidApp, rawExtras);
    if (rawExtras.empty()) return;

    mnr::LaunchExtras launchExtras{};
    mnr::LaunchOptionPolicy policy{};
    policy.isAndroid = true;
    if (androidApp && androidApp->activity && androidApp->activity->externalDataPath &&
        androidApp->activity->externalDataPath[0] != '\0') {
        policy.androidExternalDataDir = androidApp->activity->externalDataPath;
    }

    mnr::OptionRegistry reg;
    mnr::RegisterRuntimeOptions(reg, cfg.initialSettings, cfg.initialLabControls);
    mnr::RegisterLaunchOptions(reg, cfg, launchExtras, policy);

    std::string err;
    if (!reg.ApplyIntentExtras(rawExtras, cfg.optionOverrides, err, true)) {
        MNR_LOG_ERROR("Invalid Android Intent option: %s", err.c_str());
        outCam.valid = false;
        return;
    }
    if (!mnr::ValidateLaunchConfig(cfg, launchExtras, reg, true, err)) {
        MNR_LOG_ERROR("Invalid Android Intent launch config: %s", err.c_str());
        outCam.valid = false;
        return;
    }
    outCam.camera = launchExtras.camera;
    MNR_LOG_INFO("Android Intent overrides applied (%zu string extras, %zu deferred set.* overrides)",
                 rawExtras.size(), cfg.optionOverrides.size());
}

void InitWindowIfReady(android_app* androidApp, AndroidAppState* state) {
    if (!androidApp->window || state->finishing) return;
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
    // Apply Mobile High preset first so optional ADB Intent extras cleanly override individual fields
    mnr::ApplyMobileQualityPreset(cfg.initialSettings, mnr::MobileQualityPreset::High);
    AndroidLaunchOverrides launchCam{};
    ApplyIntentLaunchOverrides(androidApp, cfg, launchCam);
    if (!launchCam.valid) {
        state->finishing = true;
        ANativeActivity_finish(androidApp->activity);
        return;
    }
    cfg.extraPlatformExtensions = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME
    };
    ANativeWindow* win = androidApp->window;
    cfg.createVulkanSurfaceFn = [win](void* rawInst) -> uint64_t {
        VkAndroidSurfaceCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
        ci.window = win;
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        auto inst = static_cast<VkInstance>(rawInst);
        if (vkCreateAndroidSurfaceKHR(inst, &ci, nullptr, &surf) != VK_SUCCESS) return 0u;
        uint64_t out = 0u;
        std::memcpy(&out, &surf, sizeof(surf));
        return out;
    };
    state->initialized = state->app->Initialize(cfg);
    if (!state->initialized &&
        (!cfg.labSnapshotPath.empty() || !cfg.labPerfCsvPath.empty() || !cfg.optionOverrides.empty())) {
        state->finishing = true;
        ANativeActivity_finish(androidApp->activity);
    }
    if (state->initialized && launchCam.camera.hasCustomCam) {
        state->app->GetLabControls().hasCustomCamOverride = true;
        state->app->GetLabControls().lockCamera = false;
        state->app->GetCamera().SetTarget(launchCam.camera.target, launchCam.camera.dist,
                                          launchCam.camera.yaw, launchCam.camera.pitch);
    }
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
            if (state.app->HasRenderError() || state.app->IsLabPerfFinished()) {
                if (state.app->HasLabPerfError()) {
                    MNR_LOG_ERROR("Lab perf CSV write failed; terminating Android benchmark activity.");
                }
                state.initialized = false;
                state.finishing = true;
                ANativeActivity_finish(androidApp->activity);
                continue;
            }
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
